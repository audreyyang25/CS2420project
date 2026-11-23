"""Exhibit F4's data: replay test conversations under every policy and lambda; no GPU.

Per conversation, every policy starts on the small model (`always_large` on the large one) -- turn 0
has no history and is not scored -- then at each labelled turn t >= 1 it picks a candidate:

  warm          the model that served t-1 answers again from its own cache
  cold, translated, text, hybrid_N
                a switch to the other model, from the recorded src-rollout outcome
  resume        a switch back to a model that served an EARLIER turn: it still holds that prefix,
                so only the gap since then is prefilled. Lossless, so its quality is the target's
                cold score on this turn; its TTFT is the latency fit at that gap. Whether the cache
                is still RESIDENT is a serving assumption, stated in the paper.

Cache bookkeeping: model m's cache covers the history up to the turn after it last answered;
`warm` exists only for the model that answered t-1 (`tests/test_route.py` checks both).

Output: per (policy, lambda, benchmark) the mean task score, mean and p90 TTFT, switch rate and the
handoff mix, as CSV + JSON (with RunMeta) for figures/f4_frontier.py.

    python -m kvroute.route.simulate --config route_sim
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import pathlib
from collections import Counter, defaultdict
from dataclasses import dataclass, field

import numpy as np

from kvroute.bench.splits import load_split
from kvroute.config import REPO, load_config
from kvroute.route import policies as P
from kvroute.route.estimates import LossModel, QualityModel, cold_score
from kvroute.route.latency import Latency
from kvroute.route.table import Option, conversations, history_at, load_cells, record_paths
from kvroute.schema import MODEL_RANK

log = logging.getLogger("kvroute.route.simulate")
DEFAULT_PROMPT_TOKENS = 32


@dataclass
class CacheState:
    prev: str
    covered: dict[str, int] = field(default_factory=dict)  # model -> history tokens it holds

    def advance(self, history: int) -> None:
        """Turn t arrives: whoever answered t-1 now holds the history up to here."""
        self.covered[self.prev] = history


def candidates(cell: dict, state: CacheState, history: int, latency: Latency) -> list[P.Candidate]:
    out = []
    for (frm, to, cond), o in cell.items():
        if frm != state.prev:
            continue
        if frm == to and cond != "warm":
            continue  # own-trajectory cold / resume_N records feed the latency fit, not choices
        prefill = o.prefill_tokens if o.prefill_tokens is not None else history
        out.append(P.Candidate((frm, to, cond), o, o.score, o.ttft_ms, prefill))
    for m, held in state.covered.items():
        if m == state.prev or held <= 0 or held >= history:
            continue
        cold = cell.get((state.prev, m, "cold"))
        if cold is None:
            continue
        prompt = (cold.prefill_tokens - cold.history_tokens) if cold.prefill_tokens else DEFAULT_PROMPT_TOKENS
        gap = history - held
        opt: Option = (state.prev, m, f"resume_{gap}")
        ttft = latency.charge(opt, None, history, gap + prompt)
        out.append(P.Candidate(opt, None, cold.score, ttft, gap + prompt))
    return out


def simulate(
    policy, lam, convs, cells, small, large, q, loss, latency, seed=0, mu=0.0, model_cost=None, q_mt=None
):
    rng = np.random.default_rng(seed)
    turns = []
    for (bench, conv_id), ts in sorted(convs.items()):
        state = CacheState(prev=large if policy.start_large else small)
        for t in ts:
            key = (bench, conv_id, t)
            cell = cells[key]
            history = history_at(cell)
            state.advance(history)
            cands = candidates(cell, state, history, latency)
            ctx = P.Ctx(key, history, state.prev, cands, q, loss, latency, lam, rng, mu, model_cost, q_mt)
            pick = policy.choose(ctx)
            if pick is None:
                turns.append({"benchmark": bench, "conv_id": conv_id, "turn_idx": t, "skipped": True})
                continue
            frm, to, cond = pick.opt
            turns.append(
                {
                    "benchmark": bench,
                    "conv_id": conv_id,
                    "turn_idx": t,
                    "skipped": False,
                    "to": to,
                    "condition": "resume" if cond.startswith("resume_") else cond,
                    "score": pick.score,
                    "cold_score": cold_score(cell, to),
                    "ttft_ms": pick.ttft_ms,
                    "switched": to != frm,
                    "model_cost": (model_cost or {}).get(to, 0.0),
                }
            )
            state.prev = to
    return turns


def summarise(policy: str, lam: float | None, turns: list[dict], large: str, mu=None) -> list[dict]:
    rows = []
    by_bench = defaultdict(list)
    for t in turns:
        by_bench[t["benchmark"]].append(t)
        by_bench["all"].append(t)
    for bench, ts in sorted(by_bench.items()):
        done = [t for t in ts if not t["skipped"]]
        scored = [t["score"] for t in done if t["score"] is not None]
        ttft = [t["ttft_ms"] for t in done]
        mix = Counter(t["condition"] for t in done)
        rows.append(
            {
                "policy": policy,
                "lambda": lam,
                "mu": mu,
                "benchmark": bench,
                "n_conv": len({t["conv_id"] for t in ts}),
                "n_turns": len(done),
                "n_skipped": len(ts) - len(done),
                "mean_score": float(np.mean(scored)) if scored else None,
                "mean_ttft_ms": float(np.mean(ttft)) if ttft else None,
                "p90_ttft_ms": float(np.percentile(ttft, 90)) if ttft else None,
                "switch_rate": float(np.mean([t["switched"] for t in done])) if done else None,
                "frac_large": float(np.mean([t["to"] == large for t in done])) if done else None,
                "mean_model_cost": float(np.mean([t["model_cost"] for t in done])) if done else None,
                **{f"frac_{k}": v / len(done) for k, v in sorted(mix.items())},
            }
        )
    return rows


def split_cells(cells: dict, split: str, splits_dir) -> dict:
    keep = {}
    ids: dict[str, set | None] = {}
    for key, cell in cells.items():
        b = key[0]
        if b not in ids:
            ids[b] = load_split(b, split, splits_dir)
            if ids[b] is None:
                raise SystemExit(f"{b}: no splits/{b}.json -- cannot separate fit and test conversations")
        if key[1] in ids[b]:
            keep[key] = cell
    return keep


def estimates(cfg) -> dict:
    """Everything a policy believes before it commits, fitted on the `fit_split` conversations:
    q-hat, l-hat and the latency model, plus the replayed cells. Shared with route/live.py so the
    live router decides with exactly what the simulator scored."""
    seed = int(cfg["seed"])
    small, large = sorted(cfg["models"], key=lambda m: MODEL_RANK[m])
    splits_dir = REPO / cfg.get("splits_dir", "splits")
    paths = record_paths([p if p.startswith("/") else str(REPO / p) for p in cfg["records"]])
    if not paths:
        raise SystemExit(f"no record files matched {cfg['records']}")
    cells = {
        k: {o: v for o, v in cell.items() if o[0] in (small, large) and o[1] in (small, large)}
        for k, cell in load_cells(paths).items()
    }
    cells = {k: c for k, c in cells.items() if c}
    test = split_cells(cells, cfg.get("split", "test"), splits_dir)
    fit = split_cells(cells, cfg.get("fit_split", "train"), splits_dir)
    if not test:
        raise SystemExit("no test-split turns for these models")
    if not fit:
        log.warning("no %s-split turns: q-hat and l-hat fall back to defaults", cfg.get("fit_split", "train"))

    convs = {}
    if cfg.get("text_features", True):
        try:
            from kvroute.predict.train import load_conversations

            convs = load_conversations({k[0] for k in cells})
        except Exception as e:
            log.warning("text features off (benchmark data not loadable: %s)", e)

    latency = Latency.fit(fit or test)
    if not fit:
        log.warning("latency fitted on the test split itself (a cost model, not a quality label)")
    q = QualityModel.fit(fit, [small, large], convs, seed)
    pred = cfg.get("predictions")
    pred_path = (REPO / pred) if pred else None
    loss = LossModel.fit(fit, pred_path if pred_path and pred_path.exists() else None)
    if pred and not loss.per_turn:
        log.warning("no Part B predictions at %s: `ours` uses base rates, same as ours_base_rate", pred)

    return {
        "seed": seed, "small": small, "large": large, "paths": paths, "test": test, "fit": fit,
        "q": q, "loss": loss, "latency": latency, "convs": convs,
    }  # fmt: skip


def run(cfg) -> dict:
    est = estimates(cfg)
    seed, small, large, paths, test = (est[k] for k in ("seed", "small", "large", "paths", "test"))
    q, loss, latency = est["q"], est["loss"], est["latency"]
    tconvs = conversations(test)
    rows, all_turns = [], {}
    model_cost = cfg.get("model_cost") or {}
    pols = P.build(cfg["policies"])
    q_mt = None
    if any(p.needs_mtrouter for p in pols):
        from kvroute.route import mtrouter

        ckpt = cfg.get("mtrouter")
        ckpt = (REPO / ckpt) if ckpt and not str(ckpt).startswith("/") else ckpt
        if not ckpt or not (pathlib.Path(ckpt) / "q.pt").exists():
            need = [p.name for p in pols if p.needs_mtrouter]
            raise SystemExit(
                f"policies {need} need MTRouter's estimator at `mtrouter:` ({ckpt}); "
                "train it with python -m kvroute.route.mtrouter"
            )
        q_mt = mtrouter.load(pathlib.Path(ckpt), fallback=q)
    for pol in pols:
        lams = cfg["lambdas"] if pol.uses_lambda else [None]
        mus = cfg.get("mus", [0.0]) if pol.uses_mu else [None]
        for mu in mus:
            for lam in lams:
                turns = simulate(
                    pol, lam or 0.0, tconvs, test, small, large, q, loss, latency, seed, mu or 0.0,
                    model_cost, q_mt,
                )  # fmt: skip
                rows += summarise(pol.name, lam, turns, large, mu)
                all_turns[(pol.name, lam, mu)] = turns
    if q_mt is not None and q_mt.misses:
        log.warning("MTRouter estimator: %d lookups had no embedded history and used our q-hat", q_mt.misses)
    return {"rows": rows, "turns": all_turns, "sources": paths, "small": small, "large": large}


def render(rows: list[dict]) -> str:
    def f(x, nd=3):
        return "--" if x is None else f"{x:.{nd}f}"

    head = (
        f"{'policy':<17} {'mu':>6} {'lambda':>8} {'score':>6} {'TTFT ms':>8} {'p90 ms':>8} "
        f"{'switch':>6} {'large':>6}"
    )
    lines = [head, "-" * len(head)]
    for r in rows:
        if r["benchmark"] != "all":
            continue
        lam = "--" if r["lambda"] is None else f"{r['lambda']:.0e}"
        mu = "--" if r["mu"] is None else f"{r['mu']:g}"
        lines.append(
            f"{r['policy']:<17} {mu:>6} {lam:>8} {f(r['mean_score']):>6} {f(r['mean_ttft_ms'], 0):>8} "
            f"{f(r['p90_ttft_ms'], 0):>8} {f(r['switch_rate'], 2):>6} {f(r['frac_large'], 2):>6}"
        )
    return "\n".join(lines)


def main(argv=None) -> int:
    from kvroute.provenance import run_meta

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default="route_sim")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    cfg = load_config(args.config)
    res = run(cfg)
    print(render(res["rows"]))

    out = cfg.out_path()
    out.mkdir(parents=True, exist_ok=True)
    cols = list(dict.fromkeys(k for r in res["rows"] for k in r))
    with (out / "route_sim.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(res["rows"])
    meta = run_meta(cfg.name, cfg.sha256, int(cfg["seed"]), notes="route/simulate.py: F4").model_dump()
    digest = hashlib.sha256(json.dumps(res["sources"]).encode()).hexdigest()
    (out / "route_sim.json").write_text(
        json.dumps(
            {
                "meta": meta,
                "sources": res["sources"],
                "sources_sha256": digest,
                "small": res["small"],
                "large": res["large"],
                "rows": res["rows"],
            },
            indent=1,
        )
    )
    log.info("wrote %s/route_sim.{csv,json}", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
