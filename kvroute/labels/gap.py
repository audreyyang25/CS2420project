"""Is there a capability gap worth routing on, on a model's OWN history? (added 2026-11-28)

Routing between a small and a large model can only pay when the large one is right on turns the
small one gets wrong. On CoQA/QuAC the 3B matched the 8B, so no policy beat `always_small`.
`labels/gap_probe.py` asks the same question on GOLD history with vLLM; this report asks it of
labelling records, where the history is what a model actually wrote -- errors compound -- and it
also measures how much the turns lean on that history.

Input: TurnRecords from a DOWN pair's `src` rollout -- the larger model wrote the history. Each cold
record there scores BOTH models on the same history: `task_score` is the smaller model (the target),
and `task_score + score_drop` the larger one, because on a downgrade `score_drop` is referenced to
the larger model's answer (`score_reference` is its slug). A `nohist` record, when present, is the
smaller model with no conversation history. One cheap pass (`--conditions cold,nohist`) therefore
gives a paired comparison per turn, and the full down-pair labels contain the same records. The
ConvFinQA pilot of 2026-11-29 (RESULTS.md) ran this way, from branch `convfinqa-pilot`.

Per benchmark, overall, by turn kind (when the adapter puts `turn_kinds` in `conv.meta`) and by
turn index:
  acc_small / acc_large   mean task score of each model.
  gap                     acc_large - acc_small, with a 95% conversation-bootstrap interval (a
                          conversation's turns share a document and a history, so the conversation
                          is the unit, as in validate.py).
  large_only / small_only share of turns only that model gets right. large_only is the most that
                          escalating can recover; small_only is how often the small model wins
                          anyway, the noise floor of "which model is right".
  hist_gain               acc_small - acc_nohist: how much the turns use their history. Near 0
                          means every handoff is free, which is the other null result.
  unparsed                share of the small model's cold replies with no answer of the right kind
                          (the scorer's `found_answer`, when it has one): a format failure, which
                          the prompt can fix, rather than a wrong answer.

The verdict line applies the rule agreed on 2026-11-28: GO when the overall gap is at least 10
points and its interval excludes 0; NO-GO under 5 points; UNCLEAR otherwise (label more
conversations -- the run is resumable). Whether the gap sits on the turns the router can identify
(arithmetic rather than lookup, on ConvFinQA) is read from the per-kind rows, not automated.

    python -m kvroute.labels.run --config labels_primary_down_convfinqa --rollout src --split train \
        --limit 60 --conditions cold,nohist
    python -m kvroute.labels.gap 'kvroute/data/records/labels_primary_down_convfinqa.src*.jsonl' \
        --out kvroute/data/gap/convfinqa_down
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import logging
from collections import defaultdict
from pathlib import Path

import numpy as np

from kvroute.provenance import read_jsonl, read_meta, run_meta

log = logging.getLogger("kvroute.labels.gap")

GO_GAP = 0.10
NO_GO_GAP = 0.05


# ------------------------------------------------------------------------------------- collect


def source_configs(paths) -> dict[str, dict]:
    """Each file's RunMeta, keyed by path. Refuses files from different configs: two prompt styles
    or two benchmarks' pilots in one report would average experiments that must stay apart."""
    metas = {}
    for p in paths:
        m = read_meta(p)
        metas[str(p)] = (
            {"config_name": m.config_name, "config_sha256": m.config_sha256, "git_sha": m.git_sha}
            if m
            else {"config_name": None}
        )
    names = {m["config_name"] for m in metas.values() if m["config_name"]}
    if len(names) > 1:
        raise SystemExit(f"records come from {len(names)} configs {sorted(names)}; report one at a time")
    return metas


def collect(paths) -> list[dict]:
    """One row per (benchmark, conversation, turn) of a downgrade's src rollout with a scored cold
    record: both models' scores on that turn, and the small model's nohist score if labelled."""
    by_key: dict[tuple, dict] = defaultdict(dict)
    for p in paths:
        for rec in read_jsonl(p):
            if rec.rollout != "src" or rec.condition not in ("cold", "nohist"):
                continue
            by_key[(rec.benchmark, rec.conv_id, rec.turn_idx, rec.src_model, rec.tgt_model)][
                rec.condition
            ] = rec
    rows = []
    for (bench, conv_id, turn, src, tgt), conds in sorted(by_key.items()):
        cold = conds.get("cold")
        if cold is None or cold.task_score is None or cold.score_drop is None:
            continue
        if cold.score_reference != src:
            # an escalation's cold is its own reference (score_drop 0), which says nothing about
            # the other model: this report needs the downgrade direction
            continue
        nohist = conds.get("nohist")
        rows.append(
            {
                "benchmark": bench,
                "conv_id": conv_id,
                "turn_idx": turn,
                "small_model": tgt,
                "large_model": src,
                "small": float(cold.task_score),
                "large": float(cold.task_score) + float(cold.score_drop),
                "nohist": None if nohist is None or nohist.task_score is None else float(nohist.task_score),
                "output": cold.output,
            }
        )
    return rows


def attach_turn_info(rows: list[dict], load=None) -> bool:
    """Add each turn's kind (from `conv.meta["turn_kinds"]`) and whether the small model's reply
    held an answer at all (the scorer's `found_answer`). Needs the benchmark data; without it the
    report still runs, without those columns. Returns whether anything was attached."""
    if load is None:
        import kvroute.bench  # noqa: F401  (registers the adapters)
        from kvroute.bench.base import load_benchmark as load
    attached = False
    for bench in sorted({r["benchmark"] for r in rows}):
        try:
            b = load(bench)
        except Exception as e:  # no data on this machine, or no adapter: say so and go on
            log.warning("[gap] %s: conversations not loaded (%s); no turn kinds or format check", bench, e)
            continue
        convs = {c.conv_id: c for c in b}
        found = getattr(b.scorer, "found_answer", None)
        for r in rows:
            c = convs.get(r["conv_id"]) if r["benchmark"] == bench else None
            if c is None:
                continue
            kinds = c.meta.get("turn_kinds")
            if kinds and r["turn_idx"] < len(kinds):
                r["kind"] = kinds[r["turn_idx"]]
            if found is not None and r.get("output") is not None:
                r["found_answer"] = bool(found(c, r["turn_idx"], r["output"]))
            attached = True
    return attached


# ----------------------------------------------------------------------------------- summarise


def conv_bootstrap_mean_ci(values, groups, n_boot: int = 2000, seed: int = 0, level: float = 0.95):
    """Percentile CI for the mean of `values`, resampling whole conversations with replacement."""
    values = np.asarray(values, dtype=float)
    labels, g = np.unique(np.asarray(groups), return_inverse=True)
    if len(labels) < 3:
        return float("nan"), float("nan")
    members = [np.flatnonzero(g == i) for i in range(len(labels))]
    rng = np.random.default_rng(seed)
    means = np.empty(n_boot)
    for b in range(n_boot):
        idx = np.concatenate([members[i] for i in rng.integers(0, len(members), len(members))])
        means[b] = values[idx].mean()
    a = (1 - level) / 2
    lo, hi = np.quantile(means, [a, 1 - a])
    return float(lo), float(hi)


def _mean(xs) -> float | None:
    xs = [x for x in xs if x is not None]
    return float(np.mean(xs)) if xs else None


def summarise_group(rows: list[dict], seed: int = 0) -> dict:
    small = np.array([r["small"] for r in rows])
    large = np.array([r["large"] for r in rows])
    lo, hi = conv_bootstrap_mean_ci(large - small, [r["conv_id"] for r in rows], seed=seed)
    acc_nohist = _mean(r["nohist"] for r in rows)
    found = [r["found_answer"] for r in rows if "found_answer" in r]
    return {
        "n_conv": len({r["conv_id"] for r in rows}),
        "n_turns": len(rows),
        "acc_small": float(small.mean()),
        "acc_large": float(large.mean()),
        "gap": float((large - small).mean()),
        "gap_lo": lo,
        "gap_hi": hi,
        # "right" means a full score; on a continuous scorer these count exact wins only
        "large_only": float(np.mean((large >= 1.0) & (small < 1.0))),
        "small_only": float(np.mean((small >= 1.0) & (large < 1.0))),
        "acc_nohist": acc_nohist,
        "hist_gain": None if acc_nohist is None else float(small.mean()) - acc_nohist,
        "unparsed": float(1 - np.mean(found)) if found else None,
    }


def _turn_bucket(t: int) -> str:
    return f"turn={t}" if t <= 3 else "turn=4+"


def summarise(rows: list[dict], seed: int = 0) -> list[dict]:
    out = []
    for bench in sorted({r["benchmark"] for r in rows}):
        b_rows = [r for r in rows if r["benchmark"] == bench]
        pair = f"{b_rows[0]['small_model']} vs {b_rows[0]['large_model']}"
        groups: dict[str, list[dict]] = {"all": b_rows}
        for r in b_rows:
            if "kind" in r:
                groups.setdefault(f"kind={r['kind']}", []).append(r)
        for r in sorted(b_rows, key=lambda r: r["turn_idx"]):
            groups.setdefault(_turn_bucket(r["turn_idx"]), []).append(r)
        for name, g in groups.items():
            out.append({"benchmark": bench, "pair": pair, "group": name, **summarise_group(g, seed)})
    return out


def verdict(row: dict) -> str:
    gap, lo = row["gap"], row["gap_lo"]
    if gap >= GO_GAP and lo == lo and lo > 0:
        return "GO"
    if gap < NO_GO_GAP:
        return "NO-GO"
    return "UNCLEAR"


# ------------------------------------------------------------------------------------ render


def _pct(x) -> str:
    return "   --" if x is None or x != x else f"{100 * x:5.1f}"


def render(summary: list[dict]) -> str:
    head = (
        f"{'benchmark':<11}{'group':<17}{'conv':>5}{'turns':>6}  {'small':>5} {'large':>5} {'gap':>6} "
        f"{'95% CI':>15}  {'L-only':>6} {'S-only':>6}  {'nohist':>6} {'hist+':>6}  {'unparsed':>8}"
    )
    lines = [head, "-" * len(head)]
    for r in summary:
        ci = f"[{_pct(r['gap_lo']).strip()}, {_pct(r['gap_hi']).strip()}]"
        lines.append(
            f"{r['benchmark']:<11}{r['group']:<17}{r['n_conv']:>5}{r['n_turns']:>6}  "
            f"{_pct(r['acc_small'])} {_pct(r['acc_large'])} {100 * r['gap']:+6.1f} {ci:>15}  "
            f"{_pct(r['large_only']):>6} {_pct(r['small_only']):>6}  {_pct(r['acc_nohist']):>6} "
            f"{_pct(r['hist_gain']):>6}  {_pct(r['unparsed']):>8}"
        )
    lines.append("")
    lines.append(
        "Scores in points (0-100). gap = large - small on the same history; CI: conversation bootstrap. "
        "L-only / S-only: share of turns only that model gets right. hist+ = small - nohist."
    )
    for r in summary:
        if r["group"] == "all":
            lines.append(
                f"{r['benchmark']} ({r['pair']}): {verdict(r)} -- gap {100 * r['gap']:+.1f} points "
                f"[{100 * r['gap_lo']:+.1f}, {100 * r['gap_hi']:+.1f}] over {r['n_conv']} conversations "
                f"(GO: >= {100 * GO_GAP:.0f} with the interval above 0; NO-GO: < {100 * NO_GO_GAP:.0f})"
            )
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("records", nargs="+", help="TurnRecord JSONL paths or globs (one config's run)")
    ap.add_argument("--out", default=None, help="write the summary CSV + JSON here (stem)")
    ap.add_argument("--no-load", action="store_true", help="skip loading conversations (no turn kinds)")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    paths = sorted({p for pat in args.records for p in glob.glob(pat)})
    # run.py names a dry run `<out>.<rollout>.dryrun.jsonl`, which `<config>*.jsonl` also matches:
    # five conversations with 64-token decodes, whose cut-off answers would read as wrong ones
    dry = [p for p in paths if ".dryrun." in Path(p).name]
    if dry:
        log.info("[gap] skipping %d dry-run file(s): %s", len(dry), dry)
        paths = [p for p in paths if p not in dry]
    if not paths:
        raise SystemExit(f"no record files matched {args.records} (dry runs excluded)")
    sources = source_configs(paths)
    rows = collect(paths)
    if not rows:
        raise SystemExit(
            f"{len(paths)} file(s) read but no scored downgrade cold record found. This report needs a "
            "DOWN pair's src rollout (e.g. labels_primary_down_convfinqa, --rollout src)."
        )
    if not args.no_load:
        attach_turn_info(rows)

    from kvroute.config import load_config

    seed = int(load_config("base")["seed"])
    summary = summarise(rows, seed)
    print(render(summary))

    if args.out:
        stem = Path(args.out)
        stem.parent.mkdir(parents=True, exist_ok=True)
        with stem.with_suffix(".csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(summary[0]))
            w.writeheader()
            w.writerows(summary)
        cfgs = sorted({s["config_name"] for s in sources.values() if s["config_name"]})
        shas = sorted({s.get("config_sha256") for s in sources.values() if s.get("config_sha256")})
        meta = run_meta(
            "+".join(cfgs) or "unknown",
            "+".join(shas) or "unknown",
            seed,
            notes="labels/gap.py over the records in `sources`; config_* are theirs",
        )
        stem.with_suffix(".json").write_text(
            json.dumps(
                {
                    "meta": meta.model_dump(),
                    "sources": sources,
                    "verdicts": {r["benchmark"]: verdict(r) for r in summary if r["group"] == "all"},
                    "summary": summary,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        log.info("wrote %s.csv and %s.json", stem, stem)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
