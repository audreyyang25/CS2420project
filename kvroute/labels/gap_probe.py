"""The capability-gap probe: does a larger model answer the same turns better?

This is the router's question A -- WHEN to switch model -- measured without any handoff. (Question
B, HOW to switch, is the handoff-safety predictor in predict/, fed by the cache probe in labels/.)
On train/dev it is training data for the router's quality estimate q-hat; on test, a report.

Every model answers every turn of the configured conversations from the benchmark's GOLD
history -- the reference answers to the earlier turns, not anything a model generated -- so all
models see byte-identical inputs and the per-turn score difference is capability alone. No KV
cache, no handoff, no rollout: this is the go/no-go before labelling a model pair, because routing
can only gain where the models win DIFFERENT turns.

Reported per benchmark and model pair (smaller, larger by `schema.MODEL_RANK`):

  mean_small, mean_large   mean task score (CoQA / QuAC: token F1) over turns both answered
  diff, diff_ci95          mean(large - small), with a 95% interval from resampling CONVERSATIONS
                           (turns of one conversation share a passage, so they are not independent)
  win / tie / loss         share of turns where the larger model scored higher / equal / lower
  oracle, headroom         mean of the per-turn best of the two, and its gain over the larger model
                           alone: what a perfect per-turn router could add on top of "always large"
  nll_gap, nll_gap_ci95    mean nll_gold(small) - nll_gold(large): positive when the larger model
                           finds the gold answer likelier. Continuous, so it ranks the turns F1 ties

Each row also carries `nll_gold`: the model's mean per-token NLL of the gold answer (its tokens as
the assistant reply, end-of-turn included, capped at `gold_tokens`), as labels/run.py defines it.

    python -m kvroute.labels.gap_probe --config gap_probe                   # all models, then tables
    python -m kvroute.labels.gap_probe --config gap_probe --model llama-3.1-8b
    python -m kvroute.labels.gap_probe --config gap_probe --analyze-only
    python -m kvroute.labels.gap_probe --config gap_probe --rescore    # stored replies, current scorer

Outputs: kvroute/data/gap_probe/gap_<split>_<model>.jsonl, and gap_summary_<split>.json.

Generation uses vLLM (greedy, one model per process so each frees its GPU memory). The analysis
needs only numpy, so it runs and is tested on a laptop.
"""

from __future__ import annotations

import argparse
import json
import logging
import subprocess
import sys
import time
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np

from kvroute.bench.base import Conversation, load_benchmark
from kvroute.config import load_config
from kvroute.provenance import META_KEY, run_meta
from kvroute.schema import MODEL_RANK, MODEL_SLUGS

log = logging.getLogger("kvroute.gap_probe")


# ------------------------------------------------------------------------------------- prompts


def gold_prompts(conv: Conversation) -> list[tuple[int, list[dict]]]:
    """(turn_idx, chat messages) for every turn, each conditioned on the GOLD earlier turns.

    Stops at the first turn whose reference is missing: a later turn would need a history that
    does not exist, and filling the gap with a model's own answer would break the premise that
    every model sees the same input.
    """
    out, history = [], []
    for t in range(conv.n_turns):
        out.append((t, conv.prompt_messages(t, history)))
        ref = conv.reference[t] if t < len(conv.reference) else None
        content = ref.get("content") if isinstance(ref, dict) else ref
        if not content:
            break
        history = [*history, conv.user_turns[t], {"role": "assistant", "content": content}]
    return out


def out_file(out_dir: Path, split: str, slug: str) -> Path:
    return out_dir / f"gap_{split}_{slug}.jsonl"


def split_limit(cfg, split: str) -> int | None:
    """`limit` is either one number for every split or a {split: n} map."""
    lim = cfg.get("limit")
    return lim.get(split) if isinstance(lim, dict) else lim


def gold_span(prefix_ids: list[int], full_ids: list[int], cap: int) -> tuple[int, int] | None:
    """[start, end) of the gold answer's tokens in `full_ids` = prompt + gold reply, or None.

    The prompt must be a token prefix of the full sequence (labels/run.py asserts the same of the
    chat template); the span is capped at `cap` tokens, end-of-turn included when it fits.
    """
    if len(full_ids) <= len(prefix_ids) or full_ids[: len(prefix_ids)] != prefix_ids:
        return None
    return len(prefix_ids), min(len(full_ids), len(prefix_ids) + cap)


def mean_nll(prompt_logprobs, ids: list[int], span: tuple[int, int]) -> float:
    """Mean -log p of ids[start:end] from vLLM's prompt_logprobs (one {token_id: Logprob} per
    position, None at position 0)."""
    start, end = span
    vals = []
    for i in range(start, end):
        lp = prompt_logprobs[i][ids[i]]
        vals.append(-float(getattr(lp, "logprob", lp)))
    return float(np.mean(vals))


# ---------------------------------------------------------------------------------- generation


def generate(cfg, slug: str, out_dir: Path, splits: list[str]) -> None:
    """One model answers every gold-history turn of every split, and scores the gold answer's NLL.

    One model load serves all splits. Rows: one JSON object per turn, RunMeta first.
    """
    from vllm import LLM, SamplingParams  # GPU host only; the analysis must not need it

    from kvroute.translate.pair import chat_token_ids

    llm = LLM(
        model=MODEL_SLUGS[slug],
        max_model_len=int(cfg.get("max_model_len", 8192)),
        gpu_memory_utilization=float(cfg.get("gpu_memory_utilization", 0.90)),
        seed=int(cfg["seed"]),
    )
    tok = llm.get_tokenizer()
    gen = SamplingParams(temperature=0.0, max_tokens=int(cfg.get("max_new_tokens", 128)))
    score_only = SamplingParams(temperature=0.0, max_tokens=1, prompt_logprobs=0)
    cap = int(cfg.get("gold_tokens", 128))

    for split in splits:
        convs, scorers = [], {}
        for name in cfg["benchmarks"]:
            bench = load_benchmark(name, split=split, limit=split_limit(cfg, split))
            scorers[name] = bench.scorer
            convs.extend(bench)
        items = [(c, t, msgs) for c in convs for t, msgs in gold_prompts(c)]
        log.info("[gap] %s / %s: %d conversations, %d turns", slug, split, len(convs), len(items))

        t0 = time.perf_counter()
        outs = llm.chat([m for _, _, m in items], gen, use_tqdm=True)
        gen_s = time.perf_counter() - t0

        # Gold NLL: one teacher-forced pass over prompt + gold reply per turn.
        spans, seqs = [], []
        for conv, t, msgs in items:
            ref = conv.reference[t] if t < len(conv.reference) else None
            gold = ref.get("content") if isinstance(ref, dict) else ref
            if not gold:
                spans.append(None)
                continue
            prefix = chat_token_ids(tok, msgs, True)
            full = chat_token_ids(tok, [*msgs, {"role": "assistant", "content": gold}], False)
            span = gold_span(prefix, full, cap)
            spans.append(span)
            if span is not None:
                seqs.append(full[: span[1]])
        scored = iter(llm.generate([{"prompt_token_ids": ids} for ids in seqs], score_only, use_tqdm=True))
        nlls = []
        for span in spans:
            if span is None:
                nlls.append(None)
                continue
            o = next(scored)
            nlls.append(mean_nll(o.prompt_logprobs, list(o.prompt_token_ids), span))

        path = out_file(out_dir, split, slug)
        path.parent.mkdir(parents=True, exist_ok=True)
        note = f"model={slug}; split={split}; gold history; greedy; {len(items)} turns in {gen_s:.0f}s"
        if slug == "llama-3.1-70b":
            note += "; FP8 weights (RedHatAI compressed-tensors)"
        meta = run_meta(f"{cfg.name}.yaml", cfg.sha256, int(cfg["seed"]), notes=note)
        with path.open("w", encoding="utf-8") as fh:
            fh.write(json.dumps({META_KEY: meta.model_dump()}) + "\n")
            for (conv, t, _), o, nll in zip(items, outs, nlls, strict=True):
                text = o.outputs[0].text
                row = {
                    "benchmark": conv.benchmark,
                    "conv_id": conv.conv_id,
                    "turn_idx": t,
                    "model": slug,
                    "output": text,
                    "task_score": scorers[conv.benchmark](conv, t, text),
                    "nll_gold": nll,
                }
                fh.write(json.dumps(row) + "\n")
        log.info("[gap] %s / %s -> %s (%.0f s of generation)", slug, split, path, gen_s)


# ------------------------------------------------------------------------------------ analysis


def load_scores(paths, field: str = "task_score") -> dict[tuple[str, str, int], dict[str, float]]:
    """(benchmark, conv_id, turn_idx) -> {model: field}, turns without that field dropped."""
    cells: dict[tuple[str, str, int], dict[str, float]] = defaultdict(dict)
    for p in paths:
        with Path(p).open(encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                row = json.loads(line)
                if META_KEY in row or row.get(field) is None:
                    continue
                cells[(row["benchmark"], row["conv_id"], int(row["turn_idx"]))][row["model"]] = float(
                    row[field]
                )
    return dict(cells)


def _conv_bootstrap(d: np.ndarray, groups: list[np.ndarray], n_boot: int, seed: int) -> tuple[float, float]:
    """95% interval of mean(d), resampling whole conversations so a passage's turns move together."""
    rng = np.random.default_rng(seed)
    boot = np.empty(n_boot)
    for b in range(n_boot):
        idx = np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
        boot[b] = d[idx].mean()
    lo, hi = np.quantile(boot, [0.025, 0.975])
    return float(lo), float(hi)


def compare(
    cells, small: str, large: str, benchmark: str | None, n_boot: int = 2000, seed: int = 0, nll=None
) -> dict:
    """The gap between two models on the turns both answered (one benchmark, or all if None).

    `nll`, when given, holds the same keys' `nll_gold` per model; its gap is reported alongside.
    """
    keys = sorted(
        k for k, v in cells.items() if small in v and large in v and (benchmark is None or k[0] == benchmark)
    )
    if not keys:
        return {"benchmark": benchmark or "all", "small": small, "large": large, "n_turns": 0, "n_conv": 0}
    s = np.array([cells[k][small] for k in keys])
    g = np.array([cells[k][large] for k in keys])
    d = g - s
    conv = np.array([f"{k[0]}/{k[1]}" for k in keys])
    groups = [np.flatnonzero(conv == c) for c in np.unique(conv)]

    lo, hi = _conv_bootstrap(d, groups, n_boot, seed)
    tie = np.isclose(d, 0.0)
    oracle = np.maximum(s, g)
    out = {
        "benchmark": benchmark or "all",
        "small": small,
        "large": large,
        "n_turns": len(keys),
        "n_conv": len(groups),
        "mean_small": float(s.mean()),
        "mean_large": float(g.mean()),
        "diff": float(d.mean()),
        "diff_ci95": [float(lo), float(hi)],
        "significant": bool(lo > 0 or hi < 0),
        "win": float((~tie & (d > 0)).mean()),
        "tie": float(tie.mean()),
        "loss": float((~tie & (d < 0)).mean()),
        "oracle": float(oracle.mean()),
        "headroom_over_large": float(oracle.mean() - g.mean()),
    }
    nk = [k for k in keys if nll and small in nll.get(k, {}) and large in nll.get(k, {})]
    if nk:
        nd = np.array([nll[k][small] - nll[k][large] for k in nk])
        nconv = np.array([f"{k[0]}/{k[1]}" for k in nk])
        ngroups = [np.flatnonzero(nconv == c) for c in np.unique(nconv)]
        nlo, nhi = _conv_bootstrap(nd, ngroups, n_boot, seed)
        out |= {
            "nll_gap": float(nd.mean()),
            "nll_gap_ci95": [nlo, nhi],
            "nll_larger_better": float((nd > 0).mean()),
        }
    return out


def analyze(cfg, out_dir: Path, split: str) -> list[dict]:
    present = [m for m in cfg["models"] if out_file(out_dir, split, m).exists()]
    missing = [m for m in cfg["models"] if m not in present]
    if missing:
        log.warning("[gap] %s: no output yet for %s -- comparing the rest", split, missing)
    paths = [out_file(out_dir, split, m) for m in present]
    cells, nll = load_scores(paths), load_scores(paths, "nll_gold")
    ordered = sorted(present, key=lambda m: MODEL_RANK.get(m, 0))
    n_boot, seed = int(cfg.get("bootstrap", 2000)), int(cfg["seed"])
    rows = [
        {**compare(cells, a, b, bench, n_boot, seed, nll), "split": split}
        for a, b in combinations(ordered, 2)
        for bench in [*cfg["benchmarks"], None]
    ]

    out = out_dir / f"gap_summary_{split}.json"
    meta = run_meta(f"{cfg.name}.yaml", cfg.sha256, seed, notes=f"split={split}; models compared: {ordered}")
    out.write_text(json.dumps({"meta": meta.model_dump(), "rows": rows}, indent=1))
    print(
        f"\n[{split}] {'pair':<20} {'bench':<6} {'n_conv':>6} {'small':>6} {'large':>6} "
        f"{'F1 diff [95% CI]':>22} {'win/tie/loss':>15} {'headroom':>8} {'NLL gap':>8}"
    )
    for r in rows:
        if not r["n_turns"]:
            continue
        pair = f"{r['small']} -> {r['large']}".replace("llama-", "")
        lo, hi = r["diff_ci95"]
        ci = f"{r['diff']:+.3f} [{lo:+.3f},{hi:+.3f}]" + ("*" if r["significant"] else " ")
        wtl = f"{r['win']:.0%}/{r['tie']:.0%}/{r['loss']:.0%}"
        means = f"{r['mean_small']:>6.3f} {r['mean_large']:>6.3f}"
        ng = f"{r['nll_gap']:+.3f}" if "nll_gap" in r else "--"
        print(
            f"{'':<{len(split) + 3}}{pair:<20} {r['benchmark']:<6} {r['n_conv']:>6} {means} "
            f"{ci:>22} {wtl:>15} {r['headroom_over_large']:>+8.3f} {ng:>8}"
        )
    print("* the 95% conversation-bootstrap interval excludes 0. 'all' pools benchmarks: read per benchmark.")
    print(f"-> {out}")
    return rows


# ------------------------------------------------------------------------------------ rescore


def read_rows(path: Path) -> tuple[dict | None, list[dict]]:
    """A probe output file's RunMeta (or None) and its rows."""
    meta, rows = None, []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        obj = json.loads(line)
        if META_KEY in obj:
            meta = obj[META_KEY]
        else:
            rows.append(obj)
    return meta, rows


def rescore(cfg, src_dir: Path, split: str, dst_dir: Path) -> dict[str, dict]:
    """Recompute every stored reply's `task_score` with the CURRENT scorer; no GPU, no model.

    Generation is the expensive part and every row keeps its reply, so a scorer fix needs only
    this (2026-11-29: the ConvFinQA scorer lost its 1% tolerance after a probe had run with it).
    Rows are copied to `dst_dir` unchanged but for `task_score`, the old value kept beside it as
    `task_score_original`, under a RunMeta naming the source file and its provenance. A benchmark
    whose conversations cannot be loaded here keeps its stored scores, with a warning. Returns,
    per model, how many turns the new scorer flipped each way.
    """
    benches: dict[str, object] = {}
    convs: dict[tuple[str, str], Conversation] = {}
    report: dict[str, dict] = {}
    for slug in cfg["models"]:
        src = out_file(src_dir, split, slug)
        if not src.exists():
            continue
        src_meta, rows = read_rows(src)
        for name in sorted({r["benchmark"] for r in rows} - set(benches)):
            try:
                benches[name] = load_benchmark(name, split=split)
                convs.update({(name, c.conv_id): c for c in benches[name]})
            except (FileNotFoundError, NotImplementedError, KeyError) as e:
                benches[name] = None
                log.warning("[gap] %s: not rescored, stored scores kept (%s)", name, e)
        flips = {"1->0": 0, "0->1": 0, "kept": 0, "unmatched": 0}
        out = []
        for r in rows:
            old = r.get("task_score")
            bench = benches.get(r["benchmark"])
            conv = convs.get((r["benchmark"], r["conv_id"]))
            if bench is None:
                flips["kept"] += 1
                new = old
            elif conv is None:
                flips["unmatched"] += 1  # not in this split's conversations: dropped, said loudly
                continue
            else:
                new = bench.scorer(conv, int(r["turn_idx"]), r["output"])
                if old is not None and new is not None and old != new:
                    flips["1->0" if new < old else "0->1"] += 1
            out.append({**r, "task_score": new, "task_score_original": old})
        if flips["unmatched"]:
            log.warning(
                "[gap] %s / %s: %d rows match no %s conversation -- dropped",
                slug,
                split,
                flips["unmatched"],
                split,
            )
        src_note = {
            k: (src_meta or {}).get(k)
            for k in ("git_sha", "git_dirty", "config_sha256", "created_utc", "notes")
        }
        meta = run_meta(
            f"{cfg.name}.yaml",
            cfg.sha256,
            int(cfg["seed"]),
            notes=f"rescored from {src} with this commit's scorers; source: {json.dumps(src_note)}",
        )
        dst = out_file(dst_dir, split, slug)
        dst.parent.mkdir(parents=True, exist_ok=True)
        with dst.open("w", encoding="utf-8") as fh:
            fh.write(json.dumps({META_KEY: meta.model_dump()}) + "\n")
            for r in out:
                fh.write(json.dumps(r) + "\n")
        report[slug] = {"turns": len(out), **flips}
        log.info("[gap] rescored %s / %s: %s -> %s", slug, split, report[slug], dst)
    return report


# ---------------------------------------------------------------------------------------- main


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default="gap_probe")
    ap.add_argument("--model", default=None, help="generate for this model only (no analysis)")
    ap.add_argument("--splits", default=None, help="comma-separated; defaults to the config's")
    ap.add_argument("--analyze-only", action="store_true")
    ap.add_argument(
        "--rescore",
        action="store_true",
        help="no generation: rescore the stored replies with the current scorers into <out>/rescored/, "
        "then analyse that copy (the originals are untouched)",
    )
    ap.add_argument("--force", action="store_true", help="regenerate a model whose output exists")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    cfg = load_config(args.config)
    out_dir = cfg.out_path()
    splits = args.splits.split(",") if args.splits else list(cfg["splits"])
    if args.rescore:
        for sp in splits:
            rescore(cfg, out_dir, sp, out_dir / "rescored")
            analyze(cfg, out_dir / "rescored", sp)
        return 0
    if args.model:
        if args.model not in MODEL_SLUGS:
            raise SystemExit(f"unknown model {args.model!r}; known: {sorted(MODEL_SLUGS)}")
        todo = [sp for sp in splits if args.force or not out_file(out_dir, sp, args.model).exists()]
        if todo:
            generate(cfg, args.model, out_dir, todo)
        return 0
    if not args.analyze_only:
        for slug in cfg["models"]:
            if all(out_file(out_dir, sp, slug).exists() for sp in splits) and not args.force:
                log.info("[gap] %s already done for %s -- skipping (--force to redo)", slug, splits)
                continue
            # A fresh process per model: vLLM does not hand its GPU memory back within a process.
            cmd = [sys.executable, "-m", "kvroute.labels.gap_probe", "--config", args.config, "--model", slug]
            cmd += ["--splits", ",".join(splits)] + (["--force"] if args.force else [])
            if subprocess.run(cmd).returncode != 0:
                log.error("[gap] %s failed -- analysing what exists", slug)
    for sp in splits:
        analyze(cfg, out_dir, sp)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
