"""The capability-gap probe: does a larger model answer the same turns better?

Every model answers every turn of the configured test conversations from the benchmark's GOLD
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

    python -m kvroute.labels.gap_probe --config gap_probe                   # all models, then table
    python -m kvroute.labels.gap_probe --config gap_probe --model llama-3.1-70b
    python -m kvroute.labels.gap_probe --config gap_probe --analyze-only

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


def out_file(out_dir: Path, slug: str) -> Path:
    return out_dir / f"gap_{slug}.jsonl"


# ---------------------------------------------------------------------------------- generation


def generate(cfg, slug: str, out_dir: Path) -> Path:
    """One model answers every gold-history turn; one JSON row per turn, RunMeta first."""
    from vllm import LLM, SamplingParams  # GPU host only; the analysis must not need it

    convs, scorers = [], {}
    for name in cfg["benchmarks"]:
        bench = load_benchmark(name, split=cfg.get("split"), limit=cfg.get("limit"))
        scorers[name] = bench.scorer
        convs.extend(bench)
    items = [(c, t, msgs) for c in convs for t, msgs in gold_prompts(c)]
    log.info("[gap] %s: %d conversations, %d turns", slug, len(convs), len(items))

    llm = LLM(
        model=MODEL_SLUGS[slug],
        max_model_len=int(cfg.get("max_model_len", 8192)),
        gpu_memory_utilization=float(cfg.get("gpu_memory_utilization", 0.90)),
        seed=int(cfg["seed"]),
    )
    params = SamplingParams(temperature=0.0, max_tokens=int(cfg.get("max_new_tokens", 128)))
    t0 = time.perf_counter()
    outs = llm.chat([m for _, _, m in items], params, use_tqdm=True)
    gen_s = time.perf_counter() - t0

    path = out_file(out_dir, slug)
    path.parent.mkdir(parents=True, exist_ok=True)
    note = f"model={slug}; gold history; greedy; {len(items)} turns in {gen_s:.0f}s"
    if slug == "llama-3.1-70b":
        note += "; FP8 weights (RedHatAI compressed-tensors)"
    meta = run_meta(f"{cfg.name}.yaml", cfg.sha256, int(cfg["seed"]), notes=note)
    with path.open("w", encoding="utf-8") as fh:
        fh.write(json.dumps({META_KEY: meta.model_dump()}) + "\n")
        for (conv, t, _), o in zip(items, outs, strict=True):
            text = o.outputs[0].text
            row = {
                "benchmark": conv.benchmark,
                "conv_id": conv.conv_id,
                "turn_idx": t,
                "model": slug,
                "output": text,
                "task_score": scorers[conv.benchmark](conv, t, text),
            }
            fh.write(json.dumps(row) + "\n")
    log.info("[gap] %s -> %s (%.0f s of generation)", slug, path, gen_s)
    return path


# ------------------------------------------------------------------------------------ analysis


def load_scores(paths) -> dict[tuple[str, str, int], dict[str, float]]:
    """(benchmark, conv_id, turn_idx) -> {model: task_score}, unscored turns dropped."""
    cells: dict[tuple[str, str, int], dict[str, float]] = defaultdict(dict)
    for p in paths:
        with Path(p).open(encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                row = json.loads(line)
                if META_KEY in row or row.get("task_score") is None:
                    continue
                cells[(row["benchmark"], row["conv_id"], int(row["turn_idx"]))][row["model"]] = float(
                    row["task_score"]
                )
    return dict(cells)


def compare(cells, small: str, large: str, benchmark: str | None, n_boot: int = 2000, seed: int = 0) -> dict:
    """The gap between two models on the turns both answered (one benchmark, or all if None)."""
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

    # Conversation bootstrap: resample whole conversations, so a passage's correlated turns move
    # together. The interval is on the mean per-turn difference, matching `diff`.
    rng = np.random.default_rng(seed)
    boot = np.empty(n_boot)
    for b in range(n_boot):
        idx = np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
        boot[b] = d[idx].mean()
    lo, hi = np.quantile(boot, [0.025, 0.975])
    tie = np.isclose(d, 0.0)
    oracle = np.maximum(s, g)
    return {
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


def analyze(cfg, out_dir: Path) -> list[dict]:
    present = [m for m in cfg["models"] if out_file(out_dir, m).exists()]
    missing = [m for m in cfg["models"] if m not in present]
    if missing:
        log.warning("[gap] no output yet for %s -- comparing the rest", missing)
    cells = load_scores([out_file(out_dir, m) for m in present])
    ordered = sorted(present, key=lambda m: MODEL_RANK.get(m, 0))
    n_boot, seed = int(cfg.get("bootstrap", 2000)), int(cfg["seed"])
    rows = [
        compare(cells, a, b, bench, n_boot, seed)
        for a, b in combinations(ordered, 2)
        for bench in [*cfg["benchmarks"], None]
    ]

    out = out_dir / "gap_summary.json"
    meta = run_meta(f"{cfg.name}.yaml", cfg.sha256, seed, notes=f"models compared: {ordered}")
    out.write_text(json.dumps({"meta": meta.model_dump(), "rows": rows}, indent=1))
    print(
        f"\n{'pair':<28} {'bench':<6} {'n_conv':>6} {'small':>6} {'large':>6} {'diff [95% CI]':>22} "
        f"{'win/tie/loss':>15} {'headroom':>8}"
    )
    for r in rows:
        if not r["n_turns"]:
            continue
        pair = f"{r['small']} -> {r['large']}".replace("llama-", "")
        lo, hi = r["diff_ci95"]
        ci = f"{r['diff']:+.3f} [{lo:+.3f},{hi:+.3f}]" + ("*" if r["significant"] else " ")
        wtl = f"{r['win']:.0%}/{r['tie']:.0%}/{r['loss']:.0%}"
        means = f"{r['mean_small']:>6.3f} {r['mean_large']:>6.3f}"
        print(
            f"{pair:<28} {r['benchmark']:<6} {r['n_conv']:>6} {means} "
            f"{ci:>22} {wtl:>15} {r['headroom_over_large']:>+8.3f}"
        )
    print("* the 95% conversation-bootstrap interval excludes 0. 'all' pools benchmarks: read per benchmark.")
    print(f"-> {out}")
    return rows


# ---------------------------------------------------------------------------------------- main


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default="gap_probe")
    ap.add_argument("--model", default=None, help="generate for this model only (no analysis)")
    ap.add_argument("--analyze-only", action="store_true")
    ap.add_argument("--force", action="store_true", help="regenerate a model whose output exists")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    cfg = load_config(args.config)
    out_dir = cfg.out_path()
    if args.model:
        if args.model not in MODEL_SLUGS:
            raise SystemExit(f"unknown model {args.model!r}; known: {sorted(MODEL_SLUGS)}")
        generate(cfg, args.model, out_dir)
        return 0
    if not args.analyze_only:
        for slug in cfg["models"]:
            if out_file(out_dir, slug).exists() and not args.force:
                log.info("[gap] %s already done -- skipping (--force to redo)", slug)
                continue
            # A fresh process per model: vLLM does not hand its GPU memory back within a process.
            cmd = [sys.executable, "-m", "kvroute.labels.gap_probe", "--config", args.config, "--model", slug]
            if subprocess.run(cmd).returncode != 0:
                log.error("[gap] %s failed -- analysing what exists", slug)
    analyze(cfg, out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
