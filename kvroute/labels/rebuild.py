"""How much of a translated cache to rebuild, and which part: the report (added 2026-11-29).

A handoff can translate the whole history (`translated`), let the target recompute the last N
tokens (`hybrid_N`: HOW MUCH), or recompute one part of it (`recompute_S`: WHICH PART -- the
document, the dialogue, or a segment such as ConvFinQA's table). `cold` recomputes everything and
`nohist` drops the history. This table puts every one of them on the same two axes, quality and
cost, judged per turn against `cold` on the same target, so it needs no capability gap between the
models: it measures what translation loses and what recomputation buys back.

Per benchmark and condition, over the `src`-rollout turns that have a `cold` record:

  rebuilt      share of the history the target recomputed itself: (prefill_tokens - prompt
               tokens) / history_tokens. 0 for `translated`, N/H for `hybrid_N`, 1 for `cold`.
  ttft_vs_cold median per-turn TTFT ratio to `cold` on the same turn: the cost side.
  acc          mean task score; `drop` is cold's minus this, turn by turn.
  kl           mean KL(cold || condition) over the first response tokens; `dnll` the mean ΔNLL of
               the gold answer against cold.
  closed_acc / closed_nll
               share of the nohist -> cold gap this handoff closes, on accuracy and on gold NLL,
               over the turns where nohist, cold and the condition all exist (CLAUDE.md's measure
               for reporting a handoff). 1 is as good as cold, 0 no better than dropping the history.

    python -m kvroute.labels.rebuild 'kvroute/data/recompute/labels_recompute_*.src*.jsonl' \
        --out kvroute/data/recompute/rebuild
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import logging
import statistics
from collections import defaultdict
from pathlib import Path

from kvroute.provenance import read_jsonl, read_meta, run_meta
from kvroute.schema import TurnRecord

log = logging.getLogger("kvroute.labels.rebuild")


def _order(cond: str) -> tuple:
    """nohist, translated, hybrid_N by N, recompute_S by name, then cold: least to most rebuilt."""
    if cond == "nohist":
        return (0, 0, "")
    if cond == "translated":
        return (1, 0, "")
    if cond.startswith("hybrid_"):
        return (2, int(cond.split("_")[1]), "")
    if cond.startswith("recompute_"):
        return (3, 0, cond)
    if cond == "cold":
        return (4, 0, "")
    return (5, 0, cond)


def collect(paths) -> dict[tuple, dict[str, TurnRecord]]:
    """(benchmark, conv_id, turn_idx, src, tgt) -> {condition: record}, src rollout only."""
    turns: dict[tuple, dict[str, TurnRecord]] = defaultdict(dict)
    for p in paths:
        for r in read_jsonl(p):
            if r.rollout == "src":
                turns[(r.benchmark, r.conv_id, r.turn_idx, r.src_model, r.tgt_model)][r.condition] = r
    return dict(turns)


def rebuilt_share(r: TurnRecord) -> float | None:
    """Share of the history the target recomputed itself; None where that is not defined."""
    if r.condition == "nohist" or not r.history_tokens or r.prefill_tokens is None:
        return None
    prompt = float((r.features or {}).get("prompt_tokens", 0.0))
    return min(max((r.prefill_tokens - prompt) / r.history_tokens, 0.0), 1.0)


def _mean(xs) -> float | None:
    xs = [float(x) for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def _closed(cond: float | None, cold: float | None, floor: float | None) -> float | None:
    if None in (cond, cold, floor) or cold == floor:
        return None
    return (cond - floor) / (cold - floor)


def summarise(turns: dict[tuple, dict[str, TurnRecord]]) -> list[dict]:
    out = []
    for bench in sorted({k[0] for k in turns}):
        b_turns = [t for k, t in turns.items() if k[0] == bench and "cold" in t]
        conds = sorted({c for t in b_turns for c in t}, key=_order)
        for cond in conds:
            rows = [(t[cond], t["cold"]) for t in b_turns if cond in t]
            trio = [(t[cond], t["cold"], t["nohist"]) for t in b_turns if cond in t and "nohist" in t]
            ratios = [r.ttft_ms / c.ttft_ms for r, c in rows if c.ttft_ms and r.ttft_ms is not None]
            acc_c = _mean(r.task_score for r, _, _ in trio)
            nll_c = _mean(r.nll_gold for r, _, _ in trio)
            out.append(
                {
                    "benchmark": bench,
                    "condition": cond,
                    "n_turns": len(rows),
                    "n_conv": len({r.conv_id for r, _ in rows}),
                    "rebuilt": _mean(rebuilt_share(r) for r, _ in rows),
                    "ttft_ms": _mean(r.ttft_ms for r, _ in rows),
                    "ttft_vs_cold": statistics.median(ratios) if ratios else None,
                    "acc": _mean(r.task_score for r, _ in rows),
                    "drop": _mean(
                        (c.task_score - r.task_score)
                        for r, c in rows
                        if r.task_score is not None and c.task_score is not None
                    ),
                    "kl": _mean(r.kl_cold_vs_cond for r, _ in rows),
                    "dnll": _mean(r.delta_nll_gold for r, _ in rows),
                    "closed_acc": _closed(
                        acc_c,
                        _mean(c.task_score for _, c, _ in trio),
                        _mean(n.task_score for _, _, n in trio),
                    ),
                    "closed_nll": _closed(
                        None if nll_c is None else -nll_c,
                        None if (x := _mean(c.nll_gold for _, c, _ in trio)) is None else -x,
                        None if (y := _mean(n.nll_gold for _, _, n in trio)) is None else -y,
                    ),
                }
            )
    return out


def _f(x, pct=False, digits=3) -> str:
    if x is None:
        return "--"
    return f"{100 * x:.1f}" if pct else f"{x:.{digits}f}"


def render(summary: list[dict]) -> str:
    head = (
        f"{'benchmark':<10}{'condition':<20}{'turns':>6}  {'rebuilt':>7} {'TTFT/cold':>9}  "
        f"{'acc':>5} {'drop':>6}  {'KL':>6} {'dNLL':>6}  {'closed acc':>10} {'closed NLL':>10}"
    )
    lines = [head, "-" * len(head)]
    for r in summary:
        rebuilt, ratio = _f(r["rebuilt"], pct=True), _f(r["ttft_vs_cold"], digits=2)
        acc, drop = _f(r["acc"], pct=True), _f(r["drop"], pct=True)
        c_acc, c_nll = _f(r["closed_acc"], pct=True), _f(r["closed_nll"], pct=True)
        lines.append(
            f"{r['benchmark']:<10}{r['condition']:<20}{r['n_turns']:>6}  {rebuilt:>7} {ratio:>9}  "
            f"{acc:>5} {drop:>6}  {_f(r['kl']):>6} {_f(r['dnll']):>6}  {c_acc:>10} {c_nll:>10}"
        )
    lines += [
        "",
        "rebuilt: % of the history the target recomputed. TTFT/cold: median per-turn ratio. acc, drop in "
        "points; closed: % of the nohist -> cold gap closed (100 = as good as cold).",
    ]
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("records", nargs="+", help="TurnRecord JSONL paths or globs")
    ap.add_argument("--out", default=None, help="write the summary CSV + JSON here (stem)")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    paths = sorted({p for pat in args.records for p in glob.glob(pat)})
    paths = [p for p in paths if ".dryrun." not in Path(p).name]  # a dry run's decodes are cut short
    if not paths:
        raise SystemExit(f"no record files matched {args.records} (dry runs excluded)")
    summary = summarise(collect(paths))
    if not summary:
        raise SystemExit("no src-rollout turn with a cold record")
    print(render(summary))
    if args.out:
        stem = Path(args.out)
        stem.parent.mkdir(parents=True, exist_ok=True)
        with stem.with_suffix(".csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(summary[0]))
            w.writeheader()
            w.writerows(summary)
        metas = {p: m.model_dump() if (m := read_meta(p)) else None for p in paths}
        names = sorted({m["config_name"] for m in metas.values() if m})
        from kvroute.config import load_config

        seed = int(load_config("base")["seed"])
        meta = run_meta("+".join(names) or "unknown", "see sources", seed, notes="labels/rebuild.py")
        stem.with_suffix(".json").write_text(
            json.dumps({"meta": meta.model_dump(), "sources": metas, "summary": summary}, indent=2),
            encoding="utf-8",
        )
        log.info("wrote %s.csv and %s.json", stem, stem)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
