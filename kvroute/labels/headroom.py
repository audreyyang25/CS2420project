"""Is there anything for a per-turn router to learn? Oracle vs best fixed strategy, from records.

    python -m kvroute.labels.headroom 'kvroute/data/recompute/labels_retrieved_*.src.jsonl' \\
        --candidates hybrid_64,recompute_retrieved --select-by kl \\
        --out archive/preliminary/results/headroom_retrieved

Written 2026-12-01. The question for a router that picks, turn by turn, how to repair a translated
cache (recency `hybrid_64`, BM25 `recompute_retrieved`, ...): if the best SINGLE strategy per
benchmark is already as good as choosing the best strategy on every turn, a router has nothing to
learn, and "use X on this benchmark" is the whole result.

Per benchmark, over the src-rollout turns where every candidate has a record:
  fixed    the candidate with the lowest mean of the selection metric, used on every turn (a
           per-BENCHMARK rule, which a router must beat to be worth anything)
  oracle   on each turn, the candidate with the lowest selection metric (an upper bound: it reads
           the outcome)
  headroom fixed minus oracle on each metric, paired by turn, with a 95% conversation-bootstrap
           interval; positive = room for a router
  wins     the share of turns each candidate is the oracle's choice

Metrics, all lower-is-better and all against `cold` on the same turn: `drop` (score_drop, points),
`kl` (kl_cold_vs_cond) and `dnll` (delta_nll_gold).

Two biases, both making the oracle look better than a router could be:
- **Selection on noise.** Choosing by a metric and scoring by the same metric rewards whichever
  candidate's noise happened to be low. So the oracle is reported on all three metrics; headroom
  that shows only on the metric it was chosen by is mostly noise. Choosing by `kl` and reading
  `drop` is the honest view. KL differences under `--tie-kl` (default 1e-3, the bf16 noise floor,
  labels.validate.KL_NOISE_FLOOR) count as ties, and a tie goes to the first candidate listed.
- **Score ties.** `drop` is 0 on most turns, so choosing by `drop` is mostly ties. Prefer `kl` or
  `dnll` for selection.

CPU only: it reads records and nothing else.
"""

from __future__ import annotations

import argparse
import glob
import json
import logging
from collections import Counter
from pathlib import Path

from kvroute.labels.rebuild import collect, conv_bootstrap_ci

log = logging.getLogger("kvroute.labels.headroom")

METRICS = {"drop": "score_drop", "kl": "kl_cold_vs_cond", "dnll": "delta_nll_gold"}


def _value(rec, metric: str) -> float | None:
    v = getattr(rec, METRICS[metric], None)
    if v is None:
        return None
    return 100.0 * float(v) if metric == "drop" else float(v)


def choose(by: dict, candidates: list[str], select_by: str, tie_kl: float = 1e-3) -> str | None:
    """The candidate with the lowest `select_by` on this turn; None if any is missing it. KL
    differences within `tie_kl` of the best are ties, and ties go to the earliest candidate."""
    vals = [_value(by[c], select_by) for c in candidates]
    if any(v is None for v in vals):
        return None
    best = min(vals)
    tol = tie_kl if select_by == "kl" else 1e-12
    return next(c for c, v in zip(candidates, vals, strict=True) if v <= best + tol)


def analyse(turns: dict, candidates: list[str], select_by: str = "kl", tie_kl: float = 1e-3) -> list[dict]:
    """One summary per benchmark: candidate means, the best fixed candidate, the oracle, headroom."""
    out = []
    for bench in sorted({k[0] for k in turns}):
        rows = []
        for key, by in sorted(turns.items()):
            if key[0] != bench or not set(candidates) <= set(by):
                continue
            pick = choose(by, candidates, select_by, tie_kl)
            if pick is None:
                continue
            rows.append((key[1], by, pick))
        if not rows:
            continue
        means = {}
        for c in candidates:
            for m in METRICS:
                v = [_value(by[c], m) for _, by, _ in rows]
                v = [x for x in v if x is not None]
                means[(c, m)] = sum(v) / len(v) if v else None
        fixed = min(candidates, key=lambda c: means[(c, select_by)])
        s = {
            "benchmark": bench,
            "n_turns": len(rows),
            "n_conv": len({conv for conv, _, _ in rows}),
            "select_by": select_by,
            "fixed": fixed,
            "wins": {c: n / len(rows) for c, n in Counter(p for _, _, p in rows).items()},
            "means": {f"{c}|{m}": v for (c, m), v in means.items()},
        }
        for m in METRICS:
            pairs = []
            for conv, by, pick in rows:
                a, b = _value(by[fixed], m), _value(by[pick], m)
                if a is not None and b is not None:
                    pairs.append((conv, a - b))
            if not pairs:
                continue
            lo, hi = conv_bootstrap_ci(pairs)
            s[f"oracle_{m}"] = means[(fixed, m)] - sum(d for _, d in pairs) / len(pairs)
            s[f"headroom_{m}"] = sum(d for _, d in pairs) / len(pairs)
            s[f"headroom_{m}_lo"], s[f"headroom_{m}_hi"] = lo, hi
        out.append(s)
    return out


def render(summary: list[dict], candidates: list[str]) -> str:
    if not summary:
        return "no turns with every candidate"
    sel = summary[0]["select_by"]
    lines = [f"candidates: {', '.join(candidates)}; the oracle chooses each turn by {sel}", ""]
    for s in summary:
        wins = ", ".join(f"{c} {s['wins'].get(c, 0):.0%}" for c in candidates)
        lines.append(
            f"{s['benchmark']}: {s['n_turns']} turns, {s['n_conv']} conversations; "
            f"best fixed = {s['fixed']}; oracle picks {wins}"
        )
        lines.append(f"  {'':22} {'drop (pts)':>12} {'kl':>9} {'dnll':>9}")
        for c in candidates:
            vals = [s["means"].get(f"{c}|{m}") for m in METRICS]
            lines.append(f"  {c:22} " + " ".join(_fmt(v, w) for v, w in zip(vals, (12, 9, 9), strict=True)))
        lines.append(
            f"  {'per-turn oracle':22} "
            + " ".join(_fmt(s.get(f"oracle_{m}"), w) for m, w in zip(METRICS, (12, 9, 9), strict=True))
        )
        cells = []
        for m in METRICS:
            h, lo, hi = s.get(f"headroom_{m}"), s.get(f"headroom_{m}_lo"), s.get(f"headroom_{m}_hi")
            cells.append(
                "--"
                if h is None
                else f"{m} {h:+.3f} [{lo:+.3f}, {hi:+.3f}]"
                if lo is not None
                else f"{m} {h:+.3f}"
            )
        lines.append("  headroom (fixed - oracle): " + "; ".join(cells))
        lines.append("")
    return "\n".join(lines)


def _fmt(v, w) -> str:
    return ("--" if v is None else f"{v:.3f}").rjust(w)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("records", nargs="+", help="TurnRecord JSONL paths or globs")
    ap.add_argument("--candidates", required=True, help="comma-separated conditions to choose among")
    ap.add_argument("--select-by", choices=sorted(METRICS), default="kl")
    ap.add_argument("--tie-kl", type=float, default=1e-3)
    ap.add_argument("--out", default=None, help="write <stem>.json and <stem>.txt")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    paths = sorted({p for pat in args.records for p in glob.glob(pat)})
    paths = [p for p in paths if ".dryrun." not in Path(p).name]
    if not paths:
        raise SystemExit(f"no records match {args.records}")
    candidates = [c.strip() for c in args.candidates.split(",") if c.strip()]
    summary = analyse(collect(paths), candidates, args.select_by, args.tie_kl)
    text = render(summary, candidates)
    print(text)
    if args.out:
        from kvroute.provenance import read_meta, run_meta

        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        meta = run_meta(
            "headroom",
            "",
            0,
            notes=f"labels.headroom over {len(paths)} file(s); candidates {candidates}; select by "
            f"{args.select_by}; tie_kl {args.tie_kl}; sources' git_sha: "
            f"{sorted({getattr(read_meta(p), 'git_sha', '?') for p in paths})}",
        )
        out.with_suffix(".json").write_text(
            json.dumps({"meta": meta.model_dump(), "summary": summary}, indent=1)
        )
        out.with_suffix(".txt").write_text(text + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
