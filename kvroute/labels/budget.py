"""Selectors across budgets: accuracy and TTFT against the share of the history rebuilt.

`labels/rebuild.py` compares handoffs within one study, so at one budget. Each budget is its own
study (`labels_sweep{02,05,10,20}_*`, `labels_test{05,20}_*`), but every study labels the same
conversations with the same rollout, so their records pair by turn. This names each condition
`<condition>@<study>` and asks the questions one budget cannot:

  * the curve: per benchmark, selector and budget, the loss against cold (points), KL, median
    TTFT / cold and the selector's own time;
  * "does b at a smaller budget match a at a larger one":
    `--compare recompute_rare@sweep20:recompute_predicted@sweep05`,
    paired by turn with a conversation-bootstrap interval (rebuild.compare).

Each study's own cold is its reference (they are identical across studies: same turns, greedy).

    python -m kvroute.labels.budget \\
        --study sweep02='R/labels_sweep02_*.src.jsonl' --study sweep05='R/labels_sweep05_*.src.jsonl' \\
        --compare recompute_rare@sweep20:recompute_predicted@sweep05 --out results/budget_dev
"""

from __future__ import annotations

import argparse
import glob
import json
import statistics
from collections import defaultdict
from pathlib import Path

from kvroute.labels.rebuild import _mean, collect, compare, conv_bootstrap_ci, rebuilt_share, render_compare

SEP = "@"


def merge(studies: dict[str, list[str]]) -> dict[tuple, dict]:
    """turn key -> {"<condition>@<study>": record}. `studies`: name -> record paths."""
    turns: dict[tuple, dict] = defaultdict(dict)
    for name, paths in studies.items():
        for key, conds in collect(paths).items():
            for cond, rec in conds.items():
                turns[key][f"{cond}{SEP}{name}"] = rec
    return dict(turns)


def curve(turns: dict[tuple, dict]) -> list[dict]:
    """One row per benchmark x condition@study: loss vs that study's cold, KL, TTFT / cold, selector time."""
    rows: dict[tuple, dict] = defaultdict(lambda: defaultdict(list))
    for key, conds in turns.items():
        bench, conv = key[0], key[1]
        for label, r in conds.items():
            cond, study = label.rsplit(SEP, 1)
            cold = conds.get(f"cold{SEP}{study}")
            if cold is None:
                continue
            d = rows[(bench, study, cond)]
            if r.task_score is not None and cold.task_score is not None:
                d["drop"].append((conv, cold.task_score - r.task_score))
            if r.kl_cold_vs_cond is not None:
                d["kl"].append(r.kl_cold_vs_cond)
            if r.ttft_ms and cold.ttft_ms:
                d["ratio"].append(r.ttft_ms / cold.ttft_ms)
                d["ttft"].append(r.ttft_ms)
            d["sel"].append(float((r.features or {}).get("selector_ms", 0.0)))
            if (s := rebuilt_share(r)) is not None:
                d["rebuilt"].append(s)
    out = []
    for (bench, study, cond), d in sorted(rows.items()):
        lo, hi = conv_bootstrap_ci(d["drop"])
        out.append(
            {
                "benchmark": bench,
                "study": study,
                "condition": cond,
                "n_turns": len(d["drop"]),
                "rebuilt": _mean(d["rebuilt"]),
                "loss": _mean(v for _, v in d["drop"]),
                "loss_lo": lo,
                "loss_hi": hi,
                "kl": _mean(d["kl"]),
                "ttft_ms": statistics.median(d["ttft"]) if d["ttft"] else None,
                "ttft_vs_cold": statistics.median(d["ratio"]) if d["ratio"] else None,
                "selector_ms": statistics.median(d["sel"]) if d["sel"] else None,
            }
        )
    return out


def render(rows: list[dict]) -> str:
    def f(x, scale=1.0, fmt="{:.1f}"):
        return "--" if x is None else fmt.format(x * scale)

    head = (
        f"{'benchmark':<10}{'condition':<22}{'study':<9}{'turns':>6}{'rebuilt':>8}  "
        f"{'loss':>6} {'[95% CI]':<14}{'KL':>7}{'TTFT':>8}{'/cold':>7}{'select':>8}"
    )
    lines = [head, "-" * len(head)]
    for r in rows:
        ci = "" if r["loss_lo"] is None else f"[{r['loss_lo'] * 100:.1f},{r['loss_hi'] * 100:.1f}]"
        lines.append(
            f"{r['benchmark']:<10}{r['condition'].removeprefix('recompute_'):<22}{r['study']:<9}"
            f"{r['n_turns']:>6}{f(r['rebuilt'], 100):>7}%  {f(r['loss'], 100):>6} {ci:<14}"
            f"{f(r['kl'], fmt='{:.3f}'):>7}{f(r['ttft_ms'], fmt='{:.0f}'):>6}ms"
            f"{f(r['ttft_vs_cold'], fmt='{:.2f}'):>7}"
            f"{f(r['selector_ms'], fmt='{:.0f}'):>6}ms"
        )
    lines += [
        "",
        "loss: points below cold (accuracy), 95% CI resampling conversations.",
        "TTFT: median ms, and the median per-turn ratio to cold; it includes the selector's own time",
        "where the study timed it (select: median ms).",
    ]
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--study", action="append", required=True, help="NAME=GLOB of one study's records")
    ap.add_argument("--compare", action="append", default=[], help="A:B, each '<condition>@<study>'")
    ap.add_argument("--out", default=None, help="write <stem>.csv/.json/.txt")
    args = ap.parse_args(argv)

    studies = {}
    for spec in args.study:
        name, _, pattern = spec.partition("=")
        paths = sorted(p for p in glob.glob(pattern) if not p.endswith(".dryrun.jsonl"))
        if not name or not paths:
            raise SystemExit(f"--study {spec!r}: no records match")
        studies[name] = paths
    turns = merge(studies)
    rows = curve(turns)
    text = render(rows)
    comps = []
    for spec in args.compare:
        a, _, b = spec.partition(":")
        comps += compare(turns, a, b)
    if comps:
        text += "\n\n" + render_compare(comps)
    print(text)
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        import csv

        with open(out.with_suffix(".csv"), "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        meta = {"studies": studies}
        try:
            from kvroute.provenance import run_meta

            meta["run"] = run_meta("budget", "", 0).model_dump()
        except Exception as exc:  # a laptop mismatch must not lose the report
            meta["run_error"] = str(exc)
        out.with_suffix(".json").write_text(
            json.dumps({"meta": meta, "curve": rows, "compare": comps}, indent=1)
        )
        out.with_suffix(".txt").write_text(text + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
