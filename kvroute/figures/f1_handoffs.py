"""Figure F1 (labelled-data version): TTFT by handoff vs. history length, plus quality per handoff.

Reads TurnRecord JSONL and nothing else. Writes, next to each other:

    <out>.pdf / <out>.png    TTFT (ms) vs. history tokens, one line per handoff: the median per
                             log2 history bucket, over a faint scatter of every turn
    <out>_ttft.csv           the plotted points (condition, bucket, n, median, p90)
    <out>_quality.csv        per benchmark x handoff: n, mean F1, mean F1 drop, median KL, % safe
    <out>.json               RunMeta of this figure + the RunMeta of every source file

Every condition comes from the rollout on which it is defined (`labels/run.py::ROLLOUT_CONDITIONS`):
`warm` / `resume_N` from `tgt`, the rest from `src`. `cold` exists on both; the figure uses `src`,
so cold and the handoffs that replace it describe one trajectory.

Timings are results ONLY from a dedicated GPU with no translator offload. The sidecar copies each
source's RunMeta (host, gpu, notes), and a source whose notes mention offload is warned about.

    python -m kvroute.figures.f1_handoffs 'kvroute/data/records/labels_primary_convqa*.jsonl' \\
        --out kvroute/data/figures/f1_handoffs
"""

from __future__ import annotations

import argparse
import csv
import glob
import hashlib
import json
import logging
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

from kvroute.provenance import read_jsonl, read_meta, run_meta

log = logging.getLogger("kvroute.figures.f1_handoffs")

#: Plot order = legend order = fixed hue order (validated palette; see the dataviz skill's
#: references/palette.md). A condition not listed here is drawn in gray, never a generated hue.
ORDER = ["cold", "translated", "hybrid_64", "hybrid_256", "text", "warm", "resume_256", "resume_1024"]
COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#6250d6"]
LABELS = {
    "cold": "cold (re-prefill history)",
    "translated": "translated KV cache",
    "hybrid_64": "translated + last 64 recomputed",
    "hybrid_256": "translated + last 256 recomputed",
    "text": "text summary",
    "warm": "warm (same model)",
    "resume_256": "resume, 256-token gap",
    "resume_1024": "resume, 1024-token gap",
    "nohist": "no history (quality floor)",  # not in ORDER: drawn in gray, as a reference
}
TGT_ONLY = {"warm"}
INK, MUTED, GRID, OTHER = "#0b0b0b", "#52514e", "#e4e3df", "#8a8984"


def _from_rollout(cond: str) -> str:
    return "tgt" if cond in TGT_ONLY or cond.startswith("resume_") else "src"


def load(patterns: list[str]):
    paths = sorted({p for pat in patterns for p in glob.glob(pat) if ".dryrun." not in Path(p).name})
    if not paths:
        raise SystemExit(f"no record files matched {patterns}")
    recs = [
        r for p in paths for r in read_jsonl(p) if r.turn_idx > 0 and r.rollout == _from_rollout(r.condition)
    ]
    if not recs:
        raise SystemExit(f"{len(paths)} file(s) read but no turn >= 1 on its defining rollout")
    return paths, recs


def ttft_table(recs) -> list[dict]:
    """Median and p90 TTFT per condition x log2 history bucket (bucket = 2^floor(log2 H))."""
    groups: dict[tuple[str, int], list[float]] = defaultdict(list)
    for r in recs:
        if r.history_tokens > 0:
            groups[(r.condition, 2 ** int(math.log2(r.history_tokens)))].append(r.ttft_ms)
    return [
        {
            "condition": c,
            "bucket_tokens": b,
            "n": len(v),
            "median_ms": float(np.median(v)),
            "p90_ms": float(np.percentile(v, 90)),
        }
        for (c, b), v in sorted(groups.items())
    ]


def quality_table(recs) -> list[dict]:
    groups: dict[tuple[str, str, str], list] = defaultdict(list)
    for r in recs:
        groups[(r.benchmark, f"{r.src_model}->{r.tgt_model}", r.condition)].append(r)
    order = {c: i for i, c in enumerate(ORDER)}
    out = []
    for (bench, pair, cond), rs in sorted(
        groups.items(), key=lambda kv: (kv[0][0], kv[0][1], order.get(kv[0][2], 99))
    ):

        def mean(xs):
            xs = [x for x in xs if x is not None]
            return float(np.mean(xs)) if xs else None

        kls = [r.kl_cold_vs_cond for r in rs if r.kl_cold_vs_cond is not None]
        safe = [r.is_safe for r in rs if r.is_safe is not None]
        out.append(
            {
                "benchmark": bench,
                "pair": pair,
                "condition": cond,
                "rollout": rs[0].rollout,
                "n_turns": len(rs),
                "n_conv": len({r.conv_id for r in rs}),
                "mean_f1": mean([r.task_score for r in rs]),
                "mean_f1_drop": mean([r.score_drop for r in rs]),
                "median_kl": float(np.median(kls)) if kls else None,
                "pct_safe": 100 * float(np.mean(safe)) if safe else None,
                "median_ttft_ms": float(np.median([r.ttft_ms for r in rs])),
            }
        )
    return out


def plot(recs, table: list[dict], out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.size": 11,
            "axes.edgecolor": MUTED,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.color": GRID,
            "savefig.bbox": "tight",
        }
    )
    present = {r.condition for r in recs}
    conds = [c for c in ORDER if c in present] + sorted(present - set(ORDER))
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    for c in conds:
        color = COLORS[ORDER.index(c)] if c in ORDER else OTHER
        dash = "--" if c == "resume_1024" else "-"
        pts = [(r.history_tokens, r.ttft_ms) for r in recs if r.condition == c and r.history_tokens > 0]
        if pts:
            x, y = zip(*pts, strict=True)
            ax.scatter(x, y, s=8, color=color, alpha=0.18, linewidths=0)
        line = [row for row in table if row["condition"] == c]
        if not line:
            continue
        bx = [row["bucket_tokens"] * 2**0.5 for row in line]  # centre of [2^k, 2^(k+1))
        by = [row["median_ms"] for row in line]
        ax.plot(bx, by, dash, marker="o", markersize=5, lw=2, color=color, label=LABELS.get(c, c))
        ax.annotate(
            LABELS.get(c, c).split(" (")[0],
            (bx[-1], by[-1]),
            xytext=(6, 0),
            textcoords="offset points",
            va="center",
            fontsize=8.5,
            color=INK,
        )
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlabel("conversation history (tokens)")
    ax.set_ylabel("time to first token (ms)")
    ax.legend(frameon=False, fontsize=8.5, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=3)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out.with_suffix(".pdf"))
    fig.savefig(out.with_suffix(".png"), dpi=200)
    plt.close(fig)


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def render_quality(rows: list[dict]) -> str:
    def f(x, nd=3):
        return "--" if x is None else f"{x:.{nd}f}"

    widths = {"benchmark": -8, "condition": -12, "conv": 4, "turns": 5, "F1": 6, "F1 drop": 8,
              "KL med": 7, "% safe": 7, "TTFT ms": 8}  # fmt: skip

    def line(cells) -> str:
        return " ".join(
            f"{c:<{-w}}" if w < 0 else f"{c:>{w}}" for c, w in zip(cells, widths.values(), strict=True)
        )

    lines = [line(widths), "-" * len(line(widths))]
    for r in rows:
        lines.append(
            line(
                [
                    r["benchmark"],
                    r["condition"],
                    r["n_conv"],
                    r["n_turns"],
                    f(r["mean_f1"]),
                    f(r["mean_f1_drop"]),
                    f(r["median_kl"], 4),
                    f(r["pct_safe"], 0),
                    f"{r['median_ttft_ms']:.0f}",
                ]
            )
        )
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("records", nargs="+", help="TurnRecord JSONL paths or globs")
    ap.add_argument("--out", default="kvroute/data/figures/f1_handoffs", help="output stem")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    paths, recs = load(args.records)
    out = Path(args.out)
    table, quality = ttft_table(recs), quality_table(recs)
    plot(recs, table, out)
    _write_csv(out.with_name(out.name + "_ttft.csv"), table)
    _write_csv(out.with_name(out.name + "_quality.csv"), quality)

    sources = {}
    for p in paths:
        m = read_meta(p)
        sources[p] = m.model_dump() if m else None
        if m and m.notes and "offload" in m.notes.lower():
            log.warning("%s: translator offload in use -- its timings are NOT results", p)
    digest = hashlib.sha256(json.dumps(sorted(paths)).encode()).hexdigest()
    meta = run_meta("figures/f1_handoffs", digest, 0, notes="sha256 is of the sorted source paths")
    out.with_suffix(".json").write_text(json.dumps({"meta": meta.model_dump(), "sources": sources}, indent=1))

    print(render_quality(quality))
    log.info("wrote %s.{pdf,png,json}, %s_ttft.csv, %s_quality.csv", out, out, out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
