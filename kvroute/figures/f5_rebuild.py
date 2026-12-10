"""Figure F5: how much of a translated cache to rebuild, and which part (the rebuild study, 2026-11-30).

Reads TurnRecord JSONL from the `labels_recompute_*` configs and nothing else, through
labels/rebuild.py's per-condition summary, so the figure and the report never disagree. One column
per benchmark. Top row: the task-score loss against `cold` on the same turns (points); bottom row:
KL(cold || handoff). Both carry 95% intervals that resample whole conversations. The x-axis is the
share of the history the target recomputed itself, on a log scale:

  hybrid_N     the line: recompute the last N tokens (N = 16 ... 1024, left to right). HOW MUCH.
  recompute_S  the labelled diamonds: recompute one part (the document, the dialogue, the table,
               the earlier answers, ...). WHICH PART.
  translated   recomputes nothing: the dashed reference line. `cold` is 0 on both rows; how much
               dropping the history costs (`nohist`) is in each panel's subtitle.

A hollow marker ran on fewer than 90% of the benchmark's turns (a hybrid_N longer than the history
is skipped), so it describes the longer conversations only. The x-axis is tokens, not TTFT:
recompute_S's TTFT counts one forward pass per rebuilt span (LabelRunner.rebuild_spans), an upper
bound that would misplace the parts on a time axis.

    python -m kvroute.figures.f5_rebuild 'kvroute/data/recompute/labels_recompute_*.src.jsonl' \\
        --out kvroute/data/figures/f5_rebuild

Writes <out>.pdf / <out>.png, <out>.csv (every summary row, intervals included) and <out>.json
(this figure's RunMeta and every source file's).
"""

from __future__ import annotations

import argparse
import csv
import glob
import hashlib
import json
import logging
from pathlib import Path

from kvroute.labels.rebuild import collect, summarise
from kvroute.provenance import read_meta, run_meta

log = logging.getLogger("kvroute.figures.f5_rebuild")

#: the router figure's first two categorical slots (blue, orange); identity also by marker and label
HYBRID, PART = "#2a78d6", "#eb6834"
INK, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#ffffff"
FULL_COVERAGE = 0.9
NAMES = {"convfinqa": ("ConvFinQA", "accuracy"), "coqa": ("CoQA", "F1"), "quac": ("QuAC", "F1")}
PART_LABEL = {
    "system": "document",
    "dialogue": "dialogue",
    "pretext": "text before table",
    "table": "table",
    "posttext": "text after table",
    "questions": "questions",
    "answers": "answers",
    "special": "special tokens",
}
ROWS = (("drop", 100.0, "loss vs. cold (points)"), ("kl", 1.0, "KL to cold"))


def load(patterns) -> tuple[list[str], list[dict]]:
    paths = sorted({p for pat in patterns for p in glob.glob(pat)})
    paths = [p for p in paths if ".dryrun." not in Path(p).name]
    if not paths:
        raise SystemExit(f"no record files matched {patterns} (dry runs excluded)")
    from kvroute.config import load_config

    return paths, summarise(collect(paths), seed=int(load_config("base")["seed"]))


def _place_labels(ax, pts, dpi: float) -> None:
    """Direct labels right of each point, nudged up or down until no two overlap (display space)."""
    if not pts:
        return
    disp = ax.transData.transform([(x, y) for x, y, _ in pts])
    placed: list[tuple[float, float, float]] = []  # (x_px, y_px, width_px)
    order = sorted(range(len(pts)), key=lambda i: disp[i][1])
    for i in order:
        x, y = disp[i]
        w = 6.2 * len(pts[i][2]) * dpi / 100
        ty = y
        for _ in range(40):
            clash = [
                p for p in placed if abs(p[1] - ty) < 11 * dpi / 100 and x < p[0] + p[2] and p[0] < x + w
            ]
            if not clash:
                break
            ty = max(p[1] for p in clash) + 11.5 * dpi / 100
        placed.append((x, ty, w))
        ax.annotate(
            pts[i][2],
            xy=pts[i][:2],
            xytext=(6, (ty - y) * 72 / dpi),
            textcoords="offset points",
            fontsize=8,
            color=INK,
            va="center",
            ha="left",
            bbox={"boxstyle": "square,pad=0.08", "fc": SURFACE, "ec": "none", "alpha": 0.85},
            zorder=1.5,  # over the grid and the reference lines, under the data
            arrowprops=None if abs(ty - y) < 1 else {"arrowstyle": "-", "color": GRID, "lw": 0.8},
        )


def plot(summary: list[dict], out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FixedLocator, NullLocator

    dpi = 200
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.edgecolor": MUTED,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "axes.labelcolor": INK,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.color": GRID,
            "savefig.bbox": "tight",
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
        }
    )
    benches = sorted(
        {r["benchmark"] for r in summary},
        key=lambda b: (b not in NAMES, list(NAMES).index(b) if b in NAMES else 0, b),
    )
    fig, axes = plt.subplots(2, len(benches), figsize=(4.7 * len(benches), 7.4), squeeze=False, dpi=dpi)
    for j, bench in enumerate(benches):
        by = {r["condition"]: r for r in summary if r["benchmark"] == bench}
        n_all = by["cold"]["n_turns"] if "cold" in by else max(r["n_turns"] for r in by.values())
        hybrids = sorted((r for c, r in by.items() if c.startswith("hybrid_")), key=lambda r: r["rebuilt"])
        parts = [r for c, r in by.items() if c.startswith("recompute_")]
        for i, (field, scale, ylabel) in enumerate(ROWS):
            ax = axes[i][j]
            ax.axhline(0.0, color=INK, lw=0.8, zorder=1)
            if (tr := by.get("translated")) and tr[field] is not None:  # named in the legend
                ax.axhline(tr[field] * scale, color=MUTED, ls="--", lw=1.2, zorder=1)
            for rows, color, marker, line in ((hybrids, HYBRID, "o", True), (parts, PART, "D", False)):
                pts = [r for r in rows if r["rebuilt"] and r[field] is not None]
                if line and pts:
                    ax.plot(
                        [100 * r["rebuilt"] for r in pts],
                        [r[field] * scale for r in pts],
                        color=color,
                        lw=2,
                        zorder=2,
                    )
                for r in pts:
                    x, y = 100 * r["rebuilt"], r[field] * scale
                    lo, hi = r.get(f"{field}_lo"), r.get(f"{field}_hi")
                    if lo is not None and hi is not None:
                        ax.errorbar(
                            [x],
                            [y],
                            yerr=[[y - lo * scale], [hi * scale - y]],
                            fmt="none",
                            ecolor=color,
                            elinewidth=1,
                            alpha=0.55,
                            capsize=0,
                            zorder=2,
                        )
                    full = r["n_turns"] >= FULL_COVERAGE * n_all
                    ax.plot(
                        [x],
                        [y],
                        marker=marker,
                        markersize=6.5 if marker == "o" else 6,
                        ls="none",
                        markerfacecolor=color if full else SURFACE,
                        markeredgecolor=color if not full else SURFACE,
                        markeredgewidth=1.4 if not full else 1.0,
                        zorder=3,
                    )
            ax.set_xscale("log")
            ax.set_xlim(1.0, 100.0)
            ax.xaxis.set_major_locator(FixedLocator([1, 2, 5, 10, 20, 50, 100]))
            ax.xaxis.set_minor_locator(NullLocator())
            ax.set_xticklabels(["1%", "2%", "5%", "10%", "20%", "50%", "100%"])
            if j == 0:
                ax.set_ylabel(ylabel)
            if i == 1:
                ax.set_xlabel("share of the history recomputed")
            ax.autoscale_view()
            _place_labels(
                ax,
                [
                    (
                        100 * r["rebuilt"],
                        r[field] * scale,
                        PART_LABEL.get(r["condition"][len("recompute_") :], r["condition"]),
                    )
                    for r in parts
                    if r["rebuilt"] and r[field] is not None
                ],
                dpi,
            )
        name, metric = NAMES.get(bench, (bench, "score"))
        top = axes[0][j]
        top.set_title(name, loc="left", fontsize=11, color=INK, pad=20, fontweight="bold")
        nh = by.get("nohist")
        sub = f"{metric}; {by['cold']['n_conv'] if 'cold' in by else '?'} conversations, {n_all} turns"
        if nh and nh["drop"] is not None:
            sub += f"; no history loses {100 * nh['drop']:.1f}"
        top.text(0.0, 1.02, sub, transform=top.transAxes, fontsize=8.5, color=MUTED, va="bottom")
    handles = [
        Line2D(
            [],
            [],
            color=HYBRID,
            lw=2,
            marker="o",
            markersize=6.5,
            label="hybrid_N: recompute the last N tokens",
        ),
        Line2D([], [], color=PART, ls="none", marker="D", markersize=6, label="recompute one part"),
        Line2D([], [], color=MUTED, ls="--", lw=1.2, label="translated: recompute nothing"),
        Line2D(
            [],
            [],
            color=MUTED,
            ls="none",
            marker="o",
            markersize=6.5,
            markerfacecolor=SURFACE,
            markeredgewidth=1.4,
            label="hollow: < 90% of turns (longer histories only)",
        ),
    ]
    fig.legend(
        handles=handles, frameon=False, fontsize=8.5, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=4
    )
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out.with_suffix(".pdf"))
    fig.savefig(out.with_suffix(".png"), dpi=dpi)
    plt.close(fig)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("records", nargs="+", help="TurnRecord JSONL paths or globs (labels_recompute_*)")
    ap.add_argument("--out", default="kvroute/data/figures/f5_rebuild", help="output stem")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    paths, summary = load(args.records)
    out = Path(args.out)
    plot(summary, out)
    with out.with_suffix(".csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(summary[0]))
        w.writeheader()
        w.writerows(summary)
    sources = {p: (m.model_dump() if (m := read_meta(p)) else None) for p in paths}
    digest = hashlib.sha256(json.dumps(sorted(paths)).encode()).hexdigest()
    meta = run_meta("figures/f5_rebuild", digest, 0, notes="sha256 is of the sorted source paths")
    out.with_suffix(".json").write_text(
        json.dumps({"meta": meta.model_dump(), "sources": sources}, indent=1), encoding="utf-8"
    )
    log.info("wrote %s.{pdf,png,csv,json}", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
