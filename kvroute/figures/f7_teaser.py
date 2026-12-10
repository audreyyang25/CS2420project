"""Figure F7: the report's teaser -- accuracy loss against time to first token on all of test.

Reads one committed result file, `results/fulltest_2026-12-06.csv` (labels/rebuild.py over the
`labels_fulltest_*` records: every test conversation, 3B -> 8B, 20% of the history, one-pass
rebuild, selection timed inside TTFT), so no number here is typed by hand.

One panel per benchmark. x: median per-turn TTFT relative to cold; y: accuracy loss against cold
in points, with its 95% conversation-bootstrap interval. Cold sits at (1, 0). Baselines are gray
(translated, recency) or orange (RaReCache); our selectors are blue, one marker shape each; the
annotated evidence (the ceiling, not deployable) is a hollow star.

    python -m kvroute.figures.f7_teaser            # -> plots/teaser_fulltest.{png,pdf,csv,json}

Writes <out>.png / <out>.pdf, <out>.csv (every plotted value) and <out>.json (RunMeta and the
source file's sha256).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
from pathlib import Path

from kvroute.provenance import run_meta

log = logging.getLogger("kvroute.figures.f7_teaser")

INK, MUTED, GRID, SURFACE = "#1a1a1a", "#666666", "#e6e6e6", "#ffffff"
OURS, RARE, BASE, LIGHT = "#257de0", "#f47230", "#8c8c8c", "#bdbdbd"
BENCHES = (("convfinqa", "ConvFinQA"), ("coqa", "CoQA"), ("quac", "QuAC"))

#: (condition, legend label, colour, marker, filled)
SERIES = (
    ("translated", "Translated (no rebuild)", LIGHT, "o", True),
    ("recompute_tail", "Recency", BASE, "o", True),
    ("recompute_rare", "RaReCache (reimpl.)", RARE, "X", True),
    ("recompute_predicted", "Ours: evidence ranker", OURS, "o", True),
    ("recompute_split25", "Ours: split25", OURS, "s", True),
    ("recompute_precisetrees", "Ours: small & precise (trees)", OURS, "^", True),
    ("recompute_precisexenc", "Ours: small & precise (xenc)", OURS, "D", True),
    ("recompute_evidence", "Annotated evidence (ceiling)", INK, "*", False),
)


def collect(path: Path) -> list[dict]:
    """The plotted rows: loss and its CI in points, TTFT relative to cold, rebuilt share."""
    with path.open(newline="", encoding="utf-8") as fh:
        src = {(r["benchmark"], r["condition"]): r for r in csv.DictReader(fh)}
    rows = []
    for bench, _ in BENCHES:
        for cond, label, *_ in (("cold", "Cold (full re-read)"), *[(s[0], s[1]) for s in SERIES]):
            r = src.get((bench, cond))
            if r is None:
                raise KeyError(f"{path} has no row for {bench} / {cond}")
            drop = float(r["drop"] or 0.0)
            lo = float(r["drop_lo"]) if r["drop_lo"] else drop
            hi = float(r["drop_hi"]) if r["drop_hi"] else drop
            rows.append(
                {
                    "benchmark": bench,
                    "condition": cond,
                    "label": label,
                    "ttft_vs_cold": float(r["ttft_vs_cold"]),
                    "loss_pts": 100 * drop,
                    "loss_lo_pts": 100 * lo,
                    "loss_hi_pts": 100 * hi,
                    "rebuilt": float(r["rebuilt"]),
                    "n_turns": int(r["n_turns"]),
                    "n_conv": int(r["n_conv"]),
                }
            )
    return rows


def _style():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.family": ["Helvetica", "Arial", "DejaVu Sans"],
            "font.size": 8,
            "axes.edgecolor": MUTED,
            "axes.linewidth": 0.6,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "axes.labelcolor": MUTED,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "savefig.bbox": "tight",
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "pdf.fonttype": 42,
        }
    )
    return plt


def plot(rows: list[dict], out: Path) -> None:
    plt = _style()
    from matplotlib.lines import Line2D

    fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.35), sharey=False)
    style = {s[0]: s for s in SERIES}
    for ax, (bench, name) in zip(axes, BENCHES, strict=True):
        sub = [r for r in rows if r["benchmark"] == bench]
        ax.axhline(0, color=MUTED, lw=0.6, ls=(0, (3, 2)), zorder=1)
        ax.grid(axis="y", color=GRID, lw=0.5, zorder=0)
        for r in sub:
            x, y = r["ttft_vs_cold"], r["loss_pts"]
            if r["condition"] == "cold":
                ax.scatter([x], [y], s=34, marker="o", color=INK, zorder=5, edgecolors=SURFACE, linewidths=1)
                ax.annotate(
                    "cold",
                    (x, y),
                    xytext=(0, -11),
                    textcoords="offset points",
                    ha="center",
                    fontsize=7,
                    color=INK,
                )
                continue
            _, _, color, marker, filled = style[r["condition"]]
            ax.errorbar(
                x,
                y,
                yerr=[[y - r["loss_lo_pts"]], [r["loss_hi_pts"] - y]],
                fmt="none",
                ecolor=color,
                elinewidth=0.8,
                capsize=0,
                alpha=0.7,
                zorder=3,
            )
            size = 70 if marker == "*" else 30
            ax.scatter(
                [x],
                [y],
                s=size,
                marker=marker,
                facecolors=color if filled else SURFACE,
                edgecolors=SURFACE if filled else color,
                linewidths=1.0 if filled else 1.1,
                zorder=4,
            )
        xs = [r["ttft_vs_cold"] for r in sub]
        ax.set_xlim(min(xs) - 0.04, max(1.0, max(xs)) + 0.06)
        his = [r["loss_hi_pts"] for r in sub]
        los = [r["loss_lo_pts"] for r in sub]
        ax.set_ylim(min(los) - 0.6, max(his) + 0.6)
        ax.set_title(name, fontsize=9, color=INK, fontweight="bold", loc="left")
        ax.set_xlabel("TTFT relative to cold", fontsize=7.5)
        ax.tick_params(labelsize=7)
    axes[0].set_ylabel("accuracy loss vs. cold (points)\nlower is better", fontsize=7.5)

    handles = [
        Line2D(
            [],
            [],
            ls="none",
            marker=m,
            markersize=8 if m == "*" else 5.5,
            markerfacecolor=c if f else SURFACE,
            markeredgecolor=SURFACE if f else c,
            markeredgewidth=0.8 if f else 1.0,
            label=lab,
        )
        for _, lab, c, m, f in SERIES
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=4,
        frameon=False,
        fontsize=7,
        bbox_to_anchor=(0.5, -0.17),
        handletextpad=0.3,
        columnspacing=1.2,
    )
    n_turns = sum(r["n_turns"] for r in rows if r["condition"] == "cold")
    fig.text(
        0.995,
        0.995,
        f"test split, {n_turns:,} turns, Llama-3.2-3B → 3.1-8B, 20% of the history rebuilt; "
        "bars: 95% CI over conversations",
        ha="right",
        va="top",
        fontsize=6.5,
        color=MUTED,
    )
    fig.tight_layout(w_pad=1.2)
    fig.savefig(out.with_suffix(".png"), dpi=300)
    fig.savefig(out.with_suffix(".pdf"))
    plt.close(fig)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--results", default="results/fulltest_2026-12-06.csv")
    ap.add_argument("--out", default="plots/teaser_fulltest", help="output stem")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    src = Path(args.results)
    rows = collect(src)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    plot(rows, out)
    with out.with_suffix(".csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    sha = hashlib.sha256(src.read_bytes()).hexdigest()
    meta = run_meta("figures/f7_teaser", sha, 0, notes=f"sha256 is of {src}")
    out.with_suffix(".json").write_text(
        json.dumps({"meta": meta.model_dump(), "sources": {str(src): sha}}, indent=1), encoding="utf-8"
    )
    log.info("wrote %s.{png,pdf,csv,json}", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
