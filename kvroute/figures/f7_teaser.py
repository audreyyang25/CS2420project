"""Figure F7: the report's teaser -- accuracy against time to first token on all of test.

Reads one committed result file, `results/fulltest_2026-12-06.csv` (labels/rebuild.py over the
`labels_fulltest_*` records: every test conversation, 3B -> 8B, 20% of the history, one-pass
rebuild, selection timed inside TTFT), so no number here is typed by hand.

One panel per benchmark. x: mean time to first token over turns, in ms; y: accuracy (%), with the
95% conversation-bootstrap interval of its loss against cold (paired by turn) drawn around it.
Cold is the black point and the dashed line. Baselines are gray (translated, recency) or orange
(RaReCache); our selectors are blue, one marker shape each. The annotated evidence (the ceiling)
is not drawn; its numbers stay in the CSV.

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
    ("recompute_rare", "RaReCache (reimpl.)", RARE, "x", True),
    ("recompute_predicted", "Ours: evidence ranker", OURS, "o", True),
    ("recompute_split25", "Ours: split25", OURS, "s", True),
    ("recompute_precisetrees", "Ours: small & precise (trees)", OURS, "^", True),
    ("recompute_precisexenc", "Ours: small & precise (xenc)", OURS, "D", True),
)
#: in the CSV only: the ceiling, not deployable
EXTRA = (("recompute_evidence", "Annotated evidence (ceiling)"),)


def collect(path: Path) -> list[dict]:
    """The plotted rows: loss and its CI in points, TTFT relative to cold, rebuilt share."""
    with path.open(newline="", encoding="utf-8") as fh:
        src = {(r["benchmark"], r["condition"]): r for r in csv.DictReader(fh)}
    rows = []
    for bench, _ in BENCHES:
        for cond, label, *_ in (("cold", "Cold (full re-read)"), *[(s[0], s[1]) for s in SERIES], *EXTRA):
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
                    "ttft_ms": float(r["ttft_ms"]),
                    "ttft_vs_cold": float(r["ttft_vs_cold"]),
                    # accuracy, with the loss's paired interval drawn around it
                    "acc_pct": 100 * float(r["acc"]),
                    "acc_lo_pct": 100 * (float(r["acc"]) - (hi - drop)),
                    "acc_hi_pct": 100 * (float(r["acc"]) + (drop - lo)),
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
            "font.family": ["DejaVu Sans"],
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


def plot(rows: list[dict], out: Path, layout: str = "wide") -> None:
    """`wide`: three panels in a row, for a full-width figure*; `column`: stacked, 3.5 in wide."""
    plt = _style()
    from matplotlib.lines import Line2D

    column = layout == "column"
    if column:
        fig, axes = plt.subplots(3, 1, figsize=(3.5, 5.2))
    else:
        fig, axes = plt.subplots(1, 3, figsize=(8.4, 2.9))
    style = {s[0]: s for s in SERIES}
    for ax, (bench, name) in zip(axes, BENCHES, strict=True):
        sub = [r for r in rows if r["benchmark"] == bench and r["condition"] in {"cold", *style}]
        ax.grid(color=GRID, lw=0.5, zorder=0)
        ax.set_axisbelow(True)
        for r in sub:
            x, y = r["ttft_ms"], r["acc_pct"]
            if r["condition"] == "cold":
                ax.axhline(y, color=MUTED, lw=0.7, ls=(0, (2.5, 2)), zorder=1)
                ax.scatter([x], [y], s=30, marker="o", color=INK, zorder=5, linewidths=0)
                ax.annotate(
                    "cold",
                    (x, y),
                    xytext=(-3, -5),
                    textcoords="offset points",
                    ha="right",
                    va="top",
                    fontsize=7.5,
                    color=INK,
                )
                continue
            _, _, color, marker, _ = style[r["condition"]]
            ax.errorbar(
                x,
                y,
                yerr=[[y - r["acc_lo_pct"]], [r["acc_hi_pct"] - y]],
                fmt="none",
                ecolor=color,
                elinewidth=0.9,
                capsize=0,
                zorder=3,
            )
            thin = marker == "x"
            ax.scatter(
                [x],
                [y],
                s=26 if thin else 30,
                marker=marker,
                color=color,
                edgecolors="none" if not thin else None,
                linewidths=1.4 if thin else 0,
                zorder=4,
            )
        ax.margins(x=0.06, y=0.06)
        ax.set_title(name, fontsize=10, color=INK, fontweight="bold", loc="left")
        if not column or bench == BENCHES[-1][0]:
            ax.set_xlabel("time to first token (ms), mean over turns", fontsize=8)
        if column:
            ax.set_ylabel("accuracy (%)", fontsize=8)
        ax.tick_params(labelsize=7.5)
    if not column:
        axes[0].set_ylabel("accuracy (%)\nhigher is better", fontsize=8)

    handles = [
        Line2D(
            [],
            [],
            ls="none",
            marker=m,
            markersize=5.5,
            color=c,
            markeredgewidth=1.4 if m == "x" else 0,
            label=lab,
        )
        for _, lab, c, m, _ in SERIES
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=2 if column else 4,
        frameon=False,
        fontsize=7.5,
        bbox_to_anchor=(0.5, -0.12) if column else (0.5, -0.15),
        handletextpad=0.3,
        columnspacing=1.6,
    )
    fig.tight_layout(w_pad=1.5, h_pad=0.8)
    fig.savefig(out.with_suffix(".png"), dpi=300)
    fig.savefig(out.with_suffix(".pdf"))
    plt.close(fig)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--results", default="results/fulltest_2026-12-06.csv")
    ap.add_argument("--out", default="plots/teaser_fulltest", help="output stem")
    ap.add_argument("--layout", choices=("wide", "column"), default="wide")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    src = Path(args.results)
    rows = collect(src)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    plot(rows, out, args.layout)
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
