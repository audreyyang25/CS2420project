"""Part B at the 20-conversation checkpoint, as a plot (RESULTS.md > Safety predictor).

Reads the predictor's own summary.csv (kvroute/data/predict/summary.csv, copied to results/).

    python archive/router/plots/predictor_ckpt20.py archive/router/results/predictor_ckpt20_summary.csv archive/router/plots/predictor_ckpt20.png
"""

import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D

SURFACE, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
PAIRS = {"3.2-3b->3.1-8b": ("3B → 8B", "#2a78d6"), "3.1-8b->3.2-3b": ("8B → 3B", "#eb6834")}
HANDOFFS = ["translated", "hybrid_64", "hybrid_256", "text"]
LABEL = {"text": "text summary"}  # the record name is `text`; it is a summary, not a re-read


def style(ax, title):
    ax.set_facecolor(SURFACE)
    ax.set_title(title, loc="left", fontsize=10.5, color=INK, pad=10, fontweight="bold")
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.tick_params(colors=MUTED, labelsize=8.5, length=0)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.set_yticks(range(len(HANDOFFS)))
    ax.set_yticklabels([LABEL.get(h, h) for h in HANDOFFS], fontsize=9.5, color=INK)
    ax.set_ylim(len(HANDOFFS) - 0.5, -0.5)


def main() -> None:
    d = pd.read_csv(sys.argv[1])
    fig, (a, b) = plt.subplots(1, 2, figsize=(12.5, 4.4), facecolor=SURFACE)
    style(a, "Can it tell safe turns from unsafe ones? (test AUROC)")
    style(b, "Share of the random-to-oracle gap closed (headline model)")
    for i, h in enumerate(HANDOFFS):
        for (pair, (_, color)), dy in zip(PAIRS.items(), (-0.17, 0.17), strict=True):
            g = d[(d.pair == pair) & (d.condition == h)]
            ok, leak, head = g[~g.leaky], g[g.leaky], g[g.headline].iloc[0]
            y = i + dy
            a.plot([ok.test_auroc.min(), ok.test_auroc.max()], [y, y], color=color, lw=2, alpha=0.35)
            a.plot(leak.test_auroc.max(), y, marker="D", ms=7, mfc=SURFACE, mec=color, mew=1.6, lw=0)
            a.plot(head.test_auroc, y, marker="o", ms=9, color=color, mec=SURFACE, mew=2, lw=0)
            a.text(0.725, y, f"{head.test_auroc:.2f}", va="center", fontsize=8.5, color=INK2)
            gap = 100 * head.test_gap_closed_unsafe
            b.barh(y, gap, height=0.28, color=color, linewidth=0)
            b.text(gap + 1.2, y, f"{gap:.0f}%", va="center", fontsize=8.5, color=INK2)
    a.axvline(0.5, color=INK, lw=1, ls=(0, (3, 2)))
    a.text(0.502, -0.42, "coin flip", fontsize=8, color=MUTED, va="top")
    a.set_xlim(0.44, 0.76)
    a.set_xlabel("AUROC (0.5 = guessing, 1.0 = perfect)", color=INK2, fontsize=8.5)
    b.set_xlim(0, 100)
    b.xaxis.set_major_formatter(lambda v, _: f"{v:g}%")
    b.set_xlabel("0% = gating at random, 100% = a perfect oracle", color=INK2, fontsize=8.5)
    handles = [Line2D([], [], color=c, lw=6, label=name) for name, c in PAIRS.values()]
    handles += [
        Line2D([], [], color=MUTED, marker="o", ms=8, lw=0, label="headline model"),
        Line2D([], [], color=MUTED, lw=2, alpha=0.5, label="range over deployable feature sets"),
        Line2D([], [], mfc=SURFACE, mec=MUTED, marker="D", ms=7, lw=0, label="best leaky upper bound"),
    ]
    fig.legend(
        handles=handles, loc="lower center", ncol=5, frameon=False, fontsize=8.5, labelcolor=INK2,
        bbox_to_anchor=(0.5, 0.0),
    )  # fmt: skip
    fig.suptitle(
        "Safety predictor at the 20-conversation checkpoint",
        x=0.008, y=0.99, ha="left", fontsize=13, color=INK, fontweight="bold",
    )  # fmt: skip
    fig.text(
        0.008, 0.915, "Llama 3B ↔ 8B, CoQA + QuAC. Trained on 40 conversations, scored on 40 test "
        "conversations (444 turns per handoff). No intervals.", fontsize=9, color=INK2,
    )  # fmt: skip
    fig.tight_layout(rect=(0, 0.07, 1, 0.9), w_pad=3)
    fig.savefig(sys.argv[2], dpi=170, facecolor=SURFACE)
    print("wrote", sys.argv[2])


if __name__ == "__main__":
    main()
