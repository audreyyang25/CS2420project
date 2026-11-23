"""Turn-length statistics of CoQA and QuAC, as plots (RESULTS.md > Benchmark shape).

Reads each dataset's own `train` parquet -- no model, no tokenizer, so lengths are whitespace
words, not Llama tokens. Writes two PNGs here and the numbers behind them to results/.

    python plots/bench_turn_stats.py COQA_TRAIN.parquet QUAC_TRAIN.parquet

Needs pandas, pyarrow, matplotlib. The parquet files are the ones stage_models.sh downloads to
kvroute/data/bench/ (stanfordnlp/coqa on main; allenai/quac on refs/convert/parquet).
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
SURFACE, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
COLOR = {"CoQA": "#2a78d6", "QuAC": "#eb6834"}  # fixed per benchmark


def words(s) -> int:
    return len(str(s).split())


def load(coqa_path: str, quac_path: str) -> dict:
    c, q = pd.read_parquet(coqa_path), pd.read_parquet(quac_path)
    quac_gold = [a for an in q.orig_answers for a in an["texts"]]
    return {
        "CoQA": {
            "turns per conversation": c.questions.map(len).to_numpy(),
            "question": np.array([words(x) for qs in c.questions for x in qs]),
            "gold answer": np.array([words(a) for an in c.answers for a in an["input_text"]]),
            "passage": c.story.map(words).to_numpy(),
        },
        "QuAC": {
            "turns per conversation": q.questions.map(len).to_numpy(),
            "question": np.array([words(x) for qs in q.questions for x in qs]),
            "gold answer": np.array([words(a) for a in quac_gold]),
            # the adapter strips the trailing CANNOTANSWER every QuAC passage ends with
            "passage": q.context.map(lambda s: words(str(s).replace("CANNOTANSWER", ""))).to_numpy(),
        },
    }


def summary(x) -> dict:
    return {
        "n": len(x),
        "min": int(x.min()),
        "median": float(np.median(x)),
        "mean": float(x.mean()),
        "max": int(x.max()),
        "std": float(x.std(ddof=1)),
        "p90": float(np.percentile(x, 90)),
    }


def panel(ax, x, color, bins, xlim, xlabel, show_x):
    share = np.histogram(x, bins=bins)[0] / len(x) * 100
    width = bins[1] - bins[0]
    ax.bar(bins[:-1] + width / 2, share, width=width * 0.86, color=color, linewidth=0)
    s = summary(x)
    ax.axvline(s["median"], ymax=0.56, color=INK, lw=1, ls=(0, (3, 2)))
    stats = f"median {s['median']:g}   mean {s['mean']:.1f}\n"
    stats += f"min {s['min']}   max {s['max']:,}   std {s['std']:.1f}"
    if s["max"] > xlim[1]:
        stats += f"\n{int((x > xlim[1]).sum()):,} of {len(x):,} beyond axis"
    ax.text(
        0.98,
        0.94,
        stats,
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=8.5,
        color=INK2,
        linespacing=1.5,
    )
    ax.set_xlim(*xlim)
    ax.set_ylim(0, share.max() * 1.9)
    ax.yaxis.set_major_locator(plt.MaxNLocator(3))
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:g}%")
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.tick_params(colors=MUTED, labelsize=8.5, length=0)
    ax.tick_params(axis="x", labelbottom=show_x)
    if show_x:
        ax.set_xlabel(xlabel, color=INK2, fontsize=9)


def figure(data, columns, title, subtitle, out, width):
    fig, axes = plt.subplots(
        2, len(columns), figsize=(width, 4.6), facecolor=SURFACE, squeeze=False, sharex="col"
    )
    for r, bench in enumerate(data):
        for c, (key, bins, xlim, xlabel) in enumerate(columns):
            ax = axes[r][c]
            ax.set_facecolor(SURFACE)
            panel(ax, data[bench][key], COLOR[bench], bins, xlim, xlabel, show_x=(r == 1))
            if r == 0 and len(columns) > 1:
                ax.set_title(key.capitalize(), fontsize=10, color=INK, loc="left", pad=8)
        axes[r][0].set_ylabel(
            bench, color=INK, fontsize=11, fontweight="bold", rotation=0, ha="right", va="center"
        )
        axes[r][0].yaxis.set_label_coords(-0.2 if len(columns) > 1 else -0.09, 0.5)
    fig.suptitle(title, x=0.01, y=0.985, ha="left", fontsize=12.5, color=INK, fontweight="bold")
    fig.text(0.01, 0.915, subtitle, ha="left", fontsize=9, color=INK2)
    fig.tight_layout(rect=(0, 0, 1, 0.93), w_pad=2.2, h_pad=1.2)
    fig.savefig(out, dpi=170, facecolor=SURFACE)
    plt.close(fig)
    print("wrote", out)


def main() -> None:
    data = load(sys.argv[1], sys.argv[2])
    rows = [{"benchmark": b, "quantity": k, **summary(x)} for b, d in data.items() for k, x in d.items()]
    out_csv = REPO / "results" / "bench_turn_stats.csv"
    pd.DataFrame(rows).round(2).to_csv(out_csv, index=False)
    print("wrote", out_csv)

    note = "Share of the dataset's train portion. Dashed line: median."
    figure(
        data,
        [("turns per conversation", np.arange(0.5, 38.5, 1), (0, 37.5), "turns in the conversation")],
        "Turns per conversation",
        f"{note} CoQA 7,199 conversations, QuAC 11,567.",
        REPO / "plots" / "bench_turns_per_conversation.png",
        width=7.2,
    )
    figure(
        data,
        [
            ("question", np.arange(0.5, 26.5, 1), (0.5, 25.5), "words in the question"),
            ("gold answer", np.arange(0.5, 32.5, 1), (0.5, 31.5), "words in the gold answer"),
            ("passage", np.arange(0, 1680, 30), (0, 1650), "words in the passage"),
        ],
        "Words per turn and per passage",
        f"{note} Whitespace words, not tokens. CoQA 108,647 turns, QuAC 83,568.",
        REPO / "plots" / "bench_words_per_turn.png",
        width=11.5,
    )


if __name__ == "__main__":
    main()
