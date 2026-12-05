"""What the safety predictor would say on test turns, against what happened (RESULTS.md > Safety predictor).

For the headline model of each direction x handoff: a turn is "says transfer" when predicted
P(safe) >= 0.5. Joined to the label records for the true `is_safe`. Writes the counts to results/.

    python archive/router/plots/predictor_decisions.py PREDICT_DIR RECORDS_DIR archive/router/plots/predictor_decisions.png
"""

import collections
import glob
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import Patch

SURFACE, INK, INK2, MUTED, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#c3c2b7"
PAIRS = {"3.2-3b->3.1-8b": "Switching up, 3B → 8B", "3.1-8b->3.2-3b": "Switching down, 8B → 3B"}
SLUG = {"llama-3.2-3b": "3.2-3b", "llama-3.1-8b": "3.1-8b"}
HANDOFFS = ["translated", "hybrid_64", "hybrid_256", "text"]
LABEL = {"text": "text summary"}  # the record name is `text`; it is a summary, not a re-read
PARTS = [  # (said transfer, was safe), colour, legend
    ((True, True), "#2a78d6", "says transfer, was safe"),
    ((True, False), "#a9c9ef", "says transfer, was unsafe"),
    ((False, True), "#c9c8c0", "says hold, was safe (missed)"),
    ((False, False), "#898781", "says hold, was unsafe"),
]


def main() -> None:
    pred_dir, rec_dir, out = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
    summary = pd.read_csv(pred_dir / "summary.csv")
    head = {(r.pair, r.condition): (r.feature_set, r.kind) for r in summary[summary.headline].itertuples()}
    safe = {}
    for path in glob.glob(f"{rec_dir}/labels_*.src.jsonl"):
        for line in Path(path).read_text().splitlines():
            d = json.loads(line)
            if "conv_id" in d and d.get("is_safe") is not None:
                pair = f"{SLUG[d['src_model']]}->{SLUG[d['tgt_model']]}"
                safe[(pair, d["benchmark"], d["conv_id"], d["turn_idx"], d["condition"])] = d["is_safe"]
    counts = collections.Counter()
    for line in (pred_dir / "predictions.jsonl").read_text().splitlines():
        d = json.loads(line)
        if d.get("split") != "test" or d.get("task") != "clf":
            continue
        if head.get((d["pair"], d["condition"])) != (d["feature_set"], d["kind"]):
            continue
        key = (d["pair"], d["benchmark"], d["conv_id"], d["turn_idx"], d["condition"])
        if key in safe:
            counts[(d["pair"], d["condition"], d["pred"] >= 0.5, safe[key])] += 1
    rows = []
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.3), facecolor=SURFACE, sharey=True)
    for ax, (pair, title) in zip(axes, PAIRS.items(), strict=True):
        ax.set_facecolor(SURFACE)
        ax.set_title(title, loc="left", fontsize=10.5, color=INK, pad=22, fontweight="bold")
        for i, h in enumerate(HANDOFFS):
            n = sum(counts[(pair, h, a, b)] for a in (True, False) for b in (True, False))
            left = 0.0
            for (said, was), color, _ in PARTS:
                c = counts[(pair, h, said, was)]
                share = 100 * c / n
                ax.barh(i, share, left=left, height=0.56, color=color, edgecolor=SURFACE, linewidth=2)
                if share >= 6:
                    ink = SURFACE if color in ("#2a78d6", "#898781") else INK
                    ax.text(
                        left + share / 2,
                        i,
                        f"{share:.0f}%",
                        ha="center",
                        va="center",
                        fontsize=8.5,
                        color=ink,
                    )
                left += share
                rows.append({"pair": pair, "handoff": h, "says_transfer": said, "was_safe": was, "turns": c})
            go = counts[(pair, h, True, True)] + counts[(pair, h, True, False)]
            right = counts[(pair, h, True, True)] / go if go else float("nan")
            note = (
                f"transfers {100 * go / n:.0f}%\nright {100 * right:.0f}% of the time"
                if go
                else "never transfers"
            )
            ax.text(102, i, note, va="center", fontsize=8, color=INK2, linespacing=1.4)
        ax.set_xlim(0, 138)
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.xaxis.set_major_formatter(lambda v, _: f"{v:g}%")
        ax.set_yticks(range(len(HANDOFFS)))
        ax.set_yticklabels([LABEL.get(h, h) for h in HANDOFFS], fontsize=9.5, color=INK)
        ax.set_ylim(len(HANDOFFS) - 0.5, -0.5)
        ax.tick_params(colors=MUTED, labelsize=8.5, length=0)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(AXIS)
        ax.spines["bottom"].set_bounds(0, 100)
        ax.set_xlabel("share of test turns", color=INK2, fontsize=8.5, x=0.36)
    fig.legend(
        handles=[Patch(color=c, label=lab) for _, c, lab in PARTS], loc="lower center", ncol=4,
        frameon=False, fontsize=8.5, labelcolor=INK2, bbox_to_anchor=(0.5, 0.0),
    )  # fmt: skip
    fig.suptitle(
        "What the safety predictor would say, and whether it was right",
        x=0.008, y=0.99, ha="left", fontsize=13, color=INK, fontweight="bold",
    )  # fmt: skip
    fig.text(
        0.008, 0.905, "Headline model per handoff; \"says transfer\" = predicted P(safe) ≥ 0.5. "
        "40 test conversations, CoQA + QuAC, 20-conversation checkpoint.", fontsize=9, color=INK2,
    )  # fmt: skip
    fig.tight_layout(rect=(0, 0.07, 1, 0.9), w_pad=2)
    fig.savefig(out, dpi=170, facecolor=SURFACE)
    csv = Path(out).parent.parent / "results" / Path(out).with_suffix(".csv").name
    pd.DataFrame(rows).to_csv(csv, index=False)
    print("wrote", out, "and", csv)
    print(
        pd.DataFrame(rows).pivot_table(
            index=["pair", "handoff"], columns=["says_transfer", "was_safe"], values="turns"
        )
    )


if __name__ == "__main__":
    main()
