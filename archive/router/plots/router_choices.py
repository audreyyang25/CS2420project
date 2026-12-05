"""Which handoff each routing policy picks, per turn (RESULTS.md > Router simulation).

Reads the simulator's own CSV (kvroute/data/route/route_sim.csv, copied to results/).

    python archive/router/plots/router_choices.py archive/router/results/route_sim_ckpt20.csv archive/router/plots/router_choices_ckpt20.png
"""

import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import Patch

SURFACE, INK, INK2, MUTED, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#c3c2b7"
MU = 0.01
PARTS = [  # column, colour, legend; fixed order and colour per handoff
    ("frac_warm", "#c9c8c0", "stay on the same model (warm)"),
    ("frac_resume", "#1baf7a", "switch, resume an earlier cache"),
    ("frac_cold", "#2a78d6", "switch, cold re-read"),
    ("frac_hybrid_64", "#eb6834", "switch, hybrid_64"),
    ("frac_hybrid_256", "#eda100", "switch, hybrid_256"),
    ("frac_translated", "#8a5cc2", "switch, translated"),
    ("frac_text", "#c2507d", "switch, text summary"),
]
ROWS = [  # label, policy, lambda (None = the policy has no lambda)
    ("always small (3B)", "always_small", None),
    ("always large (8B)", "always_large", None),
    ("cold-switch router, λ = 1e-4", "mtrouter_cold", 1e-4),
    ("ours, λ = 1e-5", "ours", 1e-5),
    ("ours, λ = 1e-4", "ours", 1e-4),
    ("ours, λ = 1e-3", "ours", 1e-3),
    ("ours, λ = 3e-3", "ours", 3e-3),
    ("oracle, λ = 1e-4", "oracle", 1e-4),
]


def main() -> None:
    d = pd.read_csv(sys.argv[1])
    d = d[d.benchmark == "all"]
    fig, ax = plt.subplots(figsize=(12.5, 4.9), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    for i, (label, policy, lam) in enumerate(ROWS):
        g = d[d.policy == policy]
        if lam is not None:
            g = g[(g.mu == MU) & ((g["lambda"] - lam).abs() < lam * 1e-6)]
        r = g.iloc[0].fillna(0)
        left = 0.0
        for col, color, _ in PARTS:
            share = 100 * r[col]
            ax.barh(i, share, left=left, height=0.6, color=color, edgecolor=SURFACE, linewidth=2)
            if share >= 5:
                ink = INK if color in ("#c9c8c0", "#eda100") else SURFACE
                ax.text(
                    left + share / 2, i, f"{share:.0f}%", ha="center", va="center", fontsize=8.5, color=ink
                )
            left += share
        note = (
            f"F1 {r.mean_score:.3f}   TTFT {r.mean_ttft_ms:.0f} ms   on 8B {100 * r.frac_large:.0f}% of turns"
        )
        ax.text(102, i, note, va="center", fontsize=8.5, color=INK2)
        ax.text(-1.5, i, label, va="center", ha="right", fontsize=9.5, color=INK)
    ax.set_xlim(0, 150)
    ax.set_ylim(len(ROWS) - 0.5, -0.5)
    ax.set_yticks([])
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:g}%")
    ax.tick_params(colors=MUTED, labelsize=8.5, length=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.spines["bottom"].set_bounds(0, 100)
    ax.set_xlabel("share of test turns", color=INK2, fontsize=8.5, x=0.33)
    fig.legend(
        handles=[Patch(color=c, label=lab) for _, c, lab in PARTS], loc="lower center", ncol=4,
        frameon=False, fontsize=8.5, labelcolor=INK2, bbox_to_anchor=(0.5, 0.0),
    )  # fmt: skip
    fig.suptitle(
        "What each routing policy does on a turn",
        x=0.008, y=0.99, ha="left", fontsize=13, color=INK, fontweight="bold",
    )  # fmt: skip
    fig.text(
        0.008, 0.915, "Simulated on 40 test conversations (444 turns), Llama 3B ↔ 8B, CoQA + QuAC, μ = 0.01. "
        "λ is the price of latency: larger means the router cares more about TTFT.", fontsize=9, color=INK2,
    )  # fmt: skip
    fig.tight_layout(rect=(0.13, 0.1, 1, 0.9))
    fig.savefig(sys.argv[2], dpi=170, facecolor=SURFACE)
    print("wrote", sys.argv[2])


if __name__ == "__main__":
    main()
