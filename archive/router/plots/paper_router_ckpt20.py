"""Paper-style quality/latency curves from the complete checkpoint sweep.

    .venv/bin/python archive/router/plots/paper_router_ckpt20.py

Uses all recorded latency weights at model-cost weight mu=0.01. Points are
connected in latency-weight order, not chronological order. No confidence
intervals can be recovered from the aggregate checkpoint CSV.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import tempfile
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "kvroute-slide-mpl"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FormatStrFormatter, NullLocator, ScalarFormatter

ROOT = Path(__file__).resolve().parents[3]  # the repo root
SOURCE = ROOT / "archive" / "router" / "results" / "route_sim_ckpt20.csv"
OUT = ROOT / "archive" / "router" / "plots" / "paper_router_ckpt20"
MU = 0.01
STYLE = {
    "ours": {"label": "Our router", "color": "#0072B2", "marker": "o", "ls": "-"},
    "mtrouter_cold": {"label": "Cold switching", "color": "#D55E00", "marker": "s", "ls": "-"},
    "oracle": {"label": "Oracle (upper bound)", "color": "#777777", "marker": "", "ls": "--"},
    "always_small": {"label": "Always 3B", "color": "#222222", "marker": "^", "ls": ""},
    "always_large": {"label": "Always 8B", "color": "#222222", "marker": "D", "ls": ""},
}
ORDER = ["ours", "mtrouter_cold", "always_small", "always_large", "oracle"]


def main():
    with SOURCE.open() as stream:
        raw = list(csv.DictReader(stream))
    rows = [
        row
        for row in raw
        if row["benchmark"] in ("coqa", "quac")
        and row["policy"] in STYLE
        and (not row["mu"] or abs(float(row["mu"]) - MU) < 1e-12)
    ]
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 12,
            "axes.titlesize": 14,
            "axes.labelsize": 13,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#555555",
            "axes.linewidth": 0.8,
            "xtick.color": "#444444",
            "ytick.color": "#444444",
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "savefig.facecolor": "white",
        }
    )
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.6), sharex=True, facecolor="white")
    fig.subplots_adjust(left=0.085, right=0.985, bottom=0.23, top=0.78, wspace=0.26)
    counts = {}
    for ax, bench, title in zip(axes, ("coqa", "quac"), ("(a) CoQA", "(b) QuAC"), strict=True):
        for policy in ("oracle", "mtrouter_cold", "ours", "always_large", "always_small"):
            group = [row for row in rows if row["benchmark"] == bench and row["policy"] == policy]
            group.sort(key=lambda row: float(row["lambda"]) if row["lambda"] else -1)
            expected = 1 if policy.startswith("always_") else 10
            if len(group) != expected:
                raise ValueError(f"Expected {expected} points for {bench}/{policy}, got {len(group)}")
            if {row["n_conv"] for row in group} != {"20"}:
                raise ValueError(f"Unexpected checkpoint sample size for {bench}/{policy}")
            counts[f"{bench}/{policy}"] = len(group)
            style = STYLE[policy]
            x = [float(row["mean_ttft_ms"]) for row in group]
            y = [float(row["mean_score"]) for row in group]
            is_baseline = policy.startswith("always_")
            ax.plot(
                x,
                y,
                color=style["color"],
                marker=style["marker"],
                linestyle=style["ls"],
                linewidth=2.2 if policy != "oracle" else 1.7,
                markersize=8 if is_baseline else 4.2,
                markerfacecolor="white" if policy == "always_large" else style["color"],
                markeredgewidth=1.5 if is_baseline else 0.4,
                zorder=5 if is_baseline else 3,
            )
        ax.set_title(title, loc="left", pad=12)
        ax.set_xscale("log")
        ax.set_xlim(21, 245)
        ax.xaxis.set_major_locator(FixedLocator([25, 50, 100, 200]))
        ax.xaxis.set_major_formatter(ScalarFormatter())
        ax.xaxis.set_minor_locator(NullLocator())
        ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
        ax.set_xlabel("Mean time to first token (ms; log scale)", labelpad=10)
        ax.grid(color="#E4E4E4", linewidth=0.7)
        ax.set_axisbelow(True)
        ax.tick_params(length=3, pad=6)
        if bench == "coqa":
            ax.set_ylim(0.67, 0.83)
            ax.set_yticks([0.68, 0.72, 0.76, 0.80])
        else:
            ax.set_ylim(0.31, 0.50)
            ax.set_yticks([0.32, 0.36, 0.40, 0.44, 0.48])
    axes[0].set_ylabel("Answer F1", labelpad=10)
    handles = []
    for policy in ORDER:
        style = STYLE[policy]
        handles.append(
            Line2D(
                [],
                [],
                color=style["color"],
                marker=style["marker"],
                linestyle=style["ls"],
                linewidth=2,
                markersize=7 if policy.startswith("always_") else 4.5,
                markerfacecolor="white" if policy == "always_large" else style["color"],
                markeredgewidth=1.3,
                label=style["label"],
            )
        )
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.52, 0.98),
        ncol=5,
        frameon=False,
        fontsize=11,
        handlelength=2.1,
        columnspacing=1.45,
    )
    fig.text(
        0.535,
        0.045,
        "Llama 3B / 8B  |  20 test conversations per benchmark  |  "
        r"$\mu=0.01$; latency penalty $\lambda$ varied",
        ha="center",
        fontsize=10.5,
        color="#555555",
    )
    for extension in ("png", "pdf", "svg"):
        fig.savefig(OUT.with_suffix(f".{extension}"), dpi=250)
    plt.close(fig)
    caption = (
        "Quality-latency trade-off in the 3B/8B replay simulation on 20 CoQA and 20 QuAC test "
        "conversations (444 turns total). All recorded latency penalties are shown at fixed model-cost "
        "weight mu=0.01. The x-axis is logarithmic; higher F1 and lower latency are preferable. "
        "Single-model baselines are points; router points are connected in penalty order. "
        "The oracle uses the recorded outcomes and is not deployable. The replay assumes resident "
        "caches and path-independent outcomes; question-text features were disabled. "
        "Per-turn traces are absent from this checkpoint export, so confidence intervals are not shown."
    )
    OUT.with_suffix(".json").write_text(
        json.dumps(
            {
                "source": str(SOURCE.relative_to(ROOT)),
                "source_sha256": hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
                "mu": MU,
                "x_axis": "Mean TTFT in ms, log scale; not conversation or wall-clock time",
                "line_order": "Increasing latency penalty lambda",
                "point_counts": counts,
                "caption": caption,
                "rows": rows,
            },
            indent=2,
        )
        + "\n"
    )
    print(f"Wrote {OUT.name}.{{png,pdf,svg,json}}")


if __name__ == "__main__":
    main()
