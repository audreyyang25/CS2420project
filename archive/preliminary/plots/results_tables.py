# ruff: noqa: RUF001
"""One plot per table in RESULTS.md, drawn from the CSVs in results/ that the tables were read off.

Reads archive/preliminary/results/*.csv only -- no model, no GPU, no hand-entered number. Writes archive/preliminary/plots/table_*.png.

    python archive/preliminary/plots/results_tables.py

Needs pandas and matplotlib.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
RES, OUT = REPO / "results", REPO / "plots"
SURFACE, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"


def style(ax, grid="y"):
    ax.set_facecolor(SURFACE)
    ax.grid(axis=grid, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(False)
    ax.spines["left" if grid == "x" else "bottom"].set_visible(True)
    ax.spines["left" if grid == "x" else "bottom"].set_color(AXIS)
    ax.tick_params(colors=MUTED, labelsize=9, length=0)


def finish(fig, title, subtitle, name, top=0.86):
    fig.suptitle(title, x=0.01, y=0.985, ha="left", fontsize=12.5, color=INK, fontweight="bold")
    fig.text(0.01, 0.985 - 0.33 / fig.get_figheight(), subtitle, ha="left", va="top", fontsize=9, color=INK2)
    fig.tight_layout(rect=(0, 0, 1, top), w_pad=2.5)
    fig.savefig(OUT / name, dpi=170, facecolor=SURFACE)
    plt.close(fig)
    print("wrote", OUT / name)


def end_label(ax, x, y, text, dy=0):
    ax.annotate(text, (x, y), xytext=(8, dy), textcoords="offset points", va="center", fontsize=9, color=INK2)


def ktick(v, _=None):
    return f"{int(v) // 1024}k" if v >= 1024 else f"{int(v)}"


# ------------------------------------------------------------------------------------- Exp 1
def exp1():
    df = pd.read_csv(RES / "exp1_ttft_summary.csv")
    series = [
        ("cold", 0, "cold (nothing cached)", BLUE),
        ("switchback", 8192, "switchback, missed 8k", ORANGE),
        ("switchback", 2048, "switchback, missed 2k", AQUA),
        ("warm", 0, "warm (all cached)", YELLOW),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), facecolor=SURFACE, sharey=True)
    for ax, (tag, name) in zip(axes, [("large", "70B (FP8)"), ("small", "8B")], strict=True):
        style(ax)
        for scenario, missed, label, color in series:
            d = df[(df.tag == tag) & (df.scenario == scenario) & (df.missed_len == missed)].sort_values(
                "history_len"
            )
            ax.plot(d.history_len, d["median"], color=color, lw=2, marker="o", ms=5)
            last = d.iloc[-1]
            end_label(ax, last.history_len, last["median"], f"{label}  {last['median']:.2f} s")
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xticks([1024, 2048, 4096, 8192, 16384, 32768])
        ax.xaxis.set_major_formatter(ktick)
        ax.set_xlim(850, 32768 * 5.5)
        ax.set_yticks([0.01, 0.1, 1, 10])
        ax.yaxis.set_major_formatter(lambda v, _: f"{v:g} s")
        ax.minorticks_off()
        ax.set_title(name, loc="left", fontsize=10.5, color=INK, pad=8)
        ax.set_xlabel("history length (tokens)", color=INK2, fontsize=9, loc="left")
    finish(
        fig,
        "Exp 1: time to first token by what the model already has cached",
        "Median TTFT of 6 runs, log scale on both axes. End labels give the value at a 32k-token history.",
        "table_exp1_ttft.png",
    )


# ------------------------------------------------------------------------------------- Exp 2
def exp2():
    df = pd.read_csv(RES / "exp2_summary.csv")
    policies = ["heuristic", "random_p0.1", "random_p0.2", "random_p0.3", "random_p0.5"]
    names = ["heuristic", "random\np = 0.1", "random\np = 0.2", "random\np = 0.3", "random\np = 0.5"]
    measures = [
        ("frac_tokens_from_switches", "share of prefill tokens", BLUE),
        ("frac_latency_from_switches", "share of prefill latency", ORANGE),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), facecolor=SURFACE, sharey=True)
    for ax, (ds, name) in zip(
        axes, [("bfcl_multi_turn_base", "BFCL"), ("ultrachat_200k", "ultrachat")], strict=True
    ):
        style(ax)
        d = df[df.dataset == ds].set_index("policy").loc[policies]
        x = np.arange(len(policies))
        for i, (col, label, color) in enumerate(measures):
            v = d[col].to_numpy() * 100
            bars = ax.bar(x + (i - 0.5) * 0.38, v, width=0.35, color=color, label=label, linewidth=0)
            ax.bar_label(bars, labels=[f"{y:.0f}" for y in v], fontsize=8.5, color=INK2, padding=2)
        ax.set_xticks(x, names)
        ax.set_ylim(0, 80)
        ax.yaxis.set_major_formatter(lambda v, _: f"{v:g}%")
        ax.set_title(name, loc="left", fontsize=10.5, color=INK, pad=8)
    axes[0].legend(frameon=False, fontsize=9, labelcolor=INK2, loc="upper left")
    finish(
        fig,
        "Exp 2: how much prefill is caused by switching models",
        "Simulated. The latency share is also what a free cache transfer would save.",
        "table_exp2_switch_share.png",
    )


# ------------------------------------------------------------------------------------ Exp 3a
def exp3_ksweep():
    df = pd.read_csv(RES / "exp3_ksweep.csv")
    x = np.arange(len(df))
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.9), facecolor=SURFACE)
    panels = [
        ("val_loss_full_mean", "val_loss_full_se", "ΔNLL vs cold (nats/token)"),
        ("val_kl_mean", "val_kl_se", "KL(cold ‖ translated) (nats/token)"),
    ]
    for ax, (m, se, name) in zip(axes, panels, strict=False):
        style(ax)
        ax.errorbar(x, df[m], yerr=df[se], fmt="o", color=BLUE, ms=7, lw=1.5, capsize=0)
        for xi, v in zip(x, df[m], strict=True):
            ax.annotate(
                f"{v:+.3f}" if "loss" in m else f"{v:.3f}",
                (xi, v),
                xytext=(9, 0),
                textcoords="offset points",
                va="center",
                fontsize=9,
                color=INK2,
            )
        ax.set_title(name, loc="left", fontsize=10, color=INK, pad=8)
    axes[0].axhline(0, color=AXIS, lw=1)
    axes[1].set_ylim(0, None)
    ax = axes[2]
    style(ax)
    for col, label, color in [("K_r2_heldout_mean", "keys", BLUE), ("V_r2_heldout_mean", "values", ORANGE)]:
        ax.plot(x, df[col], color=color, lw=2, marker="o", ms=6)
        end_label(ax, x[-1], df[col].iloc[-1], f"{label}  {df[col].iloc[-1]:.2f}")
    ax.set_ylim(0.5, 1)
    ax.set_title("Held-out R² of the fit", loc="left", fontsize=10, color=INK, pad=8)
    for ax in axes:
        ax.set_xticks(x, [f"k = {k}" for k in df.k])
        ax.set_xlim(-0.4, len(df) - 0.2)
    axes[2].set_xlim(-0.4, len(df) + 0.1)
    finish(
        fig,
        "Exp 3a: choosing k, the number of source layers per target layer",
        "40 held-out conversations, full translation. Bars are ± 1 standard error. k = 8 was used.",
        "table_exp3a_ksweep.png",
        top=0.83,
    )


def exp3_quality():
    df = pd.read_csv(RES / "exp3_quality_summary_allconvs.csv").set_index("condition")
    rows = [
        ("cold", "cold prefill (upper bound)"),
        ("hybrid_1024", "hybrid, last 1024 recomputed"),
        ("hybrid_256", "hybrid, last 256 recomputed"),
        ("hybrid_64", "hybrid, last 64 recomputed"),
        ("full", "full translation"),
        ("shuffled", "other conversation's cache (control)"),
        ("nohist", "no history (lower bound)"),
    ]
    y = np.arange(len(rows))[::-1]
    labels = [f"{name}  (n = {int(df.n[key])})" for key, name in rows]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), facecolor=SURFACE, sharey=True)
    ax = axes[0]
    style(ax, grid="x")
    kl = np.array([df.kl_to_cold[k] for k, _ in rows])
    bars = ax.barh(y, kl, height=0.62, color=BLUE, linewidth=0)
    ax.bar_label(bars, labels=[f"{v:.3f}" for v in kl], fontsize=9, color=INK2, padding=4)
    ax.set_xlim(0, 1)
    ax.set_yticks(y, labels)
    ax.tick_params(axis="y", labelcolor=INK, labelsize=9.5)
    ax.set_title("KL to cold (nats/token) — lower is closer", loc="left", fontsize=10, color=INK, pad=8)
    ax = axes[1]
    style(ax, grid="x")
    top1 = np.array([df.top1_agree[k] for k, _ in rows]) * 100
    ax.hlines(y, 70, top1, color=GRID, lw=2)
    ax.plot(top1, y, "o", color=BLUE, ms=8)
    for v, yi in zip(top1, y, strict=True):
        ax.annotate(
            f"{v:.1f}%",
            (v, yi),
            xytext=(9, 0),
            textcoords="offset points",
            va="center",
            fontsize=9,
            color=INK2,
        )
    ax.set_xlim(70, 104)
    ax.set_xticks([70, 80, 90, 100])
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:g}%")
    ax.set_title("Top-1 agreement with cold (axis starts at 70%)", loc="left", fontsize=10, color=INK, pad=8)
    finish(
        fig,
        "Exp 3a: translated cache against cold prefill, 3B → 8B",
        "300 held-out ultrachat conversations; rows with fewer cover only the histories long enough.",
        "table_exp3a_quality.png",
        top=0.84,
    )


def exp3_timing():
    df = pd.read_csv(RES / "exp3_timing.csv")
    fig, ax = plt.subplots(figsize=(7.6, 4.3), facecolor=SURFACE)
    style(ax)
    for col, label, color in [("prefill_8b_s", "8B prefill", ORANGE), ("translate_s", "translate", BLUE)]:
        ms = df[col] * 1000
        ax.plot(df.hist_len, ms, color=color, lw=2, marker="o", ms=6)
        end_label(ax, df.hist_len.iloc[-1], ms.iloc[-1], f"{label}  {ms.iloc[-1]:.0f} ms")
    for h, p, s in zip(df.hist_len, df.prefill_8b_s * 1000, df.speedup, strict=True):
        ax.annotate(
            f"{s:.1f}×",
            (h, p),
            xytext=(0, 9),
            textcoords="offset points",
            ha="center",
            fontsize=9,
            color=INK2,
        )
    ax.set_xscale("log", base=2)
    ax.set_xticks(df.hist_len)
    ax.xaxis.set_major_formatter(ktick)
    ax.minorticks_off()
    ax.set_xlim(430, 8192 * 2.3)
    ax.set_ylim(0, 290)
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:g} ms")
    ax.set_xlabel("history length (tokens)", color=INK2, fontsize=9, loc="left")
    finish(
        fig,
        "Exp 3a: translating a cache vs re-prefilling it",
        "HF transformers, bf16, batch 1. Numbers above the points: prefill time ÷ translate time.",
        "table_exp3a_timing.png",
    )


# ------------------------------------------------------------------------------------ Exp 3b
SIGNALS = {
    "logreg_cv": "CV logistic regression (probe + free features)",
    "probe_rel_l2_64": "tail probe rel. L2, N = 64",
    "probe_cos_64": "tail probe cosine, N = 64",
    "probe_rel_l2_256": "tail probe rel. L2, N = 256",
    "probe_cos_256": "tail probe cosine, N = 256",
    "src_nll": "3B mean NLL over history (free)",
    "src_entropy": "3B mean entropy over history (free)",
    "tail_nll_diff_256": "tail NLL diff (8B − 3B), N = 256",
    "tail_nll_diff_64": "tail NLL diff (8B − 3B), N = 64",
    "frac_code": "fraction code",
    "frac_digits": "fraction digits",
    "random": "random",
    "frac_json": "fraction JSON",
    "n_turns": "number of turns",
    "hist_len": "history length",
}


def exp3b_predictors():
    df = pd.read_csv(RES / "exp3b_predictors.csv").sort_values("auroc")
    y = np.arange(len(df))
    colors = [MUTED if s == "random" else BLUE for s in df.signal]
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.6), facecolor=SURFACE, sharey=True)
    panels = [
        ("auroc", 0.5, "AUROC for a bad transfer (0.5 = chance)", (0.3, 1.0)),
        ("spearman", 0.0, "Spearman ρ with the loss (0 = none)", (-0.35, 0.85)),
    ]
    for ax, (m, ref, name, lim) in zip(axes, panels, strict=True):
        style(ax, grid="x")
        ax.axvline(ref, color=INK2, lw=1, ls=(0, (3, 2)))
        ax.hlines(y, df[f"{m}_lo"], df[f"{m}_hi"], color=colors, lw=2)
        ax.scatter(df[m], y, s=48, color=colors, zorder=3)
        for v, yi in zip(df[m], y, strict=True):
            ax.text(lim[1], yi, f"{v:.2f}", ha="right", va="center", fontsize=8.5, color=INK2)
        ax.set_xlim(*lim)
        ax.set_title(name, loc="left", fontsize=10, color=INK, pad=8)
    axes[0].set_yticks(y, [SIGNALS[s] for s in df.signal])
    axes[0].tick_params(axis="y", labelcolor=INK, labelsize=9.5)
    finish(
        fig,
        "Exp 3b: which signals predict a bad cache transfer",
        "300 conversations; loss = KL(cold ‖ full translation); bad = top quartile. Lines: 95% bootstrap CI.",
        "table_exp3b_predictors.png",
        top=0.87,
    )


if __name__ == "__main__":
    for f in (exp1, exp2, exp3_ksweep, exp3_quality, exp3_timing, exp3b_predictors):
        f()
