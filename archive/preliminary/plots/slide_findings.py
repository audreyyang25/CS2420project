"""Build presentation figures from the repo's preliminary results.

Run from any directory with the project's plotting environment:
    .venv/bin/python archive/preliminary/plots/slide_findings.py

Writes PNG, editable SVG and PDF figures, a preview, source data and a ZIP to
archive/preliminary/plots/slide_findings/. No model runs, original figures or input files are changed.
The A40 QA figure uses the documented summary in RESULTS.md because its raw
snapshot is not present in this checkout; the other figures read raw CSV results.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import re
import tempfile
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "kvroute-slide-mpl"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter

ROOT = Path(__file__).resolve().parents[3]  # the repo root
RESULTS = ROOT / "archive" / "preliminary" / "results"
OUT = ROOT / "archive" / "preliminary" / "plots" / "slide_findings"
INK, MUTED, GRID = "#18252F", "#52616D", "#E3E8EC"
BLUE, TEAL, ORANGE, GRAY = "#2864B7", "#07856D", "#C95A29", "#A7B2BD"
PALE = "#E4EAF0"

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 15,
        "axes.labelcolor": INK,
        "text.color": INK,
        "xtick.color": MUTED,
        "ytick.color": INK,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.spines.bottom": False,
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
    }
)


def read_csv(name):
    with (RESULTS / name).open() as stream:
        return list(csv.DictReader(stream))


def canvas(title, subtitle, footer, second_footer="", *, left=0.12):
    fig, ax = plt.subplots(figsize=(12, 7))
    fig.subplots_adjust(left=left, right=0.95, bottom=0.235, top=0.73)
    fig.text(0.055, 0.94, title, fontsize=24, weight="bold", va="top")
    fig.text(0.055, 0.865, subtitle, fontsize=15, color=MUTED, va="top")
    fig.text(0.055, 0.095, footer, fontsize=11, color=MUTED, va="top")
    if second_footer:
        fig.text(0.055, 0.055, second_footer, fontsize=11, color=MUTED, va="top")
    return fig, ax


def style(ax, axis="y"):
    ax.grid(axis=axis, color=GRID, linewidth=0.9)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, pad=10)


def save(fig, stem):
    for extension in ("png", "svg", "pdf"):
        fig.savefig(OUT / f"{stem}.{extension}", dpi=200)
    plt.close(fig)
    print(f"wrote {stem} (PNG / SVG / PDF)")


def switching_delay():
    source = read_csv("exp1_ttft_summary.csv")
    scenarios = [("cold", 0), ("switchback", 2048), ("warm", 0)]
    rows = [
        next(
            row
            for row in source
            if row["tag"] == "large"
            and int(row["history_len"]) == 32768
            and row["scenario"] == scenario
            and int(row["missed_len"]) == gap
        )
        for scenario, gap in scenarios
    ]
    times = [float(row["median"]) for row in rows]
    fig, ax = canvas(
        "Reusing a cache avoids seconds of waiting",
        "Time to first token with 32k history tokens · Llama 70B (FP8)",
        "Measured on one H200 with vLLM; one request at a time. Median of 6 runs after warmup.",
        "The returning model already holds 30k tokens and processes the missing 2k plus the new user turn.",
        left=0.32,
    )
    labels = [
        "Read the whole history",
        "Return to a cached model\n(only 2k history tokens missing)",
        "Keep using the same model\n(history already cached)",
    ]
    bars = ax.barh([2, 1, 0], times, height=0.49, color=[ORANGE, BLUE, TEAL])
    ax.set_yticks([2, 1, 0], labels, fontsize=14)
    ax.set_xlim(0, 7.6)
    ax.set_xticks([0, 2, 4, 6])
    ax.set_xlabel("Seconds until the first response token", labelpad=15)
    style(ax, "x")
    for bar, value in zip(bars, times, strict=True):
        ax.text(
            value + 0.12,
            bar.get_y() + bar.get_height() / 2,
            f"{value:.2f} s",
            va="center",
            fontsize=19,
            weight="bold",
        )
    save(fig, "01_cache_reuse_delay")
    return {"source": "archive/preliminary/results/exp1_ttft_summary.csv", "rows": rows}


def switching_overhead():
    source = read_csv("exp2_summary.csv")
    rows = [
        next(row for row in source if row["dataset"] == dataset and row["policy"] == "heuristic")
        for dataset in ("bfcl_multi_turn_base", "ultrachat_200k")
    ]
    extra = [100 * float(row["frac_latency_from_switches"]) for row in rows]
    base = [100 - value for value in extra]
    fig, ax = canvas(
        "Switching overhead depends on the workload",
        "Switches caused 28% of estimated prompt-processing time on BFCL",
        "Simulation with a simple escalation rule: 200 BFCL traces and 1,000 UltraChat conversations.",
        "Prompt processing only, not total response time. "
        "Latency fitted from H200 measurements; no cache eviction.",
        left=0.19,
    )
    ax.barh([1, 0], base, height=0.43, color=PALE, label="Process each new turn")
    ax.barh([1, 0], extra, left=base, height=0.43, color=ORANGE, label="Extra work from switching")
    ax.set_yticks([1, 0], ["BFCL\n(tool use)", "UltraChat\n(conversation)"])
    ax.set_ylim(-0.65, 1.65)
    ax.set_xlim(0, 100)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.xaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    ax.set_xlabel("Share of estimated prompt-processing time", labelpad=15)
    style(ax, "x")
    for y, value, start in zip([1, 0], extra, base, strict=True):
        if value > 10:
            ax.text(
                start + value / 2,
                y,
                f"{value:.1f}%",
                color="white",
                ha="center",
                va="center",
                fontsize=21,
                weight="bold",
            )
        else:
            ax.annotate(
                f"{value:.1f}% from switching",
                (start + value / 2, y + 0.23),
                xytext=(-5, 19),
                textcoords="offset points",
                ha="right",
                fontsize=15,
                color=ORANGE,
                weight="bold",
            )
    ax.legend(
        loc="upper left", bbox_to_anchor=(-0.01, 1.2), ncol=2, frameon=False, fontsize=13, handlelength=1.3
    )
    save(fig, "02_switching_overhead")
    return {"source": "archive/preliminary/results/exp2_summary.csv", "rows": rows, "kind": "simulation"}


def translation_timing():
    rows = read_csv("exp3_timing.csv")
    history = np.array([int(row["hist_len"]) for row in rows])
    translate = np.array([1000 * float(row["translate_s"]) for row in rows])
    reread = np.array([1000 * float(row["prefill_8b_s"]) for row in rows])
    fig, ax = canvas(
        "Translation saves more time as history grows",
        "Llama 3B → 8B · At 8k tokens: 37 ms to translate, 254 ms to reread",
        "Measured on one H200 in Hugging Face Transformers, bf16, batch size 1; "
        "median of 7 runs after 2 warmups.",
        "History processing only, not full-router latency. The source model's cache already exists.",
    )
    ax.plot(history, reread, color=ORANGE, marker="o", markersize=8, linewidth=3)
    ax.plot(history, translate, color=TEAL, marker="o", markersize=8, linewidth=3)
    for h, tr, rr in zip(history, translate, reread, strict=True):
        dy = 22 if h < 2048 else 15
        ax.annotate(
            f"{rr / tr:.1f}\N{MULTIPLICATION SIGN}",
            (h, rr),
            xytext=(0, dy),
            textcoords="offset points",
            ha="center",
            fontsize=15,
            weight="bold",
        )
    ax.text(9100, reread[-1], "Reread history", color=ORANGE, va="center", fontsize=16, weight="bold")
    ax.text(9100, translate[-1], "Translate cache", color=TEAL, va="center", fontsize=16, weight="bold")
    ax.set_xscale("log", base=2)
    ax.set_xticks(history, ["512", "1k", "2k", "4k", "8k"])
    ax.set_xlim(430, 21000)
    ax.set_ylim(0, 305)
    ax.set_yticks([0, 50, 100, 150, 200, 250, 300])
    ax.set_ylabel("History-processing time (ms)", labelpad=15)
    ax.set_xlabel("History length (tokens; each step doubles)", labelpad=15)
    style(ax)
    save(fig, "03_translation_time")
    return {"source": "archive/preliminary/results/exp3_timing.csv", "rows": rows, "kind": "measured component timing"}


def qa_scores():
    text = (ROOT / "RESULTS.md").read_text()
    summary_line = next(line for line in text.splitlines() if line.startswith("| Accuracy kept, small"))
    matches = re.findall(r"(CoQA|QuAC) \((?:F1 )?([0-9.]+) vs ([0-9.]+)\)", summary_line)
    if [name for name, _, _ in matches] != ["CoQA", "QuAC"]:
        raise ValueError("Cannot locate the documented A40 F1 comparison in RESULTS.md")
    names = [name for name, _, _ in matches]
    translated = [100 * float(score) for _, score, _ in matches]
    cold = [100 * float(score) for _, _, score in matches]
    fig, ax = canvas(
        "QA scores stayed close on CoQA, fell more on QuAC",
        "Llama 3B → 8B · Preliminary A40 snapshot; 40 conversations per benchmark",
        "Train + test pooled: this is a progress snapshot, not a held-out test result. "
        "No confidence intervals available.",
        "Source: RESULTS.md's A40 summary; underlying snapshot unavailable here. "
        "Target retains shared instruction prefix.",
    )
    x = np.arange(2)
    width = 0.29
    bars_cold = ax.bar(x - width / 2, cold, width=width, color=BLUE, label="Read full history")
    bars_translated = ax.bar(x + width / 2, translated, width=width, color=TEAL, label="Translate cache")
    for bars in (bars_cold, bars_translated):
        ax.bar_label(
            bars, labels=[f"{bar.get_height():.1f}" for bar in bars], padding=7, fontsize=19, weight="bold"
        )
    ax.set_xticks(x, names, fontsize=18)
    ax.set_xlim(-0.65, 1.65)
    ax.set_ylim(0, 100)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel("Answer F1 (0-100; higher is better)", labelpad=15)
    ax.legend(loc="upper right", frameon=False, fontsize=14)
    style(ax)
    save(fig, "04_qa_scores_snapshot")
    return {
        "source": "RESULTS.md, Ridge transfer beside Heo et al., A40 snapshot",
        "source_line": summary_line,
        "kind": "documented summary; raw snapshot absent",
        "split": "train + test pooled",
        "conversations_per_benchmark": 40,
        "rows": [{"benchmark": n, "translated_f1": float(t), "cold_f1": float(c)} for n, t, c in matches],
    }


def selective_transfer():
    rows = read_csv("exp3b_per_conv.csv")
    loss = np.array([float(row["kl_full"]) for row in rows])
    selected_count = round(0.75 * len(rows))
    values = {}
    for signal in ("random", "probe_rel_l2_64"):
        selected = np.argsort([float(row[signal]) for row in rows])[:selected_count]
        values[signal] = {
            "loss_incurred": float(loss[selected].sum() / loss.sum()),
            "mean_kl_over_all_conversations": float(loss[selected].sum() / len(rows)),
        }
    stored = json.loads((RESULTS / "exp3_headline.json").read_text())["3b_kl"]["gating"]
    for signal, metrics in values.items():
        if not np.isclose(metrics["loss_incurred"], stored[signal]["transfer_75pct"]["loss_incurred"]):
            raise ValueError(f"Gating KL calculation disagrees with saved result: {signal}")
    reduction = 1 - values["probe_rel_l2_64"]["loss_incurred"] / values["random"]["loss_incurred"]
    fig, ax = canvas(
        "A 64-token check reduced prediction mismatch",
        f"{reduction:.0%} less KL than random when transferring the same 75% of conversations",
        "3B → 8B; 300 held-out UltraChat conversations. "
        "This measures prediction mismatch, not better answers.",
        "Mean KL includes zero for full rereads. Random uses one fixed seed. "
        "A latency benefit has not been established.",
        left=0.28,
    )
    signals = ["random", "probe_rel_l2_64"]
    data = [values[signal]["mean_kl_over_all_conversations"] for signal in signals]
    bars = ax.barh([1, 0], data, height=0.42, color=[GRAY, TEAL])
    ax.set_yticks([1, 0], ["Choose at random", "Use a 64-token check"], fontsize=15)
    ax.set_xlim(0, 0.04)
    ax.set_xticks([0, 0.01, 0.02, 0.03, 0.04])
    ax.set_ylim(-0.6, 1.6)
    ax.set_xlabel("Mean KL over all 300 conversations (nats/token; lower is better)", labelpad=15)
    style(ax, "x")
    for bar, value in zip(bars, data, strict=True):
        ax.text(
            value + 0.0008,
            bar.get_y() + bar.get_height() / 2,
            f"{value:.4f}",
            fontsize=20,
            weight="bold",
            va="center",
        )
    save(fig, "05_selective_transfer")
    return {
        "source": "archive/preliminary/results/exp3b_per_conv.csv",
        "validation": "KL fractions recomputed from CSV and checked against exp3_headline.json",
        "kind": "measured KL; no timing or answer-accuracy claim",
        "transfer_fraction": 0.75,
        "relative_kl_reduction_vs_random": float(reduction),
        "rows": values,
        "random_baseline": "single fixed-seed ranking, matching original analysis",
        "timing_panel_removed": "Original saving model omitted translation on rejected conversations",
    }


def preview(stems):
    fig, axes = plt.subplots(3, 2, figsize=(18, 15.75), facecolor="#E7EBEF")
    for ax in axes.flat:
        ax.axis("off")
    for ax, stem in zip(axes.flat, stems, strict=False):
        ax.imshow(plt.imread(OUT / f"{stem}.png"))
    axes.flat[-1].text(
        0.05,
        0.8,
        "Five figures for the preliminary results\n\n"
        "01  Why cached history matters\n"
        "02  How much work switching adds\n"
        "03  Where translation saves time\n"
        "04  What happens to QA scores\n"
        "05  A transfer check versus random selection\n\n"
        "Each figure: PNG · editable SVG · PDF\n"
        "Data sources: figure_sources.json",
        transform=axes.flat[-1].transAxes,
        fontsize=16,
        va="top",
        linespacing=1.6,
    )
    fig.subplots_adjust(left=0.015, right=0.985, top=0.985, bottom=0.015, hspace=0.035, wspace=0.035)
    fig.savefig(OUT / "preview.png", dpi=110)
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    builders = {
        "01_cache_reuse_delay": switching_delay,
        "02_switching_overhead": switching_overhead,
        "03_translation_time": translation_timing,
        "04_qa_scores_snapshot": qa_scores,
        "05_selective_transfer": selective_transfer,
    }
    sources = {stem: builder() for stem, builder in builders.items()}
    files = [
        RESULTS / name
        for name in [
            "exp1_ttft_summary.csv",
            "exp2_summary.csv",
            "exp3_timing.csv",
            "exp3b_per_conv.csv",
            "exp3_headline.json",
        ]
    ]
    files.append(ROOT / "RESULTS.md")
    manifest = {
        "generator": "archive/preliminary/plots/slide_findings.py",
        "command": ".venv/bin/python archive/preliminary/plots/slide_findings.py",
        "input_sha256": {
            str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest() for path in files
        },
        "figures": sources,
    }
    (OUT / "figure_sources.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
    preview(list(builders))
    with ZipFile(OUT / "slide_figures.zip", "w", ZIP_DEFLATED) as archive:
        for stem in builders:
            for extension in ("png", "svg", "pdf"):
                path = OUT / f"{stem}.{extension}"
                archive.write(path, path.name)
        for name in ("figure_sources.json", "preview.png"):
            archive.write(OUT / name, name)
    print(f"Sources, preview and ZIP: {OUT}")


if __name__ == "__main__":
    main()
