# ruff: noqa: RUF001, E402
"""Our 3B<->8B ridge transfer beside Heo et al. (arXiv 2608.03893) Table 1, Table 5 and Sec. 4.6."""

import collections
import json
import statistics as st
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

snap, out = sys.argv[1], sys.argv[2]
SURFACE, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
HEO, OURS = "#2a78d6", "#eb6834"


def load(name):
    by = collections.defaultdict(dict)
    for line in Path(snap, name).read_text().splitlines():
        d = json.loads(line)
        if "conv_id" in d and d["turn_idx"] > 0:
            by[(d["benchmark"], d["conv_id"], d["turn_idx"])][d["condition"]] = d
    return {k: v for k, v in by.items() if "cold" in v and "translated" in v}


up, down = load("labels_primary_convqa.src.jsonl"), load("labels_primary_down.src.jsonl")


def stats(rows, bench):
    v = [x for k, x in rows.items() if k[0] == bench]
    cold = st.mean(x["cold"]["task_score"] for x in v)
    tr = st.mean(x["translated"]["task_score"] for x in v)
    sp = st.median(x["cold"]["prefill_ms"] / x["translated"]["translate_ms"] for x in v)
    return dict(
        n=len(v),
        conv=len({k[1] for k in rows if k[0] == bench}),
        cold=cold,
        tr=tr,
        ret=100 * tr / cold,
        speed=sp,
        hist=st.median(x["cold"]["history_tokens"] for x in v),
    )


res = {(d, b): stats(r, b) for d, r in (("up", up), ("down", down)) for b in ("coqa", "quac")}
for k, v in res.items():
    print(k, {a: round(b, 3) for a, b in v.items()})


def drift(rows):
    g = collections.defaultdict(list)
    for (b, _conv, t), x in rows.items():
        if b == "coqa" and t <= 10:
            g[t].append((x["cold"]["task_score"], x["translated"]["task_score"]))
    t = sorted(g)
    gap = [100 * (st.mean(a for a, _ in g[i]) - st.mean(b for _, b in g[i])) for i in t]
    return np.array(t), np.array(gap), np.polyfit(t, gap, 1)[0], [len(g[i]) for i in t]


du, dd = drift(up), drift(down)
print("drift up slope pp/turn", round(du[2], 2), "n/turn", du[3])
print("drift down slope", round(dd[2], 2), "n/turn", dd[3])

fig, ax = plt.subplots(
    1, 3, figsize=(14.5, 4.9), facecolor=SURFACE, gridspec_kw={"width_ratios": [1.45, 1, 1]}
)


def style(a, title):
    a.set_facecolor(SURFACE)
    a.set_title(title, loc="left", fontsize=10.5, color=INK, pad=10, fontweight="bold")
    for s in ("top", "right", "left"):
        a.spines[s].set_visible(False)
    a.spines["bottom"].set_color(AXIS)
    a.tick_params(colors=MUTED, labelsize=8.5, length=0)
    a.grid(axis="y", color=GRID, lw=0.8)
    a.set_axisbelow(True)


# 1. retention
bars = [
    ("Qwen3\n14B→32B", 97.6, HEO),
    ("Qwen3\n8B→32B", 87.5, HEO),
    ("Ministral\n3B→8B", 76.2, HEO),
    ("Llama 3.1\n8B→70B", 72.8, HEO),
    ("Ministral\n3B→14B", 44.2, HEO),
    ("Ministral\n8B→14B", 41.6, HEO),
    ("Llama\n3B→8B\nCoQA", res[("up", "coqa")]["ret"], OURS),
    ("Llama\n3B→8B\nQuAC", res[("up", "quac")]["ret"], OURS),
]
a = ax[0]
style(a, "Accuracy kept after transfer, small → large")
x = np.arange(len(bars)) + np.array([0] * 6 + [0.5] * 2)
a.bar(x, [b[1] for b in bars], width=0.66, color=[b[2] for b in bars], linewidth=0)
for xi, b in zip(x, bars, strict=True):
    a.text(xi, b[1] + 1.5, f"{b[1]:.0f}%", ha="center", fontsize=8.5, color=INK2)
a.set_xticks(x)
a.set_xticklabels([b[0] for b in bars], fontsize=7, color=INK2)
a.set_ylim(0, 112)
a.yaxis.set_major_formatter(lambda v, _: f"{v:g}%")
a.set_ylabel("translated score ÷ target's own score", color=INK2, fontsize=8.5)

# 2. speedup
a = ax[1]
style(a, "Translate vs. re-prefill, by history length")
a.plot([64, 8192, 32768], [4, 17, 25], color=HEO, lw=2, marker="o", ms=7, mec=SURFACE, mew=2)
a.plot([64, 8192, 32768], [3, 5, 7], color=HEO, lw=2, marker="o", ms=7, mec=SURFACE, mew=2, ls=(0, (4, 2)))
a.text(1500, 14.5, "Heo small→large\n(14B→32B)", color=INK2, fontsize=8, ha="right")
a.text(9000, 3.6, "Heo large→small", color=INK2, fontsize=8)
for d, mk, lab in (("up", "o", "ours 3B→8B"), ("down", "D", "ours 8B→3B")):
    xs = [res[(d, b)]["hist"] for b in ("coqa", "quac")]
    ys = [res[(d, b)]["speed"] for b in ("coqa", "quac")]
    a.plot(xs, ys, color=OURS, lw=0, marker=mk, ms=8, mec=SURFACE, mew=2)
    a.text(xs[1] * 1.25, ys[1], f"{lab}\n{ys[0]:.1f}× / {ys[1]:.1f}×", color=INK2, fontsize=8, va="center")
a.axhline(1, color=AXIS, lw=1)
a.text(40, 1.08, "break-even", color=MUTED, fontsize=7.5)
a.set_xscale("log")
a.set_yscale("log")
a.set_xlim(35, 60000)
a.set_ylim(0.8, 40)
a.set_xticks([64, 512, 4096, 32768])
a.set_xticklabels(["64", "512", "4K", "32K"])
a.set_yticks([1, 2, 5, 10, 25])
a.set_yticklabels(["1×", "2×", "5×", "10×", "25×"])
a.minorticks_off()
a.set_xlabel("history tokens (log)", color=INK2, fontsize=8.5)
a.set_ylabel("re-prefill time ÷ translate time (log)", color=INK2, fontsize=8.5)

# 3. drift
a = ax[2]
style(a, "CoQA F1 lost to translation, by turn")
a.plot(du[0], du[1], color=OURS, lw=2, marker="o", ms=7, mec=SURFACE, mew=2)
a.plot(dd[0], dd[1], color=OURS, lw=2, marker="D", ms=7, mec=SURFACE, mew=2, ls=(0, (4, 2)))
a.text(10.2, du[1][-1], "3B→8B", color=INK2, fontsize=8, va="center")
a.text(10.2, dd[1][-1], "8B→3B", color=INK2, fontsize=8, va="center")
a.axhline(0, color=AXIS, lw=1)
a.set_ylim(-9, 24)
a.set_xlim(0.5, 11.6)
a.set_xticks(range(1, 11))
a.set_xlabel("turn", color=INK2, fontsize=8.5)
a.set_ylabel("target-alone F1 − translated F1 (points)", color=INK2, fontsize=8.5)
a.text(
    0.03,
    0.97,
    f"our fitted slope: {du[2]:+.2f} pt/turn up, {dd[2]:+.2f} down\n"
    "Heo (14B↔32B, figure only): gap +1.7 pt over\nturns 1–10 up; +0.33 pt/turn down",
    transform=a.transAxes,
    va="top",
    fontsize=8,
    color=INK2,
    linespacing=1.5,
)
from matplotlib.lines import Line2D

fig.legend(
    handles=[
        Line2D([], [], color=HEO, lw=6, label="Heo et al. 2026 (their pairs, their benchmarks)"),
        Line2D([], [], color=OURS, lw=6, label="ours, Llama 3B ↔ 8B, A40"),
    ],
    loc="upper right",
    bbox_to_anchor=(0.995, 1.0),
    ncol=2,
    frameon=False,
    fontsize=9,
    labelcolor=INK2,
)
fig.suptitle(
    "Ridge KV transfer: our measurements beside Heo et al.",
    x=0.008,
    y=0.995,
    ha="left",
    fontsize=13,
    color=INK,
    fontweight="bold",
)
fig.tight_layout(rect=(0, 0, 1, 0.94), w_pad=2.5)
fig.savefig(out, dpi=170, facecolor=SURFACE)
print("wrote", out)
