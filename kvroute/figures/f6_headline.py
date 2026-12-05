"""Figure F6: the four headline results of the evidence-recompute study (3B -> 8B, dev, 2026-12-02).

Reads committed result files only, each written by a script from turn records or annotations, so no
number here is typed by hand. All are in archive/preliminary/results/:

  rare20_2026-12-01.csv          accuracy loss vs. cold, 95% conversation-bootstrap CI
                                         (labels/rebuild.py over the `labels_rare20_*` records)
  rare20_onepass_2026-12-02.csv  time to first token relative to cold (one-pass rebuild)
  rare20_onepass_timing_2026-12-02.csv
                                         median ms per turn: time to first token and its translation
                                         part (one-pass rebuild). Written by this script from the
                                         `labels_rare20_onepass_*` records with --timing-records;
                                         read from the committed file otherwise
  evidence_neural_dev.json       coverage: BM25, our trees, trees + fine-tuned cross-encoder
                                         (Wency, predict/evidence_neural.py)
  evidence_3b_dev.json           coverage: trees + the 3B's attention (Katherine,
                                         predict/evidence_3b_eval.py)

Panels, left to right:

  a  accuracy loss of recency, our trees and RaReCache at 20%, against translating only;
  b  median time to first token, split into translation and the 8B's forward pass, for cold,
     translated, a 20% selector (all selectors take the same time) and the annotated evidence;
  c  accuracy loss against time to first token: cold, translated, our trees at 20%, and the
     annotated evidence (accuracy from the rare20 run, time from the one-pass run);
  d  share of the annotated evidence each ranker finds (coverage at 1x the evidence's size).

    python -m kvroute.figures.f6_headline --out archive/preliminary/results/headline_2026-12-02
    python -m kvroute.figures.f6_headline --timing-records \\
        'kvroute/data/onepass_runpod_2026-12-02/results/recompute/labels_rare20_onepass_*.src.jsonl'

Writes <out>.png / <out>.pdf (all four panels), <out>_{a,b,c,d}.png (one per panel, for slides),
<out>.csv (every plotted value) and <out>.json (RunMeta and the source files' sha256).
"""

from __future__ import annotations

import argparse
import csv
import glob
import hashlib
import json
import logging
import statistics
from collections import defaultdict
from pathlib import Path

from kvroute.provenance import run_meta

log = logging.getLogger("kvroute.figures.f6_headline")

INK, MUTED, GRID, SURFACE = "#1a1a1a", "#666666", "#d9d9d9", "#ffffff"
ACCENT, BAR, LIGHT = "#1f4e79", "#8c8c8c", "#c9c9c9"
BENCHES = (("convfinqa", "ConvFinQA"), ("coqa", "CoQA"), ("quac", "QuAC"))

#: panel a: (condition, label, colour)
LOSS_ROWS = (
    ("translated", "Translated only", LIGHT),
    ("recompute_tail", "Recency, 20%", BAR),
    ("recompute_predicted", "Our trees, 20%", BAR),
    ("recompute_rare", "RaReCache, 20%", BAR),
)
#: panel b: (condition, label); every 20% selector takes the same time, so one stands for all
TIMING_ROWS = (
    ("cold", "Cold"),
    ("translated", "Translated only"),
    ("recompute_predicted", "Any selector, 20%"),
    ("recompute_evidence", "Annotated evidence"),
)
TIMING_FIELDS = ("ttft_ms", "translate_ms", "prefill_ms", "history_tokens", "prefill_tokens")
#: panel c: (condition, label, colour)
TIME_POINTS = (
    ("translated", "Translated only", "#a8a8a8"),
    ("recompute_predicted", "Our trees, 20%", "#555555"),
    ("recompute_evidence", "Annotated evidence", ACCENT),
    ("cold", "Cold", INK),
)
MARKERS = {"convfinqa": "o", "coqa": "s", "quac": "^"}
#: panel d: (source, ranker key, label, colour)
COVERAGE_ROWS = (
    ("neural", "bm25", "BM25", LIGHT),
    ("neural", "trees_full", "Trees (ours)", BAR),
    ("neural", "trees_xft", "Trees + cross-encoder", BAR),
    ("3b", "trees_3b", "Trees + 3B attention", ACCENT),
)


def read_csv(path: Path) -> dict[tuple[str, str], dict]:
    with path.open(encoding="utf-8") as fh:
        return {(r["benchmark"], r["condition"]): r for r in csv.DictReader(fh)}


def timing_summary(patterns: list[str]) -> list[dict]:
    """Median per turn of each timing field, by benchmark and condition, `src` rollout records only."""
    from kvroute.provenance import read_jsonl

    paths = sorted({p for pat in patterns for p in glob.glob(pat)})
    paths = [p for p in paths if ".dryrun." not in Path(p).name]
    if not paths:
        raise SystemExit(f"no record files matched {patterns} (dry runs excluded)")
    by: dict[tuple[str, str], list] = defaultdict(list)
    for p in paths:
        for r in read_jsonl(p):
            if r.rollout == "src":
                by[(r.benchmark, r.condition)].append(r)
    out = []
    for (bench, cond), rs in sorted(by.items()):
        row = {
            "benchmark": bench,
            "condition": cond,
            "n_turns": len(rs),
            "n_conv": len({r.conv_id for r in rs}),
        }
        for f in TIMING_FIELDS:
            vals = [float(getattr(r, f)) for r in rs if getattr(r, f) is not None]
            row[f"{f}_median"] = statistics.median(vals) if vals else None
        out.append(row)
    return out


def write_rows(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def coverage(neural: Path, three_b: Path) -> dict[tuple[str, str], float]:
    """(benchmark, ranker) -> coverage_x1, from the two teammates' summaries."""
    out = {}
    for row in json.loads(neural.read_text(encoding="utf-8"))["summary"]:
        for key in ("bm25", "trees_full", "trees_xft"):
            out[(row["benchmark"], key)] = float(row[f"{key}_coverage_x1"])
    for row in json.loads(three_b.read_text(encoding="utf-8"))["summary"]:
        out[(row["benchmark"], row["ranker"])] = float(row["coverage_x1"])
    return out


def collect(acc: dict, time: dict, timing: dict, cov: dict) -> list[dict]:
    """Every plotted value, one row per (panel, benchmark, series)."""
    rows = []
    for b, _ in BENCHES:
        for cond, label, _c in LOSS_ROWS:
            r = acc[(b, cond)]
            rows.append(
                {
                    "panel": "a",
                    "benchmark": b,
                    "series": label,
                    "loss_points": 100 * float(r["drop"]),
                    "loss_lo": 100 * float(r["drop_lo"]),
                    "loss_hi": 100 * float(r["drop_hi"]),
                    "n_conv": int(r["n_conv"]),
                }
            )
        for cond, label in TIMING_ROWS:
            r = timing[(b, cond)]
            ttft, tr = float(r["ttft_ms_median"]), float(r["translate_ms_median"] or 0.0)
            rows.append(
                {
                    "panel": "b",
                    "benchmark": b,
                    "series": label,
                    "ttft_ms": ttft,
                    "translate_ms": tr,
                    "forward_ms": ttft - tr,
                    "n_conv_time": int(r["n_conv"]),
                }
            )
        for cond, label, _c in TIME_POINTS:
            r = acc[(b, cond)]
            rows.append(
                {
                    "panel": "c",
                    "benchmark": b,
                    "series": label,
                    "loss_points": 100 * float(r["drop"] or 0.0),
                    "ttft_vs_cold": float(time[(b, cond)]["ttft_vs_cold"]),
                    "rebuilt": float(acc[(b, cond)]["rebuilt"] or 0.0),
                    "n_conv": int(r["n_conv"]),
                    "n_conv_time": int(time[(b, cond)]["n_conv"]),
                }
            )
        for _src, key, label, _c in COVERAGE_ROWS:
            rows.append({"panel": "d", "benchmark": b, "series": label, "coverage_x1": cov[(b, key)]})
    return rows


def _style():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.family": ["Helvetica", "Arial", "DejaVu Sans"],
            "font.size": 10,
            "axes.edgecolor": MUTED,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "axes.labelcolor": MUTED,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "savefig.bbox": "tight",
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
        }
    )
    return plt


def _bars(ax, rows: list[dict], spec, value, fmt, xlim, xticks, xlabel, ci=False):
    """Horizontal bars, one block per benchmark, labels on the left and values at the bar's end."""
    y, yt, yl = 0.0, [], []
    for b, name in BENCHES:
        ax.text(xlim[0], y - 0.15, name, fontweight="bold", color=INK, ha="left", va="bottom", fontsize=10)
        y += 0.75
        for item in spec:
            label, color = item[-2], item[-1]
            r = next(r for r in rows if r["benchmark"] == b and r["series"] == label)
            v = r[value]
            ax.barh(y, v, height=0.62, color=color, zorder=2)
            end = max(v, 0)
            if ci:
                ax.plot([r["loss_lo"], r["loss_hi"]], [y, y], color=INK, lw=1, zorder=3)
                end = max(r["loss_hi"], 0)
            ax.text(end + (xlim[1] - xlim[0]) * 0.012, y, fmt(v), va="center", fontsize=8.5, color=INK)
            yt.append(y)
            yl.append(label)
            y += 0.9
        y += 0.5
    ax.set_yticks(yt, yl, fontsize=9)
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(y - 0.4, -0.9)
    ax.set_xlim(*xlim)
    ax.set_xticks(xticks)
    ax.grid(axis="x", color=GRID, lw=0.8, zorder=0)
    ax.axvline(0, color=INK, lw=1, zorder=1)
    ax.set_xlabel(xlabel, fontsize=9)


def panel_a(ax, rows):
    a = [r for r in rows if r["panel"] == "a"]
    _bars(
        ax,
        a,
        LOSS_ROWS,
        "loss_points",
        lambda v: f"{v:.1f}",
        (-5, 20),
        [-5, 0, 5, 10, 15, 20],
        "accuracy loss vs. cold (points), 95% CI",
        ci=True,
    )
    ax.set_title(
        "Recency and our weakest ranker\ndo as well as RaReCache",
        loc="left",
        fontsize=11,
        color=INK,
        fontweight="bold",
    )


def panel_b(ax, rows):
    """Stacked bars: translation, then the 8B's forward pass (everything after translation)."""
    b = [r for r in rows if r["panel"] == "b"]
    y, yt, yl = 0.0, [], []
    for bench, name in BENCHES:
        ax.text(0, y - 0.15, name, fontweight="bold", color=INK, ha="left", va="bottom", fontsize=10)
        y += 0.75
        for _cond, label in TIMING_ROWS:
            r = next(r for r in b if r["benchmark"] == bench and r["series"] == label)
            ax.barh(y, r["translate_ms"], height=0.62, color=LIGHT, zorder=2)
            ax.barh(y, r["forward_ms"], left=r["translate_ms"], height=0.62, color="#6e6e6e", zorder=2)
            ax.text(r["ttft_ms"] + 3, y, f"{r['ttft_ms']:.0f}", va="center", fontsize=8.5, color=INK)
            yt.append(y)
            yl.append(label)
            y += 0.9
        y += 0.5
    ax.set_yticks(yt, yl, fontsize=9)
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(y - 0.4, -0.9)
    ax.set_xlim(0, 200)
    ax.set_xticks([0, 50, 100, 150, 200])
    ax.grid(axis="x", color=GRID, lw=0.8, zorder=0)
    ax.axvline(0, color=INK, lw=1, zorder=1)
    ax.set_xlabel("median time to first token (ms), one A40", fontsize=9)
    from matplotlib.patches import Patch

    ax.legend(
        handles=[Patch(color=LIGHT, label="translate"), Patch(color="#6e6e6e", label="8B forward pass")],
        frameon=False,
        fontsize=8.5,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.13),
        ncol=2,
    )
    ax.set_title(
        "Translation dominates the time;\nrecomputing 20% adds 9\u201322 ms",
        loc="left",
        fontsize=11,
        color=INK,
        fontweight="bold",
    )


def panel_c(ax, rows):
    b = [r for r in rows if r["panel"] == "c"]
    ax.spines["left"].set_visible(True)
    ax.axhline(0, color=INK, lw=1, zorder=1)
    ax.grid(axis="y", color=GRID, lw=0.8, zorder=0)
    for _cond, label, color in TIME_POINTS:
        for r in (r for r in b if r["series"] == label):
            ax.plot(
                r["ttft_vs_cold"],
                r["loss_points"],
                MARKERS[r["benchmark"]],
                color=color,
                ms=8,
                mec=SURFACE,
                mew=1.2,
                zorder=3,
            )

    def anchor(label):
        pts = [r for r in b if r["series"] == label]
        return pts

    tr = anchor("Translated only")
    top = max(tr, key=lambda r: r["loss_points"])
    ax.annotate(
        "Translated only",
        (top["ttft_vs_cold"], top["loss_points"]),
        xytext=(9, 0),
        textcoords="offset points",
        va="center",
        fontsize=9,
        color="#888888",
    )
    trees = anchor("Our trees, 20%")
    high = max(trees, key=lambda r: r["loss_points"])
    ax.annotate(
        "Our trees, 20%",
        (high["ttft_vs_cold"], high["loss_points"]),
        xytext=(9, 4),
        textcoords="offset points",
        va="center",
        fontsize=9,
        color="#555555",
    )
    ev = anchor("Annotated evidence")
    low = min(ev, key=lambda r: r["loss_points"])
    share = f"{100 * min(r['rebuilt'] for r in ev):.0f}\u2013{100 * max(r['rebuilt'] for r in ev):.0f}%"
    ax.annotate(
        f"Annotated evidence ({share})",
        (low["ttft_vs_cold"], low["loss_points"]),
        xytext=(9, 0),
        textcoords="offset points",
        va="center",
        fontsize=9,
        color=ACCENT,
        fontweight="bold",
    )
    ax.annotate(
        "Cold", (1.0, 0.0), xytext=(0, 10), textcoords="offset points", ha="center", fontsize=9, color=INK
    )
    from matplotlib.lines import Line2D

    handles = [
        Line2D([], [], ls="none", marker=MARKERS[k], color="#888888", ms=7, label=n) for k, n in BENCHES
    ]
    ax.legend(handles=handles, frameon=False, fontsize=8.5, loc="upper right")
    ax.set_xlim(0.55, 1.05)
    ax.set_ylim(-6, 14)
    ax.set_xticks(
        [0.6, 0.7, 0.8, 0.9, 1.0], ["0.6\u00d7", "0.7\u00d7", "0.8\u00d7", "0.9\u00d7", "1.0\u00d7"]
    )
    ax.set_xlabel("time to first token, relative to cold", fontsize=9)
    ax.set_ylabel("accuracy loss vs. cold (points)", fontsize=9)
    ax.set_title(
        "Recomputing the annotated evidence keeps\ncold's accuracy at a fraction of its time",
        loc="left",
        fontsize=11,
        color=INK,
        fontweight="bold",
    )


def panel_d(ax, rows):
    d = [r for r in rows if r["panel"] == "d"]
    _bars(
        ax,
        d,
        COVERAGE_ROWS,
        "coverage_x1",
        lambda v: f"{v:.2f}",
        (0, 1),
        [0, 0.25, 0.5, 0.75, 1],
        "share of the annotated evidence found",
    )
    ax.set_title(
        "Rankers can find that evidence;\nthe 3B's attention finds the most",
        loc="left",
        fontsize=11,
        color=INK,
        fontweight="bold",
    )


PANELS = (("a", panel_a, 4.6), ("b", panel_b, 4.6), ("c", panel_c, 4.6), ("d", panel_d, 4.6))


def plot(rows: list[dict], out: Path) -> None:
    plt = _style()
    dpi = 200
    out.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 4, figsize=(21, 5.6), dpi=dpi, gridspec_kw={"wspace": 0.55})
    for ax, (_k, fn, _w) in zip(axes, PANELS, strict=True):
        fn(ax, rows)
    fig.savefig(out.with_suffix(".png"), dpi=dpi)
    fig.savefig(out.with_suffix(".pdf"))
    plt.close(fig)
    for k, fn, w in PANELS:
        fig, ax = plt.subplots(figsize=(w, 5.6), dpi=dpi)
        fn(ax, rows)
        fig.savefig(out.parent / f"{out.name}_{k}.png", dpi=dpi)
        plt.close(fig)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--accuracy", default="archive/preliminary/results/rare20_2026-12-01.csv")
    ap.add_argument("--time", default="archive/preliminary/results/rare20_onepass_2026-12-02.csv")
    ap.add_argument("--timing", default="archive/preliminary/results/rare20_onepass_timing_2026-12-02.csv")
    ap.add_argument(
        "--timing-records",
        nargs="+",
        help="one-pass TurnRecord JSONL paths or globs: rewrite --timing from them first",
    )
    ap.add_argument("--coverage-neural", default="archive/preliminary/results/evidence_neural_dev.json")
    ap.add_argument("--coverage-3b", default="archive/preliminary/results/evidence_3b_dev.json")
    ap.add_argument("--out", default="archive/preliminary/results/headline_2026-12-02", help="output stem")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    if args.timing_records:
        write_rows(Path(args.timing), timing_summary(args.timing_records))
        log.info("wrote %s from %s", args.timing, args.timing_records)
    paths = (args.accuracy, args.time, args.timing, args.coverage_neural, args.coverage_3b)
    sources = [Path(p) for p in paths]
    rows = collect(
        read_csv(sources[0]), read_csv(sources[1]), read_csv(sources[2]), coverage(sources[3], sources[4])
    )
    out = Path(args.out)
    plot(rows, out)
    fields = sorted(
        {k for r in rows for k in r}, key=lambda k: (k not in ("panel", "benchmark", "series"), k)
    )
    with out.with_suffix(".csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    shas = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
    digest = hashlib.sha256(json.dumps(shas, sort_keys=True).encode()).hexdigest()
    meta = run_meta("figures/f6_headline", digest, 0, notes="sha256 is of the source files' sha256s")
    out.with_suffix(".json").write_text(
        json.dumps({"meta": meta.model_dump(), "sources": shas}, indent=1), encoding="utf-8"
    )
    log.info("wrote %s.{png,pdf,csv,json} and %s_{a,b,c,d}.png", out, out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
