"""Figure F4, the headline: task score vs. mean TTFT, one curve per routing policy as lambda sweeps.

Reads route/simulate.py's route_sim.csv (itself built from labels/ records) and nothing else; one
panel per benchmark, at one model-cost weight mu (`--mu`). Up and to the left is better.
always_small / always_large do not depend on lambda and are single points; the oracle is dashed
because no deployable router can match it.

    python -m kvroute.figures.f4_frontier kvroute/data/route/route_sim.csv --out kvroute/data/figures/f4
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

#: fixed policy -> hue (validated categorical order); never cycled
STYLE = {
    "ours": ("#2a78d6", "-", "ours (prices the handoff)"),
    "ours_base_rate": ("#6250d6", "-", "ours, no per-turn predictor"),
    "mtrouter_cold": ("#eb6834", "-", "cold-switch router, latency-aware"),
    "mtrouter_blind": ("#b3401a", "", "cold-switch router, latency-blind (MTRouter-style)"),
    "mtrouter": ("#7a2d12", "", "MTRouter (its estimator and rule, retrained)"),
    "mtrouter_q_blind": ("#eb6834", "--", "cold-switch, MTRouter estimator"),
    "ours_mtq": ("#2a78d6", "--", "ours, MTRouter estimator"),
    "always_translate": ("#1baf7a", "-", "always translate"),
    "random_handoff": ("#eda100", "-", "random handoff"),
    "oracle": ("#52514e", "--", "oracle"),
    "always_small": ("#e87ba4", "", "always small"),
    "always_large": ("#008300", "", "always large"),
}
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"


def load(path: Path) -> list[dict]:
    with path.open() as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        for k in ("mean_score", "mean_ttft_ms"):
            r[k] = float(r[k]) if r[k] not in ("", "None") else None
        r["lambda"] = float(r["lambda"]) if r["lambda"] not in ("", "None") else None
        r["mu"] = float(r["mu"]) if r.get("mu") not in (None, "", "None") else None
    return [r for r in rows if r["mean_score"] is not None and r["mean_ttft_ms"] is not None]


def plot(rows: list[dict], out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.size": 10.5,
            "axes.edgecolor": MUTED,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.color": GRID,
            "savefig.bbox": "tight",
        }
    )
    benches = sorted({r["benchmark"] for r in rows}, key=lambda b: (b == "all", b))
    fig, axes = plt.subplots(1, len(benches), figsize=(4.6 * len(benches), 3.8), squeeze=False)
    for ax, bench in zip(axes[0], benches, strict=True):
        by = defaultdict(list)
        for r in rows:
            if r["benchmark"] == bench:
                by[r["policy"]].append(r)
        for pol, (color, ls, label) in STYLE.items():
            pts = sorted(by.get(pol, []), key=lambda r: r["mean_ttft_ms"])
            if not pts:
                continue
            x = [p["mean_ttft_ms"] for p in pts]
            y = [p["mean_score"] for p in pts]
            if ls:
                ax.plot(x, y, ls, marker="o", markersize=4, lw=2, color=color, label=label)
            else:
                ax.scatter(x, y, s=60, marker="D", color=color, label=label, zorder=3)
        ax.set_xscale("log")
        ax.set_title("all benchmarks" if bench == "all" else bench, loc="left", fontsize=10.5, color=INK)
        ax.set_xlabel("mean time to first token (ms)")
    axes[0][0].set_ylabel("mean task score (F1)")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, fontsize=9, loc="upper center",
               bbox_to_anchor=(0.5, 0.0), ncol=4)  # fmt: skip
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out.with_suffix(".pdf"))
    fig.savefig(out.with_suffix(".png"), dpi=200)
    plt.close(fig)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("csv", help="route_sim.csv from route/simulate.py")
    ap.add_argument("--out", default="kvroute/data/figures/f4_frontier")
    ap.add_argument("--mu", type=float, default=0.0, help="which model-cost weight to plot")
    args = ap.parse_args(argv)
    src, out = Path(args.csv), Path(args.out)
    rows = [r for r in load(src) if r["mu"] is None or abs(r["mu"] - args.mu) < 1e-12]
    if not rows:
        raise SystemExit(f"{src}: no rows with both a score and a TTFT")
    plot(rows, out)
    sidecar = src.with_suffix(".json")
    meta = json.loads(sidecar.read_text())["meta"] if sidecar.exists() else None
    out.with_suffix(".json").write_text(json.dumps({"source": str(src), "source_meta": meta}, indent=1))
    print(f"wrote {out}.{{pdf,png,json}}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
