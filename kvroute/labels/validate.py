"""Exhibit T1: does KL to the cold reference predict the task-score drop?

The whole routing argument rests on this. If a cheap KL divergence tracks the drop in benchmark
score that a handoff causes, then predict/ can learn to gate handoffs from signals that cost
almost nothing. If it does not, KL is the wrong label and the project needs a different one --
which is a finding, not a failure, and this script is how we would know.

Per benchmark and condition, over turns where both conditions scored:

    kl          = kl_cold_vs_cond of the condition
    score_drop  = task_score(cold) - task_score(condition)    (same conv_id, same turn_idx)
    rho         = Spearman correlation between them
    p           = permutation p-value, shuffling score_drop WITHIN each conversation
    rho 95% CI  = conversation bootstrap (resample whole conversations)

Turns of one conversation share a passage and a history, so they are not independent. Shuffling
individual turns across conversations (what this did until 2026-11-18) treats them as if they were
and makes p optimistic; so would a turn-level bootstrap. Both the test and the interval therefore
treat the CONVERSATION as the unit: the p-value asks whether KL orders the drops within a
conversation better than chance, and the interval asks how much rho moves when a different set of
conversations is drawn. `n_conv` is the effective sample size to quote, not `scored`.

Spearman, not Pearson: only the monotone relationship matters, since predict/ thresholds the
signal rather than calibrating its scale.

    python -m kvroute.labels.validate kvroute/data/records/labels_primary*.jsonl
"""

from __future__ import annotations

import argparse
import glob
import json
import logging
from collections import defaultdict
from pathlib import Path

import numpy as np

from kvroute.provenance import read_jsonl

log = logging.getLogger("kvroute.labels.validate")
MIN_N = 8  # below this a rank correlation is noise; reported but flagged


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    """Pearson correlation of ranks, average ranks for ties. No scipy needed."""
    if len(x) < 2:
        return float("nan")
    rx, ry = _rank(x), _rank(y)
    rx = rx - rx.mean()
    ry = ry - ry.mean()
    denom = np.sqrt((rx**2).sum() * (ry**2).sum())
    return float((rx * ry).sum() / denom) if denom > 0 else float("nan")


def _rank(a: np.ndarray) -> np.ndarray:
    order = np.argsort(a, kind="stable")
    ranks = np.empty(len(a), dtype=float)
    ranks[order] = np.arange(len(a), dtype=float)
    # average the ranks of tied values
    _, inv, counts = np.unique(a, return_inverse=True, return_counts=True)
    for idx in np.flatnonzero(counts > 1):
        mask = inv == idx
        ranks[mask] = ranks[mask].mean()
    return ranks


def perm_pvalue(x: np.ndarray, y: np.ndarray, n_perm: int = 10_000, seed: int = 0, groups=None) -> float:
    """Two-sided permutation p-value for Spearman rho. Dependency-free.

    With `groups` (one label per element, e.g. conv_id), `y` is shuffled only within each group,
    so the null keeps every conversation's own mix of drops and only breaks the KL-to-drop pairing
    inside it. Without, all elements are exchangeable -- valid only for independent observations,
    which turns of one conversation are not.
    """
    if len(x) < 3:
        return float("nan")
    rho = spearman(x, y)
    if rho != rho:  # a constant side: no correlation to test
        return float("nan")
    rng = np.random.default_rng(seed)
    if groups is None:
        hits = sum(abs(spearman(x, rng.permutation(y))) >= abs(rho) - 1e-12 for _ in range(n_perm))
        return float((hits + 1) / (n_perm + 1))
    g = np.unique(np.asarray(groups), return_inverse=True)[1]
    base = np.argsort(g, kind="stable")  # indices, grouped
    hits = 0
    for _ in range(n_perm):
        shuffled = np.lexsort((rng.random(len(g)), g))  # same grouping, random order inside each
        yp = np.empty_like(y)
        yp[base] = y[shuffled]
        r = spearman(x, yp)
        hits += r == r and abs(r) >= abs(rho) - 1e-12
    return float((hits + 1) / (n_perm + 1))


def cluster_bootstrap_ci(
    x: np.ndarray, y: np.ndarray, groups, n_boot: int = 2000, seed: int = 0, level: float = 0.95
) -> tuple[float, float]:
    """Percentile CI for Spearman rho, resampling whole groups (conversations) with replacement.

    Resamples where rho is undefined (one side constant, common when most score drops are 0) are
    dropped; if fewer than half survive the interval is reported as undefined rather than built
    from a biased remainder.
    """
    labels, g = np.unique(np.asarray(groups), return_inverse=True)
    if len(labels) < 3:
        return float("nan"), float("nan")
    members = [np.flatnonzero(g == i) for i in range(len(labels))]
    rng = np.random.default_rng(seed)
    rhos = []
    for _ in range(n_boot):
        idx = np.concatenate([members[i] for i in rng.integers(0, len(members), len(members))])
        r = spearman(x[idx], y[idx])
        if r == r:
            rhos.append(r)
    if len(rhos) < n_boot / 2:
        return float("nan"), float("nan")
    a = (1 - level) / 2
    lo, hi = np.quantile(rhos, [a, 1 - a])
    return float(lo), float(hi)


def collect(paths) -> list[dict]:
    """Pair every non-cold record with its cold counterpart at the same (benchmark, conv, turn)."""
    # keyed by rollout too: a condition must be judged against the cold record of its OWN
    # trajectory, never the other one's.
    by_key: dict[tuple, dict[str, object]] = defaultdict(dict)
    for p in paths:
        for rec in read_jsonl(p):
            by_key[(rec.benchmark, rec.conv_id, rec.turn_idx, rec.rollout)][rec.condition] = rec
    rows = []
    for (bench, conv_id, turn, rollout), conds in by_key.items():
        cold = conds.get("cold")
        if cold is None:
            continue
        for cond, rec in conds.items():
            if cond == "cold":
                continue
            drop = (
                None
                if (cold.task_score is None or rec.task_score is None)
                else float(cold.task_score) - float(rec.task_score)
            )
            rows.append(
                {
                    "benchmark": bench,
                    "conv_id": conv_id,
                    "turn_idx": turn,
                    "condition": cond,
                    "rollout": rollout,
                    "kl": rec.kl_cold_vs_cond,
                    "score_drop": drop,
                    "cold_score": cold.task_score,
                    "cond_score": rec.task_score,
                    "ttft_ms": rec.ttft_ms,
                    "cold_ttft_ms": cold.ttft_ms,
                    "history_tokens": rec.history_tokens,
                    "is_safe": rec.is_safe,
                    "label_rule": rec.label_rule,
                    "recorded_score_drop": rec.score_drop,
                }
            )
    return rows


def calibrate_kappa(
    rows: list[dict], eps: float = 0.0, configured: float = 0.05, min_n: int = 20
) -> list[dict]:
    """Pick the KL threshold kappa from data instead of asserting it.

    `is_safe` is `score_drop <= eps AND kl <= kappa`. The task score is the thing we actually
    care about, so treat `score_drop <= eps` as ground truth and ask which kappa makes the KL
    rule agree with it most often. Reported per benchmark, because eps is per benchmark.

    Chosen by Youden's J (TPR - FPR) rather than accuracy: handoffs are mostly safe, so a rule
    that calls everything safe scores high accuracy while carrying no information. J is 0 for
    that rule by construction.

    Thresholds are swept over the observed KL values, since no threshold between two adjacent
    observations behaves differently from the lower one.
    """
    groups: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        if r["kl"] is None or r["score_drop"] is None:
            continue
        groups[r["benchmark"]].append(r)
        groups["ALL"].append(r)

    out = []
    for bench, rs in sorted(groups.items(), key=lambda kv: (kv[0] == "ALL", kv[0])):
        kl = np.array([float(r["kl"]) for r in rs])
        safe = np.array([float(r["score_drop"]) <= eps for r in rs])
        n, n_safe = len(rs), int(safe.sum())
        rec = {
            "benchmark": bench,
            "n": n,
            "eps": eps,
            "base_rate_safe": n_safe / n if n else float("nan"),
            "configured_kappa": configured,
        }
        # Degenerate: with no positives or no negatives there is nothing to separate, and any
        # kappa scores identically. Say so rather than reporting a meaningless optimum.
        if n < min_n or n_safe == 0 or n_safe == n:
            rec.update(
                degenerate=True,
                kappa_best=None,
                youden_j=None,
                accuracy=None,
                tpr=None,
                fpr=None,
                accuracy_at_configured=None,
                youden_j_at_configured=None,
            )
            out.append(rec)
            continue

        def scores(k, kl=kl, safe=safe, n=n):
            pred = kl <= k
            tp = float(((pred == 1) & (safe == 1)).sum())
            fp = float(((pred == 1) & (safe == 0)).sum())
            tn = float(((pred == 0) & (safe == 0)).sum())
            fn = float(((pred == 0) & (safe == 1)).sum())
            tpr = tp / (tp + fn) if tp + fn else 0.0
            fpr = fp / (fp + tn) if fp + tn else 0.0
            return tpr - fpr, (tp + tn) / n, tpr, fpr

        best = max(((scores(k), k) for k in sorted(set(kl.tolist()))), key=lambda t: (t[0][0], -t[1]))
        (j, acc, tpr, fpr), k_best = best
        j_cfg, acc_cfg, _, _ = scores(configured)
        rec.update(
            degenerate=False,
            kappa_best=float(k_best),
            youden_j=float(j),
            accuracy=float(acc),
            tpr=float(tpr),
            fpr=float(fpr),
            accuracy_at_configured=float(acc_cfg),
            youden_j_at_configured=float(j_cfg),
        )
        out.append(rec)
    return out


def render_kappa(cal: list[dict]) -> str:
    head = (
        f"{'benchmark':16s} {'n':>5s} {'safe%':>6s} {'k*':>7s} {'J':>6s} {'acc':>6s} "
        f"{'TPR':>5s} {'FPR':>5s} {'k_cfg':>7s} {'J@cfg':>6s} {'acc@cfg':>8s}"
    )
    lines = ["kappa calibration  (ground truth: score_drop <= eps; rule: kl <= kappa)", head, "-" * len(head)]
    for c in cal:
        if c["degenerate"]:
            why = (
                "no scored pairs"
                if c["n"] == 0
                else "all safe"
                if c["base_rate_safe"] == 1
                else "none safe"
                if c["base_rate_safe"] == 0
                else "too few"
            )
            lines.append(
                f"{c['benchmark']:16s} {c['n']:5d} {c['base_rate_safe']:5.0%}  "
                f"-- degenerate: {why}; kappa carries no information here"
            )
            continue
        lines.append(
            f"{c['benchmark']:16s} {c['n']:5d} {c['base_rate_safe']:5.0%} {c['kappa_best']:7.4f} "
            f"{c['youden_j']:6.3f} {c['accuracy']:6.1%} {c['tpr']:5.0%} {c['fpr']:5.0%} "
            f"{c['configured_kappa']:7.4f} {c['youden_j_at_configured']:6.3f} "
            f"{c['accuracy_at_configured']:8.1%}"
        )
    lines.append("")
    lines.append(
        "k* is the kappa maximising Youden's J. If it differs much from k_cfg, change "
        "safety.max_kl_cold_vs_cond"
    )
    lines.append("in configs/base.yaml and re-label -- a hand-picked kappa is a reviewer question.")
    return "\n".join(lines)


def summarise(rows: list[dict], n_perm: int = 10_000) -> list[dict]:
    out = []
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for r in rows:
        groups[(r["benchmark"], f"{r['condition']}@{r['rollout']}")].append(r)
        groups[(r["benchmark"], "ALL")].append(r)
    for (bench, cond), rs in sorted(groups.items()):
        # rho needs both signals; the KL summary does not, so an unscored benchmark still
        # reports its KL distribution instead of a column of nan.
        usable = [r for r in rs if r["kl"] is not None and r["score_drop"] is not None]
        kl_all = np.array([r["kl"] for r in rs if r["kl"] is not None], dtype=float)
        kl = np.array([r["kl"] for r in usable], dtype=float)
        drop = np.array([r["score_drop"] for r in usable], dtype=float)
        conv = [r["conv_id"] for r in usable]
        rho = spearman(kl, drop) if len(usable) >= 2 else float("nan")
        ci = cluster_bootstrap_ci(kl, drop, conv) if len(usable) >= 3 else (float("nan"), float("nan"))
        row = {
            "benchmark": bench,
            "condition": cond,
            "n_records": len(rs),
            "n_scored": len(usable),
            "spearman_kl_vs_score_drop": rho,
            # within-conversation permutation: the conversation, not the turn, is the unit
            "p_permutation": perm_pvalue(kl, drop, n_perm, groups=conv) if len(usable) >= 3 else float("nan"),
            "rho_ci_low": ci[0],
            "rho_ci_high": ci[1],
            "n_conv": len(set(conv)),
            "n_with_kl": len(kl_all),
            "mean_kl": float(kl_all.mean()) if len(kl_all) else float("nan"),
            "median_kl": float(np.median(kl_all)) if len(kl_all) else float("nan"),
            "p90_kl": float(np.quantile(kl_all, 0.9)) if len(kl_all) else float("nan"),
            "mean_score_drop": float(drop.mean()) if len(drop) else float("nan"),
            "frac_turns_score_dropped": float((drop > 0).mean()) if len(drop) else float("nan"),
            "mean_ttft_speedup_vs_cold": float(
                np.mean([r["cold_ttft_ms"] / r["ttft_ms"] for r in rs if r["ttft_ms"] > 0])
            )
            if rs
            else float("nan"),
            "underpowered": len(set(conv)) < MIN_N,
        }
        out.append(row)
    return out


def render(summary: list[dict]) -> str:
    hdr = (
        f"{'benchmark':<14}{'condition':<16}{'n':>6}{'scored':>8}{'n_conv':>7}{'rho':>8}"
        f"{'95% CI (conv)':>17}{'p':>8}{'mean_KL':>10}{'mean_drop':>11}{'ttft_x':>8}"
    )
    lines = ["Exhibit T1 -- does KL to cold predict the task-score drop?", "", hdr, "-" * len(hdr)]
    for r in summary:
        flag = "  (underpowered)" if r["underpowered"] else ""
        ci = f"[{r['rho_ci_low']:+.2f}, {r['rho_ci_high']:+.2f}]"
        lines.append(
            f"{r['benchmark']:<14}{r['condition']:<16}{r['n_records']:>6}{r['n_scored']:>8}"
            f"{r['n_conv']:>7}{r['spearman_kl_vs_score_drop']:>8.3f}"
            f"{ci:>17}{r['p_permutation']:>8.3f}"
            f"{r['mean_kl']:>10.4f}{r['mean_score_drop']:>11.4f}"
            f"{r['mean_ttft_speedup_vs_cold']:>8.2f}{flag}"
        )
    lines += [
        "",
        "p: permutation within conversations; CI: bootstrap over conversations. n_conv is the "
        "sample size that counts. Read rows per condition -- ALL pools conditions, and text alone "
        "can manufacture a correlation. underpowered = fewer than "
        f"{MIN_N} conversations.",
    ]
    unscored = [r for r in summary if r["n_scored"] == 0]
    if unscored:
        lines += [
            "",
            "Rows with scored=0 have no task_score on either side: the benchmark's scorer "
            "returned None, so T1 cannot be computed for them yet.",
        ]
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("records", nargs="+", help="TurnRecord JSONL paths or globs")
    ap.add_argument("--out", default=None, help="write the summary CSV + JSON here (stem)")
    ap.add_argument("--n-perm", type=int, default=10_000)
    ap.add_argument(
        "--eps",
        type=float,
        default=0.0,
        help="score_drop <= eps counts as safe (ground truth for calibration)",
    )
    ap.add_argument(
        "--kappa",
        type=float,
        default=None,
        help="the configured KL threshold to compare against; "
        "default: safety.max_kl_cold_vs_cond from configs/base.yaml",
    )
    ap.add_argument("--no-calibrate", action="store_true", help="skip the kappa sweep")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    paths = sorted({p for pat in args.records for p in glob.glob(pat)})
    if not paths:
        raise SystemExit(f"no record files matched {args.records}")
    rows = collect(paths)
    if not rows:
        raise SystemExit(f"{len(paths)} file(s) read but no non-cold record had a cold counterpart")
    summary = summarise(rows, args.n_perm)
    print(render(summary))

    cal = None
    if not args.no_calibrate:
        kappa = args.kappa
        if kappa is None:
            try:
                from kvroute.config import load_config

                kappa = float(load_config("base")["safety"]["max_kl_cold_vs_cond"])
            except Exception:
                kappa = 0.05
        cal = calibrate_kappa(rows, eps=args.eps, configured=kappa)
        print()
        print(render_kappa(cal))

    if args.out:
        stem = Path(args.out)
        stem.parent.mkdir(parents=True, exist_ok=True)
        import csv

        with stem.with_suffix(".csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(summary[0]))
            w.writeheader()
            w.writerows(summary)
        if cal:
            with stem.with_name(stem.name + "_kappa").with_suffix(".csv").open("w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(cal[0]))
                w.writeheader()
                w.writerows(cal)
        stem.with_suffix(".json").write_text(
            json.dumps(
                {
                    "exhibit": "T1",
                    "sources": paths,
                    "n_pairs": len(rows),
                    "summary": summary,
                    "kappa_calibration": cal,
                },
                indent=2,
            )
        )
        log.info("wrote %s.csv and %s.json", stem, stem)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
