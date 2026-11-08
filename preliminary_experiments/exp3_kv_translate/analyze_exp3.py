"""Exp 3a + 3b analysis: plots, predictor table, gating curves, headline numbers."""
import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import PLOTS, RESULTS, SEED  # noqa: E402

# Signal -> sign so that larger oriented value = predicted worse transfer (fixed a priori, not fitted).
SIGNALS = {
    "probe_cos_64": -1, "probe_cos_256": -1, "probe_rel_l2_64": 1, "probe_rel_l2_256": 1,
    "tail_nll_diff_64": 1, "tail_nll_diff_256": 1, "src_nll": 1, "src_entropy": 1,
    "hist_len": 1, "n_turns": 1, "frac_code": 1, "frac_digits": 1, "frac_json": 1, "random": 1,
}
COND_ORDER = ["cold", "hybrid_1024", "hybrid_256", "hybrid_64", "full", "shuffled", "nohist"]
B = 2000


def boot_spearman(x, y, rng):
    rho = spearmanr(x, y).correlation
    n = len(x)
    bs = []
    for _ in range(B):
        i = rng.integers(0, n, n)
        bs.append(spearmanr(x[i], y[i]).correlation)
    return rho, np.nanpercentile(bs, 2.5), np.nanpercentile(bs, 97.5)


def boot_auc(s, lab, rng):
    auc = roc_auc_score(lab, s)
    n, bs = len(s), []
    for _ in range(B):
        i = rng.integers(0, n, n)
        if lab[i].min() != lab[i].max():
            bs.append(roc_auc_score(lab[i], s[i]))
    return auc, np.percentile(bs, 2.5), np.percentile(bs, 97.5)


def time_model(timing):
    """quadratic fit of 8B prefill and translation time vs history length (seconds)."""
    t8 = np.polyfit(timing.hist_len, timing.prefill_8b_s, 2)
    tr = np.polyfit(timing.hist_len, timing.translate_s, 2)
    return lambda L: np.polyval(t8, L), lambda L: np.polyval(tr, L)


def analyze_3b(pc, timing, rng, sfx, loss_col, hybrid_fmt, tag, unit):
    """Loss distribution, predictor table (Spearman, AUROC for the top quartile), CV logistic regression, gating."""
    loss = pc[loss_col].values
    out = {}
    med = np.median(loss)
    out["loss_dist"] = dict(n=len(loss), mean=loss.mean(), median=med, std=loss.std(), p10=np.percentile(loss, 10),
                               p90=np.percentile(loss, 90), max=loss.max(), min=loss.min(),
                               frac_above_2x_median=float((loss > 2 * med).mean()) if med > 0 else None,
                               frac_negative=float((loss < 0).mean()), cv=loss.std() / abs(loss.mean()),
                               top_decile_share_of_total_loss=float(np.sort(loss)[-max(1, len(loss) // 10):].sum() / loss.sum()))
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(loss, bins=40)
    ax.axvline(med, color="k", ls="--", label=f"median {med:.3f}")
    ax.axvline(2 * med, color="r", ls=":", label="2x median")
    ax.set_xlabel(unit)
    ax.set_ylabel("conversations")
    ax.set_title(f"Exp 3b: per-conversation transfer loss (n={len(loss)})")
    ax.legend()
    fig.tight_layout()
    fig.savefig(PLOTS / f"exp3b_loss_hist{tag}.png", dpi=150)

    bad = (loss >= np.percentile(loss, 75)).astype(int)
    # each signal on the conversations where it exists (N=256 probes need >= 288 history tokens)
    sigs = [s for s in SIGNALS if s in pc and pc[s].notna().mean() >= 0.95]
    rows = []
    for s in sigs:
        ok = pc[s].notna().values
        x = SIGNALS[s] * pc[s].values[ok]
        rho, lo, hi = boot_spearman(x, loss[ok], rng)
        auc, alo, ahi = boot_auc(x, bad[ok], rng)
        rows.append(dict(signal=s, orientation=SIGNALS[s], n=int(ok.sum()), spearman=rho, spearman_lo=lo, spearman_hi=hi,
                         auroc=auc, auroc_lo=alo, auroc_hi=ahi))
        for N in (64, 256, 1024):  # does the signal also track hybrid loss?
            col = hybrid_fmt.format(N)
            okh = ok & pc[col].notna().values if col in pc else None
            if okh is not None and okh.sum() > 20:
                rows[-1][f"spearman_vs_hybrid_{N}"] = spearmanr(SIGNALS[s] * pc[s].values[okh], pc[col].values[okh]).correlation

    # cross-validated logistic regression on all signals (except random), split by conversation
    feat = [s for s in sigs if s != "random" and pc[s].notna().all()]  # regressions use fully observed signals
    # cross-validated logistic regressions (split by conversation): all signals, and a "cheap" one that only
    # uses the N=64 probe plus free features, so gating does not pay for a 256-token recompute
    cheap = [s for s in feat if not s.endswith("_256")]
    if min(int(bad.sum()), int((1 - bad).sum())) >= 5:  # too few per class to cross-validate otherwise
        for name, cols in (("logreg_cv", feat), ("logreg_cheap_cv", cheap))[: 1 if cheap == feat else 2]:
            Xs = np.stack([SIGNALS[s] * pc[s].values for s in cols], 1)
            skf = StratifiedKFold(5, shuffle=True, random_state=SEED)
            oof = np.zeros(len(pc))
            for tr, te in skf.split(Xs, bad):
                clf = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=1000)).fit(Xs[tr], bad[tr])
                oof[te] = clf.predict_proba(Xs[te])[:, 1]
            pc = pc.assign(**{name: oof})
            rho, lo, hi = boot_spearman(oof, loss, rng)
            auc, alo, ahi = boot_auc(oof, bad, rng)
            rows.append(dict(signal=name, orientation=1, n=len(pc), spearman=rho, spearman_lo=lo, spearman_hi=hi, auroc=auc,
                             auroc_lo=alo, auroc_hi=ahi, features=" ".join(cols)))
    pred = pd.DataFrame(rows).sort_values("auroc", ascending=False)
    pred.to_csv(RESULTS / f"exp3b_predictors{tag}{sfx}.csv", index=False)
    out["predictors"] = pred.round(3).to_dict("records")

    # gating: transfer the conversations with the lowest predicted risk; the rest cold-prefill (loss 0)
    t8, ttr = time_model(timing)
    L = pc.hist_len.values.astype(float)
    save_each = np.maximum(t8(L) - ttr(L), 0)
    fr = np.linspace(0, 1, 41)

    def curve(score, probe_n=0):
        order = np.argsort(score)
        qloss, tsave = [], []
        probe_cost = (probe_n / L) * t8(L) if probe_n else 0 * L  # tail recompute paid on every conversation
        for f in fr:
            k = int(round(f * len(order)))
            sel = order[:k]
            qloss.append(loss[sel].sum() / len(loss))
            tsave.append((save_each[sel].sum() - np.sum(probe_cost)) / t8(L).sum())
        return np.array(qloss), np.array(tsave)

    lines = {"oracle": curve(loss), "random": curve(pc["random"].values)}
    best = [r for r in pred.signal if r not in ("random",)][:3]
    best += [s for s in ("logreg_cheap_cv",) if s in set(pred.signal) and s not in best]
    for s in best:
        sc = pc[s].values * (SIGNALS.get(s, 1))
        # probe/tail signals need the 8B to recompute the last N history tokens on every conversation
        if s.startswith(("probe", "tail")):
            n = int(s.rsplit("_", 1)[-1])
        else:  # a regression pays for the largest probe it uses
            fs = pred.set_index("signal").features.get(s) if "features" in pred else ""
            fs = fs if isinstance(fs, str) else ""
            n = 256 if "_256" in fs else 64 if "_64" in fs else 0
        if np.isnan(sc).any():  # signal missing on short histories: those conversations fall back to cold
            sc = np.where(np.isnan(sc), np.inf, sc)
        lines[s] = curve(sc, n)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    full_loss, full_save = loss.mean(), save_each.sum() / t8(L).sum()
    for name, (ql, ts) in lines.items():
        axes[0].plot(fr, ql, label=name, ls="--" if name in ("oracle", "random") else "-")
        axes[1].plot(ts / full_save, ql / full_loss, label=name, ls="--" if name in ("oracle", "random") else "-")
    axes[0].set_xlabel("fraction of conversations transferred")
    axes[0].set_ylabel(f"mean quality loss over all convs\n({unit})")
    axes[1].set_xlabel("fraction of max prefill-time saving kept")
    axes[1].set_ylabel("fraction of full-transfer quality loss incurred")
    for a in axes:
        a.grid(alpha=0.3)
        a.legend(fontsize=8)
    fig.suptitle(f"Exp 3b: gating cache transfer by signal (loss = {loss_col})")
    fig.tight_layout()
    fig.savefig(PLOTS / f"exp3b_gating_curve{tag}.png", dpi=150)

    gate = {}
    for name, (ql, ts) in lines.items():
        gate[name] = {f"transfer_{int(f * 100)}pct": dict(speedup_kept=float(ts[i] / full_save), loss_incurred=float(ql[i] / full_loss))
                      for i, f in enumerate(fr) if round(f * 100) in (50, 75, 90)}
    out["gating"] = gate
    out["full_transfer"] = dict(mean_loss=full_loss, prefill_time_saved_frac=full_save)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    sfx = "_smoke" if args.smoke else ""
    rng = np.random.default_rng(SEED)
    q = pd.read_csv(RESULTS / f"exp3_quality{sfx}.csv")
    pc = pd.read_csv(RESULTS / f"exp3b_per_conv{sfx}.csv")
    lf = pd.read_csv(RESULTS / f"exp3_layer_fit{sfx}.csv")
    timing = pd.read_csv(RESULTS / f"exp3_timing{sfx}.csv")
    fit = json.loads((RESULTS / f"exp3_fit_summary{sfx}.json").read_text())
    out = {"3a_k_sweep": fit["sweep"], "3a_best_k": fit["best_k"]}

    # ---------------- 3a
    fig, ax = plt.subplots(figsize=(7, 4))
    for (k, kind), ls in zip([(k, kd) for k in sorted(lf.k.unique()) for kd in "KV"], ["-", "--"] * 3):
        sub = lf[lf.k == k]
        ax.plot(sub.target_layer, sub[f"{kind}_r2_heldout"], ls, marker="o", ms=3, label=f"k={k} {kind}")
    ax.set_xlabel("8B target layer")
    ax.set_ylabel("held-out R²")
    ax.set_title(f"Exp 3a: per-layer held-out R², 3B -> 8B (chosen k={fit['best_k']})")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(PLOTS / "exp3_layer_r2.png", dpi=150)

    conds = [c for c in COND_ORDER if c in set(q.condition)]
    common = set.intersection(*[set(q[q.condition == c].conv_id) for c in conds])
    qc = q[q.conv_id.isin(common)]
    summ = qc.groupby("condition").nll.agg(["mean", "median", "count"]).reindex(conds)
    summ["ppl_of_mean_nll"] = np.exp(summ["mean"])
    cis = {}
    for c in conds:
        v = qc[qc.condition == c].nll.values
        bs = [rng.choice(v, len(v)).mean() for _ in range(B)]
        cis[c] = (np.percentile(bs, 2.5), np.percentile(bs, 97.5))
    summ["ci_lo"], summ["ci_hi"] = [cis[c][0] for c in conds], [cis[c][1] for c in conds]
    gap = summ.loc["nohist", "mean"] - summ.loc["cold", "mean"]
    summ["gap_recovered"] = 1 - (summ["mean"] - summ.loc["cold", "mean"]) / gap
    summ["kl_to_cold_mean"] = qc.groupby("condition").kl_to_cold.mean().reindex(conds)
    summ["top1_agree_mean"] = qc.groupby("condition").top1_agree.mean().reindex(conds)
    kl_gap = summ.loc["nohist", "kl_to_cold_mean"]
    summ["kl_gap_recovered"] = 1 - summ["kl_to_cold_mean"] / kl_gap
    summ.to_csv(RESULTS / f"exp3_quality_summary{sfx}.csv")
    out["3a_conditions"] = summ.round(4).reset_index().to_dict("records")
    allc = q.groupby("condition").agg(n=("nll", "size"), nll=("nll", "mean"), kl_to_cold=("kl_to_cold", "mean"),
                                      top1_agree=("top1_agree", "mean")).reindex(conds)
    allc.to_csv(RESULTS / f"exp3_quality_summary_allconvs{sfx}.csv")
    out["3a_conditions_all_available"] = allc.round(4).reset_index().to_dict("records")
    out["3a_n_common_convs"] = len(common)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(conds, np.exp(summ["mean"]), yerr=[np.exp(summ["mean"]) - np.exp(summ.ci_lo), np.exp(summ.ci_hi) - np.exp(summ["mean"])])
    ax.set_ylabel("perplexity on last assistant turn (exp mean NLL)")
    ax.set_title(f"Exp 3a: 8B perplexity by cache condition (n={len(common)})")
    plt.xticks(rotation=20)
    fig.tight_layout()
    fig.savefig(PLOTS / "exp3_ppl_by_condition.png", dpi=150)

    bins = np.unique(np.quantile(q.hist_len, [0, .2, .4, .6, .8, 1]))
    qc = qc.assign(len_bin=pd.cut(qc.hist_len, bins, include_lowest=True))
    fig, ax = plt.subplots(figsize=(7, 4))
    for c in conds:
        s = qc[qc.condition == c].groupby("len_bin", observed=True).agg(L=("hist_len", "median"), nll=("nll", "mean"))
        ax.plot(s.L, np.exp(s.nll), marker="o", label=c)
    ax.set_xscale("log", base=2)
    ax.set_xlabel("history length (tokens, bin median)")
    ax.set_ylabel("perplexity")
    ax.set_title("Exp 3a: perplexity vs history length")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(PLOTS / "exp3_ppl_vs_length.png", dpi=150)
    out["3a_timing"] = timing.round(4).to_dict("records")

    # ---------------- 3b: KL to cold is the primary quality loss, delta NLL vs cold the secondary
    out["3b_kl"] = analyze_3b(pc, timing, rng, sfx, loss_col="kl_full", hybrid_fmt="kl_hybrid_{}", tag="",
                              unit="KL(cold || translated), nats/token")
    out["3b_nll"] = analyze_3b(pc, timing, rng, sfx, loss_col="loss_full", hybrid_fmt="loss_hybrid_{}", tag="_nll",
                               unit="NLL(translated) - NLL(cold), nats/token")
    (RESULTS / f"exp3_headline{sfx}.json").write_text(json.dumps(out, indent=2, default=float))
    print(json.dumps(out, indent=2, default=float))


if __name__ == "__main__":
    main()
