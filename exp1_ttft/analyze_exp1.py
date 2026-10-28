"""Exp 1 analysis: merge CSVs, sanity-check cache behaviour, summarise, fit a prefill-latency model, plot."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import PLOTS, RESULTS  # noqa: E402


def fit_latency_model(df):
    """TTFT(c, n) = a + b*n + d*n*(c + n/2): fixed overhead, linear (MLP) and attention terms,
    where n = tokens prefilled and c = tokens already cached. Least squares on per-point medians."""
    rows = []
    for _, r in df.iterrows():
        if r.scenario == "cold":
            c, n = 0, r.prompt_len
        else:
            c = r.cached_tokens if pd.notna(r.cached_tokens) else np.nan
            n = r.prompt_len - c
        rows.append((c, n, r.client_ttft_s))
    a = np.array([x for x in rows if not np.isnan(x[0])], dtype=float)
    c, n, y = a[:, 0], a[:, 1], a[:, 2]
    X = np.stack([np.ones_like(n), n, n * (c + n / 2)], 1)
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    pred = X @ coef
    rel = np.median(np.abs(pred - y) / y)
    return {"a_s": coef[0], "b_s_per_tok": coef[1], "d_s_per_tok2": coef[2], "median_rel_err": rel,
            "form": "ttft = a + b*n + d*n*(c + n/2); n = new tokens, c = cached tokens"}


def main():
    files = [p for p in RESULTS.glob("exp1_ttft_*.csv") if "smoke" not in p.name and "summary" not in p.name]
    df = pd.concat([pd.read_csv(p) for p in files], ignore_index=True)
    df.to_csv(RESULTS / "exp1_ttft.csv", index=False)
    d = df[df.warmup == 0].copy()
    d["missed_len"] = d["missed_len"].fillna(0).astype(int)

    # sanity: cold must not hit the prefix cache, warm must hit nearly all the history
    problems = []
    cold = d[d.scenario == "cold"]
    if (cold.cached_tokens.fillna(0) > 0).any():
        problems.append(f"cold runs with cached tokens > 0: {(cold.cached_tokens > 0).sum()}")
    warm = d[d.scenario == "warm"]
    if ((warm.cached_tokens.fillna(0)) < warm.history_len * 0.95).any():
        problems.append("warm runs with < 95% of history cached")

    g = d.groupby(["tag", "scenario", "missed_len", "history_len"])
    summ = g.client_ttft_s.agg(median="median", p90=lambda s: np.percentile(s, 90), n="count").reset_index()
    summ["server_ttft_median"] = g.server_ttft_s.median().values
    summ["cached_tokens_median"] = g.cached_tokens.median().values
    summ["prompt_len"] = g.prompt_len.first().values
    summ["prefill_tok_per_s"] = np.where(summ.scenario == "cold", summ.prompt_len / summ["median"], np.nan)
    summ.to_csv(RESULTS / "exp1_ttft_summary.csv", index=False)

    models = {}
    for tag, sub in d.groupby("tag"):
        models[tag] = fit_latency_model(sub)
        models[tag]["model"] = sub.model.iloc[0]
        models[tag]["quantization"] = sub.quantization.iloc[0]
        cs = summ[(summ.tag == tag) & (summ.scenario == "cold")]
        models[tag]["cold_curve"] = {int(L): float(t) for L, t in zip(cs.history_len, cs["median"])}
        models[tag]["prefill_tok_per_s"] = {int(L): float(t) for L, t in zip(cs.history_len, cs.prefill_tok_per_s)}
    (RESULTS / "exp1_prefill_model.json").write_text(json.dumps(models, indent=2))

    fig, ax = plt.subplots(figsize=(8, 5))
    styles = {"small": "--", "large": "-"}
    for (tag, scen, m), sub in summ.groupby(["tag", "scenario", "missed_len"]):
        label = f"{tag}: {scen}" + (f" (missed {m})" if scen == "switchback" else "")
        ax.plot(sub.history_len, sub["median"], styles.get(tag, "-"), marker="o", label=label)
        ax.fill_between(sub.history_len, sub["median"], sub.p90, alpha=0.15)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlabel("history length (tokens)")
    ax.set_ylabel("TTFT (s), median; band to p90")
    ax.set_title("Exp 1: TTFT by routing scenario")
    ax.legend(fontsize=7, ncol=2)
    ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(PLOTS / "exp1_ttft_vs_length.png", dpi=150)

    print(summ.to_string())
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "cold_curve"} for k, v in models.items()}, indent=2))
    print("SANITY:", problems or "ok")


if __name__ == "__main__":
    main()
