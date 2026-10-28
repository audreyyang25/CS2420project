"""Exp 3a: calibrate and fit the 3B -> 8B KV mapper (Heo et al. §3, via the vendored kvtransfer repo).

1. Calibration: run both models over ultrachat train_sft conversations; accumulate cross-layer second
   moments of RoPE-stripped K and of V (kvtransfer MomentAccumulator, streaming, no raw KV kept).
   Tokens are subsampled with stride 4 starting at position 1 (BOS excluded).
2. Layer selection: head-averaged single-source R^2 for every (source, target) layer pair, mean of K and V;
   top-k source layers per target layer.
3. Ridge: centered, lambda = 0.01, separate K and V maps on the concatenated k x 1024 features.
4. k sweep over {1, 4, 8} on validation conversations (train_sft, disjoint from calibration), 8B with the
   fully translated history: next-turn delta NLL vs cold, and KL(cold || translated) on the target tokens.
   k is selected by KL (delta NLL on reference text was too noisy to rank k; see diag_ksweep.py).
   The best k is saved as exp3_mapper.pt.
5. Per-layer held-out R^2 / cosine on raw KV from another disjoint set of conversations.

The 3b test set comes from test_sft, so it overlaps none of these.
"""
import argparse
import csv
import json
import shutil
import time

import numpy as np
import torch

from kvt import DEV, LinearKVMapper, Pair, build_cache, content_kv, kl_agree, nll_with_cache, r2_cos, split_conv
from kvtransfer.calibration import CalibrationStats, extract_content_kv
from kvtransfer.hf import model_spec
from kvtransfer.mapper import Mapper
from kvtransfer.ridge import MomentAccumulator
from kvtransfer.select import selection_score
from common import RESULTS, chat_ids, load_ultrachat, log_config, set_seed

KS = [1, 4, 8]
LAM = 0.01
STRIDE = 4


def calibrate(pair, convs, max_len, target_samples):
    stats = CalibrationStats(model_spec(pair.src), model_spec(pair.tgt), STRIDE, seq_len=0)
    p, q = pair.Ls * 1024, pair.Lt * 1024
    for kind in "KV":
        stats.acc[kind] = MomentAccumulator(p, q, device=DEV)
    t0, used = time.time(), 0
    for c in convs:
        ids = torch.tensor([chat_ids(pair.tok, c["messages"])[:max_len]], device=DEV)
        T = ids.shape[1]
        pos = torch.arange(T, device=DEV)
        with torch.no_grad():
            sc = pair.src(input_ids=ids, use_cache=True, logits_to_keep=1).past_key_values
            tc = pair.tgt(input_ids=ids, use_cache=True, logits_to_keep=1).past_key_values
        for kind in "KV":
            x = extract_content_kv(pair.src, pair.src_codec, sc, pair.Ls, pos, kind, STRIDE, offset=1)
            y = extract_content_kv(pair.tgt, pair.tgt_codec, tc, pair.Lt, pos, kind, STRIDE, offset=1)
            stats.acc[kind].update(x, y)
        del sc, tc
        used += 1
        stats.n_seqs += 1
        stats.seq_len = max(stats.seq_len, T)
        if used % 50 == 0:
            print(f"[calib] {used} convs, {stats.acc['K'].n} samples, {time.time() - t0:.0f}s", flush=True)
        if stats.acc["K"].n >= target_samples:
            break
    return stats, used


def collect_raw(pair, convs, max_tokens, max_len, gen):
    """Subsampled raw (src, tgt) content KV from a few conversations (BOS excluded), fp16."""
    src = [[[], []] for _ in range(pair.Ls)]
    tgt = [[[], []] for _ in range(pair.Lt)]
    for c in convs:
        ids = torch.tensor([chat_ids(pair.tok, c["messages"])[:max_len]], device=DEV)
        ks, _ = content_kv(pair.src, pair.src_codec, ids, pair.Ls)
        kt, _ = content_kv(pair.tgt, pair.tgt_codec, ids, pair.Lt)
        T = ids.shape[1]
        sel = (torch.randperm(T - 1, generator=gen)[: min(T - 1, max_tokens // len(convs) + 1)] + 1).to(DEV)
        for store, kv in ((src, ks), (tgt, kt)):
            for l, (k, v) in enumerate(kv):
                store[l][0].append(k[sel].half())
                store[l][1].append(v[sel].half())
    cat = lambda xs: [[torch.cat(a) for a in layer] for layer in xs]  # noqa: E731
    return cat(src), cat(tgt)


@torch.no_grad()
def val_nll(pair, mapper, val):
    """mean (and s.e.) over conversations of NLL(target | translated) - NLL(target | cold), and of KL(cold || translated)."""
    losses, kls = [], []
    for c in val:
        hist, tgt = c["hist"], c["tgt"]
        H = len(hist)
        src_kv, _ = content_kv(pair.src, pair.src_codec, torch.tensor([hist], device=DEV), pair.Ls)
        mapped = mapper.map_content(src_kv)
        full, _, _, lp = nll_with_cache(pair, build_cache(pair, mapped, H - 1), H - 1, hist[H - 1:] + tgt, len(tgt),
                                        return_logp=True)
        losses.append(float(full.mean()) - c["cold"])
        kls.append(kl_agree(c["cold_logp"], lp)[0])
    se = lambda v: float(np.std(v) / np.sqrt(len(v)))  # noqa: E731
    return float(np.mean(losses)), se(losses), float(np.mean(kls)), se(kls)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--calib-samples", type=int, default=150_000, help="subsampled calibration tokens (stride 4)")
    ap.add_argument("--max-len", type=int, default=2048)
    ap.add_argument("--n-val", type=int, default=40)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    set_seed()
    gen = torch.Generator().manual_seed(0)
    sfx = "_smoke" if args.smoke else ""
    if args.smoke:
        args.calib_samples, args.n_val = 5_000, 4
    pair = Pair()

    convs = load_ultrachat("train_sft", n=8000 if not args.smoke else 400, min_turns=1)
    multi = [c for c in convs if sum(m["role"] == "assistant" for m in c["messages"]) >= 2]
    val = multi[: args.n_val]
    val_ids = {c["id"] for c in val}
    rest = [c for c in convs if c["id"] not in val_ids]
    held, calib = rest[:30 if not args.smoke else 3], rest[30 if not args.smoke else 3:]
    log_config("exp3a_fit" + sfx, dict(vars(args), ks=KS, lam=LAM, stride=STRIDE, n_held=len(held),
                                       models=pair.config_report(),
                                       method="Heo et al. §3 via kvtransfer: top-k by head-avg single-source R2 "
                                              "(mean K,V), centered ridge, K RoPE-stripped; BOS excluded"))

    stats, used = calibrate(pair, calib, args.max_len, args.calib_samples)
    print(f"[calib] done: {used} conversations, {stats.acc['K'].n} samples")
    score = selection_score(stats, 0.0)
    np.savetxt(RESULTS / f"exp3_selection_r2{sfx}.csv", score["mean"], delimiter=",", fmt="%.4f",
               header="rows = 3B source layer, cols = 8B target layer; head-avg single-source R2, mean of K and V")

    for c in val:
        c["hist"], c["tgt"], _ = split_conv(pair.tok, c["messages"])
        nll, _, _, c["cold_logp"] = nll_with_cache(pair, None, 0, c["hist"] + c["tgt"], len(c["tgt"]), return_logp=True)
        c["cold"] = float(nll.mean())
    hs, ht = collect_raw(pair, held, 8000 if not args.smoke else 500, args.max_len, gen)

    sweep, mappers = [], {}
    for k in KS:
        m = LinearKVMapper.from_kvtransfer(Mapper.fit(stats, k=k, lam=LAM, score=score["mean"]))
        loss, se, kl, kl_se = val_nll(pair, m, val)
        layer_rows = []
        for t, layers in enumerate(m.selected):
            row = {"k": k, "target_layer": t, "source_layers": " ".join(map(str, layers)),
                   "K_fit_r2_insample": m.meta["fit_r2"]["K"][t], "V_fit_r2_insample": m.meta["fit_r2"]["V"][t]}
            for ki, kind in enumerate("KV"):
                x = torch.cat([hs[s][ki].float() for s in layers], -1)
                pred = x @ m.W[kind][t] + m.b[kind][t]
                row[f"{kind}_r2_heldout"], row[f"{kind}_cos_heldout"] = r2_cos(pred, ht[t][ki].float())
            layer_rows.append(row)
        sweep.append(dict(k=k, val_loss_full_mean=loss, val_loss_full_se=se, val_kl_mean=kl, val_kl_se=kl_se, n_val=len(val),
                          K_r2_heldout_mean=np.mean([r["K_r2_heldout"] for r in layer_rows]),
                          V_r2_heldout_mean=np.mean([r["V_r2_heldout"] for r in layer_rows]),
                          K_cos_heldout_mean=np.mean([r["K_cos_heldout"] for r in layer_rows]),
                          V_cos_heldout_mean=np.mean([r["V_cos_heldout"] for r in layer_rows])))
        mappers[k] = (m, layer_rows)
        m.save(RESULTS / f"exp3_mapper_k{k}{sfx}.pt")
        print(f"[k={k}] val loss_full {loss:+.4f} ± {se:.4f}, KL {kl:.4f} ± {kl_se:.4f} nats/tok | held-out mean R2 K {sweep[-1]['K_r2_heldout_mean']:.3f} "
              f"V {sweep[-1]['V_r2_heldout_mean']:.3f}", flush=True)

    best = min(sweep, key=lambda r: r["val_kl_mean"])["k"]
    shutil.copy(RESULTS / f"exp3_mapper_k{best}{sfx}.pt", RESULTS / f"exp3_mapper{sfx}.pt")
    with open(RESULTS / f"exp3_ksweep{sfx}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(sweep[0]))
        w.writeheader()
        w.writerows(sweep)
    with open(RESULTS / f"exp3_layer_fit{sfx}.csv", "w", newline="") as f:
        rows = [r for k in KS for r in mappers[k][1]]
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (RESULTS / f"exp3_fit_summary{sfx}.json").write_text(json.dumps(
        {"best_k": best, "sweep": sweep, "calib_conversations": used, "calib_samples": stats.acc["K"].n}, indent=2))
    print(f"[fit] best k = {best}")


if __name__ == "__main__":
    main()
