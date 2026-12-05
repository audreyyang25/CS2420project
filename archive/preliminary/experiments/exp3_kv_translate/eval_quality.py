"""Exp 3a/3b: per held-out conversation, the 8B's NLL on the last assistant turn under each cache condition,
plus switch-time signals computed from the history only.

Conditions (same target tokens for all):
  cold         8B prefills the real history
  nohist       8B sees only the final user turn
  full         translated KV for history[:-1]; the 8B runs the last history token (needed for its first logit)
  hybrid_N     translated KV for history[:-N]; the 8B recomputes the last N history tokens, N in {64, 256, 1024}
  shuffled     translated KV of a *different* conversation's history, then this conversation's last token + target

Signals (history only, never the target):
  probe_cos_N / probe_rel_l2_N   translated vs 8B-recomputed KV on the last N history positions (hybrid_N run)
  tail_nll_diff_N                8B NLL on those tail tokens given the translated prefix, minus the 3B's NLL on them
  src_nll / src_entropy          3B mean token NLL / predictive entropy over the history
  hist_len, n_turns, frac_code, frac_digits, frac_json, random
"""
import argparse
import csv
import json
import random
import time

import torch
import torch.nn.functional as F

from kvt import DEV, LinearKVMapper, Pair, build_cache, content_kv, greedy, kl_agree, nll_with_cache, simple_features, split_conv
from common import RESULTS, SEED, load_ultrachat, log_config, set_seed

HYBRID = [64, 256, 1024]
PROBE = [64, 256]


def probe_metrics(pred, hook, N):
    """Mean over layers of per-token-per-head cosine and per-token relative L2, K (content) and V together."""
    cos, rl2 = [], []
    for t, (pk, pv) in enumerate(pred):
        for p, true in ((pk, hook.k[t][:N]), (pv, hook.v[t][:N])):
            cos.append(F.cosine_similarity(p.reshape(-1, 8, 128), true.reshape(-1, 8, 128), dim=-1).mean())
            rl2.append(((p - true).norm(dim=-1) / true.norm(dim=-1).clamp_min(1e-6)).mean())
    return float(torch.stack(cos).mean()), float(torch.stack(rl2).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--min-hist", type=int, default=256)
    ap.add_argument("--max-hist", type=int, default=6144)
    ap.add_argument("--samples", type=int, default=5)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    set_seed()
    rng = random.Random(SEED)
    sfx = "_smoke" if args.smoke else ""
    if args.smoke:
        args.n, args.samples = 4, 1
    pair = Pair()
    mapper = LinearKVMapper.load(RESULTS / f"exp3_mapper{sfx}.pt")

    convs = []
    for c in load_ultrachat("test_sft", n=4 * args.n + 50, min_turns=2):
        hist, tgt, last_user = split_conv(pair.tok, c["messages"])
        if args.min_hist <= len(hist) <= args.max_hist and len(tgt) >= 8:
            convs.append(dict(c, hist=hist, tgt=tgt, last_user=last_user))
        if len(convs) >= args.n + 1:
            break
    log_config("exp3_eval" + sfx, dict(vars(args), hybrid=HYBRID, probe=PROBE, n_convs=len(convs) - 1,
                                       data="ultrachat_200k test_sft, history = all turns before last assistant turn"))

    qual_f = open(RESULTS / f"exp3_quality{sfx}.csv", "w", newline="")
    qual = csv.DictWriter(qual_f, fieldnames=["conv_id", "condition", "hist_len", "target_len", "nll", "kl_to_cold", "top1_agree"])
    qual.writeheader()
    per_conv = []
    samples_md = ["# Exp 3 sample generations (greedy, 64 tokens)\n"]

    # translated cache for the "shuffled" control comes from the previous conversation (last one wraps to first)
    prev_mapped = None
    order = list(range(len(convs)))
    for idx in order[: len(convs) - 1] if len(convs) > 1 else order:
        c = convs[idx]
        hist, tgt = c["hist"], c["tgt"]
        H, Tt = len(hist), len(tgt)
        t0 = time.time()
        hist_t = torch.tensor([hist], device=DEV)
        src_kv, src_logits = content_kv(pair.src, pair.src_codec, hist_t, pair.Ls, want_logits=True)
        mapped = mapper.map_content(src_kv)
        lp = torch.log_softmax(src_logits[0].float(), -1)
        src_tok_nll = -lp[:-1].gather(1, hist_t[0, 1:, None])[:, 0]
        src_entropy = float(-(lp.exp() * lp).sum(-1).mean())
        del src_logits, lp

        nll, logp = {}, {}
        nll["cold"], _, _, logp["cold"] = nll_with_cache(pair, None, 0, hist + tgt, Tt, return_logp=True)
        nll["nohist"], _, _, logp["nohist"] = nll_with_cache(pair, None, 0, c["last_user"] + tgt, Tt, return_logp=True)
        nll["full"], _, _, logp["full"] = nll_with_cache(pair, build_cache(pair, mapped, H - 1), H - 1, hist[H - 1:] + tgt, Tt,
                                                         return_logp=True)
        sig = {}
        for N in HYBRID:
            if H - N < 32:
                continue
            want_probe = N in PROBE
            r, tail_nll, hook, logp[f"hybrid_{N}"] = nll_with_cache(pair, build_cache(pair, mapped, H - N), H - N, hist[H - N:] + tgt,
                                                                  Tt, hook=want_probe, return_logp=True)
            nll[f"hybrid_{N}"] = r
            if want_probe:
                pred = [(k[H - N:], v[H - N:]) for k, v in mapped]
                sig[f"probe_cos_{N}"], sig[f"probe_rel_l2_{N}"] = probe_metrics(pred, hook, N)
                # tail_nll[i] = 8B NLL of hist[H-N+i+1]; src_tok_nll[j] = 3B NLL of hist[j+1]
                sig[f"tail_nll_diff_{N}"] = float(tail_nll.mean() - src_tok_nll[H - N:].mean())
                sig[f"tail_nll8b_{N}"] = float(tail_nll.mean())
                del hook
        other = prev_mapped if prev_mapped is not None else None
        if other is not None:
            Ho, om = other
            nll["shuffled"], _, _, logp["shuffled"] = nll_with_cache(pair, build_cache(pair, om, Ho - 1), Ho - 1, hist[H - 1:] + tgt,
                                                                     Tt, return_logp=True)
        prev_mapped = (H, mapped)

        ka = {cond: kl_agree(logp["cold"], lp) for cond, lp in logp.items()}
        del logp
        for cond, v in nll.items():
            qual.writerow(dict(conv_id=c["id"], condition=cond, hist_len=H, target_len=Tt, nll=float(v.mean()),
                               kl_to_cold=ka[cond][0], top1_agree=ka[cond][1]))
        qual_f.flush()
        row = dict(conv_id=c["id"], target_len=Tt, **simple_features(c["messages"][:-1], hist),
                   src_nll=float(src_tok_nll.mean()), src_entropy=src_entropy, random=rng.random(), **sig)
        row.update({f"nll_{k}": float(v.mean()) for k, v in nll.items()})
        row.update({f"kl_{k}": v[0] for k, v in ka.items() if k != "cold"})
        row.update({f"agree_{k}": v[1] for k, v in ka.items() if k != "cold"})
        row["loss_full"] = row["nll_full"] - row["nll_cold"]
        for N in HYBRID:
            if f"nll_hybrid_{N}" in row:
                row[f"loss_hybrid_{N}"] = row[f"nll_hybrid_{N}"] - row["nll_cold"]
        per_conv.append(row)
        print(f"[{len(per_conv)}/{len(convs) - 1}] H={H} T={Tt} cold {row['nll_cold']:.3f} full {row['nll_full']:.3f} "
              f"nohist {row['nll_nohist']:.3f} KL full {row['kl_full']:.3f} " + " ".join(f"{k} {row['nll_' + k]:.3f}" for k in nll if k.startswith("hyb"))
              + f" ({time.time() - t0:.1f}s)", flush=True)

        if len(per_conv) <= args.samples:
            samples_md.append(f"## {c['id']} (history {H} tokens)\n\n**Last user turn:** "
                              f"{c['messages'][-2]['content'][:400]!r}\n\n**Reference:** {c['messages'][-1]['content'][:300]!r}\n")
            gens = {"cold": greedy(pair, None, 0, hist), "nohist": greedy(pair, None, 0, c["last_user"]),
                    "full": greedy(pair, build_cache(pair, mapped, H - 1), H - 1, hist[H - 1:])}
            if H - 256 >= 32:
                gens["hybrid_256"] = greedy(pair, build_cache(pair, mapped, H - 256), H - 256, hist[H - 256:])
            if other is not None:
                gens["shuffled"] = greedy(pair, build_cache(pair, other[1], other[0] - 1), other[0] - 1, hist[H - 1:])
            samples_md += [f"- **{k}:** {v!r}" for k, v in gens.items()] + [""]
        torch.cuda.empty_cache()

    qual_f.close()
    keys = sorted({k for r in per_conv for k in r}, key=lambda k: (k != "conv_id", k))
    with open(RESULTS / f"exp3b_per_conv{sfx}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(per_conv)
    (RESULTS / f"exp3_samples{sfx}.md").write_text("\n".join(samples_md))
    print("done", len(per_conv))


if __name__ == "__main__":
    main()
