"""Diagnostic for the k sweep: is next-turn NLL on ultrachat sensitive to the cache at all?

On the k-sweep validation conversations, compare to cold prefill: no history, another conversation's
translated cache, and full translation at k = 1, 4, 8. Report delta NLL, KL(cold || condition) and top-1
agreement with cold over the target tokens.
"""
import json

import numpy as np
import torch

from kvt import DEV, LinearKVMapper, Pair, build_cache, content_kv, split_conv
from kvtransfer.hf import forward_with_cache
from common import RESULTS, load_ultrachat, set_seed


@torch.no_grad()
def target_logp(pair, cache, past_len, tail, n_target):
    ids = torch.tensor([tail], device=DEV)
    out = pair.tgt(input_ids=ids, use_cache=False) if cache is None else forward_with_cache(pair.tgt, cache, ids, past_len=past_len)
    return torch.log_softmax(out.logits[0, -n_target - 1:-1].float(), -1)


def main():
    set_seed()
    pair = Pair()
    mappers = {k: LinearKVMapper.load(RESULTS / f"exp3_mapper_k{k}.pt") for k in (1, 4, 8)}
    convs = load_ultrachat("train_sft", n=8000, min_turns=1)
    val = [c for c in convs if sum(m["role"] == "assistant" for m in c["messages"]) >= 2][:40]  # same as fit_mapper
    res = {}
    prev = None
    for c in val:
        hist, tgt, last_user = split_conv(pair.tok, c["messages"])
        H, T = len(hist), len(tgt)
        y = torch.tensor(tgt, device=DEV)
        ref = target_logp(pair, None, 0, hist + tgt, T)
        conds = {"nohist": target_logp(pair, None, 0, last_user + tgt, T)}
        src_kv, _ = content_kv(pair.src, pair.src_codec, torch.tensor([hist], device=DEV), pair.Ls)
        for k, m in mappers.items():
            mapped = m.map_content(src_kv)
            conds[f"full_k{k}"] = target_logp(pair, build_cache(pair, mapped, H - 1), H - 1, hist[H - 1:] + tgt, T)
            if k == 8:
                if prev is not None:
                    conds["shuffled_k8"] = target_logp(pair, build_cache(pair, prev[1], prev[0] - 1), prev[0] - 1, hist[H - 1:] + tgt, T)
                prev = (H, mapped)
        nll_ref = -ref.gather(1, y[:, None]).mean()
        for name, lp in conds.items():
            r = res.setdefault(name, {"dnll": [], "kl": [], "agree": []})
            r["dnll"].append(float(-lp.gather(1, y[:, None]).mean() - nll_ref))
            r["kl"].append(float((ref.exp() * (ref - lp)).sum(-1).mean()))
            r["agree"].append(float((lp.argmax(-1) == ref.argmax(-1)).float().mean()))
    out = {}
    for name, r in res.items():
        out[name] = {m: (float(np.mean(v)), float(np.std(v) / np.sqrt(len(v)))) for m, v in r.items()}
        out[name]["n"] = len(r["dnll"])
        print(f"{name:12s} dNLL {out[name]['dnll'][0]:+.4f}±{out[name]['dnll'][1]:.4f}  "
              f"KL {out[name]['kl'][0]:.4f}±{out[name]['kl'][1]:.4f}  top1-agree {out[name]['agree'][0]:.3f}  n={out[name]['n']}")
    (RESULTS / "exp3_ksweep_diag.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
