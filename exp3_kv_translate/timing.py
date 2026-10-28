"""Exp 3 timing: translating the 3B cache (strip 3B RoPE, map all layers, re-apply 8B RoPE, build cache)
vs the 8B prefilling the same history. HF transformers, bf16, sdpa, batch 1, CUDA-synchronised wall clock."""
import argparse
import csv
import statistics
import time

import torch

from kvt import DEV, LinearKVMapper, Pair, build_cache, from_feat, to_feat
from kvtransfer.hf import cache_layer
from common import RESULTS, chat_ids, load_ultrachat, log_config, set_seed

LENGTHS = [512, 1024, 2048, 4096, 8192]


def timed(fn, reps):
    out = []
    for i in range(reps + 2):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        if i >= 2:
            out.append(time.perf_counter() - t0)
    return statistics.median(out), out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=7)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    set_seed()
    sfx = "_smoke" if args.smoke else ""
    lengths = [512, 2048] if args.smoke else LENGTHS
    pair = Pair()
    mapper = LinearKVMapper.load(RESULTS / f"exp3_mapper{sfx}.pt")
    W = {k: [w.to(torch.bfloat16) for w in mapper.W[k]] for k in "KV"}
    b = {k: [x.to(torch.bfloat16) for x in mapper.b[k]] for k in "KV"}
    msgs = [m for c in load_ultrachat("test_sft", n=200) for m in c["messages"]]
    long_ids = chat_ids(pair.tok, msgs)
    log_config("exp3_timing" + sfx, dict(vars(args), lengths=lengths, k=mapper.k, mapper_dtype="bf16 (fp32 RoPE)"))

    rows = []
    for L in lengths:
        ids = torch.tensor([long_ids[:L]], device=DEV)
        with torch.no_grad():
            src_cache = pair.src(input_ids=ids, use_cache=True).past_key_values
        pos = torch.arange(L, device=DEV)

        @torch.no_grad()
        def translate():
            content = {}
            for s in {s for layers in mapper.selected for s in layers}:
                k, v = cache_layer(src_cache, s)
                content[s] = (to_feat(pair.src_codec.strip(k.float(), pos)).to(torch.bfloat16), to_feat(v).to(torch.bfloat16))
            mapped = []
            for t, layers in enumerate(mapper.selected):
                xk = torch.cat([content[s][0] for s in layers], -1)
                xv = torch.cat([content[s][1] for s in layers], -1)
                mapped.append((xk @ W["K"][t] + b["K"][t], xv @ W["V"][t] + b["V"][t]))
            return build_cache(pair, mapped, L, pos)

        @torch.no_grad()
        def prefill_8b():
            return pair.tgt.model(input_ids=ids, use_cache=True)

        @torch.no_grad()
        def prefill_3b():
            return pair.src.model(input_ids=ids, use_cache=True)

        t_tr, _ = timed(translate, args.reps)
        t_8b, _ = timed(prefill_8b, args.reps)
        t_3b, _ = timed(prefill_3b, args.reps)
        rows.append(dict(hist_len=L, translate_s=t_tr, prefill_8b_s=t_8b, prefill_3b_s=t_3b, speedup=t_8b / t_tr))
        print(rows[-1], flush=True)
        del src_cache
        torch.cuda.empty_cache()
    with open(RESULTS / f"exp3_timing{sfx}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
