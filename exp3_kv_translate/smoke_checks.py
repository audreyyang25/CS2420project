"""Exp 3 pre-flight: verify configs, RoPE round trip, and that cache injection reproduces cold-prefill NLL.

Exits non-zero (and says why) if any check fails.
"""
import json
import sys

import torch

from kvt import DEV, KVHook, Pair, build_cache, content_kv, nll_with_cache, split_conv
from common import RESULTS, load_ultrachat, set_seed

set_seed()
pair = Pair()
rep = pair.config_report()
print(json.dumps(rep, indent=2, default=str))
fails = []
s, t = rep["src"], rep["tgt"]
for key, want in (("kv_heads", 8), ("head_dim", 128)):
    if s[key] != want or t[key] != want:
        fails.append(f"{key}: src {s[key]} tgt {t[key]} (expected {want})")
if (s["layers"], t["layers"]) != (28, 32):
    fails.append(f"layers {s['layers']}->{t['layers']} (expected 28->32)")
if s["rope_theta"] != t["rope_theta"]:
    fails.append(f"rope_theta differs {s['rope_theta']} vs {t['rope_theta']}")
print("NOTE rope_scaling src:", s["rope_scaling"], " tgt:", t["rope_scaling"])

conv = load_ultrachat("test_sft", n=3, min_turns=2)[0]
hist, tgt_ids, _ = split_conv(pair.tok, conv["messages"])
ids = torch.tensor([hist + tgt_ids], device=DEV)
pos = torch.arange(ids.shape[1], device=DEV)

# 1) RoPE round trip on both models: k_proj (pre-RoPE) vs cache (post-RoPE)
for name, model, codec in (("3B", pair.src, pair.src_codec), ("8B", pair.tgt, pair.tgt_codec)):
    h = KVHook(model)
    with torch.no_grad():
        out = model(input_ids=ids, use_cache=True)
    h.remove()
    worst = 0.0
    for l in (0, model.config.num_hidden_layers // 2, model.config.num_hidden_layers - 1):
        k_cache = out.past_key_values.layers[l].keys if hasattr(out.past_key_values, "layers") else out.past_key_values.key_cache[l]
        k_pre = h.k[l].reshape(-1, 8, 128).permute(1, 0, 2).unsqueeze(0)
        rot = codec.apply(k_pre, pos)
        unrot = codec.strip(k_cache.float(), pos)
        rt = codec.apply(unrot, pos)
        e1 = ((rot - k_cache.float()).norm() / k_cache.float().norm()).item()
        e2 = ((unrot - k_pre).norm() / k_pre.norm()).item()
        e3 = ((rt - k_cache.float()).norm() / k_cache.float().norm()).item()
        worst = max(worst, e1, e2, e3)
        print(f"[rope {name} L{l}] rotate(k_proj) vs cache {e1:.2e} | strip(cache) vs k_proj {e2:.2e} | round trip {e3:.2e}")
    if worst > 2e-2:  # bf16 cache vs fp32 recompute
        fails.append(f"RoPE round trip error {worst:.3e} on {name}")

# 2) identity "translation": 8B's own content KV re-rotated through build_cache must reproduce cold NLL
kv8, _ = content_kv(pair.tgt, pair.tgt_codec, torch.tensor([hist], device=DEV), pair.Lt)
H = len(hist)
cold, _, _ = nll_with_cache(pair, None, 0, hist + tgt_ids, len(tgt_ids))
for N in (1, 64):
    cache = build_cache(pair, kv8, H - N)
    inj, _, _ = nll_with_cache(pair, cache, H - N, hist[H - N:] + tgt_ids, len(tgt_ids))
    gap = (inj.mean() - cold.mean()).item()
    print(f"[identity N={N}] cold NLL {cold.mean():.4f} injected {inj.mean():.4f} gap {gap:+.4f}")
    if abs(gap) > 0.02:
        fails.append(f"identity injection NLL gap {gap:.4f} (N={N})")

(RESULTS / "exp3_smoke.json").write_text(json.dumps({"config": rep, "fails": fails}, indent=2, default=str))
print("SMOKE:", "FAIL " + "; ".join(fails) if fails else "ok")
sys.exit(1 if fails else 0)
