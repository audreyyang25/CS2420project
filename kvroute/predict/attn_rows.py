"""The question's attention to each document unit, recomputed from a cache (labelling harness).

Offline, `evidence_3b.extract_conversation` reads eager attention weights over a whole conversation.
In the labelling harness the models run with sdpa, which returns no weights, and the 3B already holds
an exact cache of the history. So the 3B runs only this turn's new tokens on (a copy of) that cache,
a pre-hook captures each layer's input to rebuild the question tokens' queries exactly as
`LlamaAttention.forward` does (q_proj, RoPE), and their attention over the layer's keys (the cache
after the layer ran) is recomputed in eager attention's own order: grouped-query keys repeated,
`(q @ kT) * scaling` in the model dtype, causal mask, float32 softmax cast back to the model dtype.
Reduced to the offline definition: mass per document unit, summed over the unit's tokens,
averaged over the question's tokens, for every layer and query head.
"""

from __future__ import annotations

import numpy as np


def question_unit_masses(model, cache, new_ids, past_len, qspan, uspans) -> np.ndarray:
    """[U, n_layers, n_heads] float32. `cache` covers positions < `past_len` and is extended in
    place (pass a copy); `qspan` / `uspans` are absolute positions; `qspan` lies in the new tokens."""
    import torch  # noqa: I001  (kvroute.translate.pair must be imported before kvtransfer)
    from transformers.models.llama.modeling_llama import apply_rotary_pos_emb, repeat_kv

    import kvroute.translate.pair  # noqa: F401  (puts third_party_kvtransfer on sys.path)
    from kvtransfer.hf import cache_layer, forward_with_cache

    qa, qb = qspan
    if not past_len <= qa < qb <= past_len + len(new_ids):
        raise ValueError(
            f"question span {qspan} is not inside the new tokens [{past_len}, {past_len + len(new_ids)})"
        )
    if cache.get_seq_length() != past_len:
        raise ValueError(
            f"cache holds {cache.get_seq_length()} positions but past_len={past_len}: "
            "crop the cache to the history first"
        )
    dev = next(model.parameters()).device
    L = past_len + len(new_ids)
    M = torch.zeros(L, len(uspans), device=dev)
    for u, (a, b) in enumerate(uspans):
        M[a:b, u] = 1.0
    rel = torch.arange(qa - past_len, qb - past_len, device=dev)
    qpos = torch.arange(qa, qb, device=dev)
    causal = torch.arange(L, device=dev)[None, :] <= qpos[:, None]  # [nq, L]

    queries: dict[int, torch.Tensor] = {}
    masses: list[torch.Tensor] = []

    def pre(module, args, kwargs):  # the layer's input: rebuild the question's queries as forward does
        h = kwargs["hidden_states"] if "hidden_states" in kwargs else args[0]
        cos, sin = kwargs["position_embeddings"]
        q = module.q_proj(h[:, rel]).view(1, len(rel), -1, module.head_dim).transpose(1, 2)
        q, _ = apply_rotary_pos_emb(q, q, cos[:, rel], sin[:, rel])
        queries[module.layer_idx] = q

    def post(module, args, kwargs, out):  # the cache now holds this layer's keys for all L positions
        k, _ = cache_layer(cache, module.layer_idx)
        if k.shape[2] != L:
            raise RuntimeError(f"layer {module.layer_idx} holds {k.shape[2]} keys, expected {L}")
        k = repeat_kv(k, module.num_key_value_groups)
        q = queries.pop(module.layer_idx)
        s = (q @ k.transpose(-1, -2)) * module.scaling  # [1, H, nq, L], model dtype as in eager
        s = s.masked_fill(~causal[None, None], torch.finfo(s.dtype).min)
        p = torch.softmax(s, dim=-1, dtype=torch.float32).to(q.dtype).float()
        masses.append((p @ M).mean(dim=2)[0].T.cpu())  # [U, H]

    attns = [layer.self_attn for layer in model.model.layers]
    hooks = [a.register_forward_pre_hook(pre, with_kwargs=True) for a in attns]
    hooks += [a.register_forward_hook(post, with_kwargs=True) for a in attns]
    try:
        with torch.no_grad():
            forward_with_cache(model, cache, torch.tensor([list(new_ids)], device=dev), past_len=past_len)
    finally:
        for h in hooks:
            h.remove()
    return torch.stack(masses, dim=1).numpy().astype(np.float32)  # [U, layers, H]
