"""Read the 3B: the question's attention to each document unit, and their hidden states.

    python -m kvroute.predict.evidence_3b extract --config evidence_3b_probe --split train
    python -m kvroute.predict.evidence_3b extract --config evidence_3b_probe --split dev --limit 20

Written 2026-12-01 (TODO #4, #5; design: docs/superpowers/specs/2026-12-01-evidence-3b-probe-design.md).
The annotated evidence beats recency by 6-13 points when it is the part of a translated cache that
gets recomputed, but it has to be predicted from the question. At switch time the source model (the
3B) holds an exact cache of the history, so prefilling just this turn's question on it is cheap. This
records what that prefill sees.

One forward pass per conversation: the system message (instruction + document), then every question
with the gold answer between them. The model is causal, so question t's tokens see the document and
the earlier turns but never their own answer: every turn's signals come from the one pass. Stored
per conversation (`<out>/<split>/<benchmark>/<conv>.npz`):
  attn[t, u, layer, head]   question t's attention mass on unit u: summed over the unit's tokens,
                            averaged over the question's tokens; every decoder layer and head
  h_unit[u, k, :]           the unit's mean hidden state at `layers[k]`
  h_q[t, k, :]              the question's mean hidden state at `layers[k]`
  unit_tokens, units, n_tokens, layers, conv_id
Only document units are scored: the instruction, the template's special tokens and the dialogue
never are, so the attention sinks RaReCache blames for cross-model attention failing are left out.
"""

from __future__ import annotations

import hashlib
import logging
import re

import numpy as np

from kvroute.predict.evidence import _gold, question_text, units

log = logging.getLogger("kvroute.predict.evidence_3b")

SENTINEL = " §"  # appended to a question to find where its tokens end


def _lcp(a: list[int], b: list[int]) -> int:
    n = min(len(a), len(b))
    return next((i for i in range(n) if a[i] != b[i]), n)


def safe_name(conv_id: str) -> str:
    """A filename for `conv_id` (ConvFinQA ids hold slashes), kept unique by a hash suffix."""
    stem = re.sub(r"[^A-Za-z0-9_.-]", "_", conv_id)[:80]
    return stem + "-" + hashlib.sha1(conv_id.encode()).hexdigest()[:8]


def gold_messages(conv) -> list[dict]:
    """The system message, then every question with its gold answer after it, except the last
    answer: no question follows it, so it could only cost tokens."""
    msgs = [{"role": "system", "content": conv.system}] if conv.system else []
    for t in range(conv.n_turns):
        msgs.append({"role": "user", "content": question_text(conv.user_turns[t])})
        if t < conv.n_turns - 1:
            msgs.append({"role": "assistant", "content": _gold(conv, t) or ""})
    return msgs


def token_spans(tok, conv) -> tuple[list[int], list[tuple[int, int]], list[tuple[int, int]]]:
    """(ids, unit spans, question spans): the gold rendering's token ids, and [a, b) positions of
    every document unit (`predict.evidence.units`) and of every question's content.

    Boundaries are found as `LabelRunner.system_char_pos` finds them: the longest common token
    prefix of the full rendering and a rendering cut at the boundary, so a BPE merge across a
    boundary moves it by one token instead of misaligning it. A question ends where its rendering
    and the same question followed by a sentinel part."""
    from kvroute.translate.pair import chat_token_ids

    msgs = gold_messages(conv)
    ids = chat_token_ids(tok, msgs)

    def render_system(text: str) -> list[int]:
        return chat_token_ids(tok, [{"role": "system", "content": text}])

    def at(c: int) -> int:
        return _lcp(render_system(conv.system[:c]), ids)

    # where the system message's content ends: without this cap, a unit that ends the document
    # would run on through its end-of-turn token, an attention sink
    content_end = _lcp(render_system(conv.system), render_system(conv.system + SENTINEL))
    uspans = []
    for c0, c1 in units(conv):
        a = min(at(c0), content_end - 1)
        uspans.append((a, max(min(at(c1), content_end), a + 1)))
    head = 1 if conv.system else 0
    qspans = []
    for t in range(conv.n_turns):
        prefix, q = msgs[: head + 2 * t], msgs[head + 2 * t]["content"]
        a = _lcp(chat_token_ids(tok, [*prefix, {"role": "user", "content": ""}]), ids)
        b = _lcp(
            chat_token_ids(tok, [*prefix, {"role": "user", "content": q}]),
            chat_token_ids(tok, [*prefix, {"role": "user", "content": q + SENTINEL}]),
        )
        qspans.append((a, max(b, a + 1)))
    return ids, uspans, qspans


def _needs_attn_flag() -> bool:
    """transformers 4.x returns eager attention weights only when asked; 5.x always returns them,
    and asking would also make the model keep every layer's full matrix."""
    import transformers

    return int(transformers.__version__.split(".")[0]) < 5


def extract_conversation(model, tok, conv, layers: tuple[int, ...]) -> dict[str, np.ndarray]:
    """One forward pass over `conv`'s gold rendering; see the module docstring for what is kept.

    Full attention for every layer would not fit beside a 3B in 16 GB, so a forward hook on each
    attention module reduces its weights to question x unit masses as they are produced and hands
    `None` on in their place."""
    import torch

    ids, uspans, qspans = token_spans(tok, conv)
    dev = next(model.parameters()).device
    L, U, T = len(ids), len(uspans), len(qspans)
    M = torch.zeros(L, U, device=dev)
    for u, (a, b) in enumerate(uspans):
        M[a:b, u] = 1.0
    qrows = torch.tensor([i for a, b in qspans for i in range(a, b)], device=dev)
    Q = torch.zeros(T, len(qrows), device=dev)
    k = 0
    for t, (a, b) in enumerate(qspans):
        Q[t, k : k + b - a] = 1.0 / (b - a)
        k += b - a

    masses: list[torch.Tensor] = []

    def hook(_module, _args, out):
        w = out[1]
        if w is None:
            raise RuntimeError("no attention weights: load the model with attn_implementation='eager'")
        rows = w[0].index_select(1, qrows).float()  # [H, nq, L]
        masses.append(torch.einsum("tq,hqu->tuh", Q, rows @ M).cpu())
        return (out[0], None, *out[2:])

    handles = [layer.self_attn.register_forward_hook(hook) for layer in model.model.layers]
    try:
        with torch.no_grad():
            kw = {"output_attentions": True} if _needs_attn_flag() else {}
            out = model(torch.tensor([ids], device=dev), output_hidden_states=True, use_cache=False, **kw)
    finally:
        for h in handles:
            h.remove()

    Mn = M / M.sum(0, keepdim=True)
    hs = out.hidden_states
    h_unit = torch.stack([Mn.T @ hs[li][0].float() for li in layers], dim=1)
    h_q = torch.stack([Q @ hs[li][0].float().index_select(0, qrows) for li in layers], dim=1)
    return {
        "attn": torch.stack(masses, dim=2).numpy().astype(np.float16),
        "h_unit": h_unit.cpu().numpy().astype(np.float16),
        "h_q": h_q.cpu().numpy().astype(np.float16),
        "unit_tokens": M.sum(0).cpu().numpy().astype(np.int32),
        "units": np.asarray(units(conv), dtype=np.int64).reshape(-1, 2),
        "n_tokens": np.int64(L),
        "layers": np.asarray(layers, dtype=np.int64),
    }
