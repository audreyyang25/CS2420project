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

import argparse
import hashlib
import json
import logging
import random
import re
import time
from pathlib import Path

import numpy as np

from kvroute.predict.evidence import _gold, question_text, units

log = logging.getLogger("kvroute.predict.evidence_3b")

SENTINEL = " §"  # appended to a question to find where its tokens end


def _lcp(a: list[int], b: list[int]) -> int:
    n = min(len(a), len(b))
    return next((i for i in range(n) if a[i] != b[i]), n)


def safe_name(conv_id: str) -> str:
    """A filename for `conv_id` (ConvFinQA ids hold slashes), kept unique by a hash suffix."""
    return re.sub(r"[^A-Za-z0-9_.-]", "_", conv_id)[:80] + "-" + hashlib.sha1(conv_id.encode()).hexdigest()[:8]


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
        a = at(c0)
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
