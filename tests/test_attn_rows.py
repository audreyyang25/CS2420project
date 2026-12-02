"""attn_rows: the question's attention rows recomputed from a cache equal eager attention."""

from __future__ import annotations

import copy

import numpy as np
import pytest
from conftest import StubTokenizer, needs_torch

from kvroute.bench.base import Conversation
from kvroute.predict.evidence import units

pytestmark = needs_torch


def _conv() -> Conversation:
    shared = "answer briefly"
    sents = [f"Fact {k} about topic {k % 3} happened in {2000 + k}." for k in range(6)]
    conv = Conversation(
        conv_id="c0",
        benchmark="coqa",
        task_type="chat",
        system=shared + "\n\nPassage:\n" + " ".join(sents),
        user_turns=["what happened first?", "and in 2003?", "then?"],
        reference=["fact 0", "fact 3", "fact 4"],
        meta={"shared_prefix": shared},
    )
    us = units(conv)
    conv.meta["evidence"] = [[list(us[0])], [list(us[3])], [list(us[4])]]
    return conv


def _tiny(impl: str, init: float = 0.02):
    import torch
    from transformers import LlamaConfig, LlamaForCausalLM

    cfg = LlamaConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=3,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=2048,
        rope_theta=10000.0,
        attn_implementation=impl,
        initializer_range=init,
    )
    torch.manual_seed(0)
    return LlamaForCausalLM(cfg).eval().to(torch.float32)


def test_message_spans_on_the_gold_messages_equal_token_spans():
    from kvroute.predict.evidence_3b import gold_messages, message_spans, token_spans

    tok, c = StubTokenizer(), _conv()
    assert message_spans(tok, c, gold_messages(c)) == token_spans(tok, c)


def test_message_spans_find_the_last_question_of_a_partial_conversation():
    from kvroute.predict.evidence_3b import message_spans

    tok, c = StubTokenizer(), _conv()
    msgs = c.prompt_messages(1, [c.user_turns[0], {"role": "assistant", "content": "fact 0"}])
    ids, _, qspans = message_spans(tok, c, msgs)
    a, b = qspans[-1]
    assert len(qspans) == 2 and ids[a:b] == tok.encode("and in 2003?")[1:]


# at the default init (0.02) the tiny model's attention is near-uniform (unit masses within 1e-3 of
# each other), so the tolerance below could not see a missing RoPE or a query span off by one; at
# 0.2 attention is peaked and either bug misses by > 0.02, while the correct rows match to < 1e-4
@pytest.mark.parametrize("init", [0.02, 0.2])
@pytest.mark.parametrize("t", [1, 2])
def test_recomputed_rows_on_an_sdpa_model_equal_the_offline_eager_extraction(t, init):
    import torch

    from kvroute.predict.attn_rows import question_unit_masses
    from kvroute.predict.evidence_3b import extract_conversation, message_spans
    from kvroute.translate.pair import chat_token_ids

    tok, c = StubTokenizer(), _conv()
    eager, sdpa = _tiny("eager", init), _tiny("sdpa", init)
    sdpa.load_state_dict(eager.state_dict())
    offline = extract_conversation(eager, tok, c, layers=(1,))["attn"][t].astype(np.float32)

    history = []
    for k in range(t):
        history += [c.user_turns[k], {"role": "assistant", "content": c.reference[k]["content"]}]
    head = [{"role": "system", "content": c.system}]
    hist_ids = chat_token_ids(tok, head + history)
    ids, uspans, qspans = message_spans(tok, c, c.prompt_messages(t, history))
    with torch.no_grad():
        cache = sdpa(torch.tensor([hist_ids]), use_cache=True).past_key_values
    new = ids[len(hist_ids) :]
    got = question_unit_masses(sdpa, copy.deepcopy(cache), new, len(hist_ids), qspans[-1], uspans)
    assert got.shape == offline.shape
    np.testing.assert_allclose(got, offline, atol=2e-3, rtol=1e-2)


def test_a_cache_longer_than_past_len_is_refused():
    import torch

    from kvroute.predict.attn_rows import question_unit_masses
    from kvroute.predict.evidence_3b import message_spans
    from kvroute.translate.pair import chat_token_ids

    tok, c = StubTokenizer(), _conv()
    sdpa = _tiny("sdpa", 0.02)
    history = [c.user_turns[0], {"role": "assistant", "content": c.reference[0]["content"]}]
    hist_ids = chat_token_ids(tok, [{"role": "system", "content": c.system}, *history])
    ids, uspans, qspans = message_spans(tok, c, c.prompt_messages(1, history))
    with torch.no_grad():
        cache = sdpa(torch.tensor([[*hist_ids, 5, 6, 7]]), use_cache=True).past_key_values
    new = ids[len(hist_ids) :]
    with pytest.raises(ValueError, match="past_len"):
        question_unit_masses(sdpa, cache, new, len(hist_ids), qspans[-1], uspans)
