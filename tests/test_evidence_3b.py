"""predict.evidence_3b: the 3B's reading of each question, aligned to the document's units."""

from __future__ import annotations

import pytest
from conftest import StubTokenizer, needs_torch

from kvroute.bench.base import Conversation
from kvroute.predict.evidence import units

pytestmark = needs_torch


def _conv(i: int = 0, ev_unit: int = 3) -> Conversation:
    shared = "answer briefly"
    sents = [f"Fact {k} about topic {(k + i) % 7} happened in {2000 + k}." for k in range(6)]
    system = shared + "\n\nPassage:\n" + " ".join(sents)
    conv = Conversation(
        conv_id=f"c/{i}",
        benchmark="coqa",
        task_type="chat",
        system=system,
        user_turns=["what happened first?", f"and what about {2000 + ev_unit}?", "then?"],
        reference=["fact 0", f"fact {ev_unit}", f"fact {ev_unit + 1}"],
        meta={"shared_prefix": shared},
    )
    us = units(conv)
    conv.meta["evidence"] = [[list(us[0])], [list(us[ev_unit])], [list(us[ev_unit + 1])]]
    return conv


def test_gold_messages_hold_every_question_and_all_but_the_last_answer():
    from kvroute.predict.evidence_3b import gold_messages

    c = _conv()
    m = gold_messages(c)
    assert [x["role"] for x in m] == ["system", "user", "assistant", "user", "assistant", "user"]
    assert m[2]["content"] == "fact 0" and m[-1]["content"] == "then?"
    assert all(x["content"] != "fact 4" for x in m), "the last gold answer is never rendered"


def test_unit_and_question_spans_hold_exactly_their_text():
    from kvroute.predict.evidence_3b import token_spans

    tok, c = StubTokenizer(), _conv()
    ids, uspans, qspans = token_spans(tok, c)
    assert len(uspans) == len(units(c)) and len(qspans) == c.n_turns
    for (c0, c1), (a, b) in zip(units(c), uspans, strict=True):
        assert ids[a:b] == tok.encode(c.system[c0:c1])[1:]
    for t, (a, b) in enumerate(qspans):
        assert ids[a:b] == tok.encode(c.user_turns[t]["content"])[1:]
    assert qspans[0][0] > uspans[-1][1], "questions come after the document"


def test_spans_on_the_real_llama_tokenizer_decode_back_to_their_text():
    transformers = pytest.importorskip("transformers")
    try:
        tok = transformers.AutoTokenizer.from_pretrained("meta-llama/Llama-3.2-3B-Instruct")
    except Exception as exc:  # gated or offline
        pytest.skip(f"Llama tokenizer unavailable: {exc}")
    from kvroute.predict.evidence_3b import token_spans

    def close(decoded: str, text: str) -> bool:
        """Equal up to one boundary token: a BPE merge across a boundary (".\\n", ":\\n") moves it
        by one token, so a span may gain or lose a punctuation mark at either end."""
        d, t = decoded.strip(" .:\n"), text.strip(" .:\n")
        return (d in t or t in d) and abs(len(d) - len(t)) <= 3 and "<|" not in decoded

    c = _conv()
    ids, uspans, qspans = token_spans(tok, c)
    for (c0, c1), (a, b) in zip(units(c), uspans, strict=True):
        assert close(tok.decode(ids[a:b]), c.system[c0:c1]), (tok.decode(ids[a:b]), c.system[c0:c1])
    for t, (a, b) in enumerate(qspans):
        assert close(tok.decode(ids[a:b]), c.user_turns[t]["content"])


def test_safe_name_is_a_filename_and_keeps_ids_apart():
    from kvroute.predict.evidence_3b import safe_name

    a, b = safe_name("Single_JKHY/2009/page_28.pdf-3"), safe_name("Single_JKHY_2009_page_28.pdf-3")
    assert "/" not in a and a != b


def test_a_unit_starting_at_the_end_of_the_document_stays_before_end_of_turn(monkeypatch):
    """A unit that starts at the end of the system content tokenises to nothing there; the `a + 1`
    fallback used to push its span one token past the content, onto the end-of-turn token."""
    import kvroute.predict.evidence_3b as mod
    from kvroute.predict.evidence_3b import token_spans

    tok, c = StubTokenizer(), _conv()
    end = len(c.system)
    monkeypatch.setattr(mod, "units", lambda conv: [*units(conv), (end, end)])
    _, uspans, _ = token_spans(tok, c)
    assert uspans[-1][1] == len(tok.encode("<system>" + c.system))
