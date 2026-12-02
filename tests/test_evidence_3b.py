"""predict.evidence_3b: the 3B's reading of each question, aligned to the document's units."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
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
        return (
            bool(d) and bool(t) and (d in t or t in d) and abs(len(d) - len(t)) <= 3 and "<|" not in decoded
        )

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


def _eager_tiny(layers: int = 3):
    import torch
    from transformers import LlamaConfig, LlamaForCausalLM

    cfg = LlamaConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=layers,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=2048,
        rope_theta=10000.0,
        attn_implementation="eager",
    )
    torch.manual_seed(0)
    return LlamaForCausalLM(cfg).eval().to(torch.float32)


def test_shapes():
    from kvroute.predict.evidence_3b import extract_conversation

    c = _conv()
    z = extract_conversation(_eager_tiny(), StubTokenizer(), c, layers=(1, 2))
    U, T = len(units(c)), c.n_turns
    assert z["attn"].shape == (T, U, 3, 4)
    assert z["h_unit"].shape == (U, 2, 32) and z["h_q"].shape == (T, 2, 32)
    assert z["unit_tokens"].shape == (U,) and (z["unit_tokens"] > 0).all()


def test_the_hooks_reduction_equals_the_full_attention():
    import torch

    from kvroute.predict.evidence_3b import extract_conversation, token_spans

    model, tok, c = _eager_tiny(), StubTokenizer(), _conv()
    z = extract_conversation(model, tok, c, layers=(1,))
    ids, uspans, qspans = token_spans(tok, c)
    with torch.no_grad():
        full = model(torch.tensor([ids]), output_attentions=True, use_cache=False).attentions
    for li, w in enumerate(full):
        w = w[0].float().numpy()  # [H, L, L]
        for t, (qa, qb) in enumerate(qspans):
            for u, (ua, ub) in enumerate(uspans):
                ref = w[:, qa:qb, ua:ub].sum(-1).mean(-1)  # [H]
                np.testing.assert_allclose(z["attn"][t, u, li].astype(np.float32), ref, atol=2e-3, rtol=1e-2)


def test_no_turn_sees_its_own_answer_or_anything_later():
    from kvroute.predict.evidence_3b import extract_conversation

    model, tok, c = _eager_tiny(), StubTokenizer(), _conv()
    d = copy.deepcopy(c)
    d.reference[1] = {"role": "assistant", "content": "something else entirely"}
    d.user_turns[2] = {"role": "user", "content": "a different last question?"}
    a = extract_conversation(model, tok, c, layers=(1,))
    b = extract_conversation(model, tok, d, layers=(1,))
    for k in ("attn", "h_q"):
        np.testing.assert_allclose(a[k][:2].astype(np.float32), b[k][:2].astype(np.float32), atol=1e-3)
    np.testing.assert_allclose(a["h_unit"].astype(np.float32), b["h_unit"].astype(np.float32), atol=1e-3)


def test_features_never_read_the_annotation():
    from kvroute.predict.evidence_3b import extract_conversation

    model, tok, c = _eager_tiny(), StubTokenizer(), _conv()
    d = copy.deepcopy(c)
    d.meta["evidence"] = [[], [], []]
    a = extract_conversation(model, tok, c, layers=(1,))
    b = extract_conversation(model, tok, d, layers=(1,))
    for k in a:
        np.testing.assert_array_equal(a[k], b[k])


def test_selection_is_seeded_and_limited(monkeypatch):
    from kvroute.predict import evidence_3b

    convs = [_conv(i) for i in range(10)]
    monkeypatch.setattr(evidence_3b, "_load", lambda bench, split: convs)
    a = evidence_3b.select_convs("coqa", "train", 4, seed=0)
    b = evidence_3b.select_convs("coqa", "train", 4, seed=0)
    assert [c.conv_id for c in a] == [c.conv_id for c in b]
    assert len(a) == 4 and len(evidence_3b.select_convs("coqa", "dev", None, seed=0)) == 10


def test_extract_writes_one_file_per_conversation_and_resumes(tmp_path, monkeypatch):
    from kvroute.predict import evidence_3b

    convs = [_conv(i) for i in range(3)]
    monkeypatch.setattr(evidence_3b, "_load", lambda bench, split: convs)
    cfg = {"out": str(tmp_path), "layers": [1], "max_tokens": 4096, "seed": 0, "train_limit": 2}
    model, tok = _eager_tiny(), StubTokenizer()
    s1 = evidence_3b.extract_split(model, tok, cfg, "dev", ["coqa"], limit=None)
    files = sorted((tmp_path / "dev" / "coqa").glob("*.npz"))
    assert s1["coqa"]["done"] == 3 and len(files) == 3
    z = np.load(files[0])
    assert str(z["conv_id"]) in {c.conv_id for c in convs}
    mtimes = [f.stat().st_mtime_ns for f in files]
    s2 = evidence_3b.extract_split(model, tok, cfg, "dev", ["coqa"], limit=None)
    assert s2["coqa"]["done"] == 0 and [f.stat().st_mtime_ns for f in files] == mtimes


def test_conversations_over_the_token_limit_are_skipped_and_counted(tmp_path, monkeypatch):
    from kvroute.predict import evidence_3b

    monkeypatch.setattr(evidence_3b, "_load", lambda bench, split: [_conv(0)])
    cfg = {"out": str(tmp_path), "layers": [1], "max_tokens": 10, "seed": 0, "train_limit": 2}
    s = evidence_3b.extract_split(_eager_tiny(), StubTokenizer(), cfg, "dev", ["coqa"], limit=None)
    assert s["coqa"]["done"] == 0 and s["coqa"]["skipped"] == 1
    skips = json.loads((tmp_path / "dev" / "coqa" / "_skipped.json").read_text())
    assert skips[0][0] == "c/0"


def _cfg(tmp_path, max_tokens=4096):
    return {"out": str(tmp_path), "layers": [1], "max_tokens": max_tokens, "seed": 0, "train_limit": 2}


def test_a_skipped_conversation_stays_skipped_and_is_not_relogged(tmp_path, monkeypatch):
    from kvroute.predict import evidence_3b

    monkeypatch.setattr(evidence_3b, "_load", lambda bench, split: [_conv(0)])
    cfg = _cfg(tmp_path, max_tokens=10)
    model, tok = _eager_tiny(), StubTokenizer()
    replaced = []
    real_replace = evidence_3b.os.replace
    monkeypatch.setattr(
        evidence_3b.os, "replace", lambda a, b: (replaced.append(Path(b).name), real_replace(a, b))[1]
    )
    for _ in range(2):
        evidence_3b.extract_split(model, tok, cfg, "dev", ["coqa"], limit=None)
    d = tmp_path / "dev" / "coqa"
    assert len(json.loads((d / "_skipped.json").read_text())) == 1
    assert replaced == ["_skipped.json"]  # written to a temp file, then renamed into place
    assert not list(d.glob("*.tmp*"))


def test_stale_temp_files_are_removed_and_finished_files_untouched(tmp_path, monkeypatch):
    from kvroute.predict import evidence_3b

    convs = [_conv(i) for i in range(2)]
    monkeypatch.setattr(evidence_3b, "_load", lambda bench, split: convs)
    cfg = _cfg(tmp_path)
    model, tok = _eager_tiny(), StubTokenizer()
    evidence_3b.extract_split(model, tok, cfg, "dev", ["coqa"], limit=None)
    d = tmp_path / "dev" / "coqa"
    finished = sorted(d.glob("*.npz"))
    mtimes = [f.stat().st_mtime_ns for f in finished]
    (d / "x.tmp.npz").write_bytes(b"truncated")
    evidence_3b.extract_split(model, tok, cfg, "dev", ["coqa"], limit=None)
    assert not (d / "x.tmp.npz").exists()
    assert sorted(d.glob("*.npz")) == finished and [f.stat().st_mtime_ns for f in finished] == mtimes


def test_provenance_is_embedded_in_every_file(tmp_path, monkeypatch):
    from kvroute.predict import evidence_3b

    monkeypatch.setattr(evidence_3b, "_load", lambda bench, split: [_conv(0)])
    prov = {"git_sha": "abc", "git_dirty": False, "config_sha256": "def"}
    evidence_3b.extract_split(
        _eager_tiny(), StubTokenizer(), _cfg(tmp_path), "dev", ["coqa"], limit=None, provenance=prov
    )
    (f,) = (tmp_path / "dev" / "coqa").glob("*.npz")
    z = np.load(f)
    assert str(z["git_sha"]) == "abc" and str(z["config_sha256"]) == "def"
    assert z["git_dirty"].dtype == np.bool_ and not bool(z["git_dirty"])


def test_every_render_in_token_spans_receives_the_date_string():
    from kvroute.predict.evidence_3b import token_spans

    class Rec(StubTokenizer):
        def __init__(self):
            self.calls = []

        def apply_chat_template(self, messages, add_generation_prompt=False, tokenize=True, **kw):
            self.calls.append(kw)
            return super().apply_chat_template(messages, add_generation_prompt, tokenize)

    tok = Rec()
    token_spans(tok, _conv(), date_string="26 Jul 2024")
    assert len(tok.calls) > 5 and all(kw == {"date_string": "26 Jul 2024"} for kw in tok.calls)
    tok = Rec()
    token_spans(tok, _conv())
    assert all(kw == {} for kw in tok.calls)


def test_pinned_date_appears_in_the_real_rendering_and_spans_still_hold():
    transformers = pytest.importorskip("transformers")
    try:
        tok = transformers.AutoTokenizer.from_pretrained("meta-llama/Llama-3.2-3B-Instruct")
    except Exception as exc:
        pytest.skip(f"Llama tokenizer unavailable: {exc}")
    import datetime

    from kvroute.predict.evidence_3b import token_spans

    c = _conv()
    ids, uspans, qspans = token_spans(tok, c, date_string="26 Jul 2024")
    text = tok.decode(ids)
    assert "26 Jul 2024" in text
    today = datetime.date.today().strftime("%d %b %Y")
    assert today not in text
    for (c0, c1), (a, b) in zip(units(c), uspans, strict=True):
        assert c.system[c0:c1].strip(" .:\n")[:10] in tok.decode(ids[a:b])
    for t, (a, b) in enumerate(qspans):
        assert c.user_turns[t]["content"].strip(" ?")[:8] in tok.decode(ids[a:b])


def test_extract_conversation_never_runs_the_lm_head():
    from kvroute.predict.evidence_3b import extract_conversation

    model, calls = _eager_tiny(), []
    model.lm_head.register_forward_hook(lambda *a: calls.append(1))
    extract_conversation(model, StubTokenizer(), _conv(), layers=(1, 2))
    assert calls == []
