"""Calibration in chat format.

The first 3b -> 8b translator was fitted on plain text (message contents joined by newlines), so it
never saw the chat template's special tokens and translated them at relative KV error ~1.0, which
took CoQA's translated KL to ~1.0. These pin the fix: message rows stay messages (so `encode`
applies the chat template), the tokenizer check compares tokenizers on ONE rendering rather than
two templates, and the staging writes well-formed chats.
"""

from __future__ import annotations

import json

import pytest

from kvroute.translate.fit import load_calib_texts
from kvroute.translate.pair import ModelPair
from kvroute.translate.stage_calib import _chars, write_heldout, write_train

BOS = "\x01"


class ChatTok:
    """Character tokenizer whose chat template stamps a date into the header, like Llama 3.2's."""

    bos_token_id = 1

    def __init__(self, date="26 Jul 2024", shift=3):
        self.date, self.shift = date, shift

    def __call__(self, text, add_special_tokens=True):
        ids = [1 if c == BOS else self.shift + ord(c) % 60 for c in text]
        return {"input_ids": ([1] if add_special_tokens else []) + ids}

    def apply_chat_template(self, messages, add_generation_prompt=False, tokenize=True, **kw):
        s = BOS + f"[{self.date}]" + "".join(f"<{m['role']}>{m['content']}" for m in messages)
        return self(s, add_special_tokens=False)["input_ids"] if tokenize else s

    def get_vocab(self):
        return {str(i): i for i in range(64 + self.shift)}


def _pair(tok, tok_src):
    p = object.__new__(ModelPair)
    p.tok, p.tok_src, p.src_slug, p.tgt_slug = tok, tok_src, "src", "tgt"
    return p


CHAT = [{"role": "user", "content": "hi there"}, {"role": "assistant", "content": "hello"}]


def test_message_rows_stay_messages(tmp_path):
    path = tmp_path / "c.jsonl"
    path.write_text(
        json.dumps({"messages": CHAT, "kind": "natural"}) + "\n" + json.dumps({"text": "plain"}) + "\n"
    )
    texts = load_calib_texts(str(path), n=None)
    assert texts[0] == CHAT and texts[1] == "plain"


def test_same_tokens_on_one_rendering_despite_different_templates():
    # the source's own template would stamp a different date; the check must not compare templates
    _pair(ChatTok(), ChatTok(date="17 Nov 2026")).assert_same_tokens([CHAT, "plain text"])


def test_genuinely_different_tokenizers_still_fail():
    with pytest.raises(AssertionError, match="tokenize calibration text 0 differently"):
        _pair(ChatTok(), ChatTok(shift=4)).assert_same_tokens([CHAT])


def _rows(n=400):
    for i in range(n):
        yield {
            "messages": [
                {"role": "user", "content": f"question {i} " * 20},
                {"role": "assistant", "content": f"answer {i} " * 40},
            ],
            "extra": "dropped",
        }


def test_write_train_mixture_and_well_formed_chats(tmp_path):
    out = tmp_path / "train.jsonl"
    counts = write_train(_rows(), out, n_natural=5, n_long=3, long_chars=(2000, 3000))
    assert counts == {"natural": 5, "concatenated": 3}
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert [r["kind"] for r in rows] == ["natural"] * 5 + ["concatenated"] * 3
    for r in rows:
        roles = [m["role"] for m in r["messages"]]
        assert roles == ["user", "assistant"] * (len(roles) // 2), "roles must alternate, user first"
        assert all(set(m) == {"role", "content"} for m in r["messages"])
    for r in rows[5:]:
        assert 2000 <= _chars(r["messages"]) <= 3000


def test_write_heldout(tmp_path):
    out = tmp_path / "held.jsonl"
    write_heldout(_rows(), out, 7)
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert len(rows) == 7 and all("messages" in r for r in rows)
