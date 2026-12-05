"""CoQA and QuAC each get an instruction that asks for answers in their reference's own form.

One shared "shortest phrase" instruction scored QuAC cold at F1 0.03: QuAC's golds are verbatim
passage spans (often a sentence) and its unanswerable turns are the literal CANNOTANSWER, which
no model writes unprompted. These pin the per-benchmark prompts and the scoring of both tokens.
"""

from __future__ import annotations

import pandas as pd

from kvroute.bench.convqa import (
    CANNOTANSWER,
    COQA_UNKNOWN,
    best_f1,
    coqa_adapter,
    quac_adapter,
)


def _coqa(tmp_path):
    row = {
        "source": "race",
        "story": "Tom went to the park.",
        "questions": ["Who went?", "Did he swim?"],
        "answers": {"input_text": ["Tom", "unknown"]},
    }
    pd.DataFrame([row]).to_parquet(tmp_path / "train-0.parquet")
    return coqa_adapter(root=tmp_path).conversations[0]


def _quac(tmp_path):
    row = {
        "dialogue_id": "C_1_0",
        "context": "He was born in 1950. He moved to Paris in 1970. CANNOTANSWER",
        "questions": ["Where was he born?", "When did he move?", "Did he marry?"],
        "answers": {"texts": [["He was born in 1950."], ["He moved to Paris in 1970."], [CANNOTANSWER]]},
    }
    pd.DataFrame([row]).to_parquet(tmp_path / "train-0.parquet")
    return quac_adapter(root=tmp_path).conversations[0]


def test_coqa_prompt_asks_for_short_answers_and_names_unknown(tmp_path):
    c = _coqa(tmp_path)
    assert "shortest span" in c.system and f"reply exactly: {COQA_UNKNOWN}" in c.system
    assert "word for word" not in c.system


def test_quac_prompt_asks_for_verbatim_spans_and_names_cannotanswer(tmp_path):
    c = _quac(tmp_path)
    assert "word for word" in c.system and f"reply exactly: {CANNOTANSWER}" in c.system
    assert "shortest span" not in c.system
    assert c.meta["golds"][2] == [CANNOTANSWER]


def test_the_prompt_is_the_only_change_to_a_conversation(tmp_path):
    """Changing instructions must not move conversations between splits: ids hash content only."""
    a = _coqa(tmp_path)
    assert a.conv_id.startswith("coqa_") and "Passage:\nTom went to the park." in a.system


def test_abstention_tokens_score_only_when_written_exactly():
    assert best_f1(CANNOTANSWER, [CANNOTANSWER]) == 1.0
    assert best_f1("None mentioned", [CANNOTANSWER]) == 0.0
    assert best_f1("unknown", [COQA_UNKNOWN]) == 1.0


def test_a_verbatim_span_scores_and_a_fragment_barely_does():
    gold = ["He moved to Paris in 1970."]
    assert best_f1("He moved to Paris in 1970.", gold) == 1.0
    assert best_f1("1970", gold) < 0.4


def test_quac_passage_no_longer_ends_with_the_cannotanswer_token(tmp_path):
    """QuAC appends CANNOTANSWER to every passage; left in, the model copied it as an easy answer
    (8 of 12 turns, gold 3). The instruction names the token; the passage must not contain it."""
    c = _quac(tmp_path)
    passage = c.system.split("Passage:\n", 1)[1]
    assert passage.endswith("He moved to Paris in 1970.")
    assert CANNOTANSWER not in passage
    assert c.meta["golds"][2] == [CANNOTANSWER], "the gold token itself is untouched"


def test_only_a_trailing_token_is_stripped():
    from kvroute.bench.convqa import _strip_trailing_cannotanswer

    assert _strip_trailing_cannotanswer("A. B. CANNOTANSWER  \n") == "A. B."
    assert _strip_trailing_cannotanswer("No token here.") == "No token here."
    assert (
        _strip_trailing_cannotanswer("CANNOTANSWER is a word. Then text.")
        == "CANNOTANSWER is a word. Then text."
    )


def test_convqa_declares_its_shared_prefix():
    """labels/ keeps this part of the system message exact on the target (shared_prefix_resident)."""
    from kvroute.bench.convqa import COQA_INSTRUCTION, _conversation

    conv = _conversation("c", "coqa", "t", "a passage", ["q?"], [["a"]], COQA_INSTRUCTION)
    assert conv.meta["shared_prefix"] == COQA_INSTRUCTION
    assert conv.system.startswith(conv.meta["shared_prefix"])


# ---------------------------------------------------- evidence: the annotated support for each answer


def test_coqa_evidence_is_the_rationale_and_unknown_has_none(tmp_path):
    row = {
        "source": "race",
        "story": "Tom went to the park.",
        "questions": ["Who went?", "Did he swim?"],
        "answers": {"input_text": ["Tom", "unknown"], "answer_start": [0, -1], "answer_end": [8, -1]},
    }
    pd.DataFrame([row]).to_parquet(tmp_path / "train-0.parquet")
    c = coqa_adapter(root=tmp_path).conversations[0]
    ((a, b),) = c.meta["evidence"][0]
    assert c.system[a:b] == "Tom went" and c.meta["evidence"][1] == []


def test_quac_evidence_is_the_gold_span_after_the_prepended_title(tmp_path):
    ctx = "He was born in 1950. He moved to Paris in 1970. CANNOTANSWER"
    row = {
        "dialogue_id": "C_1_0",
        "wikipedia_page_title": "Some Person",
        "context": ctx,
        "questions": ["Where was he born?", "When did he move?", "Did he marry?"],
        "answers": {
            "texts": [["He was born in 1950."], ["He moved to Paris in 1970."], [CANNOTANSWER]],
            # the second offset is wrong on purpose: the adapter finds the text instead
            "answer_starts": [[0], [3], [ctx.index(CANNOTANSWER)]],
        },
    }
    pd.DataFrame([row]).to_parquet(tmp_path / "train-0.parquet")
    c = quac_adapter(root=tmp_path).conversations[0]
    ev = c.meta["evidence"]
    assert [c.system[a:b] for a, b in ev[0] + ev[1]] == ["He was born in 1950.", "He moved to Paris in 1970."]
    assert ev[2] == [], "CANNOTANSWER has no evidence"
