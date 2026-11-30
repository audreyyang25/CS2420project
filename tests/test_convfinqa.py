"""ConvFinQA adapter and scorer, on a tiny fixture in the original release's JSON shape.

The scorer is the part most likely to decide a gap measurement by accident: a 1% relative tolerance
credited arithmetic slips ("25487" for 25587) and read a 3B -> 8B gap about 3 points too high
(2026-11-29). The forms a model plausibly writes are pinned here, and so are the near misses that
must still fail.
"""

import json

import pytest

from kvroute.bench.base import Conversation
from kvroute.bench.convfinqa import (
    INSTRUCTION,
    _format_gold,
    answer_correct,
    convfinqa_adapter,
    convfinqa_scorer,
    parse_answer,
    parse_numbers,
    render_report,
)


def _raw(cid, questions, answers):
    return {
        "id": cid,
        "pre_text": ["revenue grew .", "costs fell ."],
        "post_text": ["see note 4 ."],
        "table": [["", "2009", "2008"], ["net cash", "$ 206588", "$ 181001"]],
        "annotation": {
            "dialogue_break": questions,
            "exe_ans_list": answers,
            "turn_program": ["x"] * len(answers),
        },
    }


@pytest.fixture
def root(tmp_path):
    train = [
        _raw(
            "Single_A/2009/page_1.pdf-1",
            ["net cash in 2009?", "and in 2008?", "the change?"],
            [206588.0, 181001.0, 0.14136],
        ),
        _raw("Single_B/2010/page_2.pdf-1", ["only one turn?"], [1.0]),
    ]
    dev = [_raw("Double_C/2011/page_3.pdf-2", ["did it rise?", "by how much?"], ["yes", 2.5])]
    (tmp_path / "train.json").write_text(json.dumps(train))
    (tmp_path / "dev.json").write_text(json.dumps(dev))
    return tmp_path


# ------------------------------------------------------------------------------------ adapter


def test_conversations_from_train_and_dev(root):
    b = convfinqa_adapter(root=root)
    assert [c.conv_id for c in b.conversations] == [
        "convfinqa_Single_A/2009/page_1.pdf-1",
        "convfinqa_Double_C/2011/page_3.pdf-2",
    ], "a one-turn conversation has no history to hand off and is dropped"
    a, d = b.conversations
    assert (a.task_type, d.task_type) == ("convfinqa_single", "convfinqa_double")
    assert a.meta["source_split"] == "train" and d.meta["source_split"] == "dev"
    assert [m["content"] for m in a.user_turns] == ["net cash in 2009?", "and in 2008?", "the change?"]
    assert [m["content"] for m in a.reference] == ["206588", "181001", "0.14136"]


def test_the_report_follows_a_shared_instruction(root):
    """Everything up to the report is shared, so labels/ can keep it resident on the target."""
    c = convfinqa_adapter(root=root).conversations[0]
    assert c.meta["shared_prefix"] == INSTRUCTION and c.system.startswith(INSTRUCTION)
    assert "net cash | $ 206588 | $ 181001" in c.system


def test_render_report_puts_the_table_between_the_texts():
    out = render_report(["before ."], [["a", "b"], ["1", "2"]], ["after ."])
    assert out.index("before") < out.index("a | b") < out.index("1 | 2") < out.index("after")


def test_missing_data_says_how_to_stage_it(tmp_path):
    with pytest.raises(FileNotFoundError, match=r"stage_models\.sh"):
        convfinqa_adapter(root=tmp_path)


def test_every_gold_scores_one_against_itself(root):
    b = convfinqa_adapter(root=root)
    for c in b.conversations:
        for t, ref in enumerate(c.reference):
            assert b.scorer(c, t, ref["content"]) == 1.0


# ------------------------------------------------------------------------------------- scorer


@pytest.mark.parametrize(
    ("value", "text"),
    [(206588.0, "206588"), (0.14136, "0.14136"), (1e-05, "0.00001"), (-8.94, "-8.94"), ("Yes", "yes")],
)
def test_gold_is_written_as_a_plain_number(value, text):
    assert _format_gold(value) == text


def test_parse_numbers_handles_finance_formatting():
    assert parse_numbers("$1,234.5 then 14.1% and (25) and -0.2") == pytest.approx(
        [1234.5, 0.141, -25.0, -0.2]
    )
    assert parse_numbers("no digits here") == []


PCT_Q = "what percentage change does this represent?"


@pytest.mark.parametrize(
    ("output", "gold", "question", "ok"),
    [
        ("0.14", 0.14136, "", True),  # rounded, to the two decimals it shows
        ("14.1%", 0.14136, "", True),  # percentage written as a percentage
        ("14.1", 0.14136, PCT_Q, True),  # ... or without the sign, when a percentage is asked for
        ("14.1", 0.14136, "what is the ratio?", False),  # ... but not otherwise
        ("The difference is 25,587.", 25587.0, "", True),  # the last number in the reply
        ("In 2009 it was 206588", 206588.0, "", True),
        ("(8.94)", -8.94, "", True),  # accounting negative
        ("No, it did not.", "no", "", True),
        ("0.021", 0.0211, "", True),
        ("0.025", 0.0211, "", False),  # 2.5% is not 2.1%
        ("0.1", 0.14136, "", False),  # one significant figure is not an answer to that precision
        ("2009", 206588.0, "", False),
        ("unknown", 5.0, "", False),
        ("yes", "no", "", False),
    ],
)
def test_answer_correct(output, gold, question, ok):
    assert answer_correct(output, gold, question) is ok


def test_an_arithmetic_slip_on_a_large_number_is_wrong():
    """The 1% tolerance's failure, found on a pod run (2026-11-29): the 3B's 25487 for
    206588 - 181001 = 25587 scored correct, 0.4% off. Slips are what the benchmark measures."""
    assert not answer_correct("25487", 25587.0)
    assert not answer_correct("25600", 25587.0), "an approximation is not the answer"
    assert answer_correct("25587.00", 25587.0)


def test_a_shifted_decimal_is_not_rescued():
    """x100 / 100 readings apply where a percentage is in play, never to a bare large number."""
    assert not answer_correct("255.87", 25587.0, "what is the difference?")
    assert not answer_correct("2558700", 25587.0, "what is the difference?")


def test_a_reply_more_precise_than_the_gold_matches_it():
    """Golds are stored to 5 decimals: 0.14136 for 25587 / 181001 = 0.1413638..."""
    assert answer_correct("0.1413638", 0.14136)
    assert answer_correct("14.13638%", 0.14136)
    assert not answer_correct("0.1414638", 0.14136)


def test_digits_inside_words_are_not_numbers():
    assert parse_numbers("see page_28 and Q4") == []
    assert parse_answer("2008-2009 rose to 25587").value == 25587.0, "a range is not a minus sign"


def test_an_answer_marker_wins_over_the_last_number():
    assert parse_answer("Answer: 25587 (in thousands of 2009 dollars)").value == 25587.0


# Every cold reply of the first pod smoke run (2026-11-29, 3B, number-only prompt), judged by hand.
SMOKE_REPLIES = [
    ("181001", 181001.0, "what about in 2008?", True),
    ("25487", 25587.0, "what is the difference?", False),
    ("14.1%", 0.14136, PCT_Q, True),
    ("9244.9", 9244.9, "what was the total in 2008?", True),
    ("-177.3", 117.3, "what was the change?", False),
    ("-1.3%", 0.01269, PCT_Q, False),
    ("-26.1%", -0.2405, "what is this fluctuation as a percentage?", False),
    ("2.1%", 0.0211, "what percentage does this represent?", True),
    ("-7.51 / 100 = -0.0751", -0.0894, "how much does this represent in relation to 2004?", False),
    ("-24.05 / 100 = -24.05%", -0.2405, "what is this fluctuation as a percentage of the price?", True),
    ("2.11 / 100 = 2.11%", 0.0211, "what percentage does this represent?", True),
    ("10266501", 8453601.0, "and in 2009?", False),
    ("(5923147 / 8453591) * 100 = 70.1%", 0.70067, "what percentage does this represent?", True),
]


@pytest.mark.parametrize(("reply", "gold", "question", "ok"), SMOKE_REPLIES)
def test_smoke_run_replies_score_as_judged_by_hand(reply, gold, question, ok):
    assert answer_correct(reply, gold, question) is ok


def test_scorer_uses_the_turns_question_and_reports_format_failures():
    c = Conversation(
        "c", "convfinqa", "t", ["what is the difference?", PCT_Q], meta={"answers": [25587.0, 0.14136]}
    )
    assert convfinqa_scorer(c, 1, "14.1") == 1.0, "the turn's question asks for a percentage"
    assert convfinqa_scorer(c, 0, "25487") == 0.0
    assert not convfinqa_scorer.found_answer(c, 0, "I cannot tell")
    assert convfinqa_scorer.found_answer(c, 0, "25487")


def test_turn_kinds_come_from_the_gold_program(tmp_path):
    raw = _raw("Single_K/1", ["a?", "b?"], [1.0, 2.0])
    raw["annotation"]["turn_program"] = ["206588", "subtract(206588, 181001)"]
    (tmp_path / "train.json").write_text(json.dumps([raw]))
    (tmp_path / "dev.json").write_text("[]")
    c = convfinqa_adapter(root=tmp_path).conversations[0]
    assert c.meta["turn_kinds"] == ["lookup", "arithmetic"]


def test_an_unscored_turn_is_none_not_zero(root):
    c = convfinqa_adapter(root=root).conversations[0]
    assert convfinqa_adapter(root=root).scorer(c, 99, "1") is None


def test_report_segments_cut_out_each_part_of_the_report(root):
    """recompute_pretext / _table / _posttext hand exactly these spans of `system` to the target."""
    c = convfinqa_adapter(root=root).conversations[0]
    seg = {k: c.system[a:b] for k, (a, b) in c.meta["segments"].items()}
    assert seg == {
        "pretext": "revenue grew . costs fell .",
        "table": "Table:\n | 2009 | 2008\nnet cash | $ 206588 | $ 181001",
        "posttext": "see note 4 .",
    }
    spans = [c.meta["segments"][k] for k in ("pretext", "table", "posttext")]
    assert spans == sorted(spans) and spans[-1][1] == len(c.system)


def test_evidence_is_the_gold_sentences_and_rows_of_each_turns_question(tmp_path):
    """gold_inds index pre_text + post_text (`text_<i>`) and table rows (`table_<i>`); a Double
    conversation's turns take their own question's (`qa_split`)."""
    raw = _raw("Double_D/2012/page_4.pdf", ["q0?", "q1?", "q2?"], [1.0, 2.0, 3.0])
    raw["annotation"]["qa_split"] = [0, 0, 1]
    raw["qa_0"] = {"gold_inds": {"table_1": "...", "text_2": "..."}}
    raw["qa_1"] = {"gold_inds": {"text_1": "...", "text_-1": "broken"}}
    (tmp_path / "train.json").write_text(json.dumps([raw]))
    (tmp_path / "dev.json").write_text("[]")
    c = convfinqa_adapter(root=tmp_path).conversations[0]
    ev = [[c.system[a:b] for a, b in sp] for sp in c.meta["evidence"]]
    assert ev[0] == ev[1] == ["net cash | $ 206588 | $ 181001", "see note 4 ."]
    assert ev[2] == ["costs fell ."], "an index that does not resolve is dropped"
