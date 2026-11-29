"""ConvFinQA adapter and scorer, on a tiny fixture in the original release's JSON shape."""

import json

import pytest

from kvroute.bench.convfinqa import (
    INSTRUCTION,
    _format_gold,
    answer_correct,
    convfinqa_adapter,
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


@pytest.mark.parametrize(
    ("output", "gold", "ok"),
    [
        ("0.14", 0.14136, True),  # rounded
        ("14.1%", 0.14136, True),  # percentage written as a percentage
        ("14.1", 0.14136, True),  # ... or without the sign
        ("The difference is 25,587.", 25587.0, True),  # the last number in the reply
        ("In 2009 it was 206588", 206588.0, True),
        ("(8.94)", -8.94, True),
        ("No, it did not.", "no", True),
        ("0.021", 0.0211, True),
        ("0.025", 0.0211, False),  # 2.5% is not 2.1%: no absolute floor that would accept it
        ("0.1", 0.14136, False),
        ("2009", 206588.0, False),
        ("unknown", 5.0, False),
        ("yes", "no", False),
    ],
)
def test_answer_correct(output, gold, ok):
    assert answer_correct(output, gold) is ok


def test_an_unscored_turn_is_none_not_zero(root):
    c = convfinqa_adapter(root=root).conversations[0]
    assert convfinqa_adapter(root=root).scorer(c, 99, "1") is None
