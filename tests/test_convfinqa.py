"""ConvFinQA (bench/convfinqa.py), the config's bench_kwargs, and the gap report (labels/gap.py).

The scorer is the part most likely to decide the pilot by accident: QuAC's first prompt scored cold
at F1 0.03 because the answers were right in the wrong form. So the answer forms a model plausibly
writes are pinned here -- a percentage for a fraction gold, rounding, separators, signs -- and so
are the near misses that must still fail.
"""

from __future__ import annotations

import json

import pytest

from kvroute.bench.base import Conversation
from kvroute.bench.convfinqa import (
    INSTRUCTIONS,
    build_conversation,
    convfinqa_adapter,
    convfinqa_scorer,
    gold_text,
    parse_number,
)

SIMPLE = {
    "id": "Single_JKHY/2009/page_28.pdf-3",
    "pre_text": ["revenue grew in fiscal 2009 .", "."],
    "post_text": ["cash provided by operations increased $ 25587 ."],
    "table": [["", "2009", "2008"], ["net cash from operating activities", "206588", "181001"]],
    "qa": {},
    "annotation": {
        "dialogue_break": [
            "what is the net cash from operating activities in 2009?",
            "what about in 2008?",
            "what is the difference?",
            "what percentage change does this represent?",
        ],
        "turn_program": [
            "206588",
            "181001",
            "subtract(206588, 181001)",
            "subtract(206588, 181001), divide(#0, 181001)",
        ],
        "exe_ans_list": [206588.0, 181001.0, 25587.0, 0.14136],
        "qa_split": [0, 0, 0, 0],
    },
}
HYBRID = {
    "id": "Double_UPS/2009/page_33.pdf",
    "pre_text": ["the graph compares cumulative returns ."],
    "post_text": [],
    "table": [
        ["", "12/31/04", "12/31/09"],
        ["ups", "$ 100.00", "$ 75.95"],
        ["s&p 500", "$ 100.00", "$ 102.11"],
    ],
    "qa_0": {},
    "qa_1": {},
    "annotation": {
        "dialogue_break": [
            "what was the change in the ups price from 2004 to 2009?",
            "was the s&p 500 price in 2009 greater than in 2004?",
        ],
        "turn_program": ["subtract(75.95, const_100)", "greater(102.11, const_100)"],
        "exe_ans_list": [-24.05, "yes"],
        "qa_split": [0, 1],
    },
}
SHORT = {
    **SIMPLE,
    "id": "Single_X/1",
    "annotation": {
        **SIMPLE["annotation"],
        "dialogue_break": ["q?"],
        "turn_program": ["1"],
        "exe_ans_list": [1.0],
        "qa_split": [0],
    },
}


def _write(tmp_path, entries=(SIMPLE, HYBRID, SHORT)):
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "train.json").write_text(json.dumps(list(entries)), encoding="utf-8")
    return tmp_path


def _score(conv: Conversation, t: int, output: str):
    return convfinqa_scorer(conv, t, output)


@pytest.fixture
def simple():
    return build_conversation(SIMPLE)


@pytest.fixture
def hybrid():
    return build_conversation(HYBRID)


# ------------------------------------------------------------------------------------ scoring


@pytest.mark.parametrize(
    "output",
    [
        "Answer: 25587",
        "Answer: 25,587",
        "Answer: $25,587",
        "206588 - 181001 = 25587\nAnswer: 25587",
        "The difference is 206588 - 181001 = 25587.",  # direct style: the last number
        "Answer: 25587 (in thousands)",  # the first number after the marker
        "answer:25587.0",
    ],
)
def test_a_correct_number_scores_in_any_plain_form(simple, output):
    assert _score(simple, 2, output) == 1.0


@pytest.mark.parametrize(
    "output",
    [
        "Answer: 14.14%",
        "Answer: 14.1%",
        "Answer: 14%",  # the gold rounded to the reply's own precision, two figures
        "Answer: 0.1414",
        "Answer: 0.14",
        "Answer: 14.14",  # the question asks for a percentage, so a bare 14.14 means 14.14%
        "Answer: 14.136 percent",
    ],
)
def test_a_percentage_question_accepts_the_percent_or_the_fraction(simple, output):
    assert _score(simple, 3, output) == 1.0


@pytest.mark.parametrize(
    "output",
    [
        "Answer: 0.1",  # one significant figure is not an answer to the precision asked
        "Answer: 15%",
        "Answer: 1.41%",  # off by ten
        "I cannot tell from the report.",
    ],
)
def test_near_misses_on_a_percentage_still_fail(simple, output):
    assert _score(simple, 3, output) == 0.0


def test_a_shifted_decimal_is_not_rescued_when_no_percentage_is_involved(simple):
    """x100 rescaling applies to percentages only; otherwise 255.87 for 25587 is just wrong."""
    assert _score(simple, 2, "Answer: 255.87") == 0.0


def test_an_arithmetic_slip_on_a_large_number_is_wrong(simple):
    """The bug the first pod smoke run found (2026-11-28): with a 1% tolerance, the 3B's 25487 for
    206588 - 181001 = 25587 (0.4% off) scored correct. Slips are what the pilot measures."""
    assert _score(simple, 2, "25487") == 0.0
    assert _score(simple, 2, "Answer: 25600") == 0.0, "an approximation is not the answer"
    assert _score(simple, 2, "Answer: 25587.00") == 1.0


def test_a_reply_more_precise_than_the_gold_matches_it():
    """Golds are stored to 5 decimals: 0.14136 for 25587 / 181001 = 0.1413638..."""
    c = Conversation(
        "c", "convfinqa", "t", ["what percentage change does this represent?"], meta={"golds": [[0.14136]]}
    )
    assert _score(c, 0, "Answer: 14.13638%") == 1.0
    assert _score(c, 0, "Answer: 0.1413638") == 1.0
    assert _score(c, 0, "Answer: 0.1414638") == 0.0


def test_a_fraction_reply_to_a_percent_valued_gold():
    """A gold read straight from a table may already be a percent (14.136); the x100 reading."""
    c = Conversation(
        "c", "convfinqa", "t", ["what was the percentage of revenue?"], meta={"golds": [[14.136]]}
    )
    assert _score(c, 0, "Answer: 0.1414") == 1.0
    assert _score(c, 0, "Answer: 0.14") == 1.0
    assert _score(c, 0, "Answer: 0.1") == 0.0


# Every cold reply of the first pod smoke run (2026-11-28, 3B, direct style), judged by hand.
SMOKE_REPLIES = [
    ("181001", 181001.0, "what about in 2008?", 1.0),
    ("25487", 25587.0, "what is the difference?", 0.0),
    ("14.1%", 0.14136, "what percentage change does this represent?", 1.0),
    ("9244.9", 9244.9, "what was the total in 2008?", 1.0),
    ("-177.3", 117.3, "what was the change?", 0.0),
    ("-1.3%", 0.01269, "what percentage change does this represent?", 0.0),
    ("-26.1%", -0.2405, "what is this fluctuation as a percentage?", 0.0),
    ("2.1%", 0.0211, "what percentage does this represent?", 1.0),
    ("32.84%", -0.2616, "what is the difference between the percentages?", 0.0),
    ("-7.51 / 100 = -0.0751", -0.0894, "how much does this represent in relation to 2004?", 0.0),
    ("-5.47", -24.05, "what was the fluctuation?", 0.0),
    ("-24.05 / 100 = -24.05%", -0.2405, "what is this fluctuation as a percentage of the 2004 price?", 1.0),
    ("2.11 / 100 = 2.11%", 0.0211, "what percentage does this represent?", 1.0),
    ("-21.94%", -0.2616, "what is the difference between the percentages?", 0.0),
    ("10266501", 8453601.0, "and in 2009?", 0.0),
    ("(5923147 / 8453591) * 100 = 70.1%", 0.70067, "what percentage does this represent?", 1.0),
]


@pytest.mark.parametrize(("reply", "gold", "question", "expected"), SMOKE_REPLIES)
def test_smoke_run_replies_score_as_judged_by_hand(reply, gold, question, expected):
    c = Conversation("c", "convfinqa", "t", [question], meta={"golds": [[gold]]})
    assert _score(c, 0, reply) == expected


def test_signs_are_not_forgiven(hybrid):
    assert _score(hybrid, 0, "Answer: -24.05") == 1.0
    assert _score(hybrid, 0, "Answer: \u221224.05") == 1.0  # unicode minus sign
    assert _score(hybrid, 0, "Answer\uff1a -24.05") == 1.0  # full-width colon
    assert _score(hybrid, 0, "Answer: -$24.05") == 1.0
    assert _score(hybrid, 0, "Answer: 24.05") == 0.0, "decreases are asked for as negatives"


def test_yes_no_golds(hybrid):
    assert _score(hybrid, 1, "102.11 > 100, so Answer: yes") == 1.0
    assert _score(hybrid, 1, "No, wait -- 102.11 is above 100.\nAnswer: yes") == 1.0
    assert _score(hybrid, 1, "yes") == 1.0
    assert _score(hybrid, 1, "Answer: no") == 0.0
    assert _score(hybrid, 1, "Answer: 102.11") == 0.0


def test_rounding_needs_two_significant_figures():
    c = Conversation(
        "c",
        "convfinqa",
        "t",
        ["what is the ratio?", "and the share in percent?"],
        meta={"golds": [[0.4], [0.0123]]},
    )
    assert _score(c, 0, "Answer: 0") == 0.0, "0 is 0.4 rounded to no decimals, but says nothing"
    assert _score(c, 0, "Answer: 0.4") == 1.0
    assert _score(c, 1, "Answer: 1.2%") == 1.0, "1.23% rounded to one decimal"
    assert _score(c, 1, "Answer: 1%") == 0.0


def test_no_gold_is_a_null_score_and_no_number_is_a_zero(simple):
    assert convfinqa_scorer(Conversation("c", "convfinqa", "t", ["q?"]), 0, "Answer: 1") is None
    assert _score(simple, 2, "no idea") == 0.0
    assert not convfinqa_scorer.found_answer(simple, 2, "no idea")
    assert convfinqa_scorer.found_answer(simple, 2, "Answer: 7")


def test_parse_number_records_what_was_written():
    p = parse_number("so Answer: 1,234.50%")
    assert (p.value, p.decimals, p.sig, p.percent) == (1234.5, 2, 6, True)
    assert parse_number("nothing here") is None


# ------------------------------------------------------------------------------------ adapter


def test_every_gold_scores_against_its_own_reference_in_both_styles():
    for style in INSTRUCTIONS:
        for entry in (SIMPLE, HYBRID):
            c = build_conversation(entry, style)
            assert [convfinqa_scorer(c, t, c.reference[t]["content"]) for t in range(c.n_turns)] == [
                1.0
            ] * c.n_turns


def test_references_take_the_form_the_instruction_asks_for(simple, hybrid):
    assert [m["content"] for m in simple.reference] == [
        "Answer: 206588",
        "Answer: 181001",
        "Answer: 25587",
        "Answer: 14.136%",
    ]
    assert [m["content"] for m in build_conversation(SIMPLE, "direct").reference][3] == "14.136%"
    assert [m["content"] for m in hybrid.reference] == ["Answer: -24.05", "Answer: yes"]
    assert gold_text(0.5, "what portion is that?", "divide(1, 2)") == "0.5", "not a percentage question"


def test_the_document_is_the_system_message_after_the_shared_instruction(simple):
    assert simple.system.startswith(simple.meta["shared_prefix"])
    assert simple.meta["shared_prefix"] == INSTRUCTIONS["reasoning"]
    doc = simple.system[len(simple.meta["shared_prefix"]) :]
    assert doc.startswith("\n\nReport:\nrevenue grew in fiscal 2009 .")
    assert "Table:\n | 2009 | 2008\nnet cash from operating activities | 206588 | 181001" in doc
    assert " . ." not in doc, "a lone '.' sentence from the PDF parse is dropped"


def test_turn_kinds_and_hybrid_halves(simple, hybrid):
    assert simple.meta["turn_kinds"] == ["lookup", "lookup", "arithmetic", "arithmetic"]
    assert simple.task_type == "convfinqa_simple" and hybrid.task_type == "convfinqa_hybrid"
    assert hybrid.meta["qa_split"] == [0, 1]


def test_prompt_style_changes_only_the_instruction_and_the_reference_form():
    """So splits, ids, golds and predictor text features are the same under both styles."""
    a, b = build_conversation(SIMPLE, "reasoning"), build_conversation(SIMPLE, "direct")
    assert a.conv_id == b.conv_id and a.user_turns == b.user_turns and a.task_type == b.task_type
    assert a.meta["golds"] == b.meta["golds"]
    assert a.system[len(a.meta["shared_prefix"]) :] == b.system[len(b.meta["shared_prefix"]) :]
    assert a.meta["shared_prefix"] != b.meta["shared_prefix"]


def test_adapter_reads_the_release_drops_short_conversations_and_makes_safe_ids(tmp_path):
    bench = convfinqa_adapter(root=_write(tmp_path))
    assert [c.conv_id for c in bench] == [
        "convfinqa_Single_JKHY_2009_page_28.pdf-3",
        "convfinqa_Double_UPS_2009_page_33.pdf",
    ]
    assert bench.conversations[0].meta["source_id"] == "Single_JKHY/2009/page_28.pdf-3"
    assert bench.scorer is convfinqa_scorer


def test_adapter_rejects_an_unknown_style_and_a_misspelt_option(tmp_path):
    root = _write(tmp_path)
    with pytest.raises(ValueError, match="prompt_style"):
        convfinqa_adapter(root=root, prompt_style="chatty")
    with pytest.raises(TypeError):
        convfinqa_adapter(root=root, promt_style="direct")  # no **_: a config typo must fail


def test_missing_data_says_how_to_stage_it(tmp_path):
    with pytest.raises(FileNotFoundError, match=r"stage_models\.sh"):
        convfinqa_adapter(root=tmp_path)


# ------------------------------------------------------------------------------ bench_kwargs


def test_bench_kwargs_reach_the_adapter_and_a_stray_key_fails(tmp_path):
    pytest.importorskip("torch")
    from kvroute.labels.run import iter_conversations

    root = str(_write(tmp_path))
    convs = [
        c
        for c, _ in iter_conversations(
            ["convfinqa"], None, None, None, {"convfinqa": {"prompt_style": "direct", "root": root}}
        )
    ]
    assert len(convs) == 2 and all(c.meta["prompt_style"] == "direct" for c in convs)
    with pytest.raises(ValueError, match="omit"):
        list(iter_conversations(["convfinqa"], None, None, None, {"coqa": {}, "convfinqa": {"root": root}}))


# --------------------------------------------------------------------------------- gap report

SMALL, LARGE = "llama-3.2-3b", "llama-3.1-8b"


def _rec(conv, t, cond, small, large=None, rollout="src", src=LARGE, tgt=SMALL):
    from kvroute.schema import TurnRecord

    down = src == LARGE
    drop = None if large is None else large - small
    return TurnRecord(
        conv_id=conv,
        benchmark="convfinqa",
        turn_idx=t,
        task_type="convfinqa_simple",
        history_tokens=100 * t,
        src_model=src,
        tgt_model=tgt,
        condition=cond,
        rollout=rollout,
        ttft_ms=10.0,
        prefill_ms=9.0,
        translate_ms=0.0,
        output="Answer: 1" if small else "unsure",
        task_score=small,
        score_drop=drop if down else (None if cond == "cold" else drop),
        score_reference=(src if down else "cold") if drop is not None else None,
        seed=0,
        git_sha="abc",
    )


def _write_records(path, recs, config="labels_pilot_convfinqa_reasoning"):
    from kvroute.provenance import JsonlWriter, run_meta

    with JsonlWriter(path, run_meta(f"{config}.yaml", "sha", 0)) as w:
        for r in recs:
            w.write(r)
    return path


def _pilot(n_conv=12, small_right=lambda i, t: t == 1, large_right=lambda i, t: True):
    recs = []
    for i in range(n_conv):
        for t in (1, 2, 3):
            s, g = float(small_right(i, t)), float(large_right(i, t))
            recs.append(_rec(f"c{i}", t, "cold", s, g))
            recs.append(_rec(f"c{i}", t, "nohist", 0.0, g))
    return recs


def test_gap_report_reads_both_models_off_one_downgrade_record(tmp_path):
    from kvroute.labels.gap import collect, summarise, verdict

    p = _write_records(tmp_path / "a.src.jsonl", _pilot())
    rows = collect([p])
    assert len(rows) == 36 and {r["large"] for r in rows} == {1.0}
    top = next(r for r in summarise(rows) if r["group"] == "all")
    assert top["acc_small"] == pytest.approx(1 / 3) and top["acc_large"] == 1.0
    assert top["gap"] == pytest.approx(2 / 3) and top["gap_lo"] > 0.3
    assert top["large_only"] == pytest.approx(2 / 3) and top["small_only"] == 0.0
    assert top["hist_gain"] == pytest.approx(1 / 3)
    assert verdict(top) == "GO"


def test_gap_report_says_no_go_when_the_models_tie(tmp_path):
    from kvroute.labels.gap import collect, summarise, verdict

    p = _write_records(tmp_path / "a.src.jsonl", _pilot(large_right=lambda i, t: t == 1))
    top = next(r for r in summarise(collect([p])) if r["group"] == "all")
    assert top["gap"] == 0.0 and verdict(top) == "NO-GO"


def test_gap_report_ignores_escalation_and_tgt_records(tmp_path):
    from kvroute.labels.gap import collect

    recs = [
        _rec("c0", 1, "cold", 1.0, 1.0, src=SMALL, tgt=LARGE),  # escalation: cold is its own reference
        _rec("c0", 1, "cold", 1.0, 0.0, rollout="tgt"),
    ]
    assert collect([_write_records(tmp_path / "x.jsonl", recs)]) == []


def test_gap_report_refuses_to_mix_configs(tmp_path):
    from kvroute.labels.gap import main

    a = _write_records(tmp_path / "a.jsonl", _pilot(3))
    b = _write_records(tmp_path / "b.jsonl", _pilot(3), config="labels_pilot_convfinqa_direct")
    with pytest.raises(SystemExit, match="2 configs"):
        main([str(a), str(b), "--no-load"])


def test_gap_report_breaks_down_by_turn_kind_and_counts_format_failures(tmp_path):
    from kvroute.bench.base import Benchmark
    from kvroute.labels.gap import attach_turn_info, collect, summarise

    rows = collect([_write_records(tmp_path / "a.jsonl", _pilot(4))])
    convs = [
        Conversation(
            f"c{i}",
            "convfinqa",
            "t",
            ["q0", "q1", "q2", "q3"],
            meta={"golds": [[1.0]] * 4, "turn_kinds": ["lookup", "lookup", "arithmetic", "arithmetic"]},
        )
        for i in range(4)
    ]
    assert attach_turn_info(rows, load=lambda name: Benchmark(name, convs, convfinqa_scorer))
    by = {r["group"]: r for r in summarise(rows)}
    assert by["kind=lookup"]["gap"] == 0.0 and by["kind=arithmetic"]["gap"] == 1.0
    assert by["all"]["unparsed"] == pytest.approx(2 / 3), "the small model's 'unsure' replies hold no number"


def test_gap_report_skips_dry_run_files_its_glob_also_matches(tmp_path):
    """run.py writes `<out>.src.dryrun.jsonl`; `<config>*.jsonl` matches it. Its 64-token decodes
    cut answers off, so a dry run in the report would count as the small model failing."""
    from kvroute.labels.gap import main

    _write_records(tmp_path / "pilot.src.jsonl", _pilot())
    _write_records(tmp_path / "pilot.src.dryrun.jsonl", _pilot(small_right=lambda i, t: False))
    assert main([str(tmp_path / "pilot*.jsonl"), "--no-load", "--out", str(tmp_path / "gap")]) == 0
    out = json.loads((tmp_path / "gap.json").read_text(encoding="utf-8"))
    assert list(out["sources"]) == [str(tmp_path / "pilot.src.jsonl")]
    assert out["summary"][0]["acc_small"] == pytest.approx(1 / 3)


def test_gap_report_main_writes_csv_and_json_with_provenance(tmp_path):
    from kvroute.labels.gap import main

    p = _write_records(tmp_path / "a.src.jsonl", _pilot())
    assert main([str(p), "--no-load", "--out", str(tmp_path / "gap")]) == 0
    out = json.loads((tmp_path / "gap.json").read_text(encoding="utf-8"))
    assert out["verdicts"] == {"convfinqa": "GO"}
    assert out["meta"]["config_name"] == "labels_pilot_convfinqa_reasoning.yaml"
    assert (tmp_path / "gap.csv").read_text(encoding="utf-8").startswith("benchmark,pair,group")
