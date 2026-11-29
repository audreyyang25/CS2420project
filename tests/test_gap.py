"""labels/gap.py: the paired small-vs-large report on a downgrade's own-history records. CPU only."""

from __future__ import annotations

import json

import pytest

from kvroute.bench.base import Conversation
from kvroute.bench.convfinqa import convfinqa_scorer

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


def _write_records(path, recs, config="labels_primary_down_convfinqa"):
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
    b = _write_records(tmp_path / "b.jsonl", _pilot(3), config="labels_primary_down_convqa")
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
            meta={"answers": [1.0] * 4, "turn_kinds": ["lookup", "lookup", "arithmetic", "arithmetic"]},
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
    assert out["meta"]["config_name"] == "labels_primary_down_convfinqa.yaml"
    assert (tmp_path / "gap.csv").read_text(encoding="utf-8").startswith("benchmark,pair,group")
