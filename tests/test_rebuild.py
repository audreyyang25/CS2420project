"""labels/rebuild.py: how much / which part of a translated cache to rebuild, on synthetic records."""

from __future__ import annotations

import json

import pytest

from kvroute.schema import TurnRecord

H, P = 64, 4  # history tokens, prompt tokens


def _rec(cond, turn, score, nll, ttft, prefill, **kw):
    translating = cond == "translated" or cond.startswith(("hybrid_", "recompute_"))
    return TurnRecord(
        conv_id="c1", benchmark="convfinqa", turn_idx=turn, task_type="t", history_tokens=H,
        src_model="llama-3.2-3b", tgt_model="llama-3.1-8b", condition=cond, rollout="src",
        translator="ridge_k8" if translating else None, ttft_ms=ttft, prefill_ms=1.0,
        prefill_tokens=prefill, translate_ms=1.0 if translating else 0.0, task_score=score,
        nll_gold=nll, kl_cold_vs_cond=0.0 if cond == "cold" else 0.1, features={"prompt_tokens": float(P)},
        seed=0, git_sha="abc", **kw,
    )  # fmt: skip


def _turns():
    recs = []
    for t, tr_score in ((1, 1.0), (2, 0.0)):
        recs += [
            _rec("cold", t, 1.0, 1.0, 100.0, H + P),
            _rec("nohist", t, 0.0, 3.0, 20.0, 30),
            _rec("translated", t, tr_score, 2.0, 50.0, P),
            _rec("hybrid_16", t, 1.0, 1.5, 60.0, 16 + P),
            _rec("recompute_table", t, 1.0, 1.0, 70.0, 24 + P),
        ]
    return recs


def _write(path, recs):
    from kvroute.provenance import JsonlWriter, run_meta

    with JsonlWriter(path, run_meta("labels_recompute_convfinqa.yaml", "sha", 0)) as w:
        for r in recs:
            w.write(r)
    return path


def test_each_handoff_on_both_axes(tmp_path):
    from kvroute.labels.rebuild import collect, summarise

    by = {r["condition"]: r for r in summarise(collect([_write(tmp_path / "a.src.jsonl", _turns())]))}
    assert list(by) == ["nohist", "translated", "hybrid_16", "recompute_table", "cold"], (
        "least to most rebuilt"
    )
    assert by["translated"]["rebuilt"] == 0.0 and by["cold"]["rebuilt"] == 1.0
    assert by["hybrid_16"]["rebuilt"] == pytest.approx(16 / H)
    assert by["recompute_table"]["rebuilt"] == pytest.approx(24 / H)
    assert by["nohist"]["rebuilt"] is None, "dropping the history rebuilds nothing of it"
    assert by["translated"]["ttft_vs_cold"] == pytest.approx(0.5)
    assert by["translated"]["acc"] == pytest.approx(0.5) and by["translated"]["drop"] == pytest.approx(0.5)


def test_gap_closed_runs_from_nohist_to_cold(tmp_path):
    from kvroute.labels.rebuild import collect, summarise

    by = {r["condition"]: r for r in summarise(collect([_write(tmp_path / "a.src.jsonl", _turns())]))}
    assert by["translated"]["closed_acc"] == pytest.approx(0.5)  # 0.5 of the way from 0 to 1
    assert by["translated"]["closed_nll"] == pytest.approx(0.5)  # NLL 2 between floor 3 and cold 1
    assert by["recompute_table"]["closed_nll"] == pytest.approx(1.0)
    assert by["cold"]["closed_acc"] == pytest.approx(1.0) and by["nohist"]["closed_acc"] == pytest.approx(0.0)


def test_main_writes_csv_and_json_and_skips_dry_runs(tmp_path):
    from kvroute.labels.rebuild import main

    _write(tmp_path / "x.src.jsonl", _turns())
    _write(tmp_path / "x.src.dryrun.jsonl", [_rec("cold", 1, 0.0, 9.0, 1.0, H + P)])
    assert main([str(tmp_path / "x*.jsonl"), "--out", str(tmp_path / "rb")]) == 0
    out = json.loads((tmp_path / "rb.json").read_text(encoding="utf-8"))
    assert list(out["sources"]) == [str(tmp_path / "x.src.jsonl")]
    cold = next(r for r in out["summary"] if r["condition"] == "cold")
    assert cold["acc"] == 1.0, "the dry run's cold record was not read"
    assert (tmp_path / "rb.csv").read_text(encoding="utf-8").startswith("benchmark,condition")


def test_intervals_resample_whole_conversations():
    from kvroute.labels.rebuild import conv_bootstrap_ci

    assert conv_bootstrap_ci([("a", 1.0), ("b", 0.0)]) == (None, None), "fewer than 3 conversations"
    lo, hi = conv_bootstrap_ci([(c, v) for c in "abcd" for v in (0.0, 1.0)])
    assert lo == pytest.approx(0.5) and hi == pytest.approx(0.5), "identical conversations: no spread"
    # 10 conversations of 20 identical turns each: the spread is that of 10 draws, not 200
    pairs = [(f"c{i}", float(i % 2)) for i in range(10) for _ in range(20)]
    lo, hi = conv_bootstrap_ci(pairs)
    assert lo < 0.35 and hi > 0.65


def test_summary_carries_intervals_and_one_conversation_gets_none(tmp_path):
    from kvroute.labels.rebuild import collect, summarise

    by = {r["condition"]: r for r in summarise(collect([_write(tmp_path / "a.src.jsonl", _turns())]))}
    assert {"drop_lo", "drop_hi", "kl_lo", "kl_hi"} <= set(by["translated"])
    assert by["translated"]["drop_lo"] is None, "one conversation is no basis for an interval"


def test_gap_closed_is_undefined_unless_the_floor_is_below_cold():
    from kvroute.labels.rebuild import _closed

    assert _closed(0.5, 1.0, 0.0) == pytest.approx(0.5)
    assert _closed(0.5, 1.0, 1.0) is None and _closed(0.5, 1.0, 2.0) is None


def test_compare_pairs_turns_and_signs_the_gain(tmp_path):
    from kvroute.labels.rebuild import collect, compare

    turns = collect([_write(tmp_path / "a.src.jsonl", _turns())])
    (row,) = compare(turns, "translated", "hybrid_16")
    assert row["n_turns"] == 2 and row["n_conv"] == 1
    assert row["gain"] == pytest.approx(0.5), "hybrid_16 scores 1, 1; translated 1, 0"
    assert row["dkl"] == pytest.approx(0.0) and row["gain_lo"] is None, "one conversation: no interval"
    assert compare(turns, "translated", "recompute_nope") == []


def test_main_compare_flag_writes_comparisons(tmp_path):
    from kvroute.labels.rebuild import main

    _write(tmp_path / "x.src.jsonl", _turns())
    out = tmp_path / "rb"
    assert main([str(tmp_path / "x*.jsonl"), "--out", str(out), "--compare", "translated:hybrid_16"]) == 0
    comps = json.loads(out.with_suffix(".json").read_text(encoding="utf-8"))["comparisons"]
    assert [(c["a"], c["b"]) for c in comps] == [("translated", "hybrid_16")]
    with pytest.raises(SystemExit):
        main([str(tmp_path / "x*.jsonl"), "--compare", "translated"])
