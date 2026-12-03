"""predict/selector_router.py: a per-turn router among selectors, trained and scored from records."""

from __future__ import annotations

import json
import pickle
import random

import pytest

pytest.importorskip("sklearn")

from kvroute.predict.selector_router import (
    SelectorRouter,
    collect,
    cross_validate,
    evaluate,
    fixed_rule,
    row_features,
    turn_rows,
)
from kvroute.schema import TurnRecord

A, B = "recompute_tail", "recompute_predicted"


def _rec(bench, conv, t, cond, dnll, kl, score, probe):
    cold = cond == "cold"
    return TurnRecord(
        conv_id=conv,
        benchmark=bench,
        turn_idx=t,
        task_type="t",
        history_tokens=100 + 10 * t,
        src_model="llama-3.2-3b",
        tgt_model="llama-3.1-8b",
        condition=cond,
        rollout="src",
        translator=None if cold else "ridge_k8",
        ttft_ms=100.0 if cold else 60.0,
        translate_ms=0.0 if cold else 1.0,
        prefill_tokens=10,
        task_score=score,
        score_drop=0.0 if cold else 1.0 - score,
        score_reference="cold",
        nll_gold=1.0 + dnll,
        delta_nll_gold=dnll,
        kl_cold_vs_cond=kl,
        features={"prompt_tokens": 12.0, "tail_rel_l2_64": probe, "tail_cos_64": 0.9, "tail_nll_64": 2.0},
        seed=0,
        git_sha="abc",
    )


def _records(n_conv=40, turns=4, bench="coqa", flip=False, seed=0):
    """B beats A by 0.3 in gold NLL (and KL, and score) exactly when the tail probe reads > 0.5."""
    rng = random.Random(seed)
    recs = []
    for c in range(n_conv):
        for t in range(1, turns + 1):
            u = rng.random()
            good_b = (u > 0.5) != flip
            noise = rng.gauss(0, 0.02)
            recs.append(_rec(bench, f"{bench}{c}", t, "cold", 0.0, 0.0, 1.0, u))
            recs.append(_rec(bench, f"{bench}{c}", t, A, 0.3 + noise, 0.10, 1.0 if not good_b else 0.0, u))
            recs.append(
                _rec(
                    bench,
                    f"{bench}{c}",
                    t,
                    B,
                    (0.0 if good_b else 0.6) + noise,
                    0.05 if good_b else 0.2,
                    1.0 if good_b else 0.0,
                    u,
                )
            )
    return recs


def _write(path, recs):
    from kvroute.provenance import JsonlWriter, run_meta

    with JsonlWriter(path, run_meta("labels_split20_convqa.yaml", "sha", 0)) as w:
        for r in recs:
            w.write(r)
    return path


def _rows_X(tmp_path, recs, name="a.src.jsonl"):
    from kvroute.predict.features import vectorise

    rows = turn_rows(collect([_write(tmp_path / name, recs)]), [A, B], "dnll")
    X, cols = vectorise([row_features(r, [A, B], ["cheap", "tail_probe"]) for r in rows])
    return rows, X, cols


def test_router_learns_a_choice_the_features_carry(tmp_path):
    rows, X, _ = _rows_X(tmp_path, _records())
    router_pick, fixed_pick = cross_validate(rows, X, [A, B], "dnll", folds=5)
    (s,) = evaluate(rows, router_pick, fixed_pick, [A, B], "dnll")
    assert s["n_turns"] == 160 and s["n_conv"] == 40
    assert s["captured"] > 0.8, s["captured"]
    assert s["router_gain_dnll_lo"] > 0, "a real gain over the best fixed selector"
    assert s["router_gain_kl"] > 0 and s["router_gain_drop"] > 0, "and it shows on the other metrics"
    assert s["means"]["router|ttft_vs_cold"] == pytest.approx(0.6)


def test_features_never_read_an_outcome(tmp_path):
    rows, _, _ = _rows_X(tmp_path, _records(n_conv=3))
    before = [row_features(r, [A, B], ["cheap", "tail_probe"]) for r in rows]
    for r in rows:
        r["by"] = {
            c: rec.model_copy(
                update={
                    "task_score": 0.5,
                    "kl_cold_vs_cond": 9.0,
                    "delta_nll_gold": 9.0,
                    "output": "x",
                    "score_drop": 0.5,
                    "nll_gold": 9.0,
                    "ttft_ms": 1.0,
                }
            )
            for c, rec in r["by"].items()
        }
    assert [row_features(r, [A, B], ["cheap", "tail_probe"]) for r in rows] == before


def test_fixed_rule_is_chosen_per_benchmark(tmp_path):
    import numpy as np

    recs = _records(n_conv=6, bench="coqa") + [
        r.model_copy(update={"benchmark": "quac", "conv_id": "q" + r.conv_id})
        for r in _records(n_conv=6, bench="coqa", flip=True, seed=1)
    ]
    rows = turn_rows(collect([_write(tmp_path / "b.src.jsonl", recs)]), [A, B], "dnll")
    Y = np.asarray([[r["by"][A].delta_nll_gold, r["by"][B].delta_nll_gold] for r in rows])
    rule = fixed_rule(rows, Y, [A, B])
    assert set(rule) == {None, "coqa", "quac"}
    for bench in ("coqa", "quac"):
        idx = [i for i, r in enumerate(rows) if r["bench"] == bench]
        assert rule[bench] == int(np.argmin(Y[idx].mean(axis=0)))


def test_a_turn_missing_a_candidate_is_left_out(tmp_path):
    recs = [
        r for r in _records(n_conv=2) if not (r.conv_id == "coqa0" and r.turn_idx == 1 and r.condition == B)
    ]
    rows = turn_rows(collect([_write(tmp_path / "c.src.jsonl", recs)]), [A, B], "dnll")
    assert len(rows) == 7 and ("coqa0", 1) not in {(r["conv"], r["turn"]) for r in rows}


def test_router_needs_two_candidates():
    with pytest.raises(ValueError):
        SelectorRouter([A])


def test_main_cross_validates_or_trains_on_one_set_and_scores_another(tmp_path):
    from kvroute.predict.selector_router import main

    _write(tmp_path / "dev.src.jsonl", _records(seed=0))
    _write(tmp_path / "test.src.jsonl", _records(n_conv=20, seed=7))
    out = tmp_path / "r"
    assert main([str(tmp_path / "dev.src.jsonl"), "--candidates", f"{A},{B}", "--out", str(out)]) == 0
    summary = json.loads(out.with_suffix(".json").read_text(encoding="utf-8"))["summary"]
    assert summary[0]["captured"] > 0.8
    assert "fold CV by conversation" in out.with_suffix(".txt").read_text(encoding="utf-8")
    save = tmp_path / "router.pkl"
    out2 = tmp_path / "r2"
    args = [
        str(tmp_path / "dev.src.jsonl"),
        "--candidates",
        f"{A},{B}",
        "--model",
        "gbt",
        "--eval",
        str(tmp_path / "test.src.jsonl"),
        "--save",
        str(save),
        "--out",
        str(out2),
    ]
    assert main(args) == 0
    s2 = json.loads(out2.with_suffix(".json").read_text(encoding="utf-8"))["summary"][0]
    assert s2["n_turns"] == 80 and s2["captured"] > 0.8
    with open(save, "rb") as f:
        saved = pickle.load(f)  # our own file
    assert saved["router"].candidates == [A, B] and saved["router"].columns
