"""predict/: the leakage guard, the F3 arithmetic, and an end-to-end fit on synthetic records."""

from __future__ import annotations

import json

import numpy as np
import pytest

from kvroute.bench.base import Benchmark, Conversation, no_scorer, register_adapter
from kvroute.config import Config
from kvroute.predict.features import ROUTING_FIELDS, build_features, routing_view, text_features
from kvroute.predict.train import gap_closed, run, transfer_curve, write_outputs
from kvroute.schema import TurnRecord

sklearn = pytest.importorskip("sklearn")

SRC, TGT = "llama-3.2-3b", "llama-3.1-8b"
BENCH = "predtest"
N_CONV, N_TURNS = 60, 6
#: Everything a TurnRecord knows only AFTER the handoff ran. No feature may read any of it.
OUTCOME_FIELDS = {
    "output",
    "task_score",
    "kl_cold_vs_cond",
    "nll_ref",
    "nll_gold",
    "delta_nll_gold",
    "score_drop",
    "score_reference",
    "is_safe",
    "label_rule",
    "ttft_ms",
    "prefill_ms",
    "prefill_tokens",
    "translate_ms",
}


def _conv(i: int) -> Conversation:
    # odd conversations ask anaphoric follow-ups, even ones self-contained questions
    q = "what did he do after that" if i % 2 else "where is the museum of modern art"
    return Conversation(
        conv_id=f"c{i:03d}",
        benchmark=BENCH,
        task_type="t",
        user_turns=[q] * N_TURNS,
        reference=["GOLD ANSWER"] * N_TURNS,
        system="Answer briefly.\n\nPassage:\nThe museum of modern art is in a city.",
        meta={"shared_prefix": "Answer briefly."},
    )


@register_adapter(BENCH)
def _predtest_adapter(split=None, limit=None, **_):
    return Benchmark(BENCH, [_conv(i) for i in range(N_CONV)], no_scorer)


def _rec(i: int, t: int, cond: str, safe: bool, **over) -> TurnRecord:
    kw = dict(
        conv_id=f"c{i:03d}",
        benchmark=BENCH,
        turn_idx=t,
        task_type="t",
        history_tokens=100 * t,
        src_model=SRC,
        tgt_model=TGT,
        condition=cond,
        translator=None if cond == "text" else "ridge_k8",
        ttft_ms=10.0,
        translate_ms=1.0,
        task_score=1.0 if safe else 0.0,
        kl_cold_vs_cond=0.01 if safe else 0.5,
        nll_gold=1.0,
        delta_nll_gold=0.0 if safe else 1.0,
        score_drop=0.0 if safe else 1.0,
        score_reference="cold",
        probe={"rel_l2_64": 0.1 if safe else 0.9, "cos_64": 0.9},
        features={"history_tokens": 100.0 * t, "turn_idx": float(t), "prompt_tokens": 12.0},
        is_safe=safe,
        label_rule="score_drop<=0.0 and kl<=0.05",
        seed=0,
        git_sha="abc",
    )
    kw.update(over)
    return TurnRecord(**kw)


# ------------------------------------------------------------------------------ leakage guard


def test_routing_view_holds_no_outcome_field():
    assert not set(ROUTING_FIELDS) & OUTCOME_FIELDS
    assert set(ROUTING_FIELDS) <= set(TurnRecord.model_fields)


def test_tail_probe_group_reads_the_signals_but_not_their_cost():
    from kvroute.predict.features import build_features

    feats = {
        "prompt_tokens": 12.0,
        "tail_rel_l2_64": 0.3,
        "tail_cos_64": 0.9,
        "tail_nll_64": 2.0,
        "probe_cost_ms": 7.0,
    }
    got = build_features(routing_view(_rec(1, 3, "translated", True, features=feats)), ["tail_probe"])
    assert got == {"tail_rel_l2_64": 0.3, "tail_cos_64": 0.9, "tail_nll_64": 2.0}


@pytest.mark.parametrize("groups", [["cheap"], ["cheap", "text"], ["cheap", "tail_probe"]])
def test_features_do_not_move_when_outcomes_do(groups):
    a = _rec(1, 3, "translated", True)
    b = _rec(1, 3, "translated", False, output="totally different", ttft_ms=999.0, prefill_ms=5.0)
    conv = _conv(1)
    assert build_features(routing_view(a), groups, conv) == build_features(routing_view(b), groups, conv)


def test_text_features_never_read_the_gold_answer():
    c1, c2 = _conv(1), _conv(1)
    c2.reference = [{"role": "assistant", "content": "something else entirely"}] * N_TURNS
    c2.meta["golds"] = [["x"]] * N_TURNS
    assert text_features(c1, 2) == text_features(c2, 2)


def test_text_features_read_only_questions_up_to_this_turn():
    c1, c2 = _conv(0), _conv(0)
    c2.user_turns[4] = {"role": "user", "content": "a future question about zebras"}
    assert text_features(c1, 3) == text_features(c2, 3)


def test_anaphora_counts():
    f = text_features(_conv(1), 1)
    assert f["q_anaphora"] == 2  # he, that
    assert text_features(_conv(0), 1)["q_anaphora"] == 0


# ------------------------------------------------------------------------------------------ F3


def test_gap_closed_bounds():
    rng = np.random.default_rng(0)
    loss = rng.random(200)
    assert gap_closed(-loss, loss) == pytest.approx(1.0)
    assert gap_closed(loss, loss) < 0  # worst first is worse than random
    assert abs(gap_closed(rng.random(200), loss)) < 0.25
    assert gap_closed(np.zeros(5), np.ones(5)) is None  # constant loss: no gap to close


def test_transfer_curve_ends_at_the_mean():
    loss = np.array([0.0, 1.0, 0.0, 1.0])
    curve = transfer_curve(np.array([4.0, 3.0, 2.0, 1.0]), loss)
    assert curve.tolist() == [0.0, 0.5, 1 / 3, 0.5]


# -------------------------------------------------------------------------------- end to end


@pytest.fixture
def setup(tmp_path):
    """Records where a turn is unsafe iff its question is anaphoric (odd conv) and it is deep."""
    recs = tmp_path / "records"
    recs.mkdir()
    path = recs / "labels_x.src.jsonl"
    lines = [json.dumps({"_meta": {}})]
    for i in range(N_CONV):
        for t in range(1, N_TURNS):
            safe = not (i % 2 and t >= 3)
            for cond in ("translated", "text"):
                lines.append(_rec(i, t, cond, safe).model_dump_json())
    path.write_text("\n".join(lines) + "\n")
    (recs / "labels_x.src.dryrun.jsonl").write_text("this is not json and must never be read\n")
    ids = [f"c{i:03d}" for i in range(N_CONV)]
    splits = tmp_path / "splits"
    splits.mkdir()
    (splits / f"{BENCH}.json").write_text(
        json.dumps({"train": ids[:36], "dev": ids[36:48], "test": ids[48:]})
    )
    cfg = Config(
        {
            "seed": 0,
            "records": [str(recs / "labels_*.jsonl")],
            "splits_dir": str(splits),
            "rollout": "src",
            "conditions": ["translated", "text"],
            "feature_sets": {
                "cheap": ["cheap"],
                "cheap_text": ["cheap", "text"],
                "oracle_probe": ["cheap", "text", "oracle_probe"],
            },
            "baseline": {"feature_set": "cheap", "kind": "logistic"},
            "models": {"logistic": {"C": [0.1, 1.0]}, "gbdt": {"max_depth": 2, "max_iter": 50}},
            "cv_folds": 3,
            "out": str(tmp_path / "out"),
        },
        "predict_test",
    )
    return cfg


def test_end_to_end(setup):
    res = run(setup)
    by = {(e["condition"], e["feature_set"], e["kind"]): e for e in res["results"]}
    assert len(by) == 2 * 3 * 2

    # signal lives in the question text and the depth, so text features must beat cheap ones
    ours = by[("translated", "cheap_text", "gbdt")]
    assert ours["clf_test"]["auroc"] > 0.95
    assert ours["clf_test"]["gap_closed_unsafe"] > 0.9
    assert ours["clf_selected_on"] == "dev"

    for cond in ("translated", "text"):
        heads = [e for e in res["results"] if e["condition"] == cond and e["headline"]]
        assert len(heads) == 1 and not heads[0]["leaky"], "a leaky feature set is never the headline"
    assert by[("text", "oracle_probe", "gbdt")]["leaky"]

    assert {p["split"] for p in res["preds"]} == {"dev", "test"}, "train predictions are not evidence"

    write_outputs(setup.out_path(), setup, res)
    out = setup.out_path()
    summary = json.loads((out / "summary.json").read_text())
    assert summary["meta"]["config_name"] == "predict_test"
    first = json.loads((out / "predictions.jsonl").read_text().splitlines()[0])
    assert "_meta" in first


def test_falls_back_to_grouped_cv_without_dev(setup, tmp_path):
    splits = tmp_path / "splits" / f"{BENCH}.json"
    obj = json.loads(splits.read_text())
    obj["train"] += obj["dev"]
    obj["dev"] = []
    splits.write_text(json.dumps(obj))
    res = run(setup)
    assert {e["clf_selected_on"] for e in res["results"]} == {"cv"}
