"""Validation contract for TurnRecord. These tests are the executable form of the rules
kvroute/schema.py documents, so a schema change that breaks a rule shows up here first."""

import json

import pytest
from pydantic import ValidationError

from kvroute.schema import MODEL_SLUGS, SPLITS, RunMeta, TurnRecord

# The example record from the plan, verbatim, as the canonical fixture.
PLAN_EXAMPLE = {
    "conv_id": "bfcl_mt_0042",
    "benchmark": "bfcl_v4_mt",
    "turn_idx": 3,
    "task_type": "function_call",
    "history_tokens": 4180,
    "src_model": "llama-3.2-3b",
    "tgt_model": "llama-3.1-8b",
    "condition": "translated",
    "translator": "ridge_k8",
    "ttft_ms": 41.2,
    "prefill_ms": 38.0,
    "translate_ms": 3.2,
    "output": "...",
    "task_score": 1.0,
    "kl_cold_vs_cond": 0.012,
    "nll_ref": 1.07,
    "probe": {"rel_l2_64": 0.21, "cos_64": 0.93},
    "seed": 0,
    "git_sha": "abc123",
}


def rec(**over):
    """The plan example with fields overridden."""
    return TurnRecord(**(PLAN_EXAMPLE | over))


# ----------------------------------------------------------------------------------- round trip


def test_plan_example_validates():
    r = TurnRecord(**PLAN_EXAMPLE)
    assert r.conv_id == "bfcl_mt_0042"
    assert r.hybrid_n is None
    assert r.is_translating
    assert r.key == ("bfcl_v4_mt", "bfcl_mt_0042", 3, "translated", "src")
    assert r.rollout == "src", "the escalation trajectory is the default"


def test_jsonl_round_trip_is_lossless():
    r = TurnRecord(**PLAN_EXAMPLE)
    line = r.model_dump_json()
    assert TurnRecord(**json.loads(line)) == r


def test_unknown_field_is_rejected():
    # Typos must fail loudly rather than vanish into the record.
    with pytest.raises(ValidationError):
        rec(ttft_seconds=0.04)


# ------------------------------------------------------------------------------------ conditions


@pytest.mark.parametrize("cond", ["warm", "cold", "translated", "text", "nohist", "hybrid_1", "hybrid_64"])
def test_valid_conditions(cond):
    over = {"condition": cond, "translator": "ridge_k8" if "hybrid" in cond else None}
    if cond == "warm":
        over |= {"src_model": "llama-3.1-8b", "prefill_ms": 0.0, "translate_ms": 0.0}
    if cond in ("cold", "nohist"):
        over |= {"kl_cold_vs_cond": 0.0, "translate_ms": 0.0}
    if cond == "translated":
        over |= {"translator": "ridge_k8"}
    assert TurnRecord(**(PLAN_EXAMPLE | over)).condition == cond


@pytest.mark.parametrize("cond", ["hybrid", "hybrid_0", "hybrid_-4", "HYBRID_64", "", "hot", "warm "])
def test_invalid_conditions(cond):
    with pytest.raises(ValidationError):
        rec(condition=cond)


@pytest.mark.parametrize(("cond", "n"), [("hybrid_64", 64), ("hybrid_1", 1), ("translated", None)])
def test_hybrid_n_is_read_from_the_condition(cond, n):
    assert rec(condition=cond, translator="ridge_k8").hybrid_n == n


# ------------------------------------------------------------------------- condition consistency


def test_translating_condition_needs_a_translator():
    with pytest.raises(ValidationError, match="requires a translator"):
        rec(condition="hybrid_64", translator=None)


def test_non_translating_condition_rejects_a_translator():
    with pytest.raises(ValidationError, match="only meaningful for a translating condition"):
        rec(condition="text", translator="ridge_k8", translate_ms=12.0)


def test_nohist_runs_no_translator():
    """The floor hands nothing over: no translator, and no translate time."""
    with pytest.raises(ValidationError, match="runs no translator"):
        rec(condition="nohist", translator=None, translate_ms=3.0)
    with pytest.raises(ValidationError, match="only meaningful for a translating condition"):
        rec(condition="nohist", translator="ridge_k8", translate_ms=0.0)


def test_nohist_is_a_reference_not_a_route_option():
    from kvroute.schema import BASE_CONDITIONS, REFERENCE_CONDITIONS

    assert "nohist" in BASE_CONDITIONS and "nohist" in REFERENCE_CONDITIONS
    r = rec(condition="nohist", translator=None, translate_ms=0.0)
    assert r.condition_kind == "nohist" and not r.is_translating and not r.reuses_own_cache


def test_nohist_is_not_allowed_at_turn_0():
    with pytest.raises(ValidationError, match="no history to hand off"):
        rec(condition="nohist", translator=None, translate_ms=0.0, turn_idx=0, history_tokens=0)


def test_warm_requires_same_model_on_both_sides():
    with pytest.raises(ValidationError, match="src_model must equal tgt_model"):
        rec(condition="warm", translator=None, prefill_ms=0.0, translate_ms=0.0)


def test_warm_prefills_the_prompt_but_not_the_history():
    """`prefill_ms` counts whatever was not already cached, which for warm is this turn's prompt.
    Warm's saving is the history, not the prompt, so a non-zero prefill_ms is correct."""
    r = rec(
        condition="warm",
        src_model="llama-3.1-8b",
        translator=None,
        translate_ms=0.0,
        prefill_ms=2.5,
        prefill_tokens=18,
        rollout="tgt",
    )
    assert r.prefill_ms == 2.5 and r.prefill_tokens == 18


def test_translating_into_the_same_model_is_rejected():
    """A cache translated from a model into itself is the identity -- that is `warm`, not a map."""
    with pytest.raises(ValidationError, match=r"into\s*\n?\s*itself|identity"):
        rec(src_model="llama-3.1-8b", tgt_model="llama-3.1-8b", translator="ridge_k8")


def test_cold_cannot_have_a_score_drop():
    with pytest.raises(ValidationError, match=r"score_drop must be 0\.0 or None"):
        rec(condition="cold", translator=None, translate_ms=0.0, kl_cold_vs_cond=0.0, score_drop=0.3)


def test_is_safe_and_label_rule_must_travel_together():
    with pytest.raises(ValidationError, match="set together"):
        rec(is_safe=True)
    with pytest.raises(ValidationError, match="set together"):
        rec(label_rule="kl<=0.05")
    r = rec(is_safe=True, label_rule="score_drop<=0.0 and kl<=0.05")
    assert r.is_safe is True


def test_rollout_is_part_of_the_key():
    """The two labelling passes must not collide on resume."""
    a = rec(condition="cold", translator=None, translate_ms=0.0, kl_cold_vs_cond=0.0, rollout="src")
    b = rec(condition="cold", translator=None, translate_ms=0.0, kl_cold_vs_cond=0.0, rollout="tgt")
    assert a.key != b.key and a.key[:4] == b.key[:4]


@pytest.mark.parametrize("cond", ["warm", "cold"])
def test_warm_and_cold_run_no_translator(cond):
    over = {"condition": cond, "translator": None, "translate_ms": 3.2}
    if cond == "warm":
        over |= {"src_model": "llama-3.1-8b", "prefill_ms": 0.0}
    if cond == "cold":
        over |= {"kl_cold_vs_cond": 0.0}
    with pytest.raises(ValidationError, match="translate_ms must be 0"):
        TurnRecord(**(PLAN_EXAMPLE | over))


def test_translated_requires_a_source_model():
    with pytest.raises(ValidationError, match="requires src_model"):
        rec(src_model=None)


# ------------------------------------------------------------------------------ cold is reference


def test_cold_cannot_diverge_from_itself():
    with pytest.raises(ValidationError, match=r"kl_cold_vs_cond must be 0\.0 or None"):
        rec(condition="cold", translator=None, translate_ms=0.0, kl_cold_vs_cond=0.012)


def test_cold_with_zero_kl_is_fine():
    assert rec(condition="cold", translator=None, translate_ms=0.0, kl_cold_vs_cond=0.0).condition == "cold"


def test_cold_gold_nll_delta_must_be_zero():
    with pytest.raises(ValidationError, match=r"delta_nll_gold must be 0\.0 or None"):
        rec(
            condition="cold",
            translator=None,
            translate_ms=0.0,
            kl_cold_vs_cond=0.0,
            nll_gold=1.2,
            delta_nll_gold=0.3,
        )
    ok = rec(
        condition="cold",
        translator=None,
        translate_ms=0.0,
        kl_cold_vs_cond=0.0,
        nll_gold=1.2,
        delta_nll_gold=0.0,
    )
    assert ok.delta_nll_gold == 0.0


def test_gold_nll_cannot_be_negative_but_its_delta_can():
    with pytest.raises(ValidationError):
        rec(nll_gold=-0.1)
    assert rec(nll_gold=0.8, delta_nll_gold=-0.2).delta_nll_gold == -0.2


# ------------------------------------------------------------------------------------- turn zero


def test_turn0_must_be_cold():
    with pytest.raises(ValidationError, match="no history to hand off"):
        rec(turn_idx=0, history_tokens=0)


def test_turn0_has_no_history():
    with pytest.raises(ValidationError, match="history_tokens=0"):
        rec(turn_idx=0, condition="cold", translator=None, translate_ms=0.0, kl_cold_vs_cond=0.0)


def test_turn0_cold_start_is_valid():
    r = rec(
        turn_idx=0,
        history_tokens=0,
        condition="cold",
        src_model=None,
        translator=None,
        translate_ms=0.0,
        kl_cold_vs_cond=0.0,
    )
    assert r.turn_idx == 0


# ---------------------------------------------------------------------------------------- models


def test_model_slug_must_be_registered():
    with pytest.raises(ValidationError, match="unknown model slug"):
        rec(tgt_model="llama-3.1-8B-Instruct")


def test_both_pairs_from_the_plan_are_registered():
    for slug in ("llama-3.2-3b", "llama-3.1-8b", "llama-3.1-70b"):
        assert slug in MODEL_SLUGS


def test_secondary_pairs_use_the_fp8_llama_3_1_70b():
    from kvroute.schema import MODEL_PAIRS

    assert MODEL_PAIRS["secondary"] == ("llama-3.1-8b", "llama-3.1-70b")
    assert MODEL_PAIRS["secondary_down"] == ("llama-3.1-70b", "llama-3.1-8b")
    assert MODEL_SLUGS["llama-3.1-70b"] == "RedHatAI/Meta-Llama-3.1-70B-Instruct-FP8"
    # every pair's slugs are registered, so a config can never name an unstaged model
    assert all(s in MODEL_SLUGS for pair in MODEL_PAIRS.values() for s in pair)


# ----------------------------------------------------------------------------------- misc fields


def test_negative_timings_are_rejected():
    with pytest.raises(ValidationError):
        rec(ttft_ms=-1.0)


def test_kl_must_be_non_negative():
    with pytest.raises(ValidationError):
        rec(kl_cold_vs_cond=-0.01)


def test_quality_fields_are_optional_before_labelling():
    r = rec(task_score=None, kl_cold_vs_cond=None, nll_ref=None, output=None, probe={})
    assert r.is_safe is None


def test_splits_are_train_dev_test():
    # "dev", not "val": the figures and the paper use dev.
    assert SPLITS == ("train", "dev", "test")


def test_run_meta_validates():
    m = RunMeta(
        git_sha="abc123",
        git_dirty=False,
        config_name="labels_primary.yaml",
        config_sha256="0" * 64,
        seed=0,
        created_utc="2026-11-08T00:00:00Z",
        kvroute_version="0.1.0",
        gpu="NVIDIA H200",
    )
    assert m.host is None


# ------------------------------------------------------------------- resume_N and direction


@pytest.mark.parametrize(
    ("cond", "kind", "n"),
    [
        ("resume_256", "resume", 256),
        ("hybrid_64", "hybrid", 64),
        ("warm", "warm", None),
        ("cold", "cold", None),
        ("translated", "translated", None),
    ],
)
def test_condition_kind_and_gap(cond, kind, n):
    over = {"condition": cond, "translator": "ridge_k8" if kind in ("hybrid", "translated") else None}
    if kind in ("warm", "resume"):
        over |= {"src_model": "llama-3.1-8b", "translate_ms": 0.0}
    if cond == "cold":
        over |= {"translate_ms": 0.0, "kl_cold_vs_cond": 0.0}
    r = TurnRecord(**(PLAN_EXAMPLE | over))
    assert r.condition_kind == kind and r.gap_n == n
    assert r.resume_gap == (n if kind == "resume" else None)
    assert r.hybrid_n == (n if kind == "hybrid" else None)


def test_resume_reuses_the_targets_own_cache():
    """resume_N means the TARGET held an earlier prefix, so both sides must be the same model."""
    r = rec(
        condition="resume_256", src_model="llama-3.1-8b", translator=None, translate_ms=0.0, rollout="tgt"
    )
    assert r.reuses_own_cache and r.direction == "same"
    with pytest.raises(ValidationError, match="must equal tgt_model"):
        rec(condition="resume_256", src_model="llama-3.2-3b", translator=None, translate_ms=0.0)


def test_resume_runs_no_translator():
    with pytest.raises(ValidationError, match="translate_ms must be 0"):
        rec(condition="resume_256", src_model="llama-3.1-8b", translator=None, translate_ms=5.0)
    with pytest.raises(ValidationError, match="only meaningful for a translating condition"):
        rec(condition="resume_256", src_model="llama-3.1-8b", translator="ridge_k8", translate_ms=0.0)


@pytest.mark.parametrize("cond", ["resume", "resume_0", "resume_-1"])
def test_bad_resume_conditions(cond):
    with pytest.raises(ValidationError):
        rec(condition=cond)


@pytest.mark.parametrize(
    ("src", "tgt", "want"),
    [
        ("llama-3.2-3b", "llama-3.1-8b", "up"),
        ("llama-3.1-8b", "llama-3.2-3b", "down"),
        ("llama-3.1-8b", "llama-3.1-8b", "same"),
        ("llama-3.1-8b", "llama-3.1-70b", "up"),
        ("llama-3.1-70b", "llama-3.1-8b", "down"),
    ],
)
def test_direction(src, tgt, want):
    over = {
        "src_model": src,
        "tgt_model": tgt,
        "condition": "cold",
        "translator": None,
        "translate_ms": 0.0,
        "kl_cold_vs_cond": 0.0,
    }
    assert TurnRecord(**(PLAN_EXAMPLE | over)).direction == want


def test_downgrade_cold_may_carry_a_real_score_drop():
    """On a downgrade, cold-on-the-smaller-model is genuinely worse than the stronger model's
    answer, and that gap is the capability cost. Only a cold-referenced cold must be zero."""
    r = rec(
        condition="cold",
        src_model="llama-3.1-8b",
        tgt_model="llama-3.2-3b",
        translator=None,
        translate_ms=0.0,
        kl_cold_vs_cond=0.0,
        score_drop=0.4,
        score_reference="llama-3.1-8b",
        is_safe=False,
        label_rule="score_drop<=0.0",
    )
    assert r.direction == "down" and r.score_drop == 0.4
    with pytest.raises(ValidationError, match=r"score_drop\s*\n?\s*must be 0\.0 or None"):
        rec(
            condition="cold",
            translator=None,
            translate_ms=0.0,
            kl_cold_vs_cond=0.0,
            score_drop=0.4,
            score_reference="cold",
        )


def test_score_drop_requires_a_named_reference():
    with pytest.raises(ValidationError, match="needs score_reference"):
        rec(score_drop=0.2)


def test_both_directions_of_each_pair_are_registered():
    from kvroute.schema import MODEL_PAIRS, MODEL_RANK

    up, down = MODEL_PAIRS["primary"], MODEL_PAIRS["primary_down"]
    assert up == tuple(reversed(down))
    assert MODEL_RANK[up[0]] < MODEL_RANK[up[1]]
    assert MODEL_PAIRS["primary"] == ("llama-3.2-3b", "llama-3.1-8b"), (
        "the primary pair is the matched-KV pair Exp 3a measured"
    )


def test_every_registered_pair_uses_a_registered_slug():
    """A pair naming a slug we never download is a run that dies at model load, not a typo
    that surfaces in review."""
    from kvroute.schema import MODEL_PAIRS, MODEL_RANK, MODEL_SLUGS

    for name, (src, tgt) in MODEL_PAIRS.items():
        assert src in MODEL_SLUGS, f"{name}: unknown src slug {src}"
        assert tgt in MODEL_SLUGS, f"{name}: unknown tgt slug {tgt}"
        assert src in MODEL_RANK and tgt in MODEL_RANK, f"{name}: unranked slug"


def test_the_1b_is_not_registered():
    """Dropped on 2026-11-11: it was the only mismatched-KV model we shipped, and keeping it
    would have meant re-establishing Exp 3a's thresholds for the primary pair."""
    from kvroute.schema import MODEL_RANK, MODEL_SLUGS

    assert "llama-3.2-1b" not in MODEL_SLUGS
    assert "llama-3.2-1b" not in MODEL_RANK
