"""route/live.py on tiny models: the cache bookkeeping is exact, every handoff executes, and the
records validate. The property that matters most is the first test's: a model that stays on its
own cache across turns must answer exactly as a cold prefill of the same history would."""

from __future__ import annotations

import json

import pytest
from conftest import StubTokenizer, needs_torch, tiny_llama

from kvroute.route import policies as P

S, L = "llama-3.2-3b", "llama-3.1-8b"
KL_EXACT = 1e-5  # fp32 on CPU: a reused prefix cache and a fresh prefill differ by rounding only


class _NoLatency:
    def predict(self, opt, history, prefill):
        return None


class _Flat:
    def predict(self, m, key, history, frm=None):
        return 0.0


class Scripted(P.Policy):
    """Chooses the handoff whose condition starts with the scripted prefix for that turn."""

    name = "scripted"

    def __init__(self, plan: dict[int, str]):
        self.plan = plan
        self.seen: dict[int, list[str]] = {}

    def choose(self, ctx):
        t = ctx.key[2]
        self.seen[t] = [c.opt[2] for c in ctx.cands]
        want = self.plan.get(t, "warm")
        return next(c for c in ctx.cands if c.opt[2].startswith(want))


@pytest.fixture(scope="module")
def runners():
    import torch

    from kvroute.labels.run import LabelRunner
    from kvroute.translate.ridge import _AdHocPair, fit

    small = tiny_llama(hidden=32, heads=4, kv_heads=2, layers=2, head_dim=8, seed=0)
    large = tiny_llama(hidden=64, heads=4, kv_heads=2, layers=3, head_dim=16, seed=1)
    texts = [f"some calibration text number {i} with a few more words in it" for i in range(12)]
    out = {}
    for src, tgt, a, b in ((small, large, S, L), (large, small, L, S)):
        pair = _AdHocPair(src, tgt, StubTokenizer(), StubTokenizer())
        pair.src_slug, pair.tgt_slug = a, b
        tr = fit(
            src, tgt, texts, k_src_layers=1, lam=0.01, pair=pair, stride=1, max_len=64,
            progress=False, stats_device=torch.device("cpu"),
        )  # fmt: skip
        tr.bind(pair, use_tgt_bos=False)
        out[(a, b)] = LabelRunner(pair, tr, max_new_tokens=5, kl_tokens=4, max_summary_tokens=5)
    assert out[(S, L)].pair.tgt is out[(L, S)].pair.src, "one copy of each model"
    return out


def _conv(n=5):
    from kvroute.bench.base import Conversation

    return Conversation(
        conv_id="c1",
        benchmark="stub",
        task_type="chat",
        system="a short passage",
        user_turns=[f"question number {i}" for i in range(n)],
    )


def _router(runners, policy, **kw):
    from kvroute.route.estimates import LossModel
    from kvroute.route.live import LiveRouter

    kw.setdefault("handoffs", ("cold", "translated", "hybrid_8", "text"))
    return LiveRouter(runners, policy, _Flat(), LossModel({}, {}, {}), _NoLatency(), sha="abc", **kw)


def _score(conv, t, output):
    return float(len(output) % 3) / 2.0


@needs_torch
@pytest.mark.parametrize("large", [False, True])
def test_staying_on_your_own_cache_is_exact(runners, large):
    router = _router(runners, P.Stay(large=large))
    recs = router.run_conversation(_conv(), _score)
    m = L if large else S
    assert [r.turn_idx for r in recs] == [0, 1, 2, 3, 4]
    assert recs[0].condition == "cold" and recs[0].history_tokens == 0
    for r in recs[1:]:
        assert r.rollout == "live" and r.src_model == r.tgt_model == m
        assert r.condition == "warm" or r.condition.startswith("resume_"), r.condition
        assert r.prefill_tokens < r.features["history_tokens"], "the history was not re-prefilled"
        assert r.kl_cold_vs_cond <= KL_EXACT, (r.turn_idx, r.condition, r.kl_cold_vs_cond)
        assert r.score_drop == 0.0, "same distribution, greedy: the same answer as cold"
        assert r.translate_ms == 0.0 and r.features["cache_lossy_tokens"] == 0


@needs_torch
def test_every_handoff_executes_and_resume_after_a_switch_is_exact(runners):
    policy = Scripted({1: "translated", 2: "resume_", 3: "hybrid_8", 4: "cold", 5: "text", 6: "warm"})
    router = _router(runners, policy)
    recs = {r.turn_idx: r for r in router.run_conversation(_conv(7), _score)}

    up = recs[1]  # small -> large through the translator
    assert (up.src_model, up.tgt_model, up.condition, up.translator) == (S, L, "translated", "ridge_k1")
    assert up.translate_ms > 0 and up.kl_cold_vs_cond is not None
    assert up.features["cache_lossy_tokens"] > 0, "the large model now holds translated KV"

    back = recs[2]  # the small model served turn 0, so it resumes from that prefix
    assert "resume_" in " ".join(policy.seen[2]), policy.seen[2]
    assert back.tgt_model == S and back.condition.startswith("resume_") and back.features["switched"] == 1
    assert back.src_model == S, "schema: resume_N continues the target's own cache"
    assert back.features["prev_rank"] > 2, "the model it switched away from is in features"
    assert back.prefill_tokens < back.features["history_tokens"] + back.features["prompt_tokens"]
    assert back.kl_cold_vs_cond <= KL_EXACT, "a resumed prefix is exact"

    assert recs[3].condition == "hybrid_8" and recs[3].tgt_model == L
    assert recs[4].condition == "cold" and recs[4].tgt_model == S and recs[4].kl_cold_vs_cond == 0.0
    text = recs[5]
    assert text.condition == "text" and text.tgt_model == L and text.translate_ms > 0
    after_text = recs[6]  # the large model holds a summary prompt, not the history
    assert after_text.tgt_model == L
    assert after_text.condition == "cold", "nothing of the real history was resident"
    for r in recs.values():
        assert r.rollout == "live" and r.ttft_ms >= r.prefill_ms


@needs_torch
def test_no_translating_option_without_a_translator(runners):
    bare = dict(runners)
    saved = {k: r.tr for k, r in bare.items()}
    try:
        for r in bare.values():
            r.tr = None
        policy = Scripted({})
        _router(bare, policy).run_conversation(_conv(3), _score)
        assert all(
            "translated" not in c and not c.startswith("hybrid_") for cs in policy.seen.values() for c in cs
        )
        assert all("cold" in cs and "text" in cs for cs in policy.seen.values())
    finally:
        for k, r in bare.items():
            r.tr = saved[k]


@needs_torch
def test_summary_has_the_simulators_columns_and_the_oracle_is_refused(runners):
    from kvroute.route.live import summarise

    router = _router(runners, Scripted({1: "cold", 2: "warm", 3: "translated"}))
    router.run_conversation(_conv(4), _score)
    (row,) = [r for r in summarise(router, "scripted", 0.0, 0.0) if r["benchmark"] == "all"]
    assert row["n_turns"] == 3, "turn 0 has no decision"
    for k in ("mean_score", "mean_ttft_ms", "switch_rate", "frac_large", "mean_decide_ms", "mean_kl_vs_cold"):
        assert row[k] is not None, k
    assert row["switch_rate"] == pytest.approx(2 / 3)
    with pytest.raises(ValueError, match="oracle"):
        _router(runners, P.Oracle())


def test_common_prefix_and_cold_tail():
    from kvroute.route.live import cold_tail, common_prefix

    assert common_prefix([1, 2, 3, 4], [1, 2, 9, 4]) == 2
    assert common_prefix([1, 2], [1, 2, 3]) == 2 and common_prefix([], [1]) == 0
    assert cold_tail("hybrid_64") == 64 and cold_tail("translated") == 0


def test_online_loss_applies_part_b_to_an_unlabelled_turn(tmp_path):
    """The simulator looks P(safe) up in predictions.jsonl; a live turn has no row there, so the
    same headline classifier is applied to that turn's pre-commit features."""
    import pickle

    np = pytest.importorskip("numpy")
    pytest.importorskip("sklearn")
    from sklearn.linear_model import LogisticRegression

    from kvroute.bench.base import Conversation
    from kvroute.labels.validate import pair_label
    from kvroute.predict.features import build_features, vectorise
    from kvroute.route.estimates import LossModel
    from kvroute.route.live import LiveRouter, OnlineLoss

    conv = Conversation(conv_id="c", benchmark="b", task_type="t", user_turns=["q0", "q1"])
    views = [LiveRouter._view(conv, 1, h, 12) for h in (50, 100, 2000, 4000)]
    X, cols = vectorise([build_features(v, ["cheap"]) for v in views])
    clf = LogisticRegression().fit(np.nan_to_num(X), [1, 1, 0, 0])  # long histories are unsafe
    pair = pair_label(S, L)
    blob = {"models": {(pair, "translated", "cheap", "logistic", "clf"): {"model": clf, "columns": cols}},
            "feature_sets": {"cheap": ["cheap"]}}  # fmt: skip
    (tmp_path / "models.pkl").write_bytes(pickle.dumps(blob))
    (tmp_path / "summary.json").write_text(json.dumps({"results": [
        {"pair": pair, "condition": "translated", "feature_set": "cheap", "kind": "logistic",
         "headline": True}
    ]}))  # fmt: skip
    opt = (S, L, "translated")
    base = LossModel({opt: 0.5, (S, L, "text"): 0.25}, {opt: 0.4}, {})
    loss = OnlineLoss.load(base, tmp_path / "models.pkl")
    loss.turn = {"conv": conv, "view": LiveRouter._view(conv, 1, 60, 12)}
    short = loss.p_safe(opt, ("b", "c", 1))
    loss.turn = {"conv": conv, "view": LiveRouter._view(conv, 1, 3500, 12)}
    long = loss.p_safe(opt, ("b", "c", 1))
    assert short > 0.5 > long
    assert loss.predict(opt, ("b", "c", 1)) == pytest.approx((1 - long) * 0.4)
    assert loss.p_safe((S, L, "text"), ("b", "c", 1)) == 0.25, "no model for it: the train base rate"
    assert OnlineLoss.load(base, tmp_path / "absent.pkl").p_safe(opt, ("b", "c", 1)) == 0.5
