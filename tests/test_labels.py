"""labels/: sharding, resume, the KL reference, and exhibit T1's statistics.

The end-to-end test runs the real `LabelRunner` on tiny models, so the conditions, the timings,
the teacher-forced KL and the record validation are all exercised without a GPU.
"""

from __future__ import annotations

import itertools
import json

import numpy as np
import pytest
from conftest import StubTokenizer, needs_torch, tiny_llama

from kvroute.labels.validate import collect, perm_pvalue, spearman, summarise
from kvroute.schema import TurnRecord

# ------------------------------------------------------------------- sharding and resume (no torch)


def test_shard_of_is_stable_across_processes():
    import subprocess
    import sys

    from kvroute.labels.run import shard_of

    code = (
        "import sys; sys.path.insert(0, '.');"
        "from kvroute.labels.run import shard_of; print(shard_of('bfcl_mt_0042', 4))"
    )
    out = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        cwd=str(__import__("pathlib").Path(__file__).resolve().parents[1]),
    )
    assert int(out.stdout.strip()) == shard_of("bfcl_mt_0042", 4), "crc32, not salted hash()"


def test_shards_partition_the_conversations():
    from kvroute.labels.run import shard_of

    ids = [f"conv_{i:04d}" for i in range(500)]
    for n in (1, 3, 4, 8):
        buckets = [[] for _ in range(n)]
        for c in ids:
            buckets[shard_of(c, n)].append(c)
        assert sum(len(b) for b in buckets) == len(ids)
        assert len({c for b in buckets for c in b}) == len(ids), "no conversation in two shards"


@pytest.mark.parametrize(("spec", "want"), [(None, (0, 1)), ("0/1", (0, 1)), ("2/4", (2, 4))])
def test_parse_shard(spec, want):
    from kvroute.labels.run import parse_shard

    assert parse_shard(spec) == want


@pytest.mark.parametrize("spec", ["4/4", "5/2", "-1/3"])
def test_parse_shard_rejects_out_of_range(spec):
    from kvroute.labels.run import parse_shard

    with pytest.raises(ValueError):
        parse_shard(spec)


def test_shard_path_naming(tmp_path):
    from kvroute.labels.run import shard_path

    base = tmp_path / "labels_primary.jsonl"
    assert shard_path(base, 0, 1) == base
    assert shard_path(base, 2, 4).name == "labels_primary.shard2of4.jsonl"


def _rec(**kw):
    base = dict(
        conv_id="c1",
        benchmark="b",
        turn_idx=1,
        task_type="chat",
        history_tokens=100,
        src_model="llama-3.2-3b",
        tgt_model="llama-3.1-8b",
        condition="cold",
        translator=None,
        ttft_ms=10.0,
        prefill_ms=9.0,
        translate_ms=0.0,
        seed=0,
        git_sha="abc",
    )
    base.update(kw)
    return TurnRecord(**base)


def test_resume_skips_written_records(tmp_path):
    from kvroute.provenance import JsonlWriter, existing_keys, run_meta

    p = tmp_path / "r.jsonl"
    meta = run_meta("labels_primary.yaml", "0" * 64, 0)
    with JsonlWriter(p, meta) as w:
        w.write(_rec(condition="cold", kl_cold_vs_cond=0.0))
        w.write(_rec(condition="translated", translator="ridge_k8", translate_ms=3.0, kl_cold_vs_cond=0.01))
    done = existing_keys([p])
    assert ("b", "c1", 1, "cold", "src") in done
    assert ("b", "c1", 1, "translated", "src") in done
    assert ("b", "c1", 1, "text", "src") not in done
    assert ("b", "c1", 1, "cold", "tgt") not in done, "the tgt rollout is a separate record"


def test_writer_appends_and_keeps_one_meta_header(tmp_path):
    from kvroute.provenance import JsonlWriter, read_jsonl, read_meta, run_meta

    p = tmp_path / "r.jsonl"
    with JsonlWriter(p, run_meta("c.yaml", "0" * 64, 0)) as w:
        w.write(_rec())
    with JsonlWriter(p, run_meta("c.yaml", "1" * 64, 0)) as w:
        w.write(_rec(turn_idx=2))
    lines = [json.loads(x) for x in p.read_text().splitlines()]
    assert sum("_meta" in x for x in lines) == 1, "a resumed run must not add a second header"
    assert len(list(read_jsonl(p))) == 2
    assert read_meta(p).config_sha256 == "0" * 64


def test_truncated_tail_does_not_break_resume(tmp_path):
    from kvroute.provenance import JsonlWriter, existing_keys, run_meta

    p = tmp_path / "r.jsonl"
    with JsonlWriter(p, run_meta("c.yaml", "0" * 64, 0)) as w:
        w.write(_rec(condition="cold", kl_cold_vs_cond=0.0))
    with p.open("a") as fh:
        fh.write('{"conv_id": "c2", "benchm')  # killed mid-write
    assert ("b", "c1", 1, "cold", "src") in existing_keys([p])


# ----------------------------------------------------------------------------- the bench contract


def test_jsonl_adapter_round_trip(tmp_path):
    from kvroute.bench.base import Conversation, load_benchmark, write_jsonl_conversations

    convs = [
        Conversation(
            conv_id=f"c{i}",
            benchmark="jsonl",
            task_type="chat",
            user_turns=["hi", "more"],
            reference=["a", "b"],
        )
        for i in range(3)
    ]
    p = write_jsonl_conversations(tmp_path / "c.jsonl", convs)
    got = load_benchmark("jsonl", path=p, limit=2)
    assert len(got) == 2 and got.conversations[0].n_turns == 2
    assert got.scorer(got.conversations[0], 0, "anything") is None


def test_real_adapters_say_they_are_unimplemented():
    from kvroute.bench.base import load_benchmark

    for name in ("bfcl_v4_mt", "tau2", "mrcr"):
        with pytest.raises(NotImplementedError, match="owner D"):
            load_benchmark(name)


def test_reference_length_is_validated():
    from kvroute.bench.base import Conversation

    with pytest.raises(ValueError, match="references for"):
        Conversation(conv_id="c", benchmark="b", task_type="t", user_turns=["a", "b"], reference=["only one"])


# -------------------------------------------------------------------------------- exhibit T1 math


def test_spearman_matches_known_values():
    import numpy as np

    assert spearman(np.array([1.0, 2, 3, 4]), np.array([1.0, 2, 3, 4])) == pytest.approx(1.0)
    assert spearman(np.array([1.0, 2, 3, 4]), np.array([4.0, 3, 2, 1])) == pytest.approx(-1.0)
    # monotone but not linear: Spearman sees 1.0 where Pearson would not
    assert spearman(np.array([1.0, 2, 3, 4]), np.array([1.0, 4, 9, 16])) == pytest.approx(1.0)


def test_spearman_handles_ties():
    import numpy as np

    r = spearman(np.array([1.0, 1, 2, 2]), np.array([1.0, 1, 2, 2]))
    assert r == pytest.approx(1.0)


def test_spearman_against_scipy_if_available():
    import numpy as np

    scipy_stats = pytest.importorskip("scipy.stats")
    rng = np.random.default_rng(0)
    for _ in range(5):
        x, y = rng.normal(size=30), rng.normal(size=30)
        assert spearman(x, y) == pytest.approx(scipy_stats.spearmanr(x, y).statistic, abs=1e-9)


def test_perm_pvalue_is_small_for_a_real_correlation():
    import numpy as np

    x = np.arange(30.0)
    y = x + np.random.default_rng(0).normal(scale=0.5, size=30)
    assert perm_pvalue(x, y, n_perm=2000) < 0.01


def test_collect_pairs_conditions_with_their_cold_reference(tmp_path):
    from kvroute.provenance import JsonlWriter, run_meta

    p = tmp_path / "r.jsonl"
    with JsonlWriter(p, run_meta("c.yaml", "0" * 64, 0)) as w:
        for t in (1, 2):
            w.write(_rec(turn_idx=t, condition="cold", task_score=1.0, kl_cold_vs_cond=0.0, ttft_ms=100.0))
            w.write(
                _rec(
                    turn_idx=t,
                    condition="translated",
                    translator="ridge_k8",
                    translate_ms=3.0,
                    task_score=0.5 if t == 1 else 1.0,
                    kl_cold_vs_cond=0.2 if t == 1 else 0.01,
                    ttft_ms=20.0,
                )
            )
    rows = collect([p])
    assert len(rows) == 2
    by_turn = {r["turn_idx"]: r for r in rows}
    assert by_turn[1]["score_drop"] == pytest.approx(0.5)
    assert by_turn[2]["score_drop"] == pytest.approx(0.0)
    # summarise groups by condition@rollout, so a trajectory's rows are never mixed
    s = {(r["benchmark"], r["condition"]): r for r in summarise(rows, n_perm=200)}
    assert s[("b", "translated@src")]["n_scored"] == 2
    assert s[("b", "translated@src")]["mean_ttft_speedup_vs_cold"] == pytest.approx(5.0)
    assert s[("b", "translated@src")]["underpowered"] is True
    assert all(r["rollout"] == "src" for r in rows)


def test_unscored_records_are_not_counted_as_zero_drop(tmp_path):
    from kvroute.provenance import JsonlWriter, run_meta

    p = tmp_path / "r.jsonl"
    with JsonlWriter(p, run_meta("c.yaml", "0" * 64, 0)) as w:
        w.write(_rec(condition="cold", task_score=None, kl_cold_vs_cond=0.0))
        w.write(_rec(condition="translated", translator="ridge_k8", task_score=None, kl_cold_vs_cond=0.3))
    rows = collect([p])
    assert rows[0]["score_drop"] is None
    assert summarise(rows, n_perm=10)[0]["n_scored"] == 0


# ------------------------------------------------------------------------------------ end to end


def StubPair():
    """A ModelPair over tiny models, labelled with real slugs so TurnRecord validation applies.

    Subclasses the real `_AdHocPair` rather than re-implementing it, so the test exercises the
    production tokenisation and KV-capture paths.
    """
    from kvroute.translate.ridge import _AdHocPair

    pair = _AdHocPair(
        tiny_llama(hidden=32, heads=4, kv_heads=2, layers=2, head_dim=8, seed=0),
        tiny_llama(hidden=64, heads=4, kv_heads=2, layers=3, head_dim=16, seed=1),
        StubTokenizer(),
        StubTokenizer(),
    )
    pair.src_slug, pair.tgt_slug = "llama-3.2-3b", "llama-3.1-8b"
    return pair


@pytest.fixture
def runner_and_conv(calib_texts):
    import torch

    from kvroute.bench.base import Conversation, no_scorer
    from kvroute.labels.run import LabelRunner
    from kvroute.translate.ridge import fit

    pair = StubPair()
    tr = fit(
        pair.src,
        pair.tgt,
        calib_texts,
        k_src_layers=1,
        lam=0.01,
        pair=pair,
        stride=1,
        max_len=64,
        progress=False,
        stats_device=torch.device("cpu"),
    )
    tr.bind(pair, use_tgt_bos=False)
    runner = LabelRunner(pair, tr, max_new_tokens=6, kl_tokens=4, max_summary_tokens=6, probe_positions=4)
    conv = Conversation(
        conv_id="c1",
        benchmark="stub",
        task_type="chat",
        user_turns=[
            {"role": "user", "content": "first question here"},
            {"role": "user", "content": "second question here"},
        ],
    )
    return runner, conv, no_scorer


@needs_torch
def test_run_turn_produces_a_valid_record_per_condition(runner_and_conv):
    runner, conv, scorer = runner_and_conv
    history = [conv.user_turns[0], {"role": "assistant", "content": "an answer from the source"}]
    conditions = ["cold", "translated", "text", "hybrid_4"]
    recs = runner.run_turn(conv, 1, history, conditions, scorer, seed=0, sha="abc", want=set(conditions))
    got = {r.condition: r for r in recs}
    assert set(got) == set(conditions), f"missing {set(conditions) - set(got)}"

    for r in recs:
        assert r.ttft_ms > 0
        assert r.turn_idx == 1 and r.history_tokens > 0
        assert r.output is not None
        assert r.features["history_tokens"] == r.history_tokens

    assert got["cold"].kl_cold_vs_cond == 0.0, "cold is the reference"
    assert got["cold"].translate_ms == 0.0 and got["cold"].translator is None
    assert got["translated"].translator == runner.tr.name
    assert got["translated"].translate_ms > 0, "translation time must be recorded"
    assert got["hybrid_4"].translator == runner.tr.name
    assert got["text"].translator is None and got["text"].translate_ms > 0, "summariser time"
    for cond in ("translated", "text", "hybrid_4"):
        assert got[cond].kl_cold_vs_cond is not None and got[cond].kl_cold_vs_cond >= 0


@needs_torch
def test_nohist_is_the_turn_prompt_without_the_history(runner_and_conv):
    """The floor prefills system + this user turn only, so it cannot depend on the history, and it
    must be exactly what `cold` would see with an empty history."""
    runner, conv, scorer = runner_and_conv
    conds = ["cold", "nohist"]
    h1 = [conv.user_turns[0], {"role": "assistant", "content": "an answer from the source"}]
    h2 = [conv.user_turns[0], {"role": "assistant", "content": "a much longer, quite different answer"}]
    a = {r.condition: r for r in runner.run_turn(conv, 1, h1, conds, scorer, 0, "abc", want=set(conds))}
    b = {r.condition: r for r in runner.run_turn(conv, 1, h2, conds, scorer, 0, "abc", want=set(conds))}

    floor_ids = runner.chat_ids(conv.prompt_messages(1, []), add_generation_prompt=True)
    for got in (a, b):
        r = got["nohist"]
        assert r.prefill_tokens == len(floor_ids), "system + this turn's message, nothing else"
        assert r.prefill_tokens < got["cold"].prefill_tokens
        assert r.history_tokens == got["cold"].history_tokens, "history_tokens says what was dropped"
        assert r.translator is None and r.translate_ms == 0.0 and r.probe == {}
        assert r.kl_cold_vs_cond is not None and r.kl_cold_vs_cond >= 0
    assert a["nohist"].output == b["nohist"].output, "the floor must not see the history"


@needs_torch
def test_tail_probe_is_on_every_record_of_the_turn(runner_and_conv):
    """Switch-time signals: the same values on every condition, cold included, since a router
    has them before it picks one."""
    runner, conv, scorer = runner_and_conv
    history = [conv.user_turns[0], {"role": "assistant", "content": "an answer from the source"}]
    conds = ["cold", "translated", "text", "hybrid_4"]
    recs = runner.run_turn(conv, 1, history, conds, scorer, 0, "abc", want=set(conds))
    tails = [
        {k: v for k, v in r.features.items() if k.startswith("tail_") or k == "probe_cost_ms"} for r in recs
    ]
    assert set(tails[0]) == {"tail_rel_l2_4", "tail_cos_4", "tail_nll_4", "probe_cost_ms"}
    assert all(t == tails[0] for t in tails), "one probe per turn, shared by every condition"
    t = tails[0]
    assert t["tail_rel_l2_4"] > 0 and -1 <= t["tail_cos_4"] <= 1 and t["tail_nll_4"] > 0
    assert t["probe_cost_ms"] > 0


@needs_torch
def test_tail_probe_never_prefills_the_whole_history(runner_and_conv):
    """Deployable means the target runs only the last P history tokens -- never the full prefill
    the leaky probe needs."""
    from kvroute.translate.pair import crop_cache

    runner, conv, _ = runner_and_conv
    history = [conv.user_turns[0], {"role": "assistant", "content": "an answer from the source"}]
    hist_ids, _ = runner.split_prompt(conv, 1, history)
    _, src_cache, _ = runner._prefill(runner.pair.load("src"), hist_ids)
    src_cache = crop_cache(src_cache, len(hist_ids))

    seen = []
    hook = runner.pair.tgt.get_input_embeddings().register_forward_hook(
        lambda _m, inp, _out: seen.append(inp[0].shape[-1])
    )
    try:
        feats = runner.tail_probe(src_cache, conv, hist_ids)
    finally:
        hook.remove()
    assert feats and seen == [runner.probe_positions], f"target ran on {seen} tokens"


@needs_torch
def test_tail_probe_of_a_perfect_translation_is_exact(runner_and_conv, monkeypatch):
    """Aligned positions: if the 'translation' is the target's own cache, the recomputed tail
    matches it exactly -- so any mismatch on real runs is the translator's, not the probe's."""
    from kvroute.translate.pair import crop_cache

    runner, conv, _ = runner_and_conv
    history = [conv.user_turns[0], {"role": "assistant", "content": "an answer from the source"}]
    hist_ids, _ = runner.split_prompt(conv, 1, history)
    _, true, _ = runner._prefill(runner.pair.load("tgt"), hist_ids)
    true = crop_cache(true, len(hist_ids))
    _, src_cache, _ = runner._prefill(runner.pair.load("src"), hist_ids)
    monkeypatch.setattr(runner.tr, "apply", lambda _src, n_tokens: runner._prefix_copy(true, n_tokens))
    feats = runner.tail_probe(src_cache, conv, hist_ids)
    assert feats["tail_rel_l2_4"] == pytest.approx(0.0, abs=1e-4)
    assert feats["tail_cos_4"] == pytest.approx(1.0, abs=1e-4)


@needs_torch
def test_tail_probe_skips_a_history_too_short_to_leave_a_prefix(runner_and_conv):
    runner, conv, _ = runner_and_conv
    assert runner.tail_probe(None, conv, list(range(runner.probe_positions))) == {}


@needs_torch
def test_probes_are_recorded_for_translating_conditions(runner_and_conv):
    runner, conv, scorer = runner_and_conv
    history = [conv.user_turns[0], {"role": "assistant", "content": "an answer from the source"}]
    recs = {
        r.condition: r
        for r in runner.run_turn(
            conv, 1, history, ["cold", "translated"], scorer, 0, "abc", want={"cold", "translated"}
        )
    }
    probe = recs["translated"].probe
    assert set(probe) == {"rel_l2_4", "cos_4"}
    assert probe["rel_l2_4"] >= 0 and -1.0 <= probe["cos_4"] <= 1.0


@needs_torch
def test_want_subset_limits_what_is_returned(runner_and_conv):
    """Resume path: cold is always computed because KL needs it, but only wanted records come back."""
    runner, conv, scorer = runner_and_conv
    history = [conv.user_turns[0], {"role": "assistant", "content": "an answer"}]
    recs = runner.run_turn(conv, 1, history, ["cold", "translated"], scorer, 0, "abc", want={"translated"})
    assert [r.condition for r in recs] == ["translated"]
    assert recs[0].kl_cold_vs_cond is not None, "KL still measured against a recomputed cold"


@needs_torch
def test_non_prefix_stable_template_is_rejected(runner_and_conv):
    from kvroute.bench.base import Conversation

    runner, _, _ = runner_and_conv

    class Unstable(StubTokenizer):
        calls = 0

        def apply_chat_template(self, messages, add_generation_prompt=False, tokenize=True, **kw):
            Unstable.calls += 1
            ids = super().apply_chat_template(messages, add_generation_prompt, tokenize, **kw)
            return ids[1:] if add_generation_prompt else ids

    runner.pair.tok = Unstable()
    conv = Conversation(conv_id="c", benchmark="b", task_type="t", user_turns=["one", "two"])
    with pytest.raises(RuntimeError, match="not prefix-stable"):
        runner.split_prompt(conv, 1, [conv.user_turns[0], {"role": "assistant", "content": "x"}])


# ----------------------------------------------------------------- rollouts, warm, and is_safe


def test_conditions_for_rollout():
    from kvroute.labels.run import conditions_for_rollout

    asked = ["warm", "cold", "translated", "text", "hybrid_64", "hybrid_256", "nohist"]
    src = conditions_for_rollout(asked, "src")
    assert src[0] == "cold", "cold is always first: it is the reference"
    assert "warm" not in src, "the target never held a source-generated history"
    assert {"translated", "text", "hybrid_64", "hybrid_256", "nohist"} <= set(src)

    tgt = conditions_for_rollout(asked, "tgt")
    assert set(tgt) == {"cold", "warm"}, "translating from the target into itself is the identity"


def test_cold_is_added_even_if_not_requested():
    from kvroute.labels.run import conditions_for_rollout

    assert conditions_for_rollout(["translated"], "src")[0] == "cold"


@pytest.mark.parametrize(
    ("drop", "kl", "want"),
    [
        (0.0, 0.01, True),  # no score loss, small divergence
        (1.0, 0.01, False),  # lost the turn
        (0.0, 0.90, False),  # score held but the distribution moved a lot
    ],
)
def test_safety_rule(drop, kl, want):
    from kvroute.labels.safety import SafetyThresholds

    t = SafetyThresholds(max_kl=0.05, max_score_drop=0.0)
    safe, rule = t.label("b", drop, kl)
    assert safe is want and "score_drop" in rule and "kl" in rule


def test_safety_falls_back_to_kl_when_unscored_and_says_so():
    from kvroute.labels.safety import SafetyThresholds

    t = SafetyThresholds(max_kl=0.05, max_score_drop=0.0)
    safe, rule = t.label("b", None, 0.01)
    assert safe is True and rule == "kl<=0.05 (no task_score)"
    assert t.label("b", None, None) == (None, None), "nothing to judge -> no label"


def test_safety_per_benchmark_override():
    from kvroute.labels.safety import SafetyThresholds

    t = SafetyThresholds(max_kl=0.05, max_score_drop=0.0, per_benchmark={"mrcr": {"max_score_drop": 0.1}})
    assert t.label("mrcr", 0.05, 0.01)[0] is True
    assert t.label("bfcl_v4_mt", 0.05, 0.01)[0] is False


@needs_torch
def test_tgt_rollout_records_warm(runner_and_conv):
    """warm only exists when the target generated the history, and it must prefill the prompt
    only -- acquiring the history cache is not part of its cost."""
    runner, conv, scorer = runner_and_conv
    runner.rollout = "tgt"
    runner.rollout_role = "tgt"
    runner.history_model_slug = runner.pair.tgt_slug

    history = [conv.user_turns[0], {"role": "assistant", "content": "an answer from the target"}]
    recs = {
        r.condition: r
        for r in runner.run_turn(
            conv, 1, history, ["cold", "warm"], scorer, 0, "abc", want={"cold", "warm"}, with_probe=False
        )
    }
    assert set(recs) == {"cold", "warm"}
    warm, cold = recs["warm"], recs["cold"]
    assert warm.rollout == "tgt" and warm.src_model == warm.tgt_model
    assert warm.translate_ms == 0.0
    assert warm.prefill_tokens < cold.prefill_tokens, "warm prefills the prompt, cold the history too"
    assert warm.prefill_ms > 0, "warm still prefills this turn's prompt"
    assert cold.prefill_tokens == warm.prefill_tokens + cold.history_tokens


@needs_torch
def test_rollout_is_recorded_and_keys_do_not_collide(runner_and_conv):
    runner, conv, scorer = runner_and_conv
    history = [conv.user_turns[0], {"role": "assistant", "content": "an answer"}]
    src_rec = runner.run_turn(conv, 1, history, ["cold"], scorer, 0, "abc", want={"cold"}, with_probe=False)[
        0
    ]
    runner.rollout, runner.rollout_role = "tgt", "tgt"
    runner.history_model_slug = runner.pair.tgt_slug
    tgt_rec = runner.run_turn(conv, 1, history, ["cold"], scorer, 0, "abc", want={"cold"}, with_probe=False)[
        0
    ]
    assert src_rec.rollout == "src" and tgt_rec.rollout == "tgt"
    assert src_rec.key != tgt_rec.key
    assert src_rec.src_model == "llama-3.2-3b" and tgt_rec.src_model == "llama-3.1-8b"


@needs_torch
def test_labels_are_written_with_their_rule(runner_and_conv):
    runner, conv, scorer = runner_and_conv
    from kvroute.labels.safety import COLD_RULE, SafetyThresholds

    runner.safety = SafetyThresholds(max_kl=10.0, max_score_drop=0.0)
    history = [conv.user_turns[0], {"role": "assistant", "content": "an answer"}]
    recs = {
        r.condition: r
        for r in runner.run_turn(
            conv,
            1,
            history,
            ["cold", "translated"],
            scorer,
            0,
            "abc",
            want={"cold", "translated"},
            with_probe=False,
        )
    }
    assert recs["cold"].is_safe is True and recs["cold"].label_rule == COLD_RULE
    assert recs["cold"].score_drop is None, "cold is the reference, not a drop from itself"
    # the stub benchmark scores nothing, so the label must come from KL and say so
    assert recs["translated"].label_rule == "kl<=10.0 (no task_score)"
    assert recs["translated"].is_safe is True
    assert recs["translated"].score_drop is None


@needs_torch
def test_score_drop_uses_the_cold_score_of_the_same_turn(runner_and_conv):
    """With a real scorer, score_drop must be cold_score - cond_score, and is_safe must use it."""
    runner, conv, _ = runner_and_conv
    from kvroute.labels.safety import SafetyThresholds

    runner.safety = SafetyThresholds(max_kl=10.0, max_score_drop=0.0)

    def scorer(c, t, output):
        return 1.0 if "cold" not in getattr(scorer, "seen", "") else 0.0

    calls = {"n": 0}

    def alternating(c, t, output):
        calls["n"] += 1
        return 1.0 if calls["n"] == 1 else 0.25  # cold scores first

    history = [conv.user_turns[0], {"role": "assistant", "content": "an answer"}]
    recs = {
        r.condition: r
        for r in runner.run_turn(
            conv,
            1,
            history,
            ["cold", "translated"],
            alternating,
            0,
            "abc",
            want={"cold", "translated"},
            with_probe=False,
        )
    }
    assert recs["cold"].task_score == 1.0
    assert recs["translated"].task_score == 0.25
    assert recs["translated"].score_drop == pytest.approx(0.75)
    assert recs["translated"].is_safe is False, "0.75 of score lost is not safe"
    assert recs["translated"].label_rule == "score_drop<=0.0 and kl<=10.0"


def test_kl_float_error_is_clamped_but_real_negatives_raise():
    """`warm` is mathematically lossless, so its KL to cold is float error: a few e-4 in bf16, and
    it can land a hair below zero. That is clamped. A genuinely negative KL is misalignment."""
    from kvroute.labels.run import KL_FLOOR_TOL, _clamp_kl

    assert _clamp_kl(0.5, "translated", "c", 1) == 0.5
    assert _clamp_kl(-9.19e-09, "warm", "c", 1) == 0.0
    assert _clamp_kl(-KL_FLOOR_TOL / 2, "warm", "c", 1) == 0.0
    with pytest.raises(RuntimeError, match="negative beyond float error"):
        _clamp_kl(-0.4, "translated", "c", 1)


@needs_torch
def test_warm_matches_cold_quality(runner_and_conv):
    """The design claim behind `warm`: a prefix cache is exactly correct, so warm loses nothing.
    Its KL to cold must be ~0 while a translated cache's is not."""
    runner, conv, scorer = runner_and_conv
    runner.rollout, runner.rollout_role = "tgt", "tgt"
    runner.history_model_slug = runner.pair.tgt_slug
    history = [conv.user_turns[0], {"role": "assistant", "content": "an answer from the target"}]
    warm = {
        r.condition: r
        for r in runner.run_turn(
            conv, 1, history, ["cold", "warm"], scorer, 0, "abc", want={"cold", "warm"}, with_probe=False
        )
    }["warm"]
    assert warm.kl_cold_vs_cond == pytest.approx(0.0, abs=1e-5)
    assert warm.output is not None


# --------------------------------------------------------------- resume_N and bidirectional


def test_resume_prefix_len():
    from kvroute.labels.run import _resume_prefix_len

    assert _resume_prefix_len(1000, 256) == 744
    with pytest.raises(RuntimeError, match="just 'cold'"):
        _resume_prefix_len(100, 256)  # nothing would stay cached


def test_resume_is_offered_only_on_the_tgt_rollout():
    from kvroute.labels.run import conditions_for_rollout

    asked = ["warm", "cold", "translated", "hybrid_64", "resume_256"]
    assert "resume_256" not in conditions_for_rollout(asked, "src")
    assert "resume_256" in conditions_for_rollout(asked, "tgt")
    assert "hybrid_64" not in conditions_for_rollout(asked, "tgt")


@needs_torch
def test_resume_costs_less_than_cold_and_loses_nothing(runner_and_conv):
    """The design claim for resume_N: a retained prefix is exactly correct, so quality equals
    cold's while only the gap is prefilled."""
    runner, conv, scorer = runner_and_conv
    runner.rollout, runner.rollout_role = "tgt", "tgt"
    runner.history_model_slug = runner.pair.tgt_slug
    history = [
        conv.user_turns[0],
        {
            "role": "assistant",
            "content": "a longer answer from the target "
            "so that the history has enough tokens to leave a prefix",
        },
    ]
    conds = ["cold", "warm", "resume_8"]
    recs = {
        r.condition: r
        for r in runner.run_turn(conv, 1, history, conds, scorer, 0, "abc", want=set(conds), with_probe=False)
    }
    assert set(recs) == set(conds)
    res, warm, cold = recs["resume_8"], recs["warm"], recs["cold"]
    assert res.resume_gap == 8
    assert res.translator is None and res.translate_ms == 0.0
    assert res.src_model == res.tgt_model, "resume reuses the target's own cache"
    # cost ordering: warm prefills the prompt, resume the prompt + gap, cold the whole history
    assert warm.prefill_tokens < res.prefill_tokens < cold.prefill_tokens
    assert res.prefill_tokens == warm.prefill_tokens + 8
    # and it is lossless
    assert res.kl_cold_vs_cond == pytest.approx(0.0, abs=1e-5)


@needs_torch
def test_resume_does_not_disturb_the_shared_cache(runner_and_conv):
    """resume_N crops a copy; if it cropped the shared cache, every later condition would silently
    see a truncated history."""
    runner, conv, scorer = runner_and_conv
    runner.rollout, runner.rollout_role = "tgt", "tgt"
    runner.history_model_slug = runner.pair.tgt_slug
    history = [conv.user_turns[0], {"role": "assistant", "content": "an answer long enough to crop"}]
    conds = ["cold", "resume_4", "warm"]  # warm runs AFTER resume on purpose
    recs = {
        r.condition: r
        for r in runner.run_turn(conv, 1, history, conds, scorer, 0, "abc", want=set(conds), with_probe=False)
    }
    assert recs["warm"].prefill_tokens < recs["resume_4"].prefill_tokens
    assert recs["warm"].kl_cold_vs_cond == pytest.approx(0.0, abs=1e-5)


@needs_torch
def test_downgrade_scores_against_the_stronger_model(runner_and_conv):
    """Switching down: score_drop must reference the STRONGER model, not the small model's own
    cold answer -- otherwise a faithful translation of a worse answer counts as safe."""
    runner, conv, _ = runner_and_conv
    from kvroute.labels.safety import SafetyThresholds

    # flip the pair into a downgrade: 8b (history, reference) -> 3b (takes over)
    runner.pair.src_slug, runner.pair.tgt_slug = "llama-3.1-8b", "llama-3.2-3b"
    runner.history_model_slug = "llama-3.1-8b"
    runner.direction, runner.reference_role = "down", "src"
    runner.reference_slug = "llama-3.1-8b"
    runner.safety = SafetyThresholds(max_kl=10.0, max_score_drop=0.0)

    scores = iter([1.0, 0.2, 0.1])  # reference (8B), then cold(3B), then translated(3B)

    def scorer(c, t, output):
        return next(scores, 0.0)

    history = [conv.user_turns[0], {"role": "assistant", "content": "an answer from the 8b"}]
    recs = {
        r.condition: r
        for r in runner.run_turn(
            conv,
            1,
            history,
            ["cold", "translated"],
            scorer,
            0,
            "abc",
            want={"cold", "translated"},
            with_probe=False,
            rollout_answer="the 8b answer",
        )
    }
    for r in recs.values():
        assert r.direction == "down"
        assert r.score_reference == "llama-3.1-8b", "not 'cold'"
    # cold on the 3B carries the pure capability cost, which is the point of the decomposition
    assert recs["cold"].score_drop == pytest.approx(0.8)
    assert recs["cold"].is_safe is False, "the 3B alone already loses the turn"
    assert recs["translated"].score_drop == pytest.approx(0.9)


@needs_torch
def test_escalation_still_references_cold(runner_and_conv):
    runner, conv, _ = runner_and_conv
    from kvroute.labels.safety import SafetyThresholds

    runner.safety = SafetyThresholds(max_kl=10.0, max_score_drop=0.0)
    calls = {"n": 0}

    def scorer(c, t, output):
        calls["n"] += 1
        return 1.0 if calls["n"] == 1 else 0.5

    history = [conv.user_turns[0], {"role": "assistant", "content": "an answer"}]
    recs = {
        r.condition: r
        for r in runner.run_turn(
            conv,
            1,
            history,
            ["cold", "translated"],
            scorer,
            0,
            "abc",
            want={"cold", "translated"},
            with_probe=False,
            rollout_answer="ignored on an escalation",
        )
    }
    assert runner.direction == "up"
    assert recs["cold"].score_drop is None and recs["cold"].score_reference is None
    assert recs["translated"].score_reference == "cold"
    assert recs["translated"].score_drop == pytest.approx(0.5)


# ------------------------------------------------------------------ kappa calibration (T1)


def _cal_rows(n=60, bench="b", noise=0.0):
    """KL and score_drop that agree perfectly below/above a true threshold of 0.04."""
    rows = []
    for i in range(n):
        kl = 0.002 * i  # 0 .. 0.118
        drop = 0.0 if kl <= 0.04 else 1.0  # ground truth flips at 0.04
        if noise and i % noise == 0:
            drop = 1.0 - drop
        rows.append({"benchmark": bench, "kl": kl, "score_drop": drop})
    return rows


def test_kappa_calibration_recovers_the_true_threshold():
    from kvroute.labels.validate import calibrate_kappa

    cal = {c["benchmark"]: c for c in calibrate_kappa(_cal_rows(), eps=0.0, configured=0.05)}
    c = cal["b"]
    assert not c["degenerate"]
    assert c["kappa_best"] == pytest.approx(0.04, abs=0.0021), c
    assert c["youden_j"] == pytest.approx(1.0), "a separable problem should reach J = 1"
    assert c["accuracy"] == pytest.approx(1.0)


def test_kappa_calibration_reports_the_configured_value_alongside():
    from kvroute.labels.validate import calibrate_kappa

    c = calibrate_kappa(_cal_rows(), eps=0.0, configured=0.05)[0]
    # 0.05 is too permissive against a true 0.04, so it must score strictly worse than k*
    assert c["configured_kappa"] == 0.05
    assert c["youden_j_at_configured"] < c["youden_j"]


def test_kappa_calibration_flags_degenerate_labels():
    """All-safe or none-safe carries no information; the sweep must say so, not pick a number."""
    from kvroute.labels.validate import calibrate_kappa

    allsafe = [{"benchmark": "b", "kl": 0.001 * i, "score_drop": 0.0} for i in range(40)]
    out = calibrate_kappa(allsafe, eps=0.0)[0]
    assert out["degenerate"] and out["kappa_best"] is None and out["base_rate_safe"] == 1.0

    nonesafe = [{"benchmark": "b", "kl": 0.001 * i, "score_drop": 1.0} for i in range(40)]
    assert calibrate_kappa(nonesafe, eps=0.0)[0]["degenerate"]


def test_kappa_calibration_skips_unscored_rows_and_small_samples():
    from kvroute.labels.validate import calibrate_kappa

    rows = [
        *_cal_rows(60),
        {"benchmark": "b", "kl": 0.5, "score_drop": None},
        {"benchmark": "b", "kl": None, "score_drop": 1.0},
    ]
    assert calibrate_kappa(rows, eps=0.0)[0]["n"] == 60
    assert calibrate_kappa(_cal_rows(10), eps=0.0, min_n=20)[0]["degenerate"] is True


def test_kappa_calibration_has_an_all_row_across_benchmarks():
    from kvroute.labels.validate import calibrate_kappa

    rows = _cal_rows(60, "b1") + _cal_rows(60, "b2")
    names = [c["benchmark"] for c in calibrate_kappa(rows, eps=0.0)]
    assert names == ["b1", "b2", "ALL"], "ALL must come last so the per-benchmark rows read first"
    assert calibrate_kappa(rows, eps=0.0)[-1]["n"] == 120


def test_render_kappa_is_printable():
    from kvroute.labels.validate import calibrate_kappa, render_kappa

    text = render_kappa(calibrate_kappa(_cal_rows(), eps=0.0, configured=0.05))
    assert "kappa calibration" in text and "max_kl_cold_vs_cond" in text


# ------------------------------------------------------------------ gold-answer NLL (delta_nll_gold)


@needs_torch
def test_gold_nll_is_recorded_and_cold_is_its_reference(runner_and_conv):
    """With a gold answer, every condition records nll_gold; cold's delta is 0, warm's ~0 (a prefix
    cache is exact), and a lossy handoff's delta is a finite number of either sign."""
    from kvroute.bench.base import Conversation

    runner, conv, scorer = runner_and_conv
    conv = Conversation(
        conv_id="g1",
        benchmark="stub",
        task_type="chat",
        user_turns=[t["content"] for t in conv.user_turns],
        reference=["first gold", "second gold answer"],
    )
    history = [conv.user_turns[0], {"role": "assistant", "content": "an answer from the source"}]
    gold = runner.gold_ids(conv, 1, history)
    assert gold, "a turn with a reference must yield gold token ids"

    conds = ["cold", "translated", "text"]
    got = {
        r.condition: r for r in runner.run_turn(conv, 1, history, conds, scorer, 0, "abc", want=set(conds))
    }
    assert got["cold"].nll_gold is not None and got["cold"].nll_gold > 0
    assert got["cold"].delta_nll_gold == 0.0
    for c in ("translated", "text"):
        r = got[c]
        assert r.nll_gold is not None and r.nll_gold > 0
        assert r.delta_nll_gold == pytest.approx(r.nll_gold - got["cold"].nll_gold)

    runner.rollout, runner.rollout_role = "tgt", "tgt"
    runner.history_model_slug = runner.pair.tgt_slug
    tgt_hist = [conv.user_turns[0], {"role": "assistant", "content": "an answer from the target"}]
    warm = {
        r.condition: r
        for r in runner.run_turn(
            conv, 1, tgt_hist, ["cold", "warm"], scorer, 0, "abc", want={"cold", "warm"}, with_probe=False
        )
    }["warm"]
    assert warm.delta_nll_gold == pytest.approx(0.0, abs=1e-4)


@needs_torch
def test_no_gold_means_no_gold_nll(runner_and_conv):
    runner, conv, scorer = runner_and_conv  # the fixture conversation has no references
    history = [conv.user_turns[0], {"role": "assistant", "content": "an answer"}]
    assert runner.gold_ids(conv, 1, history) is None
    for r in runner.run_turn(conv, 1, history, ["cold", "text"], scorer, 0, "abc", want={"cold", "text"}):
        assert r.nll_gold is None and r.delta_nll_gold is None


@needs_torch
def test_gold_ids_are_capped(runner_and_conv):
    from kvroute.bench.base import Conversation

    runner, conv, _ = runner_and_conv
    conv = Conversation(
        conv_id="g2", benchmark="stub", task_type="chat", user_turns=["q0", "q1"], reference=["a", "x " * 500]
    )
    runner.gold_tokens = 7
    assert len(runner.gold_ids(conv, 1, [conv.user_turns[0], {"role": "assistant", "content": "a"}])) == 7


# ------------------------------------------------------------------------- resident shared prefix


def _conv_with_shared_prefix():
    from kvroute.bench.base import Conversation

    shared = "answer briefly"
    return Conversation(
        conv_id="sp1",
        benchmark="stub",
        task_type="chat",
        system=shared + "\n\nPassage:\nthe cat sat on the mat",
        user_turns=["who sat?", "where?"],
        meta={"shared_prefix": shared},
    )


@needs_torch
def test_shared_prefix_is_off_unless_enabled(runner_and_conv):
    runner, _, _ = runner_and_conv
    conv = _conv_with_shared_prefix()
    assert runner.shared_prefix_ids(conv) == []
    runner.shared_prefix_resident = True
    ids = runner.shared_prefix_ids(conv)
    full = runner.chat_ids([{"role": "system", "content": conv.system}])
    assert 0 < len(ids) < len(full) and full[: len(ids)] == ids


@needs_torch
def test_spliced_prefix_is_the_targets_exact_kv(runner_and_conv):
    """The first P positions of a translated cache become what the target itself computes."""
    import torch
    from kvtransfer.hf import cache_layer

    runner, _, _ = runner_and_conv
    runner.shared_prefix_resident = True
    conv = _conv_with_shared_prefix()
    history = [conv.user_turns[0], {"role": "assistant", "content": "the cat"}]
    hist_ids, _ = runner.split_prompt(conv, 1, history)
    x = torch.tensor([hist_ids])
    with torch.no_grad():
        src_cache = runner.pair.src(input_ids=x, use_cache=True).past_key_values
        true = runner.pair.tgt(input_ids=x, use_cache=True).past_key_values
    cache = runner.tr.apply(src_cache)
    P = runner.splice_shared_prefix(cache, conv, hist_ids, len(hist_ids))
    assert P == len(runner.shared_prefix_ids(conv)) > 0
    for li in range(runner.tr.tgt_spec.n_layers):
        for got, want in zip(cache_layer(cache, li), cache_layer(true, li), strict=True):
            assert torch.allclose(got[:, :, :P], want[:, :, :P], atol=1e-5), "prefix must be exact"
            assert not torch.allclose(got[:, :, P:], want[:, :, P:], atol=1e-5), "the rest stays translated"


@needs_torch
def test_shared_prefix_never_splices_past_the_translated_part(runner_and_conv):
    runner, _, _ = runner_and_conv
    runner.shared_prefix_resident = True
    conv = _conv_with_shared_prefix()
    history = [conv.user_turns[0], {"role": "assistant", "content": "the cat"}]
    hist_ids, _ = runner.split_prompt(conv, 1, history)
    import torch

    with torch.no_grad():
        src_cache = runner.pair.src(input_ids=torch.tensor([hist_ids]), use_cache=True).past_key_values
    cache = runner.tr.apply(src_cache, n_tokens=3)
    assert runner.splice_shared_prefix(cache, conv, hist_ids, 3) == 3


@needs_torch
def test_run_turn_with_resident_prefix_still_produces_valid_records(runner_and_conv):
    from kvroute.bench.base import no_scorer

    runner, _, _ = runner_and_conv
    runner.shared_prefix_resident = True
    conv = _conv_with_shared_prefix()
    history = [conv.user_turns[0], {"role": "assistant", "content": "the cat"}]
    conds = ["cold", "translated", "hybrid_4"]
    recs = runner.run_turn(conv, 1, history, conds, no_scorer, seed=0, sha="abc", want=set(conds))
    assert {r.condition for r in recs} == set(conds)


# ----------------------------------------------------------- T1 inference: the conversation is the unit


def _clustered(n_conv=12, per=6, seed=0):
    """KL and drop that correlate ONLY through a per-conversation offset: within any conversation
    they are independent. A turn-level test calls that a strong effect; a conversation-aware test
    must not."""
    rng = np.random.default_rng(seed)
    x, y, g = [], [], []
    for c in range(n_conv):
        offset = rng.normal(0, 3)
        x += list(offset + rng.normal(0, 0.1, per))
        y += list(offset + rng.normal(0, 0.1, per))
        g += [f"c{c}"] * per
    return np.array(x), np.array(y), g


def test_within_conversation_permutation_is_not_fooled_by_clustering():
    x, y, g = _clustered()
    assert perm_pvalue(x, y, n_perm=1000) < 0.01, "turn-level permutation sees the cluster effect"
    assert perm_pvalue(x, y, n_perm=1000, groups=g) > 0.05, "within-conversation must not"


def test_within_conversation_permutation_finds_a_real_within_effect():
    rng = np.random.default_rng(1)
    x = rng.normal(size=60)
    y = x + rng.normal(0, 0.3, 60)
    g = [f"c{i // 5}" for i in range(60)]
    assert perm_pvalue(x, y, n_perm=1000, groups=g) < 0.01


def test_within_permutation_keeps_each_conversations_values():
    """Shuffling within groups must never move a value to another conversation."""
    from kvroute.labels.validate import perm_pvalue as pv

    x = np.arange(9, dtype=float)
    y = np.array([0, 0, 0, 1, 1, 1, 2, 2, 2], dtype=float)  # constant within each group
    g = ["a"] * 3 + ["b"] * 3 + ["c"] * 3
    # every within-group shuffle leaves y unchanged, so every permutation matches rho exactly
    assert pv(x, y, n_perm=50, groups=g) == 1.0


def test_cluster_bootstrap_ci_brackets_rho_and_widens_with_clustering():
    from kvroute.labels.validate import cluster_bootstrap_ci

    rng = np.random.default_rng(2)
    x = rng.normal(size=120)
    y = x + rng.normal(0, 0.5, 120)
    lo, hi = cluster_bootstrap_ci(x, y, [f"c{i // 4}" for i in range(120)])
    assert lo < spearman(x, y) < hi
    xc, yc, gc = _clustered(n_conv=8)
    lo_c, hi_c = cluster_bootstrap_ci(xc, yc, gc)
    lo_t, hi_t = cluster_bootstrap_ci(xc, yc, list(range(len(xc))))  # pretend turns are independent
    assert (hi_c - lo_c) > (hi_t - lo_t), "8 conversations carry less information than 48 turns"


def test_summary_reports_conversations_as_the_sample_size(tmp_path):
    from kvroute.provenance import JsonlWriter, run_meta

    p = tmp_path / "r.jsonl"
    with JsonlWriter(p, run_meta("c.yaml", "0" * 64, 0)) as w:
        for conv in ("a", "b", "c"):
            for t, (kl, score) in enumerate([(0.0, 1.0), (0.5, 0.0), (0.1, 1.0)], start=1):
                w.write(_rec(conv_id=conv, turn_idx=t, condition="cold", task_score=1.0, kl_cold_vs_cond=0.0))
                w.write(
                    _rec(
                        conv_id=conv,
                        turn_idx=t,
                        condition="translated",
                        translator="ridge_k8",
                        task_score=score,
                        kl_cold_vs_cond=kl,
                    )
                )
    s = {r["condition"]: r for r in summarise(collect([p]), n_perm=50)}
    row = next(v for k, v in s.items() if k.startswith("translated"))
    assert row["n_conv"] == 3 and row["n_scored"] == 9
    assert row["underpowered"], "3 conversations is underpowered however many turns they hold"


# ------------------------------------------------- T1: delta NLL of the gold answer, and the KL noise floor


def _t1_file(tmp_path, cond_kls, nll_of_kl=lambda kl: 1.0 + kl, warm=False):
    """3 conversations x len(cond_kls) turns; the condition's gold NLL rises with its KL."""
    from kvroute.provenance import JsonlWriter, run_meta

    p = tmp_path / "r.jsonl"
    extra = {"rollout": "tgt"} if warm else {"translator": "ridge_k8"}
    cond = "warm" if warm else "translated"
    with JsonlWriter(p, run_meta("c.yaml", "0" * 64, 0)) as w:
        for conv in ("a", "b", "c"):
            for t, kl in enumerate(cond_kls, start=1):
                w.write(
                    _rec(
                        conv_id=conv,
                        turn_idx=t,
                        condition="cold",
                        task_score=1.0,
                        kl_cold_vs_cond=0.0,
                        nll_gold=1.0,
                        # run.py stamps every record of a rollout with the history's model, cold too
                        **({"rollout": "tgt", "src_model": _rec().tgt_model} if warm else {}),
                    )
                )
                kw = dict(extra)
                if warm:
                    kw["src_model"] = kw["tgt_model"] = _rec().tgt_model
                w.write(
                    _rec(
                        conv_id=conv,
                        turn_idx=t,
                        condition=cond,
                        task_score=1.0,  # F1 ties everywhere: only NLL can rank these turns
                        kl_cold_vs_cond=kl,
                        nll_gold=nll_of_kl(kl),
                        **kw,
                    )
                )
    return p


def test_delta_nll_is_paired_with_its_cold_record_and_ranks_what_f1_ties(tmp_path):
    from kvroute.labels.validate import render

    p = _t1_file(tmp_path, [0.01, 0.1, 0.3, 0.6])
    rows = collect([p])
    assert {round(r["delta_nll_gold"], 6) for r in rows} == {0.01, 0.1, 0.3, 0.6}
    row = next(r for r in summarise(rows, n_perm=50) if r["condition"].startswith("translated"))
    assert row["spearman_kl_vs_delta_nll"] == pytest.approx(1.0)
    assert row["n_with_nll"] == 12 and row["mean_delta_nll_gold"] == pytest.approx(0.2525)
    # F1 is all ties, so rho_F1 is undefined -- exactly the case delta NLL is for
    assert row["spearman_kl_vs_score_drop"] != row["spearman_kl_vs_score_drop"]
    assert not row["below_noise_floor"]
    assert "rho_NLL" in render([row])


def test_rows_without_gold_nll_are_left_out_not_zeroed(tmp_path):
    p = _t1_file(tmp_path, [0.1, 0.2], nll_of_kl=lambda kl: None)
    rows = collect([p])
    assert all(r["delta_nll_gold"] is None for r in rows)
    row = next(r for r in summarise(rows, n_perm=10) if r["condition"].startswith("translated"))
    assert row["n_with_nll"] == 0


def test_conditions_below_the_kl_noise_floor_show_no_rho(tmp_path):
    from kvroute.labels.validate import KL_NOISE_FLOOR, render

    # warm-like: perfectly ordered, but every KL is bf16 rounding noise
    p = _t1_file(tmp_path, [1e-4, 2e-4, 4e-4, 7e-4], warm=True)
    summary = summarise(collect([p]), n_perm=20)
    row = next(r for r in summary if r["condition"].startswith("warm"))
    assert row["median_kl"] < KL_NOISE_FLOOR and row["below_noise_floor"]
    assert row["spearman_kl_vs_delta_nll"] == pytest.approx(1.0), "still computed, for the CSV"
    line = next(ln for ln in render(summary).splitlines() if "warm@tgt" in ln)
    assert "below KL noise floor" in line and "1.000" not in line
    # ALL pools conditions and is never flagged on its own median
    assert not next(r for r in summary if r["condition"] == "ALL")["below_noise_floor"]


def test_two_directions_in_one_glob_are_kept_apart(tmp_path):
    """labels_primary*.jsonl also matches labels_primary_down.jsonl: same conv, turn and rollout."""
    from kvroute.labels.validate import calibrate_kappa, render
    from kvroute.provenance import JsonlWriter, run_meta

    up, down = ("llama-3.2-3b", "llama-3.1-8b"), ("llama-3.1-8b", "llama-3.2-3b")
    paths = []
    for name, (src, tgt), kl in (("up", up, 0.2), ("down", down, 0.05)):
        p = tmp_path / f"labels_primary_{name}.jsonl"
        with JsonlWriter(p, run_meta("c.yaml", "0" * 64, 0)) as w:
            for t in (1, 2, 3):
                common = dict(turn_idx=t, src_model=src, tgt_model=tgt)
                w.write(_rec(condition="cold", task_score=1.0, kl_cold_vs_cond=0.0, **common))
                w.write(
                    _rec(
                        condition="translated",
                        translator="ridge_k8",
                        task_score=1.0 - kl * t,
                        kl_cold_vs_cond=kl * t,
                        **common,
                    )
                )
        paths.append(p)
    rows = collect(paths)
    assert len(rows) == 6, "neither direction may overwrite the other"
    assert {r["pair"] for r in rows} == {"3.2-3b->3.1-8b", "3.1-8b->3.2-3b"}
    summary = summarise(rows, n_perm=10)
    tr = {r["pair"]: r for r in summary if r["condition"] == "translated@src"}
    assert tr["3.2-3b->3.1-8b"]["mean_kl"] == pytest.approx(0.4)
    assert tr["3.1-8b->3.2-3b"]["mean_kl"] == pytest.approx(0.1)
    assert "3.1-8b->3.2-3b" in render(summary)
    cal = {c["benchmark"] for c in calibrate_kappa(rows, min_n=1)}
    assert cal >= {"b 3.2-3b->3.1-8b", "b 3.1-8b->3.2-3b"}


def test_one_direction_keeps_the_plain_layout(tmp_path):
    p = _t1_file(tmp_path, [0.1, 0.2])
    assert all(r["pair"] == "" for r in summarise(collect([p]), n_perm=10))


# ------------------------------------------------------------------- timing: warmup and repeats


QUALITY_FIELDS = ("output", "task_score", "kl_cold_vs_cond", "nll_gold", "prefill_tokens", "is_safe")


def _run_all(runner, conv, scorer):
    """Every condition on its own rollout, keyed by (rollout, condition)."""
    history = [conv.user_turns[0], {"role": "assistant", "content": "an answer from the source"}]
    out = {}
    for rollout, conds in (
        ("src", ["cold", "translated", "text", "hybrid_4"]),
        ("tgt", ["cold", "warm", "resume_4"]),
    ):
        runner.rollout, runner.rollout_role = rollout, rollout
        runner.history_model_slug = runner.pair.src_slug if rollout == "src" else runner.pair.tgt_slug
        for r in runner.run_turn(
            conv, 1, history, conds, scorer, 0, "abc", want=set(conds), with_probe=False
        ):
            out[(rollout, r.condition)] = r
    return out


@needs_torch
def test_timing_repeats_do_not_change_any_quality_field(runner_and_conv):
    """Repeating the timed handoff must leave the answer, the KL and the gold NLL exactly as a
    single run gives them: warm and resume_N start each repeat from a fresh copy of the cache."""
    runner, conv, scorer = runner_and_conv
    once = _run_all(runner, conv, scorer)
    assert ("tgt", "warm") in once and ("tgt", "resume_4") in once and ("src", "hybrid_4") in once

    runner.timing_warmup, runner.timing_repeats = 1, 3
    repeated = _run_all(runner, conv, scorer)
    assert set(repeated) == set(once)
    for key, rec in once.items():
        for field in QUALITY_FIELDS:
            assert getattr(repeated[key], field) == getattr(rec, field), (key, field)
        assert repeated[key].ttft_ms > 0 and repeated[key].prefill_ms > 0


@needs_torch
def test_handoff_is_run_warmup_plus_repeats_times_and_summarised_once(runner_and_conv, monkeypatch):
    runner, conv, scorer = runner_and_conv
    runner.timing_warmup, runner.timing_repeats = 2, 3
    built, summarised = [], []
    real_build, real_summarise = runner.build_target_cache, runner.summarise
    monkeypatch.setattr(
        runner, "build_target_cache", lambda cond, *a, **k: (built.append(cond), real_build(cond, *a, **k))[1]
    )
    monkeypatch.setattr(
        runner, "summarise", lambda *a, **k: (summarised.append(1), real_summarise(*a, **k))[1]
    )
    history = [conv.user_turns[0], {"role": "assistant", "content": "an answer from the source"}]
    conds = ["cold", "translated", "text"]
    recs = {
        r.condition: r
        for r in runner.run_turn(conv, 1, history, conds, scorer, 0, "abc", want=set(conds), with_probe=False)
    }
    assert {c: built.count(c) for c in conds} == dict.fromkeys(conds, 5)
    assert len(summarised) == 1, "the summariser decodes for seconds: once per turn, not per repeat"
    # the summariser ran before the timed loop, and its time must still be inside text's TTFT
    assert recs["text"].ttft_ms >= recs["text"].translate_ms > 0


@needs_torch
def test_resident_prefix_splice_is_not_charged_to_ttft(runner_and_conv, monkeypatch):
    """The resident shared prefix is a copy a serving system would never make, so it must not
    reach TTFT -- and excluding it must not change a single quality field."""
    import time

    from kvroute.bench.base import no_scorer

    runner, _, _ = runner_and_conv
    runner.shared_prefix_resident = True
    conv = _conv_with_shared_prefix()
    history = [conv.user_turns[0], {"role": "assistant", "content": "the cat"}]
    conds = ["cold", "translated", "hybrid_4"]
    plain = {
        r.condition: r for r in runner.run_turn(conv, 1, history, conds, no_scorer, 0, "abc", set(conds))
    }

    real_splice = runner.splice_shared_prefix
    monkeypatch.setattr(
        runner, "splice_shared_prefix", lambda *a, **k: (time.sleep(0.3), real_splice(*a, **k))[1]
    )
    slow = {r.condition: r for r in runner.run_turn(conv, 1, history, conds, no_scorer, 0, "abc", set(conds))}
    for cond in ("translated", "hybrid_4"):
        assert slow[cond].ttft_ms < 300, f"{cond}: the splice was charged to TTFT"
        assert slow[cond].ttft_ms >= slow[cond].prefill_ms + slow[cond].translate_ms
        for field in QUALITY_FIELDS:
            assert getattr(slow[cond], field) == getattr(plain[cond], field), (cond, field)


def test_timing_from_config():
    from kvroute.labels.run import timing_from_config, timing_note

    assert timing_from_config({}) == (0, 1), "no timing block: one reading, as before"
    assert timing_from_config({"timing": {"warmup": 2, "repeats": 5, "report": "median"}}) == (2, 5)
    with pytest.raises(SystemExit):
        timing_from_config({"timing": {"warmup": 2, "repeats": 5, "report": "mean"}})
    assert timing_note(0, 1) == "single shot, no warmup"
    assert timing_note(2, 5) == "median of 5 after 2 warmup"


def test_runner_rejects_a_timing_block_that_measures_nothing():
    pytest.importorskip("torch")
    from kvroute.labels.run import LabelRunner

    with pytest.raises(ValueError):
        LabelRunner(None, None, timing_repeats=0)


# ------------------------------------------------------------------- recompute_S: which part to rebuild


def _conv_with_segments():
    from kvroute.bench.base import Conversation

    shared = "answer briefly"
    system = shared + "\n\nReport:\nrevenue rose\nTable:\n2009 | 7\nsee note"
    t0 = system.index("Table:")
    return Conversation(
        conv_id="seg1",
        benchmark="stub",
        task_type="chat",
        system=system,
        user_turns=["what rose?", "by how much?"],
        meta={"shared_prefix": shared, "segments": {"table": [t0, t0 + len("Table:\n2009 | 7")]}},
    )


def _setup_segments(runner):
    import torch

    runner.shared_prefix_resident = True
    conv = _conv_with_segments()
    history = [conv.user_turns[0], {"role": "assistant", "content": "revenue"}]
    hist_ids, prompt_ids = runner.split_prompt(conv, 1, history)
    x = torch.tensor([hist_ids])
    with torch.no_grad():
        src_cache = runner.pair.src(input_ids=x, use_cache=True).past_key_values
        true = runner.pair.tgt(input_ids=x, use_cache=True).past_key_values
    return conv, history, hist_ids, prompt_ids, src_cache, true


def _layers(cache):
    from kvtransfer.hf import cache_layer, cache_num_layers

    return [cache_layer(cache, li) for li in range(cache_num_layers(cache))]


def test_recompute_conditions_are_translating_and_named_by_segment():
    from kvroute.labels.run import conditions_for_rollout
    from kvroute.schema import CONDITION_RE, is_translating_condition

    for c in ("recompute_table", "recompute_system", "recompute_dialogue"):
        assert CONDITION_RE.match(c) and is_translating_condition(c)
    for bad in ("recompute_", "recompute_Table", "recompute_1"):
        assert not CONDITION_RE.match(bad)
    assert not is_translating_condition("cold") and not is_translating_condition("resume_4")
    assert "recompute_table" in conditions_for_rollout(["cold", "recompute_table"], "src")
    assert "recompute_table" not in conditions_for_rollout(["cold", "recompute_table"], "tgt")
    rec = _rec(condition="recompute_table", translator="ridge_k8", translate_ms=1.0)
    assert (rec.condition_kind, rec.segment, rec.is_translating, rec.hybrid_n) == (
        "recompute",
        "table",
        True,
        None,
    )
    with pytest.raises(ValueError):
        _rec(condition="recompute_table", translator=None)  # a translating condition names its translator


@needs_torch
def test_segment_spans_follow_the_characters(runner_and_conv):
    """The stub tokenizer is one token per character, so the spans can be checked exactly."""
    runner, _, _ = runner_and_conv
    conv, _, hist_ids, _, _, _ = _setup_segments(runner)
    head = len(runner.chat_ids([{"role": "system", "content": ""}]))  # BOS + the role tag
    sys_end = len(runner.chat_ids([{"role": "system", "content": conv.system}]))
    c0, c1 = conv.meta["segments"]["table"]
    assert runner.segment_span(conv, hist_ids, "table") == (head + c0, head + c1)
    assert runner.segment_span(conv, hist_ids, "system") == (head + len("answer briefly"), sys_end)
    assert runner.segment_span(conv, hist_ids, "dialogue") == (sys_end, len(hist_ids))
    runner.shared_prefix_resident = False
    assert runner.segment_span(conv, hist_ids, "system")[0] == head, "no resident prefix: the whole message"
    with pytest.raises(RuntimeError, match="no segment"):
        runner.segment_span(conv, hist_ids, "footnotes")


@needs_torch
def test_recompute_dialogue_is_hybrid_of_the_same_length(runner_and_conv):
    """Two names for one cache: rebuilding every earlier turn = hybrid_N with N = their length."""
    import torch

    runner, _, _ = runner_and_conv
    conv, history, hist_ids, prompt_ids, src_cache, _ = _setup_segments(runner)
    a, b = runner.segment_span(conv, hist_ids, "dialogue")
    out_r = runner.build_target_cache("recompute_dialogue", hist_ids, prompt_ids, src_cache, conv, 1, history)
    out_h = runner.build_target_cache(f"hybrid_{b - a}", hist_ids, prompt_ids, src_cache, conv, 1, history)
    assert torch.allclose(out_r[0], out_h[0], atol=1e-5), "same first-token logits"
    assert out_r[2] == out_h[2] and out_r[5] == out_h[5], "same length and prefill tokens"
    for (kr, vr), (kh, vh) in zip(_layers(out_r[1]), _layers(out_h[1]), strict=True):
        assert torch.allclose(kr, kh, atol=1e-5) and torch.allclose(vr, vh, atol=1e-5)


@needs_torch
def test_recompute_system_makes_the_document_exact_and_keeps_the_dialogue_translated(runner_and_conv):
    """The resident prefix is exact and the document is computed on top of it, so everything up to
    the end of the system message is the target's own KV; the dialogue stays translated."""
    import torch

    runner, _, _ = runner_and_conv
    conv, history, hist_ids, prompt_ids, src_cache, true = _setup_segments(runner)
    a, b = runner.segment_span(conv, hist_ids, "system")
    H = len(hist_ids)
    _, cache, past, _, _, prefill_tokens = runner.build_target_cache(
        "recompute_system", hist_ids, prompt_ids, src_cache, conv, 1, history
    )
    translated = runner.tr.apply(src_cache, n_tokens=H)
    assert past == H + len(prompt_ids) and prefill_tokens == (b - a) + len(prompt_ids)
    for (k, v), (kt, vt), (tk, tv) in zip(_layers(cache), _layers(true), _layers(translated), strict=True):
        assert torch.allclose(k[:, :, :b], kt[:, :, :b], atol=1e-5), "document exact"
        assert torch.allclose(v[:, :, :b], vt[:, :, :b], atol=1e-5)
        assert torch.equal(k[:, :, b:H], tk[:, :, b:H]), "dialogue untouched"
        assert torch.equal(v[:, :, b:H], tv[:, :, b:H])


@needs_torch
def test_recompute_of_an_inner_segment_changes_only_that_segment(runner_and_conv):
    import torch

    runner, _, _ = runner_and_conv
    conv, history, hist_ids, prompt_ids, src_cache, _ = _setup_segments(runner)
    a, b = runner.segment_span(conv, hist_ids, "table")
    H, P = len(hist_ids), len(runner.shared_prefix_ids(conv))
    out = runner.build_target_cache("recompute_table", hist_ids, prompt_ids, src_cache, conv, 1, history)
    translated = runner.tr.apply(src_cache, n_tokens=H)
    for (k, _), (tk, _) in zip(_layers(out[1]), _layers(translated), strict=True):
        assert torch.equal(k[:, :, P:a], tk[:, :, P:a]), "before the segment: translated (after the prefix)"
        assert not torch.allclose(k[:, :, a:b], tk[:, :, a:b], atol=1e-5), "the segment: recomputed"
        assert torch.equal(k[:, :, b:H], tk[:, :, b:H]), "after the segment: translated, untouched"


@needs_torch
def test_run_turn_records_recompute_and_skips_an_unknown_segment(runner_and_conv):
    from kvroute.bench.base import no_scorer

    runner, _, _ = runner_and_conv
    runner.shared_prefix_resident = True
    conv = _conv_with_segments()
    history = [conv.user_turns[0], {"role": "assistant", "content": "revenue"}]
    conds = ["cold", "recompute_table", "recompute_dialogue", "recompute_footnotes"]
    recs = runner.run_turn(conv, 1, history, conds, no_scorer, seed=0, sha="abc", want=set(conds))
    by = {r.condition: r for r in recs}
    assert set(by) == {"cold", "recompute_table", "recompute_dialogue"}, "an unknown segment is skipped"
    hist_ids, prompt_ids = runner.split_prompt(conv, 1, history)
    a, b = runner.segment_span(conv, hist_ids, "table")
    r = by["recompute_table"]
    assert r.translator == runner.tr.name and r.translate_ms >= 0
    assert r.prefill_tokens == (b - a) + len(prompt_ids)
    assert r.kl_cold_vs_cond is not None and r.kl_cold_vs_cond >= 0


# --------------------------------------------- recompute_S, scattered: questions / answers / special


def test_runs_and_lcp():
    from kvroute.labels.run import _lcp, _runs

    assert _runs([3, 4, 5, 9]) == [(3, 6), (9, 10)] and _runs([]) == []
    assert _lcp([1, 2, 3], [1, 2, 4]) == 2 and _lcp([1, 2], [1, 2, 3]) == 2


@needs_torch
def test_question_and_answer_spans_are_exactly_their_text(runner_and_conv):
    runner, _, _ = runner_and_conv
    conv, history, hist_ids, _, _, _ = _setup_segments(runner)
    enc = runner.pair.tok.encode
    (q,) = runner.segment_spans(conv, hist_ids, history, "questions")
    (a,) = runner.segment_spans(conv, hist_ids, history, "answers")
    assert hist_ids[q[0] : q[1]] == enc("what rose?")[1:]
    assert hist_ids[a[0] : a[1]] == enc("revenue")[1:]
    assert q[1] <= a[0], "the question comes first, and the two never overlap"


@needs_torch
def test_special_spans_are_the_tokenizers_special_tokens(runner_and_conv):
    """The stub has no special tokens of its own; mark its role-tag brackets special instead."""
    runner, _, _ = runner_and_conv
    conv, history, hist_ids, _, _, _ = _setup_segments(runner)
    lt, gt = runner.pair.tok.encode("<")[1], runner.pair.tok.encode(">")[1]
    runner._special = {lt, gt}
    spans = runner.segment_spans(conv, hist_ids, history, "special")
    covered = {i for a, b in spans for i in range(a, b)}
    floor = len(runner.shared_prefix_ids(conv))
    assert covered == {i for i, t in enumerate(hist_ids) if t in (lt, gt) and i >= floor}
    with pytest.raises(RuntimeError, match="empty"):
        runner._special = set()
        runner._span_memo.clear()
        runner.segment_spans(conv, hist_ids, history, "special")


@needs_torch
def test_rebuilding_everything_after_the_prefix_reproduces_the_targets_own_cache(runner_and_conv):
    """Spans are rebuilt in order, each on top of the ones before, so two adjacent spans covering
    the whole history after the exact prefix must give exactly what the target computes itself."""
    import torch

    runner, _, _ = runner_and_conv
    conv, _, hist_ids, _, src_cache, true = _setup_segments(runner)
    P, H = len(runner.shared_prefix_ids(conv)), len(hist_ids)
    m = (P + H) // 2
    cache, _, _ = runner.rebuild_spans(src_cache, conv, hist_ids, [(P, m), (m, H)])
    for (k, v), (kt, vt) in zip(_layers(cache), _layers(true), strict=True):
        assert k.shape[2] == H
        assert torch.allclose(k, kt, atol=1e-5) and torch.allclose(v, vt, atol=1e-5)


@needs_torch
def test_a_scattered_rebuild_changes_only_its_spans(runner_and_conv):
    import torch

    runner, _, _ = runner_and_conv
    conv, history, hist_ids, _, src_cache, _ = _setup_segments(runner)
    P, H = len(runner.shared_prefix_ids(conv)), len(hist_ids)
    spans = runner.segment_spans(conv, hist_ids, history, "questions") + runner.segment_spans(
        conv, hist_ids, history, "answers"
    )
    cache, _, _ = runner.rebuild_spans(src_cache, conv, hist_ids, spans)
    translated = runner.tr.apply(src_cache, n_tokens=H)
    inside = {i for a, b in spans for i in range(a, b)}
    outside = [i for i in range(P, H) if i not in inside]
    for (k, _), (tk, _) in zip(_layers(cache), _layers(translated), strict=True):
        assert torch.equal(k[:, :, outside], tk[:, :, outside]), "outside the spans: translated, untouched"
        ins = sorted(inside)
        assert not torch.allclose(k[:, :, ins], tk[:, :, ins], atol=1e-5), "inside: recomputed"


@needs_torch
def test_run_turn_records_questions_and_answers(runner_and_conv):
    from kvroute.bench.base import no_scorer

    runner, _, _ = runner_and_conv
    runner.shared_prefix_resident = True
    conv = _conv_with_segments()
    history = [conv.user_turns[0], {"role": "assistant", "content": "revenue"}]
    conds = ["cold", "recompute_questions", "recompute_answers", "recompute_special"]
    recs = runner.run_turn(conv, 1, history, conds, no_scorer, seed=0, sha="abc", want=set(conds))
    by = {r.condition: r for r in recs}
    # the stub tokenizer has no special tokens, so recompute_special is empty here and skipped
    assert set(by) == {"cold", "recompute_questions", "recompute_answers"}
    hist_ids, prompt_ids = runner.split_prompt(conv, 1, history)
    for name in ("questions", "answers"):
        spans = runner.segment_spans(conv, hist_ids, history, name)
        rec = by[f"recompute_{name}"]
        assert rec.prefill_tokens == sum(b - a for a, b in spans) + len(prompt_ids)
        assert rec.segment == name and rec.kl_cold_vs_cond is not None


# ------------------------------------- recompute_S from human annotations: evidence / decoy / recent


def _conv_with_evidence():
    from kvroute.bench.base import Conversation

    shared = "answer briefly"
    doc = "revenue rose sharply this year\nTable:\n2009 | 7\n2010 | 9\nsee note four for the details"
    system = shared + "\n\nReport:\n" + doc
    ev = system.index("2010 | 9")
    return Conversation(
        conv_id="ev1",
        benchmark="stub",
        task_type="chat",
        system=system,
        user_turns=["what rose?", "by how much in 2010?"],
        meta={"shared_prefix": shared, "evidence": [[], [[ev, ev + len("2010 | 9")]]]},
    )


def _setup_evidence(runner):
    import torch

    runner.shared_prefix_resident = True
    conv = _conv_with_evidence()
    history = [conv.user_turns[0], {"role": "assistant", "content": "revenue"}]
    hist_ids, prompt_ids = runner.split_prompt(conv, 1, history)
    with torch.no_grad():
        src_cache = runner.pair.src(input_ids=torch.tensor([hist_ids]), use_cache=True).past_key_values
    return conv, history, hist_ids, prompt_ids, src_cache


def test_union_and_evidence_conditions_are_valid_recompute_conditions():
    from kvroute.schema import is_translating_condition

    for c in ("recompute_evidence", "recompute_decoy", "recompute_recent", "recompute_evidence_dialogue"):
        rec = _rec(condition=c, translator="ridge_k8", translate_ms=1.0)
        assert rec.condition_kind == "recompute" and is_translating_condition(c)
        assert rec.segment == c[len("recompute_") :]
    for bad in ("recompute_evidence_", "recompute__dialogue", "recompute_evidence_64"):
        with pytest.raises(ValueError):
            _rec(condition=bad, translator="ridge_k8", translate_ms=1.0)


@needs_torch
def test_evidence_spans_are_the_annotated_text(runner_and_conv):
    runner, _, _ = runner_and_conv
    conv, history, hist_ids, _, _ = _setup_evidence(runner)
    (ev,) = runner.segment_spans(conv, hist_ids, history, "evidence", turn_idx=1)
    assert hist_ids[ev[0] : ev[1]] == runner.pair.tok.encode("2010 | 9")[1:]


@needs_torch
def test_decoy_and_recent_match_evidence_in_size_and_decoy_avoids_it(runner_and_conv):
    runner, _, _ = runner_and_conv
    conv, history, hist_ids, _, _ = _setup_evidence(runner)
    size = lambda sp: sum(b - a for a, b in sp)  # noqa: E731
    ev = runner.segment_spans(conv, hist_ids, history, "evidence", turn_idx=1)
    decoy = runner.segment_spans(conv, hist_ids, history, "decoy", turn_idx=1)
    recent = runner.segment_spans(conv, hist_ids, history, "recent", turn_idx=1)
    assert size(ev) == size(decoy) == size(recent)
    doc_a, doc_b = runner.segment_span(conv, hist_ids, "system")
    evset = {i for a, b in ev for i in range(a, b)}
    for a, b in decoy:
        assert doc_a <= a < b <= doc_b, "decoys stay in the document"
        assert not evset & set(range(a, b)), "decoys never sit on the evidence"
    assert recent == [(len(hist_ids) - size(ev), len(hist_ids))]
    runner._span_memo.clear()
    assert runner.segment_spans(conv, hist_ids, history, "decoy", turn_idx=1) == decoy, "seeded"


@needs_torch
def test_union_is_the_merged_runs_of_its_parts(runner_and_conv):
    runner, _, _ = runner_and_conv
    conv, history, hist_ids, _, _ = _setup_evidence(runner)
    ev = runner.segment_spans(conv, hist_ids, history, "evidence", turn_idx=1)
    dlg = runner.segment_spans(conv, hist_ids, history, "dialogue", turn_idx=1)
    both = runner.segment_spans(conv, hist_ids, history, "evidence_dialogue", turn_idx=1)
    assert {i for a, b in both for i in range(a, b)} == {i for a, b in ev + dlg for i in range(a, b)}
    assert all(b0 < a1 for (_, b0), (a1, _) in itertools.pairwise(both)), "disjoint and sorted"


@needs_torch
def test_run_turn_records_evidence_and_skips_a_turn_without_any(runner_and_conv):
    from kvroute.bench.base import no_scorer

    runner, _, _ = runner_and_conv
    conv, history, hist_ids, prompt_ids, _ = _setup_evidence(runner)
    conds = ["cold", "recompute_evidence", "recompute_decoy", "recompute_recent"]
    recs = runner.run_turn(conv, 1, history, conds, no_scorer, seed=0, sha="abc", want=set(conds))
    by = {r.condition: r for r in recs}
    assert set(by) == set(conds)
    n = sum(b - a for a, b in runner.segment_spans(conv, hist_ids, history, "evidence", turn_idx=1))
    for c in conds[1:]:
        assert by[c].prefill_tokens == n + len(prompt_ids), f"{c}: same budget as evidence"
    conv.meta["evidence"] = [[], []]  # no annotation on this turn: all three are skipped
    runner._span_memo.clear()
    recs = runner.run_turn(conv, 1, history, conds, no_scorer, seed=0, sha="abc", want=set(conds))
    assert {r.condition for r in recs} == {"cold"}


# ------------------------------------- recompute_retrieved: BM25's choice of document tokens


@needs_torch
def test_retrieved_spans_fill_the_budget_from_bm25s_top_unit(runner_and_conv):
    from kvroute.predict.evidence import rank

    runner, _, _ = runner_and_conv
    conv, history, hist_ids, _, _ = _setup_evidence(runner)
    runner.retrieval_tokens = 3
    spans = runner.segment_spans(conv, hist_ids, history, "retrieved", turn_idx=1)
    covered = [i for a, b in spans for i in range(a, b)]
    doc_a, doc_b = runner.segment_span(conv, hist_ids, "system")
    assert len(covered) == 3 and all(doc_a <= i < doc_b for i in covered)
    c0, c1 = rank(conv, 1, last_answer="revenue")[0]  # the history's previous answer is "revenue"
    top = range(runner.system_char_pos(conv, hist_ids, c0), runner.system_char_pos(conv, hist_ids, c1))
    assert all(i in top for i in covered), "a 3-token budget is filled from the best-ranked unit"


@needs_torch
def test_run_turn_records_retrieved_at_hybrids_budget(runner_and_conv):
    from kvroute.bench.base import no_scorer

    runner, _, _ = runner_and_conv
    conv, history, _, prompt_ids, _ = _setup_evidence(runner)
    runner.retrieval_tokens = 4
    conds = ["cold", "recompute_retrieved", "hybrid_4"]
    recs = runner.run_turn(conv, 1, history, conds, no_scorer, seed=0, sha="abc", want=set(conds))
    by = {r.condition: r for r in recs}
    assert by["recompute_retrieved"].prefill_tokens == by["hybrid_4"].prefill_tokens == 4 + len(prompt_ids)


# --------------------------------- recompute_predicted: the learned evidence ranker's choice


class _LastUnitModel:
    """A stand-in EvidenceModel that ranks the document's last unit first."""

    def rank(self, conv, t, last_answer=None):
        from kvroute.predict.evidence import units

        return list(reversed(units(conv)))


@needs_torch
def test_predicted_spans_fill_the_budget_from_the_models_top_unit(runner_and_conv):
    from kvroute.predict.evidence import units

    runner, _, _ = runner_and_conv
    conv, history, hist_ids, _, _ = _setup_evidence(runner)
    runner.retrieval_tokens = 3
    runner.evidence_model = _LastUnitModel()
    spans = runner.segment_spans(conv, hist_ids, history, "predicted", turn_idx=1)
    covered = [i for a, b in spans for i in range(a, b)]
    c0, c1 = units(conv)[-1]
    top = range(runner.system_char_pos(conv, hist_ids, c0), runner.system_char_pos(conv, hist_ids, c1))
    assert len(covered) == 3 and all(i in top for i in covered)
    runner.evidence_model = None
    runner._span_memo.clear()
    with pytest.raises(RuntimeError, match="evidence_model"):
        runner.segment_spans(conv, hist_ids, history, "predicted", turn_idx=1)


# ------------------------------- the single-pass rebuild agrees with rebuilding span by span


@needs_torch
@pytest.mark.parametrize(
    "cond", ["recompute_evidence", "recompute_evidence_dialogue", "recompute_questions", "recompute_attn"]
)
def test_single_pass_rebuild_matches_span_by_span(runner_and_conv, cond):
    import torch

    runner, _, _ = runner_and_conv
    conv, history, hist_ids, prompt_ids, src_cache = _setup_evidence(runner)
    runner.attn_ranker = _ReversedRanker()
    spans = runner.segment_spans(conv, hist_ids, history, cond[len("recompute_") :], 1, src_cache)
    assert len(spans) >= 1
    got = {}
    for single in (False, True):
        runner.single_pass_rebuild = single
        logits, cache, past, _, _, n_prefill = runner.build_target_cache(
            cond, hist_ids, prompt_ids, src_cache, conv, 1, history
        )
        got[single] = (logits, cache, past, n_prefill)
    runner.single_pass_rebuild = False
    (l0, c0, p0, n0), (l1, c1, p1, n1) = got[False], got[True]
    assert (p0, n0) == (p1, n1)
    assert c1.get_seq_length() == c0.get_seq_length() == len(hist_ids) + len(prompt_ids)
    assert torch.allclose(l0, l1, atol=1e-4), (l0 - l1).abs().max()
    from kvtransfer.hf import cache_layer, cache_num_layers

    for li in range(cache_num_layers(c0)):
        for a, b in zip(cache_layer(c0, li), cache_layer(c1, li), strict=True):
            assert torch.allclose(a.float(), b.float(), atol=1e-4), (li, (a - b).abs().max())


@needs_torch
def test_single_pass_rebuild_of_everything_is_cold(runner_and_conv):
    """Rebuilding every position after the resident prefix in one pass reproduces cold."""
    import torch

    runner, _, _ = runner_and_conv
    conv, _, hist_ids, prompt_ids, src_cache = _setup_evidence(runner)
    floor = len(runner.shared_prefix_ids(conv)) or 1
    logits, *_ = runner.rebuild_one_pass(src_cache, conv, hist_ids, [(floor, len(hist_ids))], prompt_ids)
    cold, _, _ = runner._prefill(runner.pair.tgt, hist_ids + prompt_ids)
    assert torch.allclose(logits, cold, atol=1e-4)


# ------------------------------- recompute_attn: the 3B probe's attention, ranked by the attn ranker


class _ReversedRanker:
    """A stand-in AttnRanker that ranks the document's units in reverse order; it records what
    it was given."""

    def __init__(self):
        self.calls = []

    def rank(self, conv, t, last_answer, masses):
        from kvroute.predict.evidence import units

        self.calls.append((t, last_answer, masses.shape))
        return list(reversed(units(conv)))


class _MassRanker:
    """A stand-in AttnRanker that ranks units by their total attention mass."""

    def rank(self, conv, t, last_answer, masses):
        from kvroute.predict.evidence import units

        us, tot = units(conv), masses.sum((1, 2))
        return [us[i] for i in sorted(range(len(us)), key=lambda i: (-tot[i], i))]


@needs_torch
def test_attn_spans_fill_the_budget_from_the_rankers_top_unit(runner_and_conv):
    from kvroute.predict.evidence import units

    runner, _, _ = runner_and_conv
    conv, history, hist_ids, _, src_cache = _setup_evidence(runner)
    runner.retrieval_tokens = 3
    runner.attn_ranker = ranker = _ReversedRanker()
    spans = runner.segment_spans(conv, hist_ids, history, "attn", turn_idx=1, src_cache=src_cache)
    covered = [i for a, b in spans for i in range(a, b)]
    doc_a, doc_b = runner.segment_span(conv, hist_ids, "system")
    c0, c1 = units(conv)[-1]
    top = range(runner.system_char_pos(conv, hist_ids, c0), runner.system_char_pos(conv, hist_ids, c1))
    assert len(covered) == 3 and all(doc_a <= i < doc_b and i in top for i in covered)
    # the 3B's own previous answer, and masses of [units, src layers, src query heads]
    cfg = runner.pair.src.config
    assert ranker.calls == [
        (1, "revenue", (len(units(conv)), cfg.num_hidden_layers, cfg.num_attention_heads))
    ]
    # the source cache handed in is left as it was: the probe ran on a copy
    assert src_cache.get_seq_length() == len(hist_ids)


@needs_torch
def test_attn_needs_a_ranker_and_a_source_cache(runner_and_conv):
    runner, _, _ = runner_and_conv
    conv, history, hist_ids, _, src_cache = _setup_evidence(runner)
    runner.attn_ranker = None
    with pytest.raises(RuntimeError, match="attn_ranker"):
        runner.segment_spans(conv, hist_ids, history, "attn", turn_idx=1, src_cache=src_cache)
    runner._span_memo.clear()
    runner.attn_ranker = _ReversedRanker()
    with pytest.raises(RuntimeError, match="source cache"):
        runner.segment_spans(conv, hist_ids, history, "attn", turn_idx=1, src_cache=None)


@needs_torch
def test_attn_reads_no_annotation_or_gold(runner_and_conv):
    runner, _, _ = runner_and_conv
    conv, history, hist_ids, _, src_cache = _setup_evidence(runner)
    runner.retrieval_tokens = 5
    runner.attn_ranker = _MassRanker()
    before = runner.attn_spans(conv, hist_ids, history, 1, src_cache)
    conv.meta["evidence"] = [[], [[0, 3]]]
    conv.reference = ["something", "else entirely"]
    after = runner.attn_spans(conv, hist_ids, history, 1, src_cache)
    assert before == after and sum(b - a for a, b in before) == 5


@needs_torch
def test_selector_time_is_added_to_ttft_only_with_the_flag(runner_and_conv, monkeypatch):
    from kvroute.bench.base import no_scorer

    runner, _, _ = runner_and_conv
    conv, history, _, _, _ = _setup_evidence(runner)
    now = [0.0]

    def clock():  # 5 ms per reading
        now[0] += 0.005
        return now[0]

    monkeypatch.setattr(runner, "_sync_clock", clock)
    conds = ["cold", "recompute_tail"]
    got = {}
    for flag in (False, True):
        runner.include_selector_time = flag
        _reset_selection(runner)
        recs = runner.run_turn(conv, 1, history, conds, no_scorer, seed=0, sha="abc", want=set(conds))
        got[flag] = {r.condition: r for r in recs}
    for k in ("selector_ms", "selection_total_ms"):
        assert k not in got[False]["recompute_tail"].features
        assert k not in got[True]["cold"].features
    # `tail` runs no model or ranker: nothing is charged to TTFT, but the whole computation
    # (boundaries, two clock readings = 5 ms) is kept for the record
    feats = got[True]["recompute_tail"].features
    assert feats["selector_ms"] == 0.0 and feats["selection_total_ms"] == pytest.approx(5.0)
    # quality is untouched by the flag
    for c in conds:
        assert got[True][c].output == got[False][c].output
        assert got[True][c].kl_cold_vs_cond == got[False][c].kl_cold_vs_cond


@needs_torch
def test_the_pinned_date_reaches_every_rendering(runner_and_conv):
    from kvroute.labels.run import LabelRunner

    class Recording(StubTokenizer):
        def __init__(self):
            self.kws = []

        def apply_chat_template(self, messages, add_generation_prompt=False, tokenize=True, **kw):
            self.kws.append(kw)
            return super().apply_chat_template(messages, add_generation_prompt, tokenize, **kw)

    runner, _, _ = runner_and_conv
    conv = _conv_with_evidence()
    history = [conv.user_turns[0], {"role": "assistant", "content": "revenue"}]
    for date, want in (("26 Jul 2024", {"date_string": "26 Jul 2024"}), (None, {})):
        runner.pair.tok = tok = Recording()
        LabelRunner(runner.pair, None, date_string=date).split_prompt(conv, 1, history)
        assert tok.kws and all(kw == want for kw in tok.kws)


def _reset_selection(runner):
    runner.__dict__.pop("_span_memo", None)  # created on first use
    runner._selection_total_ms.clear()
    runner._selector_core_ms.clear()


class _Clock:
    """A stub clock that moves only when a stand-in selector says so."""

    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now

    def spend(self, ms):
        self.now += ms / 1e3


class _FrozenTime:
    """`time` for run.py with a clock that never moves: every measured wall time is 0."""

    @staticmethod
    def perf_counter():
        return 0.0


@needs_torch
def test_selector_ms_is_the_rankers_own_compute_added_once_to_ttft(runner_and_conv, monkeypatch):
    import kvroute.labels.run as run_mod
    import kvroute.predict.evidence as evidence
    from kvroute.bench.base import no_scorer

    runner, _, _ = runner_and_conv
    conv, history, _, _, _ = _setup_evidence(runner)
    clock = _Clock()
    monkeypatch.setattr(runner, "_sync_clock", clock)
    monkeypatch.setattr(run_mod, "time", _FrozenTime)

    class Timed(_LastUnitModel):
        def rank(self, conv, t, last_answer=None):
            clock.spend(7.0)
            return super().rank(conv, t, last_answer)

    bm25 = evidence.rank

    def timed_bm25(*a, **kw):
        clock.spend(3.0)
        return bm25(*a, **kw)

    monkeypatch.setattr(evidence, "rank", timed_bm25)
    runner.evidence_model = Timed()
    runner.include_selector_time = True
    _reset_selection(runner)
    conds = ["cold", "recompute_predicted", "recompute_predicted_tail", "recompute_retrieved_predicted"]
    recs = {
        r.condition: r
        for r in runner.run_turn(conv, 1, history, conds, no_scorer, seed=0, sha="abc", want=set(conds))
    }
    assert set(recs) == set(conds)
    # every other wall time is 0 under the frozen clock, so TTFT is exactly the selector's time
    assert recs["cold"].ttft_ms == 0.0
    assert recs["recompute_predicted"].features["selector_ms"] == pytest.approx(7.0)
    assert recs["recompute_predicted"].ttft_ms == pytest.approx(7.0)
    # a union sums its parts' own compute, even a part memoised by an earlier condition
    assert recs["recompute_predicted_tail"].features["selector_ms"] == pytest.approx(7.0)
    assert recs["recompute_predicted_tail"].ttft_ms == pytest.approx(7.0)
    assert recs["recompute_retrieved_predicted"].features["selector_ms"] == pytest.approx(10.0)
    assert recs["recompute_retrieved_predicted"].ttft_ms == pytest.approx(10.0)
    # the whole first computation, kept for the record and never added to TTFT
    assert recs["recompute_predicted"].features["selection_total_ms"] == pytest.approx(7.0)


@needs_torch
def test_attn_selector_ms_times_the_probe_and_the_ranker(runner_and_conv, monkeypatch):
    import kvroute.labels.run as run_mod
    import kvroute.predict.attn_rows as attn_rows
    from kvroute.bench.base import no_scorer

    runner, _, _ = runner_and_conv
    conv, history, _, _, _ = _setup_evidence(runner)
    clock = _Clock()
    monkeypatch.setattr(runner, "_sync_clock", clock)
    monkeypatch.setattr(run_mod, "time", _FrozenTime)
    masses = attn_rows.question_unit_masses

    def timed_masses(*a, **kw):
        clock.spend(2.0)
        return masses(*a, **kw)

    monkeypatch.setattr(attn_rows, "question_unit_masses", timed_masses)
    copy = runner._prefix_copy_src

    def timed_copy(*a, **kw):  # the cache copy is not the selector's compute
        clock.spend(100.0)
        return copy(*a, **kw)

    monkeypatch.setattr(runner, "_prefix_copy_src", timed_copy)

    class Timed(_ReversedRanker):
        def rank(self, conv, t, last_answer, masses):
            clock.spend(5.0)
            return super().rank(conv, t, last_answer, masses)

    runner.attn_ranker = Timed()
    runner.include_selector_time = True
    _reset_selection(runner)
    conds = ["cold", "recompute_attn"]
    recs = {
        r.condition: r
        for r in runner.run_turn(conv, 1, history, conds, no_scorer, seed=0, sha="abc", want=set(conds))
    }
    assert recs["recompute_attn"].features["selector_ms"] == pytest.approx(7.0)
    assert recs["recompute_attn"].ttft_ms == pytest.approx(7.0)
    assert recs["recompute_attn"].features["selection_total_ms"] == pytest.approx(107.0)


# ------------------------------- robustness: a bad attn turn is a skip; a mismatched ranker fails fast


@needs_torch
@pytest.mark.parametrize("exc", [ValueError, KeyError, IndexError])
def test_an_attn_ranker_failure_is_a_skip_not_an_abort(runner_and_conv, exc):
    from kvroute.bench.base import no_scorer

    runner, _, _ = runner_and_conv
    conv, history, _, _, _ = _setup_evidence(runner)

    class Broken:
        def rank(self, conv, t, last_answer, masses):
            raise exc("masses of the wrong shape")

    runner.attn_ranker = Broken()
    conds = ["cold", "recompute_tail", "recompute_attn"]
    recs = runner.run_turn(conv, 1, history, conds, no_scorer, seed=0, sha="abc", want=set(conds))
    assert {r.condition for r in recs} == {"cold", "recompute_tail"}


@needs_torch
def test_attn_selector_errors_name_the_turn(runner_and_conv):
    runner, _, _ = runner_and_conv
    conv, history, hist_ids, _, src_cache = _setup_evidence(runner)

    class Broken:
        def rank(self, conv, t, last_answer, masses):
            raise KeyError("no attn ranker for benchmark 'stub'")

    runner.attn_ranker = Broken()
    with pytest.raises(RuntimeError, match=r"ev1 turn 1: attn selector: .*stub"):
        runner.attn_spans(conv, hist_ids, history, 1, src_cache)


class _WidthRanker:
    def __init__(self, widths):
        self.models = dict.fromkeys(widths)
        self._w = widths

    def n_features(self, bench):
        return self._w[bench]


@needs_torch
def test_check_attn_ranker_accepts_a_matching_ranker():
    from kvroute.labels.run import check_attn_ranker

    check_attn_ranker(_WidthRanker({"coqa": 28 * 24, "quac": 28 * 24}), ["coqa", "quac"], 28, 24)


@needs_torch
def test_check_attn_ranker_refuses_a_missing_benchmark():
    from kvroute.labels.run import check_attn_ranker

    with pytest.raises(SystemExit, match="quac"):
        check_attn_ranker(_WidthRanker({"coqa": 28 * 24}), ["coqa", "quac"], 28, 24)


@needs_torch
def test_check_attn_ranker_refuses_a_ranker_fitted_on_another_model():
    from kvroute.labels.run import check_attn_ranker

    # fitted on the 3B (28 x 24), run with the 8B (32 x 32) as the source, as in a *_down pair
    with pytest.raises(SystemExit, match=r"672.*1024"):
        check_attn_ranker(_WidthRanker({"coqa": 28 * 24}), ["coqa"], 32, 32)


# ------------------------- recompute_split<P>: special tokens, then recency, then the ranker (#8)


def test_split_conditions_are_valid_and_say_when_they_need_the_ranker():
    from kvroute.labels.run import needs_evidence_model
    from kvroute.schema import is_translating_condition

    for c in ("recompute_split0", "recompute_split25", "recompute_split100", "recompute_split25_dialogue"):
        rec = _rec(condition=c, translator="ridge_k8", translate_ms=1.0)
        assert rec.condition_kind == "recompute" and is_translating_condition(c)
        assert rec.segment == c[len("recompute_") :]
    for bad in ("recompute_25", "recompute_split_25", "recompute_split25_"):
        with pytest.raises(ValueError):
            _rec(condition=bad, translator="ridge_k8", translate_ms=1.0)
    assert needs_evidence_model("recompute_predicted") and needs_evidence_model("recompute_split0")
    assert needs_evidence_model("recompute_split99_dialogue")
    assert not needs_evidence_model("recompute_split100"), "all recency after the special tokens"
    assert not any(needs_evidence_model(c) for c in ("cold", "recompute_tail", "recompute_rare", "hybrid_64"))


def _split_setup(runner, extra):
    conv, history, hist_ids, prompt_ids, _ = _setup_evidence(runner)
    floor = len(runner.shared_prefix_ids(conv)) or 1
    special = [i for i in range(floor, len(hist_ids)) if hist_ids[i] in runner._special_ids()]
    runner.retrieval_tokens = len(special) + extra
    runner.evidence_model = _LastUnitModel()
    return conv, history, hist_ids, prompt_ids, floor, special


@needs_torch
def test_split_selector_ms_times_the_ranker(runner_and_conv, monkeypatch):
    runner, _, _ = runner_and_conv
    conv, history, hist_ids, _, _, _ = _split_setup(runner, extra=4)
    runner.include_selector_time = True
    clock = iter([0.0, 0.1, 0.103, 0.2])  # total start, ranker start, ranker end, total end (s)
    monkeypatch.setattr(runner, "_sync_clock", lambda: next(clock))
    runner.segment_spans(conv, hist_ids, history, "split10", turn_idx=1)
    key = (conv.conv_id, len(hist_ids), 1, "split10", runner.shared_prefix_resident)
    assert runner._selector_core_ms[key] == pytest.approx(3.0)
    assert runner._selection_total_ms[key] == pytest.approx(200.0)
    runner.evidence_model = None


@needs_torch
def test_split_spends_the_budget_specials_then_recency_then_the_rankers_top_unit(runner_and_conv):
    from kvroute.predict.evidence import units

    runner, _, _ = runner_and_conv
    conv, history, hist_ids, _, floor, special = _split_setup(runner, extra=6)
    budget = runner.retrieval_tokens
    spans = runner.segment_spans(conv, hist_ids, history, "split10", turn_idx=1)
    got = {i for a, b in spans for i in range(a, b)}
    assert len(got) == budget and min(got) >= floor, "exactly the budget, never the resident prefix"
    assert set(special) <= got, "every special token first"
    n_recent = -(-10 * budget // 100)  # ceil
    newest = [i for i in range(len(hist_ids) - 1, floor - 1, -1) if i not in special]
    assert set(newest[:n_recent]) <= got, "then the recency share"
    c0, c1 = units(conv)[-1]  # _LastUnitModel ranks the document's last unit first
    top = range(runner.system_char_pos(conv, hist_ids, c0), runner.system_char_pos(conv, hist_ids, c1))
    rest = got - set(special) - set(newest[:n_recent])
    assert rest and all(i in top for i in rest), "the rest from the ranker's best unit"
    runner.evidence_model = None


@needs_torch
def test_split0_is_specials_plus_ranker_and_split100_needs_no_ranker(runner_and_conv):
    runner, _, _ = runner_and_conv
    conv, history, hist_ids, _, floor, special = _split_setup(runner, extra=3)
    s0 = {
        i for a, b in runner.segment_spans(conv, hist_ids, history, "split0", turn_idx=1) for i in range(a, b)
    }
    order = list(dict.fromkeys(runner._ranked_doc_positions(conv, hist_ids, history, 1, learned=True)))
    assert s0 == set(special) | set([i for i in order if i not in special][:3])
    runner.evidence_model = None  # split100 must not touch the ranker
    s100 = {
        i
        for a, b in runner.segment_spans(conv, hist_ids, history, "split100", turn_idx=1)
        for i in range(a, b)
    }
    newest = [i for i in range(len(hist_ids) - 1, floor - 1, -1) if i not in special]
    assert s100 == set(special) | set(newest[:3])
    with pytest.raises(RuntimeError, match="evidence_model"):
        runner.segment_spans(conv, hist_ids, history, "split50", turn_idx=1)


@needs_torch
def test_run_turn_records_split_at_the_selectors_budget(runner_and_conv):
    from kvroute.bench.base import no_scorer

    runner, _, _ = runner_and_conv
    conv, history, _, prompt_ids, _, _ = _split_setup(runner, extra=4)
    conds = ["cold", "recompute_tail", "recompute_split0", "recompute_split50"]
    recs = runner.run_turn(conv, 1, history, conds, no_scorer, seed=0, sha="abc", want=set(conds))
    by = {r.condition: r for r in recs}
    assert set(by) == set(conds)
    n = runner.retrieval_tokens + len(prompt_ids)
    assert by["recompute_tail"].prefill_tokens == by["recompute_split0"].prefill_tokens == n
    assert by["recompute_split50"].prefill_tokens == n
    runner.evidence_model = None


@needs_torch
def test_split_rebuilds_the_same_in_one_pass(runner_and_conv):
    import torch

    runner, _, _ = runner_and_conv
    conv, history, hist_ids, prompt_ids, _, _ = _split_setup(runner, extra=4)
    _, _, _, _, src_cache = _setup_evidence(runner)
    got = {}
    for single in (False, True):
        runner.single_pass_rebuild = single
        logits, _cache, past, _, _, n = runner.build_target_cache(
            "recompute_split25", hist_ids, prompt_ids, src_cache, conv, 1, history
        )
        got[single] = (logits, past, n)
    runner.single_pass_rebuild = False
    runner.evidence_model = None
    (l0, p0, n0), (l1, p1, n1) = got[False], got[True]
    assert (p0, n0) == (p1, n1)
    assert torch.allclose(l0, l1, atol=1e-4), (l0 - l1).abs().max()


# ------------------------------ recompute_xenc and "small and precise" (recompute_precise<ranker>)


class _XencStub:
    """A stand-in XencRanker: ranks the document's units in reverse; records calls."""

    def __init__(self):
        self.prepared, self.calls, self.models = [], [], {"stub": object()}

    def prepare(self, conv):
        self.prepared.append(conv.conv_id)

    def rank(self, conv, t, last_answer):
        from kvroute.predict.evidence import units

        self.calls.append((t, last_answer))
        return list(reversed(units(conv)))


def test_new_selector_conditions_are_valid_and_say_what_they_need():
    from kvroute.labels.run import needs_evidence_model, needs_xenc_ranker
    from kvroute.schema import is_translating_condition

    for c in ("recompute_xenc", "recompute_precisexenc", "recompute_precisetrees"):
        assert is_translating_condition(c)
    assert needs_xenc_ranker("recompute_xenc") and needs_xenc_ranker("recompute_precisexenc")
    assert not needs_xenc_ranker("recompute_precisetrees") and not needs_xenc_ranker("recompute_tail")
    assert needs_evidence_model("recompute_precisetrees") and not needs_evidence_model(
        "recompute_precisexenc"
    )


@needs_torch
def test_xenc_spans_fill_the_budget_from_the_rankers_top_unit_with_the_own_answer(runner_and_conv):
    from kvroute.predict.evidence import units

    runner, _, _ = runner_and_conv
    conv, history, hist_ids, _, _ = _setup_evidence(runner)
    runner.retrieval_tokens = 3
    runner.xenc_ranker = stub = _XencStub()
    spans = runner.segment_spans(conv, hist_ids, history, "xenc", turn_idx=1)
    covered = [i for a, b in spans for i in range(a, b)]
    c0, c1 = units(conv)[-1]
    top = range(runner.system_char_pos(conv, hist_ids, c0), runner.system_char_pos(conv, hist_ids, c1))
    assert len(covered) == 3 and all(i in top for i in covered)
    assert stub.calls == [(1, "revenue")], "the history's own previous answer, never gold"
    assert stub.prepared == [conv.conv_id]
    runner.xenc_ranker = None


@needs_torch
def test_xenc_needs_a_ranker(runner_and_conv):
    runner, _, _ = runner_and_conv
    conv, history, hist_ids, _, _ = _setup_evidence(runner)
    runner.xenc_ranker = None
    with pytest.raises(RuntimeError, match="xenc_ranker"):
        runner.segment_spans(conv, hist_ids, history, "xenc", turn_idx=1)


@needs_torch
@pytest.mark.parametrize("name", ["precisexenc", "precisetrees"])
def test_precise_is_specials_plus_recent_plus_the_top_units(runner_and_conv, name):
    from kvroute.predict.evidence import units

    runner, _, _ = runner_and_conv
    conv, history, hist_ids, _, _ = _setup_evidence(runner)
    runner.xenc_ranker = _XencStub()
    runner.evidence_model = _LastUnitModel()
    runner.precise_top_units, runner.precise_recent_tokens = 1, 3
    runner.selector_fraction = None
    floor = len(runner.shared_prefix_ids(conv)) or 1
    H = len(hist_ids)
    got = {i for a, b in runner.segment_spans(conv, hist_ids, history, name, turn_idx=1) for i in range(a, b)}
    special = {i for i in range(floor, H) if hist_ids[i] in runner._special_ids()}
    recent = set(range(H - 3, H))
    c0, c1 = units(conv)[-1]  # both stand-ins rank the last unit first
    doc_a, doc_b = runner.segment_span(conv, hist_ids, "system")
    top = {
        i
        for i in range(runner.system_char_pos(conv, hist_ids, c0), runner.system_char_pos(conv, hist_ids, c1))
        if max(doc_a, floor) <= i < doc_b
    }
    assert got == special | recent | top
    assert top - (special | recent), "the top-unit part must add positions of its own"
    assert min(got) >= floor
    runner.xenc_ranker = runner.evidence_model = None


@needs_torch
def test_precise_ignores_the_percentage_budget(runner_and_conv):
    runner, _, _ = runner_and_conv
    conv, history, hist_ids, _, _ = _setup_evidence(runner)
    runner.evidence_model = _LastUnitModel()
    runner.precise_top_units, runner.precise_recent_tokens = 1, 3
    runner.selector_fraction = None
    a = runner.segment_spans(conv, hist_ids, history, "precisetrees", turn_idx=1)
    runner._span_memo.clear()
    runner.selector_fraction = 0.9
    b = runner.segment_spans(conv, hist_ids, history, "precisetrees", turn_idx=1)
    assert a == b
    runner.selector_fraction = None
    runner.evidence_model = None


@needs_torch
def test_xenc_selector_ms_times_the_ranking_not_the_unit_embedding(runner_and_conv, monkeypatch):
    runner, _, _ = runner_and_conv
    conv, history, hist_ids, _, _ = _setup_evidence(runner)
    runner.retrieval_tokens = 3
    runner.include_selector_time = True
    stub = _XencStub()
    clock = iter([0.0, 0.1, 0.105, 0.3])  # total start, ranking start, ranking end, total end (s)
    monkeypatch.setattr(runner, "_sync_clock", lambda: next(clock))
    runner.xenc_ranker = stub
    runner.segment_spans(conv, hist_ids, history, "xenc", turn_idx=1)
    key = (conv.conv_id, len(hist_ids), 1, "xenc", runner.shared_prefix_resident)
    assert runner._selector_core_ms[key] == pytest.approx(5.0)
    assert runner._selection_total_ms[key] == pytest.approx(300.0)
    runner.xenc_ranker = None


@needs_torch
@pytest.mark.parametrize("sel", ["precisetrees", "predicted"])
def test_a_trees_ranker_error_names_the_turn(runner_and_conv, sel):
    runner, _, _ = runner_and_conv
    conv, history, hist_ids, _, _ = _setup_evidence(runner)

    class Broken:
        def rank(self, conv, t, last_answer):
            raise KeyError("no trees for benchmark 'stub'")

    runner.evidence_model = Broken()
    with pytest.raises(RuntimeError, match=r"ev1 turn 1: .*selector: .*stub"):
        runner.segment_spans(conv, hist_ids, history, sel, turn_idx=1)
    runner.evidence_model = None


@needs_torch
@pytest.mark.parametrize("exc", [ValueError, KeyError, IndexError])
def test_a_trees_ranker_failure_is_a_skip_not_an_abort(runner_and_conv, exc):
    from kvroute.bench.base import no_scorer

    runner, _, _ = runner_and_conv
    conv, history, _, _, _ = _setup_evidence(runner)

    class Broken:
        def rank(self, conv, t, last_answer):
            raise exc("unseen benchmark")

    runner.evidence_model = Broken()
    conds = ["cold", "recompute_tail", "recompute_precisetrees"]
    recs = runner.run_turn(conv, 1, history, conds, no_scorer, seed=0, sha="abc", want=set(conds))
    assert {r.condition for r in recs} == {"cold", "recompute_tail"}
    runner.evidence_model = None


@needs_torch
def test_precisexenc_selector_ms_times_only_the_ranking(runner_and_conv, monkeypatch):
    runner, _, _ = runner_and_conv
    conv, history, hist_ids, _, _ = _setup_evidence(runner)
    runner.precise_top_units, runner.precise_recent_tokens = 1, 3
    runner.include_selector_time = True
    clock = iter([0.0, 0.1, 0.105, 0.3])
    monkeypatch.setattr(runner, "_sync_clock", lambda: next(clock))
    runner.xenc_ranker = _XencStub()
    runner.segment_spans(conv, hist_ids, history, "precisexenc", turn_idx=1)
    key = (conv.conv_id, len(hist_ids), 1, "precisexenc", runner.shared_prefix_resident)
    assert runner._selector_core_ms[key] == pytest.approx(5.0)
    assert runner._selection_total_ms[key] == pytest.approx(300.0)
    runner.xenc_ranker = None


@needs_torch
def test_an_xenc_ranker_failure_is_a_skip_not_an_abort(runner_and_conv):
    runner, _, _ = runner_and_conv
    conv, history, hist_ids, _, _ = _setup_evidence(runner)

    class Broken(_XencStub):
        def rank(self, conv, t, last_answer):
            raise KeyError("no xenc ranker for benchmark 'stub'")

    runner.xenc_ranker = Broken()
    with pytest.raises(RuntimeError, match="xenc selector"):
        runner.segment_spans(conv, hist_ids, history, "xenc", turn_idx=1)
    runner.xenc_ranker = None


def test_check_xenc_ranker_refuses_a_missing_benchmark():
    from kvroute.labels.run import check_xenc_ranker

    class R:
        models = {"coqa": object()}  # noqa: RUF012

    check_xenc_ranker(R(), ["coqa"])
    with pytest.raises(SystemExit, match="quac"):
        check_xenc_ranker(R(), ["coqa", "quac"])


def test_warm_xenc_ranker_turns_a_model_that_cannot_load_into_a_startup_exit():
    """A missing or broken model stops the shard before labelling, not on its first xenc turn."""
    from kvroute.labels.run import warm_xenc_ranker

    class Ok:
        warmed = 0

        def warm(self):
            self.warmed += 1

    class Broken:
        def warm(self):
            raise OSError("/workspace/models/xenc/dense is not a model folder")

    ok = Ok()
    warm_xenc_ranker(ok, "x.pkl")
    assert ok.warmed == 1
    with pytest.raises(SystemExit, match=r"cannot load.*dense is not a model folder"):
        warm_xenc_ranker(Broken(), "x.pkl")


@needs_torch
@pytest.mark.parametrize("cond", ["recompute_xenc", "recompute_precisexenc"])
def test_xenc_selector_ms_is_the_rankers_time_and_is_in_ttft(runner_and_conv, monkeypatch, cond):
    """Ported from evidence-recompute (503a518) onto our XencRanker: with timing.include_selector,
    the ranker's own time is features.selector_ms and is added once to TTFT; prepare (the unit
    embeddings, once per conversation) is outside it."""
    import kvroute.labels.run as run_mod
    from kvroute.bench.base import no_scorer

    runner, _, _ = runner_and_conv
    conv, history, _, _, _ = _setup_evidence(runner)
    clock = _Clock()
    monkeypatch.setattr(runner, "_sync_clock", clock)
    monkeypatch.setattr(run_mod, "time", _FrozenTime)

    class Timed(_XencStub):
        def prepare(self, conv):
            clock.spend(50.0)  # not charged: once per conversation, before the timed ranking
            super().prepare(conv)

        def rank(self, conv, t, last_answer):
            clock.spend(9.0)
            return super().rank(conv, t, last_answer)

    runner.xenc_ranker = Timed()
    runner.include_selector_time = True
    _reset_selection(runner)
    conds = ["cold", cond]
    recs = {
        r.condition: r
        for r in runner.run_turn(conv, 1, history, conds, no_scorer, seed=0, sha="abc", want=set(conds))
    }
    assert recs[cond].features["selector_ms"] == pytest.approx(9.0)
    assert recs[cond].ttft_ms == pytest.approx(9.0)
    runner.include_selector_time = False
    runner.xenc_ranker = None
