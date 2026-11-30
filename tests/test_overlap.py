"""translate.overlap: first-token top-k agreement with cold, on tiny models."""

from __future__ import annotations

import pytest
from conftest import StubTokenizer, needs_torch, tiny_llama


def _runner(calib_texts):
    import torch

    from kvroute.labels.run import LabelRunner
    from kvroute.translate.ridge import _AdHocPair, fit

    pair = _AdHocPair(
        tiny_llama(hidden=32, heads=4, kv_heads=2, layers=2, head_dim=8, seed=0),
        tiny_llama(hidden=64, heads=4, kv_heads=2, layers=3, head_dim=16, seed=1),
        StubTokenizer(),
        StubTokenizer(),
    )
    pair.src_slug, pair.tgt_slug = "llama-3.2-3b", "llama-3.1-8b"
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
    return LabelRunner(pair, tr)


def _conv():
    from kvroute.bench.base import Conversation

    return Conversation(
        conv_id="o1",
        benchmark="stub",
        task_type="chat",
        system="answer with one number",
        user_turns=["what was revenue in the first year of the report?", "and the change?", "as a percent?"],
        reference=["seven hundred", "twelve", "two"],
    )


@needs_torch
def test_compare_is_exact_on_identical_logits_and_counts_overlap():
    import torch

    from kvroute.translate.overlap import compare

    a = torch.arange(100.0)
    assert compare(a, a, 10) == {"overlap": 10, "top1": True, "kl": 0.0}
    # reverse the order: the top 10 of one are the bottom 10 of the other
    r = compare(a, a.flip(0), 10)
    assert r["overlap"] == 0 and not r["top1"] and r["kl"] > 0


def test_gold_history_uses_references_and_stops_at_a_missing_one():
    from kvroute.bench.base import Conversation
    from kvroute.translate.overlap import gold_history

    conv = _conv()
    h = gold_history(conv, 2)
    assert [m["role"] for m in h] == ["user", "assistant", "user", "assistant"]
    assert h[1]["content"] == "seven hundred"
    gappy = Conversation(
        conv_id="g", benchmark="stub", task_type="chat", user_turns=["a", "b"], reference=[None, "x"]
    )
    assert gold_history(gappy, 1) is None


@needs_torch
def test_turn_overlap_runs_every_condition_and_skips_impossible_hybrids(calib_texts):
    from kvroute.translate.overlap import gold_history, summarise, turn_overlap

    runner = _runner(calib_texts)
    conv = _conv()
    conds = ["translated", "hybrid_4", "hybrid_100000", "nohist"]
    r = turn_overlap(runner, conv, 2, gold_history(conv, 2), conds, k=8)
    assert r["history_tokens"] > 4
    assert {"translated", "hybrid_4", "nohist"} <= set(r)
    assert "hybrid_100000" not in r, "a hybrid longer than the history is just cold"
    for c in ("translated", "hybrid_4", "nohist"):
        assert 0 <= r[c]["overlap"] <= 8 and r[c]["kl"] >= 0
    s = summarise([{"benchmark": "stub", "conv_id": "o1", **r}], conds, k=8)
    assert {x["condition"] for x in s} == {"translated", "hybrid_4", "nohist"}


@needs_torch
def test_a_perfect_translation_matches_cold_exactly(calib_texts):
    """If the 'translation' is the target's own cache, every condition is cold: overlap k, KL ~0."""
    import torch

    from kvroute.translate.overlap import gold_history, turn_overlap

    runner = _runner(calib_texts)

    class Identity:
        name, src_codec, last_translate_ms = "id", object(), 0.0

        def apply(self, src_cache, n_tokens=None):
            from kvroute.translate.pair import crop_cache

            ids = torch.tensor([self.ids[:n_tokens]])
            with torch.no_grad():
                c = runner.pair.tgt(input_ids=ids, use_cache=True).past_key_values
            return crop_cache(c, n_tokens)

    conv = _conv()
    hist = gold_history(conv, 2)
    ident = Identity()
    ident.ids, _ = runner.split_prompt(conv, 2, hist)
    runner.tr = ident
    r = turn_overlap(runner, conv, 2, hist, ["translated", "hybrid_4"], k=8)
    for c in ("translated", "hybrid_4"):
        assert r[c]["overlap"] == 8 and r[c]["top1"]
        assert r[c]["kl"] == pytest.approx(0.0, abs=1e-4)
