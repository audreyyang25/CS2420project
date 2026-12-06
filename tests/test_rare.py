"""translate.rare: RaReCache's rank-disagreement selector, on tiny models."""

from __future__ import annotations

import pytest
from conftest import needs_torch


@pytest.fixture
def tiny(calib_texts):
    import torch
    from test_labels import StubPair

    from kvroute.labels.run import LabelRunner
    from kvroute.translate.rare import fit_basis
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
    tokens = [pair.tok.encode(t) for t in calib_texts * 3]
    basis = fit_basis(tr, pair.src, tokens, r=4, stride=1)
    runner = LabelRunner(pair, tr, max_new_tokens=6, kl_tokens=4, max_summary_tokens=6, probe_positions=4)
    runner.rare_basis = basis
    return pair, tr, basis, runner, tokens


def _cache(model, ids):
    import torch

    with torch.no_grad():
        return model(input_ids=torch.tensor([ids]), use_cache=True).past_key_values


@needs_torch
def test_content_predictions_are_what_apply_translates(tiny):
    """Values are not rotated, so apply's V must equal the content-space prediction exactly."""
    import torch
    from kvtransfer.hf import cache_layer

    from kvroute.translate.pair import _flatten

    pair, tr, _, _, tokens = tiny
    cache = _cache(pair.src, tokens[0])
    out = tr.apply(cache, use_tgt_bos=False)
    for lt, preds in tr.content_predictions(cache):
        v_apply = _flatten(cache_layer(out, lt)[1].float())
        assert torch.allclose(preds["V"], v_apply, atol=1e-4)


@needs_torch
def test_the_score_is_the_distance_to_the_reduced_rank_prediction(tiny):
    """The paper's definition, the long way: y_r = x W V V^T + b_r with the bias refit so the
    reduced-rank map has the same calibration mean; score = sum over layers and K/V of ||y - y_r||^2."""
    import torch

    from kvroute.translate.rare import scores

    pair, tr, basis, _, tokens = tiny
    cache = _cache(pair.src, tokens[1])
    T = len(tokens[1])
    want = torch.zeros(T)
    for lt, preds in tr.content_predictions(cache):
        for kind in ("K", "V"):
            y = preds[kind]
            mu, V = basis.mu[kind][lt], basis.V[kind][lt]
            b = tr.b[kind][lt].float()
            xw = y - b  # x W
            b_r = mu - (mu - b) @ V @ V.T  # refit: the reduced-rank map keeps the calibration mean
            y_r = xw @ V @ V.T + b_r
            want += ((y - y_r) ** 2).sum(-1)
    assert torch.allclose(scores(tr, basis, cache, T), want, rtol=1e-4, atol=1e-5)


@needs_torch
def test_a_full_rank_basis_scores_every_token_zero(tiny, calib_texts):
    import torch

    from kvroute.translate.rare import fit_basis, scores

    pair, tr, _, _, tokens = tiny
    width = tr.W["V"][0].shape[1]
    full = fit_basis(tr, pair.src, tokens, r=width, stride=1)
    s = scores(tr, full, _cache(pair.src, tokens[2]), len(tokens[2]))
    assert torch.all(s.abs() < 1e-3), "nothing lies outside a full-width subspace"


@needs_torch
def test_select_takes_the_top_scores_after_the_floor():
    import torch

    from kvroute.translate.rare import select

    s = torch.tensor([9.0, 1.0, 5.0, 3.0, 7.0])
    assert select(s, 2, floor=1) == [2, 4], "position 0 scores highest but the target holds it exactly"
    assert select(s, 10, floor=3) == [3, 4]


@needs_torch
def test_basis_round_trips_through_disk(tiny, tmp_path):
    import torch

    from kvroute.translate.rare import RareBasis

    _, _, basis, _, _ = tiny
    basis.save(tmp_path)
    back = RareBasis.load(tmp_path)
    assert back.r == basis.r == 4
    assert torch.equal(back.V["K"][1], basis.V["K"][1].float())


@needs_torch
def test_recompute_rare_and_tail_rebuild_the_selector_budget(tiny):
    from test_labels import _setup_evidence

    from kvroute.bench.base import no_scorer

    _, _, _, runner, _ = tiny
    conv, history, hist_ids, prompt_ids, _ = _setup_evidence(runner)
    runner.retrieval_tokens = 3
    conds = ["cold", "recompute_rare", "recompute_tail", "recompute_retrieved", "hybrid_3"]
    recs = runner.run_turn(conv, 1, history, conds, no_scorer, seed=0, sha="abc", want=set(conds))
    by = {r.condition: r for r in recs}
    for c in conds[1:]:
        assert by[c].prefill_tokens == 3 + len(prompt_ids), f"{c} rebuilds the same 3 positions' worth"
    assert by["recompute_tail"].kl_cold_vs_cond == pytest.approx(by["hybrid_3"].kl_cold_vs_cond, abs=1e-4)
    runner._span_memo.clear()
    with pytest.raises(RuntimeError, match="source cache"):
        runner.segment_spans(conv, hist_ids, history, "rare", turn_idx=1)  # no src cache given


@needs_torch
def test_a_fraction_budget_scales_with_the_history(tiny):
    _, _, _, runner, _ = tiny
    runner.selector_fraction = 0.2
    assert runner.selector_budget(history_tokens=110, floor=10) == 20
    runner.selector_fraction = None
    runner.retrieval_tokens = 64
    assert runner.selector_budget(history_tokens=110, floor=10) == 64


@needs_torch
def test_rare_selector_time_excludes_the_maps_predictions(tiny, monkeypatch):
    """Only the scoring is charged: the map's predictions are the translation, billed already."""
    from test_labels import _setup_evidence

    _, tr, basis, runner, _ = tiny
    conv, history, hist_ids, _, _ = _setup_evidence(runner)
    src_cache = _cache(runner.pair.src, hist_ids)
    inside = {"timer": False, "leaks": 0}
    orig = tr.content_predictions

    def spy(*a, **kw):
        for item in orig(*a, **kw):
            inside["leaks"] += inside["timer"]  # a prediction computed while the clock runs
            yield item

    from contextlib import contextmanager

    @contextmanager
    def timer():
        inside["timer"] = True
        try:
            yield
        finally:
            inside["timer"] = False

    monkeypatch.setattr(tr, "content_predictions", spy)
    monkeypatch.setattr(runner, "_core_timer", timer)
    from kvroute.translate.rare import scores

    untimed = scores(tr, basis, src_cache, len(hist_ids))
    runner.segment_spans(conv, hist_ids, history, "rare", turn_idx=1, src_cache=src_cache)
    assert inside["leaks"] == 0
    assert scores(tr, basis, src_cache, len(hist_ids), timer=timer).equal(untimed)


@needs_torch
def test_a_per_task_basis_is_chosen_by_the_conversations_benchmark(tiny):
    """`rare.calib: task` keeps one basis per benchmark; a turn is scored with its own."""
    from test_labels import _setup_evidence

    from kvroute.translate.rare import basis_for

    _, _, basis, runner, _ = tiny
    conv, history, hist_ids, _, src_cache = _setup_evidence(runner)
    one = runner.segment_spans(conv, hist_ids, history, "rare", turn_idx=1, src_cache=src_cache)
    runner._span_memo.clear()
    runner.rare_basis = {conv.benchmark: basis}
    assert runner.segment_spans(conv, hist_ids, history, "rare", turn_idx=1, src_cache=src_cache) == one
    runner._span_memo.clear()
    runner.rare_basis = {"some_other_benchmark": basis}
    with pytest.raises(KeyError, match="no RaReCache basis"):
        runner.segment_spans(conv, hist_ids, history, "rare", turn_idx=1, src_cache=src_cache)
    assert basis_for(basis, "anything") is basis


@needs_torch
def test_per_task_bases_load_and_exist_per_benchmark(tiny, tmp_path):
    from kvroute.config import Config
    from kvroute.translate.rare import basis_exists, load_bases

    _, _, basis, _, _ = tiny
    cfg = Config({"benchmarks": ["coqa", "quac"], "rare": {"calib": "task"}}, name="t")
    basis.save(tmp_path / "coqa")
    assert not basis_exists(cfg, tmp_path)  # quac's is missing
    basis.save(tmp_path / "quac")
    assert basis_exists(cfg, tmp_path)
    loaded = load_bases(cfg, tmp_path)
    assert sorted(loaded) == ["coqa", "quac"] and loaded["quac"].r == basis.r
    flat = Config({"benchmarks": ["coqa"], "rare": {}}, name="t")
    assert not basis_exists(flat, tmp_path)  # ultrachat mode reads the folder itself
    with pytest.raises(ValueError, match=r"rare\.calib"):
        basis_exists(Config({"benchmarks": [], "rare": {"calib": "pertask"}}, name="t"), tmp_path)


@needs_torch
def test_task_calibration_reads_each_train_conversations_gold_history(tiny, monkeypatch):
    """The text calibrated on: system message + every question and gold answer, as labelling renders
    a history; a conversation stops at its first turn without a gold answer."""
    import dataclasses

    from test_labels import _conv_with_evidence

    import kvroute.bench.base as base
    from kvroute.translate.rare import task_token_lists

    _, _, _, runner, _ = tiny
    a0, a1 = ({"role": "assistant", "content": x} for x in ("revenue", "two"))
    conv = dataclasses.replace(_conv_with_evidence(), reference=[a0, a1])
    gap = dataclasses.replace(conv, reference=[a0, None])
    monkeypatch.setattr(base, "load_benchmark", lambda name, split=None, **kw: [conv, gap])
    full, cut = list(task_token_lists(runner, conv.benchmark))
    head = [{"role": "system", "content": conv.system}]
    hist = [m for t in range(conv.n_turns) for m in (conv.user_turns[t], conv.reference[t])]
    assert full == runner.chat_ids(head + hist)
    assert cut == runner.chat_ids(head + hist[:2])
