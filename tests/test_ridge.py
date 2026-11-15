"""The ridge translator's mathematics and plumbing, on CPU with tiny models.

These do not check transfer *quality* -- that needs the real pair and a GPU, and lives in
test_ridge_sanity.py. They check the things that would silently produce wrong numbers: that an
identity pair reproduces the target's own cache, that the per-head maps really are the per-head
solutions, that shapes survive a mismatched-KV pair, and that save/load is lossless.
"""

from __future__ import annotations

import numpy as np
import pytest
from conftest import StubTokenizer, needs_torch, tiny_llama

pytestmark = needs_torch


@pytest.fixture
def fitted_identity(tmp_path, calib_texts):
    """src and tgt are the same architecture and the same weights: the ideal map is the identity,
    so anything the fit gets wrong shows up immediately."""
    import torch

    from kvroute.translate.ridge import fit

    m = tiny_llama()
    tok = StubTokenizer()
    tr = fit(
        m,
        m,
        calib_texts,
        k_src_layers=1,
        lam=1e-6,
        tokenizer=tok,
        stride=1,
        max_len=64,
        progress=False,
        stats_device=torch.device("cpu"),
    )
    return tr, m, tok


def test_identity_pair_recovers_the_target_cache(fitted_identity, calib_texts):
    import torch
    from kvtransfer.hf import cache_layer

    from kvroute.translate.ridge import _AdHocPair

    tr, m, tok = fitted_identity
    pair = _AdHocPair(m, m, tok, tok)
    tr.bind(pair, use_tgt_bos=False)

    ids = torch.tensor([tok.encode("a held out sentence about keys and values")])
    with torch.no_grad():
        out = m(input_ids=ids, use_cache=True)
    translated = tr.apply(out.past_key_values)

    # per-layer R^2 of the translated cache against the model's own
    for li in range(tr.tgt_spec.n_layers):
        for i in (0, 1):
            true = cache_layer(out.past_key_values, li)[i].float()
            got = cache_layer(translated, li)[i].float()
            sse = ((got - true) ** 2).sum()
            sst = ((true - true.mean()) ** 2).sum()
            r2 = float(1 - sse / sst)
            assert r2 > 0.9, f"layer {li} {'KV'[i]}: identity pair only reached R^2={r2:.3f}"


def test_in_sample_r2_is_high_for_an_identity_pair(fitted_identity):
    tr, _, _ = fitted_identity
    assert tr.mean_r2("K") > 0.95
    assert tr.mean_r2("V") > 0.95


def test_fit_r2_is_reported_per_head(fitted_identity):
    tr, _, _ = fitted_identity
    assert len(tr.fit_r2["K"]) == tr.tgt_spec.n_layers
    for per_layer in tr.fit_r2["K"]:
        assert len(per_layer) == tr.tgt_spec.n_kv, "fit_r2 must carry one R^2 per target head"


def test_head_map_is_the_column_block_of_the_layer_solve(fitted_identity):
    """The per-head map must BE the layer solve's columns for that head -- that equivalence is the
    whole reason one Gram can be shared across a layer's heads."""
    import torch

    tr, _, _ = fitted_identity
    d = tr.tgt_spec.head_dim
    for h in range(tr.tgt_spec.n_kv):
        W_h, b_h = tr.head_map(0, h, "K")
        assert W_h.shape == (tr.k * tr.src_spec.kv_width, d)
        assert torch.equal(W_h, tr.W["K"][0][:, h * d : (h + 1) * d])
        assert torch.equal(b_h, tr.b["K"][0][h * d : (h + 1) * d])


def test_translate_ms_is_recorded(fitted_identity):
    import torch

    from kvroute.translate.ridge import _AdHocPair

    tr, m, tok = fitted_identity
    tr.bind(_AdHocPair(m, m, tok, tok), use_tgt_bos=False)
    ids = torch.tensor([tok.encode("timing probe")])
    with torch.no_grad():
        src = m(input_ids=ids, use_cache=True).past_key_values
    assert tr.last_translate_ms is None
    tr.apply(src)
    assert tr.last_translate_ms is not None and tr.last_translate_ms > 0
    _cache, ms = tr.apply_timed(src)
    assert ms > 0


def test_apply_without_binding_is_an_error(fitted_identity):
    import torch

    tr, m, tok = fitted_identity
    tr.src_codec = tr.tgt_codec = None
    with torch.no_grad():
        src = m(input_ids=torch.tensor([tok.encode("x")]), use_cache=True).past_key_values
    with pytest.raises(RuntimeError, match="not bound"):
        tr.apply(src)


def test_save_load_round_trip(fitted_identity, tmp_path):
    import torch

    from kvroute.translate.ridge import RidgeTranslator

    tr, _, _ = fitted_identity
    out = tr.save(tmp_path / "tr")
    assert (out / "ridge.safetensors").exists() and (out / "ridge.json").exists()
    back = RidgeTranslator.load(out)
    assert back.name == tr.name and back.lam == tr.lam
    assert np.array_equal(back.selected, tr.selected)
    for kind in ("K", "V"):
        for a, b in zip(back.W[kind], tr.W[kind], strict=True):
            assert torch.allclose(a, b)
    assert back.meta["bos_excluded"] is True


def test_n_tokens_truncates_the_translated_cache(fitted_identity):
    import torch
    from kvtransfer.hf import cache_layer

    from kvroute.translate.ridge import _AdHocPair

    tr, m, tok = fitted_identity
    tr.bind(_AdHocPair(m, m, tok, tok), use_tgt_bos=False)
    ids = torch.tensor([tok.encode("a longer sentence for truncation")])
    with torch.no_grad():
        src = m(input_ids=ids, use_cache=True).past_key_values
    got = tr.apply(src, n_tokens=5)
    assert cache_layer(got, 0)[0].shape[2] == 5, "hybrid_N relies on this truncation"


def test_mismatched_kv_pair_fits_and_has_target_shapes(calib_texts):
    """Our primary pair is mismatched (head_dim 64 vs 128). The fit must still work and produce a
    cache shaped like the TARGET, not the source."""
    import torch
    from kvtransfer.hf import cache_layer

    from kvroute.translate.ridge import _AdHocPair, fit

    src = tiny_llama(hidden=32, heads=4, kv_heads=2, layers=2, head_dim=8, seed=0)
    tgt = tiny_llama(hidden=64, heads=4, kv_heads=2, layers=3, head_dim=16, seed=1)
    tok = StubTokenizer()
    tr = fit(
        src,
        tgt,
        calib_texts,
        k_src_layers=2,
        lam=0.01,
        tokenizer=tok,
        stride=1,
        max_len=64,
        progress=False,
        stats_device=torch.device("cpu"),
    )
    assert tr.src_spec.head_dim == 8 and tr.tgt_spec.head_dim == 16
    assert tr.meta["compat"]["matched_kv"] is False
    assert tr.meta["compat"]["notes"], "a mismatched pair must carry an explanatory note"

    tr.bind(_AdHocPair(src, tgt, tok, tok), use_tgt_bos=False)
    ids = torch.tensor([tok.encode("mismatched geometry")])
    with torch.no_grad():
        src_cache = src(input_ids=ids, use_cache=True).past_key_values
    got = tr.apply(src_cache)
    k, _v = cache_layer(got, 0)
    assert k.shape[1] == tr.tgt_spec.n_kv and k.shape[3] == tr.tgt_spec.head_dim
    assert len(got.layers if hasattr(got, "layers") else got.key_cache) == tr.tgt_spec.n_layers


def test_tokenizer_mismatch_is_an_assertion(calib_texts):
    """The plan's 'assert identical tokens'. A pair that tokenizes differently cannot be
    translated: the two caches would describe different positions."""
    from kvroute.translate.ridge import _AdHocPair

    class Shifted(StubTokenizer):
        def encode(self, text):
            return [self.bos_token_id] + [4 + (ord(c) % 60) for c in text]

    pair = _AdHocPair(tiny_llama(), tiny_llama(), StubTokenizer(), Shifted())
    with pytest.raises(AssertionError, match="tokenize calibration text"):
        pair.assert_same_tokens(calib_texts)


def test_selected_layers_shape(fitted_identity):
    tr, _, _ = fitted_identity
    assert tr.selected.shape == (tr.tgt_spec.n_layers, tr.k)
    assert tr.name == f"ridge_k{tr.k}"


def test_memory_estimate_is_monotone_in_k():
    from kvtransfer.hf import ModelSpec

    from kvroute.translate.ridge import estimate_fit_memory, format_memory

    src = ModelSpec("s", n_layers=32, n_kv=8, head_dim=128, rope_theta=5e5, attention_scaling=1.0)
    tgt = ModelSpec("t", n_layers=80, n_kv=8, head_dim=128, rope_theta=5e5, attention_scaling=1.0)
    e8 = estimate_fit_memory(src, tgt, 8)
    e16 = estimate_fit_memory(src, tgt, 16)
    assert e16["solve_gram_fp64"] > e8["solve_gram_fp64"]
    assert e8["gram"] == 32 * 1024 * 32 * 1024 * 4
    assert e8["cross"] == 32 * 1024 * 80 * 1024 * 4
    assert "GiB" in format_memory(e8)


# ------------------------------------------------------------------ fit budget and sharded max_tokens


@needs_torch
def test_sharded_fit_honours_max_tokens(tmp_path, calib_texts):
    """Without the budget, pass 1 captured EVERY calibration text to disk (16k texts on the real
    run). It must stop at max_tokens, and pass 2 must then see exactly the same tokens."""
    import torch

    from kvroute.translate.ridge import _AdHocPair, fit_sharded

    texts = calib_texts * 4
    pair = _AdHocPair(
        tiny_llama(hidden=32, heads=4, kv_heads=2, layers=2, head_dim=8, seed=0),
        tiny_llama(hidden=64, heads=4, kv_heads=2, layers=3, head_dim=16, seed=1),
        StubTokenizer(),
        StubTokenizer(),
    )
    tr = fit_sharded(
        pair,
        texts,
        k_src_layers=1,
        shard_dir=tmp_path / "shards",
        stride=1,
        max_len=64,
        tokens_per_shard=40,
        max_tokens=60,
        stats_device=torch.device("cpu"),
        progress=False,
    )
    n = tr.meta["n_calib_tokens"]["K"]
    assert 60 <= n < 60 + 64, f"stopped at {n} tokens, budget 60"
    assert tr.meta["n_seqs"] < len(texts)
    assert tr.meta["n_calib_tokens"]["V"] == n, "both kinds accumulated over the same tokens"


@needs_torch
def test_fit_budget_counts_models_and_both_kinds():
    """memory mode holds both models and K+V statistics; sharded holds one of each. The raw
    estimate counts statistics for one kind only, which is how a 31 GiB fit looked like 8 GiB."""
    from kvroute.translate.fit import GIB, fit_budget

    est = {"gram": 3 * GIB, "cross": 4 * GIB, "batch": 1 * GIB}
    mem = fit_budget(est, "memory", 6 * GIB, 16 * GIB, stats_on_gpu=True)
    assert mem["gpu_gib"] == pytest.approx(6 + 16 + 2 * 7 + 1)
    cpu = fit_budget(est, "memory", 6 * GIB, 16 * GIB, stats_on_gpu=False)
    assert cpu["gpu_gib"] == pytest.approx(22) and cpu["host_gib"] == pytest.approx(15)
    sh = fit_budget(est, "sharded", 6 * GIB, 16 * GIB, stats_on_gpu=True)
    assert sh["gpu_gib"] == pytest.approx(16 + 7 + 1)


def test_offloaded_translator_is_exact(fitted_identity, tmp_path):
    """Offloading moves where the maps live, never what they compute."""
    import torch
    from kvtransfer.hf import cache_layer

    from kvroute.translate.ridge import RidgeTranslator, _AdHocPair

    tr, m, tok = fitted_identity
    out = tr.save(tmp_path / "tr")
    pair = _AdHocPair(m, m, tok, tok)
    a = RidgeTranslator.load(out).bind(pair, use_tgt_bos=False)
    b = RidgeTranslator.load(out, offload=True).bind(pair, use_tgt_bos=False)
    assert b.offload and all(w.device.type == "cpu" for w in b.W["K"])
    with torch.no_grad():
        src = m(input_ids=torch.tensor([tok.encode("offload probe text")]), use_cache=True).past_key_values
    ca, cb = a.apply(src), b.apply(src)
    for li in range(tr.tgt_spec.n_layers):
        for x, y in zip(cache_layer(ca, li), cache_layer(cb, li), strict=True):
            assert torch.equal(x, y)
