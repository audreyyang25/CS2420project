"""Activation shard IO: the mechanism that lets a 70B fit be split into passes that each fit."""

from __future__ import annotations

import pytest
from conftest import needs_torch

pytestmark = needs_torch


def _feats(n_layers, width, n_tok, seed=0):
    import torch

    g = torch.Generator().manual_seed(seed)
    return [
        (torch.randn(n_tok, width, generator=g), torch.randn(n_tok, width, generator=g))
        for _ in range(n_layers)
    ]


def test_round_trip(tmp_path):
    import torch

    from kvroute.translate.shards import ShardReader, ShardWriter

    n_layers, width = 4, 16
    seqs = [_feats(n_layers, width, n, seed=i) for i, n in enumerate([10, 7, 13])]
    with ShardWriter(tmp_path, "src", n_layers, width, tokens_per_shard=12) as w:
        for s in seqs:
            w.add(s)
    r = ShardReader(tmp_path, "src")
    assert r.n_tokens == 30
    assert r.n_layers == n_layers and r.width == width
    all_k = r.all_tokens("K")
    assert all_k.shape == (30, n_layers * width)
    # layer l of the first sequence must come back where it was written
    expected = torch.cat([s[0][0] for s in seqs])  # layer 0, kind K
    assert torch.allclose(all_k[:, :width], expected, atol=1e-3)


def test_partial_layer_read(tmp_path):
    from kvroute.translate.shards import ShardReader, ShardWriter

    n_layers, width = 6, 8
    with ShardWriter(tmp_path, "src", n_layers, width, tokens_per_shard=100) as w:
        w.add(_feats(n_layers, width, 20))
    r = ShardReader(tmp_path, "src")
    x = r.read(0, "V", layers=[1, 4])
    assert x.shape == (20, 2 * width), "only the requested layers may be read off disk"


def test_wrong_layer_count_is_rejected(tmp_path):
    from kvroute.translate.shards import ShardWriter

    with (
        ShardWriter(tmp_path, "src", 4, 8, tokens_per_shard=100) as w,
        pytest.raises(ValueError, match="expected 4 layers"),
    ):
        w.add(_feats(3, 8, 5))


def test_missing_metadata_is_a_clear_error(tmp_path):
    from kvroute.translate.shards import ShardReader

    (tmp_path / "src").mkdir()
    with pytest.raises(FileNotFoundError, match="capture pass"):
        ShardReader(tmp_path, "src")


def test_truncated_shard_set_is_detected(tmp_path):
    """A capture pass killed partway must not look like a complete one."""
    from kvroute.translate.shards import ShardReader, ShardWriter

    with ShardWriter(tmp_path, "src", 2, 4, tokens_per_shard=5) as w:
        for _ in range(4):
            w.add(_feats(2, 4, 5))
    next(iter(sorted((tmp_path / "src").glob("shard*.safetensors")))).unlink()
    with pytest.raises(RuntimeError, match="did not finish"):
        ShardReader(tmp_path, "src")


def test_estimates_and_clear(tmp_path):
    from kvroute.translate.shards import (
        ShardWriter,
        clear_shards,
        estimate_shard_bytes,
        shard_bytes,
    )

    with ShardWriter(tmp_path, "src", 2, 4, tokens_per_shard=100) as w:
        w.add(_feats(2, 4, 50))
    assert shard_bytes(tmp_path) > 0
    # 8b source, 150k tokens: both kinds, fp16
    assert estimate_shard_bytes(150_000, 32, 1024, 2) == 2 * 150_000 * 32 * 1024 * 2
    clear_shards(tmp_path / "src")
    assert not (tmp_path / "src").exists()
