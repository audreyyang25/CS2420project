"""The FP8 70B must load compressed: decompressed it is ~140 GB and OOMs an H200."""

from types import SimpleNamespace

import pytest
from conftest import needs_torch


@needs_torch
def test_plain_checkpoints_get_no_extra_kwargs():
    from kvroute.translate.pair import quant_kwargs

    assert quant_kwargs(SimpleNamespace()) == {}
    assert quant_kwargs(SimpleNamespace(quantization_config={"quant_method": "bitsandbytes"})) == {}


@needs_torch
@pytest.mark.parametrize("as_dict", [True, False])
def test_compressed_tensors_checkpoint_stays_compressed(as_dict):
    transformers = pytest.importorskip("transformers")
    if not hasattr(transformers, "CompressedTensorsConfig"):
        pytest.skip("this transformers has no CompressedTensorsConfig")
    from kvroute.translate.pair import is_kept_compressed, quant_kwargs

    qc = {"quant_method": "compressed-tensors"}
    cfg = SimpleNamespace(quantization_config=qc if as_dict else SimpleNamespace(**qc))
    kw = quant_kwargs(cfg)
    assert is_kept_compressed(kw["quantization_config"])


def test_is_kept_compressed_reads_both_apis():
    """transformers <5.2x exposes `run_compressed`; later versions `dequantize` (inverted)."""
    from kvroute.translate.pair import is_kept_compressed

    assert is_kept_compressed(SimpleNamespace(run_compressed=True))
    assert not is_kept_compressed(SimpleNamespace(run_compressed=False))
    assert is_kept_compressed(SimpleNamespace(dequantize=False))
    assert not is_kept_compressed(SimpleNamespace(dequantize=True))
    assert not is_kept_compressed(SimpleNamespace())
