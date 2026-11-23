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
    from kvroute.translate.pair import quant_kwargs

    qc = {"quant_method": "compressed-tensors"}
    cfg = SimpleNamespace(quantization_config=qc if as_dict else SimpleNamespace(**qc))
    kw = quant_kwargs(cfg)
    assert kw["quantization_config"].run_compressed is True
