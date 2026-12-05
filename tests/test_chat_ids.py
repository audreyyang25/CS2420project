"""`chat_token_ids` must return flat ids whatever shape `apply_chat_template` hands back.

transformers 4.x returns a list; 5.x returns a BatchEncoding (a dict). The 5.x shape reached the
GPU smoke test as "too many dimensions 'str'", because `list()` of a dict is its keys.
"""

from __future__ import annotations

from collections import UserDict

import pytest
from conftest import needs_torch

pytestmark = needs_torch

IDS = [128000, 9906, 1917]
MSGS = [{"role": "user", "content": "hi"}]


class _Tok:
    def __init__(self, out):
        self.out = out

    def apply_chat_template(self, messages, add_generation_prompt=False, tokenize=True, **kw):
        return self.out


class _BatchEncoding(UserDict):
    """Stands in for transformers' BatchEncoding, which is a UserDict."""


@pytest.mark.parametrize(
    "out",
    [
        IDS,  # transformers 4.x
        _BatchEncoding({"input_ids": IDS, "attention_mask": [1, 1, 1]}),  # 5.x
        {"input_ids": [IDS], "attention_mask": [[1, 1, 1]]},  # batched dict
        [IDS],  # batch of one
    ],
    ids=["list", "batch_encoding", "batched_dict", "batch_of_one"],
)
def test_every_return_shape_gives_flat_ids(out):
    from kvroute.translate.pair import chat_token_ids

    assert chat_token_ids(_Tok(out), MSGS) == IDS


def test_tensor_return_is_flattened():
    import torch

    from kvroute.translate.pair import chat_token_ids

    assert chat_token_ids(_Tok(torch.tensor([IDS])), MSGS) == IDS


def test_keys_never_leak_through_as_ids():
    from kvroute.translate.pair import chat_token_ids

    with pytest.raises(TypeError, match="non-integer ids"):
        chat_token_ids(_Tok(["input_ids", "attention_mask"]), MSGS)


def test_a_real_batch_is_rejected():
    from kvroute.translate.pair import chat_token_ids

    with pytest.raises(ValueError, match="batch of 2"):
        chat_token_ids(_Tok([IDS, IDS]), MSGS)


class _Cache5x:
    """transformers 5.x semantics: crop(n) with n > 0 raises; n < 0 removes |n| tokens."""

    def __init__(self, length):
        self.length = length

    def get_seq_length(self):
        return self.length

    def crop(self, n):
        if n >= 0:
            raise ValueError("Calling `crop` with a positive value is not supported.")
        self.length -= -n


@pytest.mark.parametrize(("start", "keep", "end"), [(200, 115, 115), (115, 115, 115), (100, 115, 100)])
def test_crop_cache_keeps_a_prefix_under_5x_semantics(start, keep, end):
    from kvroute.translate.pair import crop_cache

    assert crop_cache(_Cache5x(start), keep).get_seq_length() == end


def test_crop_cache_on_a_real_dynamic_cache():
    import torch
    from transformers import DynamicCache

    from kvroute.translate.pair import crop_cache

    cache = DynamicCache()
    k = torch.arange(10.0).reshape(1, 1, 10, 1)
    cache.update(k, k.clone(), 0)
    crop_cache(cache, 4)
    assert cache.get_seq_length() == 4
    from kvtransfer.hf import cache_layer

    assert cache_layer(cache, 0)[0].flatten().tolist() == [0.0, 1.0, 2.0, 3.0]


def test_template_kwargs_reach_apply_chat_template():
    from kvroute.translate.pair import chat_token_ids

    seen = {}

    class Rec(_Tok):
        def apply_chat_template(self, messages, add_generation_prompt=False, tokenize=True, **kw):
            seen.update(kw)
            return self.out

    assert chat_token_ids(Rec(IDS), MSGS, date_string="26 Jul 2024") == IDS
    assert seen == {"date_string": "26 Jul 2024"}
