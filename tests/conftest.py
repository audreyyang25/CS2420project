"""Shared fixtures. The CPU tests use tiny randomly-initialised Llama models, which exercise the
real ridge mathematics and the real cache plumbing without a GPU or a download."""
from __future__ import annotations

import warnings

import pytest

warnings.filterwarnings("ignore", message=".*Failed to initialize NumPy.*")
warnings.filterwarnings("ignore", message=".*compiled using NumPy 1.x.*")


def _torch_ok() -> bool:
    try:
        import torch  # noqa: F401
        from transformers import LlamaConfig, LlamaForCausalLM  # noqa: F401
    except Exception:  # noqa: BLE001 - a broken torch/numpy pairing must skip, not error
        return False
    return True


TORCH_OK = _torch_ok()
needs_torch = pytest.mark.skipif(not TORCH_OK, reason="torch/transformers unavailable or broken")


def _has_cuda() -> bool:
    if not TORCH_OK:
        return False
    import torch
    return torch.cuda.is_available()


needs_cuda = pytest.mark.skipif(not _has_cuda(), reason="no CUDA device")


def tiny_llama(hidden=32, heads=4, kv_heads=2, layers=3, head_dim=8, vocab=64, seed=0):
    """A tiny Llama with an explicit head_dim, so a mismatched-KV pair can be built on purpose."""
    import torch
    from transformers import LlamaConfig, LlamaForCausalLM
    cfg = LlamaConfig(vocab_size=vocab, hidden_size=hidden, intermediate_size=hidden * 2,
                      num_hidden_layers=layers, num_attention_heads=heads,
                      num_key_value_heads=kv_heads, head_dim=head_dim,
                      max_position_embeddings=256, rope_theta=10000.0)
    torch.manual_seed(seed)
    return LlamaForCausalLM(cfg).eval().to(torch.float32)


class StubTokenizer:
    """Deterministic character-level tokenizer: enough for fit(), which only needs the same ids on
    both sides and a bos_token_id."""

    bos_token_id = 1
    eos_token_id = 2
    vocab_size = 64

    def __call__(self, text, **kw):
        return {"input_ids": self.encode(text)}

    def encode(self, text):
        return [self.bos_token_id] + [3 + (ord(c) % 60) for c in text]

    def decode(self, ids, **kw):
        return "".join(chr(97 + (i % 26)) for i in ids)

    def convert_tokens_to_ids(self, t):
        return {"<|eot_id|>": 2, "<|end_of_text|>": 2}.get(t, -1)

    def get_vocab(self):
        return {str(i): i for i in range(self.vocab_size)}

    def apply_chat_template(self, messages, add_generation_prompt=False, tokenize=True, **kw):
        s = "".join(f"<{m['role']}>{m['content']}" for m in messages)
        if add_generation_prompt:
            s += "<assistant>"
        return self.encode(s)


@pytest.fixture
def calib_texts():
    return [
        "the quick brown fox jumps over the lazy dog",
        "photosynthesis converts light into chemical energy",
        "def f(x): return x * 2 + 1",
        "routing decisions depend on the cost of a cache handoff",
        "a second sentence about caches and keys and values",
        "ridge regression has a closed form solution",
    ]
