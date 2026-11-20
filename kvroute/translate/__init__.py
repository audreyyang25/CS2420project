"""Owner A. Ridge fit, apply, cache I/O.

  - ridge translator from source KV to target KV (Heo et al. 2026): per target layer, the top-k
    source layers, centered ridge, K RoPE-stripped. Fitted from streaming X^T X / X^T Y moments so
    the full KV is never held in memory.
  - applies the `translated` and `hybrid_N` conditions; cache load/store on disk.
  - pairs from schema.MODEL_PAIRS. Every pair is Llama 3.1 / 3.2 with one tokenizer;
    `ModelPair.assert_same_tokens` still checks that on every calibration text.

Reuses third_party_kvtransfer for RoPE and HF cache plumbing only. Version-sensitive HF calls
(chat tokenisation, cache cropping) go through `pair.chat_token_ids` / `pair.crop_cache`, which
work on transformers 4.x and 5.x.
"""
