"""Exp 3a reproduction, on the real pair. Needs a GPU and the downloaded checkpoints.

    pytest tests/test_ridge_sanity.py -m gpu -s

The claim: on held-out texts, the target's next-token NLL from a *translated* cache is within
`--within` (15%) of its NLL from a cold prefill, and far better than from an empty or shuffled
cache. The last two are what rule out the trivial explanation -- if a shuffled cache scored nearly
as well, the target would simply be ignoring the history and the translation would be proving
nothing.

Pair comes from KVROUTE_SANITY_PAIR and defaults to `primary`, which since the 1B was dropped
(2026-11-11) IS the pair Exp 3a measured, 3b -> 8b, matched-KV. So the 15% threshold is
established for the default and this test is a true reproduction rather than a new measurement.
Set it to `secondary` to check 8b -> 70b, where the threshold is NOT established -- that pair
also crosses the Llama 3 / 3.1 tokenizer and RoPE boundary.
"""

from __future__ import annotations

import os

import pytest
from conftest import needs_cuda, needs_torch

pytestmark = [needs_torch, needs_cuda, pytest.mark.gpu, pytest.mark.slow]

N_HELDOUT = 20
WITHIN = float(os.environ.get("KVROUTE_SANITY_WITHIN", "0.15"))
PAIR = os.environ.get("KVROUTE_SANITY_PAIR", "primary")
BETTER_BY = 1.5  # empty/shuffled must be at least this many times worse in excess NLL over cold


def _held_out_texts(n=N_HELDOUT, min_chars=600):
    """Prefer the real calibration corpus; fall back to the repo's own prose so the test can run
    without a dataset download."""
    try:
        from datasets import load_dataset

        ds = load_dataset("HuggingFaceH4/ultrachat_200k", split="test_sft", streaming=True)
        out = []
        for row in ds:
            text = "\n".join(m["content"] for m in row["messages"])
            if len(text) >= min_chars:
                out.append(text[:4000])
            if len(out) >= n:
                return out
    except Exception as e:
        print(f"[sanity] ultrachat unavailable ({type(e).__name__}); using repo prose")
    from pathlib import Path

    repo = Path(__file__).resolve().parents[1]
    docs = [*sorted(repo.glob("kvroute/**/*.py")), repo / "CLAUDE.md"]
    texts = [p.read_text()[:4000] for p in docs if p.stat().st_size > min_chars]
    assert len(texts) >= n, f"only {len(texts)} fallback texts; lower N_HELDOUT"
    return texts[:n]


@pytest.fixture(scope="module")
def fitted(tmp_path_factory):
    import torch

    from kvroute.translate.pair import ModelPair, resolve_pair
    from kvroute.translate.ridge import fit

    src, tgt = resolve_pair(PAIR)
    pair = ModelPair(src, tgt)
    report = pair.compat_report()
    print(
        f"\n[sanity] {src} -> {tgt}: matched_kv={report.matched_kv} "
        f"tokenizer={report.tokenizer} rope_mismatch={report.rope_mismatch}"
    )
    for note in report.notes:
        print(f"[sanity] NOTE: {note}")
    calib = _held_out_texts(60)[:40]
    held = _held_out_texts(60)[40 : 40 + N_HELDOUT]
    tr = fit(
        pair.src,
        pair.tgt,
        calib,
        k_src_layers=8,
        lam=0.01,
        pair=pair,
        max_len=2048,
        stats_device=torch.device("cuda"),
    )
    tr.bind(pair)
    return pair, tr, held


def _nll(pair, cache, past_len, tail_ids):
    """Mean NLL the target assigns to `tail_ids` continuing from `cache`."""
    import torch
    import torch.nn.functional as F
    from kvtransfer.hf import forward_with_cache

    x = torch.tensor([tail_ids], device=pair.device)
    with torch.no_grad():
        out = (
            pair.tgt(input_ids=x, use_cache=False)
            if cache is None
            else forward_with_cache(pair.tgt, cache, x, past_len=past_len)
        )
    logp = F.log_softmax(out.logits[0].float(), -1)
    return float(-logp[:-1].gather(1, x[0, 1:, None])[:, 0].mean())


def test_translated_cache_is_within_15_percent_of_cold(fitted):
    import torch
    from kvtransfer.hf import cache_layer, crop_cache, list_to_cache

    from kvroute.translate.ridge import RidgeTranslator  # noqa: F401

    pair, tr, held = fitted

    rows = []
    for text in held:
        ids = pair.encode(text, 2048)
        split = len(ids) // 2
        hist, tail = ids[:split], ids[split:]
        with torch.no_grad():
            src_cache = crop_cache(
                pair.src(input_ids=torch.tensor([hist], device=pair.device), use_cache=True).past_key_values,
                len(hist),
            )
            tgt_cache = crop_cache(
                pair.tgt(input_ids=torch.tensor([hist], device=pair.device), use_cache=True).past_key_values,
                len(hist),
            )

        cold = _nll(pair, tgt_cache, len(hist), tail)
        translated = _nll(pair, tr.apply(src_cache), len(hist), tail)
        empty = _nll(pair, None, 0, tail)

        # shuffled: the translated cache with its positions permuted -- same statistics, wrong order
        trans = tr.apply(src_cache)
        perm = torch.randperm(len(hist), device=pair.device)
        shuffled = list_to_cache(
            [
                (k[:, :, perm], v[:, :, perm])
                for k, v in (cache_layer(trans, li) for li in range(tr.tgt_spec.n_layers))
            ],
            pair.tgt,
        )
        shuf = _nll(pair, shuffled, len(hist), tail)

        rows.append((cold, translated, empty, shuf))
        del src_cache, tgt_cache, trans, shuffled
        torch.cuda.empty_cache()

    import statistics as st

    cold, translated, empty, shuf = (st.mean([r[i] for r in rows]) for i in range(4))
    rel = (translated - cold) / cold
    print(
        f"\n[sanity] n={len(rows)} mean NLL  cold={cold:.4f}  translated={translated:.4f} "
        f"({rel:+.1%})  empty={empty:.4f}  shuffled={shuf:.4f}"
    )

    assert rel <= WITHIN, (
        f"translated NLL is {rel:.1%} above cold, over the {WITHIN:.0%} budget. "
        f"Check k, lambda, the RoPE re-application, and whether this pair is matched-KV."
    )
    # and the translation must be doing real work, not riding on the target's priors
    excess_t = translated - cold
    for name, val in (("empty", empty), ("shuffled", shuf)):
        excess = val - cold
        assert excess > BETTER_BY * max(excess_t, 1e-6), (
            f"{name} cache is only {excess:.4f} worse than cold while translated is {excess_t:.4f}; "
            f"the target is not really using the handed-over history, so this result proves nothing."
        )
