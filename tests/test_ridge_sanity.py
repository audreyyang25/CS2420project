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
Set it to `primary_down` (8b -> 3b) or `secondary` (8b -> 70b FP8) to check another pair; the 15%
threshold is established only for the primary, so for those it is a sanity bound, not a reproduction.

It tests the translator `translate.fit` wrote (`kvroute/data/translators/<pair>_ridge_k8`, or
KVROUTE_SANITY_CKPT), so the check is on the artifact labelling will use. With none on disk it fits
a small one on 40 texts, statistics in host RAM (on the GPU they would not fit beside a 24 GB
pair). Held-out texts are UltraChat `test_sft` -- disjoint from the `train_sft` the fit used --
read from the file `stage_models.sh` writes, because GPU hosts run with HF_HUB_OFFLINE=1.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
from conftest import needs_cuda, needs_torch

pytestmark = [needs_torch, needs_cuda, pytest.mark.gpu, pytest.mark.slow]

N_HELDOUT = 20
WITHIN = float(os.environ.get("KVROUTE_SANITY_WITHIN", "0.15"))
PAIR = os.environ.get("KVROUTE_SANITY_PAIR", "primary")
REPO = Path(__file__).resolve().parents[1]
# chat format: labelling histories are chat-templated, and a plain-text check missed the special
# tokens being mistranslated entirely (2026-11-17). The plain file is the fallback for old fits.
HELDOUT_JSONL = REPO / "kvroute/data/calib/ultrachat_test_sft_chat.jsonl"
HELDOUT_PLAIN = REPO / "kvroute/data/calib/ultrachat_test_sft.jsonl"
MAX_TOKENS = 1024
SPECIAL_MAX_REL_ERR = 1.0  # relative KV error of 1.0 is what writing zeros would score
CKPT = Path(os.environ.get("KVROUTE_SANITY_CKPT", REPO / f"kvroute/data/translators/{PAIR}_ridge_k8"))
BETTER_BY = 1.5  # empty/shuffled must be at least this many times worse in excess NLL over cold


def _held_out_texts(n=N_HELDOUT, min_chars=600):
    """UltraChat `test_sft`, staged by `python -m kvroute.translate.stage_calib`: chat format
    ({"messages"}) first, the older plain-text file ({"text"}) otherwise. No Hub fallback -- GPU
    hosts run offline -- and no other text: a sanity number on the wrong distribution misleads."""
    path = HELDOUT_JSONL if HELDOUT_JSONL.exists() else HELDOUT_PLAIN
    out = []
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            obj = json.loads(line)
            item = obj.get("messages") or obj["text"]
            chars = len(item) if isinstance(item, str) else sum(len(m["content"]) for m in item)
            if chars >= min_chars:
                out.append(item)
            if len(out) >= n:
                print(f"[sanity] held-out texts: {path.name}")
                return out
    raise AssertionError(
        f"only {len(out)} held-out texts of >= {min_chars} chars in {path.relative_to(REPO)}; "
        "stage them with `HF_HUB_OFFLINE=0 python -m kvroute.translate.stage_calib`"
    )


@pytest.fixture(scope="module")
def fitted(tmp_path_factory):
    import torch

    from kvroute.translate.pair import ModelPair, resolve_pair
    from kvroute.translate.ridge import RidgeTranslator, fit

    src, tgt = resolve_pair(PAIR)
    pair = ModelPair(src, tgt)
    report = pair.compat_report()
    print(
        f"\n[sanity] {src} -> {tgt}: matched_kv={report.matched_kv} "
        f"tokenizer={report.tokenizer} rope_mismatch={report.rope_mismatch}"
    )
    for note in report.notes:
        print(f"[sanity] NOTE: {note}")
    texts = _held_out_texts(40 + N_HELDOUT)
    held = texts[40:]
    if (CKPT / "ridge.json").exists():
        print(f"[sanity] translator: {CKPT}")
        # a 24 GB card holds the pair but not 2 GiB of fp32 maps beside it; offloading is exact
        offload = torch.cuda.get_device_properties(0).total_memory < 40 * 2**30
        tr = RidgeTranslator.load(CKPT, device=pair.device, offload=offload)
        print(f"[sanity] translator weights offloaded to host RAM: {offload}")
    else:
        print(f"[sanity] no translator at {CKPT}; fitting one on 40 texts (stats on cpu)")
        tr = fit(
            pair.src,
            pair.tgt,
            texts[:40],
            k_src_layers=8,
            lam=0.01,
            pair=pair,
            max_len=2048,
            stats_device=torch.device("cpu"),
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
    from kvtransfer.hf import cache_layer, list_to_cache

    from kvroute.translate.pair import crop_cache  # transformers 5 rejects kvtransfer's crop(n > 0)

    pair, tr, held = fitted

    special_ids = set(pair.tok.all_special_ids) | set(range(128000, len(pair.tok)))
    rows, kv_err = [], {"special": [], "ordinary": []}
    for text in held:
        ids = pair.encode(text, MAX_TOKENS)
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

        # shuffled: the translated history in the WRONG ORDER. Permuting cache slots alone is a
        # no-op -- each key carries RoPE for its own position and attention is a set operation over
        # slots -- so strip RoPE, permute the content (BOS stays put as the attention sink), and
        # re-rotate at the original positions: same tokens, scrambled order.
        trans = tr.apply(src_cache)
        T = len(hist)
        pos = torch.arange(T, device=pair.device)
        gen = torch.Generator(device="cpu").manual_seed(0)
        perm = torch.cat([pos[:1], 1 + torch.randperm(T - 1, generator=gen).to(pair.device)])
        codec = pair.tgt_codec
        layers = []
        for li in range(tr.tgt_spec.n_layers):
            k, v = cache_layer(trans, li)
            k_content = codec.strip(k.float(), pos)[:, :, perm]
            layers.append((codec.apply(k_content, pos).to(k.dtype), v[:, :, perm]))
        shuffled = list_to_cache(layers, pair.tgt)
        shuf = _nll(pair, shuffled, len(hist), tail)

        # relative KV error by token class. NLL alone missed a translator that wrote noise into
        # every chat special token: averaged over history text it barely moved, while the answers
        # it conditioned degraded badly. The first T positions of tgt_cache are still the true
        # history (the cold NLL pass only appended to it). Position 0 is the target's own BOS.
        with torch.no_grad():
            err = torch.zeros(T, device=pair.device)
            for li in range(tr.tgt_spec.n_layers):
                for a, b in zip(cache_layer(trans, li), cache_layer(tgt_cache, li), strict=True):
                    a, b = a[0, :, :T].float(), b[0, :, :T].float()
                    err += (a - b).norm(dim=(0, 2)) / b.norm(dim=(0, 2)).clamp_min(1e-6)
            err = (err / (2 * tr.tgt_spec.n_layers)).cpu()
        for p in range(1, T):
            kv_err["special" if hist[p] in special_ids else "ordinary"].append(float(err[p]))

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
    kv = {k: (st.mean(v) if v else float("nan")) for k, v in kv_err.items()}
    print(
        f"[sanity] relative KV error  ordinary={kv['ordinary']:.3f} (n={len(kv_err['ordinary'])})  "
        f"special={kv['special']:.3f} (n={len(kv_err['special'])})"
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
    # chat special tokens must be translated, not noise; vacuous on plain-text held-out files
    if kv_err["special"]:
        assert kv["special"] < SPECIAL_MAX_REL_ERR, (
            f"special tokens are translated at relative KV error {kv['special']:.3f}, no better than "
            f"zeros: the fit never saw them. Calibrate on chat-format text (translate.stage_calib)."
        )
