"""Where does a translator lose quality? Same histories, two formats, error by token class.

    python -m kvroute.translate.diagnose --config labels_primary_convqa --translator-offload

Written after the first CoQA/QuAC labelling run (2026-11-17): the sanity test (UltraChat as plain
text) put translated within 1.1% of cold in next-token NLL, while labelling (chat-formatted
histories) measured KL to cold of ~1.0 on CoQA -- worse than the text summary. The calibration
texts are plain text, so the fit never saw the chat template's special tokens
(<|start_header_id|>, <|eot_id|>, ...). This takes real benchmark histories and, for each one,
both as the chat template renders it and as plain text the way calibration saw it, reports:

  * relative KV error, translated vs the target's true cache, for special and ordinary tokens;
  * the sanity test's measure: target NLL of the history's second half, from a translated vs a
    cold first half.

Plain text near the sanity test's ~1% and chat far above it, with the error concentrated on
special tokens, means the calibration distribution is the cause, and the fix is to calibrate on
chat-templated text. Reads a model and a GPU, so it is a diagnostic, not a labels/ stage: it writes
nothing under kvroute/data.
"""

from __future__ import annotations

import argparse
import logging
import statistics as st

log = logging.getLogger("kvroute.translate.diagnose")


def _history(conv, depth: int) -> list[dict]:
    """System + the first `depth` turns, gold answers standing in for the source's (the cache's
    format is what is under test, not whose answers they are)."""
    msgs = [{"role": "system", "content": conv.system}] if conv.system else []
    for t in range(min(depth, conv.n_turns)):
        msgs.append(conv.user_turns[t])
        ref = conv.reference[t] if conv.reference else None
        msgs.append(ref if ref is not None else {"role": "assistant", "content": ""})
    return msgs


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default="labels_primary_convqa")
    ap.add_argument("--split", default="train")
    ap.add_argument("--limit", type=int, default=3, help="conversations per benchmark")
    ap.add_argument("--depth", type=int, default=5, help="turns of history")
    ap.add_argument("--translator", default=None)
    ap.add_argument("--translator-offload", action="store_true")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(message)s")

    import torch
    import torch.nn.functional as F
    from kvtransfer.hf import cache_layer, forward_with_cache

    from kvroute.bench.base import load_benchmark
    from kvroute.config import load_config
    from kvroute.translate.pair import ModelPair, chat_token_ids, resolve_pair
    from kvroute.translate.ridge import RidgeTranslator

    cfg = load_config(args.config)
    pair = ModelPair(*resolve_pair(cfg["pair"]))
    tr = RidgeTranslator.load(
        args.translator or cfg["translator_ckpt"], device=pair.device, offload=args.translator_offload
    ).bind(pair)
    tok, dev = pair.tok, pair.device
    special = set(tok.all_special_ids) | {i for i in range(128000, len(tok))}

    @torch.no_grad()
    def kv_errors(ids):
        x = torch.tensor([ids], device=dev)
        src = pair.src(input_ids=x, use_cache=True, logits_to_keep=1).past_key_values
        true = pair.tgt(input_ids=x, use_cache=True, logits_to_keep=1).past_key_values
        hat = tr.apply(src)
        err = {"K": torch.zeros(len(ids), device=dev), "V": torch.zeros(len(ids), device=dev)}
        for li in range(tr.tgt_spec.n_layers):
            for kind, a, b in zip("KV", cache_layer(hat, li), cache_layer(true, li), strict=True):
                a, b = a[0].float(), b[0].float()  # [heads, T, d]
                err[kind] += ((a - b).norm(dim=(0, 2)) / b.norm(dim=(0, 2)).clamp_min(1e-6)).to(dev)
        n = tr.tgt_spec.n_layers
        return {k: (v / n).cpu() for k, v in err.items()}

    @torch.no_grad()
    def half_nll(ids):
        h = len(ids) // 2
        tail = torch.tensor([ids[h:]], device=dev)
        x = torch.tensor([ids[:h]], device=dev)
        out = {}
        cold = pair.tgt(input_ids=x, use_cache=True, logits_to_keep=1).past_key_values
        src = pair.src(input_ids=x, use_cache=True, logits_to_keep=1).past_key_values
        for name, cache in (("cold", cold), ("translated", tr.apply(src))):
            logits = forward_with_cache(pair.tgt, cache, tail, past_len=h).logits[0].float()
            lp = F.log_softmax(logits, -1)
            out[name] = float(-lp[:-1].gather(1, tail[0, 1:, None])[:, 0].mean())
        return out

    rows = {"chat": [], "plain": []}
    worst = []
    for bench in cfg["benchmarks"]:
        for conv in load_benchmark(bench, split=args.split, limit=args.limit):
            msgs = _history(conv, args.depth)
            variants = {
                "chat": chat_token_ids(tok, msgs),
                "plain": pair.encode("\n".join(m["content"] for m in msgs)),
            }
            for fmt, ids in variants.items():
                e = kv_errors(ids)
                nll = half_nll(ids)
                is_sp = torch.tensor([i in special for i in ids])
                is_sp[0] = False  # BOS: replaced by the target's own, never translated
                ordinary = ~is_sp
                ordinary[0] = False
                row = {
                    "bench": bench,
                    "T": len(ids),
                    "n_special": int(is_sp.sum()),
                    "nll_rel": (nll["translated"] - nll["cold"]) / nll["cold"],
                }
                for kind in "KV":
                    row[f"{kind}_ord"] = float(e[kind][ordinary].mean())
                    row[f"{kind}_sp"] = float(e[kind][is_sp].mean()) if is_sp.any() else float("nan")
                rows[fmt].append(row)
                if fmt == "chat":
                    for p in e["V"].argsort(descending=True)[:3].tolist():
                        if p:
                            worst.append((float(e["V"][p]), bench, p, tok.decode([ids[p]])))
                torch.cuda.empty_cache()

    def m(xs):
        xs = [x for x in xs if x == x]
        return st.mean(xs) if xs else float("nan")

    print("\nrelative KV error (translated vs true target cache), mean over layers and positions")
    print(
        f"{'format':6} {'n':>2} {'T':>5} {'#sp':>4} | {'K ord':>6} {'K spec':>6} | "
        f"{'V ord':>6} {'V spec':>6} | "
        f"{'NLL 2nd half vs cold':>20}"
    )
    for fmt, rs in rows.items():
        for bench in cfg["benchmarks"]:
            r = [x for x in rs if x["bench"] == bench]
            if not r:
                continue
            print(
                f"{fmt:6} {len(r):>2} {m([x['T'] for x in r]):>5.0f} "
                f"{m([x['n_special'] for x in r]):>4.0f} | "
                f"{m([x['K_ord'] for x in r]):>6.3f} {m([x['K_sp'] for x in r]):>6.3f} | "
                f"{m([x['V_ord'] for x in r]):>6.3f} {m([x['V_sp'] for x in r]):>6.3f} | "
                f"{m([x['nll_rel'] for x in r]):>+19.1%}  [{bench}]"
            )
    print("\nworst-translated positions in chat format (V error, token):")
    for err, bench, p, s in sorted(worst, reverse=True)[:12]:
        print(f"  {err:6.3f}  {bench:5} pos {p:>5}  {s!r}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
