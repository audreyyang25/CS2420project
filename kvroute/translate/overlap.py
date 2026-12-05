"""Does a translated cache point the target at the same first token? Top-k overlap with cold.

    python -m kvroute.translate.overlap --config labels_recompute_convfinqa --split dev --limit 30
    python -m kvroute.translate.overlap --config labels_primary_convqa --split dev --limit 15   # control

Written 2026-11-30 to answer a lab mate's 1B -> 3B result: with their (new, small, mismatched-KV)
map, a fully translated cache shared only 0-4 of the native 3B's top 64 first tokens on ConvFinQA,
and translated upgrades scored 0/30. Before anyone reads that as "translation fails", this measures
the same quantity with the project's own 3B -> 8B ridge translator.

For each turn t >= 1 of each conversation, the history is the benchmark's GOLD answers (as in their
audit and in the gap probe: the cache's fidelity is under test, not whose answers they are). The
target is handed that history under each condition, built by `LabelRunner.build_target_cache` --
the labeller's own code path, resident shared prefix included -- and its distribution over the
FIRST response token is compared with cold's:

  * overlap@k: |top-k(cond) & top-k(cold)|, out of k (their metric, k = 64);
  * top1: whether the argmax agrees with cold's;
  * kl: KL(p_cold || p_cond) at that one position, in nats.

`nohist` is the floor: an overlap the translated cache does not beat by much means the history
reached the target as noise. Reads both models and a GPU, so it is a diagnostic, not a labels/
stage; it writes one JSON (RunMeta + per-turn rows + summary) and nothing under kvroute/data/records.
"""

from __future__ import annotations

import argparse
import json
import logging
import statistics as st
from pathlib import Path

log = logging.getLogger("kvroute.translate.overlap")

DEFAULT_CONDITIONS = "translated,hybrid_64,hybrid_256,recompute_system,nohist"


def gold_history(conv, turn_idx: int) -> list[dict] | None:
    """The first `turn_idx` exchanges with gold answers, or None if one is missing."""
    hist: list[dict] = []
    for t in range(turn_idx):
        ref = conv.reference[t] if conv.reference else None
        if ref is None:
            return None
        hist += [conv.user_turns[t], ref]
    return hist


def compare(p_cold_logits, logits, k: int) -> dict:
    """Overlap@k, top-1 agreement and KL(cold || cond) of two first-token logit vectors."""
    import torch
    import torch.nn.functional as F

    a, b = p_cold_logits.float(), logits.float()
    top_a = set(torch.topk(a, k).indices.tolist())
    top_b = set(torch.topk(b, k).indices.tolist())
    la, lb = F.log_softmax(a, -1), F.log_softmax(b, -1)
    kl = float((la.exp() * (la - lb)).sum())
    return {"overlap": len(top_a & top_b), "top1": bool(a.argmax() == b.argmax()), "kl": max(kl, 0.0)}


def turn_overlap(runner, conv, turn_idx: int, history: list[dict], conditions: list[str], k: int) -> dict:
    """{condition: compare(...)} for one turn, plus `history_tokens`. Conditions that would be
    `cold` on this history (a hybrid_N with N >= H) or have no span to rebuild are left out."""
    import torch

    from kvroute.schema import is_translating_condition
    from kvroute.translate.pair import crop_cache

    hist_ids, prompt_ids = runner.split_prompt(conv, turn_idx, history)
    H = len(hist_ids)
    out: dict = {"history_tokens": H}

    def logits_for(cond, src_cache=None):
        return runner.build_target_cache(cond, hist_ids, prompt_ids, src_cache, conv, turn_idx, history)[0]

    with torch.no_grad():
        cold = logits_for("cold")
        src_cache = None
        if any(is_translating_condition(c) for c in conditions):
            _, src_cache, _ = runner._prefill(runner.pair.load("src"), hist_ids)
            src_cache = crop_cache(src_cache, H)
            if runner.tr is not None and runner.tr.src_codec is None:
                runner.tr.bind(runner.pair)
        for cond in conditions:
            try:
                # each handoff gets its own source cache: build_target_cache may extend it in place
                sc = None if src_cache is None else crop_cache(_copy_cache(src_cache), H)
                lg = logits_for(cond, sc)
            except (RuntimeError, ValueError) as e:  # hybrid_N >= H, or an empty segment
                log.info("[skip] %s turn %d %s: %s", conv.conv_id, turn_idx, cond, str(e)[:80])
                continue
            out[cond] = compare(cold, lg, k)
    return out


def _copy_cache(cache):
    import copy

    return copy.deepcopy(cache)


def summarise(rows: list[dict], conditions: list[str], k: int) -> list[dict]:
    """Per benchmark x condition: n, mean / median overlap@k, top-1 agreement, mean / median KL."""
    out = []
    for bench in sorted({r["benchmark"] for r in rows}):
        for cond in conditions:
            vals = [r[cond] for r in rows if r["benchmark"] == bench and cond in r]
            if not vals:
                continue
            ov = [v["overlap"] for v in vals]
            kl = [v["kl"] for v in vals]
            out.append(
                {
                    "benchmark": bench,
                    "condition": cond,
                    "n_turns": len(vals),
                    "n_conv": len({r["conv_id"] for r in rows if r["benchmark"] == bench and cond in r}),
                    f"overlap{k}_mean": st.mean(ov),
                    f"overlap{k}_median": st.median(ov),
                    f"overlap{k}_min": min(ov),
                    "top1_agree": st.mean(float(v["top1"]) for v in vals),
                    "kl_mean": st.mean(kl),
                    "kl_median": st.median(kl),
                }
            )
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default="labels_recompute_convfinqa")
    ap.add_argument("--split", default="dev")
    ap.add_argument("--limit", type=int, default=30, help="conversations per benchmark")
    ap.add_argument("--max-turns", type=int, default=6, help="turns per conversation, from turn 1")
    ap.add_argument("--conditions", default=DEFAULT_CONDITIONS, help="compared with cold; comma-separated")
    ap.add_argument("--k", type=int, default=64)
    ap.add_argument("--translator", default=None)
    ap.add_argument("--translator-offload", action="store_true")
    ap.add_argument("--out", default=None, help="JSON path (default: kvroute/data/diagnose/)")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    import torch

    from kvroute.bench.base import load_benchmark
    from kvroute.config import REPO, load_config
    from kvroute.labels.run import LabelRunner
    from kvroute.provenance import run_meta
    from kvroute.translate.pair import ModelPair, resolve_pair
    from kvroute.translate.ridge import RidgeTranslator

    cfg = load_config(args.config)
    conditions = [c.strip() for c in args.conditions.split(",") if c.strip() and c.strip() != "cold"]
    pair = ModelPair(*resolve_pair(cfg["pair"]))
    tr = RidgeTranslator.load(
        args.translator or cfg["translator_ckpt"], device=pair.device, offload=args.translator_offload
    ).bind(pair)
    runner = LabelRunner(pair, tr, shared_prefix_resident=bool(cfg.get("shared_prefix_resident", False)))
    torch.manual_seed(int(cfg["seed"]))

    rows: list[dict] = []
    for bench in cfg["benchmarks"]:
        for conv in load_benchmark(bench, split=args.split, limit=args.limit):
            for t in range(1, min(conv.n_turns, args.max_turns + 1)):
                hist = gold_history(conv, t)
                if hist is None:
                    continue
                r = turn_overlap(runner, conv, t, hist, conditions, args.k)
                rows.append({"benchmark": bench, "conv_id": conv.conv_id, "turn_idx": t, **r})
                if pair.device.type == "cuda":
                    torch.cuda.empty_cache()
            log.info("[overlap] %s: %d turns so far", conv.conv_id, len(rows))

    summary = summarise(rows, conditions, args.k)
    k = args.k
    print(f"\nfirst-token agreement with cold, gold history ({cfg['pair']}, split {args.split})")
    print(
        f"{'benchmark':10} {'condition':18} {'turns':>5} | {f'overlap@{k}':>10} {'median':>6} "
        f"{'min':>4} | {'top1':>5} | {'KL mean':>7} {'median':>7}"
    )
    for s in summary:
        print(
            f"{s['benchmark']:10} {s['condition']:18} {s['n_turns']:>5} | {s[f'overlap{k}_mean']:>10.1f} "
            f"{s[f'overlap{k}_median']:>6.0f} {s[f'overlap{k}_min']:>4} | {s['top1_agree']:>5.0%} | "
            f"{s['kl_mean']:>7.3f} {s['kl_median']:>7.3f}"
        )

    out = Path(args.out) if args.out else REPO / "kvroute/data/diagnose" / f"overlap_{cfg.name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    meta = run_meta(
        f"{cfg.name}.yaml",
        cfg.sha256,
        int(cfg["seed"]),
        notes=f"translate.overlap: split {args.split}, limit {args.limit}, max_turns {args.max_turns}, "
        f"k {k}, gold history, conditions {conditions}"
        + ("; translator offloaded" if args.translator_offload else ""),
    )
    out.write_text(json.dumps({"meta": meta.model_dump(), "summary": summary, "rows": rows}, indent=1))
    log.info("[done] %d turns -> %s", len(rows), out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
