"""CLI for fitting a translator from a config.

    python -m kvroute.translate.fit --config translate_fit_primary
    python -m kvroute.translate.fit --config translate_fit_secondary     # sharded, for the 70B

Picks `fit` or `fit_sharded` from the config's `fit_mode`, prints the memory estimate before
loading anything large, and writes the translator plus a RunMeta sidecar so the fit's provenance
travels with the weights (CLAUDE.md > Conventions).
"""

from __future__ import annotations

import argparse
import json
import logging

from kvroute.config import load_config
from kvroute.provenance import run_meta
from kvroute.translate.pair import ModelPair, resolve_pair
from kvroute.translate.ridge import estimate_fit_memory, fit, fit_sharded, format_memory

log = logging.getLogger("kvroute.translate.fit")


def load_calib_texts(
    path: str | None, n: int | None, split: str = "train_sft", seed: int | None = None
) -> list[str | list[dict]]:
    """Calibration texts: a local JSONL (one {"text": ...} or {"messages": [...]} per line), or
    UltraChat, which is what Exp 3a calibrated on.

    A {"messages": [...]} row is returned AS messages, and `ModelPair.encode` renders it with the
    target's chat template -- special tokens included. Joining the contents into plain text (what
    this did until 2026-11-17) left <|start_header_id|>, <|end_header_id|> and <|eot_id|> out of
    the fit entirely; the translator then reproduced them with relative KV error ~1.0 (no better
    than zeros) and CoQA's translated KL came out at ~1.0, worse than a text summary
    (`python -m kvroute.translate.diagnose`). Labelling histories are chat-formatted, so
    calibration must be too: stage with `python -m kvroute.translate.stage_calib`.

    With `seed`, the texts are shuffled before `n` is applied. The staged file is written in
    blocks -- 12,000 natural chats, then 4,000 concatenated long ones -- and the fit stops at
    `fit.max_tokens`, which an unshuffled read reaches inside the first block: the 3b -> 8b fit
    of 2026-11-14 never saw a long text. Shuffling keeps the file's mix in every prefix.
    """
    import random
    from collections import Counter

    out: list[str | list[dict]] = []
    kinds: list[str] = []
    if path:
        import json as _json
        from pathlib import Path

        for line in Path(path).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            obj = _json.loads(line)
            out.append(obj["messages"] if "messages" in obj else obj["text"])
            kinds.append(obj.get("kind", "unlabelled"))
            if n and seed is None and len(out) >= n:
                break
    else:
        try:
            from datasets import load_dataset
        except ImportError as e:
            raise SystemExit(
                "no --texts-jsonl given and `datasets` is not installed; install it or pass a local file"
            ) from e
        ds = load_dataset("HuggingFaceH4/ultrachat_200k", split=split, streaming=True)
        for row in ds:
            out.append(list(row["messages"]))
            kinds.append("natural")
            if n and len(out) >= n:
                break
    if seed is not None:
        order = list(range(len(out)))
        random.Random(seed).shuffle(order)
        out, kinds = [out[i] for i in order], [kinds[i] for i in order]
    if n:
        out, kinds = out[:n], kinds[:n]
    log.info("[fit] calibration mix: %s (shuffled=%s)", dict(Counter(kinds)), seed is not None)
    return out


GIB = 1024**3


def model_bytes(model) -> int:
    """Bytes of a loaded model's parameters and buffers."""
    return sum(t.numel() * t.element_size() for t in [*model.parameters(), *model.buffers()])


def fit_budget(est: dict, mode: str, src_bytes: int, tgt_bytes: int, stats_on_gpu: bool) -> dict:
    """What has to be resident on the model GPU, by phase, in GiB.

    `estimate_fit_memory` counts the statistics only, and per cache KIND. `memory` mode accumulates
    K and V together beside BOTH models, so its statistics are twice one kind's Gram + Cross;
    `sharded` holds one model and one kind at a time. Statistics moved off the GPU
    (`--stats-device cpu`) cost host RAM instead, which this reports separately.
    """
    one_kind = est["gram"] + est["cross"]
    if mode == "memory":
        stats = 2 * one_kind + est["batch"]
        models = src_bytes + tgt_bytes
    else:
        stats = one_kind + est["batch"]
        models = max(src_bytes, tgt_bytes)
    gpu = models + (stats if stats_on_gpu else 0)
    return {
        "models_gib": models / GIB,
        "stats_gib": stats / GIB,
        "gpu_gib": gpu / GIB,
        "host_gib": 0.0 if stats_on_gpu else stats / GIB,
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default="translate_fit_primary")
    ap.add_argument("--texts-jsonl", default=None, help="local calibration texts instead of UltraChat")
    ap.add_argument("--n-texts", type=int, default=None)
    ap.add_argument("--max-len", type=int, default=2048)
    ap.add_argument("--mode", choices=("memory", "sharded"), default=None, help="override fit_mode")
    ap.add_argument("--estimate-only", action="store_true", help="print the memory budget and stop")
    ap.add_argument(
        "--stats-device",
        default=None,
        help="where the moment statistics live (default: the models' GPU). 'cpu' keeps them in host "
        "RAM, so a pair that only just fits on its card can still be fitted. Same mathematics: the "
        "moments are fp32 either way. A property of the host, not of the experiment.",
    )
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    cfg = load_config(args.config)
    k = int(cfg.get_path("translator.k", 8))
    lam = float(cfg.get_path("translator.lambda", 0.01))
    mode = args.mode or cfg.get("fit_mode", "memory")
    src_slug, tgt_slug = resolve_pair(cfg["pair"])

    pair = ModelPair(src_slug, tgt_slug, load_models=not args.estimate_only)
    stats_device = args.stats_device
    stats_on_gpu = stats_device is None or str(stats_device).startswith("cuda")
    if args.estimate_only:
        # specs need the models; load one at a time just to read the architecture
        est = estimate_fit_memory(
            pair.spec("src"), pair.spec("tgt"), k, int(cfg.get("tokens_per_shard", 8192))
        )
        print(f"{src_slug} -> {tgt_slug}, k={k}: {format_memory(est)}  (statistics only, one kind)")
        b = fit_budget(est, mode, model_bytes(pair.load("src")), model_bytes(pair.load("tgt")), stats_on_gpu)
        where = "on the GPU" if stats_on_gpu else f"on {stats_device}"
        print(
            f"mode={mode}, statistics {where}: models {b['models_gib']:.1f} GiB + statistics "
            f"{b['stats_gib']:.1f} GiB -> GPU needs {b['gpu_gib']:.1f} GiB (+ activations, ~1-2 GiB)"
            + (f", host RAM {b['host_gib']:.1f} GiB" if b["host_gib"] else "")
        )
        import torch

        if torch.cuda.is_available():
            cap = torch.cuda.get_device_properties(0).total_memory / GIB
            verdict = "fits" if b["gpu_gib"] + 1.5 < cap else "DOES NOT FIT"
            print(f"GPU 0 has {cap:.1f} GiB: {verdict}")
        return 0

    rep = pair.warn_rope_mismatch()
    log.info("[fit] compat: %s", json.dumps(rep.to_dict()["notes"], indent=2))

    n_texts = args.n_texts or cfg.get_path("fit.max_conversations")
    texts = load_calib_texts(args.texts_jsonl, n_texts, seed=int(cfg["seed"]))
    log.info("[fit] %d calibration texts, mode=%s, k=%d, lambda=%g", len(texts), mode, k, lam)

    if mode == "sharded":
        tr = fit_sharded(
            pair,
            texts,
            k_src_layers=k,
            lam=lam,
            max_len=args.max_len,
            shard_dir=cfg.format(str(cfg.require("shard_dir"))),
            tokens_per_shard=int(cfg.get("tokens_per_shard", 8192)),
            keep_shards=bool(cfg.get("keep_shards", False)),
            max_tokens=cfg.get_path("fit.max_tokens"),
            stats_device=stats_device,
        )
    else:
        tr = fit(
            pair.src,
            pair.tgt,
            texts,
            k_src_layers=k,
            lam=lam,
            pair=pair,
            max_len=args.max_len,
            max_tokens=cfg.get_path("fit.max_tokens"),
            stats_device=stats_device,
        )

    out = args.out or cfg.out_path()
    tr.save(out)
    meta = run_meta(f"{cfg.name}.yaml", cfg.sha256, int(cfg["seed"]), notes=tr.summary())
    (out if hasattr(out, "write_text") else __import__("pathlib").Path(out)).joinpath(
        "run_meta.json"
    ).write_text(json.dumps(meta.model_dump(), indent=2))
    log.info("[fit] wrote %s", out)
    print(tr.summary())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
