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


def load_calib_texts(path: str | None, n: int | None, split: str = "train_sft") -> list[str]:
    """Calibration texts: a local JSONL (one {"text": ...} or {"messages": [...]} per line), or
    UltraChat, which is what Exp 3a calibrated on."""
    if path:
        import json as _json
        from pathlib import Path

        out = []
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            obj = _json.loads(line)
            out.append(obj["text"] if "text" in obj else "\n".join(m["content"] for m in obj["messages"]))
            if n and len(out) >= n:
                break
        return out
    try:
        from datasets import load_dataset
    except ImportError as e:
        raise SystemExit(
            "no --texts-jsonl given and `datasets` is not installed; install it or pass a local file"
        ) from e
    ds = load_dataset("HuggingFaceH4/ultrachat_200k", split=split, streaming=True)
    out = []
    for row in ds:
        out.append("\n".join(m["content"] for m in row["messages"]))
        if n and len(out) >= n:
            break
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default="translate_fit_primary")
    ap.add_argument("--texts-jsonl", default=None, help="local calibration texts instead of UltraChat")
    ap.add_argument("--n-texts", type=int, default=None)
    ap.add_argument("--max-len", type=int, default=2048)
    ap.add_argument("--mode", choices=("memory", "sharded"), default=None, help="override fit_mode")
    ap.add_argument("--estimate-only", action="store_true", help="print the memory budget and stop")
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    cfg = load_config(args.config)
    k = int(cfg.get_path("translator.k", 8))
    lam = float(cfg.get_path("translator.lambda", 0.01))
    mode = args.mode or cfg.get("fit_mode", "memory")
    src_slug, tgt_slug = resolve_pair(cfg["pair"])

    pair = ModelPair(src_slug, tgt_slug, load_models=not args.estimate_only)
    if args.estimate_only:
        # specs need the models; load one at a time just to read the architecture
        est = estimate_fit_memory(
            pair.spec("src"), pair.spec("tgt"), k, int(cfg.get("tokens_per_shard", 8192))
        )
        print(f"{src_slug} -> {tgt_slug}, k={k}: {format_memory(est)}")
        return 0

    rep = pair.warn_rope_mismatch()
    log.info("[fit] compat: %s", json.dumps(rep.to_dict()["notes"], indent=2))

    n_texts = args.n_texts or cfg.get_path("fit.max_conversations")
    texts = load_calib_texts(args.texts_jsonl, n_texts)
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
