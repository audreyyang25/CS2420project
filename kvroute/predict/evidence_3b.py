"""Read the 3B: the question's attention to each document unit, and their hidden states.

    python -m kvroute.predict.evidence_3b extract --config evidence_3b_probe --split train
    python -m kvroute.predict.evidence_3b extract --config evidence_3b_probe --split dev --limit 20

Written 2026-12-01 (TODO #4, #5; design: docs/superpowers/specs/2026-12-01-evidence-3b-probe-design.md).
The annotated evidence beats recency by 6-13 points when it is the part of a translated cache that
gets recomputed, but it has to be predicted from the question. At switch time the source model (the
3B) holds an exact cache of the history, so prefilling just this turn's question on it is cheap. This
records what that prefill sees.

One forward pass per conversation: the system message (instruction + document), then every question
with the gold answer between them. The model is causal, so question t's tokens see the document and
the earlier turns but never their own answer: every turn's signals come from the one pass. Stored
per conversation (`<out>/<split>/<benchmark>/<conv>.npz`):
  attn[t, u, layer, head]   question t's attention mass on unit u: summed over the unit's tokens,
                            averaged over the question's tokens; every decoder layer and head
  h_unit[u, k, :]           the unit's mean hidden state at `layers[k]`
  h_q[t, k, :]              the question's mean hidden state at `layers[k]`
  unit_tokens, units, n_tokens, layers, conv_id
Rendering pins the chat template's date (`date_string`, from the config): Llama 3.2 otherwise
stamps today's date into the system header, so spans would shift at midnight and features would
depend on the day they were extracted.
The base model runs (`model.model`), not the LM head: no logits over the vocabulary at every position.
Only document units are scored: the instruction, the template's special tokens and the dialogue
never are, so the attention sinks RaReCache blames for cross-model attention failing are left out.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import random
import re
import time
from pathlib import Path

import numpy as np

from kvroute.predict.evidence import _gold, question_text, units

log = logging.getLogger("kvroute.predict.evidence_3b")

SENTINEL = " §"  # appended to a question to find where its tokens end


def _lcp(a: list[int], b: list[int]) -> int:
    n = min(len(a), len(b))
    return next((i for i in range(n) if a[i] != b[i]), n)


def safe_name(conv_id: str) -> str:
    """A filename for `conv_id` (ConvFinQA ids hold slashes), kept unique by a hash suffix."""
    stem = re.sub(r"[^A-Za-z0-9_.-]", "_", conv_id)[:80]
    return stem + "-" + hashlib.sha1(conv_id.encode()).hexdigest()[:8]


def gold_messages(conv) -> list[dict]:
    """The system message, then every question with its gold answer after it, except the last
    answer: no question follows it, so it could only cost tokens."""
    msgs = [{"role": "system", "content": conv.system}] if conv.system else []
    for t in range(conv.n_turns):
        msgs.append({"role": "user", "content": question_text(conv.user_turns[t])})
        if t < conv.n_turns - 1:
            msgs.append({"role": "assistant", "content": _gold(conv, t) or ""})
    return msgs


def message_spans(
    tok, conv, msgs: list[dict], date_string: str | None = None
) -> tuple[list[int], list[tuple[int, int]], list[tuple[int, int]]]:
    """(ids, unit spans, question spans) for any rendering of `conv`: `msgs` is the system message
    followed by user/assistant messages (`gold_messages`, or `conv.prompt_messages(t, history)` in
    the labelling harness). `ids` is `msgs` rendered without a generation prompt; unit spans are the
    [a, b) positions of every document unit (`predict.evidence.units`); question spans are one
    [a, b) per user message's content, in order.

    Boundaries are found as `LabelRunner.system_char_pos` finds them: the longest common token
    prefix of the full rendering and a rendering cut at the boundary, so a BPE merge across a
    boundary moves it by one token instead of misaligning it. A question ends where its rendering
    and the same question followed by a sentinel part."""
    from kvroute.translate.pair import chat_token_ids

    kw = {} if date_string is None else {"date_string": date_string}
    ids = chat_token_ids(tok, msgs, **kw)

    def render_system(text: str) -> list[int]:
        return chat_token_ids(tok, [{"role": "system", "content": text}], **kw)

    def at(c: int) -> int:
        return _lcp(render_system(conv.system[:c]), ids)

    # where the system message's content ends: without this cap, a unit that ends the document
    # would run on through its end-of-turn token, an attention sink
    content_end = _lcp(render_system(conv.system), render_system(conv.system + SENTINEL))
    uspans = []
    for c0, c1 in units(conv):
        a = min(at(c0), content_end - 1)
        uspans.append((a, max(min(at(c1), content_end), a + 1)))
    qspans = []
    for i, m in enumerate(msgs):
        if m.get("role") != "user":
            continue
        prefix, q = msgs[:i], m["content"]
        a = _lcp(chat_token_ids(tok, [*prefix, {"role": "user", "content": ""}], **kw), ids)
        b = _lcp(
            chat_token_ids(tok, [*prefix, {"role": "user", "content": q}], **kw),
            chat_token_ids(tok, [*prefix, {"role": "user", "content": q + SENTINEL}], **kw),
        )
        qspans.append((a, max(b, a + 1)))
    return ids, uspans, qspans


def token_spans(
    tok, conv, date_string: str | None = None
) -> tuple[list[int], list[tuple[int, int]], list[tuple[int, int]]]:
    """(ids, unit spans, question spans) of the gold rendering (`gold_messages`); see
    `message_spans`."""
    return message_spans(tok, conv, gold_messages(conv), date_string)


def _needs_attn_flag() -> bool:
    """transformers 4.x returns eager attention weights only when asked; 5.x always returns them,
    and asking would also make the model keep every layer's full matrix."""
    import transformers

    return int(transformers.__version__.split(".")[0]) < 5


def extract_conversation(
    model, tok, conv, layers: tuple[int, ...], date_string: str | None = None
) -> dict[str, np.ndarray]:
    """One forward pass over `conv`'s gold rendering; see the module docstring for what is kept.

    Full attention for every layer would not fit beside a 3B in 16 GB, so a forward hook on each
    attention module reduces its weights to question x unit masses as they are produced and hands
    `None` on in their place."""
    import torch

    ids, uspans, qspans = token_spans(tok, conv, date_string)
    dev = next(model.parameters()).device
    L, U, T = len(ids), len(uspans), len(qspans)
    M = torch.zeros(L, U, device=dev)
    for u, (a, b) in enumerate(uspans):
        M[a:b, u] = 1.0
    qrows = torch.tensor([i for a, b in qspans for i in range(a, b)], device=dev)
    Q = torch.zeros(T, len(qrows), device=dev)
    k = 0
    for t, (a, b) in enumerate(qspans):
        Q[t, k : k + b - a] = 1.0 / (b - a)
        k += b - a

    masses: list[torch.Tensor] = []

    def hook(_module, _args, out):
        w = out[1]
        if w is None:
            raise RuntimeError("no attention weights: load the model with attn_implementation='eager'")
        rows = w[0].index_select(1, qrows).float()  # [H, nq, L]
        masses.append(torch.einsum("tq,hqu->tuh", Q, rows @ M).cpu())
        return (out[0], None, *out[2:])

    handles = [layer.self_attn.register_forward_hook(hook) for layer in model.model.layers]
    try:
        with torch.no_grad():
            kw = {"output_attentions": True} if _needs_attn_flag() else {}
            out = model.model(
                torch.tensor([ids], device=dev), output_hidden_states=True, use_cache=False, **kw
            )
    finally:
        for h in handles:
            h.remove()

    Mn = M / M.sum(0, keepdim=True)
    hs = out.hidden_states
    h_unit = torch.stack([Mn.T @ hs[li][0].float() for li in layers], dim=1)
    h_q = torch.stack([Q @ hs[li][0].float().index_select(0, qrows) for li in layers], dim=1)
    return {
        "attn": torch.stack(masses, dim=2).numpy().astype(np.float16),
        "h_unit": h_unit.cpu().numpy().astype(np.float16),
        "h_q": h_q.cpu().numpy().astype(np.float16),
        "unit_tokens": M.sum(0).cpu().numpy().astype(np.int32),
        "units": np.asarray(units(conv), dtype=np.int64).reshape(-1, 2),
        "n_tokens": np.int64(L),
        "layers": np.asarray(layers, dtype=np.int64),
    }


def _load(bench: str, split: str) -> list:
    import kvroute.bench  # noqa: F401  (registers the adapters)
    from kvroute.bench.base import load_benchmark

    return list(load_benchmark(bench, split=split))


def select_convs(bench: str, split: str, limit: int | None, seed: int) -> list:
    """The split's conversations; with `limit`, a seeded sample of that many, in conv_id order."""
    return _select(_load(bench, split), bench, split, limit, seed)


def _select(convs: list, bench: str, split: str, limit: int | None, seed: int) -> list:
    if limit is not None and limit < len(convs):
        convs = random.Random(f"{seed}|{bench}|{split}").sample(convs, limit)
    return sorted(convs, key=lambda c: c.conv_id)


def _write_json_atomic(path: Path, obj) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=0))
    os.replace(tmp, path)


def feature_dir(cfg, split: str, bench: str) -> Path:
    return Path(cfg["out"]) / split / bench


def load_model(name: str, dtype: str = "bfloat16"):
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dev = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
    key = "dtype" if int(transformers.__version__.split(".")[0]) >= 5 else "torch_dtype"
    model = AutoModelForCausalLM.from_pretrained(
        name, attn_implementation="eager", **{key: getattr(torch, dtype)}
    )
    return model.to(dev).eval(), AutoTokenizer.from_pretrained(name)


def extract_split(
    model,
    tok,
    cfg,
    split: str,
    benchmarks: list[str],
    limit: int | None,
    provenance: dict | None = None,
) -> dict:
    """Extract every selected conversation not already on disk. Train is sampled to `train_limit`
    unless `limit` is given; dev is used in full unless `limit` is given."""
    from kvroute.translate.pair import chat_token_ids

    if limit is None and split == "train":
        limit = cfg["train_limit"]
    layers = tuple(int(x) for x in cfg["layers"])
    date_string = cfg.get("date_string")
    date_kw = {} if date_string is None else {"date_string": date_string}
    stats = {}
    for bench in benchmarks:
        d = feature_dir(cfg, split, bench)
        d.mkdir(parents=True, exist_ok=True)
        for stale in d.glob("*.tmp.npz"):  # a crash between savez and rename
            stale.unlink()
        skip_path = d / "_skipped.json"
        skips = json.loads(skip_path.read_text()) if skip_path.exists() else []
        skipped_ids = {s[0] for s in skips}
        all_convs = _load(bench, split)
        convs = _select(all_convs, bench, split, limit, int(cfg["seed"]))
        done, t0 = 0, time.perf_counter()
        for conv in convs:
            p = d / f"{safe_name(conv.conv_id)}.npz"
            if p.exists() or conv.conv_id in skipped_ids:
                continue
            n = len(chat_token_ids(tok, gold_messages(conv), **date_kw))
            reason = "no units" if not units(conv) else f"{n} tokens" if n > cfg["max_tokens"] else None
            if reason:
                skips.append([conv.conv_id, reason])
                skipped_ids.add(conv.conv_id)
                _write_json_atomic(skip_path, skips)
                continue
            arrays = extract_conversation(model, tok, conv, layers, date_string)
            tmp = p.with_name(p.stem + ".tmp.npz")
            prov = {}
            if provenance is not None:
                prov = {
                    "git_sha": np.str_(provenance["git_sha"]),
                    "git_dirty": np.bool_(provenance["git_dirty"]),
                    "config_sha256": np.str_(provenance["config_sha256"]),
                }
            np.savez(tmp, conv_id=np.str_(conv.conv_id), **prov, **arrays)
            os.replace(tmp, p)
            done += 1
            if done % 25 == 0:
                rate = (time.perf_counter() - t0) / done
                log.info("[evidence_3b] %s/%s: %d done, %.2f s/conv", split, bench, done, rate)
        secs = time.perf_counter() - t0
        stats[bench] = {
            "done": done,
            "skipped": len(skips),
            "seconds": round(secs, 1),
            "sec_per_conv": round(secs / done, 3) if done else None,
            "n_split": len(all_convs),
        }
        log.info("[evidence_3b] %s/%s: %s", split, bench, stats[bench])
    return stats


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("extract", help="one forward pass per conversation; resumes")
    e.add_argument("--config", default="evidence_3b_probe")
    e.add_argument("--split", required=True, choices=["train", "dev", "test"])
    e.add_argument("--limit", type=int, default=None, help="conversations per benchmark (seeded sample)")
    e.add_argument("--benchmarks", default=None, help="comma-separated; default: the config's")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    from kvroute.config import load_config
    from kvroute.provenance import run_meta

    cfg = load_config(args.config)  # `out` is repo-relative: run from the worktree root
    benches = args.benchmarks.split(",") if args.benchmarks else list(cfg["benchmarks"])
    meta = run_meta(
        cfg.name, cfg.sha256, int(cfg["seed"]), notes=f"evidence_3b extract {args.split}"
    ).model_dump()
    runs = Path(cfg["out"]) / "_runs.jsonl"
    runs.parent.mkdir(parents=True, exist_ok=True)
    with open(runs, "a") as f:
        f.write(json.dumps({"meta": meta, "split": args.split, "limit": args.limit, "event": "start"}) + "\n")
    provenance = {
        "git_sha": meta["git_sha"],
        "git_dirty": meta["git_dirty"],
        "config_sha256": cfg.sha256,
    }
    model, tok = load_model(cfg["model"], cfg.get("dtype", "bfloat16"))
    stats = extract_split(model, tok, cfg, args.split, benches, args.limit, provenance)
    for bench, s in stats.items():
        if s["sec_per_conv"]:
            todo = s["n_split"] if args.split != "train" else min(s["n_split"], cfg["train_limit"])
            log.info(
                "[evidence_3b] %s: full %s projected at %.1f h",
                bench,
                args.split,
                todo * s["sec_per_conv"] / 3600,
            )
    with open(runs, "a") as f:
        f.write(json.dumps({"event": "end", "split": args.split, "limit": args.limit, "stats": stats}) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
