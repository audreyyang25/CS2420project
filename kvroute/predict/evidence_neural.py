"""Evidence rankers that read the words: TODO.md predictors #2 and #3, scored offline.

    python -m kvroute.predict.evidence_neural --out archive/preliminary/results/evidence_neural_dev

Written 2026-12-02. The boosted trees of `predict/evidence_model.py` (predictor #1) rank a
document's units (sentences, table rows) from BM25 scores and positions; they never read the words.
This adds two rankers that do, and scores them the same way, against the same annotations:

  #2  the same trees, with two more groups of features per unit:
        dense_*  cosine between a sentence embedding of the unit and of the query (bge-small)
        xzs_*    a zero-shot cross-encoder's relevance score (ms-marco MiniLM), query = context
  #3  that cross-encoder FINE-TUNED on the train split's annotations, one per benchmark, reading
      (previous question, previous answer, this question) against the unit. Ranked by its score
      alone, and also given to the trees as a feature (`xft_*`).

A feature that is itself a trained model must not be scored on the conversations it trained on, or
the trees learn to trust it too much. So the train split is cut in two by a hash of the conv_id:
part A fine-tunes the cross-encoder, part B fits every set of trees (the cross-encoder scores B as
held-out data). `trees_full` (Audrey's model, all of train) is reported beside `trees_B` (the same
features, B only) so the cost of the smaller training set is visible; gains are paired against
`trees_B`.

As in `evidence_model`, the "previous assistant message" is the previous turn's GOLD answer, an
optimistic proxy for the model's own answer, and QuAC's evidence is its answer span: read QuAC as an
upper bound. Nothing here reads this turn's answer or an annotation as an input.

Runs on a laptop (MPS or CPU) or a GPU. Model scores are cached under `--cache`, so a rerun only
refits the trees. Needs torch and transformers; the CPU tests cover the parts that need neither.
"""

from __future__ import annotations

import argparse
import functools
import hashlib
import json
import logging
import time
from pathlib import Path

from kvroute.predict.evidence import _chars, _gold, question_text, score, take, units
from kvroute.predict.evidence_model import BENCHMARKS, DEFAULT_PATH, turn_features

log = logging.getLogger("kvroute.predict.evidence_neural")

DENSE = "BAAI/bge-small-en-v1.5"
DENSE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
XENC = "cross-encoder/ms-marco-MiniLM-L-6-v2"
MAX_ANSWER_CHARS = 300  # of the previous answer, in a query (QuAC's spans can be whole sentences)
MULTS = (1.0, 4.0)


# ------------------------------------------------------------------------------------- the rows


def part(conv_id: str) -> str:
    """'A' or 'B': a fixed half of the train split, by a hash of the conversation id."""
    return "AB"[hashlib.sha1(conv_id.encode()).digest()[0] & 1]


def capped(convs, n: int | None):
    """The first `n` conversations in hash order: a seeded sample that does not depend on file order."""
    convs = sorted(convs, key=lambda c: hashlib.sha1(c.conv_id.encode()).hexdigest())
    return convs if n is None else convs[:n]


def queries(conv, t: int, last_answer: str | None) -> dict:
    """This turn's query in the forms the scorers read. Known before the answer."""
    q = question_text(conv.user_turns[t]).strip()
    prevq = question_text(conv.user_turns[t - 1]).strip() if t else ""
    preva = (last_answer or "").strip()[:MAX_ANSWER_CHARS]
    return {
        "q": q,
        "ctx": " ".join(x for x in (prevq, preva, q) if x),
        "tagged": f"previous question: {prevq} previous answer: {preva} question: {q}",
    }


def collect(convs, with_answer: bool = True) -> dict:
    """One row per (turn with evidence, unit), as `evidence_model.dataset`, plus the texts.

    Returns `turns` (one dict per turn: conv, t, units, evidence, queries, row slice) and the
    flat per-row lists `X` (the trees' features), `y`, `text`, `turn` (index into `turns`)."""
    from kvroute.predict.evidence import BM25, words

    turns, X, y, text, turn = [], [], [], [], []
    for conv in convs:
        ev_all = conv.meta.get("evidence") or []
        us = units(conv)
        if not us:
            continue
        uw = [words(conv.system[a:b]) for a, b in us]
        bm = BM25(uw)
        utext = [conv.system[a:b] for a, b in us]
        for t in range(1, conv.n_turns):
            ev = ev_all[t] if t < len(ev_all) else []
            if not ev:
                continue
            last = _gold(conv, t - 1) if with_answer else None
            evc = _chars(ev)
            start = len(y)
            X += turn_features(conv, t, last, us, bm, uw)
            y += [int(bool(_chars([u]) & evc)) for u in us]
            text += utext
            turn += [len(turns)] * len(us)
            turns.append(
                {
                    "conv": conv,
                    "t": t,
                    "units": us,
                    "evidence": ev,
                    "queries": queries(conv, t, last),
                    "rows": (start, len(y)),
                }
            )
    return {"turns": turns, "X": X, "y": y, "text": text, "turn": turn}


def group_features(scores, turn):
    """Three columns per score: raw, its distance below the turn's best, and its rank percentile
    within the turn (1 = best). A unit's rank among its turn's units is what a selector uses, and
    trees cannot derive it from one row."""
    import numpy as np

    s = np.asarray(scores, dtype=np.float64)
    turn = np.asarray(turn)
    out = np.zeros((len(s), 3))
    out[:, 0] = s
    order = np.argsort(turn, kind="stable")
    bounds = np.flatnonzero(np.diff(turn[order])) + 1
    for idx in np.split(order, bounds):
        v = s[idx]
        out[idx, 1] = v - v.max()
        ranks = np.searchsorted(np.sort(v), v, side="left")
        out[idx, 2] = ranks / max(1, len(v) - 1)
    return out


# ---------------------------------------------------------------------------------- the scorers


def device():
    import torch

    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _batches(n: int, size: int, order=None):
    idx = list(range(n)) if order is None else list(order)
    for i in range(0, n, size):
        yield idx[i : i + size]


def _from_pretrained(kind: str, name: str):
    """(tokenizer, model) for a dense encoder (`kind="encoder"`) or a cross-encoder (`"cross"`)."""
    from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(name)
    cls = AutoModel if kind == "encoder" else AutoModelForSequenceClassification
    return tok, cls.from_pretrained(name)


@functools.cache
def load_encoder(name: str):
    """(tokenizer, model, device) for a dense encoder, loaded once per process and name."""
    tok, model = _from_pretrained("encoder", name)
    dev = device()
    return tok, model.to(dev).eval() if hasattr(model, "to") else model, dev


@functools.cache
def load_cross(model: str):
    """(tokenizer, model, device) for a cross-encoder (a hub name or a saved folder), loaded once."""
    tok, net = _from_pretrained("cross", model)
    dev = device()
    return tok, net.to(dev).eval() if hasattr(net, "to") else net, dev


def embed(texts: list[str], model_name: str = DENSE, batch: int = 256):
    """L2-normalised CLS embeddings, one row per text in input order (each distinct text once)."""
    import numpy as np
    import torch

    tok, model, dev = load_encoder(model_name)
    uniq = sorted(set(texts), key=len)
    vecs = {}
    with torch.no_grad():
        for ids in _batches(len(uniq), batch):
            enc = tok(
                [uniq[i] for i in ids], truncation=True, max_length=192, padding=True, return_tensors="pt"
            )
            h = model(**enc.to(dev)).last_hidden_state[:, 0]
            h = torch.nn.functional.normalize(h.float(), dim=-1).cpu().numpy()
            for i, v in zip(ids, h, strict=True):
                vecs[uniq[i]] = v
    if not texts:
        return np.zeros((0, 0), dtype=np.float32)
    return np.stack([vecs[t] for t in texts]).astype(np.float32)


def cross_scores(model: str, left: list[str], right: list[str], batch: int = 256, max_length: int = 192):
    """A cross-encoder's logit for every (left[i], right[i]) pair, in input order."""
    import numpy as np
    import torch

    tok, net, dev = load_cross(model)
    order = sorted(range(len(left)), key=lambda i: len(left[i]) + len(right[i]))
    out = np.empty(len(left), dtype=np.float32)
    t0 = time.time()
    with torch.no_grad():
        for k, ids in enumerate(_batches(len(order), batch, order)):
            enc = tok(
                [left[i] for i in ids],
                [right[i] for i in ids],
                truncation="longest_first",
                max_length=max_length,
                padding=True,
                return_tensors="pt",
            )
            out[ids] = net(**enc.to(dev)).logits.float().squeeze(-1).cpu().numpy()
            if k % 200 == 0 and k:
                rate = (k * batch) / (time.time() - t0)
                log.info("[neural]   scored %d / %d rows (%.0f/s)", k * batch, len(order), rate)
    return out


def dense_scores(data: dict, model_name: str = DENSE, batch: int = 256) -> dict:
    """Cosine of each unit's embedding with the embedding of `q` and of `ctx`. Units are embedded
    once per distinct text, queries once per turn."""
    import numpy as np

    uv = embed(data["text"], model_name, batch)
    out = {}
    for key in ("q", "ctx"):
        qs = [DENSE_QUERY_PREFIX + t["queries"][key] for t in data["turns"]]
        qv = embed(qs, model_name, batch)
        s = np.empty(len(data["text"]), dtype=np.float32)
        for k, t in enumerate(data["turns"]):
            a, b = t["rows"]
            s[a:b] = uv[a:b] @ qv[k]
        out[key] = s
    return out


def _pairs(data: dict, key: str) -> tuple[list[str], list[str]]:
    left = [data["turns"][i]["queries"][key] for i in data["turn"]]
    return left, data["text"]


def xenc_scores(data: dict, model, key: str, batch: int = 256, max_length: int = 192):
    """A cross-encoder's logit for every (query, unit) row. `model` is a name or a saved folder."""
    left, right = _pairs(data, key)
    return cross_scores(str(model), left, right, batch, max_length)


def finetune(
    data: dict,
    out_dir,
    base: str = XENC,
    key: str = "tagged",
    negatives: int = 8,
    epochs: int = 2,
    lr: float = 2e-5,
    batch: int = 32,
    max_length: int = 192,
    seed: int = 0,
) -> None:
    """Fine-tune the cross-encoder on (query, unit) -> the unit overlaps the evidence. Every
    positive, and up to `negatives` random other units of the same turn, redrawn each epoch."""
    import random

    import torch
    from transformers import (
        AutoModelForSequenceClassification,
        AutoTokenizer,
        get_linear_schedule_with_warmup,
    )

    torch.manual_seed(seed)
    rng = random.Random(seed)
    dev = device()
    tok = AutoTokenizer.from_pretrained(base)
    net = AutoModelForSequenceClassification.from_pretrained(base, num_labels=1).to(dev).train()
    left, right = _pairs(data, key)
    y = data["y"]

    def sample() -> list[int]:
        rows = []
        for t in data["turns"]:
            a, b = t["rows"]
            pos = [i for i in range(a, b) if y[i]]
            neg = [i for i in range(a, b) if not y[i]]
            rows += pos + rng.sample(neg, min(len(neg), negatives))
        rng.shuffle(rows)
        return rows

    steps = epochs * (len(sample()) // batch + 1)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.01)
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)
    loss_fn = torch.nn.BCEWithLogitsLoss()
    step, t0, running = 0, time.time(), 0.0
    for _ in range(epochs):
        rows = sample()
        for ids in _batches(len(rows), batch, rows):
            enc = tok(
                [left[i] for i in ids],
                [right[i] for i in ids],
                truncation="longest_first",
                max_length=max_length,
                padding=True,
                return_tensors="pt",
            )
            target = torch.tensor([float(y[i]) for i in ids], device=dev)
            loss = loss_fn(net(**enc.to(dev)).logits.squeeze(-1), target)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad()
            running += loss.item()
            step += 1
            if step % 500 == 0:
                rate = step / (time.time() - t0)
                avg = running / 500
                log.info("[neural]   step %d / %d  loss %.4f  (%.1f steps/s)", step, steps, avg, rate)
                running = 0.0
    _save_finetuned(net, tok, out_dir)


def _save_finetuned(net, tok, out_dir) -> None:
    """Write a fine-tuned cross-encoder folder, then drop the cached copy: `load_cross` is keyed by
    the folder path, so a process that had loaded that folder before would keep the old weights."""
    net.save_pretrained(out_dir)
    tok.save_pretrained(out_dir)
    load_cross.cache_clear()


# -------------------------------------------------------------------------------------- scoring


def evaluate(data: dict, rankers: dict, mults=MULTS) -> list[dict]:
    """Per turn: top-1 and coverage of each ranker's ordering, exactly as `evidence_model.evaluate`
    scores them. `rankers` maps a name to one score per row (higher = more likely evidence)."""
    rows = []
    for t in data["turns"]:
        a, b = t["rows"]
        us, ev = t["units"], t["evidence"]
        evc = _chars(ev)
        conv = t["conv"]
        row = {"benchmark": conv.benchmark, "conv_id": conv.conv_id, "turn_idx": t["t"]}
        for name, s in rankers.items():
            v = s[a:b]
            order = [us[i] for i in sorted(range(len(us)), key=lambda i: (-v[i], i))]
            row[f"{name}_top1"] = bool(_chars([order[0]]) & evc)
            for m in mults:
                row[f"{name}_coverage_x{m:g}"] = score(take(order, int(len(evc) * m)), ev)["coverage"]
        rows.append(row)
    return rows


def summarise(rows: list[dict], names: list[str], against: str, mults=MULTS) -> list[dict]:
    from kvroute.labels.rebuild import conv_bootstrap_ci

    keys = ["top1"] + [f"coverage_x{m:g}" for m in mults]
    out = []
    for bench in sorted({r["benchmark"] for r in rows}):
        R = [r for r in rows if r["benchmark"] == bench]
        n_conv = len({r["conv_id"] for r in R})
        s = {"benchmark": bench, "n_turns": len(R), "n_conv": n_conv, "against": against}
        for name in names:
            for k in keys:
                s[f"{name}_{k}"] = sum(float(r[f"{name}_{k}"]) for r in R) / len(R)
                if name == against:
                    continue
                pairs = [(r["conv_id"], float(r[f"{name}_{k}"]) - float(r[f"{against}_{k}"])) for r in R]
                s[f"{name}_{k}_gain"] = sum(d for _, d in pairs) / len(pairs)
                s[f"{name}_{k}_gain_lo"], s[f"{name}_{k}_gain_hi"] = conv_bootstrap_ci(pairs)
        out.append(s)
    return out


def render(summary: list[dict], names: list[str], labels: dict, mults=MULTS) -> str:
    keys = ["top1"] + [f"coverage_x{m:g}" for m in mults]
    lines = ["evidence rankers on held-out annotations; gain is against trees_B [95% CI, by conv.]"]
    for s in summary:
        lines.append(f"{s['benchmark']}: {s['n_turns']} turns, {s['n_conv']} conversations")
        lines.append(f"  {'':34}" + "".join(f"{k:>14}" for k in keys) + "   gain in coverage_x1")
        for name in names:
            cells = "".join(f"{s[f'{name}_{k}']:>14.3f}" for k in keys)
            g = s.get(f"{name}_coverage_x1_gain")
            if g is None:
                gain = ""
            else:
                lo, hi = s[f"{name}_coverage_x1_gain_lo"], s[f"{name}_coverage_x1_gain_hi"]
                gain = f"   {g:+.3f} [{lo:+.3f}, {hi:+.3f}]"
            lines.append(f"  {labels[name]:34}{cells}{gain}")
    return "\n".join(lines)


# ----------------------------------------------------------------------------------------- main

LABELS = {
    "bm25": "BM25 (no training)",
    "dense": "dense retriever, zero-shot",
    "xzs": "cross-encoder, zero-shot",
    "trees_full": "#1 trees (all of train)",
    "trees_B": "#1 trees (part B of train)",
    "trees_dense_xzs": "#2 trees + dense + cross-encoder",
    "xft": "#3 fine-tuned cross-encoder",
    "trees_xft": "#3 inside the trees (+ dense)",
}


def _cached(path: Path, n: int, make):
    import numpy as np

    if path.exists():
        z = np.load(path)
        if all(len(z[k]) == n for k in z.files):
            return {k: z[k] for k in z.files}
        log.info("[neural] %s is stale (row count changed); recomputing", path)
    d = make()
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **d)
    return d


def _fit_trees(X, y, seed: int = 0):
    import numpy as np
    from sklearn.ensemble import HistGradientBoostingClassifier

    clf = HistGradientBoostingClassifier(
        max_iter=300, learning_rate=0.1, max_leaf_nodes=31, l2_regularization=1.0, random_state=seed
    )
    return clf.fit(np.asarray(X), np.asarray(y))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--benchmarks", default=",".join(BENCHMARKS))
    ap.add_argument("--split", default="dev", help="the held-out split to score on")
    ap.add_argument("--limit", type=int, default=None, help="held-out conversations per benchmark")
    ap.add_argument("--limit-a", type=int, default=1500, help="train conversations that fine-tune #3")
    ap.add_argument("--limit-b", type=int, default=1000, help="train conversations that fit the trees")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--trees-full", default=DEFAULT_PATH, help="evidence_model's pickle, for trees_full")
    ap.add_argument("--cache", default="kvroute/data/predict/neural")
    ap.add_argument("--out", default=None, help="write <stem>.json and <stem>.txt")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    import numpy as np

    from kvroute.bench.base import load_benchmark
    from kvroute.predict.evidence import rank as bm25_rank
    from kvroute.predict.evidence_model import EvidenceModel

    cache = Path(args.cache)
    full = EvidenceModel.load(args.trees_full) if Path(args.trees_full).exists() else None
    if full is None:
        log.warning("[neural] %s not found: trees_full is left out", args.trees_full)
    rows, sizes = [], {}
    for bench in [b for b in args.benchmarks.split(",") if b]:
        train = list(load_benchmark(bench, split="train"))
        A = capped([c for c in train if part(c.conv_id) == "A"], args.limit_a)
        B = capped([c for c in train if part(c.conv_id) == "B"], args.limit_b)
        held = capped(list(load_benchmark(bench, split=args.split)), args.limit)
        dA, dB, dH = collect(A), collect(B), collect(held)
        sizes[bench] = {
            "A_conv": len(A),
            "B_conv": len(B),
            "held_conv": len(held),
            "A_rows": len(dA["y"]),
            "B_rows": len(dB["y"]),
            "held_rows": len(dH["y"]),
        }
        log.info("[neural] %s: %s", bench, sizes[bench])

        ft_dir = cache / f"xenc_{bench}_a{len(A)}_e{args.epochs}"
        if not (ft_dir / "config.json").exists():
            log.info("[neural] %s: fine-tuning the cross-encoder on part A", bench)
            finetune(dA, ft_dir, epochs=args.epochs)

        feats = {}
        for tag, d, n_conv in (("B", dB, len(B)), (args.split, dH, len(held))):
            stem = f"{bench}_{tag}{n_conv}"
            n = len(d["y"])
            dn = _cached(cache / f"{stem}_dense.npz", n, lambda d=d: dense_scores(d))
            zs = _cached(cache / f"{stem}_xzs.npz", n, lambda d=d: {"ctx": xenc_scores(d, XENC, "ctx")})
            ft = _cached(
                cache / f"{stem}_xft_a{len(A)}_e{args.epochs}.npz",
                n,
                lambda d=d, m=str(ft_dir): {"tagged": xenc_scores(d, m, "tagged")},
            )
            turn = d["turn"]
            feats[tag] = {
                "base": np.asarray(d["X"], dtype=np.float64),
                "dense": np.hstack([group_features(dn["q"], turn), group_features(dn["ctx"], turn)]),
                "xzs": group_features(zs["ctx"], turn),
                "xft": group_features(ft["tagged"], turn),
                "raw": {"dense": dn["ctx"], "xzs": zs["ctx"], "xft": ft["tagged"]},
            }

        fb, fh, yb = feats["B"], feats[args.split], dB["y"]
        rankers = {k: fh["raw"][k] for k in ("dense", "xzs", "xft")}
        for name, cols in (
            ("trees_B", ("base",)),
            ("trees_dense_xzs", ("base", "dense", "xzs")),
            ("trees_xft", ("base", "dense", "xft")),
        ):
            clf = _fit_trees(np.hstack([fb[c] for c in cols]), yb)
            rankers[name] = clf.predict_proba(np.hstack([fh[c] for c in cols]))[:, 1]
        if full is not None:
            rankers["trees_full"] = full.models[bench].predict_proba(fh["base"])[:, 1]
        # BM25 as the GPU study ran it: `evidence.rank`'s order, turned into a score per row
        bm = np.zeros(len(dH["y"]))
        for t in dH["turns"]:
            a, b = t["rows"]
            order = bm25_rank(t["conv"], t["t"], 1, _gold(t["conv"], t["t"] - 1))
            place = {u: i for i, u in enumerate(order)}
            bm[a:b] = [-place[u] for u in t["units"]]
        rankers["bm25"] = bm
        rows += evaluate(dH, rankers)

    names = [n for n in LABELS if any(f"{n}_top1" in r for r in rows)]
    summary = summarise(rows, names, "trees_B")
    text = render(summary, names, LABELS)
    print(text)
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        meta = {
            "split": args.split,
            "sizes": sizes,
            "dense": DENSE,
            "cross_encoder": XENC,
            "finetune": {"epochs": args.epochs, "negatives_per_turn": 8, "lr": 2e-5, "part": "A"},
            "trees": "HistGradientBoostingClassifier, evidence_model's settings, fit on part B",
            "previous_gold_answer_in_input": True,
            "device": str(device()),
        }
        try:
            from kvroute.provenance import run_meta

            meta["run"] = run_meta("evidence_neural", "", 0, notes=f"split {args.split}").model_dump()
        except Exception as exc:  # as in evidence_model: a laptop mismatch must not lose the report
            log.warning("[neural] no RunMeta: %s", exc)
        out.with_suffix(".json").write_text(json.dumps({"meta": meta, "summary": summary}, indent=1))
        out.with_suffix(".txt").write_text(text + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
