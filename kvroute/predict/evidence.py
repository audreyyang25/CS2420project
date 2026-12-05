"""Predict a turn's evidence from its question, with BM25 over the document's sentences and rows.

    python -m kvroute.predict.evidence --split dev               # how much annotated evidence it finds
    python -m kvroute.predict.evidence --split train --out results/evidence_retrieval_train

Written 2026-12-01. The evidence study (RESULTS.md) found that recomputing the document spans the
annotators marked as supporting a turn's answer beats recomputing as many tokens by recency or at
random. Annotations do not exist at serving time, so a deployable version has to find those spans
from the question alone. This is the zero-training baseline: BM25 between the question and each
unit of the document (a sentence, or a table row), the units ranked and taken best first until a
character budget is filled. Everything here is known before the answer: the document, this turn's
question and the earlier questions. Never a gold answer.

Offline, it is scored against the annotation (`conv.meta["evidence"]`) at a budget equal to the
evidence's own size, the budget the GPU study compared at:
  coverage   share of the evidence's characters that the selected units contain (recall)
  precision  share of the selected characters that are evidence
  top1       the best-ranked unit overlaps the evidence
against two references: `random` units (seeded) and `oracle`, the units chosen greedily by how much
evidence they contain, which is the best any unit-level selector can do at that budget.

On QuAC the evidence is the gold answer span, so finding it is most of the task itself. Read QuAC
as an upper bound on what retrieval can buy, CoQA (rationales) as the fair case, and ConvFinQA (per
source question, shared by a chain's turns) as a coarse one.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import random
import re
import statistics as st
from collections import Counter
from pathlib import Path

log = logging.getLogger("kvroute.predict.evidence")

K1, B = 1.5, 0.75
_SENT_END = re.compile(r"(?<=[.!?])\s+")
_HEADERS = ("Passage:", "Report:", "Table:")


def words(text: str) -> list[str]:
    """SQuAD-style normalised words (lower case, no punctuation or articles)."""
    from kvroute.bench.convqa import normalize_answer

    return normalize_answer(text).split()


def document_start(conv) -> int:
    """Where the conversation's own document starts in `system`: after the shared instruction."""
    shared = conv.meta.get("shared_prefix") or ""
    return len(shared) if conv.system.startswith(shared) else 0


def units(conv) -> list[tuple[int, int]]:
    """[c0, c1) spans of `conv.system` that a selector may choose: every line of the document,
    split further into sentences. A table row is one line, so one unit. Section headers and empty
    stretches are left out."""
    text, out = conv.system, []
    pos = document_start(conv)
    for line in text[pos:].split("\n"):
        start = pos
        pos += len(line) + 1
        if not line.strip() or line.strip() in _HEADERS:
            continue
        k = 0
        for piece in _SENT_END.split(line):
            i = line.index(piece, k) if piece else k
            k = i + len(piece)
            if words(piece):
                out.append((start + i, start + i + len(piece)))
    return out


class BM25:
    """Okapi BM25 over a fixed list of documents (here: the units of one conversation's document)."""

    def __init__(self, docs: list[list[str]], k1: float = K1, b: float = B):
        self.docs, self.k1, self.b = docs, k1, b
        self.tf = [Counter(d) for d in docs]
        self.avg = (sum(len(d) for d in docs) / len(docs)) if docs else 0.0
        df = Counter(w for d in docs for w in set(d))
        n = len(docs)
        self.idf = {w: math.log(1 + (n - f + 0.5) / (f + 0.5)) for w, f in df.items()}

    def scores(self, query: list[str]) -> list[float]:
        out = []
        for tf, d in zip(self.tf, self.docs, strict=True):
            norm = self.k1 * (1 - self.b + self.b * len(d) / (self.avg or 1.0))
            out.append(
                sum(self.idf.get(w, 0.0) * tf[w] * (self.k1 + 1) / (tf[w] + norm) for w in query if tf[w])
            )
        return out


def question_text(turn) -> str:
    return turn.get("content", "") if isinstance(turn, dict) else str(turn)


def query(conv, turn_idx: int, prev: int = 1, last_answer: str | None = None) -> list[str]:
    """This turn's question, plus the `prev` questions before it: follow-ups ("and in 2008?",
    "what did he do next?") name their subject only in an earlier turn. Plus `last_answer`, the
    previous assistant message AS THE HISTORY HOLDS IT (a model's own answer when serving), which
    locates the conversation in the document. Never this turn's gold answer."""
    qs = [question_text(conv.user_turns[t]) for t in range(max(0, turn_idx - prev), turn_idx + 1)]
    if last_answer:
        qs.append(last_answer)
    return [w for q in qs for w in words(q)]


def rank(conv, turn_idx: int, prev: int = 1, last_answer: str | None = None) -> list[tuple[int, int]]:
    """The document's units, best first by BM25 against the question (ties keep document order)."""
    us = units(conv)
    if not us:
        return []
    bm = BM25([words(conv.system[a:b]) for a, b in us])
    s = bm.scores(query(conv, turn_idx, prev, last_answer))
    return [us[i] for i in sorted(range(len(us)), key=lambda i: (-s[i], i))]


def take(ranked: list[tuple[int, int]], budget: int) -> list[tuple[int, int]]:
    """Units in rank order until their characters reach `budget` (the last one may overshoot)."""
    out, n = [], 0
    for a, b in ranked:
        if n >= budget:
            break
        out.append((a, b))
        n += b - a
    return sorted(out)


def predict(conv, turn_idx: int, budget: int, prev: int = 1) -> list[list[int]]:
    """Predicted evidence for this turn: BM25's top units up to `budget` characters, as [c0, c1)
    spans of `conv.system` (the shape of `conv.meta["evidence"][turn_idx]`)."""
    return [[a, b] for a, b in take(rank(conv, turn_idx, prev), budget)]


# ------------------------------------------------------------------------------- offline scoring


def _chars(spans) -> set[int]:
    return {i for a, b in spans for i in range(a, b)}


def score(selected, evidence) -> dict:
    sel, ev = _chars(selected), _chars(evidence)
    hit = len(sel & ev)
    return {
        "coverage": hit / len(ev) if ev else None,
        "precision": hit / len(sel) if sel else 0.0,
        "budget_used": len(sel) / len(ev) if ev else None,
    }


def _gold(conv, t: int) -> str | None:
    ref = conv.reference[t] if conv.reference and t < len(conv.reference) else None
    return ref.get("content") if isinstance(ref, dict) else ref


def evaluate(convs, prev: int = 1, seed: int = 0, with_answer: bool = True, mult: float = 1.0) -> list[dict]:
    """One row per turn with evidence: bm25, random and oracle selections at `mult` times the
    evidence's size. `with_answer` adds the previous turn's GOLD answer to the query, a proxy for
    the model's own previous answer that a server would have (an optimistic one: gold is right)."""
    rows = []
    for conv in convs:
        ev_all = conv.meta.get("evidence") or []
        us = units(conv)
        for t in range(1, conv.n_turns):
            ev = ev_all[t] if t < len(ev_all) else []
            if not ev or not us:
                continue
            budget = int(len(_chars(ev)) * mult)
            ranked = rank(conv, t, prev, _gold(conv, t - 1) if with_answer else None)
            rng = random.Random(f"random|{conv.conv_id}|{t}")
            shuffled = us[:]
            rng.shuffle(shuffled)
            evc = _chars(ev)
            oracle = sorted(us, key=lambda u: -len(_chars([u]) & evc))
            row = {"benchmark": conv.benchmark, "conv_id": conv.conv_id, "turn_idx": t, "n_units": len(us)}
            for name, order in (("bm25", ranked), ("random", shuffled), ("oracle", oracle)):
                for k, v in score(take(order, budget), ev).items():
                    row[f"{name}_{k}"] = v
                row[f"{name}_top1"] = bool(_chars([order[0]]) & evc)
            rows.append(row)
    return rows


def summarise(rows: list[dict]) -> list[dict]:
    out = []
    for bench in sorted({r["benchmark"] for r in rows}):
        R = [r for r in rows if r["benchmark"] == bench]
        s = {"benchmark": bench, "n_turns": len(R), "n_conv": len({r["conv_id"] for r in R})}
        s["units_median"] = st.median(r["n_units"] for r in R)
        for name in ("bm25", "random", "oracle"):
            for k in ("coverage", "precision", "top1", "budget_used"):
                v = [float(r[f"{name}_{k}"]) for r in R if r[f"{name}_{k}"] is not None]
                s[f"{name}_{k}"] = sum(v) / len(v) if v else None
        out.append(s)
    return out


def render(summary: list[dict], prev: int, with_answer: bool = True, mult: float = 1.0) -> str:
    q = f"this question + {prev} earlier" + (" + the previous gold answer" if with_answer else "")
    lines = [
        f"BM25 evidence retrieval at {mult:g}x the evidence's size (query: {q})",
        f"{'benchmark':10} {'turns':>5} {'units':>5} | {'coverage':>27} | {'precision':>27} | "
        f"{'top-1 hit':>27}",
        f"{'':10} {'':>5} {'':>5} | {'bm25  random  oracle':>27} | {'bm25  random  oracle':>27} | "
        f"{'bm25  random  oracle':>27}",
    ]
    for s in summary:
        cells = []
        for k in ("coverage", "precision", "top1"):
            cells.append("  ".join(f"{s[f'{n}_{k}']:.2f}".rjust(6) for n in ("bm25", "random", "oracle")))
        lines.append(
            f"{s['benchmark']:10} {s['n_turns']:>5} {s['units_median']:>5.0f} | "
            + " | ".join(c.rjust(27) for c in cells)
        )
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--benchmarks", default="convfinqa,coqa,quac")
    ap.add_argument("--split", default="dev")
    ap.add_argument("--limit", type=int, default=None, help="conversations per benchmark")
    ap.add_argument("--prev", type=int, default=1, help="earlier questions added to the query")
    ap.add_argument("--no-answer", action="store_true", help="leave the previous answer out of the query")
    ap.add_argument("--mult", type=float, default=1.0, help="budget as a multiple of the evidence's size")
    ap.add_argument("--out", default=None, help="write <stem>.json and <stem>.txt")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    from kvroute.bench.base import load_benchmark
    from kvroute.provenance import run_meta

    rows = []
    for bench in args.benchmarks.split(","):
        convs = load_benchmark(bench, split=args.split, limit=args.limit)
        rows += evaluate(convs, prev=args.prev, with_answer=not args.no_answer, mult=args.mult)
    summary = summarise(rows)
    text = render(summary, args.prev, not args.no_answer, args.mult)
    print(text)
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        meta = run_meta(
            "evidence_retrieval",
            "",
            0,
            notes=f"predict.evidence: split {args.split}, limit {args.limit}, prev {args.prev}, "
            f"previous gold answer in query {not args.no_answer}, budget x{args.mult:g}, BM25 k1={K1} b={B}",
        )
        out.with_suffix(".json").write_text(
            json.dumps({"meta": meta.model_dump(), "summary": summary}, indent=1)
        )
        out.with_suffix(".txt").write_text(text + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
