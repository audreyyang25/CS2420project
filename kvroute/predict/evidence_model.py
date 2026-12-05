"""A learned evidence ranker: trained on the benchmarks' human annotations, deployable from the question.

    python -m kvroute.predict.evidence_model fit                      # train, write the model
    python -m kvroute.predict.evidence_model eval --split dev \\
        --out archive/preliminary/results/evidence_model_dev

Written 2026-12-01. BM25 (`predict/evidence.py`) finds 4-5x more of the annotated evidence than
random, but on the GPU it did not beat recency at 64 tokens, while the annotated evidence itself
beats recency by 6-13 points on CoQA/QuAC (RESULTS.md). This asks whether a model TRAINED on what
the annotators marked closes that gap: the train split's annotations (CoQA rationales, QuAC answer
spans, ConvFinQA's `gold_inds`) label every unit of the document (a sentence or a table row) as
evidence or not, and a gradient-boosted classifier learns to rank the units from features known
before the answer.

Features of a unit at turn t (all computed from the document, the questions up to t and the
previous assistant messages; never an annotation, never this turn's answer):
  bm25_*      BM25 of the unit against this question, the previous one, every question so far, the
              previous assistant message, and their union (`evidence.query`), each as a share of
              the best unit's score and as a rank percentile
  anchor_*    where the unit lies relative to the unit that best matches the previous answer (or
              contains it verbatim) and the one that best matches the previous question: same unit,
              the next one, a few after, before. Conversations read the document in order: on
              QuAC "the sentence after the previous answer" alone beats BM25
  position    the unit's place in the document, its length, its share of digits, numbers shared
              with the questions (ConvFinQA)
  question    how many content words the question has (QuAC's "what happened next?" has none) and
              the turn index
One model per benchmark (the three annotate different things). Labels: the unit overlaps the
evidence.

Training uses the previous turn's GOLD answer as "the previous assistant message", as the offline
BM25 numbers do; at labelling time it is the model's own answer as the history holds it. On QuAC the
evidence is the answer span, so ranking it is most of answering: read QuAC as an upper bound.

The model is a scikit-learn HistGradientBoostingClassifier, saved with pickle. scikit-learn's
pickles are not portable across versions, so the pod fits its own (deterministic: seeded, same
data) before labelling (`runpod_rebuild.sh`), and the `eval` report written there is the record.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import pickle
import re
from pathlib import Path

from kvroute.predict.evidence import BM25, _chars, _gold, question_text, score, take, units, words

log = logging.getLogger("kvroute.predict.evidence_model")

BENCHMARKS = ("convfinqa", "coqa", "quac")
DEFAULT_PATH = "kvroute/data/predict/evidence_model.pkl"
_NUM = re.compile(r"\d+(?:\.\d+)?")

FEATURES = [
    *(f"bm25_{q}_{k}" for q in ("q", "prevq", "allq", "preva", "comb") for k in ("rel", "pct")),
    "anchor_a_same",
    "anchor_a_next",
    "anchor_a_after2_5",
    "anchor_a_before",
    "anchor_a_dist",
    "anchor_a_found",
    "anchor_a_verbatim",
    "anchor_q_same",
    "anchor_q_next",
    "anchor_q_before",
    "anchor_q_dist",
    "pos",
    "first",
    "log_units",
    "log_len",
    "digit_share",
    "num_overlap",
    "q_words",
    "q_bm25_max",
    "turn",
]


def _numbers(text: str) -> set[str]:
    return {n.rstrip("0").rstrip(".") if "." in n else n for n in _NUM.findall(text.replace(",", ""))}


def _rel_pct(s: list[float]) -> tuple[list[float], list[float]]:
    """Each score as a share of the best, and as a rank percentile (1 = best; ties share a rank)."""
    m = max(s) if s else 0.0
    rel = [x / m if m > 0 else 0.0 for x in s]
    order = sorted(set(s))
    n = max(1, len(order) - 1)
    rank = {v: i / n for i, v in enumerate(order)}
    return rel, [rank[x] if m > 0 else 0.0 for x in s]


def _argmax(s: list[float]) -> int | None:
    m = max(s) if s else 0.0
    return s.index(m) if m > 0 else None


def turn_features(
    conv, t: int, last_answer: str | None, us=None, bm=None, unit_words=None
) -> list[list[float]]:
    """One feature row per unit of `conv`'s document at turn `t` (see FEATURES). `last_answer` is
    the previous assistant message as the history holds it (None at turn 0)."""
    us = units(conv) if us is None else us
    if not us:
        return []
    unit_words = [words(conv.system[a:b]) for a, b in us] if unit_words is None else unit_words
    bm = BM25(unit_words) if bm is None else bm
    qs = [question_text(conv.user_turns[i]) for i in range(t + 1)]
    q, prevq = words(qs[t]), words(qs[t - 1]) if t else []
    allq = [w for x in qs for w in words(x)]
    preva = words(last_answer) if last_answer else []
    raw = {
        "q": bm.scores(q),
        "prevq": bm.scores(prevq) if prevq else [0.0] * len(us),
        "allq": bm.scores(allq),
        "preva": bm.scores(preva) if preva else [0.0] * len(us),
        "comb": bm.scores(q + prevq + preva),
    }
    cols = {k: _rel_pct(v) for k, v in raw.items()}
    n = len(us)

    verbatim = None
    if last_answer and len(preva) >= 3:
        la = last_answer.strip().lower()
        verbatim = next((i for i, (a, b) in enumerate(us) if la[:60] in conv.system[a:b].lower()), None)
    anchor_a = verbatim if verbatim is not None else _argmax(raw["preva"])
    anchor_q = _argmax(raw["prevq"])
    qnums = set().union(*(_numbers(x) for x in qs))
    q_max = max(raw["q"]) if raw["q"] else 0.0

    rows = []
    for i, (a, b) in enumerate(us):
        text = conv.system[a:b]
        r = []
        for k in ("q", "prevq", "allq", "preva", "comb"):
            r += [cols[k][0][i], cols[k][1][i]]
        if anchor_a is None:
            r += [0, 0, 0, 0, 1.0, 0, 0]
        else:
            d = i - anchor_a
            r += [d == 0, d == 1, 2 <= d <= 5, d < 0, min(abs(d), 20) / 20, 1, verbatim is not None]
        if anchor_q is None:
            r += [0, 0, 0, 1.0]
        else:
            d = i - anchor_q
            r += [d == 0, d == 1, d < 0, min(abs(d), 20) / 20]
        digits = sum(c.isdigit() for c in text)
        r += [
            i / max(1, n - 1),
            i == 0,
            math.log(n),
            math.log1p(len(text)),
            digits / max(1, len(text)),
            len(_numbers(text) & qnums),
            len(q),
            math.log1p(q_max),
            math.log1p(t),
        ]
        rows.append([float(x) for x in r])
    return rows


def dataset(convs, with_answer: bool = True):
    """(X, y, groups): one row per (turn with evidence, unit); y = the unit overlaps the evidence."""
    X, y, groups = [], [], []
    for conv in convs:
        ev_all = conv.meta.get("evidence") or []
        us = units(conv)
        if not us:
            continue
        uw = [words(conv.system[a:b]) for a, b in us]
        bm = BM25(uw)
        for t in range(1, conv.n_turns):
            ev = ev_all[t] if t < len(ev_all) else []
            if not ev:
                continue
            evc = _chars(ev)
            last = _gold(conv, t - 1) if with_answer else None
            X += turn_features(conv, t, last, us, bm, uw)
            y += [int(bool(_chars([u]) & evc)) for u in us]
            groups += [conv.conv_id] * len(us)
    return X, y, groups


class EvidenceModel:
    """One classifier per benchmark; `rank` orders a turn's units best first."""

    def __init__(self, models: dict, meta: dict | None = None):
        self.models, self.meta = models, meta or {}

    def scores(self, conv, t: int, last_answer: str | None) -> list[float]:
        import numpy as np

        X = turn_features(conv, t, last_answer)
        if not X:
            return []
        clf = self.models.get(conv.benchmark)
        if clf is None:
            raise KeyError(f"no evidence model for benchmark {conv.benchmark!r}; have {sorted(self.models)}")
        return clf.predict_proba(np.asarray(X))[:, 1].tolist()

    def rank(self, conv, t: int, last_answer: str | None = None) -> list[tuple[int, int]]:
        us = units(conv)
        s = self.scores(conv, t, last_answer)
        return [us[i] for i in sorted(range(len(us)), key=lambda i: (-s[i], i))]

    def save(self, path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump({"models": self.models, "meta": self.meta, "features": FEATURES}, f)

    @classmethod
    def load(cls, path) -> EvidenceModel:
        with open(path, "rb") as f:
            d = pickle.load(f)  # our own file, written by `fit`
        if d.get("features") != FEATURES:
            raise ValueError(f"{path}: written with a different feature list; refit it")
        return cls(d["models"], d["meta"])


def fit(
    benchmarks=BENCHMARKS, split: str = "train", limit: int | None = None, seed: int = 0
) -> EvidenceModel:
    import numpy as np
    from sklearn.ensemble import HistGradientBoostingClassifier

    from kvroute.bench.base import load_benchmark

    models, meta = {}, {"split": split, "limit": limit, "seed": seed, "n_rows": {}, "n_pos": {}}
    for bench in benchmarks:
        X, y, _ = dataset(load_benchmark(bench, split=split, limit=limit))
        clf = HistGradientBoostingClassifier(
            max_iter=300, learning_rate=0.1, max_leaf_nodes=31, l2_regularization=1.0, random_state=seed
        )
        clf.fit(np.asarray(X), np.asarray(y))
        models[bench] = clf
        meta["n_rows"][bench], meta["n_pos"][bench] = len(y), int(sum(y))
        share = 100 * sum(y) / max(1, len(y))
        log.info("[evidence_model] %s: %d units, %.1f%% evidence", bench, len(y), share)
    import sklearn

    meta["sklearn"] = sklearn.__version__
    return EvidenceModel(models, meta)


def evaluate(model: EvidenceModel, convs, mults=(1.0, 4.0), with_answer: bool = True) -> list[dict]:
    """Per turn with evidence: coverage / precision / top-1 of the learned ranking and of BM25
    (`evidence.rank`, the same query the GPU study used) at each multiple of the evidence's size."""
    from kvroute.predict.evidence import rank as bm25_rank

    rows = []
    for conv in convs:
        ev_all = conv.meta.get("evidence") or []
        if not units(conv):
            continue
        for t in range(1, conv.n_turns):
            ev = ev_all[t] if t < len(ev_all) else []
            if not ev:
                continue
            last = _gold(conv, t - 1) if with_answer else None
            evc = _chars(ev)
            row = {"benchmark": conv.benchmark, "conv_id": conv.conv_id, "turn_idx": t}
            orders = (("learned", model.rank(conv, t, last)), ("bm25", bm25_rank(conv, t, 1, last)))
            for name, order in orders:
                row[f"{name}_top1"] = bool(_chars([order[0]]) & evc)
                for m in mults:
                    s = score(take(order, int(len(evc) * m)), ev)
                    row[f"{name}_coverage_x{m:g}"] = s["coverage"]
            rows.append(row)
    return rows


def summarise(rows: list[dict], mults=(1.0, 4.0)) -> list[dict]:
    from kvroute.labels.rebuild import conv_bootstrap_ci

    out = []
    for bench in sorted({r["benchmark"] for r in rows}):
        R = [r for r in rows if r["benchmark"] == bench]
        s = {"benchmark": bench, "n_turns": len(R), "n_conv": len({r["conv_id"] for r in R})}
        keys = ["top1"] + [f"coverage_x{m:g}" for m in mults]
        for k in keys:
            for name in ("learned", "bm25"):
                s[f"{name}_{k}"] = sum(float(r[f"{name}_{k}"]) for r in R) / len(R)
            pairs = [(r["conv_id"], float(r[f"learned_{k}"]) - float(r[f"bm25_{k}"])) for r in R]
            s[f"gain_{k}"] = sum(d for _, d in pairs) / len(pairs)
            s[f"gain_{k}_lo"], s[f"gain_{k}_hi"] = conv_bootstrap_ci(pairs)
        out.append(s)
    return out


def render(summary: list[dict], mults=(1.0, 4.0)) -> str:
    keys = ["top1"] + [f"coverage_x{m:g}" for m in mults]
    lines = ["learned evidence ranker vs BM25 (same query); gain = learned - bm25 [95% CI, by conversation]"]
    for s in summary:
        lines.append(f"{s['benchmark']}: {s['n_turns']} turns, {s['n_conv']} conversations")
        for k in keys:
            lo, hi = s[f"gain_{k}_lo"], s[f"gain_{k}_hi"]
            ci = f"[{lo:+.3f}, {hi:+.3f}]" if lo is not None else ""
            lines.append(
                f"  {k:14} learned {s[f'learned_{k}']:.3f}  bm25 {s[f'bm25_{k}']:.3f}  "
                f"gain {s[f'gain_{k}']:+.3f} {ci}"
            )
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fit", help="train on the train split's annotations")
    f.add_argument("--limit", type=int, default=None, help="conversations per benchmark")
    f.add_argument("--model", default=DEFAULT_PATH)
    e = sub.add_parser("eval", help="score against the annotations of a held-out split")
    e.add_argument("--split", default="dev")
    e.add_argument("--limit", type=int, default=None)
    e.add_argument("--model", default=DEFAULT_PATH)
    e.add_argument("--out", default=None, help="write <stem>.json and <stem>.txt")
    e.add_argument(
        "--no-answer", action="store_true", help="no previous answer in either ranker's input (a lower bound)"
    )
    for p in (f, e):
        p.add_argument("--benchmarks", default=",".join(BENCHMARKS))
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    benches = [b for b in args.benchmarks.split(",") if b]

    if args.cmd == "fit":
        m = fit(benches, limit=args.limit)
        m.save(args.model)
        log.info("[evidence_model] wrote %s", args.model)
        return 0

    from kvroute.bench.base import load_benchmark

    model = EvidenceModel.load(args.model)
    rows = []
    for b in benches:
        convs = load_benchmark(b, split=args.split, limit=args.limit)
        rows += evaluate(model, convs, with_answer=not args.no_answer)
    summary = summarise(rows)
    text = render(summary)
    print(text)
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        meta = {
            "model": str(args.model),
            "model_meta": model.meta,
            "split": args.split,
            "limit": args.limit,
            "previous_gold_answer_in_input": not args.no_answer,
        }
        try:
            from kvroute.provenance import run_meta

            meta["run"] = run_meta("evidence_model", "", 0, notes=f"split {args.split}").model_dump()
        except Exception as exc:  # torch/numpy mismatches on a laptop must not lose the report
            log.warning("[evidence_model] no RunMeta: %s", exc)
        out.with_suffix(".json").write_text(json.dumps({"meta": meta, "summary": summary}, indent=1))
        out.with_suffix(".txt").write_text(text + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
