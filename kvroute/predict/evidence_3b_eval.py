"""Rank a turn's evidence from the 3B's reading of the question, and gate it against the trees.

    python -m kvroute.predict.evidence_3b_eval --config evidence_3b_probe --out results/evidence_3b_dev

Written 2026-12-01 (TODO #4, #5; design: docs/superpowers/specs/2026-12-01-evidence-3b-probe-design.md).
Reads the .npz files `evidence_3b extract` wrote: train to fit, dev to score. numpy and
scikit-learn only, so it runs on a laptop with no torch. Rankers, one model per benchmark:
  a_mass     the question's attention mass on the unit, averaged over every layer and head
  a_density  a_mass per unit token
  b          logistic regression over log attention mass, one input per (layer, head)
  c          logistic regression over PCA(h_q) * PCA(h_unit) and cos(h_q, h_unit), per layer
  trees      Audrey's gradient-boosted trees on her FEATURES, refit on the same train sample
  trees_3b   the same trees with a_density, b and c added; on train, b and c are out-of-fold
  bm25       `predict.evidence.rank`, the query the GPU study used
Scored as `predict.evidence_model` scores: coverage of the annotated evidence at 1x and 4x its
size, and top-1, with each ranker's gain over `trees` paired by turn, intervals resampling
conversations. The gate: trees_3b over trees at coverage x1, interval above zero, on CoQA or
ConvFinQA. QuAC's evidence is its answer span, so QuAC is an upper bound and never decides.
"""

from __future__ import annotations

import argparse
import json
import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from kvroute.predict.evidence import BM25, _chars, _gold, score, take, units, words
from kvroute.predict.evidence import rank as bm25_rank
from kvroute.predict.evidence_model import turn_features

log = logging.getLogger("kvroute.predict.evidence_3b_eval")

EPS = 1e-6
MULTS = (1.0, 4.0)
RANKERS = ("a_mass", "a_density", "b", "c", "trees", "trees_3b", "bm25")
GATE_BENCHMARKS = ("coqa", "convfinqa")


@dataclass
class Turn:
    conv: object
    t: int
    y: np.ndarray  # [U] unit overlaps the evidence
    evidence: list
    attn: np.ndarray  # [U, n_layers * n_heads]
    n_heads: int
    unit_tokens: np.ndarray  # [U]
    h_unit: np.ndarray  # [U, k, d], shared by a conversation's turns
    h_q: np.ndarray  # [k, d]
    tree_x: np.ndarray  # [U, len(FEATURES)]

    @property
    def conv_id(self) -> str:
        return self.conv.conv_id


def load_turns(convs: dict, feat_dir: Path) -> list[Turn]:
    """Every turn t >= 1 with annotated evidence, for each conversation in `convs` that has a file."""
    out = []
    for p in sorted(Path(feat_dir).glob("*.npz")):
        if p.name.endswith(".tmp.npz"):
            continue
        z = np.load(p)
        conv = convs.get(str(z["conv_id"]))
        if conv is None:
            continue
        us = units(conv)
        if [tuple(u) for u in z["units"].tolist()] != us:
            raise ValueError(f"{p}: units differ from predict.evidence.units; re-extract this conversation")
        uw = [words(conv.system[a:b]) for a, b in us]
        bm = BM25(uw)
        h_unit = z["h_unit"].astype(np.float32)
        ev_all = conv.meta.get("evidence") or []
        for t in range(1, conv.n_turns):
            ev = ev_all[t] if t < len(ev_all) else []
            if not ev:
                continue
            evc = _chars(ev)
            a = z["attn"][t].astype(np.float32)  # [U, layers, heads]
            out.append(
                Turn(
                    conv=conv,
                    t=t,
                    y=np.array([int(bool(_chars([u]) & evc)) for u in us]),
                    evidence=ev,
                    attn=a.reshape(len(us), -1),
                    n_heads=a.shape[-1],
                    unit_tokens=z["unit_tokens"].astype(np.float32),
                    h_unit=h_unit,
                    h_q=z["h_q"][t].astype(np.float32),
                    tree_x=np.asarray(
                        turn_features(conv, t, _gold(conv, t - 1), us, bm, uw), dtype=np.float32
                    ),
                )
            )
    return out


def a_mass(x: Turn) -> np.ndarray:
    return x.attn.mean(axis=1)


def a_density(x: Turn) -> np.ndarray:
    return a_mass(x) / np.maximum(x.unit_tokens, 1.0)


def b_features(x: Turn) -> np.ndarray:
    return np.log(x.attn + EPS)


def fit_pcas(turns: list[Turn], dim: int, seed: int) -> list:
    """One PCA per hidden-state layer, fitted on train units (one copy per conversation) and questions."""
    from sklearn.decomposition import PCA

    by_conv = {x.conv_id: x.h_unit for x in turns}
    pcas = []
    for k in range(turns[0].h_q.shape[0]):
        V = np.vstack([h[:, k] for h in by_conv.values()] + [x.h_q[k][None] for x in turns])
        pcas.append(PCA(n_components=min(dim, *V.shape), random_state=seed).fit(V))
    return pcas


def c_features(x: Turn, pcas: list) -> np.ndarray:
    cols = []
    for k, pca in enumerate(pcas):
        hu, hq = x.h_unit[:, k], x.h_q[k]
        cols.append(pca.transform(hu) * pca.transform(hq[None]))
        cos = hu @ hq / (np.linalg.norm(hu, axis=1) * np.linalg.norm(hq) + EPS)
        cols.append(cos[:, None])
    return np.hstack(cols)


def fit_lr(X, y, groups, Cs=(0.01, 0.1, 1.0)):
    """Grouped 5-fold CV picks C by ROC AUC. Returns the model refit on every row, its out-of-fold
    scores (each row scored by a model that never saw its conversation), and the chosen C."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    def make(C):
        return make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=3000))

    folds = list(GroupKFold(n_splits=5).split(X, y, groups))
    best = None
    for C in Cs:
        oof = np.zeros(len(y))
        for tr, te in folds:
            oof[te] = make(C).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
        auc = roc_auc_score(y, oof)
        if best is None or auc > best[0]:
            best = (auc, C, oof)
    _, C, oof = best
    return make(C).fit(X, y), oof, C


def _trees(seed: int):
    from sklearn.ensemble import HistGradientBoostingClassifier

    return HistGradientBoostingClassifier(
        max_iter=300, learning_rate=0.1, max_leaf_nodes=31, l2_regularization=1.0, random_state=seed
    )


def _score_turn(bench: str, x: Turn, scores: dict) -> dict:
    us = units(x.conv)
    evc = _chars(x.evidence)
    row = {"benchmark": bench, "conv_id": x.conv_id, "turn_idx": x.t}
    orders = {k: [us[i] for i in sorted(range(len(us)), key=lambda i: (-s[i], i))] for k, s in scores.items()}
    orders["bm25"] = bm25_rank(x.conv, x.t, 1, _gold(x.conv, x.t - 1))
    for k, order in orders.items():
        row[f"{k}_top1"] = bool(_chars([order[0]]) & evc)
        for m in MULTS:
            row[f"{k}_coverage_x{m:g}"] = score(take(order, int(len(evc) * m)), x.evidence)["coverage"]
    return row


def score_benchmark(bench: str, train: list[Turn], dev: list[Turn], seed: int, pca_dim: int):
    """Fit every ranker on `train`, score `dev`. Returns per-turn rows and fit info."""
    y = np.concatenate([x.y for x in train])
    g = np.concatenate([[x.conv_id] * len(x.y) for x in train])

    b_model, b_oof, b_C = fit_lr(np.vstack([b_features(x) for x in train]), y, g)
    pcas = fit_pcas(train, pca_dim, seed)
    c_model, c_oof, c_C = fit_lr(np.vstack([c_features(x, pcas) for x in train]), y, g)

    Xt = np.vstack([x.tree_x for x in train])
    a_tr = np.concatenate([a_density(x) for x in train])
    trees = _trees(seed).fit(Xt, y)
    trees_3b = _trees(seed).fit(np.column_stack([Xt, a_tr, b_oof, c_oof]), y)

    rows = []
    for x in dev:
        s = {"a_mass": a_mass(x), "a_density": a_density(x)}
        s["b"] = b_model.predict_proba(b_features(x))[:, 1]
        s["c"] = c_model.predict_proba(c_features(x, pcas))[:, 1]
        s["trees"] = trees.predict_proba(x.tree_x)[:, 1]
        s["trees_3b"] = trees_3b.predict_proba(np.column_stack([x.tree_x, s["a_density"], s["b"], s["c"]]))[
            :, 1
        ]
        rows.append(_score_turn(bench, x, s))

    coef = b_model[-1].coef_[0]
    H = train[0].n_heads
    top = [(int(j // H), int(j % H), round(float(coef[j]), 3)) for j in np.argsort(-coef)[:10]]
    info = {
        "b_C": b_C,
        "c_C": c_C,
        "b_top_heads": top,
        "n_train_turns": len(train),
        "n_train_conv": len({x.conv_id for x in train}),
    }
    return rows, info


def summarise(rows: list[dict]) -> list[dict]:
    from kvroute.labels.rebuild import conv_bootstrap_ci

    keys = ["top1"] + [f"coverage_x{m:g}" for m in MULTS]
    out = []
    for bench in sorted({r["benchmark"] for r in rows}):
        R = [r for r in rows if r["benchmark"] == bench]
        for k in RANKERS:
            s = {"benchmark": bench, "ranker": k, "n_turns": len(R), "n_conv": len({r["conv_id"] for r in R})}
            for m in keys:
                s[m] = sum(float(r[f"{k}_{m}"]) for r in R) / len(R)
                pairs = [(r["conv_id"], float(r[f"{k}_{m}"]) - float(r[f"trees_{m}"])) for r in R]
                s[f"gain_{m}"] = sum(d for _, d in pairs) / len(pairs)
                s[f"gain_{m}_lo"], s[f"gain_{m}_hi"] = conv_bootstrap_ci(pairs)
            out.append(s)
    return out


def gate(summary: list[dict]) -> dict:
    res = {}
    for s in summary:
        if s["ranker"] == "trees_3b" and s["benchmark"] in GATE_BENCHMARKS:
            lo = s["gain_coverage_x1_lo"]
            res[s["benchmark"]] = lo is not None and lo > 0
    return {"per_benchmark": res, "go": any(res.values())}


def render(summary: list[dict], info: dict) -> str:
    lines = ["evidence ranking from the 3B's reading; gain = ranker - trees [95% CI, by conversation]"]
    for bench in sorted({s["benchmark"] for s in summary}):
        S = [s for s in summary if s["benchmark"] == bench]
        lines.append(
            f"\n{bench}: {S[0]['n_turns']} dev turns, {S[0]['n_conv']} conversations"
            + ("  (upper bound: evidence is the answer span)" if bench == "quac" else "")
        )
        lines.append(f"  {'ranker':10} {'top1':>6} {'cov_x1':>7} {'cov_x4':>7}   gain cov_x1")
        for s in S:
            lo, hi = s["gain_coverage_x1_lo"], s["gain_coverage_x1_hi"]
            ci = f"[{lo:+.3f}, {hi:+.3f}]" if lo is not None else ""
            lines.append(
                f"  {s['ranker']:10} {s['top1']:6.3f} {s['coverage_x1']:7.3f} {s['coverage_x4']:7.3f}   "
                f"{s['gain_coverage_x1']:+.3f} {ci}"
            )
        i = info.get(bench, {})
        if i:
            heads = ", ".join(f"L{layer}H{h}" for layer, h, _ in i["b_top_heads"])
            lines.append(
                f"  b: C={i['b_C']}, top heads {heads}; c: C={i['c_C']}; "
                f"train {i['n_train_turns']} turns / {i['n_train_conv']} conversations"
            )
    g = gate(summary)
    lines.append(
        f"\ngate (trees_3b > trees at cov_x1 on {'/'.join(GATE_BENCHMARKS)}): "
        f"{'GO' if g['go'] else 'NO-GO'} {g['per_benchmark']}"
    )
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default="evidence_3b_probe")
    ap.add_argument("--out", default=None, help="write <stem>.json and <stem>.txt")
    ap.add_argument("--benchmarks", default=None)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    import kvroute.bench  # noqa: F401  (registers the adapters)
    from kvroute.bench.base import load_benchmark
    from kvroute.config import load_config

    cfg = load_config(args.config)
    root = cfg.out_path()
    benches = args.benchmarks.split(",") if args.benchmarks else list(cfg["benchmarks"])
    rows, info = [], {}
    for bench in benches:
        split_turns = {}
        for split in ("train", "dev"):
            convs = {c.conv_id: c for c in load_benchmark(bench, split=split)}
            split_turns[split] = load_turns(convs, root / split / bench)
        if not split_turns["train"] or not split_turns["dev"]:
            log.warning("[evidence_3b_eval] %s: no train or no dev features; skipped", bench)
            continue
        r, info[bench] = score_benchmark(
            bench, split_turns["train"], split_turns["dev"], int(cfg["seed"]), int(cfg["pca_dim"])
        )
        rows += r
    summary = summarise(rows)
    text = render(summary, info)
    print(text)
    if args.out:
        from kvroute.provenance import run_meta

        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        meta = run_meta(cfg.name, cfg.sha256, int(cfg["seed"]), notes="evidence_3b_eval dev").model_dump()
        out.with_suffix(".json").write_text(
            json.dumps({"meta": meta, "info": info, "gate": gate(summary), "summary": summary}, indent=1)
        )
        out.with_suffix(".txt").write_text(text + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
