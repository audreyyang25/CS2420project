"""What the router believes before it commits: q-hat (each model's quality on this turn) and l-hat
(the quality a handoff loses). Fitted on TRAIN conversations only; the simulator runs on test.

q-hat(m, turn)  a gradient-boosted regressor per model, predicting that model's COLD task score
                from pre-commit inputs: history length, turn index, benchmark, and the question's
                text features (predict/features.py). This is what lets a router escalate on hard
                turns and come back down on easy ones; it is the same signal for every policy, so
                policies differ only in how they hand the context over. Falls back to the model's
                per-benchmark train mean when there is too little to fit.
l-hat(h, turn)  (1 - P(safe)) * D, for a lossy handoff (translated, text, hybrid_N). D is the mean
                score lost against the same turn's cold answer on train turns that were NOT safe.
                P(safe) is Part B's per-turn prediction (predict/train.py's predictions.jsonl, the
                headline model per pair x condition) when given, else the handoff's train base rate.
                warm, cold and resume_N are lossless (up to bf16 rounding): l-hat = 0.
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

from kvroute.labels.validate import pair_label
from kvroute.predict.features import text_features, vectorise
from kvroute.route.table import Key, Option, Outcome, history_at

LOSSLESS = ("warm", "cold")


def is_lossy(cond: str) -> bool:
    return not (cond in LOSSLESS or cond.startswith("resume_"))


def turn_features(key: Key, history: int, conv=None) -> dict[str, float]:
    bench, _, t = key
    f = {"log_history_tokens": math.log1p(history), "turn_idx": float(t), f"bench={bench}": 1.0}
    if conv is not None:
        f.update(text_features(conv, t))
    return f


def cold_score(cell: dict[Option, Outcome], m: str) -> float | None:
    """Model m's cold score on this turn: the src-rollout cold if recorded, else its own-trajectory cold."""
    src = [o for (f, to, c), o in cell.items() if to == m and c == "cold" and f != m and o.score is not None]
    if src:
        return src[0].score
    own = cell.get((m, m, "cold"))
    return own.score if own is not None else None


class QualityModel:
    MIN_FIT = 30

    def __init__(self, models, columns, fallback, convs):
        self.models, self.columns, self.fallback, self.convs = models, columns, fallback, convs

    @classmethod
    def fit(cls, train_cells: dict, model_slugs: list[str], convs: dict, seed: int = 0) -> QualityModel:
        from sklearn.ensemble import HistGradientBoostingRegressor

        models, columns, fallback = {}, {}, {}
        for m in model_slugs:
            feats, ys, by_bench = [], [], defaultdict(list)
            for key, cell in train_cells.items():
                y = cold_score(cell, m)
                if y is None:
                    continue
                feats.append(turn_features(key, history_at(cell), convs.get(key[:2])))
                ys.append(y)
                by_bench[key[0]].append(y)
            fallback[m] = {b: float(np.mean(v)) for b, v in by_bench.items()}
            fallback[m]["*"] = float(np.mean(ys)) if ys else 0.0
            if len(ys) >= cls.MIN_FIT and np.ptp(ys) > 0:
                X, columns[m] = vectorise(feats)
                models[m] = HistGradientBoostingRegressor(
                    max_depth=3, max_iter=200, learning_rate=0.05, min_samples_leaf=20, random_state=seed
                ).fit(X, np.asarray(ys))
        return cls(models, columns, fallback, convs)

    def predict(self, m: str, key: Key, history: int, frm: str | None = None) -> float:
        """`frm` (who wrote the history) is unused here; MTRouterQ, the drop-in alternative, reads it."""
        if m in self.models:
            X, _ = vectorise([turn_features(key, history, self.convs.get(key[:2]))], self.columns[m])
            return float(self.models[m].predict(X)[0])
        fb = self.fallback.get(m, {})
        return fb.get(key[0], fb.get("*", 0.0))


class LossModel:
    def __init__(self, base: dict, drop: dict, per_turn: dict):
        self.base, self.drop, self.per_turn = base, drop, per_turn

    @classmethod
    def fit(cls, train_cells: dict, predictions: Path | None = None) -> LossModel:
        safe: dict[Option, list[bool]] = defaultdict(list)
        lost: dict[Option, list[float]] = defaultdict(list)
        for cell in train_cells.values():
            for (frm, to, cond), o in cell.items():
                if not is_lossy(cond) or o.is_safe is None:
                    continue
                safe[(frm, to, cond)].append(o.is_safe)
                cold = cell.get((frm, to, "cold"))
                if not o.is_safe and cold and cold.score is not None and o.score is not None:
                    lost[(frm, to, cond)].append(cold.score - o.score)
        base = {k: float(np.mean(v)) for k, v in safe.items()}
        everything = [x for v in lost.values() for x in v]
        overall = float(np.mean(everything)) if everything else 0.0
        drop = {k: float(np.mean(lost[k])) if lost[k] else overall for k in safe}
        return cls(base, drop, _load_predictions(predictions) if predictions else {})

    def p_safe(self, opt: Option, key: Key, use_predictor: bool = True) -> float:
        frm, to, cond = opt
        if use_predictor:
            p = self.per_turn.get((pair_label(frm, to), *key, cond))
            if p is not None:
                return p
        return self.base.get(opt, 0.5)

    def predict(self, opt: Option, key: Key, use_predictor: bool = True) -> float:
        if not is_lossy(opt[2]):
            return 0.0
        return (1.0 - self.p_safe(opt, key, use_predictor)) * self.drop.get(opt, 0.0)


def _load_predictions(path: Path) -> dict:
    """Part B's P(safe), for the headline model of each (pair, condition) in summary.json beside it."""
    summary = json.loads((path.parent / "summary.json").read_text())
    head = {
        (e["pair"], e["condition"]): (e["feature_set"], e["kind"])
        for e in summary["results"]
        if e["headline"]
    }
    out = {}
    for line in path.read_text().splitlines()[1:]:
        p = json.loads(line)
        if p["task"] != "clf" or head.get((p["pair"], p["condition"])) != (p["feature_set"], p["kind"]):
            continue
        out[(p["pair"], p["benchmark"], p["conv_id"], p["turn_idx"], p["condition"])] = p["pred"]
    return out
