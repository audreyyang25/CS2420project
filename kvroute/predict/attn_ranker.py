"""Trees + learned heads: the ranker `recompute_attn` uses (TODO #4; offline: RESULTS.md, predictors #4/#5).

The learned heads are a logistic regression over log attention masses (one input per decoder
layer x head), as in `evidence_3b_eval`; its score joins the trees' features (`evidence_model`), and
the trees rank a turn's units. On train the trees see the heads' score out of fold (grouped by
conversation), so they never see a score fitted on their own row. Fitted from the offline features
(`evidence_3b extract --split train`) on the machine that will use it: scikit-learn pickles do not
travel across versions.

    python -m kvroute.predict.attn_ranker fit --config evidence_3b_probe \
        --out kvroute/data/predict/attn_ranker.pkl
"""

from __future__ import annotations

import argparse
import logging
import pickle
from pathlib import Path

import numpy as np

from kvroute.predict.evidence import units
from kvroute.predict.evidence_3b_eval import EPS, _trees, b_features, fit_lr
from kvroute.predict.evidence_model import FEATURES, turn_features

log = logging.getLogger("kvroute.predict.attn_ranker")
DEFAULT_PATH = "kvroute/data/predict/attn_ranker.pkl"


class AttnRanker:
    def __init__(self, models: dict, meta: dict):
        self.models, self.meta = models, meta  # bench -> (heads_lr, trees)

    def n_features(self, bench: str) -> int:
        """The attention width the heads were fitted on: layers x heads of the probe model."""
        if bench not in self.models:
            raise KeyError(f"no attn ranker for benchmark {bench!r}; have {sorted(self.models)}")
        return int(self.models[bench][0][0].n_features_in_)  # the StandardScaler's width

    def scores(self, conv, t: int, last_answer, masses: np.ndarray) -> np.ndarray:
        if conv.benchmark not in self.models:
            raise KeyError(f"no attn ranker for benchmark {conv.benchmark!r}; have {sorted(self.models)}")
        heads, trees = self.models[conv.benchmark]
        n_units, n_feat = len(units(conv)), heads[0].n_features_in_  # the StandardScaler's width
        if masses.ndim != 3 or masses.shape[0] != n_units or masses.shape[1] * masses.shape[2] != n_feat:
            raise ValueError(
                f"{conv.conv_id}: masses of shape {masses.shape}, expected [{n_units} units, layers x heads "
                f"= {n_feat}] (wrong model or extraction)"
            )
        # [U, layers, heads] -> [U, layers*heads], layer-major: the order Turn.attn is stored in
        h = heads.predict_proba(np.log(masses.reshape(masses.shape[0], -1).astype(np.float32) + EPS))[:, 1]
        x = np.asarray(turn_features(conv, t, last_answer), dtype=np.float32)
        return trees.predict_proba(np.column_stack([x, h]))[:, 1]

    def rank(self, conv, t: int, last_answer, masses: np.ndarray) -> list[tuple[int, int]]:
        us, s = units(conv), self.scores(conv, t, last_answer, masses)
        return [us[i] for i in sorted(range(len(us)), key=lambda i: (-s[i], i))]

    def save(self, path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump({"models": self.models, "meta": self.meta, "features": FEATURES}, f)

    @classmethod
    def load(cls, path) -> AttnRanker:
        with open(path, "rb") as f:
            d = pickle.load(f)  # our own file, written by `fit`
        if d.get("features") != FEATURES:
            raise ValueError(f"{path}: written with a different trees feature list; refit it")
        return cls(d["models"], d["meta"])


def fit(turns_by_bench: dict, seed: int = 0) -> AttnRanker:
    import sklearn

    models, meta = {}, {}
    for bench, turns in turns_by_bench.items():
        y = np.concatenate([x.y for x in turns])
        g = np.concatenate([[x.conv_id] * len(x.y) for x in turns])
        heads, oof, C = fit_lr(np.vstack([b_features(x) for x in turns]), y, g)
        X = np.vstack([x.tree_x for x in turns])
        trees = _trees(seed).fit(np.column_stack([X, oof]), y)
        models[bench] = (heads, trees)
        meta[bench] = {
            "C": C,
            "n_turns": len(turns),
            "n_conv": len({x.conv_id for x in turns}),
            "heads_score_on_train": "out-of-fold",
            "sklearn": sklearn.__version__,
            "seed": seed,
        }
        log.info("[attn_ranker] %s: %s", bench, meta[bench])
    return AttnRanker(models, meta)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fit")
    f.add_argument("--config", default="evidence_3b_probe")
    f.add_argument("--out", default=DEFAULT_PATH)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    import kvroute.bench  # noqa: F401  (registers the adapters)
    from kvroute.bench.base import load_benchmark
    from kvroute.config import load_config
    from kvroute.predict.evidence_3b_eval import load_turns

    cfg = load_config(args.config)
    root = cfg.out_path()
    turns = {}
    for bench in cfg["benchmarks"]:
        convs = {c.conv_id: c for c in load_benchmark(bench, split="train")}
        turns[bench] = load_turns(convs, root / "train" / bench)
        if not turns[bench]:
            raise SystemExit(
                f"no train features for {bench} under {root}/train; run evidence_3b extract --split train"
            )
    fit(turns, seed=int(cfg["seed"])).save(args.out)
    log.info("[attn_ranker] wrote %s", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
