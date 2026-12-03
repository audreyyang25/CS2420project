"""Cross-encoder inside the trees: the ranker `recompute_xenc` and `recompute_precisexenc` use.

Wency's predictor #3 (RESULTS.md, "Rankers that read the words", 2026-12-02), served per turn: a
cross-encoder fine-tuned on train part A scores (previous question, previous answer, this question)
against every unit; with bge-small cosines and Audrey's features (`evidence_model.FEATURES`) it feeds
trees fitted on train part B (`evidence_neural`'s `trees_xft`). Every feature is built by
`evidence_neural`, offline and live, so the two cannot drift (`tests/test_xenc_ranker.py` checks they
agree row for row). Live, the previous answer is the one the history holds (the 3B's own), never gold.

    python -m kvroute.predict.xenc_ranker fit --out kvroute/data/predict/xenc/xenc_ranker.pkl

Fitted once (on a laptop whose library versions match the pods) and copied to every pod: see
docs/superpowers/specs/2026-12-03-fulldev-selectors-design.md, D7.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import pickle
from collections import OrderedDict
from pathlib import Path

import numpy as np

from kvroute.predict import evidence_neural as en
from kvroute.predict.evidence import units
from kvroute.predict.evidence_model import FEATURES, turn_features

log = logging.getLogger("kvroute.predict.xenc_ranker")
DEFAULT_PATH = "kvroute/data/predict/xenc/xenc_ranker.pkl"
COLUMNS = ("base", "dense_q", "dense_ctx", "xft")  # evidence_neural's trees_xft, in its order
MAX_MEMO_CONVS = 16  # conversations whose unit embeddings are kept
N_EXTRA = 9  # three group_features columns each for dense q, dense ctx and xft


def _columns(base, dense_q, dense_ctx, xft, turn) -> np.ndarray:
    return np.hstack(
        [
            np.asarray(base, dtype=np.float64),
            en.group_features(dense_q, turn),
            en.group_features(dense_ctx, turn),
            en.group_features(xft, turn),
        ]
    )


def _save_dense(name: str, out_dir) -> None:
    """Write the dense encoder (tokenizer + model) into `out_dir`, so the archive carries it: the pods
    run offline (`HF_HUB_OFFLINE=1`) and have no copy of `name` in their hub cache."""
    tok, model = en._from_pretrained("encoder", name)
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out_dir)
    tok.save_pretrained(out_dir)


def _relative(d, root: Path, what: str) -> str:
    try:
        return str(Path(d).resolve().relative_to(root.resolve()))
    except ValueError:
        raise ValueError(
            f"{d}: the {what} must sit under the pickle's folder ({root}) so the archive is relocatable"
        ) from None


class XencRanker:
    def __init__(self, trees: dict, xft_dirs: dict, meta: dict, dense: str):
        """`dense` is the folder of the dense encoder (saved by `fit` under the pickle's folder)."""
        self.trees, self.xft_dirs, self.meta, self.dense = trees, xft_dirs, meta, str(dense)
        # (benchmark, conv_id, sha1 of the document) -> [U, d]: a server indexes the document once
        self._unit_vecs: OrderedDict = OrderedDict()

    @property
    def models(self) -> dict:
        return self.trees

    def warm(self) -> None:
        """Load every model and run each once, so neither a missing model nor a lazy load (or the
        first CUDA kernels) lands inside a timed turn. `labels/run.py` calls it once at startup; an
        OSError here means a model folder is missing or broken."""
        en.load_encoder(self.dense)
        en.embed(["warm up"], self.dense)
        for d in self.xft_dirs.values():
            en.load_cross(d)
            en.cross_scores(d, ["warm up"], ["warm up"])

    def prepare(self, conv) -> None:
        """Embed `conv`'s units once. Called outside the selector's timed compute."""
        self._units_of(conv)

    def _units_of(self, conv) -> np.ndarray:
        key = (conv.benchmark, conv.conv_id, hashlib.sha1(conv.system.encode()).hexdigest())
        if key in self._unit_vecs:
            self._unit_vecs.move_to_end(key)
            return self._unit_vecs[key]
        vecs = en.embed([conv.system[a:b] for a, b in units(conv)], self.dense)
        self._unit_vecs[key] = vecs
        while len(self._unit_vecs) > MAX_MEMO_CONVS:
            self._unit_vecs.popitem(last=False)
        return vecs

    def features(self, conv, t: int, last_answer: str | None) -> np.ndarray:
        if conv.benchmark not in self.trees:
            raise KeyError(f"no xenc ranker for benchmark {conv.benchmark!r}; have {sorted(self.trees)}")
        us = units(conv)
        if not us:
            raise ValueError(f"{conv.conv_id}: no document units to rank")
        uv = self._units_of(conv)
        q = en.queries(conv, t, last_answer)
        qv = en.embed([en.DENSE_QUERY_PREFIX + q["q"], en.DENSE_QUERY_PREFIX + q["ctx"]], self.dense)
        text = [conv.system[a:b] for a, b in us]
        xft = en.cross_scores(self.xft_dirs[conv.benchmark], [q["tagged"]] * len(us), text)
        turn = [0] * len(us)
        X = _columns(turn_features(conv, t, last_answer), uv @ qv[0], uv @ qv[1], xft, turn)
        if X.shape[1] != len(FEATURES) + N_EXTRA:
            raise ValueError(f"{X.shape[1]} feature columns, expected {len(FEATURES) + N_EXTRA}")
        return X

    def scores(self, conv, t: int, last_answer: str | None) -> np.ndarray:
        X = self.features(conv, t, last_answer)
        return self.trees[conv.benchmark].predict_proba(X)[:, 1]

    def rank(self, conv, t: int, last_answer: str | None) -> list[tuple[int, int]]:
        us, s = units(conv), self.scores(conv, t, last_answer)
        return [us[i] for i in sorted(range(len(us)), key=lambda i: (-s[i], i))]

    def save(self, path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        rel = {b: _relative(d, path.parent, "fine-tuned models") for b, d in self.xft_dirs.items()}
        dense = _relative(self.dense, path.parent, "dense encoder")
        with open(path, "wb") as f:
            pickle.dump(
                {
                    "trees": self.trees,
                    "xft_dirs": rel,
                    "meta": self.meta,
                    "dense": dense,
                    "features": [*FEATURES, *COLUMNS[1:]],
                },
                f,
            )

    @classmethod
    def load(cls, path) -> XencRanker:
        path = Path(path)
        with open(path, "rb") as f:
            d = pickle.load(f)  # our own file, written by `save`
        if d.get("features") != [*FEATURES, *COLUMNS[1:]]:
            raise ValueError(f"{path}: written with a different feature list; refit it")
        dirs = {b: str(path.parent / r) for b, r in d["xft_dirs"].items()}
        for b, p in dirs.items():
            if not (Path(p) / "config.json").exists():
                raise FileNotFoundError(f"{path}: the fine-tuned cross-encoder for {b!r} is missing at {p}")
        dense = path.parent / d["dense"]
        if not (dense / "config.json").exists():
            raise FileNotFoundError(f"{path}: the dense encoder is missing at {dense}")
        return cls(d["trees"], dirs, d["meta"], str(dense))


def fit(
    convs_by_bench: dict, out_dir, limit_a=1500, limit_b=1000, epochs: int = 2, seed: int = 0
) -> XencRanker:
    """Per benchmark: fine-tune on part A (reused only if `finetune.json` there matches), fit the trees
    on part B's dense + fine-tuned features, exactly as evidence_neural's `trees_xft`."""
    import sklearn

    out_dir = Path(out_dir)
    trees, dirs, meta = {}, {}, {}
    dense = out_dir / "dense"
    if (dense / "config.json").exists():
        log.info("[xenc_ranker] reusing the dense encoder at %s", dense)
    else:
        log.info("[xenc_ranker] saving the dense encoder %s to %s", en.DENSE, dense)
        _save_dense(en.DENSE, dense)
    for bench, train in convs_by_bench.items():
        A = en.capped([c for c in train if en.part(c.conv_id) == "A"], limit_a)
        B = en.capped([c for c in train if en.part(c.conv_id) == "B"], limit_b)
        dA, dB = en.collect(A), en.collect(B)
        for part, d in (("A", dA), ("B", dB)):
            if not len(d["y"]):
                raise ValueError(f"{bench}: part {part} collected no rows; nothing to fit")
        if len(set(np.asarray(dB["y"]).tolist())) < 2:
            raise ValueError(f"{bench}: part B's labels have a single class; the trees cannot be fitted")
        ft = out_dir / bench / "xft"
        want = {
            "epochs": epochs,
            "seed": seed,
            "limit_a": limit_a,
            "A_conv": len(A),
            "A_rows": len(dA["y"]),
            "base": en.XENC,
        }
        stamp = ft / "finetune.json"
        if stamp.exists() and json.loads(stamp.read_text()) == want:
            log.info("[xenc_ranker] %s: reusing the fine-tune at %s", bench, ft)
        elif ft.exists():
            raise RuntimeError(
                f"{ft} exists but was not made with these settings ({want}); delete the folder to refit"
            )
        else:
            log.info("[xenc_ranker] %s: fine-tuning on part A (%d conversations)", bench, len(A))
            en.finetune(dA, ft, epochs=epochs, seed=seed)
            stamp.write_text(json.dumps(want))
        dn = en.dense_scores(dB, str(dense))
        xf = en.xenc_scores(dB, str(ft), "tagged")
        X = _columns(dB["X"], dn["q"], dn["ctx"], xf, dB["turn"])
        trees[bench] = en._fit_trees(X, dB["y"], seed)
        dirs[bench] = str(ft)
        meta[bench] = {
            "A_conv": len(A),
            "B_conv": len(B),
            "A_rows": len(dA["y"]),
            "B_rows": len(dB["y"]),
            "epochs": epochs,
            "seed": seed,
            "sklearn": sklearn.__version__,
            "device": str(en.device()),
            "previous_answer_in_training": "gold",
            "previous_answer_live": "the history's own",
        }
        log.info("[xenc_ranker] %s: %s", bench, meta[bench])
    return XencRanker(trees, dirs, meta, str(dense))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fit")
    f.add_argument("--out", default=DEFAULT_PATH)
    f.add_argument("--benchmarks", default="convfinqa,coqa,quac")
    f.add_argument("--limit-a", type=int, default=1500)
    f.add_argument("--limit-b", type=int, default=1000)
    f.add_argument("--epochs", type=int, default=2)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    import kvroute.bench  # noqa: F401  (registers the adapters)
    from kvroute.bench.base import load_benchmark

    convs = {b: list(load_benchmark(b, split="train")) for b in args.benchmarks.split(",") if b}
    out = Path(args.out)
    ranker = fit(convs, out.parent, args.limit_a, args.limit_b, args.epochs, seed=0)
    ranker.save(out)
    log.info("[xenc_ranker] wrote %s", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
