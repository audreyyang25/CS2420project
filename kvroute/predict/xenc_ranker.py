"""Trees + fine-tuned cross-encoder + dense scores: the ranker `recompute_xenc` uses live.

Wency's predictor #3 "inside the trees" (`predict/evidence_neural.py`, scored offline on dev at
0.840 / 0.759 / 0.418 coverage, ConvFinQA / CoQA / QuAC), turned into a selector that runs per turn
at switch time so its cost can be timed inside TTFT. Same recipe, same split of train:

  part A (by a hash of the conv_id) fine-tunes `cross-encoder/ms-marco-MiniLM-L-6-v2`, one per
         benchmark, on (previous question, previous answer, this question) -> unit is evidence;
  part B is scored by it (held out from the fine-tune) and by `BAAI/bge-small-en-v1.5`, and the
         trees are fit on B with evidence_model's features + dense + fine-tuned scores.

At a turn, `rank` scores every document unit with both encoders, ON THIS TURN (no caching across
turns or conversations: the time is an upper bound on what a server that embeds a document once
would pay), and the trees order the units. Nothing reads an annotation or this turn's answer.

    python -m kvroute.predict.xenc_ranker fit --out kvroute/data/predict/xenc_ranker.pkl

Fit on the machine that will use it: scikit-learn pickles do not travel across versions. The
fine-tuned encoders are saved beside the pickle (`<stem>_xenc_<bench>/`).
"""

from __future__ import annotations

import argparse
import logging
import pickle
from pathlib import Path

import numpy as np

from kvroute.predict.evidence import units
from kvroute.predict.evidence_model import BENCHMARKS, FEATURES, turn_features
from kvroute.predict.evidence_neural import (
    DENSE,
    DENSE_QUERY_PREFIX,
    _fit_trees,
    capped,
    collect,
    dense_scores,
    finetune,
    group_features,
    part,
    queries,
    xenc_scores,
)

log = logging.getLogger("kvroute.predict.xenc_ranker")
DEFAULT_PATH = "kvroute/data/predict/xenc_ranker.pkl"
MAX_LENGTH = 192  # as evidence_neural's scorers


class XencRanker:
    """`models`: bench -> trees; `encoders`: bench -> folder of the fine-tuned cross-encoder."""

    def __init__(self, models: dict, encoders: dict, meta: dict, dense: str = DENSE):
        self.models, self.encoders, self.meta, self.dense = models, encoders, meta, dense
        self._loaded: dict = {}  # name -> (tokenizer, model), loaded on first use
        self._device = None

    # -------------------------------------------------------------------- encoders, loaded once

    def device(self):
        if self._device is None:
            from kvroute.predict.evidence_neural import device

            self._device = device()
        return self._device

    def to(self, dev):
        """Put every encoder this ranker loads on `dev` (the label runner's device)."""
        self._device = dev
        return self

    def _model(self, name: str, kind: str):
        if name not in self._loaded:
            from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer

            cls = AutoModel if kind == "dense" else AutoModelForSequenceClassification
            self._loaded[name] = (
                AutoTokenizer.from_pretrained(name),
                cls.from_pretrained(name).to(self.device()).eval(),
            )
        return self._loaded[name]

    def warm(self, benchmarks) -> None:
        """Load every encoder the benchmarks need before anything is timed."""
        self._model(self.dense, "dense")
        for b in benchmarks:
            self._model(str(self.encoders[b]), "xenc")

    # ------------------------------------------------------------------------ one turn's scores

    def _dense(self, texts: list[str], qs: list[str]) -> np.ndarray:
        """[len(qs), len(texts)] cosines, units and queries embedded together in one batch."""
        import torch

        tok, net = self._model(self.dense, "dense")
        enc = tok(texts + qs, truncation=True, max_length=MAX_LENGTH, padding=True, return_tensors="pt")
        with torch.no_grad():
            h = net(**enc.to(self.device())).last_hidden_state[:, 0]
        h = torch.nn.functional.normalize(h.float(), dim=-1)
        return (h[len(texts) :] @ h[: len(texts)].T).cpu().numpy()

    def _xenc(self, bench: str, query: str, texts: list[str]) -> np.ndarray:
        import torch

        tok, net = self._model(str(self.encoders[bench]), "xenc")
        enc = tok(
            [query] * len(texts),
            texts,
            truncation="longest_first",
            max_length=MAX_LENGTH,
            padding=True,
            return_tensors="pt",
        )
        with torch.no_grad():
            return net(**enc.to(self.device())).logits.float().squeeze(-1).cpu().numpy()

    def scores(self, conv, t: int, last_answer: str | None) -> np.ndarray:
        if conv.benchmark not in self.models:
            raise KeyError(f"no xenc ranker for benchmark {conv.benchmark!r}; have {sorted(self.models)}")
        us = units(conv)
        texts = [conv.system[a:b] for a, b in us]
        qs = queries(conv, t, last_answer)
        turn = np.zeros(len(us), dtype=np.int64)
        dn = self._dense(texts, [DENSE_QUERY_PREFIX + qs["q"], DENSE_QUERY_PREFIX + qs["ctx"]])
        ft = self._xenc(conv.benchmark, qs["tagged"], texts)
        X = np.hstack(
            [
                np.asarray(turn_features(conv, t, last_answer, us), dtype=np.float64),
                group_features(dn[0], turn),
                group_features(dn[1], turn),
                group_features(ft, turn),
            ]
        )
        return self.models[conv.benchmark].predict_proba(X)[:, 1]

    def rank(self, conv, t: int, last_answer: str | None = None) -> list[tuple[int, int]]:
        us, s = units(conv), self.scores(conv, t, last_answer)
        return [us[i] for i in sorted(range(len(us)), key=lambda i: (-s[i], i))]

    # ------------------------------------------------------------------------------- save/load

    def save(self, path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(
                {
                    "models": self.models,
                    "encoders": {b: str(p) for b, p in self.encoders.items()},
                    "meta": self.meta,
                    "dense": self.dense,
                    "features": FEATURES,
                },
                f,
            )

    @classmethod
    def load(cls, path) -> XencRanker:
        with open(path, "rb") as f:
            d = pickle.load(f)  # our own file, written by `fit`
        if d.get("features") != FEATURES:
            raise ValueError(f"{path}: written with a different trees feature list; refit it")
        missing = [p for p in d["encoders"].values() if not (Path(p) / "config.json").exists()]
        if missing:
            raise FileNotFoundError(f"{path}: fine-tuned cross-encoders not found: {missing}")
        return cls(d["models"], d["encoders"], d["meta"], d.get("dense", DENSE))


def fit(
    convs_by_bench: dict,
    enc_root: Path,
    limit_a: int = 1500,
    limit_b: int = 1000,
    epochs: int = 2,
    seed: int = 0,
) -> XencRanker:
    """`convs_by_bench`: bench -> train conversations. Wency's recipe and defaults."""
    import sklearn

    models, encoders, meta = {}, {}, {}
    for bench, train in convs_by_bench.items():
        A = capped([c for c in train if part(c.conv_id) == "A"], limit_a)
        B = capped([c for c in train if part(c.conv_id) == "B"], limit_b)
        dA, dB = collect(A), collect(B)
        enc_dir = enc_root / f"xenc_{bench}"
        if not (enc_dir / "config.json").exists():
            log.info(
                "[xenc_ranker] %s: fine-tuning the cross-encoder on %d part-A conversations", bench, len(A)
            )
            finetune(dA, enc_dir, epochs=epochs, seed=seed)
        dn = dense_scores(dB)
        ft = xenc_scores(dB, str(enc_dir), "tagged")
        X = np.hstack(
            [
                np.asarray(dB["X"], dtype=np.float64),
                group_features(dn["q"], dB["turn"]),
                group_features(dn["ctx"], dB["turn"]),
                group_features(ft, dB["turn"]),
            ]
        )
        models[bench] = _fit_trees(X, dB["y"], seed=seed)
        encoders[bench] = enc_dir
        meta[bench] = {
            "A_conv": len(A),
            "B_conv": len(B),
            "B_rows": len(dB["y"]),
            "epochs": epochs,
            "sklearn": sklearn.__version__,
            "seed": seed,
        }
        log.info("[xenc_ranker] %s: %s", bench, meta[bench])
    return XencRanker(models, encoders, meta)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fit")
    f.add_argument("--benchmarks", default=",".join(BENCHMARKS))
    f.add_argument("--out", default=DEFAULT_PATH)
    f.add_argument("--limit-a", type=int, default=1500)
    f.add_argument("--limit-b", type=int, default=1000)
    f.add_argument("--epochs", type=int, default=2)
    f.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    import kvroute.bench  # noqa: F401  (registers the adapters)
    from kvroute.bench.base import load_benchmark

    out = Path(args.out)
    convs = {b: list(load_benchmark(b, split="train")) for b in args.benchmarks.split(",") if b}
    ranker = fit(convs, out.parent / f"{out.stem}_enc", args.limit_a, args.limit_b, args.epochs, args.seed)
    ranker.save(out)
    log.info("[xenc_ranker] wrote %s", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
