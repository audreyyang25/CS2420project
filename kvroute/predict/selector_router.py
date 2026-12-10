"""A per-turn router among cache-repair selectors (predictor #9), trained and scored from records.

    python -m kvroute.predict.selector_router 'kvroute/data/recompute/labels_rare20_*.src.jsonl' \\
        --candidates recompute_tail,recompute_predicted,recompute_rare --target dnll \\
        --out archive/preliminary/results/selector_router_rare20

Written 2026-12-01. labels/headroom.py asked whether choosing a selector turn by turn could beat the
best single selector per benchmark: an oracle choosing by the gold answer's NLL gains 3-4 points on
CoQA/QuAC, and choosing by KL gains nothing. This asks whether a router can find that gain from what
it knows BEFORE the turn is answered.

Every candidate is recorded on the same turn with the same history (the `src` rollout does not
depend on how earlier turns were repaired), so a router's choice is scored exactly by reading the
chosen candidate's record. No GPU run is needed beyond the one that labelled the candidates.

**The model.** For each candidate c after the first (the reference), a regression predicts
y_c - y_ref on this turn, where y is the target metric (`dnll` by default, or `kl`, or `drop`, all
lower-is-better against `cold`). The router takes the candidate with the lowest prediction; the
reference counts as 0. Predicting the difference, not y, removes turn difficulty, which moves every
candidate together and would swamp the signal. One model is pooled over benchmarks with the
benchmark as an input, so a per-benchmark rule is inside what it can learn. `ridge` (default:
imputed, standardised, its penalty chosen by internal CV) or `gbt` (shallow boosted trees).

**Inputs** (`predict/features.py`; each known before the answer, never an outcome field):
  cheap       history length, turn index, prompt length, benchmark
  tail_probe  the deployable tail probe (labels/run.py `tail_probe`), where recorded
  text        (--text) the question against the passage and the earlier questions; needs the
              benchmark staged, else NaN for that benchmark, with a warning
  ranker      (--evidence-model PATH) the learned evidence ranker's confidence on this turn: its
              top unit's score, the margin to the second, the mean, the number of units, where the
              top unit lies. The records do not hold the history's previous answer, so the ranker is
              called without it (its weaker no-answer mode, the conservative choice).

**Training data: dev, not train.** The evidence ranker is fitted on the train split, so on train
its `predicted` selector is scored in-sample, and a router trained there would learn to trust it
more than it deserves. Dev records are out-of-sample for the ranker. So without `--eval`, the router
is scored by conversation-grouped K-fold cross-validation over the given records (default 5 folds):
every turn is scored by a router that never saw its conversation, and the fixed rival is chosen on
the training folds too. With `--eval GLOB`, it is trained on RECORDS and scored on the `--eval`
records: dev -> test, for the final analysis.

**Report**, per benchmark, on the turns where every candidate has the target metric:
  each candidate on every turn; `fixed`, the best candidate by the target on the training data for
  that benchmark (the rule a router must beat); `router`; `oracle`, the best candidate per turn by
  the target (an upper bound: it reads the outcome). Router vs fixed and oracle vs fixed, paired by
  turn on drop / kl / dnll with 95% conversation-bootstrap intervals (positive = better than fixed),
  the share of the oracle's gain the router captures on the target, and TTFT against cold.

A gain only on the metric the router was trained on is partly the model fitting noise (headroom.py's
caveat); a gain that also shows on the other metrics is the honest one. CPU only.
"""

from __future__ import annotations

import argparse
import glob
import json
import logging
import math
import pickle
import statistics
from collections import Counter
from pathlib import Path

from kvroute.labels.rebuild import collect, conv_bootstrap_ci
from kvroute.predict.features import build_features, routing_view, vectorise

log = logging.getLogger("kvroute.predict.selector_router")

METRICS = {"drop": "score_drop", "kl": "kl_cold_vs_cond", "dnll": "delta_nll_gold"}


def _value(rec, metric: str) -> float | None:
    v = getattr(rec, METRICS[metric], None)
    if v is None:
        return None
    return 100.0 * float(v) if metric == "drop" else float(v)


def turn_rows(turns: dict, candidates: list[str], target: str) -> list[dict]:
    """One row per src turn where every candidate has a record with the target metric."""
    rows = []
    for key, by in sorted(turns.items()):
        if not set(candidates) <= set(by) or any(_value(by[c], target) is None for c in candidates):
            continue
        rows.append({"bench": key[0], "conv": key[1], "turn": key[2], "by": by})
    return rows


def ranker_features(model, conv, turn_idx: int) -> dict[str, float]:
    """The evidence ranker's confidence on this turn, from the question and the document alone."""
    s = model.scores(conv, turn_idx, None)
    if not s:
        return {}
    order = sorted(range(len(s)), key=lambda i: (-s[i], i))
    top, second = s[order[0]], (s[order[1]] if len(s) > 1 else 0.0)
    return {
        "rank_top": top,
        "rank_margin": top - second,
        "rank_mean": sum(s) / len(s),
        "rank_log_units": math.log(len(s)),
        "rank_top_pos": order[0] / max(1, len(s) - 1),
    }


def row_features(row: dict, candidates: list[str], groups: list[str], convs=None, ranker=None) -> dict:
    """Pre-commit features of a turn. Every condition of a turn shares them (history, turn, probe),
    so the first candidate's routing view stands for the turn; outcome fields never get here."""
    view = routing_view(row["by"][candidates[0]])
    conv = (convs or {}).get((row["bench"], row["conv"]))
    out = build_features(view, [g for g in groups if g != "text"])
    if "text" in groups and conv is not None:
        out.update(build_features(view, ["text"], conv))
    if ranker is not None and conv is not None:
        out.update(ranker_features(ranker, conv, row["turn"]))
    return out


def load_convs(rows: list[dict]) -> dict:
    """(benchmark, conv_id) -> Conversation for the rows' benchmarks that are staged here."""
    from kvroute.bench.base import load_benchmark

    out = {}
    for bench in sorted({r["bench"] for r in rows}):
        try:
            for conv in load_benchmark(bench):
                out[(bench, conv.conv_id)] = conv
        except Exception as e:  # not staged on this machine: its text/ranker features stay NaN
            log.warning(
                "[router] %s is not loadable here (%s): its text and ranker features are NaN", bench, e
            )
    return out


class SelectorRouter:
    """Predicts each candidate's target metric relative to the first; picks the lowest."""

    def __init__(self, candidates: list[str], target: str = "dnll", model: str = "ridge", seed: int = 0):
        if len(candidates) < 2:
            raise ValueError("a router needs at least two candidates")
        self.candidates, self.target, self.model, self.seed = list(candidates), target, model, seed
        self.columns: list[str] | None = None
        self.models: list = []

    def _regressor(self):
        import numpy as np

        if self.model == "gbt":
            from sklearn.ensemble import HistGradientBoostingRegressor

            return HistGradientBoostingRegressor(
                max_depth=3,
                min_samples_leaf=20,
                learning_rate=0.05,
                max_iter=200,
                l2_regularization=1.0,
                random_state=self.seed,
            )
        from sklearn.impute import SimpleImputer
        from sklearn.linear_model import RidgeCV
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        return make_pipeline(
            SimpleImputer(strategy="median", keep_empty_features=True),
            StandardScaler(),
            RidgeCV(alphas=np.logspace(-2, 4, 13)),
        )

    def fit(self, X, Y):
        """X: features; Y: n x len(candidates) target values (lower is better)."""
        import numpy as np

        Y = np.asarray(Y, dtype=float)
        self.models = []
        for j in range(1, len(self.candidates)):
            reg = self._regressor()
            reg.fit(X, Y[:, j] - Y[:, 0])
            self.models.append(reg)
        return self

    def predict_delta(self, X):
        import numpy as np

        return np.column_stack([np.zeros(len(X)), *[m.predict(X) for m in self.models]])

    def predict(self, X) -> list[int]:
        """Index into `candidates` of the choice on each row (ties go to the earlier candidate)."""
        d = self.predict_delta(X)
        return [int(min(range(d.shape[1]), key=lambda j: (d[i, j], j))) for i in range(d.shape[0])]


def fixed_rule(rows: list[dict], Y, candidates: list[str]) -> dict:
    """Per benchmark, the candidate with the lowest mean target on these rows; None -> overall."""
    import numpy as np

    Y = np.asarray(Y, dtype=float)
    out = {None: int(np.argmin(Y.mean(axis=0)))}
    for bench in {r["bench"] for r in rows}:
        idx = [i for i, r in enumerate(rows) if r["bench"] == bench]
        out[bench] = int(np.argmin(Y[idx].mean(axis=0)))
    return out


def _matrix(rows, candidates, target):
    return [[_value(r["by"][c], target) for c in candidates] for r in rows]


def cross_validate(rows, X, candidates, target, folds=5, model="ridge", seed=0):
    """Out-of-fold (router pick, fixed pick) per row, folds grouped by conversation."""
    import numpy as np
    from sklearn.model_selection import GroupKFold

    Y = np.asarray(_matrix(rows, candidates, target), dtype=float)
    groups = [f"{r['bench']}/{r['conv']}" for r in rows]
    k = min(folds, len(set(groups)))
    if k < 2:
        raise SystemExit("cross-validation needs at least 2 conversations")
    router_pick, fixed_pick = [0] * len(rows), [0] * len(rows)
    for tr, te in GroupKFold(n_splits=k).split(X, groups=groups):
        r = SelectorRouter(candidates, target, model, seed).fit(X[tr], Y[tr])
        fixed = fixed_rule([rows[i] for i in tr], Y[tr], candidates)
        for i, p in zip(te, r.predict(X[te]), strict=True):
            router_pick[i] = p
            fixed_pick[i] = fixed.get(rows[i]["bench"], fixed[None])
    return router_pick, fixed_pick


def evaluate(rows, router_pick, fixed_pick, candidates, target) -> list[dict]:
    """Per benchmark: every policy's mean on each metric, router and oracle against fixed."""
    out = []
    for bench in sorted({r["bench"] for r in rows}):
        idx = [i for i, r in enumerate(rows) if r["bench"] == bench]
        oracle = {
            i: min(range(len(candidates)), key=lambda j: (_value(rows[i]["by"][candidates[j]], target), j))
            for i in idx
        }
        picks = {
            "router": {i: router_pick[i] for i in idx},
            "fixed": {i: fixed_pick[i] for i in idx},
            "oracle": oracle,
            **{c: dict.fromkeys(idx, j) for j, c in enumerate(candidates)},
        }

        def val(i, j, m):
            return _value(rows[i]["by"][candidates[j]], m)

        s = {
            "benchmark": bench,
            "n_turns": len(idx),
            "n_conv": len({rows[i]["conv"] for i in idx}),
            "target": target,
            "choices": {
                p: {candidates[j]: n / len(idx) for j, n in Counter(picks[p].values()).items()}
                for p in ("router", "fixed", "oracle")
            },
            "means": {},
        }
        for p, pick in picks.items():
            for m in METRICS:
                v = [x for i in idx if (x := val(i, pick[i], m)) is not None]
                s["means"][f"{p}|{m}"] = sum(v) / len(v) if v else None
            ratios = [
                rows[i]["by"][candidates[pick[i]]].ttft_ms / rows[i]["by"]["cold"].ttft_ms
                for i in idx
                if "cold" in rows[i]["by"] and rows[i]["by"]["cold"].ttft_ms
            ]
            s["means"][f"{p}|ttft_vs_cold"] = statistics.median(ratios) if ratios else None
        for p in ("router", "oracle"):
            for m in METRICS:
                pairs = [
                    (rows[i]["conv"], a - b)
                    for i in idx
                    if (a := val(i, fixed_pick[i], m)) is not None
                    and (b := val(i, picks[p][i], m)) is not None
                ]
                if not pairs:
                    continue
                lo, hi = conv_bootstrap_ci(pairs)
                s[f"{p}_gain_{m}"] = sum(d for _, d in pairs) / len(pairs)
                s[f"{p}_gain_{m}_lo"], s[f"{p}_gain_{m}_hi"] = lo, hi
        o = s.get(f"oracle_gain_{target}")
        s["captured"] = s.get(f"router_gain_{target}") / o if o and o > 0 else None
        out.append(s)
    return out


def _fmt(v, w=9, d=3) -> str:
    return ("--" if v is None else f"{v:.{d}f}").rjust(w)


def render(summary: list[dict], candidates: list[str], how: str) -> str:
    if not summary:
        return "no turns where every candidate has the target metric"
    lines = [f"candidates: {', '.join(candidates)}; target {summary[0]['target']}; {how}", ""]
    for s in summary:
        ch = s["choices"]["router"]
        lines.append(
            f"{s['benchmark']}: {s['n_turns']} turns, {s['n_conv']} conversations; router picks "
            + ", ".join(f"{c} {ch.get(c, 0):.0%}" for c in candidates)
            + f"; fixed = {', '.join(f'{c} {v:.0%}' for c, v in s['choices']['fixed'].items())}"
        )
        lines.append(f"  {'':22} {'drop (pts)':>10} {'kl':>9} {'dnll':>9} {'TTFT/cold':>10}")
        for p in [*candidates, "fixed", "router", "oracle"]:
            vals = [s["means"].get(f"{p}|{m}") for m in (*METRICS, "ttft_vs_cold")]
            lines.append(
                f"  {p:22} {_fmt(vals[0], 10, 2)} {_fmt(vals[1])} {_fmt(vals[2])} {_fmt(vals[3], 10, 2)}"
            )
        for p in ("router", "oracle"):
            cells = []
            for m in METRICS:
                g, lo, hi = s.get(f"{p}_gain_{m}"), s.get(f"{p}_gain_{m}_lo"), s.get(f"{p}_gain_{m}_hi")
                if g is None:
                    continue
                ci = f" [{lo:+.3f}, {hi:+.3f}]" if lo is not None else ""
                cells.append(f"{m} {g:+.3f}{ci}")
            lines.append(f"  {p} vs fixed (positive = better): " + "; ".join(cells))
        cap = s.get("captured")
        lines.append(f"  share of the oracle's gain captured: {'--' if cap is None else f'{cap:.0%}'}")
        lines.append("")
    return "\n".join(lines)


def _paths(patterns) -> list[str]:
    paths = sorted({p for pat in patterns for p in glob.glob(pat)})
    return [p for p in paths if ".dryrun." not in Path(p).name]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("records", nargs="+", help="TurnRecord JSONL paths or globs (the training records)")
    ap.add_argument(
        "--candidates", required=True, help="comma-separated conditions; the first is the reference"
    )
    ap.add_argument("--target", choices=sorted(METRICS), default="dnll")
    ap.add_argument("--model", choices=("ridge", "gbt"), default="ridge")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--text", action="store_true", help="add the question's text features")
    ap.add_argument("--evidence-model", default=None, help="add the evidence ranker's confidence")
    ap.add_argument("--eval", nargs="+", default=None, help="score on these records instead of CV")
    ap.add_argument("--save", default=None, help="pickle the router trained on all RECORDS here")
    ap.add_argument("--out", default=None, help="write <stem>.json and <stem>.txt")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    candidates = [c.strip() for c in args.candidates.split(",") if c.strip()]
    groups = ["cheap", "tail_probe", *(["text"] if args.text else [])]
    ranker = None
    if args.evidence_model:
        from kvroute.predict.evidence_model import EvidenceModel

        ranker = EvidenceModel.load(args.evidence_model)
    paths = _paths(args.records)
    if not paths:
        raise SystemExit(f"no records match {args.records}")
    rows = turn_rows(collect(paths), candidates, args.target)
    if not rows:
        raise SystemExit(f"no turn has every candidate of {candidates} with {args.target}")
    eval_paths = _paths(args.eval) if args.eval else []
    eval_rows = turn_rows(collect(eval_paths), candidates, args.target) if args.eval else []
    if args.eval and not eval_rows:
        raise SystemExit(f"no --eval turn has every candidate of {candidates} with {args.target}")
    convs = load_convs(rows + eval_rows) if (args.text or ranker) else {}

    import numpy as np

    X, columns = vectorise([row_features(r, candidates, groups, convs, ranker) for r in rows])
    if args.eval:
        Y = np.asarray(_matrix(rows, candidates, args.target), dtype=float)
        router = SelectorRouter(candidates, args.target, args.model).fit(X, Y)
        fixed = fixed_rule(rows, Y, candidates)
        Xe, _ = vectorise([row_features(r, candidates, groups, convs, ranker) for r in eval_rows], columns)
        picks = router.predict(Xe)
        fixed_pick = [fixed.get(r["bench"], fixed[None]) for r in eval_rows]
        summary = evaluate(eval_rows, picks, fixed_pick, candidates, args.target)
        how = f"trained on {len(rows)} turns, scored on {len(eval_rows)} held-out turns"
    else:
        router_pick, fixed_pick = cross_validate(rows, X, candidates, args.target, args.folds, args.model)
        summary = evaluate(rows, router_pick, fixed_pick, candidates, args.target)
        how = f"{min(args.folds, len({(r['bench'], r['conv']) for r in rows}))}-fold CV by conversation"
    how += f"; {args.model}; features {groups + (['ranker'] if ranker else [])}"
    text = render(summary, candidates, how)
    print(text)

    if args.save:
        Y = np.asarray(_matrix(rows, candidates, args.target), dtype=float)
        router = SelectorRouter(candidates, args.target, args.model).fit(X, Y)
        router.columns = columns
        Path(args.save).parent.mkdir(parents=True, exist_ok=True)
        with open(args.save, "wb") as f:
            pickle.dump({"router": router, "groups": groups}, f)
    if args.out:
        from kvroute.provenance import read_meta, run_meta

        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        meta = run_meta(
            "selector_router",
            "",
            0,
            notes=f"predict.selector_router; {how}; candidates {candidates}; target {args.target}",
        )
        sources = {p: (m.model_dump() if (m := read_meta(p)) else None) for p in paths + eval_paths}
        out.with_suffix(".json").write_text(
            json.dumps(
                {"meta": meta.model_dump(), "sources": sources, "columns": columns, "summary": summary},
                indent=1,
            ),
            encoding="utf-8",
        )
        out.with_suffix(".txt").write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
