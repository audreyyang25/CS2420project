"""Exhibit F3, and T2's feature ablations: predict per turn whether a handoff will hold quality.

For each model pair x lossy condition (`translated`, `text`, `hybrid_N`, on the `src` rollout --
`warm` and `resume_N` are lossless up to bf16 rounding and need no predictor), and for each
configured feature set x model kind:

    classify  is_safe          -> P(safe), the router's gate
    regress   delta_nll_gold   -> expected loss, continuous where F1 drops are mostly ties (T1)

Hyperparameters are chosen on `dev` (AUROC / Spearman), or by conversation-grouped CV on `train`
when dev has no labels yet; `test` is only ever scored, never selected on. The *headline* model
per (pair, condition) is the best deployable one on dev -- a feature set using a leaky group
(`features.LEAKY_GROUPS`) is reported as an upper bound and can never be the headline.

F3 is the fraction-transferred curve: sort test turns by predicted safety, hand off the safest
fraction f, and plot the cumulative mean true loss of what was handed off. Random is flat at the
mean loss; the oracle hands off every safe turn first. One number summarises it:

    gap_closed = (area_random - area_model) / (area_random - area_oracle)

over the whole curve -- 0 is no better than random, 1 is the oracle. It is computed for three
losses: `unsafe` (1 - is_safe), `score_drop` and `delta_nll_gold`.

Turns of one conversation are correlated, so `n_conv` is the sample size to quote, and a test set
below 8 conversations is flagged `underpowered`, as in T1.

    python -m kvroute.predict.train --config predict
"""

from __future__ import annotations

import argparse
import csv
import glob
import itertools
import json
import logging
import pickle
from collections import defaultdict
from pathlib import Path

import numpy as np

from kvroute.config import REPO, load_config
from kvroute.labels.validate import MIN_N, pair_label, spearman
from kvroute.predict.features import LEAKY_GROUPS, build_features, routing_view, vectorise
from kvroute.provenance import META_KEY, read_jsonl, run_meta

log = logging.getLogger("kvroute.predict.train")
LOSSY_KINDS = ("translated", "text", "hybrid")
LOSSES = ("unsafe", "score_drop", "delta_nll_gold")
FRACTIONS = np.round(np.linspace(0.05, 1.0, 20), 2)


# ------------------------------------------------------------------------------------ records


def record_paths(patterns: list[str]) -> list[Path]:
    """Every file the globs match, in config order, without dry-run output (`*.dryrun.jsonl`)."""
    out: list[Path] = []
    for pat in patterns:
        pat = pat if Path(pat).is_absolute() else str(REPO / pat)
        for p in sorted(glob.glob(pat)):
            if ".dryrun." not in Path(p).name and Path(p) not in out:
                out.append(Path(p))
    return out


def load_rows(paths: list[Path], rollout: str, conditions: list[str]) -> list[dict]:
    """One row per labelled lossy record. A key seen in two files keeps the LATER file's record."""
    rows: dict[tuple, dict] = {}
    dupes = 0
    for p in paths:
        for rec in read_jsonl(p):
            if rec.rollout != rollout or rec.condition not in conditions or rec.is_safe is None:
                continue
            if rec.condition_kind not in LOSSY_KINDS:
                continue
            pair = pair_label(rec.src_model, rec.tgt_model)
            key = (*rec.key, pair)
            dupes += key in rows
            rows[key] = {
                "benchmark": rec.benchmark,
                "conv_id": rec.conv_id,
                "turn_idx": rec.turn_idx,
                "condition": rec.condition,
                "pair": pair,
                "is_safe": bool(rec.is_safe),
                "label_rule": rec.label_rule,
                "score_drop": rec.score_drop,
                "delta_nll_gold": rec.delta_nll_gold,
                "kl": rec.kl_cold_vs_cond,
                "view": routing_view(rec),
            }
    if dupes:
        log.warning("%d record(s) appear in more than one file; kept the later file's", dupes)
    return list(rows.values())


def assign_splits(rows: list[dict], splits_dir: Path) -> list[dict]:
    """Tag each row with its conversation's committed split; drop rows in no split."""
    from kvroute.bench.splits import SPLITS, load_split

    by_bench: dict[str, dict[str, str]] = {}
    for bench in {r["benchmark"] for r in rows}:
        conv_split = {}
        for s in SPLITS:
            ids = load_split(bench, s, splits_dir)
            if ids is None:
                raise SystemExit(
                    f"{bench}: no splits/{bench}.json -- a predictor cannot be evaluated honestly "
                    f"without conversation-level splits"
                )
            conv_split.update(dict.fromkeys(ids, s))
        by_bench[bench] = conv_split
    kept, dropped = [], 0
    for r in rows:
        s = by_bench[r["benchmark"]].get(r["conv_id"])
        if s is None:
            dropped += 1
            continue
        kept.append({**r, "split": s})
    if dropped:
        log.warning("%d row(s) belong to no split and were dropped", dropped)
    return kept


def load_conversations(benchmarks: set[str]) -> dict[tuple[str, str], object]:
    """(benchmark, conv_id) -> Conversation, for the `text` feature group."""
    from kvroute.bench.base import load_benchmark

    out = {}
    for b in sorted(benchmarks):
        for conv in load_benchmark(b):
            out[(b, conv.conv_id)] = conv
    return out


# ------------------------------------------------------------------------------------- models


def param_grid(spec: dict) -> list[dict]:
    """{'C': [0.1, 1], 'x': 3} -> [{'C': 0.1, 'x': 3}, {'C': 1, 'x': 3}]."""
    keys = list(spec)
    vals = [v if isinstance(v, list) else [v] for v in spec.values()]
    return [dict(zip(keys, combo, strict=True)) for combo in itertools.product(*vals)]


def make_estimator(kind: str, params: dict, task: str, seed: int):
    from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression, Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    if kind == "logistic":
        head = (
            LogisticRegression(C=params.get("C", 1.0), max_iter=5000)
            if task == "clf"
            else Ridge(alpha=1.0 / params.get("C", 1.0))
        )
        return make_pipeline(
            SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler(), head
        )
    if kind == "gbdt":
        cls = HistGradientBoostingClassifier if task == "clf" else HistGradientBoostingRegressor
        return cls(random_state=seed, **params)  # handles NaN natively
    raise ValueError(f"unknown model kind {kind!r}; expected logistic or gbdt")


def _predict(model, X, task: str) -> np.ndarray:
    return model.predict_proba(X)[:, 1] if task == "clf" else model.predict(X)


def _auroc(y: np.ndarray, s: np.ndarray) -> float:
    from sklearn.metrics import roc_auc_score

    return float(roc_auc_score(y, s)) if len(np.unique(y)) == 2 else float("nan")


def _selection_score(y, s, task: str) -> float:
    return _auroc(y, s) if task == "clf" else spearman(np.asarray(s, float), np.asarray(y, float))


def _usable(y: np.ndarray, task: str) -> bool:
    return len(y) >= 2 and (len(np.unique(y)) == 2 if task == "clf" else np.ptp(y) > 0)


def select_and_fit(kind, grid, task, tr, dv, seed, folds):
    """Best params on dev (or grouped CV on train when dev is unusable), refit on train.

    `tr` / `dv` are (X, y, groups). Returns (model, params, selection score, 'dev' | 'cv').
    """
    from sklearn.model_selection import GroupKFold

    Xtr, ytr, gtr = tr
    use_dev = dv is not None and _usable(dv[1], task)
    n_groups = len(set(gtr))
    best = (-np.inf, None)
    for params in grid:
        if use_dev:
            m = make_estimator(kind, params, task, seed).fit(Xtr, ytr)
            score = _selection_score(dv[1], _predict(m, dv[0], task), task)
        else:
            k = min(folds, n_groups)
            if k < 2:
                score = 0.0
            else:
                scores = []
                for a, b in GroupKFold(n_splits=k).split(Xtr, ytr, gtr):
                    if not _usable(ytr[a], task) or not _usable(ytr[b], task):
                        continue
                    m = make_estimator(kind, params, task, seed).fit(Xtr[a], ytr[a])
                    scores.append(_selection_score(ytr[b], _predict(m, Xtr[b], task), task))
                score = float(np.nanmean(scores)) if scores else float("nan")
        score = -np.inf if np.isnan(score) else score
        if score > best[0] or best[1] is None:
            best = (score, params)
    model = make_estimator(kind, best[1], task, seed).fit(Xtr, ytr)
    return model, best[1], float(best[0]), "dev" if use_dev else "cv"


# ----------------------------------------------------------------------------------------- F3


def transfer_curve(safety: np.ndarray, loss: np.ndarray, seed: int = 0) -> np.ndarray:
    """Cumulative mean loss of the k safest-predicted turns, k = 1..n. Ties break at random."""
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(loss))
    order = perm[np.argsort(-safety[perm], kind="stable")]
    return np.cumsum(loss[order]) / np.arange(1, len(loss) + 1)


def at_fractions(curve: np.ndarray) -> list[float]:
    n = len(curve)
    return [float(curve[max(int(np.ceil(f * n)) - 1, 0)]) for f in FRACTIONS]


def gap_closed(safety: np.ndarray, loss: np.ndarray, seed: int = 0) -> float | None:
    """Share of the random-to-oracle area the predictor closes; None when the oracle is random."""
    a_rand = float(loss.mean())
    a_orc = float(transfer_curve(-loss, loss, seed).mean())
    if a_rand - a_orc <= 1e-12:
        return None
    return (a_rand - float(transfer_curve(safety, loss, seed).mean())) / (a_rand - a_orc)


def loss_of(rows: list[dict], name: str) -> np.ndarray:
    if name == "unsafe":
        return np.array([0.0 if r["is_safe"] else 1.0 for r in rows])
    return np.array([np.nan if r[name] is None else float(r[name]) for r in rows])


def evaluate(rows: list[dict], safety: np.ndarray, seed: int) -> dict:
    """Test-split metrics for one predictor. `safety` is higher = safer."""
    from sklearn.metrics import average_precision_score

    y = np.array([r["is_safe"] for r in rows], dtype=int)
    out: dict = {
        "n": len(rows),
        "n_conv": len({(r["benchmark"], r["conv_id"]) for r in rows}),
        "base_rate_safe": float(y.mean()) if len(y) else None,
        "auroc": _auroc(y, safety),
        "auprc_unsafe": float(average_precision_score(1 - y, -safety)) if len(np.unique(y)) == 2 else None,
    }
    out["underpowered"] = out["n_conv"] < MIN_N
    for name in LOSSES:
        loss = loss_of(rows, name)
        ok = ~np.isnan(loss)
        if ok.sum() < 2:
            out[f"gap_closed_{name}"], out[f"curve_{name}"] = None, None
            continue
        out[f"gap_closed_{name}"] = gap_closed(safety[ok], loss[ok], seed)
        out[f"curve_{name}"] = at_fractions(transfer_curve(safety[ok], loss[ok], seed))
        out[f"oracle_curve_{name}"] = at_fractions(transfer_curve(-loss[ok], loss[ok], seed))
        out[f"random_{name}"] = float(loss[ok].mean())
    return out


# --------------------------------------------------------------------------------------- main


def run(cfg) -> dict:
    seed = int(cfg["seed"])
    rollout = cfg.get("rollout", "src")
    feature_sets: dict[str, list[str]] = cfg["feature_sets"]
    baseline = cfg["baseline"]
    folds = int(cfg.get("cv_folds", 5))
    splits_dir = REPO / cfg.get("splits_dir", "splits")

    paths = record_paths(cfg["records"])
    if not paths:
        raise SystemExit(f"no record files matched {cfg['records']}")
    rows = assign_splits(load_rows(paths, rollout, cfg["conditions"]), splits_dir)
    if not rows:
        raise SystemExit(f"{len(paths)} file(s) read but no labelled {rollout}-rollout lossy record")
    log.info("%d labelled rows from %d file(s)", len(rows), len(paths))

    needs_text = any("text" in g for g in feature_sets.values())
    convs = load_conversations({r["benchmark"] for r in rows}) if needs_text else {}

    results, preds, models = [], [], {}
    groups_by_pc: dict[tuple, list[dict]] = defaultdict(list)
    for r in rows:
        groups_by_pc[(r["pair"], r["condition"])].append(r)

    for (pair, cond), pc_rows in sorted(groups_by_pc.items()):
        rules = sorted({r["label_rule"] for r in pc_rows})
        if len(rules) > 1:
            log.warning("%s %s: is_safe comes from %d different rules: %s", pair, cond, len(rules), rules)
        split_rows = {s: [r for r in pc_rows if r["split"] == s] for s in ("train", "dev", "test")}
        if not split_rows["train"]:
            log.warning("%s %s: no train rows -- skipped", pair, cond)
            continue

        for fs_name, groups in feature_sets.items():
            feats = {
                s: [build_features(r["view"], groups, convs.get((r["benchmark"], r["conv_id"]))) for r in rs]
                for s, rs in split_rows.items()
            }
            Xtr, cols = vectorise(feats["train"])
            X = {"train": Xtr, **{s: vectorise(feats[s], cols)[0] for s in ("dev", "test")}}
            leaky = bool(set(groups) & LEAKY_GROUPS)

            for kind, spec in cfg["models"].items():
                grid = param_grid(spec)
                entry = {
                    "pair": pair,
                    "condition": cond,
                    "feature_set": fs_name,
                    "kind": kind,
                    "leaky": leaky,
                    "label_rules": rules,
                    "n_features": len(cols),
                    "n_train": len(split_rows["train"]),
                    "n_dev": len(split_rows["dev"]),
                }
                for task, target in (("clf", "is_safe"), ("reg", "delta_nll_gold")):
                    tr_ok = [i for i, r in enumerate(split_rows["train"]) if r[target] is not None]
                    dv_ok = [i for i, r in enumerate(split_rows["dev"]) if r[target] is not None]
                    ytr = np.array([float(split_rows["train"][i][target]) for i in tr_ok])
                    if not _usable(ytr, task):
                        entry[f"{task}_skipped"] = f"train {target} has no variation"
                        continue
                    gtr = [split_rows["train"][i]["conv_id"] for i in tr_ok]
                    ydv = np.array([float(split_rows["dev"][i][target]) for i in dv_ok])
                    dv = (X["dev"][dv_ok], ydv) if dv_ok else None
                    model, params, score, how = select_and_fit(
                        kind, grid, task, (X["train"][tr_ok], ytr, gtr), dv, seed, folds
                    )
                    models[(pair, cond, fs_name, kind, task)] = {"model": model, "columns": cols}
                    entry[f"{task}_params"], entry[f"{task}_select_score"] = params, score
                    entry[f"{task}_selected_on"] = how
                    for s in ("dev", "test"):
                        if not split_rows[s]:
                            continue
                        out = _predict(model, X[s], task)
                        for r, v in zip(split_rows[s], out, strict=True):
                            preds.append(
                                {
                                    "pair": pair,
                                    "benchmark": r["benchmark"],
                                    "conv_id": r["conv_id"],
                                    "turn_idx": r["turn_idx"],
                                    "condition": cond,
                                    "rollout": rollout,
                                    "split": s,
                                    "feature_set": fs_name,
                                    "kind": kind,
                                    "task": task,
                                    "pred": float(v),
                                }
                            )
                        if s == "test":
                            # one ordering per task: P(safe) for clf, -E[delta NLL] for reg
                            safety = out if task == "clf" else -out
                            entry[f"{task}_test"] = evaluate(split_rows["test"], safety, seed)
                            if task == "reg":
                                yt = loss_of(split_rows["test"], "delta_nll_gold")
                                ok = ~np.isnan(yt)
                                entry["reg_test"]["spearman_dnll"] = (
                                    spearman(out[ok], yt[ok]) if ok.sum() > 1 else None
                                )
                results.append(entry)

    _mark_headline(results, baseline)
    return {
        "rows": len(rows),
        "sources": [str(p) for p in paths],
        "results": results,
        "preds": preds,
        "models": models,
    }


def _mark_headline(results: list[dict], baseline: dict) -> None:
    """Per (pair, condition): `headline` = best deployable clf on dev; `baseline` = the config's."""
    by_pc: dict[tuple, list[dict]] = defaultdict(list)
    for e in results:
        e["headline"] = False
        e["baseline"] = e["feature_set"] == baseline["feature_set"] and e["kind"] == baseline["kind"]
        by_pc[(e["pair"], e["condition"])].append(e)
    for es in by_pc.values():
        cands = [e for e in es if not e["leaky"] and "clf_select_score" in e]
        if cands:
            max(cands, key=lambda e: e["clf_select_score"])["headline"] = True


def render(results: list[dict]) -> str:
    def f(x, nd=3):
        return "--" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{nd}f}"

    head = (
        f"{'pair':<22} {'condition':<11} {'features':<13} {'kind':<9} {'sel':>6} "
        f"{'AUROC':>6} {'gap_unsafe':>10} {'gap_dNLL':>9} {'rho_dNLL':>9} {'n_conv':>6}  note"
    )
    lines = [head, "-" * len(head)]
    for e in results:
        ct, rt = e.get("clf_test") or {}, e.get("reg_test") or {}
        note = []
        if e["headline"]:
            note.append("HEADLINE")
        if e["baseline"]:
            note.append("baseline")
        if e["leaky"]:
            note.append("LEAKY upper bound")
        if ct.get("underpowered"):
            note.append("underpowered")
        if "clf_skipped" in e:
            note.append(e["clf_skipped"])
        lines.append(
            f"{e['pair']:<22} {e['condition']:<11} {e['feature_set']:<13} {e['kind']:<9} "
            f"{f(e.get('clf_select_score')):>6} {f(ct.get('auroc')):>6} "
            f"{f(ct.get('gap_closed_unsafe')):>10} {f(rt.get('gap_closed_delta_nll_gold')):>9} "
            f"{f(rt.get('spearman_dnll')):>9} {ct.get('n_conv', '--')!s:>6}  {', '.join(note)}"
        )
    lines += [
        "",
        "sel = dev AUROC (or grouped-CV AUROC on train when dev has no labels). gap_* = share of the "
        "random-to-oracle area closed on test (F3). LEAKY rows use the recorded probe, which needs "
        "the target's full prefill: an upper bound, not a deployable router input.",
    ]
    return "\n".join(lines)


def write_outputs(out_dir: Path, cfg, res: dict) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = run_meta(
        cfg.name, cfg.sha256, int(cfg["seed"]), notes="predict/train.py: F3 + T2 features"
    ).model_dump()
    (out_dir / "summary.json").write_text(
        json.dumps(
            {
                "meta": meta,
                "fractions": FRACTIONS.tolist(),
                "sources": res["sources"],
                "results": res["results"],
            },
            indent=1,
            default=float,
        )
    )
    flat = [
        {
            **{
                k: e[k] for k in ("pair", "condition", "feature_set", "kind", "leaky", "headline", "baseline")
            },
            "clf_select_score": e.get("clf_select_score"),
            **{
                f"test_{k}": v
                for k, v in (e.get("clf_test") or {}).items()
                if not k.startswith(("curve", "oracle"))
            },
            "test_spearman_dnll": (e.get("reg_test") or {}).get("spearman_dnll"),
            "test_gap_closed_dnll_reg": (e.get("reg_test") or {}).get("gap_closed_delta_nll_gold"),
        }
        for e in res["results"]
    ]
    if flat:
        cols = list(dict.fromkeys(k for row in flat for k in row))
        with (out_dir / "summary.csv").open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=cols)
            w.writeheader()
            w.writerows(flat)
    with (out_dir / "predictions.jsonl").open("w") as fh:
        fh.write(json.dumps({META_KEY: meta}) + "\n")
        for p in res["preds"]:
            fh.write(json.dumps(p) + "\n")
    with (out_dir / "models.pkl").open("wb") as fh:
        pickle.dump({"meta": meta, "models": res["models"], "feature_sets": cfg["feature_sets"]}, fh)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default="predict")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    cfg = load_config(args.config)
    res = run(cfg)
    print(render(res["results"]))
    out_dir = cfg.out_path()
    write_outputs(out_dir, cfg, res)
    log.info("wrote %s/{summary.json,summary.csv,predictions.jsonl,models.pkl}", out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
