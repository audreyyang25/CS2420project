"""Rank a turn's evidence from the 3B's reading of the question, and gate it against the trees.

    python -m kvroute.predict.evidence_3b_eval --config evidence_3b_probe \\
        --out archive/preliminary/results/evidence_3b_dev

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
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from kvroute.predict.evidence import BM25, _chars, _gold, score, take, units, words
from kvroute.predict.evidence import rank as bm25_rank
from kvroute.predict.evidence_model import turn_features

log = logging.getLogger("kvroute.predict.evidence_3b_eval")

EPS = 1e-6
MULTS = (1.0, 4.0)
RANKERS = ("a_mass", "a_density", "b", "c", "trees", "trees_full", "trees_3b", "bm25")
GATE_BENCHMARKS = ("coqa", "convfinqa")
UNKNOWN = "unknown"
MAX_CHARS_PER_TOKEN = 15  # a unit with more characters per token than this was not aligned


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


@dataclass
class Scan:
    """What one feature directory holds: scorable turns, and the bookkeeping to judge the directory."""

    turns: list
    present: set  # conv_ids of every usable file (suspect ones excluded)
    suspect: list  # (conv_id, path, reason)
    provenance: Counter  # (git_sha, git_dirty, config_sha256) -> files
    n_files: int


def suspect_reason(z) -> str | None:
    """A collapsed alignment: the chat template stamps today's date, so a conversation that spans
    midnight tokenises differently in its two halves and the unit spans stop lining up. Nothing
    errors; every unit just becomes ~1 token, or far too many characters per token."""
    ut = np.asarray(z["unit_tokens"])
    spans = np.asarray(z["units"]).reshape(-1, 2)
    if len(ut) == 0:
        return None
    if bool((ut <= 1).all()):
        return "every unit is at most 1 token"
    cpt = (spans[:, 1] - spans[:, 0]) / np.maximum(ut, 1)
    if float((cpt > MAX_CHARS_PER_TOKEN).mean()) > 1 / 3:
        return f"over a third of units have more than {MAX_CHARS_PER_TOKEN} characters per token"
    return None


def _prov(z) -> tuple:
    files = set(z.files)
    return (
        str(z["git_sha"]) if "git_sha" in files else UNKNOWN,
        bool(z["git_dirty"]) if "git_dirty" in files else UNKNOWN,
        str(z["config_sha256"]) if "config_sha256" in files else UNKNOWN,
    )


def scan_dir(convs: dict, feat_dir: Path) -> Scan:
    """Every turn t >= 1 with annotated evidence, for each conversation in `convs` that has a usable file."""
    out, present, suspect, prov, n_files = [], set(), [], Counter(), 0
    for p in sorted(Path(feat_dir).glob("*.npz")):
        if p.name.endswith(".tmp.npz"):
            continue
        n_files += 1
        z = np.load(p)
        cid = str(z["conv_id"])
        prov[_prov(z)] += 1
        why = suspect_reason(z)
        if why:
            suspect.append((cid, str(p), why))
            continue
        present.add(cid)
        conv = convs.get(cid)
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
    return Scan(out, present, suspect, prov, n_files)


def scored_subset(convs: dict, expected: set) -> dict:
    """Only the expected sample is scored; files outside it stay on disk and are counted as extras."""
    return {k: convs[k] for k in expected if k in convs}


def load_turns(convs: dict, feat_dir: Path) -> list[Turn]:
    return scan_dir(convs, feat_dir).turns


def read_skipped(feat_dir: Path) -> set:
    p = Path(feat_dir) / "_skipped.json"
    return {str(s[0]) for s in json.loads(p.read_text())} if p.exists() else set()


def completeness(expected: set, scan: Scan, skipped: set) -> dict:
    """Every expected conversation must be a usable file or a logged skip."""
    missing = sorted(expected - scan.present - skipped)
    return {
        "n_expected": len(expected),
        "n_files": scan.n_files,
        "n_skipped": len(expected & skipped),
        "n_missing": len(missing),
        "n_extra": len(scan.present - expected),
        "n_suspect": len(scan.suspect),
        "missing_sample": missing[:20],
        "complete": not missing and not scan.suspect,
    }


def provenance_report(counters: list) -> dict:
    """Which code and config made the features. Anything dirty, unknown or mixed is not a result."""
    total = Counter()
    for c in counters:
        total.update(c)
    combos = [
        {"git_sha": k[0], "git_dirty": k[1], "config_sha256": k[2], "n_files": n}
        for k, n in sorted(total.items(), key=str)
    ]
    mixed = len({(k[0], k[2]) for k in total}) > 1
    bad = any(k[1] is not False or UNKNOWN in (k[0], k[2]) for k in total)
    return {"combos": combos, "provenance_ok": bool(total) and not mixed and not bad}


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


def score_benchmark(
    bench: str, train: list[Turn], dev: list[Turn], seed: int, pca_dim: int, full_train: list | None = None
):
    """Fit every ranker on `train`, score `dev`. Returns per-turn rows and fit info.

    `full_train`, if given, is every conversation of the train split: `trees_full` is Audrey's
    recipe on all of it, scored on the same dev turns."""
    y = np.concatenate([x.y for x in train])
    g = np.concatenate([[x.conv_id] * len(x.y) for x in train])

    b_model, b_oof, b_C = fit_lr(np.vstack([b_features(x) for x in train]), y, g)
    pcas = fit_pcas(train, pca_dim, seed)
    c_model, c_oof, c_C = fit_lr(np.vstack([c_features(x, pcas) for x in train]), y, g)

    Xt = np.vstack([x.tree_x for x in train])
    a_tr = np.concatenate([a_density(x) for x in train])
    trees = _trees(seed).fit(Xt, y)
    trees_3b = _trees(seed).fit(np.column_stack([Xt, a_tr, b_oof, c_oof]), y)
    trees_full = None
    if full_train is not None:
        from kvroute.predict.evidence_model import dataset

        Xf, yf, _ = dataset(full_train)
        trees_full = _trees(seed).fit(np.asarray(Xf, dtype=np.float32), np.asarray(yf))

    rows = []
    for x in dev:
        s = {"a_mass": a_mass(x), "a_density": a_density(x)}
        s["b"] = b_model.predict_proba(b_features(x))[:, 1]
        s["c"] = c_model.predict_proba(c_features(x, pcas))[:, 1]
        s["trees"] = trees.predict_proba(x.tree_x)[:, 1]
        if trees_full is not None:
            s["trees_full"] = trees_full.predict_proba(x.tree_x)[:, 1]
        s["trees_3b"] = trees_3b.predict_proba(np.column_stack([x.tree_x, s["a_density"], s["b"], s["c"]]))[
            :, 1
        ]
        rows.append(_score_turn(bench, x, s))

    coef = b_model[-1].coef_[0]
    H = train[0].n_heads

    def head(j):  # (decoder layer, 0-based; head; coefficient)
        k = int(j // H)
        return (k, int(j % H), round(float(coef[j]), 3))

    info = {
        "b_C": b_C,
        "c_C": c_C,
        "b_top_heads": [head(j) for j in np.argsort(-coef)[:10]],
        "b_bottom_heads": [head(j) for j in np.argsort(coef)[:5]],
        "n_train_turns": len(train),
        "n_train_conv": len({x.conv_id for x in train}),
        "trees_full": full_train is not None,
    }
    return rows, info


def summarise(rows: list[dict]) -> list[dict]:
    from kvroute.labels.rebuild import conv_bootstrap_ci

    keys = ["top1"] + [f"coverage_x{m:g}" for m in MULTS]
    out = []
    for bench in sorted({r["benchmark"] for r in rows}):
        R = [r for r in rows if r["benchmark"] == bench]
        has_full = "trees_full_top1" in R[0]
        for k in RANKERS:
            if k == "trees_full" and not has_full:
                continue
            s = {"benchmark": bench, "ranker": k, "n_turns": len(R), "n_conv": len({r["conv_id"] for r in R})}
            for m in keys:
                s[m] = sum(float(r[f"{k}_{m}"]) for r in R) / len(R)
                pairs = [(r["conv_id"], float(r[f"{k}_{m}"]) - float(r[f"trees_{m}"])) for r in R]
                s[f"gain_{m}"] = sum(d for _, d in pairs) / len(pairs)
                s[f"gain_{m}_lo"], s[f"gain_{m}_hi"] = conv_bootstrap_ci(pairs)
            if k == "trees_3b" and has_full:
                pairs = [
                    (r["conv_id"], float(r["trees_3b_coverage_x1"]) - float(r["trees_full_coverage_x1"]))
                    for r in R
                ]
                s["gain_vs_full_coverage_x1"] = sum(d for _, d in pairs) / len(pairs)
                s["gain_vs_full_coverage_x1_lo"], s["gain_vs_full_coverage_x1_hi"] = conv_bootstrap_ci(pairs)
            out.append(s)
    return out


def _state(lo) -> str:
    return "undecided" if lo is None else "pass" if lo > 0 else "fail"


def gate(summary: list[dict]) -> dict:
    """Per gate benchmark: pass / fail / undecided (no interval) / missing (no rows). GO if any
    passes; NO-GO only when every gate benchmark is present and none passes; else INCOMPLETE."""
    res = {b: "missing" for b in GATE_BENCHMARKS}
    for s in summary:
        if s["ranker"] == "trees_3b" and s["benchmark"] in GATE_BENCHMARKS:
            res[s["benchmark"]] = _state(s["gain_coverage_x1_lo"])
    states = set(res.values())
    verdict = "GO" if "pass" in states else "NO-GO" if states <= {"fail"} else "INCOMPLETE"
    return {"per_benchmark": res, "verdict": verdict, "go": verdict == "GO"}


def decide(summary: list[dict], comp: dict, allow_incomplete: bool = False) -> dict:
    """The gate, withheld while a gate benchmark's features are incomplete."""
    g = gate(summary)
    bad = [
        f"{b}/{sp}"
        for b in GATE_BENCHMARKS
        for sp in ("train", "dev")
        if not comp.get(b, {}).get(sp, {}).get("complete", False)
    ]
    g["incomplete_splits"] = bad
    g["gate_verdict"] = g["verdict"]
    if bad and not allow_incomplete:
        g["verdict"] = "INCOMPLETE"
    g["incomplete_warning"] = bool(bad)
    g["go"] = g["verdict"] == "GO"
    return g


def render(
    summary: list[dict],
    info: dict,
    comp: dict | None = None,
    prov: dict | None = None,
    suspect: list | None = None,
    g: dict | None = None,
) -> str:
    lines = ["evidence ranking from the 3B's reading; gain = ranker - trees [95% CI, by conversation]"]
    if prov is not None:
        if not prov["provenance_ok"]:
            lines.append(
                "WARNING: feature provenance is dirty, unknown or mixed; these numbers are not a result yet"
            )
        for c in prov["combos"]:
            lines.append(
                f"  features: git {c['git_sha'][:10]} dirty={c['git_dirty']} "
                f"config {c['config_sha256'][:10]} ({c['n_files']} files)"
            )
    if comp:
        lines.append("\ncompleteness (expected / files / skipped / missing / extra / suspect):")
        for b in sorted(comp):
            for sp, c in comp[b].items():
                lines.append(
                    f"  {b}/{sp}: {c['n_expected']} / {c['n_files']} / {c['n_skipped']} / {c['n_missing']}"
                    f" / {c['n_extra']} / {c['n_suspect']}  {'complete' if c['complete'] else 'INCOMPLETE'}"
                )
    for cid, path, why in suspect or []:
        lines.append(f"  SUSPECT (misaligned, excluded; delete and re-extract): {cid} {path} ({why})")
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
            if "gain_vs_full_coverage_x1" in s:
                lo, hi = s["gain_vs_full_coverage_x1_lo"], s["gain_vs_full_coverage_x1_hi"]
                ci = f"[{lo:+.3f}, {hi:+.3f}]" if lo is not None else "[no interval]"
                lines.append(
                    f"  trees_3b over trees_full (Audrey's recipe, whole train split) at cov_x1: "
                    f"{s['gain_vs_full_coverage_x1']:+.3f} {ci}"
                )
        i = info.get(bench, {})
        if i:
            fmt = lambda hs: ", ".join(f"L{layer}H{h} ({c:+.2f})" for layer, h, c in hs)  # noqa: E731
            lines.append(
                f"  b: C={i['b_C']}; c: C={i['c_C']}; train {i['n_train_turns']} turns / "
                f"{i['n_train_conv']} conversations"
            )
            lines.append(
                f"  b heads are (decoder layer, 0-based; head); most positive coefficients: "
                f"{fmt(i['b_top_heads'])}"
            )
            lines.append(f"  most negative: {fmt(i.get('b_bottom_heads', []))}")
            lines.append("  (coefficients are on standardised log-attention, not attention strengths)")
    g = g or gate(summary)
    lines.append(
        f"\ngate (trees_3b > trees at cov_x1 on {'/'.join(GATE_BENCHMARKS)}): "
        f"{g['verdict']} {g['per_benchmark']}"
    )
    for b in sorted(comp or {}):
        for sp, c in comp[b].items():
            if c["n_extra"] > 0:
                lines.append(
                    f"  {b}/{sp}: {c['n_extra']} extra feature file(s) outside the expected sample "
                    f"were excluded from scoring (counted only)"
                )
    if g.get("incomplete_warning"):
        lines.append(
            f"WARNING: INCOMPLETE features for {g['incomplete_splits']}; the gate on its own reads "
            f"{g['gate_verdict']}"
        )
    return "\n".join(lines)


def _parse_limits(vals: list | None) -> dict:
    out = {}
    for v in vals or []:
        for part in v.split(","):
            if part.strip():
                k, n = part.split("=")
                out[k.strip()] = int(n)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default="evidence_3b_probe")
    ap.add_argument("--out", default=None, help="write <stem>.json and <stem>.txt")
    ap.add_argument("--benchmarks", default=None)
    ap.add_argument(
        "--dev-limit",
        action="append",
        default=None,
        help="dev sample the extraction used, e.g. quac=800 (repeatable or comma-separated)",
    )
    ap.add_argument(
        "--allow-incomplete",
        action="store_true",
        help="show the gate verdict even when features are incomplete (with a warning)",
    )
    ap.add_argument("--no-trees-full", action="store_true", help="skip the whole-train-split trees baseline")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    import kvroute.bench  # noqa: F401  (registers the adapters)
    from kvroute.bench.base import load_benchmark
    from kvroute.config import load_config
    from kvroute.predict.evidence_3b import select_convs

    cfg = load_config(args.config)
    seed = int(cfg["seed"])
    root = cfg.out_path()
    dev_limits = _parse_limits(args.dev_limit)
    benches = args.benchmarks.split(",") if args.benchmarks else list(cfg["benchmarks"])
    rows, info, comp, counters, suspects = [], {}, {}, [], []
    for bench in benches:
        split_turns, comp[bench] = {}, {}
        for split in ("train", "dev"):
            convs = {c.conv_id: c for c in load_benchmark(bench, split=split)}
            limit = int(cfg["train_limit"]) if split == "train" else dev_limits.get(bench)
            expected = {c.conv_id for c in select_convs(bench, split, limit, seed)}
            d = root / split / bench
            sc = scan_dir(scored_subset(convs, expected), d)
            comp[bench][split] = completeness(expected, sc, read_skipped(d))
            counters.append(sc.provenance)
            suspects += [(f"{bench}/{split}/{c}", p, w) for c, p, w in sc.suspect]
            split_turns[split] = sc.turns
        if not split_turns["train"] or not split_turns["dev"]:
            log.warning("[evidence_3b_eval] %s: no train or no dev features; skipped", bench)
            continue
        full = None if args.no_trees_full else list(load_benchmark(bench, split="train"))
        r, info[bench] = score_benchmark(
            bench, split_turns["train"], split_turns["dev"], seed, int(cfg["pca_dim"]), full
        )
        rows += r
    summary = summarise(rows)
    prov = provenance_report(counters)
    g = decide(summary, comp, args.allow_incomplete)
    text = render(summary, info, comp, prov, suspects, g)
    print(text)
    if args.out:
        from kvroute.provenance import run_meta

        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        meta = run_meta(cfg.name, cfg.sha256, seed, notes="evidence_3b_eval dev").model_dump()
        meta["feature_provenance"] = prov["combos"]
        meta["provenance_ok"] = prov["provenance_ok"]
        out.with_suffix(".json").write_text(
            json.dumps(
                {
                    "meta": meta,
                    "provenance_ok": prov["provenance_ok"],
                    "completeness": comp,
                    "suspect": [{"conv_id": c, "path": p, "reason": w} for c, p, w in suspects],
                    "info": info,
                    "gate": g,
                    "summary": summary,
                },
                indent=1,
            )
        )
        out.with_suffix(".txt").write_text(text + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
