"""labels/budget.py: selectors across budgets, paired by turn across studies."""

from __future__ import annotations

from kvroute.labels.budget import curve, merge
from kvroute.labels.rebuild import compare
from kvroute.provenance import JsonlWriter, run_meta
from kvroute.schema import TurnRecord

H, P = 100, 10


def _rec(conv, cond, turn, score, ttft, rebuilt=0, sel=0.0):
    translating = cond != "cold"
    feats = {"prompt_tokens": float(P)}
    if sel:
        feats["selector_ms"] = sel
    return TurnRecord(
        conv_id=conv, benchmark="coqa", turn_idx=turn, task_type="t", history_tokens=H,
        src_model="llama-3.2-3b", tgt_model="llama-3.1-8b", condition=cond, rollout="src",
        translator="ridge_k8" if translating else None, ttft_ms=ttft, prefill_ms=1.0,
        prefill_tokens=(H + P) if cond == "cold" else rebuilt + P, translate_ms=1.0 if translating else 0.0,
        task_score=score, kl_cold_vs_cond=0.0 if cond == "cold" else 0.1, features=feats,
        seed=0, git_sha="abc",
    )  # fmt: skip


def _study(tmp_path, name, frac, rare_score, trees_score):
    recs = []
    for c in ("a", "b", "c"):
        for t in (1, 2):
            recs += [
                _rec(c, "cold", t, 1.0, 100.0),
                _rec(c, "recompute_rare", t, rare_score, 120.0, int(frac * H), sel=50.0),
                _rec(c, "recompute_predicted", t, trees_score, 80.0, int(frac * H), sel=5.0),
            ]
    p = tmp_path / f"labels_{name}.src.jsonl"
    with JsonlWriter(p, run_meta("c.yaml", "0" * 64, 0)) as w:
        for r in recs:
            w.write(r)
    return [str(p)]


def test_curve_and_cross_budget_compare(tmp_path):
    turns = merge(
        {
            "s05": _study(tmp_path, "s05", 0.05, rare_score=0.0, trees_score=1.0),
            "s20": _study(tmp_path, "s20", 0.20, rare_score=1.0, trees_score=1.0),
        }
    )
    rows = {(r["study"], r["condition"]): r for r in curve(turns)}
    assert rows[("s05", "recompute_rare")]["loss"] == 1.0
    assert rows[("s20", "recompute_rare")]["loss"] == 0.0
    assert abs(rows[("s05", "recompute_predicted")]["rebuilt"] - 0.05) < 1e-9
    assert rows[("s20", "recompute_rare")]["ttft_vs_cold"] == 1.2
    assert rows[("s05", "recompute_predicted")]["selector_ms"] == 5.0
    (c,) = compare(turns, "recompute_rare@s20", "recompute_predicted@s05")
    assert c["gain"] == 0.0 and c["n_turns"] == 6
