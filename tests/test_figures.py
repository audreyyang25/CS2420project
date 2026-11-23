"""figures/: F1 (handoffs) renders from records alone and writes its source data beside the plot."""

from __future__ import annotations

import json

import pytest

from kvroute.figures.f1_handoffs import main, quality_table
from kvroute.schema import TurnRecord

pytest.importorskip("matplotlib")

SRC, TGT = "llama-3.2-3b", "llama-3.1-8b"


def _rec(conv, t, cond, rollout, ttft, **kw):
    src = TGT if rollout == "tgt" else SRC
    base = dict(
        conv_id=conv,
        benchmark="coqa",
        turn_idx=t,
        task_type="coqa_wikipedia",
        history_tokens=300 * t,
        rollout=rollout,
        src_model=src,
        tgt_model=TGT,
        condition=cond,
        translator="ridge_k8" if cond in ("translated", "hybrid_64") else None,
        ttft_ms=ttft,
        translate_ms=2.0 if cond in ("translated", "hybrid_64", "text") else 0.0,
        task_score=0.8,
        kl_cold_vs_cond=0.0 if cond == "cold" else 0.02,
        score_drop=0.0,
        score_reference="cold",
        is_safe=True,
        label_rule="score_drop<=0.0 and kl<=0.05",
        seed=0,
        git_sha="abc",
    )
    base.update(kw)
    return TurnRecord(**base)


def _write(tmp_path):
    p = tmp_path / "labels_primary_convqa.src.jsonl"
    q = tmp_path / "labels_primary_convqa.tgt.jsonl"
    meta = {
        "_meta": {
            "git_sha": "abc",
            "git_dirty": False,
            "config_name": "x",
            "config_sha256": "0" * 64,
            "seed": 0,
            "created_utc": "2026-11-23T00:00:00Z",
            "kvroute_version": "0.1.0",
        }
    }
    src, tgt = [json.dumps(meta)], [json.dumps(meta)]
    for c in range(3):
        for t in range(1, 8):
            for cond, ms in (("cold", 40.0 * t), ("translated", 15.0), ("hybrid_64", 18.0), ("text", 900.0)):
                src.append(_rec(f"c{c}", t, cond, "src", ms).model_dump_json())
            for cond, ms in (("cold", 40.0 * t), ("warm", 8.0)):
                tgt.append(_rec(f"c{c}", t, cond, "tgt", ms).model_dump_json())
    p.write_text("\n".join(src) + "\n")
    q.write_text("\n".join(tgt) + "\n")
    return tmp_path


def test_f1_handoffs_writes_plot_and_source_data(tmp_path):
    d = _write(tmp_path)
    out = tmp_path / "fig" / "f1"
    assert main([str(d / "labels_*.jsonl"), "--out", str(out)]) == 0
    for suffix in (".pdf", ".png", ".json"):
        assert out.with_suffix(suffix).exists()
    ttft = (out.parent / "f1_ttft.csv").read_text()
    assert "warm" in ttft and "translated" in ttft
    sidecar = json.loads(out.with_suffix(".json").read_text())
    assert sidecar["meta"]["config_name"] == "figures/f1_handoffs"
    assert len(sidecar["sources"]) == 2


def test_cold_comes_from_the_src_rollout_only(tmp_path):
    from kvroute.figures.f1_handoffs import load

    _, recs = load([str(_write(tmp_path) / "labels_*.jsonl")])
    assert {r.rollout for r in recs if r.condition == "cold"} == {"src"}
    assert {r.rollout for r in recs if r.condition == "warm"} == {"tgt"}
    rows = quality_table(recs)
    src_rows = [r["condition"] for r in rows if r["rollout"] == "src"]
    assert src_rows == ["cold", "translated", "hybrid_64", "text"], "rows follow the fixed order"
