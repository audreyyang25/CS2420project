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


def test_f5_rebuild_writes_plot_and_the_summary_it_plots(tmp_path):
    from kvroute.figures.f5_rebuild import main as f5_main
    from kvroute.provenance import JsonlWriter, run_meta

    H, P = 64, 4
    p = tmp_path / "labels_recompute_convfinqa.src.jsonl"
    with JsonlWriter(p, run_meta("labels_recompute_convfinqa.yaml", "sha", 0)) as w:
        for c in range(4):
            for t in (1, 2):
                for cond, score, rebuilt in (
                    ("cold", 1.0, H),
                    ("nohist", 0.0, 0),
                    ("translated", 0.5, 0),
                    ("hybrid_16", 0.8, 16),
                    ("recompute_table", 0.7, 24),
                ):
                    translating = cond not in ("cold", "nohist")
                    w.write(
                        _rec(
                            f"c{c}",
                            t,
                            cond,
                            "src",
                            50.0,
                            benchmark="convfinqa",
                            history_tokens=H,
                            translator="ridge_k8" if translating else None,
                            translate_ms=1.0 if translating else 0.0,
                            prefill_tokens=rebuilt + P,
                            features={"prompt_tokens": float(P)},
                            task_score=score + 0.1 * (c % 2),
                            score_drop=None,
                            score_reference=None,
                            is_safe=None,
                            label_rule=None,
                        )
                    )
    out = tmp_path / "fig" / "f5"
    assert f5_main([str(tmp_path / "labels_recompute_*.jsonl"), "--out", str(out)]) == 0
    for suffix in (".pdf", ".png", ".csv", ".json"):
        assert out.with_suffix(suffix).exists()
    rows = out.with_suffix(".csv").read_text().splitlines()
    assert rows[0].startswith("benchmark,condition") and "drop_lo" in rows[0]
    assert any(r.startswith("convfinqa,recompute_table") for r in rows)
    sidecar = json.loads(out.with_suffix(".json").read_text())
    assert sidecar["meta"]["config_name"] == "figures/f5_rebuild" and len(sidecar["sources"]) == 1


def test_f7_teaser_plots_the_committed_fulltest_results(tmp_path):
    import csv
    import json

    from kvroute.figures.f7_teaser import main as f7_main

    out = tmp_path / "teaser"
    assert f7_main(["--out", str(out)]) == 0
    for ext in (".png", ".pdf", ".csv", ".json"):
        assert out.with_suffix(ext).exists()
    rows = list(csv.DictReader(out.with_suffix(".csv").open()))
    assert len(rows) == 27  # 3 benchmarks x (cold + 8 series)
    # values come from the results file, not typed in: split25 on ConvFinQA is ahead of cold
    r = next(r for r in rows if r["benchmark"] == "convfinqa" and r["condition"] == "recompute_split25")
    assert float(r["loss_pts"]) < 0
    cold = [r for r in rows if r["condition"] == "cold"]
    assert all(float(r["ttft_vs_cold"]) == 1.0 and float(r["loss_pts"]) == 0.0 for r in cold)
    assert "meta" in json.loads(out.with_suffix(".json").read_text())
