"""route/: cache bookkeeping, latency pricing, and the simulator on a synthetic world with a known answer.

The world: two models; odd turns are hard (large 1.0, small 0.2), even turns easy (0.9 for both).
A translated cache is safe in even-numbered conversations and loses 0.6 in odd ones; hybrid_64 is
always safe but costs a little more; text is slow. Cold costs grow with the history.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from kvroute.config import Config
from kvroute.labels.validate import pair_label
from kvroute.route.latency import Latency, group_of
from kvroute.route.simulate import CacheState, candidates, run
from kvroute.route.table import Outcome
from kvroute.schema import TurnRecord

pytest.importorskip("sklearn")

S, L = "llama-3.2-3b", "llama-3.1-8b"
BENCH, N_CONV, N_TURNS, PROMPT = "routetest", 40, 6, 20


def _cold(m, t):
    hard = t % 2 == 1
    return (1.0 if m == L else 0.2) if hard else 0.9


def _rec(conv, t, frm, to, cond, score, ttft, rollout, prefill, safe=None):
    lossy = cond in ("translated", "text") or cond.startswith("hybrid_")
    return TurnRecord(
        conv_id=f"c{conv:03d}",
        benchmark=BENCH,
        turn_idx=t,
        task_type="t",
        history_tokens=200 * t,
        rollout=rollout,
        src_model=frm,
        tgt_model=to,
        condition=cond,
        translator="ridge_k8" if cond == "translated" or cond.startswith("hybrid_") else None,
        ttft_ms=ttft,
        translate_ms=1.0 if lossy else 0.0,
        prefill_tokens=prefill,
        task_score=score,
        is_safe=safe if lossy else None,
        label_rule="test" if lossy else None,
        seed=0,
        git_sha="abc",
    )


def _world(conv):
    """Every record of one conversation, both directions, both rollouts."""
    out = []
    for t in range(1, N_TURNS + 1):
        H = 200 * t
        for frm, to in ((S, L), (L, S)):
            c = _cold(to, t)
            safe = conv % 2 == 0
            out += [
                _rec(conv, t, frm, to, "cold", c, 0.2 * H, "src", H + PROMPT),
                _rec(conv, t, frm, to, "translated", c if safe else c - 0.6, 8.0, "src", PROMPT, safe),
                _rec(conv, t, frm, to, "hybrid_64", c, 12.0 + 0.001 * H, "src", 64 + PROMPT, True),
                _rec(conv, t, frm, to, "text", c - 0.3, 400.0, "src", 100 + PROMPT, False),
                _rec(conv, t, to, to, "warm", c, 5.0, "tgt", PROMPT),
                _rec(conv, t, to, to, "cold", c, 0.2 * H, "tgt", H + PROMPT),
            ]
    return out


@pytest.fixture
def cfg(tmp_path):
    recs = tmp_path / "records"
    recs.mkdir()
    lines = [r.model_dump_json() for i in range(N_CONV) for r in _world(i)]
    (recs / "labels_primary_x.jsonl").write_text("\n".join(lines) + "\n")
    ids = [f"c{i:03d}" for i in range(N_CONV)]
    splits = tmp_path / "splits"
    splits.mkdir()
    (splits / f"{BENCH}.json").write_text(
        json.dumps({"train": ids[:24], "dev": ids[24:30], "test": ids[30:]})
    )

    # Part B's output format, with a perfect predictor
    pred = tmp_path / "predict"
    pred.mkdir()
    heads, rows = [], [json.dumps({"_meta": {}})]
    for frm, to in ((S, L), (L, S)):
        for cond in ("translated", "text", "hybrid_64"):
            heads.append(
                {
                    "pair": pair_label(frm, to),
                    "condition": cond,
                    "feature_set": "f",
                    "kind": "k",
                    "headline": True,
                }
            )
            for i in range(30, N_CONV):
                for t in range(1, N_TURNS + 1):
                    safe = cond == "hybrid_64" or (cond == "translated" and i % 2 == 0)
                    rows.append(json.dumps({
                        "pair": pair_label(frm, to), "benchmark": BENCH, "conv_id": f"c{i:03d}",
                        "turn_idx": t, "condition": cond, "split": "test", "feature_set": "f",
                        "kind": "k", "task": "clf", "pred": float(safe),
                    }))  # fmt: skip
    (pred / "summary.json").write_text(json.dumps({"results": heads}))
    (pred / "predictions.jsonl").write_text("\n".join(rows) + "\n")
    return Config(
        {
            "seed": 0,
            "records": [str(recs / "labels_primary*.jsonl")],
            "models": [L, S],
            "split": "test",
            "fit_split": "train",
            "splits_dir": str(splits),
            "predictions": str(pred / "predictions.jsonl"),
            "text_features": False,
            "lambdas": [0.0, 1e-3],
            "policies": [
                "always_small",
                "always_large",
                "mtrouter_cold",
                "always_translate",
                "ours",
                "oracle",
            ],
            "out": str(tmp_path / "out"),
        },
        "route_test",
    )


# ------------------------------------------------------------------------------ bookkeeping


def _cell(t):
    from kvroute.route.table import load_cells

    cells = {}
    for r in _world(0):
        if r.turn_idx == t:
            frm = r.tgt_model if r.rollout == "tgt" else r.src_model
            cells[(frm, r.tgt_model, r.condition)] = Outcome(
                r.task_score, r.ttft_ms, r.history_tokens, r.prefill_tokens, r.is_safe, r.rollout
            )
    assert load_cells  # imported for its contract; cells built by hand to pick one turn
    return cells


def _lat():
    return Latency.fit({("b", "c", t): _cell(t) for t in range(1, N_TURNS + 1)})


def test_warm_only_for_the_model_that_served_the_previous_turn():
    state = CacheState(prev=S)
    state.advance(600)
    cands = candidates(_cell(3), state, 600, _lat())
    warm = [c for c in cands if c.opt[2] == "warm"]
    assert [c.opt for c in warm] == [(S, S, "warm")]
    assert all(c.opt[0] == S for c in cands), "every option starts from the model holding the context"
    assert not any(c.opt == (S, S, "cold") for c in cands), "re-prefilling yourself is never a choice"


def test_resume_prices_only_the_gap():
    state = CacheState(prev=S, covered={L: 400})  # L answered turn 1, so it holds 400 tokens
    state.advance(1000)
    cands = {c.opt[2]: c for c in candidates(_cell(5), state, 1000, _lat()) if c.opt[1] == L}
    assert "resume_600" in cands
    r = cands["resume_600"]
    assert r.score == cands["cold"].score, "resume is lossless: the target's cold score"
    assert r.prefill_est == 600 + PROMPT
    assert r.ttft_ms < cands["cold"].ttft_ms


def test_no_resume_without_an_earlier_cache():
    state = CacheState(prev=S)
    state.advance(1000)
    assert not any(c.opt[2].startswith("resume_") for c in candidates(_cell(5), state, 1000, _lat()))


def test_resume_is_priced_from_the_targets_own_cache():
    assert group_of((S, L, "resume_600")) == (L, L, "own")
    assert group_of((L, L, "warm")) == (L, L, "own")
    assert group_of((S, L, "translated")) == (S, L, "translated")


def test_latency_fit_recovers_a_linear_cost():
    lat = _lat()
    assert lat.predict((S, L, "cold"), 1000, 1020) == pytest.approx(200.0, rel=0.05)
    assert lat.predict((S, L, "translated"), 1000, PROMPT) == pytest.approx(8.0, rel=0.05)


# ------------------------------------------------------------------------------- end to end


def _row(res, policy, lam):
    return next(
        r for r in res["rows"] if r["policy"] == policy and r["lambda"] == lam and r["benchmark"] == "all"
    )


def test_simulator_end_to_end(cfg):
    res = run(cfg)
    small, large = _row(res, "always_small", None), _row(res, "always_large", None)
    assert small["frac_large"] == 0 and large["frac_large"] == 1
    assert small["switch_rate"] == 0 and large["switch_rate"] == 0
    assert large["mean_score"] > small["mean_score"]

    # quality-first: routing reaches the large model's quality
    for p in ("mtrouter_cold", "ours", "oracle"):
        assert _row(res, p, 0.0)["mean_score"] >= large["mean_score"] - 1e-9, p

    # pricing the handoff: same quality as cold-only switching, for less TTFT
    ours, mt = _row(res, "ours", 1e-3), _row(res, "mtrouter_cold", 1e-3)
    assert ours["mean_score"] >= mt["mean_score"] - 1e-9
    assert ours["mean_ttft_ms"] < mt["mean_ttft_ms"]

    # translating blindly loses quality where the cache is unsafe; ours does not
    blind = _row(res, "always_translate", 1e-3)
    assert ours["mean_score"] > blind["mean_score"]

    assert np.isclose(sum(v for k, v in ours.items() if k.startswith("frac_") and k != "frac_large"), 1.0)


def test_writes_outputs(cfg):
    from kvroute.route.simulate import main

    cfg_path = cfg.out_path().parent / "route_test.yaml"
    cfg_path.write_text(json.dumps(dict(cfg)))
    assert main(["--config", str(cfg_path)]) == 0
    out = cfg.out_path()
    assert (out / "route_sim.csv").exists()
    meta = json.loads((out / "route_sim.json").read_text())
    assert meta["small"] == S and meta["large"] == L


def test_f4_frontier_renders(cfg):
    from kvroute.figures.f4_frontier import main as f4
    from kvroute.route.simulate import main

    cfg_path = cfg.out_path().parent / "route_test.yaml"
    cfg_path.write_text(json.dumps(dict(cfg)))
    main(["--config", str(cfg_path)])
    out = cfg.out_path().parent / "f4"
    assert f4([str(cfg.out_path() / "route_sim.csv"), "--out", str(out)]) == 0
    assert out.with_suffix(".png").exists()


def test_model_cost_makes_routing_switch_and_handoff_pricing_pay(cfg):
    cfg["model_cost"] = {S: 3.0, L: 8.0}
    cfg["mus"] = [0.01]
    res = run(cfg)

    def row(p):
        return next(
            r for r in res["rows"] if r["policy"] == p and r["lambda"] == 1e-3 and r["benchmark"] == "all"
        )

    ours, mt = row("ours"), row("mtrouter_cold")
    assert ours["frac_large"] < 1.0, "with a price on the large model, easy turns go to the small one"
    assert ours["switch_rate"] > 0.3
    assert ours["mean_score"] >= mt["mean_score"] - 0.01
    assert ours["mean_ttft_ms"] < mt["mean_ttft_ms"]
