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


def test_latency_blind_baseline_ignores_lambda_but_pays_the_ttft(cfg):
    """mtrouter_blind chooses as mtrouter_cold does at lambda = 0, is swept over mu only, and is
    billed the recorded TTFT of what it chose."""
    cfg["policies"] = [*cfg["policies"], "mtrouter_blind"]
    cfg["model_cost"] = {S: 3.0, L: 8.0}
    cfg["mus"] = [0.0, 0.01]
    res = run(cfg)

    def row(p, lam, mu):
        return next(
            r
            for r in res["rows"]
            if (r["policy"], r["lambda"], r["mu"], r["benchmark"]) == (p, lam, mu, "all")
        )

    blind = [r for r in res["rows"] if r["policy"] == "mtrouter_blind" and r["benchmark"] == "all"]
    assert [(r["lambda"], r["mu"]) for r in blind] == [(None, 0.0), (None, 0.01)], "one row per mu"
    for mu in (0.0, 0.01):
        b, aware0 = row("mtrouter_blind", None, mu), row("mtrouter_cold", 0.0, mu)
        for k in ("mean_score", "mean_ttft_ms", "switch_rate", "frac_large"):
            assert b[k] == pytest.approx(aware0[k]), (mu, k)
    # where the price on the large model makes it switch, blindness costs latency
    b, aware = row("mtrouter_blind", None, 0.01), row("mtrouter_cold", 1e-3, 0.01)
    assert b["switch_rate"] > 0
    assert b["mean_ttft_ms"] >= aware["mean_ttft_ms"]
    assert row("mtrouter_blind", None, 0.0)["frac_large"] != b["frac_large"], "mu still moves it"


# ----------------------------------------------------- MTRouter's estimator (vendored upstream)


def _fake_encoder(dim=16):
    """Stands in for Qwen3-Embedding: the embedding says whether the LAST question is hard."""
    import torch
    import torch.nn as nn

    class Fake(nn.Module):
        encoder = None
        output_dim = dim

        def forward(self, messages=None, text=None):
            hard = "hard" in messages[-1]["content"]
            v = torch.zeros(dim)
            v[0], v[1] = (1.0, 0.0) if hard else (0.0, 1.0)
            return v

        def forward_batch(self, batch):
            return torch.stack([self.forward(messages=m) for m in batch])

    return Fake()


@pytest.fixture
def mt_cfg(cfg, tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from kvroute.bench.base import Conversation
    from kvroute.route import mtrouter

    convs = {
        (BENCH, f"c{i:03d}"): Conversation(
            conv_id=f"c{i:03d}",
            benchmark=BENCH,
            task_type="t",
            system="a passage",
            user_turns=[f"{'hard' if t % 2 else 'easy'} question {t}" for t in range(N_TURNS + 1)],
        )
        for i in range(N_CONV)
    }
    # label records carry no output in this synthetic world; the estimator needs each model's replies
    recs = cfg.out_path().parent / "records" / "labels_primary_x.jsonl"
    lines = []
    for line in recs.read_text().splitlines():
        d = json.loads(line)
        d["output"] = "an answer"
        lines.append(json.dumps(d))
    recs.write_text("\n".join(lines) + "\n")
    train_ids = {BENCH: {f"c{i:03d}" for i in range(24)}}
    hp = {**mtrouter.HPARAMS, "epochs": 60, "early_stop": 0}
    qf, emb, meta = mtrouter.fit_from_records(
        [str(recs)], convs, train_ids, [S, L], {S: 3.0, L: 8.0}, _fake_encoder(), seed=0, hp=hp
    )
    out = tmp_path / "mtrouter"
    mtrouter.save(out, qf, emb, meta)
    cfg["mtrouter"] = str(out)
    return cfg, meta


def test_mtrouter_messages_put_the_passage_where_upstream_reads_the_task():
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from kvroute.bench.base import Conversation
    from kvroute.route import mtrouter

    mtrouter.vendor()
    from miniagenticrouter.research.training.encoders import segment_history_standalone

    class Tok:  # upstream only counts and truncates tokens
        def encode(self, text, add_special_tokens=False):
            return text.split()

        def decode(self, ids):
            return " ".join(ids)

    conv = Conversation(
        conv_id="c", benchmark="b", task_type="t", system="THE PASSAGE", user_turns=["q0", "q1", "q2"]
    )
    msgs = mtrouter.render_messages(conv, 2, {1: "a1"})  # turn 0's answer is not in label records
    text = segment_history_standalone(msgs, Tok(), max_tokens=8192)
    assert text.startswith("[Task]\nTHE PASSAGE\n\n[Context]\n")
    assert [m["role"] for m in msgs] == ["user", "user", "assistant", "user"]
    for part in ("q0", "q1", "a1", "q2"):
        assert part in text


def test_mtrouter_estimator_learns_the_turn_and_survives_a_round_trip(mt_cfg):
    from pathlib import Path

    from kvroute.route import mtrouter

    cfg, meta = mt_cfg
    assert meta["turn0_answer"] is False and meta["histories_by_model"] == {S: 240, L: 240}
    q = mtrouter.load(Path(cfg["mtrouter"]))
    hard, easy = (BENCH, "c035", 3), (BENCH, "c035", 4)  # a test conversation
    assert q.predict(L, hard, 600, frm=S) - q.predict(S, hard, 600, frm=S) > 0.5
    assert abs(q.predict(L, easy, 800, frm=S) - q.predict(S, easy, 800, frm=S)) < 0.2
    assert q.greedy(hard, S, [S, L]) == L
    assert q.misses == 0


def test_mtrouter_policies_in_the_simulator(mt_cfg):
    cfg, _ = mt_cfg
    cfg["policies"] = [*cfg["policies"], "mtrouter", "mtrouter_q_blind", "ours_mtq"]
    cfg["model_cost"] = {S: 3.0, L: 8.0}
    cfg["mus"] = [0.0, 0.01]
    res = run(cfg)

    def rows(p):
        return [r for r in res["rows"] if r["policy"] == p and r["benchmark"] == "all"]

    (mt,) = rows("mtrouter")  # no knob: one point
    assert (mt["lambda"], mt["mu"]) == (None, None)
    assert set(k for k in mt if k.startswith("frac_") and k != "frac_large") <= {"frac_warm", "frac_cold"}
    large = _row(res, "always_large", None)
    assert mt["mean_score"] >= large["mean_score"] - 0.02, "it reaches the large model on hard turns"

    blind = next(r for r in rows("mtrouter_q_blind") if r["mu"] == 0.01)
    ours = next(r for r in rows("ours_mtq") if r["mu"] == 0.01 and r["lambda"] == 1e-3)
    assert blind["switch_rate"] > 0.3
    assert ours["mean_score"] >= blind["mean_score"] - 0.01
    assert ours["mean_ttft_ms"] < blind["mean_ttft_ms"], "same estimator; pricing the handoff pays"


def test_mtrouter_policy_without_a_checkpoint_fails_loudly(cfg):
    cfg["policies"] = [*cfg["policies"], "mtrouter"]
    with pytest.raises(SystemExit, match=r"kvroute\.route\.mtrouter"):
        run(cfg)


def test_nohist_floor_is_never_a_routing_option(tmp_path):
    """The floor is labelled for reporting; a policy must never be offered it."""
    from kvroute.provenance import JsonlWriter, run_meta
    from kvroute.route.table import load_cells

    path = tmp_path / "labels_x.src.jsonl"
    with JsonlWriter(path, run_meta("x.yaml", "0" * 64, 0)) as w:
        w.write(_rec(0, 1, S, L, "cold", 0.9, 50.0, "src", 300))
        w.write(_rec(0, 1, S, L, "nohist", 0.95, 10.0, "src", 50))
    cells = load_cells([str(path)])
    opts = {o[2] for cell in cells.values() for o in cell}
    assert opts == {"cold"}, opts
