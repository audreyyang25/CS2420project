"""The capability-gap probe: gold-history prompts and the paired comparison. CPU only, no vLLM."""

import json

import pytest

from kvroute.bench.base import Conversation
from kvroute.labels.gap_probe import compare, gold_prompts, load_scores
from kvroute.provenance import META_KEY

S, L = "llama-3.1-8b", "llama-3.1-70b"


def _conv(refs=("a0", "a1", "a2")):
    return Conversation(
        conv_id="c1",
        benchmark="coqa",
        task_type="t",
        system="passage",
        user_turns=["q0", "q1", "q2"],
        reference=[{"role": "assistant", "content": r} if r else None for r in refs],
    )


def test_every_model_sees_the_gold_history_not_its_own():
    prompts = gold_prompts(_conv())
    assert [t for t, _ in prompts] == [0, 1, 2]
    _, last = prompts[2]
    assert [m["content"] for m in last] == ["passage", "q0", "a0", "q1", "a1", "q2"]
    assert prompts[0][1] == [{"role": "system", "content": "passage"}, {"role": "user", "content": "q0"}]


def test_a_missing_reference_ends_the_conversation():
    """A later turn would need a history that does not exist; never fill it with a model's answer."""
    assert [t for t, _ in gold_prompts(_conv(refs=("a0", None, "a2")))] == [0, 1]


def _cells(pairs):
    """{(bench, conv, turn): {S: s, L: l}} from per-conversation lists of (s, l)."""
    return {
        ("coqa", f"c{c}", t): {S: s, L: g} for c, turns in enumerate(pairs) for t, (s, g) in enumerate(turns)
    }


def test_identical_models_show_no_gap_and_no_headroom():
    cells = _cells([[(0.5, 0.5), (1.0, 1.0)] for _ in range(10)])
    r = compare(cells, S, L, "coqa", n_boot=200)
    assert r["diff"] == 0 and r["tie"] == 1 and r["headroom_over_large"] == 0
    assert not r["significant"]


def test_a_consistent_gap_is_significant():
    cells = _cells([[(0.4, 0.8), (0.5, 0.9), (0.6, 0.6)] for _ in range(12)])
    r = compare(cells, S, L, "coqa", n_boot=500)
    assert r["diff"] == pytest.approx(0.8 / 3)
    assert r["significant"] and r["diff_ci95"][0] > 0
    assert r["win"] == pytest.approx(2 / 3) and r["tie"] == pytest.approx(1 / 3) and r["loss"] == 0
    assert r["headroom_over_large"] == 0, "the larger model is never beaten: a router has nothing to add"


def test_complementary_models_tie_on_average_but_leave_headroom():
    """The 3B/8B shape: no average gap, yet each model wins different turns."""
    cells = _cells([[(1.0, 0.0), (0.0, 1.0)] for _ in range(10)])
    r = compare(cells, S, L, "coqa", n_boot=200)
    assert r["diff"] == 0 and not r["significant"]
    assert r["win"] == 0.5 and r["loss"] == 0.5
    assert r["oracle"] == 1.0 and r["headroom_over_large"] == 0.5


def test_the_interval_resamples_conversations_not_turns():
    """One conversation with a huge gap and nine with none: a turn-level bootstrap would call the
    pooled gap tight; resampling conversations keeps that one passage's weight honest."""
    cells = _cells([[(0.0, 1.0)] * 10] + [[(0.5, 0.5)] * 10 for _ in range(9)])
    r = compare(cells, S, L, "coqa", n_boot=2000)
    assert r["n_conv"] == 10 and r["diff"] == pytest.approx(0.1)
    assert r["diff_ci95"][0] == pytest.approx(0.0), "a resample without that conversation shows no gap"


def test_only_turns_both_models_answered_are_compared(tmp_path):
    rows = [
        {"benchmark": "coqa", "conv_id": "c", "turn_idx": 0, "model": S, "task_score": 0.2},
        {"benchmark": "coqa", "conv_id": "c", "turn_idx": 0, "model": L, "task_score": 0.6},
        {"benchmark": "coqa", "conv_id": "c", "turn_idx": 1, "model": S, "task_score": 0.3},
        {"benchmark": "coqa", "conv_id": "c", "turn_idx": 1, "model": L, "task_score": None},
    ]
    p = tmp_path / "x.jsonl"
    p.write_text("\n".join([json.dumps({META_KEY: {}}), *map(json.dumps, rows)]))
    r = compare(load_scores([p]), S, L, None, n_boot=50)
    assert r["n_turns"] == 1 and r["diff"] == pytest.approx(0.4)


# ------------------------------------------------------------------- gold NLL and splits


def test_gold_span_is_the_reply_after_the_prompt_capped():
    from kvroute.labels.gap_probe import gold_span

    assert gold_span([1, 2, 3], [1, 2, 3, 7, 8, 9], cap=10) == (3, 6)
    assert gold_span([1, 2, 3], [1, 2, 3, 7, 8, 9], cap=2) == (3, 5)
    assert gold_span([1, 2, 3], [1, 2, 4, 7], cap=10) is None, "the prompt must be a token prefix"
    assert gold_span([1, 2, 3], [1, 2, 3], cap=10) is None, "no reply, nothing to score"


def test_mean_nll_reads_vllm_prompt_logprobs():
    from types import SimpleNamespace

    from kvroute.labels.gap_probe import mean_nll

    ids = [5, 6, 7, 8]
    plp = [None, {6: SimpleNamespace(logprob=-0.1)}, {7: SimpleNamespace(logprob=-1.0)}, {8: -3.0}]
    assert mean_nll(plp, ids, (2, 4)) == pytest.approx(2.0)


def test_nll_gap_is_positive_when_the_larger_model_finds_gold_likelier():
    cells = _cells([[(0.5, 0.5), (0.5, 0.5)] for _ in range(8)])  # F1 ties everywhere
    nll = {k: {S: 2.0, L: 1.5 if k[2] == 0 else 2.0} for k in cells}
    r = compare(cells, S, L, "coqa", n_boot=200, nll=nll)
    assert r["tie"] == 1, "F1 calls every turn a tie"
    assert r["nll_gap"] == pytest.approx(0.25) and r["nll_larger_better"] == 0.5
    assert r["nll_gap_ci95"][0] > 0, "NLL still separates the models where F1 cannot"


def test_split_limit_takes_a_number_or_a_map():
    from kvroute.labels.gap_probe import split_limit

    assert split_limit({"limit": 20}, "train") == 20
    assert split_limit({"limit": {"train": 200, "test": 20}}, "test") == 20
    assert split_limit({"limit": {"train": 200}}, "dev") is None


def test_config_trains_on_train_and_reports_test(tmp_path):
    from kvroute.config import load_config

    cfg = load_config("gap_probe")
    assert list(cfg["splits"]) == ["train", "dev", "test"]
    assert {"llama-3.2-3b", "llama-3.1-8b"} <= set(cfg["models"])


# ------------------------------------------------------------------------------------ rescore


def _probe_file(path, slug, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    meta = {META_KEY: {"git_sha": "old", "git_dirty": False, "config_sha256": "x", "created_utc": "t"}}
    lines = [json.dumps(meta)] + [json.dumps({"model": slug, **r}) for r in rows]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_rescore_reapplies_the_current_scorer_to_stored_replies(tmp_path, monkeypatch):
    """A scorer fix needs no GPU: the replies are stored. 2026-11-29: the ConvFinQA scorer lost a 1%
    tolerance that had credited '25487' for 25587 in a probe already run."""
    import kvroute.labels.gap_probe as gp
    from kvroute.bench.base import Benchmark
    from kvroute.bench.convfinqa import convfinqa_scorer
    from kvroute.config import load_config

    cfg = load_config("gap_probe_convfinqa")
    small, large = sorted(cfg["models"])[::-1][:2]  # llama-3.2-3b, llama-3.1-8b
    conv = Conversation("convfinqa_A", "convfinqa", "t", ["q0", "what is the difference?"],
                        meta={"answers": [206588.0, 25587.0]})  # fmt: skip
    loads = []

    def fake_load(name, split=None, **_):
        loads.append((name, split))
        if name == "coqa":
            raise FileNotFoundError("coqa is not staged here")
        return Benchmark(name, [conv], convfinqa_scorer)

    monkeypatch.setattr(gp, "load_benchmark", fake_load)
    src = tmp_path / "out"
    row = {"benchmark": "convfinqa", "conv_id": "convfinqa_A", "turn_idx": 1}
    coqa = {"benchmark": "coqa", "conv_id": "coqa_1", "turn_idx": 1, "output": "x", "task_score": 0.4}
    _probe_file(gp.out_file(src, "dev", small), small, [{**row, "output": "25487", "task_score": 1.0}, coqa])
    _probe_file(gp.out_file(src, "dev", large), large, [{**row, "output": "25587", "task_score": 1.0}, coqa])

    report = gp.rescore(cfg, src, "dev", src / "rescored")
    assert report[small] == {"turns": 2, "1->0": 1, "0->1": 0, "kept": 1, "unmatched": 0}
    assert report[large]["1->0"] == 0
    meta, rows = gp.read_rows(gp.out_file(src / "rescored", "dev", small))
    by = {r["benchmark"]: r for r in rows}
    assert by["convfinqa"]["task_score"] == 0.0 and by["convfinqa"]["task_score_original"] == 1.0
    assert by["coqa"]["task_score"] == 0.4, "a benchmark that cannot be loaded keeps its stored score"
    assert '"git_sha": "old"' in meta["notes"], "the rescored file names its source's provenance"
    _, original = gp.read_rows(gp.out_file(src, "dev", small))
    assert original[0]["task_score"] == 1.0, "the originals are never modified"
    assert ("convfinqa", "dev") in loads
