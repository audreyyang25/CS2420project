"""Conversation-level splits: determinism, no leakage, balance, and the None-vs-empty rule."""

import json

import pytest

from kvroute.bench.base import Benchmark, Conversation, load_benchmark, no_scorer
from kvroute.bench.splits import (
    _largest_remainder,
    depth_bucket,
    filter_to_split,
    load_split,
    make_splits,
    split_report,
    write_splits,
)

FRACTIONS = {"train": 0.6, "dev": 0.2, "test": 0.2}


def convs(n, benchmark="b", task_types=("chat",), depths=(4,)):
    out = []
    for i in range(n):
        tt = task_types[i % len(task_types)]
        d = depths[i % len(depths)]
        out.append(
            Conversation(
                conv_id=f"{benchmark}_{i:04d}",
                benchmark=benchmark,
                task_type=tt,
                user_turns=[f"turn {t}" for t in range(d)],
            )
        )
    return out


def test_every_conversation_lands_in_exactly_one_split():
    c = convs(100)
    s = make_splits(c, FRACTIONS)
    seen = [cid for ids in s.values() for cid in ids]
    assert sorted(seen) == sorted(x.conv_id for x in c)
    assert len(seen) == len(set(seen)), "a conversation appears in two splits -- that is leakage"


def test_is_deterministic_and_independent_of_input_order():
    c = convs(60)
    a = make_splits(c, FRACTIONS)
    b = make_splits(list(reversed(c)), FRACTIONS)
    assert a == b, "the split must depend only on conv_ids and the seed, not on adapter order"


def test_seed_changes_the_assignment():
    c = convs(60)
    assert make_splits(c, FRACTIONS, seed=0) != make_splits(c, FRACTIONS, seed=1)


def test_ratios_are_close_to_requested():
    c = convs(300)
    s = make_splits(c, FRACTIONS)
    assert abs(len(s["train"]) / 300 - 0.6) < 0.02
    assert abs(len(s["dev"]) / 300 - 0.2) < 0.02
    assert abs(len(s["test"]) / 300 - 0.2) < 0.02


def test_stratifies_task_type_and_depth():
    """Each stratum is split ~60/20/20 on its own, so no split is depth- or task-skewed."""
    c = convs(240, task_types=("chat", "function_call", "retrieval"), depths=(2, 6, 12, 30))
    s = make_splits(c, FRACTIONS, stratify_by=("task_type", "depth"))
    where = {cid: name for name, ids in s.items() for cid in ids}
    by_id = {x.conv_id: x for x in c}
    for tt in ("chat", "function_call", "retrieval"):
        for bucket in ("2-3", "4-7", "8-15", "16+"):
            ids = [i for i, x in by_id.items() if x.task_type == tt and depth_bucket(x.n_turns) == bucket]
            if len(ids) < 5:
                continue
            train = sum(1 for i in ids if where[i] == "train")
            assert 0.4 <= train / len(ids) <= 0.8, f"{tt}/{bucket} skewed: {train}/{len(ids)}"


def test_depth_buckets():
    assert depth_bucket(2) == "2-3"
    assert depth_bucket(3) == "2-3"
    assert depth_bucket(4) == "4-7"
    assert depth_bucket(15) == "8-15"
    assert depth_bucket(16) == depth_bucket(400) == "16+"


def test_a_stratum_too_small_to_split_goes_to_train():
    """Largest-remainder with train first: a lone conversation trains, never silently becomes
    the entire test set for its stratum."""
    assert _largest_remainder(1, FRACTIONS) == {"train": 1, "dev": 0, "test": 0}
    assert sum(_largest_remainder(7, FRACTIONS).values()) == 7


def test_fractions_must_sum_to_one():
    with pytest.raises(ValueError, match="sum to 1"):
        make_splits(convs(10), {"train": 0.6, "dev": 0.2})


def test_unknown_split_name_is_rejected():
    with pytest.raises(ValueError, match="unknown split"):
        make_splits(convs(10), {"train": 0.5, "holdout": 0.5})


def test_missing_file_means_use_everything_not_nothing(tmp_path):
    """The failure this guards: a benchmark silently yielding zero conversations because its
    split file does not exist yet, which looks like a finished run that measured nothing."""
    assert load_split("nope", "dev", tmp_path) is None
    b = Benchmark("nope", convs(10, benchmark="nope"), no_scorer)
    assert len(filter_to_split(b, "dev", tmp_path)) == 10


def test_filter_is_idempotent(tmp_path):
    c = convs(50, benchmark="b")
    s = make_splits(c, FRACTIONS)
    write_splits("b", s, seed=0, stratify_by=("task_type",), splits_dir=tmp_path)
    b = Benchmark("b", c, no_scorer)
    once = filter_to_split(b, "dev", tmp_path)
    twice = filter_to_split(once, "dev", tmp_path)
    assert [x.conv_id for x in once] == [x.conv_id for x in twice] == sorted(s["dev"])


def test_written_file_carries_provenance(tmp_path):
    c = convs(30)
    s = make_splits(c, FRACTIONS)
    p = write_splits("b", s, seed=0, stratify_by=("task_type", "depth"), splits_dir=tmp_path)
    obj = json.loads(p.read_text())
    assert obj["benchmark"] == "b" and obj["seed"] == 0 and obj["n_conversations"] == 30
    assert obj["stratify_by"] == ["task_type", "depth"]
    assert "git_sha" in obj and "created_utc" in obj
    assert sorted(obj["train"] + obj["dev"] + obj["test"]) == sorted(x.conv_id for x in c)


def test_load_benchmark_applies_the_split_and_limit_in_the_right_order(tmp_path, monkeypatch):
    """--limit N --split dev must give N *dev* conversations, not the dev subset of the first N."""
    import kvroute.bench.splits as sp

    path = tmp_path / "c.jsonl"
    path.write_text(
        "\n".join(
            json.dumps({"conv_id": f"x{i}", "task_type": "chat", "user_turns": ["a", "b"]}) for i in range(60)
        )
    )
    all_convs = list(load_benchmark("jsonl", path=path))
    s = make_splits(all_convs, FRACTIONS)
    write_splits("jsonl", s, seed=0, stratify_by=("task_type",), splits_dir=tmp_path)
    monkeypatch.setattr(sp, "DEFAULT_SPLITS_DIR", tmp_path)

    dev = load_benchmark("jsonl", split="dev", path=path)
    assert {c.conv_id for c in dev} == set(s["dev"])
    five = load_benchmark("jsonl", split="dev", limit=5, path=path)
    assert len(five) == 5
    assert {c.conv_id for c in five} <= set(s["dev"])


def test_report_mentions_turn_mass(tmp_path):
    """Conversation counts can be 60/20/20 while turn counts are not, because deep conversations
    carry more turns. The report shows both so the skew cannot hide."""
    c = convs(60, depths=(2, 30))
    s = make_splits(c, FRACTIONS)
    text = split_report(c, s)
    assert "turns (not conversations)" in text and "TOTAL" in text
