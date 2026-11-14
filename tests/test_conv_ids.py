"""conv_id must be unique per benchmark: it is the split key and the labeller's resume key.

CoQA has no id column, and hashing only story + first question collided on real data (8 ids in
train_sft, one of them landing in both dev and test). These tests pin the fix: the id hashes the
whole conversation, exact duplicates are dropped, and `load_benchmark` refuses duplicates from
any adapter.
"""

from __future__ import annotations

import pandas as pd
import pytest

from kvroute.bench import base
from kvroute.bench.base import Benchmark, Conversation, load_benchmark, no_scorer
from kvroute.bench.convqa import coqa_adapter

STORY = "Tom went to the park. He took his dog. It rained, so they went home early."


def _row(questions, answers, source="race", story=STORY):
    return {"source": source, "story": story, "questions": questions, "answers": {"input_text": answers}}


def _write(tmp_path, rows):
    pd.DataFrame(rows).to_parquet(tmp_path / "train-00000.parquet")
    return tmp_path


def test_same_story_and_first_question_get_different_ids(tmp_path):
    root = _write(
        tmp_path,
        [
            _row(["Who went to the park?", "Why did they leave?"], ["Tom", "it rained"]),
            _row(["Who went to the park?", "What did he take?"], ["Tom", "his dog"]),
        ],
    )
    convs = coqa_adapter(root=root).conversations
    assert len(convs) == 2
    assert convs[0].conv_id != convs[1].conv_id


def test_exact_duplicate_rows_are_dropped(tmp_path):
    row = _row(["Who went to the park?", "Why did they leave?"], ["Tom", "it rained"])
    convs = coqa_adapter(root=_write(tmp_path, [row, dict(row)])).conversations
    assert len(convs) == 1


def test_ids_are_stable_across_loads(tmp_path):
    root = _write(tmp_path, [_row(["Who?", "Why?"], ["Tom", "rain"])])
    assert (
        coqa_adapter(root=root).conversations[0].conv_id == coqa_adapter(root=root).conversations[0].conv_id
    )


def test_load_benchmark_refuses_duplicate_ids(monkeypatch):
    def conv(cid):
        return Conversation(conv_id=cid, benchmark="dupes", task_type="t", user_turns=["a", "b"])

    monkeypatch.setitem(
        base._REGISTRY, "dupes", lambda **_: Benchmark("dupes", [conv("x"), conv("y"), conv("x")], no_scorer)
    )
    with pytest.raises(ValueError, match="duplicate conv_id"):
        load_benchmark("dupes")
