"""xenc_ranker: the live form of Wency's predictor #3 inside the trees."""

from __future__ import annotations

import numpy as np
import pytest

from kvroute.predict.evidence import units

pytest.importorskip("sklearn")


class _Trees:
    """Scores a unit by its LAST feature column: the fine-tuned cross-encoder's rank percentile."""

    def predict_proba(self, X):
        s = np.asarray(X)[:, -1]
        return np.column_stack([1 - s, s])


def _conv():
    from kvroute.bench.base import Conversation

    doc = "Alpha is first. Beta is second. Gamma is third."
    return Conversation(
        conv_id="x1",
        benchmark="coqa",
        task_type="qa",
        system=doc,
        user_turns=[{"role": "user", "content": "What is first?"}, {"role": "user", "content": "And third?"}],
        meta={"units": [(0, 15), (16, 32), (33, 48)]},
    )


def test_rank_orders_units_by_the_trees_on_this_turns_scores(monkeypatch):
    from kvroute.predict.xenc_ranker import XencRanker

    conv = _conv()
    us = units(conv)
    if len(us) < 2:
        pytest.skip("the stub conversation has no units under this adapter")
    r = XencRanker({"coqa": _Trees()}, {"coqa": "unused"}, {})
    monkeypatch.setattr(r, "_dense", lambda texts, qs: np.zeros((len(qs), len(texts))))
    seen = {}

    def xenc(bench, query, texts):
        seen["query"] = query
        return np.arange(len(texts), dtype=np.float32)  # the last unit scores highest

    monkeypatch.setattr(r, "_xenc", xenc)
    order = r.rank(conv, 1, "Alpha")
    assert order[0] == us[-1] and order[-1] == us[0]
    # the query is (previous question, previous answer, this question): no gold of this turn
    assert "What is first?" in seen["query"] and "Alpha" in seen["query"] and "And third?" in seen["query"]


def test_unknown_benchmark_is_a_key_error():
    from kvroute.predict.xenc_ranker import XencRanker

    conv = _conv()
    with pytest.raises(KeyError, match="coqa"):
        XencRanker({"quac": _Trees()}, {"quac": "unused"}, {}).scores(conv, 1, None)
