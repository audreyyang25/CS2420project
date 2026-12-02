"""attn_ranker: trees + learned heads, fitted from offline features, used per turn."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("sklearn")
from test_evidence_3b_eval import _turns


def _masses(x):
    return x.attn.reshape(len(x.y), -1, x.n_heads)


def test_the_fitted_ranker_puts_the_planted_evidence_first(tmp_path):
    from kvroute.predict.attn_ranker import fit

    train = _turns(tmp_path, range(40), "train")
    dev = _turns(tmp_path, range(100, 110), "dev")
    ranker = fit({"coqa": train}, seed=0)
    hits = [x.y[int(np.argmax(ranker.scores(x.conv, x.t, None, _masses(x))))] for x in dev]
    assert np.mean(hits) > 0.9


def test_rank_returns_units_best_first_and_round_trips(tmp_path):
    from kvroute.predict.attn_ranker import AttnRanker, fit
    from kvroute.predict.evidence import units

    train = _turns(tmp_path, range(40), "train")
    ranker = fit({"coqa": train}, seed=0)
    ranker.save(tmp_path / "r.pkl")
    back = AttnRanker.load(tmp_path / "r.pkl")
    x = train[0]
    m = _masses(x)
    order = back.rank(x.conv, x.t, None, m)
    assert sorted(order) == sorted(units(x.conv)) and order == ranker.rank(x.conv, x.t, None, m)


def test_the_trees_see_the_heads_score_out_of_fold(tmp_path):
    from kvroute.predict.attn_ranker import fit

    ranker = fit({"coqa": _turns(tmp_path, range(40), "train")}, seed=0)
    assert ranker.meta["coqa"]["heads_score_on_train"] == "out-of-fold"


def test_an_unknown_benchmark_is_an_error(tmp_path):
    from kvroute.predict.attn_ranker import fit

    ranker = fit({"coqa": _turns(tmp_path, range(20), "train")}, seed=0)
    x = _turns(tmp_path, range(200, 201), "dev")[0]
    x.conv.benchmark = "quac"
    with pytest.raises(KeyError, match="quac"):
        ranker.scores(x.conv, x.t, None, _masses(x))


def test_masses_of_the_wrong_shape_are_refused(tmp_path):
    from kvroute.predict.attn_ranker import fit

    train = _turns(tmp_path, range(20), "train")
    ranker = fit({"coqa": train}, seed=0)
    x = train[0]
    m = _masses(x)
    with pytest.raises(ValueError, match="wrong model or extraction"):
        ranker.scores(x.conv, x.t, None, m[:, :, :-1])  # one head short per layer
    with pytest.raises(ValueError, match="wrong model or extraction"):
        ranker.scores(x.conv, x.t, None, m[:-1])  # one unit short
    with pytest.raises(ValueError, match="wrong model or extraction"):
        ranker.scores(x.conv, x.t, None, m.reshape(m.shape[0], -1))  # not [U, layers, heads]


def test_n_features_is_the_heads_width(tmp_path):
    from kvroute.predict.attn_ranker import fit

    train = _turns(tmp_path, range(20), "train")
    ranker = fit({"coqa": train}, seed=0)
    m = _masses(train[0])
    assert ranker.n_features("coqa") == m.shape[1] * m.shape[2]
    with pytest.raises(KeyError, match="quac"):
        ranker.n_features("quac")
