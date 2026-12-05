"""predict.evidence_neural: the parts that need no torch (rows, the A/B cut, features, scoring)."""

from __future__ import annotations

import copy

import pytest

from kvroute.predict.evidence import _gold, units
from kvroute.predict.evidence_model import dataset
from kvroute.predict.evidence_neural import (
    capped,
    collect,
    evaluate,
    group_features,
    part,
    queries,
    summarise,
)
from tests.test_evidence_model import _conv

np = pytest.importorskip("numpy")


def test_collect_matches_the_trees_dataset_row_for_row():
    convs = [_conv(i) for i in range(6)]
    d = collect(convs)
    X, y, _ = dataset(convs)
    assert d["X"] == X and d["y"] == y
    assert len(d["text"]) == len(d["turn"]) == len(y)
    for t in d["turns"]:
        a, b = t["rows"]
        assert b - a == len(t["units"]) and set(d["turn"][a:b]) == {d["turns"].index(t)}
        assert d["text"][a:b] == [t["conv"].system[u0:u1] for u0, u1 in t["units"]]


def test_queries_never_read_the_annotation_or_this_turns_answer():
    c = _conv(0)
    d = copy.deepcopy(c)
    d.meta["evidence"] = [[], [], []]
    d.reference = ["x", "y", "z"]
    assert queries(c, 1, "fact 0") == queries(d, 1, "fact 0")
    q = queries(c, 2, "A" * 1000)
    assert _gold(c, 2) not in q["ctx"], "this turn's answer is never in the query"
    assert len(q["ctx"]) < 500, "the previous answer is capped"


def test_the_train_cut_is_fixed_and_disjoint():
    ids = [f"conv-{i}" for i in range(400)]
    cut = [part(i) for i in ids]
    assert cut == [part(i) for i in ids] and 150 < cut.count("A") < 250
    convs = [_conv(i) for i in range(20)]
    assert [c.conv_id for c in capped(convs, 5)] == [c.conv_id for c in capped(convs[::-1], 5)]


def test_group_features_rank_within_the_turn_only():
    f = group_features([3.0, 1.0, 2.0, 10.0, 30.0], [0, 0, 0, 1, 1])
    assert f[:, 0].tolist() == [3.0, 1.0, 2.0, 10.0, 30.0]
    assert f[:, 1].tolist() == [0.0, -2.0, -1.0, -20.0, 0.0]
    assert f[:, 2].tolist() == [1.0, 0.0, 0.5, 0.0, 1.0]


def test_evaluate_scores_a_perfect_and_a_reversed_ranker():
    d = collect([_conv(i) for i in range(8)])
    y = np.asarray(d["y"], dtype=float)
    rows = evaluate(d, {"good": y, "bad": -y})
    assert all(r["good_top1"] and r["good_coverage_x1"] == 1.0 for r in rows)
    assert not any(r["bad_top1"] for r in rows)
    s = summarise(rows, ["good", "bad"], "good")[0]
    assert s["bad_coverage_x1_gain"] < 0 and "good_coverage_x1_gain" not in s
    assert len(units(d["turns"][0]["conv"])) == 8


def test_dense_and_xenc_scores_are_built_on_embed_and_cross_scores(monkeypatch):
    import kvroute.predict.evidence_neural as en

    def fake_embed(texts, model_name=en.DENSE, batch=256):
        v = np.array([[len(t), t.count("o") + 1.0] for t in texts], dtype=np.float32)
        return v / np.linalg.norm(v, axis=1, keepdims=True)

    def fake_cross(model, left, right, batch=256, max_length=192):
        return np.array(
            [len(set(a.split()) & set(b.split())) for a, b in zip(left, right, strict=True)], dtype=np.float32
        )

    monkeypatch.setattr(en, "embed", fake_embed)
    monkeypatch.setattr(en, "cross_scores", fake_cross)
    d = collect([_conv(i) for i in range(3)])
    dn = en.dense_scores(d)
    for t in d["turns"]:
        a, b = t["rows"]
        uv = fake_embed(d["text"][a:b])
        qv = fake_embed([en.DENSE_QUERY_PREFIX + t["queries"]["q"]])[0]
        assert np.allclose(dn["q"][a:b], uv @ qv)
        cv = fake_embed([en.DENSE_QUERY_PREFIX + t["queries"]["ctx"]])[0]
        assert np.allclose(dn["ctx"][a:b], uv @ cv)
    xs = en.xenc_scores(d, "some/model", "tagged")
    left = [d["turns"][i]["queries"]["tagged"] for i in d["turn"]]
    assert np.allclose(xs, fake_cross("some/model", left, d["text"]))


def test_model_loaders_are_cached(monkeypatch):
    import kvroute.predict.evidence_neural as en

    calls = []
    monkeypatch.setattr(
        en, "_from_pretrained", lambda kind, name: calls.append((kind, name)) or (object(), object())
    )
    en.load_encoder.cache_clear()
    en.load_cross.cache_clear()
    assert en.load_encoder("m") is en.load_encoder("m")
    assert en.load_cross("x") is en.load_cross("x")
    assert calls == [("encoder", "m"), ("cross", "x")]
    en.load_encoder.cache_clear()
    en.load_cross.cache_clear()


def test_a_finetune_save_clears_the_cross_encoder_cache(monkeypatch):
    import kvroute.predict.evidence_neural as en

    loads = []
    monkeypatch.setattr(en, "_from_pretrained", lambda kind, name: loads.append(name) or (object(), object()))

    class Fake:
        def __init__(self):
            self.saved = []

        def save_pretrained(self, path):
            self.saved.append(path)

    net, tok = Fake(), Fake()
    en.load_cross.cache_clear()
    try:
        en.load_cross("d")
        en.load_cross("d")
        assert loads == ["d"], "the second load is served from the cache"
        en._save_finetuned(net, tok, "d")
        assert net.saved == ["d"] and tok.saved == ["d"]
        en.load_cross("d")
        assert loads == ["d", "d"], "after a save the folder is read again, not served stale"
    finally:
        en.load_cross.cache_clear()
        en.load_encoder.cache_clear()
