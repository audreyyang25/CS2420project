"""xenc_ranker: Wency's #3 (fine-tuned cross-encoder inside the trees), fitted once, served per turn."""

from __future__ import annotations

import copy
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("sklearn")

import kvroute.predict.evidence_neural as en  # noqa: E402
from kvroute.predict.evidence import units  # noqa: E402
from tests.test_evidence_model import _conv  # noqa: E402


def _fake_embed(texts, model_name=en.DENSE, batch=256):
    v = np.array([[len(t) + 1.0, sum(map(ord, t)) % 97 + 1.0, t.count(" ") + 1.0] for t in texts], np.float32)
    return v / np.linalg.norm(v, axis=1, keepdims=True) if len(texts) else np.zeros((0, 3), np.float32)


def _fake_cross(model, left, right, batch=256, max_length=192):
    return np.array(
        [len(set(a.lower().split()) & set(b.lower().split())) for a, b in zip(left, right, strict=True)],
        np.float32,
    )


def _fake_finetune(data, out_dir, **kw):
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    (Path(out_dir) / "config.json").write_text("{}")


@pytest.fixture
def fakes(monkeypatch):
    monkeypatch.setattr(en, "embed", _fake_embed)
    monkeypatch.setattr(en, "cross_scores", _fake_cross)
    monkeypatch.setattr(en, "finetune", _fake_finetune)


def _fit(tmp_path, n=60):
    from kvroute.predict.xenc_ranker import fit

    return fit({"coqa": [_conv(i) for i in range(n)]}, tmp_path / "xenc", limit_a=None, limit_b=None)


def test_live_features_match_the_offline_rows(fakes, tmp_path):
    ranker = _fit(tmp_path)
    c = _conv(500)
    d = en.collect([c])
    t = d["turns"][0]
    a, b = t["rows"]
    turn = d["turn"][a:b]
    dn = en.dense_scores({"turns": [t], "text": d["text"][a:b], "turn": [0] * (b - a)})
    off = np.hstack(
        [
            np.asarray(d["X"][a:b], dtype=np.float64),
            en.group_features(dn["q"], [0] * (b - a)),
            en.group_features(dn["ctx"], [0] * (b - a)),
            en.group_features(
                en.xenc_scores({"turns": [t], "text": d["text"][a:b], "turn": [0] * (b - a)}, "m", "tagged"),
                turn,
            ),
        ]
    )
    live = ranker.features(c, t["t"], en._gold(c, t["t"] - 1))
    assert live.shape == off.shape and np.allclose(live, off)


def test_the_fitted_ranker_finds_the_planted_evidence(fakes, tmp_path):
    ranker = _fit(tmp_path)
    hits = []
    for i in range(300, 310):
        c = _conv(i)
        top = ranker.rank(c, 2, en._gold(c, 1))[0]
        hits.append(list(top) == c.meta["evidence"][2][0])
    assert np.mean(hits) >= 0.8


def test_the_query_reads_the_given_previous_answer_never_gold(fakes, tmp_path):
    ranker = _fit(tmp_path)
    c = _conv(400)
    d = copy.deepcopy(c)
    d.reference = ["x", "y", "z"]
    d.meta["evidence"] = [[], [], []]
    assert np.allclose(ranker.features(c, 2, "my own answer"), ranker.features(d, 2, "my own answer"))
    assert not np.allclose(ranker.features(c, 2, "my own answer"), ranker.features(c, 2, "fact 3"))


def test_units_are_embedded_once_per_conversation(fakes, tmp_path, monkeypatch):
    ranker = _fit(tmp_path)
    c = _conv(401)
    n_units = len(units(c))
    seen = []
    monkeypatch.setattr(en, "embed", lambda texts, *a, **k: seen.append(len(texts)) or _fake_embed(texts))
    ranker.rank(c, 1, "fact 0")
    ranker.rank(c, 2, "fact 3")
    assert seen.count(n_units) == 1, "the document's units once; each turn embeds only its 2 queries"


def test_save_load_round_trip_and_relative_model_dirs(fakes, tmp_path):
    from kvroute.predict.xenc_ranker import XencRanker

    ranker = _fit(tmp_path)
    ranker.save(tmp_path / "xenc" / "xenc_ranker.pkl")
    moved = tmp_path / "moved"
    (tmp_path / "xenc").rename(moved)
    back = XencRanker.load(moved / "xenc_ranker.pkl")
    assert Path(back.xft_dirs["coqa"]).is_dir() and str(moved) in back.xft_dirs["coqa"]
    c = _conv(402)
    assert back.rank(c, 2, "fact 3") == ranker.rank(c, 2, "fact 3")


def test_an_unknown_benchmark_is_refused(fakes, tmp_path):
    ranker = _fit(tmp_path, n=20)
    c = _conv(403)
    c.benchmark = "quac"
    with pytest.raises(KeyError, match="quac"):
        ranker.rank(c, 1, None)


def test_a_ranker_written_with_another_feature_list_is_refused(fakes, tmp_path):
    import pickle

    from kvroute.predict.xenc_ranker import XencRanker

    ranker = _fit(tmp_path, n=20)
    p = tmp_path / "xenc" / "xenc_ranker.pkl"
    ranker.save(p)
    d = pickle.loads(p.read_bytes())
    d["features"] = d["features"][:-1]
    p.write_bytes(pickle.dumps(d))
    with pytest.raises(ValueError, match="feature list"):
        XencRanker.load(p)
