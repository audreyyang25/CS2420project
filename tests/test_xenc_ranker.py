"""xenc_ranker: Wency's #3 (fine-tuned cross-encoder inside the trees), fitted once, served per turn."""

from __future__ import annotations

import copy
import json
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


def _fake_save_dense(name, out_dir):
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    (Path(out_dir) / "config.json").write_text(json.dumps({"saved_from": name}))


@pytest.fixture
def fakes(monkeypatch):
    import kvroute.predict.xenc_ranker as xr

    monkeypatch.setattr(en, "embed", _fake_embed)
    monkeypatch.setattr(en, "cross_scores", _fake_cross)
    monkeypatch.setattr(en, "finetune", _fake_finetune)
    monkeypatch.setattr(xr, "_save_dense", _fake_save_dense)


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
    unit_texts = [c.system[a:b] for a, b in units(c)]
    seen = []
    monkeypatch.setattr(en, "embed", lambda texts, *a, **k: seen.append(list(texts)) or _fake_embed(texts))
    ranker.rank(c, 1, "fact 0")
    ranker.rank(c, 2, "fact 3")
    assert seen.count(unit_texts) == 1, "the document's units once; each turn embeds only its 2 queries"


def test_the_unit_memo_is_keyed_on_the_text_and_the_benchmark(fakes, tmp_path, monkeypatch):
    ranker = _fit(tmp_path)
    c = _conv(404)
    d = copy.deepcopy(c)
    d.system = d.system.replace("Fact", "Claim")
    seen = []
    monkeypatch.setattr(en, "embed", lambda texts, *a, **k: seen.append(list(texts)) or _fake_embed(texts))
    ranker.prepare(c)
    ranker.prepare(d)
    assert d.conv_id == c.conv_id and len(seen) == 2, "same id, different text: embedded again"
    e = copy.deepcopy(c)
    e.benchmark = "quac"
    ranker.prepare(e)
    assert len(seen) == 3, "same id and text on another benchmark: embedded again"


def test_the_unit_memo_is_bounded(fakes, tmp_path):
    from kvroute.predict.xenc_ranker import MAX_MEMO_CONVS

    ranker = _fit(tmp_path, n=20)
    for i in range(MAX_MEMO_CONVS + 1):
        ranker.prepare(_conv(600 + i))
    assert MAX_MEMO_CONVS == 16 and len(ranker._unit_vecs) == 16


def test_a_finetune_is_reused_only_with_the_same_settings(fakes, tmp_path, monkeypatch):
    calls = []
    real = en.finetune
    monkeypatch.setattr(en, "finetune", lambda *a, **k: calls.append(1) or real(*a, **k))
    _fit(tmp_path, n=20)
    _fit(tmp_path, n=20)
    assert len(calls) == 1, "same settings: the folder is reused"
    from kvroute.predict.xenc_ranker import fit

    with pytest.raises(RuntimeError, match="xft"):
        fit({"coqa": [_conv(i) for i in range(20)]}, tmp_path / "xenc", limit_a=None, limit_b=None, epochs=3)
    assert len(calls) == 1


def test_a_finetune_folder_without_settings_is_refused(fakes, tmp_path):
    ft = tmp_path / "xenc" / "coqa" / "xft"
    ft.mkdir(parents=True)
    (ft / "config.json").write_text("{}")
    with pytest.raises(RuntimeError, match="delete"):
        _fit(tmp_path, n=20)


def test_a_model_dir_outside_the_pickle_folder_is_refused(fakes, tmp_path):
    ranker = _fit(tmp_path, n=20)
    with pytest.raises(ValueError, match="under the pickle"):
        ranker.save(tmp_path / "elsewhere" / "xenc_ranker.pkl")


def test_a_benchmark_with_no_rows_is_named(fakes, tmp_path):
    from kvroute.predict.xenc_ranker import fit

    with pytest.raises(ValueError, match="coqa"):
        fit({"coqa": []}, tmp_path / "xenc", limit_a=None, limit_b=None)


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


# ------------------------------------------- the dense encoder ships in the archive; warm() at startup


def test_fit_saves_the_dense_encoder_under_the_out_dir_and_uses_it(fakes, tmp_path, monkeypatch):
    import kvroute.predict.xenc_ranker as xr

    saved, used = [], []
    monkeypatch.setattr(xr, "_save_dense", lambda n, d: saved.append(n) or _fake_save_dense(n, d))
    monkeypatch.setattr(en, "embed", lambda texts, m=en.DENSE, *a, **k: used.append(m) or _fake_embed(texts))
    ranker = _fit(tmp_path, n=20)
    dense = tmp_path / "xenc" / "dense"
    assert saved == [en.DENSE] and (dense / "config.json").exists()
    assert Path(ranker.dense) == dense and used and set(used) == {str(dense)}
    _fit(tmp_path, n=20)
    assert saved == [en.DENSE], "already saved (it has a config.json): not saved again"


def test_save_load_relocates_the_dense_dir_and_features_embed_with_it(fakes, tmp_path, monkeypatch):
    from kvroute.predict.xenc_ranker import XencRanker

    ranker = _fit(tmp_path, n=20)
    ranker.save(tmp_path / "xenc" / "xenc_ranker.pkl")
    moved = tmp_path / "moved"
    (tmp_path / "xenc").rename(moved)
    back = XencRanker.load(moved / "xenc_ranker.pkl")
    assert Path(back.dense) == moved / "dense"
    used = []
    monkeypatch.setattr(en, "embed", lambda texts, m=en.DENSE, *a, **k: used.append(m) or _fake_embed(texts))
    back.features(_conv(405), 2, "fact 3")
    assert used and set(used) == {back.dense}


def test_load_refuses_a_missing_dense_dir(fakes, tmp_path):
    import shutil

    from kvroute.predict.xenc_ranker import XencRanker

    ranker = _fit(tmp_path, n=20)
    ranker.save(tmp_path / "xenc" / "xenc_ranker.pkl")
    shutil.rmtree(tmp_path / "xenc" / "dense")
    with pytest.raises(FileNotFoundError, match="dense"):
        XencRanker.load(tmp_path / "xenc" / "xenc_ranker.pkl")


def test_a_dense_dir_outside_the_pickle_folder_is_refused(fakes, tmp_path):
    ranker = _fit(tmp_path, n=20)
    ranker.xft_dirs = {}
    ranker.dense = str(tmp_path / "elsewhere" / "dense")
    with pytest.raises(ValueError, match="under the pickle"):
        ranker.save(tmp_path / "xenc" / "xenc_ranker.pkl")


class _Tok:
    def __call__(self, *a, **k):
        return {}


@pytest.fixture
def counted_loaders(fakes, monkeypatch):
    """Real load_encoder / load_cross (cached), over a counted fake `_from_pretrained`; embed and
    cross_scores go through the loaders as the real ones do."""
    loads = []
    monkeypatch.setattr(
        en, "_from_pretrained", lambda kind, name: loads.append((kind, name)) or (_Tok(), None)
    )
    monkeypatch.setattr(en, "device", lambda: "cpu")

    def embed(texts, model_name=en.DENSE, *a, **k):
        en.load_encoder(model_name)
        return _fake_embed(texts)

    def cross(model, left, right, *a, **k):
        en.load_cross(model)
        return _fake_cross(model, left, right)

    monkeypatch.setattr(en, "embed", embed)
    monkeypatch.setattr(en, "cross_scores", cross)
    en.load_encoder.cache_clear()
    en.load_cross.cache_clear()
    yield loads
    en.load_encoder.cache_clear()
    en.load_cross.cache_clear()


def test_warm_loads_every_model_once_and_rank_loads_nothing(counted_loaders, tmp_path):
    ranker = _fit(tmp_path, n=20)
    counted_loaders.clear()
    en.load_encoder.cache_clear()
    en.load_cross.cache_clear()
    ranker.warm()
    assert sorted(counted_loaders) == sorted(
        [("encoder", ranker.dense), *(("cross", d) for d in ranker.xft_dirs.values())]
    )
    n = len(counted_loaders)
    c = _conv(406)
    ranker.prepare(c)
    ranker.rank(c, 2, "fact 3")
    assert len(counted_loaders) == n, "after warm(), a timed rank loads no model"


def test_warm_raises_when_a_model_cannot_load(fakes, tmp_path, monkeypatch):
    ranker = _fit(tmp_path, n=20)

    def broken(name):
        raise OSError(f"{name} is not a model folder")

    monkeypatch.setattr(en, "load_encoder", broken)
    with pytest.raises(OSError, match="not a model folder"):
        ranker.warm()
