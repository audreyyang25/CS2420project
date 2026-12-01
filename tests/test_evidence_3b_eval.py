"""predict.evidence_3b_eval: rankers over the 3B's reading, on synthetic features (no torch)."""

from __future__ import annotations

import subprocess
import sys

import numpy as np
import pytest

from kvroute.bench.base import Conversation
from kvroute.predict.evidence import units

pytest.importorskip("sklearn")

H, NL, D = 4, 3, 16  # heads, attention layers, hidden size of the fake model


def _conv(i: int) -> Conversation:
    shared = "answer briefly"
    sents = [
        f"Fact {k} about topic {(k * 3 + i) % 11} happened in year {1900 + 7 * k + i}." for k in range(8)
    ]
    system = shared + "\n\nPassage:\n" + " ".join(sents)
    conv = Conversation(
        conv_id=f"c{i}",
        benchmark="coqa",
        task_type="chat",
        system=system,
        user_turns=["start?", "what next?", "and then?"],
        reference=["a", "b", "c"],
        meta={"shared_prefix": shared},
    )
    us = units(conv)
    rng = np.random.default_rng(i)
    ev = [int(rng.integers(len(us))) for _ in range(3)]
    conv.meta["evidence"] = [[list(us[k])] for k in ev]
    conv.meta["_ev"] = ev
    return conv


def _write(conv: Conversation, path, signal: bool = True) -> None:
    """Fake features: head 2 of layer 1 attends to the evidence unit; the question's hidden state
    points the way of the evidence unit's."""
    rng = np.random.default_rng(int(conv.conv_id[1:]))
    U, T = len(units(conv)), conv.n_turns
    attn = rng.uniform(0.0, 0.02, size=(T, U, NL, H))
    hu = rng.normal(size=(U, 2, D))
    hq = rng.normal(size=(T, 2, D))
    for t, u in enumerate(conv.meta["_ev"]):
        if signal:
            attn[t, u, 1, 2] = 0.5
            hq[t] = hu[u] + 0.1 * rng.normal(size=(2, D))
    np.savez(
        path,
        conv_id=np.str_(conv.conv_id),
        attn=attn.astype(np.float16),
        h_unit=hu.astype(np.float16),
        h_q=hq.astype(np.float16),
        unit_tokens=np.full(U, 10, np.int32),
        units=np.asarray(units(conv), np.int64),
        n_tokens=np.int64(500),
        layers=np.asarray([14, 21]),
    )


def _turns(tmp_path, ids, split):
    from kvroute.predict.evidence_3b_eval import load_turns

    d = tmp_path / split
    d.mkdir()
    convs = {f"c{i}": _conv(i) for i in ids}
    for c in convs.values():
        _write(c, d / f"{c.conv_id}.npz")
    return load_turns(convs, d)


def test_turns_hold_labels_from_the_annotation_and_skip_turn_zero(tmp_path):
    tr = _turns(tmp_path, range(3), "train")
    assert {t.t for t in tr} == {1, 2}
    for x in tr:
        assert x.y.sum() >= 1 and x.y[x.conv.meta["_ev"][x.t]] == 1


def test_units_that_drifted_from_the_extraction_are_refused(tmp_path):
    from kvroute.predict.evidence_3b_eval import load_turns

    c = _conv(0)
    _write(c, tmp_path / "c0.npz")
    c.system = c.system.replace("Fact 3", "Fact three. And more")
    with pytest.raises(ValueError, match="re-extract"):
        load_turns({"c0": c}, tmp_path)


def test_attention_and_hidden_state_rankers_find_the_planted_evidence(tmp_path):
    from kvroute.predict.evidence_3b_eval import score_benchmark, summarise

    tr, dv = _turns(tmp_path, range(40), "train"), _turns(tmp_path, range(100, 115), "dev")
    rows, info = score_benchmark("coqa", tr, dv, seed=0, pca_dim=8)
    s = {x["ranker"]: x for x in summarise(rows)}
    assert s["b"]["top1"] > 0.9 and s["c"]["top1"] > 0.6
    assert s["a_mass"]["top1"] > s["bm25"]["top1"]
    assert info["b_top_heads"][0][:2] == (1, 2), "the planted head is the strongest"


def test_stacked_scores_on_train_are_out_of_fold():
    from sklearn.metrics import roc_auc_score

    from kvroute.predict.evidence_3b_eval import fit_lr

    rng = np.random.default_rng(0)
    groups = np.repeat(np.arange(50), 10)
    y = np.repeat(rng.integers(0, 2, 50), 10)
    X = np.eye(50)[groups] + 0.01 * rng.normal(size=(500, 50))  # memorises a group, generalises nothing
    model, oof, _ = fit_lr(X, y, groups)
    assert roc_auc_score(y, model.predict_proba(X)[:, 1]) > 0.95
    assert roc_auc_score(y, oof) < 0.75, "an out-of-fold score cannot have seen its own group"


def test_imports_without_torch():
    code = "import sys; sys.modules['torch'] = None; import kvroute.predict.evidence_3b_eval"
    subprocess.run([sys.executable, "-c", code], check=True)
