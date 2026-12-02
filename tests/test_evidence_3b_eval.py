"""predict.evidence_3b_eval: rankers over the 3B's reading, on synthetic features (no torch)."""

from __future__ import annotations

import json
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


def _write(conv: Conversation, path, signal: bool = True, prov=("sha1", False, "cfg1"), tokens=10) -> None:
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
        unit_tokens=np.full(U, tokens, np.int32),
        units=np.asarray(units(conv), np.int64),
        n_tokens=np.int64(500),
        layers=np.asarray([14, 21]),
        **(
            {}
            if prov is None
            else {
                "git_sha": np.str_(prov[0]),
                "git_dirty": np.bool_(prov[1]),
                "config_sha256": np.str_(prov[2]),
            }
        ),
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
    assert info["b_top_heads"][0][:2] == (1, 2), (
        "the planted head (attention layer 1, head 2) is the strongest"
    )
    assert len(info["b_bottom_heads"]) == 5
    for layer, _head, _coef in info["b_top_heads"] + info["b_bottom_heads"]:
        assert layer < NL, "every reported head is labelled by a decoder layer that exists in the fake data"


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


def _row(bench, lo, hi=None):
    return {
        "benchmark": bench,
        "ranker": "trees_3b",
        "gain_coverage_x1_lo": lo,
        "gain_coverage_x1_hi": hi,
        "gain_coverage_x1": 0.0,
    }


def _complete(**kw):
    return {b: {s: {"complete": True} for s in ("train", "dev")} for b in ("coqa", "convfinqa")} | kw


def test_gate_states_go_nogo_undecided_missing():
    from kvroute.predict.evidence_3b_eval import gate

    g = gate([_row("coqa", 0.02, 0.1), _row("convfinqa", -0.1, 0.0)])
    assert g["per_benchmark"] == {"coqa": "pass", "convfinqa": "fail"} and g["verdict"] == "GO"
    g = gate([_row("coqa", -0.05, 0.01), _row("convfinqa", -0.1, 0.0)])
    assert g["verdict"] == "NO-GO"
    g = gate([_row("coqa", None), _row("convfinqa", -0.1, 0.0)])
    assert g["per_benchmark"]["coqa"] == "undecided" and g["verdict"] == "INCOMPLETE"
    g = gate([_row("coqa", -0.05, 0.01)])
    assert g["per_benchmark"]["convfinqa"] == "missing" and g["verdict"] == "INCOMPLETE"
    assert gate([_row("coqa", 0.02, 0.1)])["verdict"] == "GO", "one pass decides even with ConvFinQA missing"


def test_incomplete_features_withhold_the_verdict_unless_allowed():
    from kvroute.predict.evidence_3b_eval import decide

    rows = [_row("coqa", 0.02, 0.1), _row("convfinqa", -0.1, 0.0)]
    bad = _complete(coqa={"train": {"complete": True}, "dev": {"complete": False}})
    d = decide(rows, bad)
    assert d["verdict"] == "INCOMPLETE" and d["incomplete_splits"] == ["coqa/dev"]
    d = decide(rows, bad, allow_incomplete=True)
    assert d["verdict"] == "GO" and d["incomplete_warning"] is True
    assert decide(rows, _complete())["verdict"] == "GO"
    assert decide(rows, {})["verdict"] == "INCOMPLETE", "no completeness record is not complete"


def test_completeness_counts_files_skips_missing_and_extras(tmp_path):
    from kvroute.predict.evidence_3b_eval import completeness, read_skipped, scan_dir

    convs = {f"c{i}": _conv(i) for i in range(6)}
    for i in (0, 1, 5):  # c5 is outside the expected set
        _write(convs[f"c{i}"], tmp_path / f"c{i}.npz")
    (tmp_path / "_skipped.json").write_text(json.dumps([["c2", "no units"]]))
    sc = scan_dir(convs, tmp_path)
    c = completeness({"c0", "c1", "c2", "c3"}, sc, read_skipped(tmp_path))
    assert (c["n_expected"], c["n_files"], c["n_skipped"], c["n_missing"], c["n_extra"]) == (4, 3, 1, 1, 1)
    assert c["missing_sample"] == ["c3"] and not c["complete"]
    _write(convs["c3"], tmp_path / "c3.npz")
    c = completeness({"c0", "c1", "c2", "c3"}, scan_dir(convs, tmp_path), read_skipped(tmp_path))
    assert c["complete"] and c["n_missing"] == 0


def test_provenance_flags_dirty_unknown_and_mixed_files(tmp_path):
    from kvroute.predict.evidence_3b_eval import provenance_report, scan_dir

    convs = {f"c{i}": _conv(i) for i in range(4)}
    _write(convs["c0"], tmp_path / "c0.npz")
    _write(convs["c1"], tmp_path / "c1.npz")
    clean = provenance_report([scan_dir(convs, tmp_path).provenance])
    assert clean["provenance_ok"] and len(clean["combos"]) == 1
    _write(convs["c2"], tmp_path / "c2.npz", prov=("sha1", True, "cfg1"))
    assert not provenance_report([scan_dir(convs, tmp_path).provenance])["provenance_ok"]
    (tmp_path / "c2.npz").unlink()
    _write(convs["c2"], tmp_path / "c2.npz", prov=("sha2", False, "cfg1"))
    assert not provenance_report([scan_dir(convs, tmp_path).provenance])["provenance_ok"]
    (tmp_path / "c2.npz").unlink()
    _write(convs["c2"], tmp_path / "c2.npz", prov=None)
    rep = provenance_report([scan_dir(convs, tmp_path).provenance])
    assert not rep["provenance_ok"] and any(c["git_sha"] == "unknown" for c in rep["combos"])


def test_collapsed_alignment_is_excluded_and_makes_the_split_incomplete(tmp_path):
    from kvroute.predict.evidence_3b_eval import completeness, scan_dir

    convs = {f"c{i}": _conv(i) for i in range(3)}
    _write(convs["c0"], tmp_path / "c0.npz")
    _write(convs["c1"], tmp_path / "c1.npz", tokens=1)  # crossed midnight: every unit one token
    _write(convs["c2"], tmp_path / "c2.npz", tokens=2)  # ~60 characters in 2 tokens: also implausible
    sc = scan_dir(convs, tmp_path)
    assert {c for c, _, _ in sc.suspect} == {"c1", "c2"}
    assert {x.conv_id for x in sc.turns} == {"c0"}
    c = completeness({"c0", "c1", "c2"}, sc, set())
    assert c["n_suspect"] == 2 and not c["complete"]


def test_trees_full_is_scored_beside_trees_and_gain_over_it_is_reported(tmp_path):
    from kvroute.predict.evidence_3b_eval import score_benchmark, summarise

    tr, dv = _turns(tmp_path, range(40), "train"), _turns(tmp_path, range(100, 112), "dev")
    full = [_conv(i) for i in range(60)]
    rows, _ = score_benchmark("coqa", tr, dv, seed=0, pca_dim=8, full_train=full)
    s = {x["ranker"]: x for x in summarise(rows)}
    assert "trees_full" in s and "gain_vs_full_coverage_x1_lo" in s["trees_3b"]
    rows, _ = score_benchmark("coqa", tr, dv, seed=0, pca_dim=8)
    assert "trees_full" not in {x["ranker"] for x in summarise(rows)}


def test_only_the_expected_sample_is_scored_and_extras_are_counted_not_scored(tmp_path):
    from kvroute.predict.evidence_3b_eval import completeness, read_skipped, scan_dir, scored_subset

    convs = {f"c{i}": _conv(i) for i in range(3)}
    for i in (0, 1, 2):  # c2 is a leftover pilot file: on disk, outside the expected sample
        _write(convs[f"c{i}"], tmp_path / f"c{i}.npz")
    expected = {"c0", "c1"}
    subset = scored_subset(convs, expected)
    assert set(subset) == expected
    sc = scan_dir(subset, tmp_path)
    assert {t.conv_id for t in sc.turns} == expected, "the extra conversation must not be scored"
    c = completeness(expected, sc, read_skipped(tmp_path))
    assert c["n_extra"] == 1 and c["n_missing"] == 0 and c["complete"]
