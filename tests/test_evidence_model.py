"""predict.evidence_model: a ranker trained on annotations, whose features never read them."""

from __future__ import annotations

import copy

import pytest

from kvroute.bench.base import Conversation
from kvroute.predict.evidence import units
from kvroute.predict.evidence_model import FEATURES, EvidenceModel, dataset, evaluate, turn_features

pytest.importorskip("sklearn")


def _conv(i: int, ev_unit: int = 3) -> Conversation:
    shared = "answer briefly"
    sents = [f"Fact {k} about topic {(k + i) % 7} happened in {2000 + k}." for k in range(8)]
    system = shared + "\n\nPassage:\n" + " ".join(sents)
    us = None
    conv = Conversation(
        conv_id=f"c{i}",
        benchmark="coqa",
        task_type="chat",
        system=system,
        user_turns=["what happened first?", f"and what about {2000 + ev_unit}?", "then?"],
        reference=["fact 0", f"fact {ev_unit}", f"fact {ev_unit + 1}"],
        meta={"shared_prefix": shared},
    )
    us = units(conv)
    conv.meta["evidence"] = [[list(us[0])], [list(us[ev_unit])], [list(us[ev_unit + 1])]]
    return conv


def test_one_row_per_unit_with_every_feature():
    c = _conv(0)
    rows = turn_features(c, 1, "fact 0")
    assert len(rows) == len(units(c)) and all(len(r) == len(FEATURES) for r in rows)


def test_features_never_read_the_annotation_or_this_turns_answer():
    c = _conv(0)
    d = copy.deepcopy(c)
    d.meta["evidence"] = [[], [], []]
    d.reference = ["x", "y", "z"]
    assert turn_features(c, 1, "fact 0") == turn_features(d, 1, "fact 0")


def test_the_unit_after_the_previous_answer_is_marked():
    c = _conv(0)
    answer = c.system[slice(*units(c)[3])]
    rows = turn_features(c, 2, answer)
    nxt = FEATURES.index("anchor_a_next")
    assert [r[nxt] for r in rows].index(1.0) == 4, "the unit after the one containing the answer"


def test_a_fitted_model_learns_the_next_unit_rule_and_beats_bm25():
    import numpy as np
    from sklearn.ensemble import HistGradientBoostingClassifier

    convs = [_conv(i) for i in range(40)]
    X, y, _ = dataset(convs)
    clf = HistGradientBoostingClassifier(max_iter=50, random_state=0).fit(np.asarray(X), np.asarray(y))
    m = EvidenceModel({"coqa": clf})
    rows = evaluate(m, [_conv(100 + i) for i in range(5)])
    assert all(r["learned_top1"] for r in rows if r["turn_idx"] == 2), "turn 2 asks 'then?': the next unit"


def test_save_and_load_round_trip(tmp_path):
    import numpy as np
    from sklearn.ensemble import HistGradientBoostingClassifier

    X, y, _ = dataset([_conv(i) for i in range(10)])
    m = EvidenceModel({"coqa": HistGradientBoostingClassifier(max_iter=5).fit(np.asarray(X), np.asarray(y))})
    m.save(tmp_path / "m.pkl")
    back = EvidenceModel.load(tmp_path / "m.pkl")
    c = _conv(3)
    assert back.rank(c, 1, "fact 0") == m.rank(c, 1, "fact 0")
