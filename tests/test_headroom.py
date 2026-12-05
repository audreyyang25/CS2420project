"""labels.headroom: the per-turn oracle against the best fixed strategy."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from kvroute.labels.headroom import analyse, choose


def _r(kl, drop=0.0, dnll=0.0):
    return SimpleNamespace(kl_cold_vs_cond=kl, score_drop=drop, delta_nll_gold=dnll)


def test_choose_takes_the_lowest_and_breaks_noise_level_ties_toward_the_first():
    by = {"a": _r(0.10), "b": _r(0.05)}
    assert choose(by, ["a", "b"], "kl") == "b"
    by = {"a": _r(0.1000), "b": _r(0.0995)}
    assert choose(by, ["a", "b"], "kl") == "a", "0.0005 apart is under the bf16 noise floor"
    assert choose({"a": _r(None), "b": _r(0.1)}, ["a", "b"], "kl") is None


def test_no_headroom_when_one_strategy_wins_every_turn():
    turns = {("b", f"c{i}", 1, "s", "t"): {"a": _r(0.2, 0.1), "x": _r(0.1, 0.0)} for i in range(5)}
    (s,) = analyse(turns, ["a", "x"])
    assert s["fixed"] == "x" and s["wins"] == {"x": 1.0}
    assert s["headroom_kl"] == 0.0 and s["headroom_drop"] == 0.0


def test_headroom_when_strategies_win_on_different_turns():
    turns = {}
    for i in range(6):
        good, bad = _r(0.1, 0.0), _r(0.3, 0.5)
        turns[("b", f"c{i}", 1, "s", "t")] = {"a": good, "x": bad} if i % 2 else {"a": bad, "x": good}
    (s,) = analyse(turns, ["a", "x"])
    assert s["wins"] == {"a": 0.5, "x": 0.5}
    assert s["headroom_kl"] == pytest.approx(0.1), "fixed averages 0.2, the oracle gets 0.1"
    assert s["headroom_drop"] == pytest.approx(25.0), "drop is reported in points"
