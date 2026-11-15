"""Calibration texts are shuffled at the pinned seed, so any prefix keeps the file's mix.

The staged UltraChat file is written in blocks (natural chats, then concatenated long ones) and the
fit stops at `fit.max_tokens`; read in file order, the 3b -> 8b fit stopped inside the first block
and never saw a long text.
"""

from __future__ import annotations

import json

from kvroute.translate.fit import load_calib_texts


def _write(tmp_path, n_natural=300, n_long=100):
    p = tmp_path / "calib.jsonl"
    rows = [{"text": f"nat {i}", "kind": "natural"} for i in range(n_natural)]
    rows += [{"text": f"long {i}", "kind": "concatenated"} for i in range(n_long)]
    p.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    return str(p)


def test_unshuffled_prefix_is_one_block(tmp_path):
    texts = load_calib_texts(_write(tmp_path), n=100)
    assert all(t.startswith("nat") for t in texts)


def test_shuffled_prefix_keeps_the_mix(tmp_path):
    path = _write(tmp_path)
    head = load_calib_texts(path, n=None, seed=0)[:200]
    n_long = sum(t.startswith("long") for t in head)
    assert 30 <= n_long <= 70  # a quarter of the file is long; any prefix should be near 50/200


def test_shuffle_is_deterministic_and_n_applies_after(tmp_path):
    path = _write(tmp_path)
    a = load_calib_texts(path, n=50, seed=0)
    assert a == load_calib_texts(path, n=50, seed=0)
    assert a == load_calib_texts(path, n=None, seed=0)[:50]
    assert any(t.startswith("long") for t in a)
    assert a != load_calib_texts(path, n=50, seed=1)
