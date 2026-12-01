"""labels.pointer: how much of an answer comes from a recomputed span."""

from __future__ import annotations

from kvroute.labels.pointer import copy_score, number_hit, summarise, word_share


def test_word_share_counts_answer_words_found_in_the_span():
    assert word_share("He moved to Paris.", "In 1970 he moved to Paris") == 1.0
    assert word_share("London", "he moved to Paris") == 0.0
    assert word_share("Paris Paris", "Paris") == 0.5, "a multiset: one Paris in the span covers one"
    assert word_share("", "anything") is None


def test_number_hit_finds_the_answer_among_the_spans_numbers_in_either_percent_form():
    assert number_hit("Answer: 206588", "net cash | $ 206588 | $ 181001") == 1.0
    assert number_hit("Answer: 14.1%", "the margin was 0.141 of sales") == 1.0
    assert number_hit("Answer: 25487", "net cash | $ 25587") == 0.0, "an arithmetic slip is not a copy"
    assert number_hit("no number here", "12") is None
    assert copy_score("convfinqa", "Answer: 7", "2009 | 7") == 1.0
    assert copy_score("coqa", "seven", "2009 | 7") == 0.0


def test_summarise_pairs_each_test_by_turn():
    rows = [
        {
            "benchmark": "quac",
            "conv_id": f"c{i}",
            "turn_idx": 1,
            "translated|decoy": 0.0,
            "cold|decoy": 0.0,
            "recompute_decoy|decoy": 0.5,
            "translated|evidence": 0.2,
            "cold|evidence": 0.4,
            "recompute_evidence|evidence": 0.6,
        }
        for i in range(4)
    ]
    _, tests = summarise(rows)
    by = {t["test"]: t for t in tests}
    assert by["recompute_decoy vs translated, on decoy text"]["diff"] == 0.5
    assert abs(by["recompute_evidence vs cold, on evidence text"]["diff"] - 0.2) < 1e-12
    assert by["recompute_evidence vs translated, on evidence text"]["n_conv"] == 4
