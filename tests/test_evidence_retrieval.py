"""predict.evidence: BM25 over a document's sentences and rows, from the question alone."""

from __future__ import annotations

from kvroute.bench.base import Conversation
from kvroute.predict.evidence import BM25, evaluate, predict, query, rank, units


def _conv():
    shared = "answer briefly"
    doc = (
        "Revenue rose sharply this year. Costs fell in every region.\n"
        "Table:\n2009 | 7\n2010 | 9\n"
        "The board met twice."
    )
    system = shared + "\n\nReport:\n" + doc
    ev = system.index("2010 | 9")
    return Conversation(
        conv_id="r1",
        benchmark="stub",
        task_type="chat",
        system=system,
        user_turns=["what rose?", "what was the value in 2010?"],
        reference=["revenue", "9"],
        meta={"shared_prefix": shared, "evidence": [[], [[ev, ev + len("2010 | 9")]]]},
    )


def test_units_are_the_documents_sentences_and_rows_without_headers():
    c = _conv()
    got = [c.system[a:b] for a, b in units(c)]
    assert got == [
        "Revenue rose sharply this year.",
        "Costs fell in every region.",
        "2009 | 7",
        "2010 | 9",
        "The board met twice.",
    ]
    assert "answer briefly" not in " ".join(got), "the shared instruction is not a unit"


def test_bm25_ranks_the_unit_sharing_rare_words_first():
    bm = BM25([["cat", "sat"], ["dog", "ran"], ["cat", "ran"]])
    s = bm.scores(["dog"])
    assert s[1] > 0 and s[0] == s[2] == 0


def test_rank_finds_the_row_the_question_names_and_predict_honours_the_budget():
    c = _conv()
    a, b = rank(c, 1)[0]
    assert c.system[a:b] == "2010 | 9"
    spans = predict(c, 1, budget=5)
    assert [c.system[x:y] for x, y in spans] == ["2010 | 9"], "one unit fills a 5-character budget"


def test_the_query_never_reads_this_turns_gold_answer():
    c = _conv()
    assert "9" not in query(c, 1), "turn 1's gold is '9'"
    assert "revenue" in query(c, 1, last_answer="revenue"), "the previous answer may be added"


def test_evaluate_scores_bm25_against_the_annotation():
    (row,) = evaluate([_conv()], with_answer=False)
    assert row["bm25_top1"] and row["bm25_coverage"] == 1.0
    assert row["oracle_coverage"] == 1.0
