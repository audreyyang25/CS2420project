"""CoQA and QuAC: conversational QA grounded in a shared passage.

These two are in the suite for two reasons. They are what KV-Lingo (arXiv 2609.32610 section 4.7)
runs its multi-turn switching experiment on, so our numbers are directly comparable. And they are
the only benchmarks here where **every turn depends on the history** -- the passage and all
earlier Q&A sit in the prefix -- while **difficulty varies turn to turn**. That combination is
what a routing experiment needs: if turns were independent of the history, every handoff would be
free and the router would trivially learn "always cheapest".

The passage goes in `system`, so it is part of the prefix from turn 0 and every condition's cache
carries it.

Scoring is SQuAD-style token F1 against the reference answer(s) -- programmatic, continuous in
[0, 1], no LLM judge. Continuity matters: on a binary benchmark `score_drop` takes three values
and exhibit T1's Spearman has almost nothing to rank.

Both adapters read **parquet from disk** (staged by stage_models.sh) rather than going through
`datasets`, because compute nodes run with HF_DATASETS_OFFLINE=1.

Splits: the adapter loads the dataset's own `train` portion and nothing else. Our 60/20/20
train/dev/test is carved from it by `bench/splits.py`, which `load_benchmark` applies centrally.
Each dataset's own validation split is left untouched and remains available as an extra held-out
set.
"""

from __future__ import annotations

import hashlib
import logging
import re
import string
from collections import Counter
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from kvroute.bench.base import Benchmark, Conversation, register_adapter

log = logging.getLogger("kvroute.bench.convqa")
REPO = Path(__file__).resolve().parents[2]
BENCH_DIR = REPO / "kvroute" / "data" / "bench"

#: Token F1 scores the answer's *words* against the reference, so the instruction must ask for
#: answers in the reference's own form -- and the two benchmarks' forms differ:
#:   CoQA  free-form, usually a few words; unanswerable turns are the literal "unknown".
#:   QuAC  a VERBATIM span copied from the passage, often a whole sentence or two; unanswerable
#:         turns are the literal "CANNOTANSWER" (about a fifth of all turns).
#: One shared "shortest phrase" instruction scored QuAC cold at F1 0.03 (2026-11-14): short answers
#: share almost no words with sentence-long golds, and no model writes CANNOTANSWER unprompted.
#: The instruction is identical for every condition of a benchmark, so it cannot advantage one
#: handoff over another; it only decides whether F1 measures anything.
CANNOTANSWER = "CANNOTANSWER"
COQA_UNKNOWN = "unknown"
COQA_INSTRUCTION = (
    "Answer each question using only the passage below. Reply with the shortest span or phrase "
    "that answers the question -- no explanation, no full sentence. If the passage does not "
    f"answer the question, reply exactly: {COQA_UNKNOWN}"
)
QUAC_INSTRUCTION = (
    "Answer each question by copying, word for word, the part of the passage below that answers "
    "it -- usually one sentence, sometimes two. Do not paraphrase, summarise or add anything. If "
    f"the passage does not answer the question, reply exactly: {CANNOTANSWER}"
)


# ------------------------------------------------------------------------------- scoring (F1)

_ARTICLES = re.compile(r"\b(a|an|the)\b", re.UNICODE)
_PUNCT = str.maketrans("", "", string.punctuation)


def normalize_answer(s: str) -> str:
    """Lowercase, drop punctuation and articles, collapse whitespace (the SQuAD/CoQA recipe)."""
    s = s.lower().translate(_PUNCT)
    s = _ARTICLES.sub(" ", s)
    return " ".join(s.split())


def token_f1(pred: str, gold: str) -> float:
    p, g = normalize_answer(pred).split(), normalize_answer(gold).split()
    if not p or not g:
        # Both empty is a match; one empty is not. Matters for QuAC's CANNOTANSWER turns.
        return float(p == g)
    common = Counter(p) & Counter(g)
    same = sum(common.values())
    if same == 0:
        return 0.0
    precision, recall = same / len(p), same / len(g)
    return 2 * precision * recall / (precision + recall)


def best_f1(pred: str, golds: Iterable[str]) -> float:
    """Max F1 over the acceptable answers, as both official evaluations do."""
    golds = [g for g in golds if g is not None]
    return max((token_f1(pred, g) for g in golds), default=0.0)


def conv_qa_scorer(conv: Conversation, turn_idx: int, output: str) -> float | None:
    golds = conv.meta.get("golds") or []
    if turn_idx >= len(golds) or not golds[turn_idx]:
        return None  # no reference for this turn -> null score, never a zero
    return best_f1(output, golds[turn_idx])


# -------------------------------------------------------------------------------- parquet I/O


def _parquet_files(root: Path, source_split: str) -> list[Path]:
    files = sorted(p for p in root.rglob("*.parquet") if source_split in p.name.lower())
    if not files:  # some repos use dir-per-split
        files = sorted(p for p in root.rglob("*.parquet") if source_split in str(p).lower())
    return files


def _load_frame(name: str, source_split: str, root: Path | None, expected: set[str]):
    import pandas as pd

    root = Path(root) if root else BENCH_DIR / name
    if not root.exists():
        raise FileNotFoundError(
            f"{name}: {root} does not exist. Stage it first on a login node:\n"
            f"    bash stage_models.sh      (or: hf download <repo> --repo-type dataset "
            f"--local-dir {root})"
        )
    files = _parquet_files(root, source_split)
    if not files:
        raise FileNotFoundError(
            f"{name}: no {source_split!r} parquet under {root}. Found: "
            f"{sorted(p.name for p in root.rglob('*.parquet'))[:10] or 'nothing'}"
        )
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    missing = expected - set(df.columns)
    if missing:
        # Fail here, on a login node, in seconds -- not an hour into a GPU allocation.
        raise KeyError(
            f"{name}: expected columns {sorted(missing)} are absent. The repo has "
            f"{sorted(df.columns)}. The adapter needs updating for this revision."
        )
    return df


def _as_list(v: Any) -> list:
    if v is None:
        return []
    if isinstance(v, list):
        return v
    if hasattr(v, "tolist"):  # numpy array / pandas extension scalar
        return list(v.tolist())
    return list(v)


def _stable_id(prefix: str, *parts: str) -> str:
    """conv_id is the split key AND the resume key, so it must be identical on every machine and
    every run. Content hash, never row index: a re-download that reorders rows would otherwise
    silently reassign conversations between train and test."""
    h = hashlib.sha1("\x1f".join(parts).encode("utf-8")).hexdigest()[:12]
    return f"{prefix}_{h}"


def _strip_trailing_cannotanswer(context: str) -> str:
    """Drop QuAC's appended CANNOTANSWER token from the end of a passage (only from the end)."""
    text = context.rstrip()
    if text.endswith(CANNOTANSWER):
        text = text[: -len(CANNOTANSWER)].rstrip()
    return text


def _evidence_in_system(instruction: str, passage: str, evidence) -> list[list[list[int]]] | None:
    """Per-turn evidence spans, given as [c0, c1) into `passage`, moved into the system message
    (`_conversation`'s "{instruction}\n\nPassage:\n{passage}"). Spans outside the passage are
    dropped, so a turn with none gets []. None when the adapter has no evidence."""
    if evidence is None:
        return None
    off = len(f"{instruction}\n\nPassage:\n")
    return [[[off + c0, off + c1] for c0, c1 in spans if 0 <= c0 < c1 <= len(passage)] for spans in evidence]


def _conversation(
    conv_id, benchmark, task_type, passage, questions, golds, instruction, meta=None, evidence=None
):
    """Shared assembly. `golds[t]` is the list of acceptable answers for turn t; `evidence[t]`, if
    given, the [c0, c1) spans of `passage` annotated as supporting it (see `meta["evidence"]`)."""
    primary = [(g[0] if g else None) for g in golds]
    ev = _evidence_in_system(instruction, passage, evidence)
    return Conversation(
        conv_id=conv_id,
        benchmark=benchmark,
        task_type=task_type,
        user_turns=list(questions),
        reference=primary,
        system=f"{instruction}\n\nPassage:\n{passage}",
        # `shared_prefix`: the part of the system message every conversation of this benchmark
        # shares. A serving system keeps it cached, so labels/ hands it to the target exactly
        # (`shared_prefix_resident`) and translates only what is conversation-specific.
        meta={
            **(meta or {}),
            "golds": [list(g) for g in golds],
            "n_turns": len(questions),
            "shared_prefix": instruction,
            # Human-annotated support for each turn's answer, as [c0, c1) spans of `system`:
            # labels/run.py's recompute_evidence / _decoy / _recent (EVIDENCE_SEGMENTS).
            **({"evidence": ev} if ev is not None else {}),
        },
    )


# ------------------------------------------------------------------------------------- CoQA


@register_adapter("coqa")
def coqa_adapter(
    split: str | None = None,
    limit: int | None = None,
    source_split: str = "train",
    root: str | Path | None = None,
    min_turns: int = 2,
    **_,
) -> Benchmark:
    """CoQA (stanfordnlp/coqa). Columns: source, story, questions, answers{input_text,...}.

    `split` is OUR train/dev/test and is applied centrally by `load_benchmark`; the adapter
    ignores it and always reads the dataset's `source_split`.

    `task_type` is CoQA's own `source` field (wikipedia / cnn / gutenberg / race / mctest), which
    gives the splitter five real strata instead of one.
    """
    df = _load_frame("coqa", source_split, root, {"source", "story", "questions", "answers"})
    convs: list[Conversation] = []
    seen: set[str] = set()
    n_dupes = 0
    for row in df.itertuples(index=False):
        questions = [str(q) for q in _as_list(row.questions)]
        ans = row.answers
        texts = _as_list(ans.get("input_text") if isinstance(ans, dict) else ans)
        # answer_start / answer_end: the rationale, the span of the story the annotator marked as
        # supporting the answer (-1 for "unknown").
        starts = _as_list(ans.get("answer_start")) if isinstance(ans, dict) else []
        ends = _as_list(ans.get("answer_end")) if isinstance(ans, dict) else []
        n = min(len(questions), len(texts))
        if n < min_turns:
            continue
        questions, texts = questions[:n], [str(t) for t in texts[:n]]
        # CoQA has no id column, so the id is a content hash -- of the WHOLE conversation. Story +
        # first question is not enough: some stories carry two conversations that open with the
        # same question, and those collided (8 ids in train_sft), one of them across dev and test.
        conv_id = _stable_id("coqa", str(row.story), *questions, *texts)
        if conv_id in seen:  # an exact duplicate row: same story, questions and answers
            n_dupes += 1
            continue
        seen.add(conv_id)
        convs.append(
            _conversation(
                conv_id=conv_id,
                benchmark="coqa",
                task_type=f"coqa_{row.source}",
                passage=str(row.story),
                questions=questions,
                golds=[[t] for t in texts],
                instruction=COQA_INSTRUCTION,
                meta={"source": str(row.source)},
                evidence=[
                    [[int(starts[i]), int(ends[i])]] if i < len(starts) and i < len(ends) else []
                    for i in range(n)
                ],
            )
        )
        if limit and len(convs) >= limit:
            break
    if n_dupes:
        log.info("[coqa] dropped %d exact duplicate conversations", n_dupes)
    return Benchmark("coqa", convs, conv_qa_scorer)


# ------------------------------------------------------------------------------------- QuAC


@register_adapter("quac")
def quac_adapter(
    split: str | None = None,
    limit: int | None = None,
    source_split: str = "train",
    root: str | Path | None = None,
    min_turns: int = 2,
    drop_unanswerable: bool = False,
    **_,
) -> Benchmark:
    """QuAC (allenai/quac). One row per dialogue.

    Columns used: dialogue_id, context (the passage), questions, answers{texts,...}. `background`
    and `section_title` are prepended to the passage when present, since the original task gives
    the questioner that framing.

    QuAC marks unanswerable turns with the literal string CANNOTANSWER, which is a *correct*
    answer and is scored as one -- `drop_unanswerable=True` removes those turns instead, at the
    cost of changing the task.
    """
    df = _load_frame("quac", source_split, root, {"dialogue_id", "context", "questions", "answers"})
    has = set(df.columns)
    convs: list[Conversation] = []
    for row in df.itertuples(index=False):
        questions = [str(q) for q in _as_list(row.questions)]
        ans = row.answers
        raw = _as_list(ans.get("texts") if isinstance(ans, dict) else ans)
        # answers.texts is a list (per turn) of lists (per annotator).
        golds = [[str(x) for x in _as_list(t)] or [CANNOTANSWER] for t in raw]
        # The first annotator's span (the primary gold) is the turn's evidence; CANNOTANSWER has none.
        raw_starts = _as_list(ans.get("answer_starts")) if isinstance(ans, dict) else []
        spans = []
        for i, g in enumerate(golds):
            st = _as_list(raw_starts[i]) if i < len(raw_starts) else []
            ok = g[0] != CANNOTANSWER and st and int(st[0]) >= 0
            spans.append([[int(st[0]), int(st[0]) + len(g[0])]] if ok else [])
        n = min(len(questions), len(golds))
        questions, golds, spans = questions[:n], golds[:n], spans[:n]
        if drop_unanswerable:
            keep = [i for i in range(n) if golds[i] != [CANNOTANSWER]]
            questions = [questions[i] for i in keep]
            golds = [golds[i] for i in keep]
            spans = [spans[i] for i in keep]
        if len(questions) < min_turns:
            continue

        # QuAC appends the literal CANNOTANSWER to every passage, so span-extraction models can
        # point at it. A generative model told to "copy the part of the passage that answers it"
        # treats it as an always-available answer: cold said CANNOTANSWER on 8 of 12 turns where
        # the gold had 3 (2026-11-14). The instruction already names the token; the passage must not.
        passage = _strip_trailing_cannotanswer(str(row.context))
        head = [
            str(getattr(row, f))
            for f in ("wikipedia_page_title", "section_title", "background")
            if f in has and getattr(row, f, None)
        ]
        if head:
            shift = len("\n".join(head) + "\n\n")
            passage = "\n".join(head) + "\n\n" + passage
            spans = [[[c0 + shift, c1 + shift] for c0, c1 in sp] for sp in spans]
        # A few raw offsets do not point at their own text (~1%): find the text instead, or drop it.
        for i, sp in enumerate(spans):
            if sp and passage[sp[0][0] : sp[0][1]] != golds[i][0]:
                c0 = passage.find(golds[i][0])
                spans[i] = [[c0, c0 + len(golds[i][0])]] if c0 >= 0 else []
        n_cannot = sum(1 for g in golds if g == [CANNOTANSWER])
        convs.append(
            _conversation(
                conv_id=f"quac_{row.dialogue_id}",
                benchmark="quac",
                task_type="quac_mixed" if n_cannot else "quac_answerable",
                passage=passage,
                questions=questions,
                golds=golds,
                instruction=QUAC_INSTRUCTION,
                meta={"dialogue_id": str(row.dialogue_id), "n_cannotanswer": n_cannot},
                evidence=spans,
            )
        )
        if limit and len(convs) >= limit:
            break
    return Benchmark("quac", convs, conv_qa_scorer)
