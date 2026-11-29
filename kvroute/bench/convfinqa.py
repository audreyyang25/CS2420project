"""ConvFinQA: conversational numerical reasoning over a financial report (Chen et al., EMNLP 2022).

Added 2026-11-28 because CoQA and QuAC carry no capability gap for the primary pair: the 3B scored
at or above the 8B on both, so no routing policy could beat `always_small`. ConvFinQA is where model
scale shows most among conversational QA sets -- +18.6 points from Llama 3 8B to 70B Instruct, against
+1.7 on CoQA and +3.4 on QuAC (ChatQA, arXiv 2401.10225, Table 2). That figure is 8B -> 70B, not
3B -> 8B; the gap on our pair is measured, not assumed (`labels_pilot_convfinqa*`, `labels/gap.py`).

Shape: the same as CoQA. One shared document per conversation (the report's text and one table,
~680 words), fixed user questions, and a gold answer per turn, so the document goes in `system`
exactly as the passage does in `convqa.py`. Each conversation decomposes one or two FinQA questions
into steps, and later questions refer back to earlier answers ("what is the difference?", "what
percentage change does this represent?"), so turns depend on the history. Two things make it a
routing benchmark rather than only a harder one:

  * **Turn kinds.** Each turn's gold program is either a bare number from the report (a lookup,
    35% of turns) or arithmetic over earlier results (65%). Lookups should be easy for both models,
    arithmetic is where the larger one should win, and the question's wording usually says which it
    is -- a per-turn gap the router can see before committing. `meta["turn_kinds"]` holds the label.
    It is derived from the GOLD program: for analysis only, never a predictor feature.
  * **Hybrid conversations** (928 of 3,037 in train) switch to a second FinQA question part way
    through (`meta["qa_split"]`), so some turns depend on the history much less than others.

Scoring is binary (`ConvFinQAScorer`): 1.0 when the reply's final number matches the gold. The
official metric is execution accuracy on a generated program; ours scores free text, so it parses
the reply instead, with two allowances, both because the dataset is ambiguous rather than lenient:

  * a percentage and its fraction are the same answer. Golds for "what percentage ..." questions
    are stored as fractions (0.14136), and a model asked for a percentage writes 14.1%; and
  * rounding. A reply matches when it is the gold rounded to the decimals the reply itself shows,
    given at least two significant figures ("14%" for 14.136%, but not "0" for 0.4), or the gold
    to its own stored 5 decimals. There is deliberately NO relative tolerance: it credits
    arithmetic slips on large numbers (see `numbers_match`), which are what the pilot measures.

Binary scores make `score_drop` three-valued, as on any accuracy benchmark; `delta_nll_gold` is the
continuous signal. The scorer never credits a sign error: decreases are asked for as negatives.

Two prompt styles (`prompt_style`), set per config with `bench_kwargs`, never per record:
  reasoning   (default) a few lines of working, then a final line "Answer: <number>".
  direct      the number only.
The style changes only the instruction and the reference's form (`reference[t]`, which
`nll_gold` scores) -- never the conversations, their ids or the gold answers -- so splits and
predictor text features are the same under both. Records made under the two styles are different
experiments and must not share a file; the configs keep them apart.

Data: the original release (github.com/czyssrs/ConvFinQA, data.zip, MIT-licensed repository; no
separate data licence is stated), staged by `stage_models.sh` to `kvroute/data/bench/convfinqa/`.
The adapter reads `train.json` (3,037 conversations) and nothing else; our 60/20/20 split is carved
from it, as for CoQA/QuAC, and the release's `dev.json` stays untouched as an extra held-out set.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from pathlib import Path

from kvroute.bench.base import Benchmark, Conversation, register_adapter

log = logging.getLogger("kvroute.bench.convfinqa")
REPO = Path(__file__).resolve().parents[2]
BENCH_DIR = REPO / "kvroute" / "data" / "bench" / "convfinqa"

_FORMAT_RULES = (
    "Write the number the way the report states it: no currency signs, units or thousands "
    "separators, and do not convert units. Give decreases as negative numbers. For a percentage, "
    "give the percent value with a % sign."
)
INSTRUCTIONS = {
    "reasoning": (
        "Answer each question using only the financial report below, which has text and a table. "
        "Work it out in a few short lines, then end your reply with a final line of the form "
        f'"Answer: <number>". {_FORMAT_RULES} For example: "Answer: 14.1%". For a yes/no question, '
        'end with "Answer: yes" or "Answer: no".'
    ),
    "direct": (
        "Answer each question using only the financial report below, which has text and a table. "
        f"Reply with the number only, with no explanation. {_FORMAT_RULES} For example: 14.1%. "
        "For a yes/no question, reply yes or no."
    ),
}
PROMPT_STYLES = tuple(INSTRUCTIONS)


# ------------------------------------------------------------------------------- the document


def _join_text(lines: list[str]) -> str:
    """FinQA stores text as a list of sentences; some entries are a lone '.' from the PDF parse."""
    return " ".join(s.strip() for s in lines if s.strip() and s.strip() != ".")


def render_document(entry: dict) -> str:
    """Pre-text, the table (one row per line, cells separated by ' | '), post-text: report order."""
    table = "\n".join(" | ".join(str(c).strip() for c in row) for row in entry.get("table") or [])
    parts = [
        _join_text(entry.get("pre_text") or []),
        f"Table:\n{table}" if table else "",
        _join_text(entry.get("post_text") or []),
    ]
    return "\n\n".join(p for p in parts if p)


def turn_kind(program: str) -> str:
    """'lookup' when the gold program is a bare number from the report, else 'arithmetic'."""
    return "arithmetic" if "(" in program else "lookup"


def _last_op(program: str) -> str | None:
    ops = re.findall(r"([a-z_]+)\(", program)
    return ops[-1] if ops else None


def asks_for_percent(question: str) -> bool:
    q = question.lower()
    return "percent" in q or "%" in q


def _fmt(x: float) -> str:
    s = f"{round(x, 5):.5f}".rstrip("0").rstrip(".")
    return "0" if s in ("-0", "") else s


def gold_text(gold: float | str, question: str, program: str) -> str:
    """The gold answer written the way the instruction asks for it: a percentage question whose
    program ends in a division gets its fraction shown as a percent."""
    if isinstance(gold, str):
        return gold.strip().lower()
    if asks_for_percent(question) and _last_op(program) == "divide":
        return f"{_fmt(gold * 100)}%"
    return _fmt(gold)


# ------------------------------------------------------------------------------------ scoring

# The escapes below are a full-width colon, and the minus sign and en dash a model may write
# for a negative number. Escapes, not the characters themselves, so they cannot be misread.
_ANSWER = re.compile(r"answer\s*[:\uff1a]", re.IGNORECASE)
_NUM = re.compile(
    r"(?P<neg>[-\u2212\u2013]\s*)?\$?\s*"
    r"(?P<num>\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?|\.\d+)"
    r"\s*(?P<pct>%|percent\b)?",
    re.IGNORECASE,
)
_YES_NO = re.compile(r"\b(yes|no)\b", re.IGNORECASE)


@dataclass(frozen=True)
class ParsedNumber:
    value: float
    decimals: int  # digits after the decimal point, as written
    sig: int  # significant figures, as written
    percent: bool


def _answer_region(output: str) -> tuple[str, bool]:
    """The text after the last 'Answer:', or the whole reply when there is none."""
    marks = list(_ANSWER.finditer(output))
    return (output[marks[-1].end() :], True) if marks else (output, False)


def parse_number(output: str) -> ParsedNumber | None:
    """The reply's answer: the first number after the last 'Answer:', or else its last number."""
    region, marked = _answer_region(output)
    hits = list(_NUM.finditer(region))
    if not hits:
        return None
    m = hits[0] if marked else hits[-1]
    digits = m["num"].replace(",", "")
    value = float(digits) * (-1.0 if m["neg"] else 1.0)
    decimals = len(digits.split(".", 1)[1]) if "." in digits else 0
    sig = len(digits.replace(".", "").lstrip("0"))
    return ParsedNumber(value, decimals, sig, percent=bool(m["pct"]))


def parse_yes_no(output: str) -> str | None:
    region, marked = _answer_region(output)
    hits = _YES_NO.findall(region)
    if not hits:
        return None
    return (hits[0] if marked else hits[-1]).lower()


#: The release stores golds rounded to 5 decimals (0.14136), so a reply more precise than its gold
#: can differ from it by up to half a unit in the fifth decimal.
GOLD_ABS_TOL = 5e-6


def numbers_match(pred: ParsedNumber, gold: float, rescale: bool) -> bool:
    """The reply IS the gold, to the precision either side states. No relative tolerance.

    Two allowances only: the gold's own rounding (`GOLD_ABS_TOL`), and the reply's -- the gold
    rounded to the decimals the reply shows, given at least two significant figures ("14%" for
    14.136%; not "0" for 0.4). A relative tolerance credits arithmetic slips on large numbers: at
    1%, "25487" for 25587 (0.4% off) scored correct in the first pod smoke run (2026-11-28).

    `rescale` also reads the reply as a percent of a fraction gold (x/100) or a fraction of a
    percent gold (x*100); the reply's precision moves with it ("14.1%" is 0.141, three decimals).
    Rounding is credited only where that precision is still at or below the units place.
    """
    readings = [(1.0, 0)]
    if rescale:
        readings += [(0.01, 2), (100.0, -2)]
    for scale, shift in readings:
        diff = abs(pred.value * scale - gold)
        if diff <= GOLD_ABS_TOL + 1e-12:
            return True
        decimals = pred.decimals + shift
        if pred.sig >= 2 and decimals >= 0 and diff <= 0.5 * 10.0**-decimals + 1e-9:
            return True
    return False


class ConvFinQAScorer:
    """1.0 if the reply's answer matches the turn's gold, 0.0 if not, None when there is no gold."""

    def __call__(self, conv: Conversation, turn_idx: int, output: str) -> float | None:
        golds = conv.meta.get("golds") or []
        if turn_idx >= len(golds) or not golds[turn_idx]:
            return None
        gold = golds[turn_idx][0]
        if isinstance(gold, str):
            return float(parse_yes_no(output) == gold.strip().lower())
        pred = parse_number(output)
        if pred is None:
            return 0.0
        question = conv.user_turns[turn_idx]["content"]
        return float(numbers_match(pred, float(gold), rescale=pred.percent or asks_for_percent(question)))

    def found_answer(self, conv: Conversation, turn_idx: int, output: str) -> bool:
        """Whether the reply contains an answer of the gold's kind at all: a reply that parses to
        nothing is a format failure, which `labels/gap.py` reports apart from a wrong answer."""
        golds = conv.meta.get("golds") or []
        if turn_idx < len(golds) and golds[turn_idx] and isinstance(golds[turn_idx][0], str):
            return parse_yes_no(output) is not None
        return parse_number(output) is not None


convfinqa_scorer = ConvFinQAScorer()


# ------------------------------------------------------------------------------------ adapter


def _conv_id(source_id: str) -> str:
    """The release's own id, made path-safe: 'Single_JKHY/2009/page_28.pdf-3' becomes
    'convfinqa_Single_JKHY_2009_page_28.pdf-3'. Uniqueness is checked by load_benchmark."""
    return "convfinqa_" + re.sub(r"[^A-Za-z0-9._-]+", "_", source_id)


def build_conversation(entry: dict, prompt_style: str = "reasoning") -> Conversation:
    """One release entry -> one Conversation. Raises on an entry whose lists disagree in length."""
    if prompt_style not in INSTRUCTIONS:
        raise ValueError(f"prompt_style must be one of {PROMPT_STYLES}, not {prompt_style!r}")
    ann = entry["annotation"]
    questions = [str(q) for q in ann["dialogue_break"]]
    programs = [str(p) for p in ann["turn_program"]]
    answers = list(ann["exe_ans_list"])
    if not (len(questions) == len(programs) == len(answers)):
        raise ValueError(
            f"{entry['id']}: {len(questions)} questions, {len(programs)} programs, {len(answers)} answers"
        )
    instruction = INSTRUCTIONS[prompt_style]
    refs = [gold_text(a, q, p) for a, q, p in zip(answers, questions, programs, strict=True)]
    if prompt_style == "reasoning":
        refs = [f"Answer: {r}" for r in refs]
    hybrid = "qa_0" in entry
    return Conversation(
        conv_id=_conv_id(str(entry["id"])),
        benchmark="convfinqa",
        task_type="convfinqa_hybrid" if hybrid else "convfinqa_simple",
        user_turns=questions,
        reference=refs,
        system=f"{instruction}\n\nReport:\n{render_document(entry)}",
        meta={
            "source_id": str(entry["id"]),
            # golds[t] is a one-element list, as in convqa.py: a float, or 'yes' / 'no'
            "golds": [[a if isinstance(a, str) else float(a)] for a in answers],
            "programs": programs,  # gold, like golds: never a feature
            "turn_kinds": [turn_kind(p) for p in programs],  # from the gold program: analysis only
            "qa_split": [int(x) for x in ann.get("qa_split") or [0] * len(questions)],
            "n_turns": len(questions),
            "prompt_style": prompt_style,
            "shared_prefix": instruction,
        },
    )


@register_adapter("convfinqa")
def convfinqa_adapter(
    split: str | None = None,
    limit: int | None = None,
    source_split: str = "train",
    root: str | Path | None = None,
    min_turns: int = 2,
    prompt_style: str = "reasoning",
) -> Benchmark:
    """ConvFinQA from the release's `<source_split>.json` under `root`.

    `split` is OUR train/dev/test, applied centrally by `load_benchmark`. Deliberately no `**_`:
    options arrive from a config's `bench_kwargs`, and a misspelt key there must fail, not vanish.
    """
    root = Path(root) if root else BENCH_DIR
    hits = sorted(root.rglob(f"{source_split}.json"))
    if not hits:
        raise FileNotFoundError(
            f"convfinqa: no {source_split}.json under {root}. Stage it first:\n"
            f"    bash stage_models.sh      (or unzip ConvFinQA's data.zip into {root})"
        )
    entries = json.loads(hits[0].read_text(encoding="utf-8"))
    convs: list[Conversation] = []
    n_short = 0
    for entry in entries:
        if len(entry["annotation"]["dialogue_break"]) < min_turns:
            n_short += 1
            continue
        convs.append(build_conversation(entry, prompt_style))
        if limit and len(convs) >= limit:
            break
    if n_short:
        log.info("[convfinqa] dropped %d conversations shorter than %d turns", n_short, min_turns)
    return Benchmark("convfinqa", convs, convfinqa_scorer)
