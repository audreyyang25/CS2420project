"""ConvFinQA: conversational numerical reasoning over a financial report (Chen et al., EMNLP 2022).

Added 2026-11-28 as the harder benchmark for the 3B <-> 8B pair. On CoQA / QuAC the 3B and the 8B
scored about the same, so a router had no reason to switch; multi-step arithmetic over a table is
where a small model should fall behind. It keeps everything that made CoQA / QuAC usable:

  * every turn depends on the history -- "what about in 2008?", "what is the difference?", "what
    percentage change does this represent?" -- and difficulty rises within a conversation;
  * a shared document (the report's text and table) sits in the system message, so it is part of
    the prefix every handoff carries, exactly like CoQA's passage;
  * the user turns are fixed by the dataset, and every turn has a programmatic answer.

Source: the original release, github.com/czyssrs/ConvFinQA `data.zip` (MIT), staged by
stage_models.sh into kvroute/data/bench/convfinqa/raw/data/. The pool is its `train.json` +
`dev.json` (3,458 conversations); `test_private.json` has no answers and is not used. Our
60/20/20 train/dev/test is carved from that pool by `bench/splits.py`, as for CoQA / QuAC.

Scoring is binary per turn (`convfinqa_scorer`): the reply's answer -- the LAST number, or the first
after an "Answer:" marker -- must be the gold to the precision the reply states (rounding, two
significant figures or more), with a percentage and its fraction one answer where a percentage is
in play; yes / no for the 1% of turns that compare two values. NO relative tolerance: the first
version accepted anything within 1%, which credited arithmetic slips, and a 3B -> 8B gap measured
with it read about 3 points too high (2026-11-29, `answer_correct`). A binary score makes
`score_drop` coarse ({-1, 0, 1}), so KL and `delta_nll_gold` carry the gradation here, as CLAUDE.md
says for binary benchmarks. `meta["turn_kinds"]` tags each turn lookup or arithmetic from its gold
program, for analysis (labels/gap.py), never as a feature.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path

from kvroute.bench.base import Benchmark, Conversation, register_adapter

log = logging.getLogger("kvroute.bench.convfinqa")
REPO = Path(__file__).resolve().parents[2]
RAW_DIR = REPO / "kvroute" / "data" / "bench" / "convfinqa" / "raw" / "data"

#: The answers are numbers as the dataset's programs computed them: ratios and percentage changes
#: are DECIMALS (a 14.1% change is 0.14136), so the instruction asks for that form. The scorer
#: still accepts a percentage either way, because the instruction cannot make every model comply
#: and the form is not what this benchmark tests. Shared by every conversation, so a serving
#: system keeps it cached (`shared_prefix`).
INSTRUCTION = (
    "Answer each question using only the financial report below (its text and its table). Do the "
    "arithmetic yourself. Reply with only the final answer: a single number, with no words, units "
    "or working. Write ratios and percentages as decimals, for example 0.141 for 14.1%. If the "
    "question asks yes or no, reply exactly yes or no."
)

#: The release stores golds rounded to 5 decimals (0.14136), so a reply more precise than its gold
#: can differ from it by up to half a unit in the fifth decimal. There is deliberately NO relative
#: tolerance: at 1% it credits arithmetic slips on large numbers ("25487" for 25587 is 0.4% off),
#: which are what this benchmark measures (2026-11-29; see `answer_correct`).
GOLD_ABS_TOL = 5e-6

# A minus sign or en dash may stand for "-", and a full-width colon for ":". Built from code points
# so this file stays ASCII.
_MINUS = "-" + chr(0x2212) + chr(0x2013)
_ANSWER = re.compile(r"answer\s*[:" + chr(0xFF1A) + r"]", re.IGNORECASE)
_NUMBER = re.compile(
    r"(?<![\w.])"  # not part of a word ("page_28", "Q4") or of a longer number
    r"(?P<open>\(\s*)?"
    r"(?P<neg>[" + _MINUS + r"]\s*)?\$?\s*"
    r"(?P<num>\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?|\.\d+)"
    r"(?P<close>\s*\))?"
    r"\s*(?P<pct>%|percent\b)?",
    re.IGNORECASE,
)
_YES_NO = re.compile(r"\b(yes|no)\b", re.IGNORECASE)


# ----------------------------------------------------------------------------------- scoring


def _format_gold(ans) -> str:
    """The gold answer as the target should write it: 206588.0 -> '206588', 0.14136 -> '0.14136'."""
    if isinstance(ans, str):
        return ans.strip().lower()
    x = float(ans)
    if x.is_integer() and abs(x) < 1e15:
        return str(int(x))
    return format(Decimal(repr(x)), "f")  # never scientific: '1e-05' -> '0.00001'


@dataclass(frozen=True)
class ParsedNumber:
    """One number as the reply wrote it: its signed value (a percentage NOT divided by 100), and the
    precision it states, which is what rounding is judged against."""

    value: float
    decimals: int  # digits after the decimal point
    sig: int  # significant figures
    percent: bool


def _parsed(m: re.Match) -> ParsedNumber:
    digits = m["num"].replace(",", "")
    neg = bool(m["neg"]) or bool(m["open"] and m["close"])  # '-25', or the accounting '(25)'
    return ParsedNumber(
        value=-float(digits) if neg else float(digits),
        decimals=len(digits.split(".", 1)[1]) if "." in digits else 0,
        sig=len(digits.replace(".", "").lstrip("0")),
        percent=bool(m["pct"]),
    )


def parse_numbers(text: str) -> list[float]:
    """Every number in `text`, in order. '$1,234' -> 1234; '14.1%' -> 0.141; '(25)' -> -25."""
    out = []
    for m in _NUMBER.finditer(text or ""):
        p = _parsed(m)
        out.append(p.value / 100.0 if p.percent else p.value)
    return out


def _answer_region(output: str) -> tuple[str, bool]:
    """The text after the last 'Answer:', or the whole reply when there is none."""
    marks = list(_ANSWER.finditer(output or ""))
    return ((output or "")[marks[-1].end() :], True) if marks else (output or "", False)


def parse_answer(output: str) -> ParsedNumber | None:
    """The reply's answer: the first number after the last 'Answer:' if the reply has one, else its
    LAST number (a model that shows its working ends on its answer)."""
    region, marked = _answer_region(output)
    hits = list(_NUMBER.finditer(region))
    if not hits:
        return None
    return _parsed(hits[0] if marked else hits[-1])


def parse_yes_no(output: str) -> str | None:
    """'yes' / 'no': after an 'Answer:' marker its first one; else the reply's first word if it is
    one ('No, it did not.'), else its last one."""
    region, marked = _answer_region(output)
    hits = [h.lower() for h in _YES_NO.findall(region)]
    if not hits:
        return None
    if marked:
        return hits[0]
    words = re.findall(r"[a-z]+", region.lower())
    return words[0] if words and words[0] in ("yes", "no") else hits[-1]


def asks_for_percent(question: str) -> bool:
    q = (question or "").lower()
    return "percent" in q or "%" in q


def numbers_match(pred: ParsedNumber, gold: float, rescale: bool) -> bool:
    """The reply IS the gold, to the precision either side states. No relative tolerance.

    Two allowances only: the gold's own rounding (`GOLD_ABS_TOL`), and the reply's -- the gold
    rounded to the decimals the reply shows, given at least two significant figures ("0.14" for
    0.14136; not "0" for 0.4). `rescale` also reads the reply as a percent of a fraction gold (x/100)
    or as a fraction of a percent gold (x*100), its precision moving with it ("14.1%" is 0.141,
    three decimals). Rounding is credited only where that precision is still at or below the units.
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


def answer_correct(output: str, gold, question: str = "") -> bool:
    """Whether a reply gives the gold answer.

    Numeric: the reply's answer (`parse_answer`) must be the gold to the precision it states
    (`numbers_match`). A percentage and its fraction count as one answer only where a percentage
    is in play -- the reply writes a % sign, or the question asks for a percentage -- so 14.1 is
    0.141 for "what percentage change ...?", but 255.87 is never 25587. Until 2026-11-29 this
    accepted anything within 1% of the gold, x100 or /100, which credited arithmetic slips
    ("25487" for 25587) and shifted decimals, and inflated a 3B -> 8B gap measured with it.
    yes / no: `parse_yes_no`.
    """
    if isinstance(gold, str):
        return parse_yes_no(output) == gold.strip().lower()
    pred = parse_answer(output)
    if pred is None:
        return False
    return numbers_match(pred, float(gold), rescale=pred.percent or asks_for_percent(question))


class ConvFinQAScorer:
    """1.0 if the reply gives the turn's answer, 0.0 if not, None when the turn has no answer."""

    def __call__(self, conv: Conversation, turn_idx: int, output: str) -> float | None:
        answers = conv.meta.get("answers") or []
        if turn_idx >= len(answers) or answers[turn_idx] is None:
            return None  # no reference: a null score, never a zero
        question = conv.user_turns[turn_idx]["content"] if turn_idx < conv.n_turns else ""
        return 1.0 if answer_correct(output, answers[turn_idx], question) else 0.0

    def found_answer(self, conv: Conversation, turn_idx: int, output: str) -> bool:
        """Whether the reply holds an answer of the gold's kind at all. One that holds none is a
        format failure, which labels/gap.py reports apart from a wrong answer."""
        answers = conv.meta.get("answers") or []
        if turn_idx < len(answers) and isinstance(answers[turn_idx], str):
            return parse_yes_no(output) is not None
        return parse_answer(output) is not None


convfinqa_scorer = ConvFinQAScorer()


def turn_kind(program: str) -> str:
    """'lookup' when the gold program is a bare number from the report, else 'arithmetic'.
    From the GOLD program: for analysis only, never a predictor feature."""
    return "arithmetic" if "(" in str(program) else "lookup"


# ----------------------------------------------------------------------------------- loading


def render_report(pre_text: list[str], table: list[list[str]], post_text: list[str]) -> str:
    """The report as the model sees it: text before the table, the table one row per line with
    cells separated by ' | ', then the text after it."""
    rows = "\n".join(" | ".join(str(c).strip() for c in row) for row in table)
    return "\n".join(
        [
            " ".join(s.strip() for s in pre_text if s.strip()),
            "",
            "Table:",
            rows,
            "",
            " ".join(s.strip() for s in post_text if s.strip()),
        ]
    ).strip()


def report_segments(
    pre_text: list[str], table: list[list[str]], post_text: list[str]
) -> dict[str, list[int]]:
    """Character spans [c0, c1) of the report's parts in `render_report`'s output: `pretext` (the
    text before the table), `table` ("Table:" and its rows) and `posttext`. A part that is empty in
    this report is left out. labels/run.py's `recompute_<part>` hands exactly that span back to the
    target to recompute (see `LabelRunner.segment_span`)."""
    report = render_report(pre_text, table, post_text)
    pre = " ".join(s.strip() for s in pre_text if s.strip())
    rows = "\n".join(" | ".join(str(c).strip() for c in row) for row in table)
    post = " ".join(s.strip() for s in post_text if s.strip())
    out: dict[str, list[int]] = {}
    if pre:
        out["pretext"] = [0, len(pre)]
    if rows.strip():
        block = f"Table:\n{rows}".strip()
        t0 = report.find(block, len(pre))
        if t0 >= 0:
            out["table"] = [t0, t0 + len(block)]
    if post:
        out["posttext"] = [len(report) - len(post), len(report)]
    return out


def evidence_char_spans(
    pre_text: list[str], table: list[list[str]], post_text: list[str], gold_inds: dict
) -> list[list[int]]:
    """FinQA's `gold_inds` as character spans [c0, c1) of `render_report`'s output. Keys are
    `text_<i>`, an index into pre_text + post_text, and `table_<i>`, a row of the table; each is
    found where `render_report` put it (sentences joined by spaces, empty ones skipped; one row per
    line). A key that does not resolve is left out."""
    report = render_report(pre_text, table, post_text)
    pre = [x.strip() for x in pre_text]
    post = [x.strip() for x in post_text]
    rows = [" | ".join(str(c).strip() for c in row) for row in table]

    def sentence_starts(sents, base):  # character start of each sentence in the joined text
        out, pos = {}, base
        for i, x in enumerate(sents):
            if x:
                out[i] = pos
                pos += len(x) + 1
        return out

    pre_at = sentence_starts(pre, 0)
    block = "Table:\n" + "\n".join(rows)
    t0 = report.find(block, len(" ".join(x for x in pre if x)))
    post_joined = " ".join(x for x in post if x)
    post_at = sentence_starts(post, len(report) - len(post_joined))
    spans = []
    for key in gold_inds or {}:
        kind, _, idx = str(key).partition("_")
        if not idx.isdigit():
            continue
        i = int(idx)
        if kind == "text" and i < len(pre) and i in pre_at:
            spans.append([pre_at[i], pre_at[i] + len(pre[i])])
        elif kind == "text" and 0 <= i - len(pre) < len(post) and i - len(pre) in post_at:
            j = i - len(pre)
            spans.append([post_at[j], post_at[j] + len(post[j])])
        elif kind == "table" and i < len(rows) and t0 >= 0:
            r0 = t0 + len("Table:\n") + sum(len(r) + 1 for r in rows[:i])
            spans.append([r0, r0 + len(rows[i])])
    return sorted(spans)


def _turn_evidence(raw: dict, n: int) -> list[list[list[int]]]:
    """Per turn, the gold_inds of the FinQA question the turn decomposes (`qa_split`: 0 or 1 for a
    Double conversation, always 0 for a Single one, whose question is under `qa`)."""
    split = list((raw.get("annotation") or {}).get("qa_split") or [0] * n)
    out = []
    for t in range(n):
        s = int(split[t]) if t < len(split) else 0
        qa = raw.get(f"qa_{s}") or (raw.get("qa") if s == 0 else None) or {}
        out.append(evidence_char_spans(raw["pre_text"], raw["table"], raw["post_text"], qa.get("gold_inds")))
    return out


def _conversation(raw: dict, source_split: str) -> Conversation | None:
    ann = raw.get("annotation") or {}
    questions = [str(q).strip() for q in ann.get("dialogue_break") or []]
    answers = list(ann.get("exe_ans_list") or [])
    n = min(len(questions), len(answers))
    if n == 0:
        return None
    questions, answers = questions[:n], answers[:n]
    kind = "double" if str(raw["id"]).startswith("Double") else "single"
    golds = [_format_gold(a) for a in answers]
    head = f"{INSTRUCTION}\n\nReport:\n"
    parts = report_segments(raw["pre_text"], raw["table"], raw["post_text"])
    return Conversation(
        conv_id=f"convfinqa_{raw['id']}",
        benchmark="convfinqa",
        task_type=f"convfinqa_{kind}",
        user_turns=questions,
        reference=golds,
        system=head + render_report(raw["pre_text"], raw["table"], raw["post_text"]),
        meta={
            # character spans in `system`, for recompute_pretext / _table / _posttext
            "segments": {k: [len(head) + c0, len(head) + c1] for k, (c0, c1) in parts.items()},
            "answers": [a.strip().lower() if isinstance(a, str) else float(a) for a in answers],
            "golds": [[g] for g in golds],
            "programs": list(ann.get("turn_program") or [])[:n],
            "turn_kinds": [turn_kind(p) for p in list(ann.get("turn_program") or [])[:n]],
            "n_turns": n,
            "source_split": source_split,
            "shared_prefix": INSTRUCTION,
            # The sentences and table rows FinQA annotated as supporting the question each turn
            # decomposes, as [c0, c1) spans of `system`, for recompute_evidence / _decoy / _recent.
            # Per source question, not per turn: every turn of one chain shares them.
            "evidence": [
                [[len(head) + c0, len(head) + c1] for c0, c1 in sp] for sp in _turn_evidence(raw, n)
            ],
        },
    )


@register_adapter("convfinqa")
def convfinqa_adapter(
    split: str | None = None,
    limit: int | None = None,
    root: str | Path | None = None,
    min_turns: int = 2,
    **_,
) -> Benchmark:
    """ConvFinQA from the staged original JSON (train.json then dev.json, file order).

    `split` is OUR train/dev/test and is applied centrally by `load_benchmark`. `task_type` is
    single (one question chain) or double (two related chains in one conversation; longer and
    harder), which gives the splitter two real strata.
    """
    root = Path(root) if root else RAW_DIR
    files = [root / "train.json", root / "dev.json"]
    if not all(f.exists() for f in files):
        raise FileNotFoundError(
            f"ConvFinQA is not staged under {root}: run stage_models.sh (it downloads the original "
            f"data.zip from github.com/czyssrs/ConvFinQA and extracts train.json and dev.json)"
        )
    convs: list[Conversation] = []
    for f in files:
        for raw in json.loads(f.read_text(encoding="utf-8")):
            c = _conversation(raw, f.stem)
            if c is None or c.n_turns < min_turns:
                continue
            convs.append(c)
            if limit and len(convs) >= limit:
                return Benchmark("convfinqa", convs, convfinqa_scorer)
    return Benchmark("convfinqa", convs, convfinqa_scorer)
