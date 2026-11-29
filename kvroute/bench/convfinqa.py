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

Scoring is binary per turn (`convfinqa_scorer`): the LAST number in the reply, within a rounding
tolerance of the gold, with a percentage accepted in either form (14.1% vs 0.141); yes / no for the
1% of turns that compare two values. A binary score makes `score_drop` coarse ({-1, 0, 1}), so KL
and `delta_nll_gold` carry the gradation here, as CLAUDE.md says for binary benchmarks.
"""

from __future__ import annotations

import json
import logging
import math
import re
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

#: |pred - gold| <= max(REL_TOL * |gold|, ABS_TOL). Relative, so it scales with the answer: rounding
#: passes (0.14 for 0.14136, 0.021 for 0.0211, 25587 for 25587.4) and a different answer does not
#: (0.025 for 0.0211, i.e. 2.5% for 2.1%; 0.1 for 0.14136). An absolute floor like 0.005 would have
#: accepted the first of those, since a quarter of the golds are ratios below 1. ABS_TOL only lets a
#: gold of exactly 0 be matched.
REL_TOL, ABS_TOL = 0.01, 1e-9

_NUMBER = re.compile(r"(?<![\w.])-?\$?\s?\(?-?\d[\d,]*(?:\.\d+)?\)?\s?%?|(?<![\w.])-?\.\d+\s?%?")


# ----------------------------------------------------------------------------------- scoring


def _format_gold(ans) -> str:
    """The gold answer as the target should write it: 206588.0 -> '206588', 0.14136 -> '0.14136'."""
    if isinstance(ans, str):
        return ans.strip().lower()
    x = float(ans)
    if x.is_integer() and abs(x) < 1e15:
        return str(int(x))
    return format(Decimal(repr(x)), "f")  # never scientific: '1e-05' -> '0.00001'


def parse_numbers(text: str) -> list[float]:
    """Every number in `text`, in order. '$1,234' -> 1234; '14.1%' -> 0.141; '(25)' -> -25."""
    out = []
    for m in _NUMBER.finditer(text or ""):
        tok = m.group(0)
        pct = tok.rstrip().endswith("%")
        neg = tok.lstrip().startswith("-") or ("(" in tok and ")" in tok)
        digits = re.sub(r"[^\d.]", "", tok)
        if not digits or digits == ".":
            continue
        try:
            v = float(digits)
        except ValueError:
            continue
        v = -v if neg else v
        out.append(v / 100.0 if pct else v)
    return out


def _close(v: float, gold: float) -> bool:
    return math.isfinite(v) and abs(v - gold) <= max(REL_TOL * abs(gold), ABS_TOL)


def answer_correct(output: str, gold) -> bool:
    """Whether a reply gives the gold answer. Numeric: the LAST number in the reply (a model that
    shows its working ends on its answer), matched within tolerance, also against gold x 100 and
    gold / 100 so a percentage counts in either form. yes / no: the reply's first word."""
    if isinstance(gold, str):
        words = re.findall(r"[a-z]+", (output or "").lower())
        return bool(words) and words[0] == gold.strip().lower()
    nums = parse_numbers(output)
    if not nums:
        return False
    v, g = nums[-1], float(gold)
    return _close(v, g) or _close(v, g * 100.0) or _close(v, g / 100.0)


def convfinqa_scorer(conv: Conversation, turn_idx: int, output: str) -> float | None:
    answers = conv.meta.get("answers") or []
    if turn_idx >= len(answers) or answers[turn_idx] is None:
        return None  # no reference: a null score, never a zero
    return 1.0 if answer_correct(output, answers[turn_idx]) else 0.0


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
    return Conversation(
        conv_id=f"convfinqa_{raw['id']}",
        benchmark="convfinqa",
        task_type=f"convfinqa_{kind}",
        user_turns=questions,
        reference=golds,
        system=f"{INSTRUCTION}\n\nReport:\n{render_report(raw['pre_text'], raw['table'], raw['post_text'])}",
        meta={
            "answers": [a.strip().lower() if isinstance(a, str) else float(a) for a in answers],
            "golds": [[g] for g in golds],
            "programs": list(ann.get("turn_program") or [])[:n],
            "n_turns": n,
            "source_split": source_split,
            "shared_prefix": INSTRUCTION,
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
