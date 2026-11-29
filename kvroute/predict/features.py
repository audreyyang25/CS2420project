"""Per-turn predictor inputs, every one computable BEFORE the router commits to a handoff.

A feature is built from a *routing view* of a TurnRecord -- the fields a router knows when the
turn arrives (`ROUTING_FIELDS`) -- plus, for the `text` group, the benchmark conversation itself
(the passage and the questions asked so far, never a gold answer). Outcome fields (`output`,
`task_score`, `kl_cold_vs_cond`, `nll_gold`, `score_drop`, `is_safe`, the condition's own timings)
never reach a feature function; `tests/test_predict.py` perturbs them and checks nothing moves.

Groups:

  cheap         history length, turn index, prompt length, benchmark and task type. No model
                forward, no text processing.
  text          the turn's question against the passage and the earlier questions: length,
                anaphora ("what did HE do"), follow-up markers, lexical overlap. A question that
                only makes sense through the history is the one a degraded history hurts.
  oracle_probe  the recorded `probe.*` (rel_l2_64, cos_64). NOT DEPLOYABLE: labels/run.py compares
                the translated cache with the target's own cache over the same positions, and the
                KV at the last 64 positions of a history depends on all of it -- so the reference
                costs a full cold prefill, exactly what a handoff exists to avoid. It is an upper
                bound on what a cache-geometry probe could add, reported as such and never used for
                the headline.
  tail_probe    the DEPLOYABLE probe (plan item B1, Exp 3b's tail probe): `features.tail_*`, from
                labels/run.py's `tail_probe`. The target prefills only the last P history tokens on
                top of the translated prefix and its KV there is compared with the translated KV,
                plus its NLL of those tokens. Costs a P-token prefill at switch time (recorded as
                `probe_cost_ms`, which is a cost and never an input). Absent from records made
                before 2026-11-28: NaN there, filled by the model's imputer.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterable, Mapping

#: The TurnRecord fields a router knows when the turn arrives. `features` is included because the
#: schema already requires it to be pre-commit; `probe` only feeds the oracle_probe group.
ROUTING_FIELDS = (
    "benchmark",
    "conv_id",
    "turn_idx",
    "task_type",
    "history_tokens",
    "rollout",
    "src_model",
    "tgt_model",
    "condition",
    "features",
    "probe",
)

GROUPS = ("cheap", "text", "oracle_probe", "tail_probe")
#: Groups whose inputs a router cannot have at decision time. A feature set using one is an upper
#: bound, and `train.py` refuses to name it as the headline model.
LEAKY_GROUPS = frozenset({"oracle_probe"})

_WORD = re.compile(r"[a-z0-9']+")
_ANAPHORA = frozenset(
    [
        "he",
        "she",
        "it",
        "they",
        "him",
        "her",
        "his",
        "hers",
        "its",
        "their",
        "theirs",
        "them",
        "this",
        "that",
        "these",
        "those",
        "there",
        "then",
        "one",
        "ones",
    ]
)
_FOLLOWUP_START = frozenset({"and", "so", "also", "then", "but"})
_STOP = frozenset(
    [
        "a",
        "an",
        "the",
        "of",
        "to",
        "in",
        "on",
        "at",
        "for",
        "by",
        "with",
        "from",
        "as",
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "being",
        "do",
        "does",
        "did",
        "what",
        "who",
        "whom",
        "whose",
        "which",
        "when",
        "where",
        "why",
        "how",
        "and",
        "or",
        "but",
        "if",
        "so",
        "not",
        "no",
        "yes",
        "any",
        "some",
        "all",
        "i",
        "you",
        "we",
        "me",
        "my",
        "your",
        "our",
        "us",
        "he",
        "she",
        "it",
        "they",
        "him",
        "her",
        "his",
        "its",
        "their",
        "them",
        "this",
        "that",
        "these",
        "those",
        "there",
        "then",
        "one",
        "ones",
        "else",
        "other",
        "about",
        "into",
        "than",
        "too",
        "very",
        "can",
        "could",
        "would",
        "should",
        "will",
        "shall",
        "have",
        "has",
        "had",
        "just",
        "also",
        "only",
    ]
)


def routing_view(rec) -> dict:
    """The pre-commit fields of a TurnRecord (object or dict). The only input feature code sees."""
    get = rec.get if isinstance(rec, Mapping) else (lambda k: getattr(rec, k))
    return {k: get(k) for k in ROUTING_FIELDS}


def _words(text: str | None) -> list[str]:
    return _WORD.findall((text or "").lower())


def cheap_features(view: Mapping) -> dict[str, float]:
    extra = view.get("features") or {}
    out = {
        "log_history_tokens": math.log1p(float(view["history_tokens"])),
        "turn_idx": float(view["turn_idx"]),
        "prompt_tokens": float(extra.get("prompt_tokens", math.nan)),
        f"bench={view['benchmark']}": 1.0,
        f"task={view['task_type']}": 1.0,
    }
    return out


def _passage(conv) -> str:
    """The conversation-specific part of the system message: the shared instruction removed."""
    system = conv.system or ""
    prefix = (conv.meta or {}).get("shared_prefix") or ""
    return system[len(prefix) :] if prefix and system.startswith(prefix) else system


def text_features(conv, turn_idx: int) -> dict[str, float]:
    """The question at `turn_idx` against the passage and the questions before it.

    Reads `conv.user_turns[: turn_idx + 1]` and the passage. Never `conv.reference` or
    `conv.meta['golds']`: those are the answers.
    """
    q = _words(conv.user_turns[turn_idx]["content"])
    content = [w for w in q if w not in _STOP]
    passage = set(_words(_passage(conv)))
    earlier = {w for m in conv.user_turns[:turn_idx] for w in _words(m["content"])}

    def frac(ws: Iterable[str], pool: set[str]) -> float:
        ws = list(ws)
        return sum(w in pool for w in ws) / len(ws) if ws else math.nan

    return {
        "q_words": float(len(q)),
        "q_content_words": float(len(content)),
        "q_anaphora": float(sum(w in _ANAPHORA for w in q)),
        "q_followup": float(bool(q) and (q[0] in _FOLLOWUP_START or "else" in q or "other" in q)),
        "q_passage_overlap": frac(content, passage),
        "q_earlier_overlap": frac(content, earlier),
        "q_unseen_words": float(sum(w not in passage and w not in earlier for w in content)),
        "passage_words": float(len(_words(_passage(conv)))),
    }


def oracle_probe_features(view: Mapping) -> dict[str, float]:
    """LEAKY -- see the module docstring. An upper bound, never a deployable input."""
    return {f"probe.{k}": float(v) for k, v in (view.get("probe") or {}).items()}


def tail_probe_features(view: Mapping) -> dict[str, float]:
    """The deployable tail probe's signals; `probe_cost_ms` is its price, not an input."""
    extra = view.get("features") or {}
    return {k: float(v) for k, v in extra.items() if k.startswith("tail_")}


def build_features(view: Mapping, groups: Iterable[str], conv=None) -> dict[str, float]:
    """One feature dict for one (turn, condition), from the routing view and, for `text`, the conv."""
    out: dict[str, float] = {}
    for g in groups:
        if g == "cheap":
            out.update(cheap_features(view))
        elif g == "text":
            if conv is None:
                raise ValueError(
                    f"feature group 'text' needs the conversation for {view['benchmark']}/"
                    f"{view['conv_id']}; stage the benchmark data (stage_models.sh)"
                )
            out.update(text_features(conv, view["turn_idx"]))
        elif g == "oracle_probe":
            out.update(oracle_probe_features(view))
        elif g == "tail_probe":
            out.update(tail_probe_features(view))
        else:
            raise ValueError(f"unknown feature group {g!r}; expected one of {GROUPS}")
    return out


def vectorise(rows: list[dict[str, float]], columns: list[str] | None = None):
    """Feature dicts -> (X, columns). Columns are fixed by the first (training) call.

    A missing one-hot (`bench=`, `task=`) is 0; any other missing value is NaN, for the model's
    imputer. A column unseen in training is dropped, so dev/test can never add inputs.
    """
    import numpy as np

    if columns is None:
        columns = sorted({k for r in rows for k in r})
    X = np.full((len(rows), len(columns)), np.nan)
    for i, r in enumerate(rows):
        for j, c in enumerate(columns):
            if c in r:
                X[i, j] = r[c]
            elif "=" in c:
                X[i, j] = 0.0
    return X, columns
