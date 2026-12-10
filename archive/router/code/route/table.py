"""The simulator's ground truth: every recorded outcome, keyed so a policy can look one up per turn.

    cells[(benchmark, conv_id, turn_idx)][(frm, to, condition)] -> Outcome

Records come from both rollouts of every labelled pair:

  src rollout of pair a -> b   (a, b, cold | translated | text | hybrid_N): a held the history, b answers
  tgt rollout of pair a -> b   (b, b, warm | resume_N | cold): b answers from its own trajectory

The `nohist` floor (schema.REFERENCE_CONDITIONS) is skipped: it is a reference for reporting, not
an option a policy may pick.

so a turn of a conversation labelled in both directions (3b -> 8b and 8b -> 3b) carries every way
either model can answer it, from either model.

PATH-INDEPENDENCE, an assumption the paper must state: the simulator treats a turn's outcome as a
function of (who answers, how the context arrives) only. In a real routed conversation the history
is a mix of both models' answers; here it is whichever model generated the rollout's history. The
tgt-rollout `cold` against the src-rollout `cold` at the same turn bounds how much that matters.
"""

from __future__ import annotations

import glob
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from kvroute.provenance import read_jsonl
from kvroute.schema import REFERENCE_CONDITIONS


@dataclass(frozen=True)
class Outcome:
    score: float | None  # task_score
    ttft_ms: float
    history_tokens: int
    prefill_tokens: int | None
    is_safe: bool | None
    source: str  # "src" | "tgt": the rollout it came from


Key = tuple[str, str, int]
Option = tuple[str, str, str]  # (frm, to, condition)


def record_paths(patterns: list[str]) -> list[str]:
    return sorted({p for pat in patterns for p in glob.glob(pat) if ".dryrun." not in Path(p).name})


def load_cells(paths: list[str]) -> dict[Key, dict[Option, Outcome]]:
    cells: dict[Key, dict[Option, Outcome]] = defaultdict(dict)
    for p in paths:
        for r in read_jsonl(p):
            if r.turn_idx == 0 or r.rollout == "live":
                continue  # live records sit on a routed trajectory, not on a labelled one
            if r.condition in REFERENCE_CONDITIONS:
                continue  # the nohist floor is a reference for reporting, not a routing option
            frm = r.tgt_model if r.rollout == "tgt" else r.src_model
            cells[(r.benchmark, r.conv_id, r.turn_idx)][(frm, r.tgt_model, r.condition)] = Outcome(
                score=r.task_score,
                ttft_ms=r.ttft_ms,
                history_tokens=r.history_tokens,
                prefill_tokens=r.prefill_tokens,
                is_safe=r.is_safe,
                source=r.rollout,
            )
    return dict(cells)


def conversations(cells: dict[Key, dict]) -> dict[tuple[str, str], list[int]]:
    """(benchmark, conv_id) -> its labelled turn indices, in order."""
    out: dict[tuple[str, str], list[int]] = defaultdict(list)
    for b, c, t in cells:
        out[(b, c)].append(t)
    return {k: sorted(v) for k, v in out.items()}


def history_at(cell: dict[Option, Outcome]) -> int:
    """The turn's history length. Rollouts differ slightly (different models wrote the history)."""
    hs = sorted(o.history_tokens for o in cell.values())
    return hs[len(hs) // 2]
