"""The conversation contract between bench/ (owner D) and labels/ (owner A).

labels/run.py consumes `Conversation`s and nothing else, so the benchmark adapters can be written
and changed independently. An adapter supplies, per conversation: a stable id, the task family, the
user turns, and a scorer for the model's response at a given turn.

Adapters for scienceworld, coqa, quac and tau2 are owner D's work and are NOT
implemented here (nor the mrcr / bfcl_v4_mt probes).
`register_adapter` is how they plug in; `jsonl` is a real adapter over a local file, which is what
`labels/run.py --dry-run` and the CPU tests use so the pipeline is runnable before the benchmarks
land.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

Message = dict  # {"role": "user" | "assistant" | "system", "content": str}


@dataclass
class Conversation:
    """One multi-turn conversation, as the benchmark defines it.

    `user_turns[t]` is the user message that opens turn t. `reference[t]`, when the benchmark has
    one, is its gold assistant response -- used by scorers, never fed to the models, because
    labels/ builds the history from the *source model's own* generations.
    """

    conv_id: str
    benchmark: str
    task_type: str
    user_turns: list[Message]
    reference: list[Message | None] = field(default_factory=list)
    system: str | None = None
    meta: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        # Accept bare strings for convenience; everything downstream wants message dicts.
        self.user_turns = [_msg(m, "user") for m in self.user_turns]
        self.reference = [None if m is None else _msg(m, "assistant") for m in self.reference]
        if not self.user_turns:
            raise ValueError(f"{self.conv_id}: a conversation needs at least one user turn")
        if self.reference and len(self.reference) != len(self.user_turns):
            raise ValueError(
                f"{self.conv_id}: {len(self.reference)} references for {len(self.user_turns)} turns"
            )

    @property
    def n_turns(self) -> int:
        return len(self.user_turns)

    def prompt_messages(self, turn_idx: int, history: list[Message]) -> list[Message]:
        """Chat messages for turn `turn_idx` given the history generated so far."""
        head: list[Message] = [{"role": "system", "content": self.system}] if self.system else []
        return head + history + [self.user_turns[turn_idx]]


class Scorer(Protocol):
    """A benchmark's per-turn score. Higher is better; the scale is the benchmark's own.

    Returning None means "this benchmark cannot score this turn", which is recorded as a null
    `task_score` rather than a zero -- a missing score and a failed turn are different things.
    """

    def __call__(self, conv: Conversation, turn_idx: int, output: str) -> float | None: ...


@dataclass
class Benchmark:
    """What an adapter returns: conversations plus the scorer that judges them."""

    name: str
    conversations: list[Conversation]
    scorer: Scorer

    def __iter__(self) -> Iterator[Conversation]:
        return iter(self.conversations)

    def __len__(self) -> int:
        return len(self.conversations)


AdapterFn = Callable[..., Benchmark]
_REGISTRY: dict[str, AdapterFn] = {}


def register_adapter(name: str) -> Callable[[AdapterFn], AdapterFn]:
    def deco(fn: AdapterFn) -> AdapterFn:
        _REGISTRY[name] = fn
        return fn

    return deco


def available_adapters() -> list[str]:
    return sorted(_REGISTRY)


def load_benchmark(name: str, split: str | None = None, limit: int | None = None, **kw) -> Benchmark:
    """Load a registered benchmark. Raises a directive error for the three real benchmarks until
    their adapters exist, so an unimplemented adapter can never be mistaken for an empty one.

    **Split filtering happens here, not in the adapter.** An adapter returns every conversation it
    knows about; this applies `splits/<benchmark>.json` centrally so three adapters cannot drift
    into three slightly different notions of "the test set". `split` is still passed through for
    an adapter that can use it to avoid work, and the central filter is idempotent, so doing both
    is safe. `limit` is applied last, after filtering, so `--limit 20 --split dev` means twenty
    dev conversations rather than however many of the first twenty happened to be dev.
    """
    if name not in _REGISTRY:
        known = available_adapters()
        if name in ("scienceworld", "coqa", "quac", "tau2", "bfcl_v4_mt", "mrcr"):
            raise NotImplementedError(
                f"the {name!r} adapter is not written yet (owner D). Register it with "
                f"@register_adapter({name!r}) in kvroute/bench/, returning a Benchmark of "
                f"Conversations. Registered so far: {known}"
            )
        raise KeyError(f"unknown benchmark {name!r}; registered: {known}")
    bench = _REGISTRY[name](split=split, limit=None, **kw)
    _assert_unique_ids(bench)

    from kvroute.bench.splits import filter_to_split  # local: splits imports base

    bench = filter_to_split(bench, split)
    if limit is not None:
        bench = Benchmark(bench.name, bench.conversations[:limit], bench.scorer)
    return bench


def _assert_unique_ids(bench: Benchmark) -> None:
    """conv_id is the split key and the resume key. A duplicate puts one id in two splits (a leak)
    and makes the labeller skip the second conversation as "already done" -- so refuse it here,
    for every adapter, rather than trusting each one to get it right."""
    seen: set[str] = set()
    dupes = sorted({c.conv_id for c in bench if c.conv_id in seen or seen.add(c.conv_id)})
    if dupes:
        raise ValueError(
            f"{bench.name}: {len(dupes)} duplicate conv_id(s), e.g. {dupes[:3]}. conv_id must be "
            f"unique: it is the split key and the resume key."
        )


def no_scorer(conv: Conversation, turn_idx: int, output: str) -> float | None:
    """Scores nothing. `task_score` is then null, which is honest: KL is still comparable."""
    return None


# --------------------------------------------------------------------------- the jsonl adapter


@register_adapter("jsonl")
def jsonl_adapter(
    path: str | Path | None = None,
    split: str | None = None,
    limit: int | None = None,
    benchmark: str = "jsonl",
    scorer: Scorer | None = None,
    **_,
) -> Benchmark:
    """Conversations from a local JSONL file, one object per conversation:

        {"conv_id": "x1", "task_type": "chat", "user_turns": ["hi", "and then?"],
         "reference": ["hello", "then this"], "system": null}

    `user_turns` and `reference` accept plain strings or full message dicts. This is the adapter
    `--dry-run` uses; it needs no network and no benchmark checkout.
    """
    if path is None:
        raise ValueError("the jsonl adapter needs path=...")
    convs = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        obj = json.loads(line)
        convs.append(
            Conversation(
                conv_id=obj["conv_id"],
                benchmark=obj.get("benchmark", benchmark),
                task_type=obj.get("task_type", "chat"),
                user_turns=[_msg(m, "user") for m in obj["user_turns"]],
                reference=[_msg(m, "assistant") if m is not None else None for m in obj.get("reference", [])],
                system=obj.get("system"),
                meta=obj.get("meta", {}),
            )
        )
        if limit and len(convs) >= limit:
            break
    return Benchmark(benchmark, convs, scorer or no_scorer)


def _msg(m: Message | str, role: str) -> Message:
    return {"role": role, "content": m} if isinstance(m, str) else dict(m)


def write_jsonl_conversations(path: str | Path, convs: Iterable[Conversation]) -> Path:
    """Dump conversations in the `jsonl` adapter's format (used to build dry-run fixtures)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for c in convs:
            fh.write(
                json.dumps(
                    {
                        "conv_id": c.conv_id,
                        "benchmark": c.benchmark,
                        "task_type": c.task_type,
                        "user_turns": c.user_turns,
                        "reference": c.reference,
                        "system": c.system,
                        "meta": c.meta,
                    }
                )
                + "\n"
            )
    return path
