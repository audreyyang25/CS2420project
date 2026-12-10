"""Ground truth: run every handoff condition on every turn and write TurnRecord JSONL.

For each conversation the source model is rolled forward turn by turn, generating the assistant
side itself, so the history a condition has to hand over is the history the *source actually
produced* -- not the benchmark's gold text. Then, at every turn t >= 1, the target model answers
the same user message under each condition:

    cold        target prefills [history, prompt] from tokens. The reference.
    translated  the source's KV cache for the history is translated; the target prefills only the
                new prompt tokens on top.
    hybrid_N    the first H-N positions are translated, the last N tokens of the history are
                cold-prefilled with the prompt.
    text        the source writes a summary; the target cold-prefills [summary, prompt].
    nohist      the quality floor: the target cold-prefills the system message and this turn's
                user message, with none of the earlier turns. Not a handoff the router picks; it
                says how much the history is worth, so a handoff can be scored as the share of
                the nohist -> cold gap it closes.

Per record: `ttft_ms` is the wall time from "the user's turn arrives" to "the first response token
exists", so it includes translation or summarisation, the prefill, and the first decode step.
`translate_ms` and `prefill_ms` are its components (`translate_ms` holds the summariser's time for
`text`). All three are the median of the config's `timing.repeats` runs of the handoff, after
`timing.warmup` discarded ones; everything else runs once. `kl_cold_vs_cond` is the mean per-token
KL(p_cold || p_cond) over the first `kl_tokens` (64) tokens of the *cold* response, teacher-forced,
so every condition is scored against the same token sequence.

Resumable, shardable, and it never re-measures a record that is already on disk:

    python -m kvroute.labels.run --config labels_primary --dry-run
    python -m kvroute.labels.run --config labels_primary --shard 0/4
"""

from __future__ import annotations

import argparse
import logging
import math
import re
import statistics
import sys
import time
import zlib
from contextlib import contextmanager
from functools import partial
from pathlib import Path

import torch
import torch.nn.functional as F

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "third_party_kvtransfer" / "src"))

from kvtransfer.hf import (  # noqa: E402
    cache_layer,
    cache_num_layers,
    cache_to_list,
    forward_with_cache,
    list_to_cache,
)

from kvroute.bench.base import Conversation, load_benchmark  # noqa: E402
from kvroute.config import load_config  # noqa: E402
from kvroute.labels.safety import SafetyThresholds, score_drop  # noqa: E402
from kvroute.provenance import JsonlWriter, existing_keys, git_sha, run_meta  # noqa: E402
from kvroute.schema import CONDITION_RE, MODEL_RANK, TurnRecord, is_translating_condition  # noqa: E402
from kvroute.translate.pair import ModelPair, chat_token_ids, crop_cache, resolve_pair  # noqa: E402
from kvroute.translate.ridge import RidgeTranslator  # noqa: E402

log = logging.getLogger("kvroute.labels")

SUMMARY_INSTRUCTION = (
    "Summarise the conversation so far. Keep every fact, decision, name, number and open question "
    "that is needed to answer what comes next. Be concise and do not add anything new."
)


# ------------------------------------------------------------------------------------- utilities


def shard_of(conv_id: str, n: int) -> int:
    """Stable across processes and runs -- `hash()` is salted per interpreter, crc32 is not."""
    return zlib.crc32(conv_id.encode()) % n


def parse_shard(spec: str | None) -> tuple[int, int]:
    if not spec:
        return 0, 1
    i, n = spec.split("/")
    i, n = int(i), int(n)
    if not 0 <= i < n:
        raise ValueError(f"--shard {spec}: need 0 <= i < n")
    return i, n


def shard_path(base: Path, i: int, n: int) -> Path:
    return base if n == 1 else base.with_suffix(f".shard{i}of{n}{base.suffix}")


ROLLOUT_CONDITIONS = {
    # Which conditions are even defined on each trajectory.
    #   src: the source generated the history, so the target has nothing cached -> it must be
    #        handed the history somehow. `warm` is impossible here.
    #   tgt: the target generated its own history, so it already holds it -> `warm`. Translating a
    #        cache from the target into itself is the identity, so no translating condition and no
    #        summary handoff belongs here; `cold` is kept to measure the same turn on this
    #        trajectory, which is what bounds the simulator's path-dependence.
    #   resume_N lives on the tgt rollout: it needs the target to hold a cache of its own.
    #   nohist ignores the history, so it is the same on either trajectory; it lives on src, beside
    #        the handoffs it is the floor for, and is not run twice.
    "src": ("cold", "translated", "text", "nohist"),  # plus any hybrid_N and recompute_S
    "tgt": ("warm", "cold"),  # plus any resume_N
}


def conditions_for_rollout(conditions: list[str], rollout: str) -> list[str]:
    allowed = ROLLOUT_CONDITIONS[rollout]
    keep = [
        c
        for c in conditions
        if c in allowed
        or (rollout == "src" and is_translating_condition(c))
        or (rollout == "tgt" and c.startswith("resume_"))
    ]
    if "cold" not in keep:
        keep = ["cold", *keep]  # cold is the KL and score reference, always run
    return ["cold"] + [c for c in keep if c != "cold"]


KL_FLOOR_TOL = 1e-5
"""KL is >= 0 mathematically, but two near-identical distributions give a tiny negative value in
floating point -- `warm` does this reliably, because its KV for the history is bit-comparable with
cold's. Anything inside this tolerance is clamped to 0; anything beyond it is a real bug and says
so rather than being quietly clamped."""


def _resume_prefix_len(history_tokens: int, gap: int) -> int:
    """How much of the history the resuming model still holds. At least 1 token stays cached,
    otherwise `resume_N` has degenerated into `cold` and should not be recorded as a saving."""
    n_warm = history_tokens - gap
    if n_warm < 1:
        raise RuntimeError(
            f"resume_{gap} leaves nothing cached of a {history_tokens}-token history, which is "
            f"just 'cold'. Skip this condition for short histories."
        )
    return n_warm


SCATTERED_SEGMENTS = ("questions", "answers", "special")
"""`recompute_S` segments spread across the dialogue rather than one stretch of it (see
`LabelRunner.segment_spans`). Reserved: an adapter's `meta["segments"]` must not use these names,
nor `system` / `dialogue`, nor the `EVIDENCE_SEGMENTS`."""

EVIDENCE_SEGMENTS = ("evidence", "decoy", "recent")
"""`recompute_S` segments from the benchmarks' human annotations (added 2026-11-30), all three the
same number of tokens on a given turn, so they compare at an equal budget:
  `evidence`  the document spans annotated as supporting THIS turn's answer, from the adapter's
              `conv.meta["evidence"][turn_idx]` (character spans in the system message). Known
              before answering only to a predictor of it, so on its own it is an upper bound;
  `decoy`     as many spans of the same lengths, placed at random elsewhere in the document
              (never on the evidence), seeded by conversation and turn: the floor that says
              whether recomputing ANY such spans helps as much;
  `recent`    the same number of tokens at the end of the history: what recency would buy.
A turn with no annotated evidence (QuAC's CANNOTANSWER, a CoQA answer with no rationale) skips all
three with a [skip] line.

Two more selectors share `selector_budget` (added 2026-12-01): `rare`, RaReCache's rank-disagreement
score over the translation (kvroute.translate.rare), and `tail`, the last positions of the history at
the same budget, i.e. recency, so all three compare at an equal count of recomputed tokens even when
the budget is a fraction of the history rather than a fixed N.

`retrieved` (added 2026-12-01) is the deployable counterpart: `retrieval_tokens` document tokens
chosen with no annotation, by BM25 between the document's sentences / table rows and this question,
the previous question and the previous assistant message as the history holds it
(`kvroute.predict.evidence`). Units are taken best first and the last one is cut to land exactly on
the budget, so `recompute_retrieved` and `hybrid_<retrieval_tokens>` rebuild the same number of
tokens: BM25's choice against recency's. Ranking is CPU text work, done once per turn outside the
timed repeats (as all span finding is), so TTFT leaves out its ~1 ms.

`predicted` (added 2026-12-01) is the same with BM25 replaced by a ranker trained on the train
split's annotations (`kvroute.predict.evidence_model`, loaded from `evidence_model.path`): the same
units, budget and previous assistant message, a learned order. Its features are BM25 scores, the
unit's place relative to the previous answer and question, and the unit's shape; no annotation of
the labelled conversation is read.

`split<P>` (added 2026-12-01, predictor #8) spends the same selector budget in three parts: the chat
template's special tokens first (the translator's weak spot), then P% of the budget on the most
recent tokens (the last answer and question), then the learned ranker's units (`predicted`) for the
rest. See `LabelRunner.split_spans`."""

SPLIT_RE = re.compile(r"split([0-9]+)")
"""`recompute_split<P>`: P is the percent of the selector budget given to recency."""


def needs_evidence_model(condition: str) -> bool:
    """True if `condition` ranks the document with the learned evidence model: `predicted`, and every
    `split<P>` but `split100`, which spends what the special tokens leave entirely on recency."""
    parts = condition.removeprefix("recompute_").split("_") if condition.startswith("recompute_") else []
    return any(
        p in ("predicted", "precisetrees") or ((m := SPLIT_RE.fullmatch(p)) and int(m.group(1)) < 100)
        for p in parts
    )


PRECISE_RE = re.compile(r"precise(xenc|trees)")
"""`recompute_precise<ranker>` (added 2026-12-03, "small and precise"): every special token of the
chat template + the last `precise_recent_tokens` history positions + the top `precise_top_units`
document units of the ranker (`xenc`: the cross-encoder inside the trees; `trees`: Audrey's evidence
model, as `predicted`). No percentage budget: the record's rebuilt share says what it came to.
`recompute_xenc` (added 2026-12-03) is `predicted` with the cross-encoder ranker (predict.xenc_ranker).
Neither reads an annotation or a gold answer of the labelled conversation."""


def needs_xenc_ranker(condition: str) -> bool:
    """True if `condition` ranks the document with the cross-encoder ranker."""
    parts = condition.removeprefix("recompute_").split("_") if condition.startswith("recompute_") else []
    return any(p in ("xenc", "precisexenc") for p in parts)


def _lcp(ids: list[int], ref: list[int]) -> int:
    """Length of the longest common prefix of two token lists."""
    return next(
        (i for i, (x, y) in enumerate(zip(ids, ref, strict=False)) if x != y), min(len(ids), len(ref))
    )


def _runs(positions: list[int]) -> list[tuple[int, int]]:
    """Sorted positions as maximal [a, b) runs: [3, 4, 5, 9] -> [(3, 6), (9, 10)]."""
    out: list[tuple[int, int]] = []
    for p in positions:
        if out and out[-1][1] == p:
            out[-1] = (out[-1][0], p + 1)
        else:
            out.append((p, p + 1))
    return out


def _clamp_kl(kl: float, condition: str, conv_id: str, turn_idx: int) -> float:
    if kl >= 0.0:
        return kl
    if kl >= -KL_FLOOR_TOL:
        return 0.0
    raise RuntimeError(
        f"{conv_id} turn {turn_idx} {condition}: KL(p_cold || p_cond) = {kl:.3e}, which is "
        f"negative beyond float error. The two distributions are not aligned -- check that the "
        f"teacher-forced positions line up with the cold response."
    )


def _eos_ids(tok) -> set[int]:
    ids = {tok.eos_token_id}
    for t in ("<|eot_id|>", "<|end_of_text|>"):
        v = tok.convert_tokens_to_ids(t)
        if v is not None and v >= 0:
            ids.add(v)
    return {i for i in ids if i is not None}


# ----------------------------------------------------------------------------------- the runner


class LabelRunner:
    """Holds the models, the translator and the decoding settings for one pair."""

    def __init__(
        self,
        pair: ModelPair,
        translator: RidgeTranslator | None,
        *,
        max_new_tokens: int = 512,
        kl_tokens: int = 64,
        gold_tokens: int = 128,
        max_summary_tokens: int = 256,
        probe_positions: int = 64,
        max_history_tokens: int | None = None,
        rollout: str = "src",
        safety: SafetyThresholds | None = None,
        shared_prefix_resident: bool = False,
        timing_warmup: int = 0,
        timing_repeats: int = 1,
        retrieval_tokens: int = 64,
        selector_fraction: float | None = None,
        rare_basis=None,
        evidence_model=None,
        single_pass_rebuild: bool = False,
        attn_ranker=None,
        date_string: str | None = None,
        include_selector_time: bool = False,
        xenc_ranker=None,
        precise_top_units: int = 2,
        precise_recent_tokens: int = 64,
    ):
        self.pair = pair
        # recompute_xenc / recompute_precisexenc's ranker (kvroute.predict.xenc_ranker.XencRanker).
        self.xenc_ranker = xenc_ranker
        # "small and precise": the top units and recent positions it rebuilds (PRECISE_RE).
        self.precise_top_units = int(precise_top_units)
        self.precise_recent_tokens = int(precise_recent_tokens)
        # recompute_attn's ranker (kvroute.predict.attn_ranker.AttnRanker): trees + learned heads
        # over the 3B's own question->unit attention, recomputed at each turn.
        self.attn_ranker = attn_ranker
        # A pinned date for the chat template (Llama 3.x stamps today's date into the system header
        # otherwise), passed to every rendering. None keeps the template's own default.
        self.date_string = date_string
        # Add a selector's own compute (ranker / probe / scorer, CUDA-synchronised; boundaries and
        # cache copies excluded) to the TTFT of its recompute_* records as features["selector_ms"],
        # and keep the whole first computation as features["selection_total_ms"] (never added to
        # TTFT). Off: records unchanged.
        self.include_selector_time = bool(include_selector_time)
        self._selection_total_ms: dict = {}  # memo key -> the whole first segment_spans computation
        self._selector_core_ms: dict = {}  # memo key -> that selector's own compute (unions: the sum)
        self._core_key = None  # the memo key `_core_timer` charges, set by segment_spans
        # recompute_S in ONE forward pass (rebuild_one_pass) instead of one pass per span
        # (rebuild_spans). Same cache up to floating-point order; a TTFT a server could reach.
        self.single_pass_rebuild = bool(single_pass_rebuild)
        # The budget of the token SELECTORS, `recompute_retrieved` (BM25) and `recompute_rare`
        # (RaReCache): `retrieval_tokens` positions (64 compares token for token with hybrid_64), or,
        # with `selector_fraction`, that share of the translatable history (RaReCache reports 20-50%).
        self.retrieval_tokens = int(retrieval_tokens)
        self.selector_fraction = selector_fraction
        # RaReCache's per-layer mean and subspace (kvroute.translate.rare.RareBasis), for recompute_rare.
        self.rare_basis = rare_basis
        # The learned evidence ranker (kvroute.predict.evidence_model.EvidenceModel), for
        # recompute_predicted: BM25's place taken by a model trained on the annotations.
        self.evidence_model = evidence_model
        # The config's `timing:` block. Each handoff is run `warmup + repeats` times and the
        # MEDIAN of the last `repeats` is recorded: one unwarmed reading of a 20-90 ms operation
        # is mostly allocator and first-call noise. Only the handoff is repeated -- the decode,
        # the KL pass and the gold NLL run once, so quality fields do not depend on these.
        if timing_warmup < 0 or timing_repeats < 1:
            raise ValueError(
                f"timing needs warmup >= 0 and repeats >= 1, got {timing_warmup}/{timing_repeats}"
            )
        self.timing_warmup, self.timing_repeats = timing_warmup, timing_repeats
        if self.include_selector_time and timing_warmup == 0:
            log.warning(
                "timing.include_selector with warmup 0: the selection runs inside the first timed "
                "repeat, so it can be counted twice; use warmup >= 1"
            )
        # The benchmark's shared system-prompt prefix (`conv.meta["shared_prefix"]`) is treated as
        # resident on the target, as under any prefix cache: translating conditions get the
        # target's own exact KV for it and translate only what is conversation-specific. Without
        # it the answer-format instructions arrive only through the translator, and on QuAC the
        # target ignored them -- right content, wrong form ("There is no information in the
        # passage about ..." for the required literal CANNOTANSWER), F1 0.16 against cold's 0.43.
        self.shared_prefix_resident = shared_prefix_resident
        self._prefix_kv: dict[tuple[int, ...], list] = {}
        self.last_resident_ms = 0.0  # wall time of the last splice, excluded from TTFT by `_one`
        self.tr = translator
        self.rollout = rollout
        # the role that generates the assistant side of the history
        self.rollout_role = "src" if rollout == "src" else "tgt"
        self.history_model_slug = pair.src_slug if rollout == "src" else pair.tgt_slug
        self.safety = safety or SafetyThresholds()

        # Direction decides what `score_drop` is measured against. Escalating: cold on the target
        # is both the handoff reference and the quality ceiling, so "cold" is right. Downgrading:
        # those come apart -- cold on the SMALLER model is already worse than the larger model's
        # answer, and that gap is the capability cost of switching down. Scoring a downgrade
        # against its own cold would call it safe whenever the handoff was merely faithful.
        rs, rt = MODEL_RANK.get(pair.src_slug, 0), MODEL_RANK.get(pair.tgt_slug, 0)
        self.direction = "up" if rt > rs else ("down" if rt < rs else "same")
        self.reference_role = "src" if rs >= rt else "tgt"
        self.reference_slug = pair.src_slug if self.reference_role == "src" else pair.tgt_slug
        self.max_new_tokens = max_new_tokens
        self.kl_tokens = kl_tokens
        self.gold_tokens = gold_tokens
        self.max_summary_tokens = max_summary_tokens
        self.probe_positions = probe_positions
        self.max_history_tokens = max_history_tokens
        self.eos = _eos_ids(pair.tok)
        self.dev = pair.device

    # ---- tokenisation --------------------------------------------------------------------

    def chat_ids(self, messages, add_generation_prompt: bool = False) -> list[int]:
        kw = {} if self.date_string is None else {"date_string": self.date_string}
        return chat_token_ids(self.pair.tok, messages, add_generation_prompt, **kw)

    def shared_prefix_ids(self, conv: Conversation) -> list[int]:
        """Token ids of the history that every conversation of this benchmark shares: the chat
        template's header plus the system message's `conv.meta["shared_prefix"]`.

        Found as the longest common token prefix of this conversation's system message and the
        shared text alone, so a BPE merge across the boundary costs a token rather than a
        mismatch. Empty when disabled or when the benchmark declares no shared prefix.
        """
        shared = conv.meta.get("shared_prefix") if self.shared_prefix_resident else None
        if not shared or not conv.system:
            return []
        if not conv.system.startswith(shared):
            raise ValueError(f"{conv.conv_id}: system message does not start with its shared_prefix")
        a = self.chat_ids([{"role": "system", "content": conv.system}])
        b = self.chat_ids([{"role": "system", "content": shared}])
        n = next((i for i, (x, y) in enumerate(zip(a, b, strict=False)) if x != y), min(len(a), len(b)))
        return a[:n]

    def segment_span(self, conv: Conversation, hist_ids: list[int], name: str) -> tuple[int, int]:
        """[a, b): the history positions that `recompute_<name>` hands back to the target.

        `system`    the system message after its shared prefix when that is resident (else after
                    the template header), through its end-of-turn token: the conversation's own
                    document -- CoQA's passage, ConvFinQA's report.
        `dialogue`  every earlier turn: from the end of the system message to the end of the history.
        other       a segment the adapter declares as character offsets into the system message,
                    `conv.meta["segments"][name] = [c0, c1]` (ConvFinQA: pretext, table, posttext).

        Character offsets become token positions the way `shared_prefix_ids` finds its boundary: the
        longest common token prefix of the history and the system message cut at that character, so
        a BPE merge across a boundary moves it by a token rather than misaligning it. Raises
        RuntimeError for an unknown or empty segment, which `run_turn` logs and skips.
        """
        if not conv.system:
            raise RuntimeError(f"{conv.conv_id}: no system message, so no segment {name!r}")

        def at(c: int) -> int:  # the token boundary at character c of the system message
            return self.system_char_pos(conv, hist_ids, c)

        sys_end = _lcp(self.chat_ids([{"role": "system", "content": conv.system}]), hist_ids)
        segments = conv.meta.get("segments") or {}
        if name == "dialogue":
            a, b = sys_end, len(hist_ids)
        elif name == "system":
            shared = conv.meta.get("shared_prefix") or ""
            resident = self.shared_prefix_resident and shared and conv.system.startswith(shared)
            a, b = at(len(shared) if resident else 0), sys_end
        elif name in segments:
            c0, c1 = segments[name]
            a, b = at(int(c0)), at(int(c1))
        else:
            raise RuntimeError(
                f"{conv.conv_id}: no segment {name!r}; known: system, dialogue, {', '.join(sorted(segments))}"
            )
        if not 0 < a < b <= len(hist_ids):
            raise RuntimeError(
                f"{conv.conv_id}: segment {name!r} is empty here ([{a}, {b}) of {len(hist_ids)})"
            )
        return a, b

    def system_char_pos(self, conv: Conversation, hist_ids: list[int], c: int) -> int:
        """The history position where character `c` of the system message starts: the longest
        common token prefix of the history and the system message cut at `c` (see `segment_span`)."""
        return _lcp(self.chat_ids([{"role": "system", "content": conv.system[: int(c)]}]), hist_ids)

    def evidence_spans(
        self, conv: Conversation, hist_ids: list[int], turn_idx: int, name: str
    ) -> list[tuple[int, int]]:
        """[a, b) runs for `evidence`, `decoy` or `recent` at `turn_idx` (see EVIDENCE_SEGMENTS)."""
        per_turn = conv.meta.get("evidence")
        if per_turn is None:
            raise RuntimeError(f"{conv.conv_id}: the adapter declares no evidence, so no {name!r}")
        chars = per_turn[turn_idx] if turn_idx < len(per_turn) else []
        lo = len(self.shared_prefix_ids(conv)) or 1
        doc_a, doc_b = self.segment_span(conv, hist_ids, "system")
        doc_a = max(doc_a, lo)
        pos = lambda c: self.system_char_pos(conv, hist_ids, c)  # noqa: E731
        ev = _runs(
            sorted({i for c0, c1 in chars or [] for i in range(pos(c0), pos(c1)) if doc_a <= i < doc_b})
        )
        if not ev:
            raise RuntimeError(f"{conv.conv_id} turn {turn_idx}: no annotated evidence, so no {name!r}")
        if name == "evidence":
            return ev
        n = sum(b - a for a, b in ev)
        if name == "recent":
            return [(len(hist_ids) - n, len(hist_ids))]
        # decoy: the same span lengths, longest first, each at a random free place in the document
        import random

        rng = random.Random(f"decoy|{conv.conv_id}|{turn_idx}")
        taken = {i for a, b in ev for i in range(a, b)}
        out: list[tuple[int, int]] = []
        for size in sorted((b - a for a, b in ev), reverse=True):
            starts = [
                s for s in range(doc_a, doc_b - size + 1) if not any(i in taken for i in range(s, s + size))
            ]
            if not starts:
                raise RuntimeError(
                    f"{conv.conv_id} turn {turn_idx}: no room in the document for a {size}-token decoy"
                )
            s0 = rng.choice(starts)
            out.append((s0, s0 + size))
            taken |= set(range(s0, s0 + size))
        return _runs(sorted(i for a, b in out for i in range(a, b)))

    def selector_budget(self, history_tokens: int, floor: int) -> int:
        """How many positions a token selector may hand back (see `retrieval_tokens`)."""
        if self.selector_fraction:
            return max(1, math.ceil(self.selector_fraction * max(0, history_tokens - floor)))
        return self.retrieval_tokens

    def rare_spans(self, conv: Conversation, hist_ids: list[int], src_cache) -> list[tuple[int, int]]:
        """[a, b) runs of the positions RaReCache's rank-disagreement score ranks highest
        (kvroute.translate.rare), never the target's BOS or the resident shared prefix, which the
        target already holds exactly. The score reads only the translation, never the target."""
        from kvroute.translate.rare import basis_for, scores, select

        if self.rare_basis is None or self.tr is None or src_cache is None:
            raise RuntimeError(
                f"{conv.conv_id}: recompute_rare needs a translator, a source cache and rare.basis"
            )
        floor = len(self.shared_prefix_ids(conv)) or 1
        H = len(hist_ids)
        # Only the scoring is charged: the map's predictions are the translation itself, which
        # translate_ms already bills (see kvroute.translate.rare.scores).
        s = scores(self.tr, basis_for(self.rare_basis, conv.benchmark), src_cache, H, timer=self._core_timer)
        with self._core_timer():
            chosen = select(s, self.selector_budget(H, floor), floor)
        if not chosen:
            raise RuntimeError(f"{conv.conv_id}: nothing to recompute after the resident prefix")
        return _runs(chosen)

    def retrieved_spans(
        self,
        conv: Conversation,
        hist_ids: list[int],
        history: list[dict],
        turn_idx: int,
        learned: bool = False,
    ) -> list[tuple[int, int]]:
        """[a, b) runs of the selector budget's worth of document positions ranked highest for this
        turn: by BM25 (`retrieved`), or with `learned` by the evidence model trained on the train
        split's annotations (`predicted`). No annotation of THIS conversation is read."""
        lo = len(self.shared_prefix_ids(conv)) or 1
        budget = self.selector_budget(len(hist_ids), lo)
        chosen: dict[int, None] = {}
        for i in self._ranked_doc_positions(conv, hist_ids, history, turn_idx, learned):
            if len(chosen) >= budget:
                break
            chosen.setdefault(i)
        if not chosen:
            raise RuntimeError(f"{conv.conv_id} turn {turn_idx}: no document units to retrieve")
        return _runs(sorted(chosen))

    def _ranked_doc_positions(
        self, conv: Conversation, hist_ids: list[int], history: list[dict], turn_idx: int, learned: bool
    ):
        """The document's history positions in the ranker's order, unit by unit, best unit first:
        BM25 (`learned=False`) or the learned evidence model. Positions in the resident prefix are
        left out (the target holds them exactly). A position can repeat if two units overlap."""
        from kvroute.predict.evidence import rank

        last = self._last_assistant(history)
        doc_a, doc_b = self._doc_bounds(conv, hist_ids)
        if learned:
            if self.evidence_model is None:
                raise RuntimeError(f"{conv.conv_id}: recompute_predicted needs evidence_model.path")
            name, ranker = "predicted", lambda: self.evidence_model.rank(conv, turn_idx, last)
        else:
            name, ranker = "retrieved", lambda: rank(conv, turn_idx, prev=1, last_answer=last)
        try:
            with self._core_timer():
                ranked = ranker()
        except (ValueError, KeyError, IndexError) as e:
            raise RuntimeError(f"{conv.conv_id} turn {turn_idx}: {name} selector: {e}") from e
        for c0, c1 in ranked:
            a, b = self.system_char_pos(conv, hist_ids, c0), self.system_char_pos(conv, hist_ids, c1)
            yield from (i for i in range(a, b) if doc_a <= i < doc_b)

    def split_spans(
        self, conv: Conversation, hist_ids: list[int], history: list[dict], turn_idx: int, recent_pct: int
    ) -> list[tuple[int, int]]:
        """`recompute_split<P>` (predictor #8): one selector budget, spent in this order --
          1. every special token of the chat template, newest first: the translator's weak spot
             (on their own worth 6 points on ConvFinQA in the 2026-11-30 rebuild study);
          2. P% of the budget on the most recent positions not yet taken (the previous answer and
             question, which is why recency won at 64 tokens on ConvFinQA);
          3. the learned evidence ranker's units, best first, for the rest;
          4. if the document runs out first, more recency, so the budget is always spent in full.
        The budget is `selector_budget`, the one `tail`, `predicted` and `rare` use, so all of them
        compare token for token. P = 0 is special tokens + ranker; P = 100 is special tokens +
        recency and reads no ranker. Positions in the resident prefix are never handed back."""
        if not 0 <= recent_pct <= 100:
            raise ValueError(f"split{recent_pct}: the recency share is a percent, 0 to 100")
        floor = len(self.shared_prefix_ids(conv)) or 1
        H = len(hist_ids)
        budget = self.selector_budget(H, floor)
        special = self._special_ids()
        chosen: dict[int, None] = {}

        def take(positions, limit: int) -> None:
            for i in positions:
                if len(chosen) >= limit:
                    return
                if floor <= i < H:
                    chosen.setdefault(i)

        newest = range(H - 1, floor - 1, -1)
        take((i for i in newest if hist_ids[i] in special), budget)
        take(newest, min(budget, len(chosen) + math.ceil(recent_pct * budget / 100)))
        if len(chosen) < budget and recent_pct < 100:
            take(self._ranked_doc_positions(conv, hist_ids, history, turn_idx, learned=True), budget)
        take(newest, budget)
        if not chosen:
            raise RuntimeError(f"{conv.conv_id} turn {turn_idx}: nothing to recompute after the prefix")
        return _runs(sorted(chosen))

    @staticmethod
    def _last_assistant(history: list[dict]) -> str | None:
        return next(
            (
                m.get("content")
                for m in reversed(history)
                if isinstance(m, dict) and m.get("role") == "assistant"
            ),
            None,
        )

    def _xenc_ranked(self, conv: Conversation, history: list[dict], turn_idx: int) -> list[tuple[int, int]]:
        """The cross-encoder ranker's units for this turn, best first. The document's unit embeddings
        are computed once per conversation outside the timed compute; the ranking is inside it."""
        if self.xenc_ranker is None:
            raise RuntimeError(f"{conv.conv_id}: recompute_xenc needs xenc_ranker.path")
        last = self._last_assistant(history)
        try:
            self.xenc_ranker.prepare(conv)
            with self._core_timer():
                return self.xenc_ranker.rank(conv, turn_idx, last)
        except (ValueError, KeyError, IndexError) as e:
            raise RuntimeError(f"{conv.conv_id} turn {turn_idx}: xenc selector: {e}") from e

    def _doc_bounds(self, conv: Conversation, hist_ids: list[int]) -> tuple[int, int]:
        """[lo, hi) of the document in the history: after the resident prefix, inside the system message."""
        lo = len(self.shared_prefix_ids(conv)) or 1
        doc_a, doc_b = self.segment_span(conv, hist_ids, "system")
        return max(doc_a, lo), doc_b

    def _unit_positions(
        self, conv: Conversation, hist_ids: list[int], unit, bounds: tuple[int, int]
    ) -> list[int]:
        doc_a, doc_b = bounds
        a = self.system_char_pos(conv, hist_ids, unit[0])
        b = self.system_char_pos(conv, hist_ids, unit[1])
        return [i for i in range(a, b) if doc_a <= i < doc_b]

    def xenc_spans(
        self, conv: Conversation, hist_ids: list[int], history: list[dict], turn_idx: int
    ) -> list[tuple[int, int]]:
        """[a, b) runs of the selector budget's worth of document positions the cross-encoder ranker
        ranks highest (`predicted` with predict.xenc_ranker in place of the trees)."""
        lo = len(self.shared_prefix_ids(conv)) or 1
        budget = self.selector_budget(len(hist_ids), lo)
        chosen: set[int] = set()
        bounds = self._doc_bounds(conv, hist_ids)
        for unit in self._xenc_ranked(conv, history, turn_idx):
            new = [i for i in self._unit_positions(conv, hist_ids, unit, bounds) if i not in chosen]
            chosen.update(new[: budget - len(chosen)])
            if len(chosen) >= budget:
                break
        if not chosen:
            raise RuntimeError(f"{conv.conv_id} turn {turn_idx}: no document units to rebuild")
        return _runs(sorted(chosen))

    def precise_spans(
        self, conv: Conversation, hist_ids: list[int], history: list[dict], turn_idx: int, ranker: str
    ) -> list[tuple[int, int]]:
        """`recompute_precise<ranker>` (PRECISE_RE): special tokens + the last precise_recent_tokens
        positions + the ranker's top precise_top_units units. No percentage budget."""
        floor = len(self.shared_prefix_ids(conv)) or 1
        H = len(hist_ids)
        special = self._special_ids()
        chosen = {i for i in range(floor, H) if hist_ids[i] in special}
        chosen |= set(range(max(floor, H - self.precise_recent_tokens), H))
        if ranker == "xenc":
            ranked = self._xenc_ranked(conv, history, turn_idx)
        else:
            if self.evidence_model is None:
                raise RuntimeError(f"{conv.conv_id}: recompute_precisetrees needs evidence_model.path")
            try:
                with self._core_timer():
                    ranked = self.evidence_model.rank(conv, turn_idx, self._last_assistant(history))
            except (ValueError, KeyError, IndexError) as e:
                raise RuntimeError(f"{conv.conv_id} turn {turn_idx}: precisetrees selector: {e}") from e
        bounds = self._doc_bounds(conv, hist_ids)
        for unit in ranked[: self.precise_top_units]:
            chosen.update(self._unit_positions(conv, hist_ids, unit, bounds))
        if not chosen:
            raise RuntimeError(f"{conv.conv_id} turn {turn_idx}: nothing to recompute after the prefix")
        return _runs(sorted(chosen))

    def attn_spans(
        self, conv: Conversation, hist_ids: list[int], history: list[dict], turn_idx: int, src_cache
    ) -> list[tuple[int, int]]:
        """[a, b) runs of the selector budget's worth of document positions the 3B probe ranks
        highest: the 3B (the source) runs this turn's prompt on a copy of its own history cache, its
        question->unit attention is recomputed (predict.attn_rows), and trees + learned heads rank
        the units (predict.attn_ranker). No annotation or gold answer of THIS conversation is read."""
        from kvroute.predict import attn_rows
        from kvroute.predict.evidence_3b import message_spans

        if self.attn_ranker is None or src_cache is None:
            raise RuntimeError(f"{conv.conv_id}: recompute_attn needs attn_ranker.path and a source cache")
        last = self._last_assistant(history)
        _, prompt_ids = self.split_prompt(conv, turn_idx, history)
        ids, uspans, qspans = message_spans(
            self.pair.tok, conv, conv.prompt_messages(turn_idx, history), self.date_string
        )
        H = len(hist_ids)
        if not uspans or not qspans or ids[:H] != hist_ids:
            raise RuntimeError(
                f"{conv.conv_id} turn {turn_idx}: no units, no question, or a misaligned rendering"
            )
        model, cache = self.pair.load("src"), self._prefix_copy_src(src_cache, H)
        # A shape, unit or benchmark the ranker cannot handle is this turn's failure, not the run's:
        # as a RuntimeError `run_turn` logs it as a [skip] and labels the other conditions.
        try:
            with self._core_timer():
                masses = attn_rows.question_unit_masses(model, cache, prompt_ids, H, qspans[-1], uspans)
                ranked = self.attn_ranker.rank(conv, turn_idx, last, masses)
        except (ValueError, KeyError, IndexError) as e:
            raise RuntimeError(f"{conv.conv_id} turn {turn_idx}: attn selector: {e}") from e
        del cache
        lo = len(self.shared_prefix_ids(conv)) or 1
        doc_a, doc_b = self._doc_bounds(conv, hist_ids)
        budget = self.selector_budget(H, lo)
        chosen: set[int] = set()
        for c0, c1 in ranked:
            a, b = self.system_char_pos(conv, hist_ids, c0), self.system_char_pos(conv, hist_ids, c1)
            new = [i for i in range(a, b) if doc_a <= i < doc_b and i not in chosen]
            chosen.update(new[: budget - len(chosen)])
            if len(chosen) >= budget:
                break
        if not chosen:
            raise RuntimeError(f"{conv.conv_id} turn {turn_idx}: no document units to rebuild")
        return _runs(sorted(chosen))

    def _sync_clock(self) -> float:
        """time.perf_counter(), after the GPU has finished what it was given."""
        if self.dev.type == "cuda":
            torch.cuda.synchronize()
        return time.perf_counter()

    @contextmanager
    def _core_timer(self):
        """Charge the enclosed block (a selector's own compute) to the memo key segment_spans is
        computing, CUDA-synchronised. A no-op unless include_selector_time is on."""
        key = self._core_key
        if not self.include_selector_time or key is None:
            yield
            return
        t0 = self._sync_clock()
        try:
            yield
        finally:
            self._selector_core_ms[key] = (
                self._selector_core_ms.get(key, 0.0) + (self._sync_clock() - t0) * 1e3
            )

    def segment_spans(
        self,
        conv: Conversation,
        hist_ids: list[int],
        history: list[dict],
        name: str,
        turn_idx: int | None = None,
        src_cache=None,
    ) -> list[tuple[int, int]]:
        """Every [a, b) that `recompute_<name>` hands back to the target, sorted and disjoint.

        One span for the segments `segment_span` knows. Many for the parts scattered through the
        dialogue (`SCATTERED_SEGMENTS`):
          `questions`  the text of every earlier user message;
          `answers`    the text of every earlier assistant message;
          `special`    every special token of the chat template (<|start_header_id|>,
                       <|end_header_id|>, <|eot_id|>, ...): the translator's known weak spot.
        A message's role header and end-of-turn token are template, not text, so `questions`,
        `answers` and `special` never overlap. Positions inside the resident shared prefix (exact
        already) and position 0 (the target's own BOS) are never handed back.

        The annotation-based `evidence`, `decoy` and `recent` need `turn_idx` (EVIDENCE_SEGMENTS).
        A name with parts joined by `_` is their union (`evidence_dialogue`), merged into runs.

        Remembered per turn: finding the boundaries re-renders the chat template, which must not be
        charged to TTFT. The first (warm-up) repeat computes them; the timed repeats reuse them.
        With include_selector_time, each part's own compute (`_core_timer`) is kept per memo key
        for `_one` to charge to TTFT (a union: the sum of its parts), and the whole first
        computation as `selection_total_ms`.
        """
        memo = self.__dict__.setdefault("_span_memo", {})
        key = (conv.conv_id, len(hist_ids), turn_idx, name, self.shared_prefix_resident)
        if key in memo:
            return memo[key]
        # The whole first computation (later repeats read the memo), kept as selection_total_ms.
        t0 = self._sync_clock()
        if "_" in name:
            parts = [
                self.segment_spans(conv, hist_ids, history, p, turn_idx, src_cache) for p in name.split("_")
            ]
            spans = _runs(sorted({i for ps in parts for a, b in ps for i in range(a, b)}))
            self._selection_total_ms[key] = (self._sync_clock() - t0) * 1e3
            # each part's own compute, recorded when it was computed (here or memoised earlier)
            self._selector_core_ms[key] = sum(
                self._selector_core_ms.get((*key[:3], p, key[4]), 0.0) for p in name.split("_")
            )
            memo[key] = spans
            return spans
        self._selector_core_ms[key] = 0.0  # stays 0 for selectors that run no model or ranker
        self._core_key = key
        try:
            spans = self._segment_spans_uncached(conv, hist_ids, history, name, turn_idx, src_cache)
        finally:
            self._core_key = None
        self._selection_total_ms[key] = (self._sync_clock() - t0) * 1e3
        memo[key] = spans
        return spans

    def _segment_spans_uncached(
        self,
        conv: Conversation,
        hist_ids: list[int],
        history: list[dict],
        name: str,
        turn_idx: int | None,
        src_cache,
    ) -> list[tuple[int, int]]:
        """`segment_spans` for one (non-union) name, without the memo."""
        if name == "rare":
            spans = self.rare_spans(conv, hist_ids, src_cache)
        elif name == "tail":  # recency at the selectors' budget: hybrid_N with N = selector_budget
            floor = len(self.shared_prefix_ids(conv)) or 1
            n = self.selector_budget(len(hist_ids), floor)
            spans = [(max(floor, len(hist_ids) - n), len(hist_ids))]
        elif name in ("retrieved", "predicted"):
            if turn_idx is None:
                raise RuntimeError(f"{conv.conv_id}: segment {name!r} needs the turn index")
            spans = self.retrieved_spans(conv, hist_ids, history, turn_idx, learned=name == "predicted")
        elif name == "attn":
            if turn_idx is None:
                raise RuntimeError(f"{conv.conv_id}: segment 'attn' needs the turn index")
            spans = self.attn_spans(conv, hist_ids, history, turn_idx, src_cache)
        elif name == "xenc":
            if turn_idx is None:
                raise RuntimeError(f"{conv.conv_id}: segment 'xenc' needs the turn index")
            spans = self.xenc_spans(conv, hist_ids, history, turn_idx)
        elif m := PRECISE_RE.fullmatch(name):
            if turn_idx is None:
                raise RuntimeError(f"{conv.conv_id}: segment {name!r} needs the turn index")
            spans = self.precise_spans(conv, hist_ids, history, turn_idx, m.group(1))
        elif m := SPLIT_RE.fullmatch(name):
            if turn_idx is None:
                raise RuntimeError(f"{conv.conv_id}: segment {name!r} needs the turn index")
            spans = self.split_spans(conv, hist_ids, history, turn_idx, int(m.group(1)))
        elif name in EVIDENCE_SEGMENTS:
            if turn_idx is None:
                raise RuntimeError(f"{conv.conv_id}: segment {name!r} needs the turn index")
            spans = self.evidence_spans(conv, hist_ids, turn_idx, name)
        elif name in ("questions", "answers"):
            role = "user" if name == "questions" else "assistant"
            spans = [(a, b) for r, a, b in self._message_spans(conv, hist_ids, history) if r == role]
        elif name == "special":
            special = self._special_ids()
            spans = _runs([i for i, t in enumerate(hist_ids) if t in special])
        else:
            spans = [self.segment_span(conv, hist_ids, name)]
        floor = len(self.shared_prefix_ids(conv)) or 1
        spans = [(max(a, floor), b) for a, b in spans if b > max(a, floor)]
        if not spans:
            raise RuntimeError(f"{conv.conv_id}: segment {name!r} is empty here")
        return spans

    def _message_spans(
        self, conv: Conversation, hist_ids: list[int], history: list[dict]
    ) -> list[tuple[str, int, int]]:
        """(role, text_start, text_end) of every earlier message, in history positions. The text
        starts where the same message with empty content stops matching the history, and ends
        before any special tokens that close the message (Llama 3: <|eot_id|>)."""
        head = [{"role": "system", "content": conv.system}] if conv.system else []
        special = self._special_ids()
        out = []
        for k, msg in enumerate(history):
            prefix = head + list(history[:k])
            c0 = _lcp(self.chat_ids([*prefix, {"role": msg["role"], "content": ""}]), hist_ids)
            c1 = _lcp(self.chat_ids([*prefix, msg]), hist_ids)
            while c1 > c0 and hist_ids[c1 - 1] in special:
                c1 -= 1
            if c1 > c0:
                out.append((msg["role"], c0, c1))
        return out

    def _special_ids(self) -> set[int]:
        """The tokenizer's special tokens: its added tokens marked special (Llama 3's chat-template
        tokens are among them) and its named ones (BOS, EOS, ...)."""
        if getattr(self, "_special", None) is None:
            tok = self.pair.tok
            added = getattr(tok, "added_tokens_decoder", None) or {}
            ids = {int(i) for i, t in added.items() if getattr(t, "special", False)}
            self._special = ids | set(getattr(tok, "all_special_ids", None) or [])
        return self._special

    @torch.no_grad()
    def rebuild_spans(self, src_cache, conv: Conversation, hist_ids: list[int], spans: list[tuple[int, int]]):
        """The translated history with `spans` recomputed by the target. Returns
        (cache over the H history positions, translate_ms, rebuild_ms).

        In order: each span is computed on top of everything before it -- translated KV, the
        resident prefix, and the spans already rebuilt -- so rebuilding every position after the
        resident prefix reproduces the target's own cache. Between spans, the translated KV is
        re-attached; HF caches grow by concatenation, so each re-attach is a copy, timed inside TTFT
        like every other append here. Many small spans therefore mean many small forward passes:
        a serving system that batched them would be faster, so TTFT is an upper bound for the
        scattered segments, and the share of tokens rebuilt is the fairer cost.
        """
        H = len(hist_ids)
        tgt = self.pair.load("tgt")
        full = self.tr.apply(src_cache, n_tokens=H)
        translate_ms = float(self.tr.last_translate_ms or 0.0)
        kvs = cache_to_list(full, clone=False)
        a0 = spans[0][0]
        # Views, not copies: the first update concatenates into new tensors, and the only in-place
        # write (the resident prefix) lands in [0, P) with P <= a0.
        cache = list_to_cache([(k[:, :, :a0], v[:, :, :a0]) for k, v in kvs], tgt)
        if self.dev.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        self.splice_shared_prefix(cache, conv, hist_ids, a0)
        if self.dev.type == "cuda":
            torch.cuda.synchronize()
        self.last_resident_ms = (time.perf_counter() - t0) * 1e3
        rebuild_ms, pos = 0.0, a0
        for a, b in spans:
            if a > pos:
                cache = self._append_kv(cache, kvs, pos, a)
            _, cache, ms = self._prefill(tgt, hist_ids[a:b], cache=cache, past_len=a)
            rebuild_ms += ms
            pos = b
        if pos < H:
            cache = self._append_kv(cache, kvs, pos, H)
        return cache, translate_ms, rebuild_ms

    @torch.no_grad()
    def rebuild_one_pass(
        self, src_cache, conv: Conversation, hist_ids: list[int], spans: list[tuple[int, int]], prompt_ids
    ):
        """`rebuild_spans` followed by the prompt's prefill, in ONE forward pass of the target.
        Returns (logits_last, cache over H + len(prompt) positions, translate_ms, prefill_ms).

        The selected history tokens and the prompt go in together, each at its own position (RoPE
        uses the true position ids), on top of the whole translated history. A custom attention mask
        reproduces the causal structure of the per-span version exactly: a selected token or a
        prompt token attends to
          - translated positions before it, EXCEPT the selected ones (their translated KV is being
            replaced, so it must not be read), and
          - the selected tokens and prompt tokens at or before its own position, as computed in
            this same pass (layer by layer, so a later span sees earlier spans' rebuilt KV at every
            layer, as when spans are prefilled in order).
        The new KV lands after the H translated positions (HF caches append); it is then copied
        into the selected slots and the prompt's KV moved up to H, so the cache comes out laid out
        exactly as `rebuild_spans` + prompt prefill leaves it. Those copies, the mask and the pass
        are all inside `prefill_ms`. `tests/test_labels.py` checks the two agree.

        This is what a serving system would run, so its TTFT is a fair one; `rebuild_spans` makes
        one pass per span and is an upper bound. A float additive mask is passed, which the SDPA
        and eager attention paths of transformers 4.x and 5.x accept unchanged (flash attention
        would not).
        """
        H, P = len(hist_ids), len(prompt_ids)
        tgt = self.pair.load("tgt")
        full = self.tr.apply(src_cache, n_tokens=H)
        translate_ms = float(self.tr.last_translate_ms or 0.0)
        if self.dev.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        self.splice_shared_prefix(full, conv, hist_ids, H)
        if self.dev.type == "cuda":
            torch.cuda.synchronize()
        self.last_resident_ms = (time.perf_counter() - t0) * 1e3

        sel = [i for a, b in spans for i in range(a, b)]
        S = len(sel)
        ids = [hist_ids[i] for i in sel] + list(prompt_ids)
        dev = self.dev
        if self.dev.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        qpos = torch.tensor(sel + list(range(H, H + P)), device=dev)
        keep = torch.ones(H, dtype=torch.bool, device=dev)
        if S:
            keep[torch.tensor(sel, device=dev)] = False
        old = (torch.arange(H, device=dev)[None, :] < qpos[:, None]) & keep[None, :]
        new = qpos[None, :] <= qpos[:, None]
        allow = torch.cat([old, new], dim=1)
        dtype = next(tgt.parameters()).dtype
        mask = torch.zeros(allow.shape, dtype=dtype, device=dev).masked_fill(~allow, torch.finfo(dtype).min)
        out = tgt(
            input_ids=torch.tensor([ids], device=dev),
            past_key_values=full,
            attention_mask=mask[None, None],
            position_ids=qpos[None],
            cache_position=torch.arange(H, H + S + P, device=dev),
            use_cache=True,
        )
        cache = out.past_key_values
        if S:
            idx = torch.tensor(sel, device=dev)
            for li in range(cache_num_layers(cache)):
                for t in cache_layer(cache, li):
                    t[:, :, idx] = t[:, :, H : H + S]
                    t[:, :, H : H + P] = t[:, :, H + S : H + S + P].clone()
            crop_cache(cache, H + P)
        if self.dev.type == "cuda":
            torch.cuda.synchronize()
        prefill_ms = (time.perf_counter() - t0) * 1e3
        return out.logits[0, -1].float(), cache, translate_ms, prefill_ms

    def _append_kv(self, cache, kvs, lo: int, hi: int):
        """`cache` with positions [lo, hi) of the per-layer (K, V) list `kvs` appended."""
        return list_to_cache(
            [
                (torch.cat([k, tk[:, :, lo:hi]], dim=2), torch.cat([v, tv[:, :, lo:hi]], dim=2))
                for (k, v), (tk, tv) in zip(cache_to_list(cache, clone=False), kvs, strict=True)
            ],
            self.pair.load("tgt"),
        )

    @torch.no_grad()
    def splice_shared_prefix(self, cache, conv: Conversation, hist_ids: list[int], n_positions: int) -> int:
        """Overwrite the first P positions of a translated `cache` with the target's own KV for the
        shared prefix. Exact: a causal model's KV at a position depends only on the tokens before
        it, and those are identical in every conversation. Computed once per distinct prefix and
        reused, as a serving system would. Returns P (0 when nothing was spliced)."""
        ids = self.shared_prefix_ids(conv)
        P = min(len(ids), n_positions)
        if P == 0:
            return 0
        if hist_ids[:P] != ids[:P]:
            raise RuntimeError(f"{conv.conv_id}: the history does not start with the shared prefix")
        key = tuple(ids)
        if key not in self._prefix_kv:
            out = self.pair.load("tgt")(input_ids=torch.tensor([ids], device=self.dev), use_cache=True)
            self._prefix_kv[key] = [
                tuple(t.detach().clone() for t in cache_layer(out.past_key_values, li))
                for li in range(cache_num_layers(out.past_key_values))
            ]
            log.info("[run] shared prefix resident on the target: %d tokens", len(ids))
        for li, (pk, pv) in enumerate(self._prefix_kv[key]):
            k, v = cache_layer(cache, li)
            k[:, :, :P] = pk[:, :, :P].to(k.dtype)
            v[:, :, :P] = pv[:, :, :P].to(v.dtype)
        return P

    def gold_ids(self, conv: Conversation, turn_idx: int, history: list[dict]) -> list[int] | None:
        """The gold answer's tokens exactly as the target would emit them as its reply, or None.

        Taken as the difference between the chat-templated prompt with the gold appended as an
        assistant turn and the prompt alone, so the template's own end-of-turn token is included:
        `nll_gold` then scores "say exactly this, then stop", which is what F1 rewards too.
        Truncated to `gold_tokens`.
        """
        ref = conv.reference[turn_idx] if turn_idx < len(conv.reference) else None
        gold = ref.get("content") if isinstance(ref, dict) else ref
        if not gold:
            return None
        msgs = conv.prompt_messages(turn_idx, history)
        prefix = self.chat_ids(msgs, add_generation_prompt=True)
        full = self.chat_ids([*msgs, {"role": "assistant", "content": gold}])
        if full[: len(prefix)] == prefix and len(full) > len(prefix):
            ids = full[len(prefix) :]
        else:  # a template that rewrites earlier turns when one is appended
            log.warning(
                "[gold] %s turn %d: template not prefix-stable; scoring bare tokens", conv.conv_id, turn_idx
            )
            ids = list(self.pair.tok(gold, add_special_tokens=False)["input_ids"])
        return ids[: self.gold_tokens] or None

    def split_prompt(
        self, conv: Conversation, turn_idx: int, history: list[dict]
    ) -> tuple[list[int], list[int]]:
        """(history_ids, prompt_ids) with the chat template's prefix stability asserted.

        Everything downstream assumes the history's tokens are a prefix of the full prompt's; if a
        template ever breaks that, the translated cache would describe different tokens than the
        target is attending to, which would be a silent correctness bug.
        """
        head = [{"role": "system", "content": conv.system}] if conv.system else []
        hist_ids = self.chat_ids(head + history) if (head or history) else []
        full = self.chat_ids(conv.prompt_messages(turn_idx, history), add_generation_prompt=True)
        if full[: len(hist_ids)] != hist_ids:
            raise RuntimeError(
                f"{conv.conv_id} turn {turn_idx}: the chat template is not prefix-stable, so the "
                f"history's tokens are not a prefix of this turn's prompt. KV handoff is undefined "
                f"in that case."
            )
        return hist_ids, full[len(hist_ids) :]

    # ---- generation ----------------------------------------------------------------------

    @torch.no_grad()
    def _prefill(self, model, ids: list[int], cache=None, past_len: int = 0):
        """Timed prefill. Returns (logits_last, cache, prefill_ms)."""
        x = torch.tensor([ids], device=self.dev)
        if self.dev.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = (
            model(input_ids=x, use_cache=True)
            if cache is None
            else forward_with_cache(model, cache, x, past_len=past_len)
        )
        if self.dev.type == "cuda":
            torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) * 1e3
        return out.logits[0, -1].float(), out.past_key_values, ms

    @torch.no_grad()
    def _greedy(self, model, logits_last, cache, pos: int, max_new_tokens: int) -> tuple[list[int], str]:
        """Greedy continuation from an already-prefilled cache. `logits_last` gives the first token."""
        ids: list[int] = []
        nxt = int(logits_last.argmax())
        while True:
            ids.append(nxt)
            if nxt in self.eos or len(ids) >= max_new_tokens:
                break
            out = forward_with_cache(model, cache, torch.tensor([[nxt]], device=self.dev), past_len=pos)
            cache = out.past_key_values
            pos += 1
            nxt = int(out.logits[0, -1].argmax())
        text = self.pair.tok.decode([i for i in ids if i not in self.eos], skip_special_tokens=True)
        return ids, text

    @torch.no_grad()
    def rollout_turn(self, conv: Conversation, turn_idx: int, history: list[dict]) -> str:
        """The rollout model answers turn `turn_idx`. This is what builds the history.

        Which model that is depends on the rollout: the source on the escalation trajectory, the
        target on its own trajectory (where it is also the always-large baseline's answer).
        """
        hist_ids, prompt_ids = self.split_prompt(conv, turn_idx, history)
        model = self.pair.load(self.rollout_role)
        logits, cache, _ = self._prefill(model, hist_ids + prompt_ids)
        _, text = self._greedy(model, logits, cache, len(hist_ids) + len(prompt_ids), self.max_new_tokens)
        del cache
        return text

    @torch.no_grad()
    def _forced_logprobs(
        self, cache, past_len: int, logits_last: torch.Tensor, forced: list[int]
    ) -> torch.Tensor:
        """Log-probs the target assigns to response positions 0..len(forced)-1, teacher-forced.

        Position 0 comes from the prefill's last logits; the rest from one forward of forced[:-1].
        """
        rows = [F.log_softmax(logits_last, -1)]
        if len(forced) > 1:
            out = forward_with_cache(
                self.pair.tgt, cache, torch.tensor([forced[:-1]], device=self.dev), past_len=past_len
            )
            rows.append(F.log_softmax(out.logits[0].float(), -1))
        return torch.cat([r.reshape(-1, rows[0].shape[-1]) for r in rows])[: len(forced)]

    # ---- the conditions --------------------------------------------------------------------

    @torch.no_grad()
    def build_target_cache(
        self,
        condition: str,
        hist_ids: list[int],
        prompt_ids: list[int],
        src_cache,
        conv: Conversation,
        turn_idx: int,
        history: list[dict],
        tgt_history_cache=None,
        summary: tuple[str, float] | None = None,
    ):
        """Give the target the history under `condition`, then prefill the new prompt tokens.

        `summary` is `text`'s (summary, summarise_ms) when the caller already has it: the
        summariser decodes for a second or more, so it is run once per turn, not once per repeat.

        Returns (logits_last, cache, past_len_after, timings, summary_tokens, prefill_tokens).
        `ttft_ms` is finished by the caller once the first token is sampled.
        """
        H = len(hist_ids)
        tgt = self.pair.load("tgt")
        translate_ms = 0.0
        summary_tokens = None

        if condition == "warm":
            # The target already holds this history, so acquiring that cache is NOT part of the
            # cost: the caller builds it outside the timed region, exactly as a serving system
            # would already have it resident. Warm therefore prefills the prompt only.
            if tgt_history_cache is None:
                raise RuntimeError("condition='warm' needs the target's own history cache")
            logits, cache, prefill_ms = self._prefill(tgt, prompt_ids, cache=tgt_history_cache, past_len=H)
            return (
                logits,
                cache,
                H + len(prompt_ids),
                (translate_ms, prefill_ms),
                summary_tokens,
                len(prompt_ids),
            )

        m = CONDITION_RE.match(condition)
        kind = m.group("kind") if m and m.group("kind") else condition

        if kind == "resume":
            # The target served an earlier turn, so it still holds a VALID prefix; only the gap
            # since then is prefilled. A prefix cache is exactly correct in a causal model, so
            # this is lossless -- the saving is pure cost. The prefix is handed in already
            # cropped (built outside the timed region, as a serving system would have it).
            if tgt_history_cache is None:
                raise RuntimeError(f"condition={condition!r} needs the target's retained prefix")
            n_warm = _resume_prefix_len(H, int(m.group("n")))
            tail = hist_ids[n_warm:] + prompt_ids
            logits, cache, prefill_ms = self._prefill(tgt, tail, cache=tgt_history_cache, past_len=n_warm)
            return (logits, cache, n_warm + len(tail), (translate_ms, prefill_ms), summary_tokens, len(tail))

        if condition == "cold":
            logits, cache, prefill_ms = self._prefill(tgt, hist_ids + prompt_ids)
            return (
                logits,
                cache,
                H + len(prompt_ids),
                (translate_ms, prefill_ms),
                summary_tokens,
                H + len(prompt_ids),
            )

        if condition == "nohist":
            # The floor: exactly what turn 0 looks like, but at this turn -- system message plus
            # this user message, no earlier turns. Cold-prefilled; nothing is handed over.
            ids = self.chat_ids(conv.prompt_messages(turn_idx, []), add_generation_prompt=True)
            logits, cache, prefill_ms = self._prefill(tgt, ids)
            return (logits, cache, len(ids), (translate_ms, prefill_ms), summary_tokens, len(ids))

        if condition == "text":
            summary_text, translate_ms = summary if summary is not None else self.timed_summary(conv, history)
            msgs = [
                {
                    "role": "system",
                    "content": ((conv.system + "\n\n") if conv.system else "")
                    + "Summary of the conversation so far:\n"
                    + summary_text,
                },
                conv.user_turns[turn_idx],
            ]
            ids = self.chat_ids(msgs, add_generation_prompt=True)
            summary_tokens = len(self.pair.tok(summary_text)["input_ids"])
            logits, cache, prefill_ms = self._prefill(tgt, ids)
            return (logits, cache, len(ids), (translate_ms, prefill_ms), summary_tokens, len(ids))

        if self.tr is None:
            raise RuntimeError(f"condition {condition!r} needs a translator; pass --translator")

        if m and m.group("seg"):
            # recompute_S: WHICH part to rebuild, where hybrid_N asks how much. Translate the whole
            # history and give the target back the spans of segment S to compute itself, in order;
            # everything else keeps the translated KV from the source's own pass.
            spans = self.segment_spans(conv, hist_ids, history, m.group("seg"), turn_idx, src_cache)
            if self.single_pass_rebuild:
                logits, cache, translate_ms, prefill_ms = self.rebuild_one_pass(
                    src_cache, conv, hist_ids, spans, prompt_ids
                )
                return (
                    logits,
                    cache,
                    H + len(prompt_ids),
                    (translate_ms, prefill_ms),
                    summary_tokens,
                    sum(b - a for a, b in spans) + len(prompt_ids),
                )
            cache, translate_ms, rebuild_ms = self.rebuild_spans(src_cache, conv, hist_ids, spans)
            logits, cache, prompt_ms = self._prefill(tgt, prompt_ids, cache=cache, past_len=H)
            return (
                logits,
                cache,
                H + len(prompt_ids),
                (translate_ms, rebuild_ms + prompt_ms),
                summary_tokens,
                sum(b - a for a, b in spans) + len(prompt_ids),
            )

        n_cold = int(m.group("n")) if m and m.group("n") else 0
        n_translate = max(H - n_cold, 0)
        if n_translate == 0:
            raise RuntimeError(
                f"{conv.conv_id} turn {turn_idx}: {condition} would cold-prefill the whole "
                f"{H}-token history, which is just 'cold'. Skip this condition for short histories."
            )
        cache = self.tr.apply(src_cache, n_tokens=n_translate)
        translate_ms = float(self.tr.last_translate_ms or 0.0)
        # Resident shared prefix: a copy from a cache the target already holds, which a serving
        # system would not make at all, so it is not part of this handoff's cost. It runs inside
        # the caller's TTFT clock, so it is timed here and `_one` takes it back out (it was being
        # charged: ~3 ms per record on the H200, plus the prefix's own prefill on first use).
        if self.dev.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        self.splice_shared_prefix(cache, conv, hist_ids, n_translate)
        if self.dev.type == "cuda":
            torch.cuda.synchronize()
        self.last_resident_ms = (time.perf_counter() - t0) * 1e3
        tail = hist_ids[n_translate:] + prompt_ids
        logits, cache, prefill_ms = self._prefill(tgt, tail, cache=cache, past_len=n_translate)
        return (logits, cache, n_translate + len(tail), (translate_ms, prefill_ms), summary_tokens, len(tail))

    def timed_summary(self, conv: Conversation, history: list[dict]) -> tuple[str, float]:
        """(summary, wall ms). The `text` handoff's `translate_ms`."""
        if self.dev.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        text = self.summarise(conv, history)
        if self.dev.type == "cuda":
            torch.cuda.synchronize()
        return text, (time.perf_counter() - t0) * 1e3

    @torch.no_grad()
    def summarise(self, conv: Conversation, history: list[dict]) -> str:
        """The source model summarises the history -- the `text` handoff."""
        msgs = [*history, {"role": "user", "content": SUMMARY_INSTRUCTION}]
        ids = self.chat_ids(msgs, add_generation_prompt=True)
        logits, cache, _ = self._prefill(self.pair.load("src"), ids)
        _, text = self._greedy(self.pair.src, logits, cache, len(ids), self.max_summary_tokens)
        del cache
        return text

    @torch.no_grad()
    def probe(self, src_cache, n_tokens: int) -> dict[str, float]:
        """Cache-geometry probes: translated vs. true target KV over the last `probe_positions`.

        Cheap predictor inputs (`rel_l2_64`, `cos_64`), computed from the caches the run already
        has. They say how far the translated cache sits from the target's own, which is the signal
        predict/ is meant to learn from.
        """
        if self.tr is None or n_tokens == 0:
            return {}
        n = min(self.probe_positions, n_tokens)
        translated = self.tr.apply(src_cache, n_tokens=n_tokens)
        rel, cos = [], []
        from kvtransfer.hf import cache_layer

        for li in range(self.tr.tgt_spec.n_layers):
            kt, vt = (t[:, :, -n:].float() for t in cache_layer(translated, li))
            kr, vr = (t[:, :, -n:].float() for t in cache_layer(self._true_cache, li))
            for a, b in ((kt, kr), (vt, vr)):
                rel.append(
                    (torch.linalg.vector_norm(a - b) / torch.linalg.vector_norm(b).clamp_min(1e-9)).item()
                )
                cos.append(
                    F.cosine_similarity(a.reshape(-1, a.shape[-1]), b.reshape(-1, b.shape[-1]), dim=-1)
                    .mean()
                    .item()
                )
        del translated
        return {
            f"rel_l2_{self.probe_positions}": float(sum(rel) / len(rel)),
            f"cos_{self.probe_positions}": float(sum(cos) / len(cos)),
        }

    @torch.no_grad()
    def tail_probe(self, src_cache, conv: Conversation, hist_ids: list[int]) -> dict[str, float]:
        """DEPLOYABLE cache probe (plan item B1; Exp 3b's tail probe), for `features`.

        `probe()` above compares the translated cache with the target's own cache, which costs a
        full cold prefill -- the thing a handoff exists to avoid -- so it is only an upper bound.
        This one uses nothing a router lacks at switch time: translate the history (as
        `translated` does), keep the first H - P positions, let the target prefill the last P
        history tokens on top of them (exactly `hybrid_P`'s work, reusable if the router then picks
        hybrid_P), and compare the target's own KV at those P positions with the translated KV
        there. A large mismatch says the translation is off on THIS history.

        Returns, with P = `probe_positions`:
          tail_rel_l2_P  mean per-token, per-head relative L2 of translated vs recomputed K and V
          tail_cos_P     mean per-token, per-head cosine, same pairs
          tail_nll_P     the target's mean NLL of tail tokens 2..P given the translated prefix
          probe_cost_ms  wall time of the whole probe (translate + P-token prefill): the price a
                         router pays for these signals, kept out of every handoff's TTFT
        Both caches get the resident shared prefix spliced in, as the translating handoffs do. Keys
        are compared after RoPE at the same positions, where the rotation is the same orthogonal
        map on both sides, so norms and cosines equal their RoPE-stripped values. Empty when there
        is no translator or the history is too short to leave a prefix.
        """
        H, n = len(hist_ids), self.probe_positions
        if self.tr is None or H - n < 1:
            return {}
        if self.dev.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        translated = self.tr.apply(src_cache, n_tokens=H)
        self.splice_shared_prefix(translated, conv, hist_ids, H)
        prefix = self._prefix_copy(translated, H - n)
        out = forward_with_cache(
            self.pair.tgt, prefix, torch.tensor([hist_ids[H - n :]], device=self.dev), past_len=H - n
        )
        if self.dev.type == "cuda":
            torch.cuda.synchronize()
        cost_ms = (time.perf_counter() - t0) * 1e3

        rel, cos = [], []
        for li in range(cache_num_layers(translated)):
            for a, b in zip(cache_layer(translated, li), cache_layer(out.past_key_values, li), strict=True):
                a, b = a[:, :, H - n : H].float(), b[:, :, H - n : H].float()
                rel.append(
                    (
                        torch.linalg.vector_norm(a - b, dim=-1)
                        / torch.linalg.vector_norm(b, dim=-1).clamp_min(1e-9)
                    )
                    .mean()
                    .item()
                )
                cos.append(F.cosine_similarity(a, b, dim=-1).mean().item())
        logp = F.log_softmax(out.logits[0, :-1].float(), -1)
        tail = torch.tensor(hist_ids[H - n + 1 :], device=logp.device)
        nll = float(-logp.gather(-1, tail[:, None]).mean()) if len(tail) else math.nan
        del translated, prefix, out
        return {
            f"tail_rel_l2_{n}": float(sum(rel) / len(rel)),
            f"tail_cos_{n}": float(sum(cos) / len(cos)),
            f"tail_nll_{n}": nll,
            "probe_cost_ms": cost_ms,
        }

    # ---- one turn, all conditions ----------------------------------------------------------

    @torch.no_grad()
    def run_turn(
        self,
        conv: Conversation,
        turn_idx: int,
        history: list[dict],
        conditions: list[str],
        scorer,
        seed: int,
        sha: str,
        want: set[str],
        with_probe: bool = True,
        rollout_answer: str | None = None,
    ) -> list[TurnRecord]:
        """Every condition in `conditions` for one turn. `want` is the subset still missing on disk;
        `cold` is always computed because the KL reference comes from it."""
        hist_ids, prompt_ids = self.split_prompt(conv, turn_idx, history)
        if self.max_history_tokens and len(hist_ids) > self.max_history_tokens:
            log.info(
                "[skip] %s turn %d: history %d > max_history_tokens", conv.conv_id, turn_idx, len(hist_ids)
            )
            return []
        H = len(hist_ids)
        gold_ids = self.gold_ids(conv, turn_idx, history)

        # Establish the reference score first, so every condition below is judged against a
        # baseline that was fixed before any of them ran. None on an escalation, where cold is it.
        ref_score = self._reference_score(conv, turn_idx, history, scorer, rollout_answer)

        needs_translation = any(is_translating_condition(c) for c in conditions)
        needs_tgt_cache = "warm" in conditions or (with_probe and needs_translation)

        # the source's cache for exactly this history: re-prefilled rather than carried forward, so
        # the cache provably covers hist_ids and nothing else
        src_cache = None
        if needs_translation:
            _, src_cache, _ = self._prefill(self.pair.load("src"), hist_ids)
            src_cache = crop_cache(src_cache, H)
            if self.tr is not None and self.tr.src_codec is None:
                self.tr.bind(self.pair)

        # the target's own cache over this history: warm's starting point, and the probes' ground
        # truth. Built OUTSIDE any timed region -- warm does not pay for it.
        tgt_cache = None
        if needs_tgt_cache:
            _, tgt_cache, _ = self._prefill(self.pair.load("tgt"), hist_ids)
            tgt_cache = crop_cache(tgt_cache, H)

        # cold first: it defines the token sequence and the score every other condition is judged on
        cold_rec, cold_ids, cold_logp = self._one(
            conv,
            turn_idx,
            history,
            "cold",
            hist_ids,
            prompt_ids,
            src_cache,
            scorer,
            seed,
            sha,
            None,
            None,
            gold_ids=gold_ids,
        )

        # Deployable switch-time signals, the same for every condition at this turn: a router has
        # them before it picks one. Computed after cold, so cold's TTFT never includes them.
        tail_feats = (
            self.tail_probe(src_cache, conv, hist_ids)
            if with_probe and needs_translation and self.tr is not None
            else {}
        )
        cold_rec = TurnRecord(**{**cold_rec.model_dump(), "features": {**cold_rec.features, **tail_feats}})
        recs = [cold_rec]

        probe_feats = {}
        if with_probe and needs_translation and self.tr is not None and tgt_cache is not None:
            self._true_cache = tgt_cache
            try:
                probe_feats = self.probe(src_cache, H)
            finally:
                del self._true_cache

        for cond in conditions:
            if cond == "cold" or cond not in want:
                continue
            try:
                # warm / resume_N start from a cache the target already holds. `_one` asks for a
                # fresh copy before each timed repeat, BEFORE the timer starts: in deployment the
                # model already holds it, so copying it must not be charged to this turn.
                make_start = None
                if cond == "warm":
                    make_start = partial(self._prefix_copy, tgt_cache, H)
                elif cond.startswith("resume_"):
                    n_warm = _resume_prefix_len(H, int(cond.split("_")[1]))
                    make_start = partial(self._prefix_copy, tgt_cache, n_warm)
                rec, _, _ = self._one(
                    conv,
                    turn_idx,
                    history,
                    cond,
                    hist_ids,
                    prompt_ids,
                    src_cache,
                    scorer,
                    seed,
                    sha,
                    cold_ids,
                    cold_logp,
                    probe_feats,
                    make_start=make_start,
                    gold_ids=gold_ids,
                    extra_features=tail_feats,
                )
            except RuntimeError as e:
                log.warning("[skip] %s turn %d %s: %s", conv.conv_id, turn_idx, cond, e)
                continue
            recs.append(rec)
        del src_cache, tgt_cache

        recs = self._apply_labels(recs, conv.benchmark, ref_score)
        return [r for r in recs if r.condition in want]

    @torch.no_grad()
    def _prefix_copy(self, cache, n_tokens: int):
        """An independent copy of the first `n_tokens` of a cache, so cropping it for one
        condition cannot disturb the cache the other conditions still need."""
        kvs = [
            (k[:, :, :n_tokens].clone(), v[:, :, :n_tokens].clone())
            for k, v in cache_to_list(cache, clone=False)
        ]
        return list_to_cache(kvs, self.pair.tgt)

    @torch.no_grad()
    def _prefix_copy_src(self, cache, n_tokens: int):
        """`_prefix_copy` of a SOURCE cache, rebuilt in the source model's cache layout."""
        kvs = [
            (k[:, :, :n_tokens].clone(), v[:, :, :n_tokens].clone())
            for k, v in cache_to_list(cache, clone=False)
        ]
        return list_to_cache(kvs, self.pair.src)

    @torch.no_grad()
    def _reference_score(
        self, conv: Conversation, turn_idx: int, history: list[dict], scorer, rollout_answer: str | None
    ):
        """The score `score_drop` is measured against, or None when cold is the reference.

        Escalating, cold on the target IS the ceiling, so nothing extra is needed. Downgrading, the
        ceiling is the stronger model's answer at this turn: free when that model is the one that
        rolled the history forward, one extra generation when it is not.
        """
        if self.direction != "down":
            return None
        if self.reference_role == self.rollout_role and rollout_answer is not None:
            return scorer(conv, turn_idx, rollout_answer)
        hist_ids, prompt_ids = self.split_prompt(conv, turn_idx, history)
        model = self.pair.load(self.reference_role)
        logits, cache, _ = self._prefill(model, hist_ids + prompt_ids)
        _, text = self._greedy(model, logits, cache, len(hist_ids) + len(prompt_ids), self.max_new_tokens)
        del cache
        return scorer(conv, turn_idx, text)

    def _apply_labels(
        self, recs: list[TurnRecord], benchmark: str, ref_score: float | None = None
    ) -> list[TurnRecord]:
        """Fill score_drop / score_reference / is_safe / label_rule once this turn's reference
        score is known.

        Rebuilt through the model rather than assigned, so the schema's validators run on the
        labelled record too.
        """
        if self.direction == "down" and ref_score is not None:
            # Every condition, cold included, is judged against the stronger model. Cold's own
            # drop is then the pure capability cost of being on the smaller model.
            reference, base = self.reference_slug, ref_score
        else:
            cold = next((r for r in recs if r.condition == "cold"), None)
            reference, base = "cold", (cold.task_score if cold is not None else None)

        cold_rec = next((r for r in recs if r.condition == "cold"), None)
        cold_nll = cold_rec.nll_gold if cold_rec is not None else None

        out = []
        for r in recs:
            is_reference_row = reference == "cold" and r.condition == "cold"
            if r.condition == "cold":
                d_nll = None if r.nll_gold is None else 0.0
            elif r.nll_gold is None or cold_nll is None:
                d_nll = None
            else:
                d_nll = r.nll_gold - cold_nll
            drop = None if is_reference_row else score_drop(base, r.task_score)
            safe, rule = self.safety.label(benchmark, drop, r.kl_cold_vs_cond, is_cold=is_reference_row)
            out.append(
                TurnRecord(
                    **{
                        **r.model_dump(),
                        "score_drop": drop,
                        "score_reference": None if drop is None else reference,
                        "is_safe": safe,
                        "label_rule": rule,
                        "delta_nll_gold": d_nll,
                    }
                )
            )
        return out

    @torch.no_grad()
    def _one(
        self,
        conv,
        turn_idx,
        history,
        cond,
        hist_ids,
        prompt_ids,
        src_cache,
        scorer,
        seed,
        sha,
        cold_ids,
        cold_logp,
        probe_feats=None,
        make_start=None,
        gold_ids=None,
        extra_features=None,
    ):
        """One condition at one turn: time the handoff, then decode and score it once.

        `make_start()` returns a fresh copy of the cache `warm` / `resume_N` start from; it is
        called before every timed repeat because the prefill appends to that cache in place.
        """
        H = len(hist_ids)
        # `text`: summarise once. Its wall time is seconds of decoding, so one reading is already
        # precise, and repeating it would multiply the cost of the whole pass.
        summary = self.timed_summary(conv, history) if cond == "text" else None

        samples: list[tuple[float, float, float]] = []
        logits = cache = None
        for rep in range(self.timing_warmup + self.timing_repeats):
            del logits, cache  # free the previous repeat's cache before building the next
            start = make_start() if make_start is not None else None
            self.last_resident_ms = 0.0  # set by build_target_cache when it splices a resident prefix
            if self.dev.type == "cuda":
                torch.cuda.synchronize()
            t_start = time.perf_counter()
            logits, cache, past_len, (translate_ms, prefill_ms), _summary_tokens, prefill_tokens = (
                self.build_target_cache(
                    cond,
                    hist_ids,
                    prompt_ids,
                    src_cache,
                    conv,
                    turn_idx,
                    history,
                    tgt_history_cache=start,
                    summary=summary,
                )
            )
            first = int(logits.argmax())  # the first response token exists here
            if self.dev.type == "cuda":
                torch.cuda.synchronize()
            wall_ms = (time.perf_counter() - t_start) * 1e3 - self.last_resident_ms
            if summary is not None:
                wall_ms += summary[1]  # the summariser ran before the loop; it is part of TTFT
            if rep >= self.timing_warmup:
                samples.append((wall_ms, translate_ms, prefill_ms))
            del start
        # each component's own median: they are separate measurements of separate things
        ttft_ms, translate_ms, prefill_ms = (statistics.median(x) for x in zip(*samples, strict=True))
        extra = dict(extra_features or {})
        m = CONDITION_RE.match(cond)
        if self.include_selector_time and m and m.group("seg"):
            # the selection ran once, in the first (warm-up) repeat; charge only the selector's own
            # compute to every timed one. The whole computation is recorded, never added to TTFT.
            key = (conv.conv_id, len(hist_ids), turn_idx, m.group("seg"), self.shared_prefix_resident)
            sel_ms = float(self._selector_core_ms.get(key, 0.0))
            ttft_ms += sel_ms
            extra["selector_ms"] = sel_ms
            extra["selection_total_ms"] = float(self._selection_total_ms.get(key, 0.0))

        ids, text = self._greedy(self.pair.tgt, logits, cache, past_len, self.max_new_tokens)
        assert ids[0] == first

        # Generation appended to `cache`; the teacher-forced KL pass has to start from the prompt
        # prefix again, so crop back to past_len before re-using it.
        kl = None
        forced = (cold_ids or ids)[: self.kl_tokens]
        cache = crop_cache(cache, past_len)
        logp = self._forced_logprobs(cache, past_len, logits, forced)
        if cond == "cold":
            cold_logp_out, kl = logp, 0.0
        else:
            cold_logp_out = cold_logp
            if cold_logp is not None:
                n = min(len(forced), cold_logp.shape[0], logp.shape[0])
                p = cold_logp[:n].exp()
                kl = float((p * (cold_logp[:n] - logp[:n])).sum(-1).mean())
                kl = _clamp_kl(kl, cond, conv.conv_id, turn_idx)

        # NLL of the benchmark's gold answer from the same starting state. The KL pass appended
        # forced tokens to the cache, so crop back to the prompt again first. Outside the timed
        # region, like the KL pass: it measures quality, not cost.
        nll_gold = None
        if gold_ids:
            cache = crop_cache(cache, past_len)
            glp = self._forced_logprobs(cache, past_len, logits, gold_ids)
            idx = torch.tensor(gold_ids[: glp.shape[0]], device=glp.device)
            nll_gold = float(-glp.gather(-1, idx[:, None]).mean())
        del cache

        score = scorer(conv, turn_idx, text)
        rec = TurnRecord(
            conv_id=conv.conv_id,
            benchmark=conv.benchmark,
            turn_idx=turn_idx,
            task_type=conv.task_type,
            history_tokens=H,
            rollout=self.rollout,
            # the model that produced the history is the one a handoff would come FROM
            src_model=self.history_model_slug,
            tgt_model=self.pair.tgt_slug,
            condition=cond,
            translator=(self.tr.name if is_translating_condition(cond) else None),
            ttft_ms=ttft_ms,
            prefill_ms=prefill_ms,
            prefill_tokens=prefill_tokens,
            translate_ms=0.0 if cond in ("cold", "warm", "nohist") else translate_ms,
            output=text,
            task_score=score,
            kl_cold_vs_cond=kl,
            nll_ref=None,
            nll_gold=nll_gold,
            probe={} if cond == "nohist" else dict(probe_feats or {}),
            features={
                "history_tokens": float(H),
                "turn_idx": float(turn_idx),
                "prompt_tokens": float(len(prompt_ids)),
                **extra,
            },
            seed=seed,
            git_sha=sha,
        )
        return rec, (ids if cond == "cold" else None), cold_logp_out


# ------------------------------------------------------------------------------------------ main


def timing_from_config(cfg) -> tuple[int, int]:
    """(warmup, repeats) from the config's `timing:` block; a config without one is single-shot."""
    block = cfg.get("timing") or {}
    report = block.get("report", "median")
    if report != "median":
        raise SystemExit(f"timing.report={report!r} is not implemented; only 'median' is")
    return int(block.get("warmup", 0)), int(block.get("repeats", 1))


def timing_note(warmup: int, repeats: int) -> str:
    if repeats == 1 and warmup == 0:
        return "single shot, no warmup"
    return f"median of {repeats} after {warmup} warmup"


def check_xenc_ranker(ranker, benchmarks) -> None:
    """Refuse to start if the cross-encoder ranker has no model for a benchmark being labelled."""
    missing = sorted(set(benchmarks) - set(ranker.models))
    if missing:
        raise SystemExit(
            f"recompute_xenc: the xenc ranker has no model for {missing}; it has {sorted(ranker.models)}"
        )


def warm_xenc_ranker(ranker, path) -> None:
    """Load and run every model of the cross-encoder ranker once, before any labelling: a missing or
    broken model (an OSError from transformers, e.g. offline with no local copy) stops the shard here
    with a clear message instead of on its first xenc turn, and no lazy load or first CUDA kernel is
    charged to a timed turn's TTFT."""
    try:
        ranker.warm()
    except Exception as e:
        raise SystemExit(f"recompute_xenc: the xenc ranker at {path} cannot load its models: {e}") from e


def check_attn_ranker(ranker, benchmarks, src_n_layers: int, src_n_heads: int) -> None:
    """Refuse, before any labelling, a ranker that lacks one of the run's benchmarks or was fitted
    on attention of another width than the source model's layers x heads (e.g. on the 3B, for a
    *_down pair whose source is the 8B). SystemExit names what is wrong."""
    missing = [b for b in benchmarks if b not in ranker.models]
    if missing:
        raise SystemExit(
            f"recompute_attn: the attn ranker has no model for {missing}; it has {sorted(ranker.models)}"
        )
    want = int(src_n_layers) * int(src_n_heads)
    for b in benchmarks:
        got = ranker.n_features(b)
        if got != want:
            raise SystemExit(
                f"recompute_attn: the attn ranker for {b!r} was fitted on {got} attention features, but "
                f"the source model has {src_n_layers} layers x {src_n_heads} heads = {want}; refit it "
                "on this pair's source model"
            )


def iter_conversations(benchmarks, split, limit, jsonl_path=None):
    """Conversations from each configured benchmark, or from one local JSONL file.

    Split filtering happens centrally in `bench.base.load_benchmark`, from the committed
    `splits/<benchmark>.json`. A None split means every conversation, test included, and a
    benchmark with no split file is unfiltered -- pass `--split` for anything that tunes on its
    output.
    """
    sources = [("jsonl", {"path": jsonl_path})] if jsonl_path else [(n, {}) for n in benchmarks]
    for name, kw in sources:
        bench = load_benchmark(name, split=split, limit=limit, **kw)
        for conv in bench:
            yield conv, bench.scorer


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default="labels_primary")
    ap.add_argument(
        "--rollout",
        choices=("src", "tgt"),
        default="src",
        help="which model generates the history. src = escalation trajectory "
        "(cold/translated/text/hybrid_N/nohist). tgt = the target's own trajectory, "
        "which is the only place `warm` and the always-large baseline exist. "
        "Run both: the same turn's cold record on each bounds path-dependence.",
    )
    ap.add_argument("--split", default=None, help="override the config's split")
    ap.add_argument("--conditions", default=None, help="comma-separated; defaults to the config's")
    ap.add_argument("--translator", default=None, help="path to a fitted translator directory")
    ap.add_argument(
        "--translator-offload",
        action="store_true",
        help="keep the translator's weights in host RAM, streamed to the GPU a layer at a time. Exact, "
        "but translate_ms then includes the transfer: for a card where pair + translator do not fit "
        "(24 GB), never for timing runs. A property of the host, not of the experiment.",
    )
    ap.add_argument("--shard", default=None, metavar="i/n")
    ap.add_argument("--limit", type=int, default=None, help="max conversations per benchmark")
    ap.add_argument("--dry-run", action="store_true", help="5 conversations, short decodes, .dryrun output")
    ap.add_argument("--jsonl", default=None, help="use the jsonl bench adapter on this file")
    ap.add_argument("--kl-tokens", type=int, default=None, help="override the config's kl_tokens")
    ap.add_argument("--max-new-tokens", type=int, default=None)
    ap.add_argument("--no-probe", action="store_true")
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    cfg = load_config(args.config)
    requested = [c.strip() for c in (args.conditions or ",".join(cfg["conditions"])).split(",") if c.strip()]
    for c in requested:
        if not CONDITION_RE.match(c):
            raise SystemExit(f"invalid condition {c!r}")
    conditions = conditions_for_rollout(requested, args.rollout)
    dropped = [c for c in requested if c not in conditions]
    if dropped:
        log.info(
            "[config] rollout=%s: dropping %s (not defined on this trajectory; see ROLLOUT_CONDITIONS)",
            args.rollout,
            dropped,
        )
    safety = SafetyThresholds.from_config(cfg)
    log.info("[config] safety: %s", safety)

    warmup, repeats = timing_from_config(cfg)
    log.info("[config] timing: %s", timing_note(warmup, repeats))
    if warmup == 0 and torch.cuda.is_available():
        # Every turn's handoff has a sequence length the process has never run, and some kernels
        # pay a one-time cost per new shape (cuDNN SDPA builds an execution plan; ~35 ms on the
        # H200, more than the whole warm prefill). A serving system does not pay that per request.
        log.warning("[config] timing.warmup=0: every TTFT will include one-time per-shape costs")

    limit = 5 if args.dry_run else args.limit
    i, n = parse_shard(args.shard)
    base = Path(args.out) if args.out else cfg.out_path()
    # one file per rollout per shard; predict/ and route/ glob `labels_primary*.jsonl`
    base = base.with_suffix(f".{args.rollout}{base.suffix}")
    if args.dry_run:
        base = base.with_suffix(".dryrun" + base.suffix)
    out_path = shard_path(base, i, n)

    seed = int(cfg["seed"])
    torch.manual_seed(seed)
    sha = git_sha()
    meta = run_meta(
        f"{cfg.name}.yaml",
        cfg.sha256,
        seed,
        notes=f"rollout={args.rollout}; shard {i}/{n}; conditions {conditions}"
        + (
            "; recompute_S rebuilt in one forward pass (rebuild.single_pass)"
            if cfg.get_path("rebuild.single_pass", False)
            else ""
        )
        + (" (dry run)" if args.dry_run else "")
        + (
            "; translator offloaded to host RAM, translate_ms includes the transfer"
            if args.translator_offload
            else ""
        )
        + (
            "; shared system-prompt prefix resident on the target"
            if cfg.get("shared_prefix_resident")
            else ""
        )
        + f"; timing: {timing_note(warmup, repeats)}",
    )
    done = existing_keys([out_path])
    log.info("[run] %s | %d records already present | conditions %s", out_path, len(done), conditions)

    src_slug, tgt_slug = resolve_pair(cfg["pair"])
    pair = ModelPair(src_slug, tgt_slug)
    tr = None
    tr_path = args.translator or cfg.get("translator_ckpt")
    if any(is_translating_condition(c) for c in conditions):
        if not tr_path or not Path(tr_path).exists():
            raise SystemExit(f"conditions {conditions} need a fitted translator; {tr_path!r} not found")
        tr = RidgeTranslator.load(tr_path, device=pair.device, offload=args.translator_offload).bind(pair)
        log.info("[run] %s", tr.summary())

    evidence_model = None
    if any(needs_evidence_model(c) for c in conditions):
        from kvroute.predict.evidence_model import DEFAULT_PATH, EvidenceModel

        em_path = cfg.get_path("evidence_model.path", DEFAULT_PATH)
        if not Path(em_path).exists():
            raise SystemExit(
                f"recompute_predicted needs the evidence model at {em_path!r}; fit it with "
                "python -m kvroute.predict.evidence_model fit"
            )
        evidence_model = EvidenceModel.load(em_path)
        log.info("[run] evidence model from %s (%s)", em_path, evidence_model.meta)
    attn_ranker = None
    if any("attn" in c.split("_") for c in conditions):
        from kvroute.predict.attn_ranker import DEFAULT_PATH as AR_PATH
        from kvroute.predict.attn_ranker import AttnRanker

        ar_path = cfg.get_path("attn_ranker.path", AR_PATH)
        if not Path(ar_path).exists():
            raise SystemExit(
                f"recompute_attn needs the ranker at {ar_path!r}; fit it with "
                "python -m kvroute.predict.attn_ranker fit"
            )
        attn_ranker = AttnRanker.load(ar_path)
        log.info("[run] attn ranker from %s (%s)", ar_path, attn_ranker.meta)
        src_cfg = pair.load("src").config  # already loaded by ModelPair; idempotent
        src_cfg = getattr(src_cfg, "text_config", None) or src_cfg
        check_attn_ranker(
            attn_ranker, cfg["benchmarks"], src_cfg.num_hidden_layers, src_cfg.num_attention_heads
        )
    xenc_ranker = None
    if any(needs_xenc_ranker(c) for c in conditions):
        from kvroute.predict.xenc_ranker import DEFAULT_PATH as XR_PATH
        from kvroute.predict.xenc_ranker import XencRanker

        xr_path = cfg.get_path("xenc_ranker.path", XR_PATH)
        if not Path(xr_path).exists():
            raise SystemExit(
                f"recompute_xenc needs the ranker at {xr_path!r}; fit it with "
                "python -m kvroute.predict.xenc_ranker fit"
            )
        xenc_ranker = XencRanker.load(xr_path)
        log.info("[run] xenc ranker from %s (%s)", xr_path, xenc_ranker.meta)
        check_xenc_ranker(xenc_ranker, cfg["benchmarks"])
        warm_xenc_ranker(xenc_ranker, xr_path)
        log.info("[run] xenc ranker warmed (dense %s; cross-encoders loaded)", xenc_ranker.dense)
    rare_basis = None
    if any("rare" in c.split("_") for c in conditions):
        from kvroute.translate.rare import basis_exists, calib_mode, load_bases

        basis_dir = cfg.get_path("rare.basis")
        if not basis_dir or not basis_exists(cfg, basis_dir):
            raise SystemExit(
                f"recompute_rare needs RaReCache's basis at rare.basis ({basis_dir!r}, "
                f"calib {calib_mode(cfg)}); fit it with python -m kvroute.translate.rare --config {cfg.name}"
            )
        rare_basis = load_bases(cfg, basis_dir, device=pair.device)
        log.info("[run] RaReCache basis (calib %s) from %s", calib_mode(cfg), basis_dir)

    runner = LabelRunner(
        pair,
        tr,
        max_new_tokens=args.max_new_tokens
        or (64 if args.dry_run else cfg.get_path("decode.max_new_tokens", 512)),
        kl_tokens=args.kl_tokens or cfg.get("kl_tokens", 64),
        gold_tokens=cfg.get("gold_tokens", 128),
        probe_positions=cfg.get_path("probes.positions", 64),
        max_history_tokens=cfg.get("max_history_tokens"),
        rollout=args.rollout,
        safety=safety,
        shared_prefix_resident=bool(cfg.get("shared_prefix_resident", False)),
        timing_warmup=warmup,
        timing_repeats=repeats,
        retrieval_tokens=int(cfg.get_path("selector.tokens", cfg.get_path("retrieval.tokens", 64))),
        selector_fraction=cfg.get_path("selector.fraction"),
        rare_basis=rare_basis,
        evidence_model=evidence_model,
        single_pass_rebuild=bool(cfg.get_path("rebuild.single_pass", False)),
        attn_ranker=attn_ranker,
        date_string=cfg.get("date_string"),
        include_selector_time=bool(cfg.get_path("timing.include_selector", False)),
        xenc_ranker=xenc_ranker,
        precise_top_units=int(cfg.get_path("precise.top_units", 2)),
        precise_recent_tokens=int(cfg.get_path("precise.recent_tokens", 64)),
    )

    n_conv = n_rec = 0
    with JsonlWriter(out_path, meta) as w:
        for conv, scorer in iter_conversations(cfg["benchmarks"], args.split, limit, args.jsonl):
            if shard_of(conv.conv_id, n) != i:
                continue
            n_conv += 1
            history: list[dict] = []
            for t in range(conv.n_turns):
                # The rollout model answers first: its answer extends the history either way, and
                # on a downgrade it is also the reference `score_drop` is measured against.
                answer = runner.rollout_turn(conv, t, history)
                if t >= 1:
                    want = {
                        c
                        for c in conditions
                        if (conv.benchmark, conv.conv_id, t, c, args.rollout) not in done
                    }
                    if want:
                        for rec in runner.run_turn(
                            conv,
                            t,
                            history,
                            conditions,
                            scorer,
                            seed,
                            sha,
                            want,
                            with_probe=not args.no_probe,
                            rollout_answer=answer,
                        ):
                            w.write(rec)
                            n_rec += 1
                    else:
                        log.info("[skip] %s turn %d: all conditions present", conv.conv_id, t)
                history = [*history, conv.user_turns[t], {"role": "assistant", "content": answer}]
            log.info("[run] %s: %d turns, %d records so far", conv.conv_id, conv.n_turns, n_rec)
    log.info("[done] %d conversations, %d new records -> %s", n_conv, n_rec, out_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
