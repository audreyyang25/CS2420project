"""Canonical record types for kvroute.

`TurnRecord` is the unit of data in this project: one conversation x turn x condition, one JSONL
line. Every stage reads and writes it:

    bench/      benchmark adapters -> conversations
    translate/  fits and applies the ridge translator
    labels/     runs each condition per turn, writes TurnRecords (the ground truth)
    predict/    reads them, fits the per-turn safety predictor on features + probes
    route/      replays them to score policies, then runs the winner live
    figures/    reads them and nothing else

`RunMeta` is the provenance header each output file carries; `TurnRecord` also carries `seed` and
`git_sha` per line, so a record stays traceable after records from several runs are concatenated.

Nothing here computes anything: these are declarative models with validation only.
"""

from __future__ import annotations

import re
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

# ------------------------------------------------------------------------------------ conditions

CONDITION_RE = re.compile(
    r"^(?:warm|cold|translated|text|nohist"
    r"|(?P<kind>hybrid|resume)_(?P<n>[1-9][0-9]*)"
    r"|recompute_(?P<seg>[a-z]+[0-9]*(?:_[a-z]+[0-9]*)*))$"
)
"""Allowed values of `TurnRecord.condition`, the handoff used to give the target model the history.

warm        target already holds the history in its own KV cache (no transfer, no prefill)
cold        target re-prefills the full history from tokens -- the quality reference
translated  source KV cache mapped into the target's by the ridge translator
text        source model summarises the history; target cold-prefills the summary
nohist      the quality FLOOR: the target gets the system message and this turn's user message
            only, none of the earlier turns. Not a handoff the router chooses -- it is the
            reference that says how much the history is worth at this turn, so a handoff's
            quality can be reported as the share of the nohist -> cold gap it closes. On CoQA /
            QuAC the passage sits in the system message, so this is "passage + question".
hybrid_N    translate the prefix, cold-prefill the last N tokens (e.g. "hybrid_64")
resume_N    switch to a model that served an EARLIER turn, so it still holds a valid cache prefix
            and only the N-token gap since then is cold-prefilled (e.g. "resume_256")
recompute_S translate the history, but let the target recompute segment S of it, keeping the
            translated cache after S (added 2026-11-29). `hybrid_N` asks HOW MUCH to rebuild;
            this asks WHICH PART. S is `system` (the conversation-specific system message: CoQA's
            passage, ConvFinQA's report), `dialogue` (every earlier turn), a segment the adapter
            declares in `conv.meta["segments"]` (ConvFinQA: pretext, table, posttext), or one of
            the parts scattered through the dialogue: `questions` (the text of every user turn),
            `answers` (of every assistant turn), `special` (the chat template's special tokens).
            Added 2026-11-30, from the benchmarks' human annotations: `evidence` (the document
            spans annotated as supporting THIS turn's answer: CoQA's rationale, QuAC's span,
            ConvFinQA's gold sentences and table rows), `decoy` (as many spans of the same
            lengths, placed at random elsewhere in the document: evidence's floor) and `recent`
            (the same number of tokens at the end of the history: evidence's recency rival).
            Parts joined by `_` are their union: `recompute_evidence_dialogue`.
            A part may end in a number, its parameter (added 2026-12-01): `split25` spends one
            token budget on the special tokens, then 25% of it on the most recent tokens, then the
            learned ranker's evidence. A part must start with a letter: `evidence_64` is invalid.
            labels/run.py's `segment_spans` turns S into history positions.

`N` is carried in the string, as in the turn-record schema, and read back via `.gap_n`; `S` via
`.segment`.

`resume_N` is lossless. A prefix cache is exactly correct in a causal model -- a token's KV depends
only on tokens before it -- so resuming gives the same distribution as `cold` at a fraction of the
cost. It is therefore a COST condition, not a quality one: what the router needs to know is whether
that cache is still resident, which is a serving-system assumption, not a model property.
`warm` is the N = 0 case of it.
"""

BASE_CONDITIONS = ("warm", "cold", "translated", "text", "nohist")
TRANSLATING_CONDITIONS = ("translated",)  # plus every hybrid_N and recompute_S: is_translating_condition
SAME_MODEL_CONDITIONS = ("warm",)  # plus every resume_N: the target reuses its OWN cache
REFERENCE_CONDITIONS = ("nohist",)
"""Labelled for comparison only, never offered to the router: route/table.py skips them, and
predict/ never fits them (its LOSSY_KINDS do not list them)."""


def is_translating_condition(condition: str) -> bool:
    """True for the conditions that hand over a translated cache: `translated`, every `hybrid_N` and
    every `recompute_S`. The one place that says so -- labels/ and route/ ask here rather than
    matching prefixes themselves, so a new translating condition cannot be missed by one stage."""
    m = CONDITION_RE.match(condition)
    if condition in TRANSLATING_CONDITIONS:
        return True
    return bool(m and (m.group("kind") == "hybrid" or m.group("seg")))


# ---------------------------------------------------------------------------------------- models

MODEL_SLUGS: dict[str, str] = {
    # slug -> HF id. Slugs are what goes in src_model / tgt_model.
    "llama-3.2-3b": "meta-llama/Llama-3.2-3B-Instruct",
    "llama-3.1-8b": "meta-llama/Llama-3.1-8B-Instruct",
    "llama-3.1-70b": "RedHatAI/Meta-Llama-3.1-70B-Instruct-FP8",
}
"""The 70B is FP8 (weights; RedHatAI's compressed-tensors build), and that must be flagged wherever
its numbers appear. Decided 2026-11-20: the secondary pair stays inside Llama 3.1 (same tokenizer,
same RoPE scaling as the 8B) instead of crossing to Llama 3 70B, whose bf16 checkpoint (~140 GB)
was never staged and does not fit beside the 8B on one H200. `llama-3-70b` was dropped with it."""

MODEL_RANK: dict[str, int] = {
    # Capability order, used only to tell an escalation from a downgrade. Equal rank = same tier.
    "llama-3.2-3b": 2,
    "llama-3.1-8b": 3,
    "llama-3.1-70b": 4,
}

MODEL_PAIRS: dict[str, tuple[str, str]] = {
    # Escalation: a small model hands off to a larger one.
    "primary": ("llama-3.2-3b", "llama-3.1-8b"),  # matched-KV; exactly what Exp 3a measured
    "secondary": ("llama-3.1-8b", "llama-3.1-70b"),  # FP8 70B; the headline latency story
    # Downgrade: the router must also know when to switch BACK to a cheaper model. The ridge is
    # directional, so each of these needs its own fit.
    "primary_down": ("llama-3.1-8b", "llama-3.2-3b"),
    "secondary_down": ("llama-3.1-70b", "llama-3.1-8b"),
}

Rollout = Literal["src", "tgt", "live"]
"""Which model generated the assistant turns of the history this record's turn sits on.

src   the source model rolled the conversation forward and the target takes over at this turn.
      This is the escalation trajectory: cold / translated / text / hybrid_N live here,
      and so does the nohist floor.
tgt   the target generated its own history. The only trajectory on which `warm` can exist, and
      the one the always-large baseline needs. Comparing `cold` at the same turn across the two
      rollouts is how the path-dependence of the simulator gets bounded.

live  written by route/live.py: the history is whatever a routing policy's own choices produced,
      so several models may have written it. Never a label: `src_model` is the model that
      answered the previous turn (the target itself for `warm` / `resume_N`, as the schema
      requires), and labels/, predict/ and route/table.py skip these records.

It is part of `key`, so the passes never collide on resume.
"""

SPLITS = ("train", "dev", "test")
"""60/20/20 per benchmark, split by conversation. The conv_id lists live in splits/ and are
committed; `split` is deliberately absent from TurnRecord so there is one source of truth."""

NonNegFloat = Annotated[float, Field(ge=0.0)]
NonNegInt = Annotated[int, Field(ge=0)]

# ----------------------------------------------------------------------------------- provenance


class RunMeta(BaseModel):
    """Provenance header. Every output file records one of these: as its first JSONL line, or as
    the `meta` key of a JSON sidecar next to a CSV or PNG."""

    model_config = ConfigDict(extra="forbid")

    git_sha: str = Field(description="git rev-parse HEAD of the tree that produced the file")
    git_dirty: bool = Field(description="uncommitted changes present; flag such numbers in the paper")
    config_name: str = Field(description="configs/<name>.yaml that drove the run")
    config_sha256: str = Field(description="sha256 of the resolved config, after defaults are merged")
    seed: int = Field(description="master seed; all RNGs derive from it")
    created_utc: str = Field(description="ISO-8601 UTC timestamp")
    kvroute_version: str
    host: str | None = Field(default=None, description="pod id / hostname for GPU-bound runs")
    gpu: str | None = Field(default=None, description="e.g. 'NVIDIA H200'; None for CPU-only stages")
    notes: str | None = None


# ----------------------------------------------------------------------------------- turn record


class TurnRecord(BaseModel):
    """One conversation x turn x condition.

    A turn evaluated under five conditions yields five TurnRecords sharing
    (benchmark, conv_id, turn_idx). `cold` is the quality reference: it bounds quality from above
    at maximum cost, and its own `kl_cold_vs_cond` is 0. `warm` bounds cost from below and exists
    only when the target already served the previous turn.
    """

    model_config = ConfigDict(extra="forbid")

    # --- identity -------------------------------------------------------------------------
    conv_id: str = Field(description="e.g. 'bfcl_mt_0042'; stable across stages and splits")
    benchmark: str = Field(description="adapter that produced the conversation, e.g. 'bfcl_v4_mt'")
    turn_idx: NonNegInt = Field(description="0-based index of this turn within the conversation")
    task_type: str = Field(description="e.g. 'function_call'; benchmark-specific task family")
    history_tokens: NonNegInt = Field(description="tokens of conversation history before this turn")
    rollout: Rollout = Field(default="src", description="who generated the history; see `Rollout`")

    # --- condition ------------------------------------------------------------------------
    src_model: str | None = Field(
        default=None,
        description="slug of the model holding the incoming KV cache; None at turn 0 cold start",
    )
    tgt_model: str = Field(description="slug of the model that serves this turn")
    condition: str = Field(description="warm | cold | translated | text | nohist | hybrid_N | resume_N")
    translator: str | None = Field(
        default=None,
        description="translator id, e.g. 'ridge_k8'; set iff the condition translates",
    )

    # --- cost (milliseconds) --------------------------------------------------------------
    ttft_ms: NonNegFloat = Field(description="time to first token, the headline cost")
    prefill_ms: NonNegFloat = Field(
        default=0.0,
        description="time spent prefilling whatever tokens were NOT already in the cache. Always "
        "includes this turn's prompt, so even `warm` is non-zero -- warm's saving is that it "
        "prefills the prompt only, not the history.",
    )
    prefill_tokens: int | None = Field(
        default=None,
        ge=0,
        description="how many tokens that prefill covered. Lets route/ model cost in tokens rather "
        "than inferring it from milliseconds measured on one GPU.",
    )
    translate_ms: NonNegFloat = Field(
        default=0.0, description="translator or summariser time; 0 for warm and cold"
    )

    # --- outcome --------------------------------------------------------------------------
    output: str | None = Field(default=None, description="generated text for this turn")
    task_score: float | None = Field(
        default=None, description="benchmark score for this turn; scale is benchmark-specific"
    )
    kl_cold_vs_cond: NonNegFloat | None = Field(
        default=None, description="KL(cold || condition) on the next-token distribution"
    )
    nll_ref: float | None = Field(default=None, description="NLL of the reference continuation")
    nll_gold: NonNegFloat | None = Field(
        default=None,
        description="mean per-token NLL, under this condition, of the benchmark's GOLD answer "
        "(its tokens as an assistant turn, end-of-turn included), teacher-forced. KL asks 'does "
        "this condition think like cold?'; this asks 'how likely does it find the right answer?'. "
        "Absolute values are not comparable across turns or benchmarks -- a verbatim QuAC span is "
        "unlikely under any model. None when the turn has no gold answer.",
    )
    delta_nll_gold: float | None = Field(
        default=None,
        description="nll_gold(this) - nll_gold(cold), same (benchmark, conv_id, turn_idx, "
        "rollout). Positive: the handoff made the right answer less likely. Continuous like KL, "
        "anchored to correctness like score_drop. 0 for cold itself; references the condition's "
        "own target in both directions, as kl_cold_vs_cond does.",
    )
    score_drop: float | None = Field(
        default=None,
        description="reference_score - task_score(this). Unit-free by construction, so it is "
        "comparable across benchmarks in a way raw scores are not. None when either side went "
        "unscored. WHICH reference is named by `score_reference`.",
    )
    score_reference: str | None = Field(
        default=None,
        description="what `score_drop` is measured against. 'cold' = the cold record of the same "
        "(benchmark, conv_id, turn_idx, rollout), which is right for an ESCALATION: cold on the "
        "target is both the handoff reference and the quality ceiling. For a DOWNGRADE those come "
        "apart, so this is the slug of the strongest model available at that turn -- otherwise a "
        "downgrade would be scored 'safe' whenever the translation faithfully reproduced a worse "
        "answer. `kl_cold_vs_cond` always references the condition's own target.",
    )

    # --- predictor inputs -----------------------------------------------------------------
    probe: dict[str, float] = Field(
        default_factory=dict,
        description="cheap cache-geometry probes, e.g. {'rel_l2_64': 0.21, 'cos_64': 0.93}",
    )
    features: dict[str, float] = Field(
        default_factory=dict,
        description="other per-turn features for predict/. Must be computable BEFORE the router "
        "commits to the condition: a post-hoc quality signal in here is a leak, not a feature.",
    )

    # --- labels ---------------------------------------------------------------------------
    is_safe: bool | None = Field(
        default=None,
        description="derived label: this handoff did not cost us the turn. Written by labels/ from "
        "the config's `safety:` thresholds, predicted by predict/. None until labelled.",
    )
    label_rule: str | None = Field(
        default=None,
        description="how `is_safe` was derived, e.g. 'score_drop<=0.0 and kl<=0.05' or, when the "
        "benchmark scored nothing, 'kl<=0.05 (no task_score)'. Always set when is_safe is, so a "
        "row's label is never ambiguous and predict/ can filter on the rule it trusts.",
    )

    # --- provenance -----------------------------------------------------------------------
    seed: int
    git_sha: str

    # --- derived --------------------------------------------------------------------------

    @property
    def condition_kind(self) -> str:
        """'warm' | 'cold' | 'translated' | 'text' | 'nohist' | 'hybrid' | 'resume' | 'recompute'."""
        m = CONDITION_RE.match(self.condition)
        if m and m.group("kind"):
            return m.group("kind")
        return "recompute" if m and m.group("seg") else self.condition

    @property
    def segment(self) -> str | None:
        """The S of a recompute_S condition (`system`, `dialogue`, `table`, ...); None otherwise."""
        m = CONDITION_RE.match(self.condition)
        return m.group("seg") if m else None

    @property
    def gap_n(self) -> int | None:
        """The N of a hybrid_N or resume_N condition; None for the others."""
        m = CONDITION_RE.match(self.condition)
        n = m.group("n") if m else None
        return int(n) if n else None

    @property
    def hybrid_n(self) -> int | None:
        """Tokens cold-prefilled at the suffix, for a hybrid_N condition; None otherwise."""
        return self.gap_n if self.condition_kind == "hybrid" else None

    @property
    def resume_gap(self) -> int | None:
        """Tokens missing from the target's retained prefix, for a resume_N condition."""
        return self.gap_n if self.condition_kind == "resume" else None

    @property
    def reuses_own_cache(self) -> bool:
        """True for `warm` and every `resume_N`: the target continues from its OWN cache."""
        return self.condition in SAME_MODEL_CONDITIONS or self.condition_kind == "resume"

    @property
    def direction(self) -> str:
        """'up' (escalation), 'down' (downgrade) or 'same', from MODEL_RANK."""
        if self.src_model is None or self.src_model == self.tgt_model:
            return "same"
        rs, rt = MODEL_RANK.get(self.src_model, 0), MODEL_RANK.get(self.tgt_model, 0)
        return "up" if rt > rs else ("down" if rt < rs else "same")

    @property
    def is_translating(self) -> bool:
        """True for `translated`, every `hybrid_N` and every `recompute_S`: they use a translator."""
        return is_translating_condition(self.condition)

    @property
    def key(self) -> tuple[str, str, int, str, str]:
        """Identity: (benchmark, conv_id, turn_idx, condition, rollout)."""
        return (self.benchmark, self.conv_id, self.turn_idx, self.condition, self.rollout)

    # --- validation -----------------------------------------------------------------------

    @field_validator("condition")
    @classmethod
    def _check_condition(cls, v: str) -> str:
        if not CONDITION_RE.match(v):
            raise ValueError(
                f"condition must be one of {BASE_CONDITIONS}, 'hybrid_N' or 'resume_N' with N >= 1, "
                f"or 'recompute_S' with S lower-case letters (parts joined by '_'), got {v!r}"
            )
        return v

    @field_validator("src_model", "tgt_model")
    @classmethod
    def _check_model_slug(cls, v: str | None) -> str | None:
        if v is not None and v not in MODEL_SLUGS:
            raise ValueError(f"unknown model slug {v!r}; add it to schema.MODEL_SLUGS first")
        return v

    @model_validator(mode="after")
    def _check_condition_consistency(self) -> TurnRecord:
        if (self.is_translating or self.reuses_own_cache) and self.src_model is None:
            raise ValueError(f"condition={self.condition!r} requires src_model")
        if self.reuses_own_cache and self.src_model != self.tgt_model:
            raise ValueError(
                f"condition={self.condition!r} continues from the target's own cache, so src_model "
                f"must equal tgt_model; got {self.src_model!r} != {self.tgt_model!r}"
            )
        if self.is_translating and self.translator is None:
            raise ValueError(f"condition={self.condition!r} requires a translator id")
        if not self.is_translating and self.translator is not None:
            raise ValueError(
                f"translator is only meaningful for a translating condition, got {self.condition!r}"
            )
        if self.is_translating and self.src_model == self.tgt_model:
            raise ValueError(
                f"condition={self.condition!r} translates a cache from {self.src_model!r} into "
                f"itself, which is the identity: a translating condition needs two different models"
            )
        if (self.reuses_own_cache or self.condition in ("cold", "nohist")) and self.translate_ms != 0.0:
            raise ValueError(f"condition={self.condition!r} runs no translator: translate_ms must be 0")
        return self

    @model_validator(mode="after")
    def _check_cold_is_the_reference(self) -> TurnRecord:
        if self.condition == "cold":
            if self.kl_cold_vs_cond not in (None, 0.0):
                raise ValueError(
                    "condition='cold' is the reference distribution: kl_cold_vs_cond must be 0.0 or None"
                )
            if self.delta_nll_gold not in (None, 0.0):
                raise ValueError(
                    "condition='cold' is the reference distribution: delta_nll_gold must be 0.0 or None"
                )
            # Only when cold IS the reference. On a downgrade the reference is the stronger
            # model, and cold-on-the-smaller-model has a real, non-zero drop: that is precisely
            # the capability cost of switching down, separated from any handoff loss.
            if self.score_reference in (None, "cold") and self.score_drop not in (None, 0.0):
                raise ValueError(
                    "condition='cold' with score_reference='cold' is the reference: score_drop "
                    "must be 0.0 or None. For a downgrade, set score_reference to the stronger "
                    "model's slug."
                )
        return self

    @model_validator(mode="after")
    def _check_label_is_explained(self) -> TurnRecord:
        # A label whose rule is unknown cannot be trusted or filtered later.
        if (self.is_safe is None) != (self.label_rule is None):
            raise ValueError("is_safe and label_rule must be set together, or both left None")
        if self.score_drop is not None and self.score_reference is None:
            raise ValueError(
                "score_drop needs score_reference: a drop from an unnamed baseline "
                "cannot be compared with anything"
            )
        return self

    @model_validator(mode="after")
    def _check_turn0(self) -> TurnRecord:
        # Turn 0 has no history, so there is no cache to hand off.
        if self.turn_idx == 0 and self.condition != "cold":
            raise ValueError(
                f"turn_idx=0 has no history to hand off; condition must be 'cold', got {self.condition!r}"
            )
        if self.turn_idx == 0 and self.history_tokens != 0:
            raise ValueError(f"turn_idx=0 must have history_tokens=0, got {self.history_tokens}")
        return self
