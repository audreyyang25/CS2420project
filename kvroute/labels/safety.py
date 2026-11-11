"""Turning measured degradation into the `is_safe` label.

Design (CLAUDE.md > Labelling): absolute benchmark scores are not comparable -- one point of bfcl
and one point of mrcr are different things -- so nothing is normalised onto a common scale.
Instead the label is built from *degradation against the same-turn cold reference*, which is
unit-free by construction:

    score_drop = task_score(cold) - task_score(condition)
    is_safe    = score_drop <= eps  AND  kl_cold_vs_cond <= kappa

`eps` is per benchmark, because the scales differ. On a binary-scored benchmark score_drop lands in
{-1, 0, 1}, so it carries little gradation; KL is the continuous surrogate, which is exactly the
relationship exhibit T1 measures.

Every label records the rule that produced it (`TurnRecord.label_rule`), so a row whose benchmark
had no scorer is never silently mixed with one that did.
"""
from __future__ import annotations

from dataclasses import dataclass, field

COLD_RULE = "cold reference (trivially safe)"


@dataclass
class SafetyThresholds:
    """Read from a config's `safety:` block."""

    max_kl: float | None = None
    max_score_drop: float | None = 0.0
    per_benchmark: dict = field(default_factory=dict)

    @classmethod
    def from_config(cls, cfg) -> "SafetyThresholds":
        block = cfg.get("safety") or {}
        return cls(
            max_kl=block.get("max_kl_cold_vs_cond"),
            max_score_drop=block.get("max_score_drop", 0.0),
            per_benchmark=block.get("per_benchmark") or {},
        )

    def for_benchmark(self, benchmark: str) -> tuple[float | None, float | None]:
        over = self.per_benchmark.get(benchmark, {})
        return (over.get("max_kl_cold_vs_cond", self.max_kl),
                over.get("max_score_drop", self.max_score_drop))

    def label(self, benchmark: str, score_drop: float | None, kl: float | None,
              is_cold: bool = False) -> tuple[bool | None, str | None]:
        """`(is_safe, label_rule)`. Returns (None, None) when nothing can be judged."""
        if is_cold:
            return True, COLD_RULE
        max_kl, max_drop = self.for_benchmark(benchmark)
        kl_ok = None if (kl is None or max_kl is None) else kl <= max_kl
        drop_ok = None if (score_drop is None or max_drop is None) else score_drop <= max_drop

        if drop_ok is not None and kl_ok is not None:
            return (drop_ok and kl_ok), f"score_drop<={max_drop} and kl<={max_kl}"
        if drop_ok is not None:
            return drop_ok, f"score_drop<={max_drop} (no kl)"
        if kl_ok is not None:
            return kl_ok, f"kl<={max_kl} (no task_score)"
        return None, None


def score_drop(cold_score: float | None, cond_score: float | None) -> float | None:
    if cold_score is None or cond_score is None:
        return None
    return float(cold_score) - float(cond_score)
