"""Routing policies: at each turn, pick (model, handoff) from the options the cache state allows.

Every learned policy scores an option the same way (the objective in the paper's section 3):

    value = q-hat(to, turn) - l-hat(handoff, turn) - lambda * TTFT-hat(handoff, history) - mu * cost(to)

cost(to) is the per-turn price of running the target model (config `model_cost`, e.g. relative
GPU-seconds or dollars). Without it, staying warm on the large model is both the best quality and
nearly the cheapest TTFT, and no router can beat always_large: routing down only pays when the large
model costs more per turn, which is what MTRouter's dollar budget expresses.

and the policies differ only in WHICH options they consider and whether l-hat is the per-turn
prediction. So `ours` vs `mtrouter_cold` isolates exactly the contribution: pricing the handoff.

  always_small / always_large   never switch (warm every turn); lambda-independent
  mtrouter_cold                 switches by the same rule, but a switch always re-prefills (cold) --
                                MTRouter's behaviour: it prices models, not cache handoffs
  always_translate              switches by the same rule, always via a translated cache, l-hat ignored
  random_handoff                the model mtrouter_cold would pick, any handoff to it at random
  ours_base_rate                all handoffs; l-hat from each handoff's train base rate, no per-turn
                                predictor (T2 ablation: what does Part B add?)
  ours                          all handoffs, per-turn l-hat from Part B
  oracle                        all handoffs, scored by the REALISED quality and TTFT: an upper bound
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from kvroute.route.estimates import LossModel, QualityModel
from kvroute.route.latency import Latency
from kvroute.route.table import Key, Option, Outcome


@dataclass(frozen=True)
class Candidate:
    opt: Option  # (frm, to, condition)
    outcome: Outcome | None  # None only for a resume at an unrecorded gap
    score: float | None  # realised quality if chosen
    ttft_ms: float  # realised cost if chosen
    prefill_est: int  # tokens it would prefill: known before committing


@dataclass
class Ctx:
    key: Key
    history: int
    prev: str
    cands: list[Candidate]
    q: QualityModel
    loss: LossModel
    latency: Latency
    lam: float
    rng: np.random.Generator
    mu: float = 0.0
    model_cost: dict | None = None

    def cost(self, model: str) -> float:
        return self.mu * (self.model_cost or {}).get(model, 0.0)


def ttft_hat(ctx: Ctx, c: Candidate) -> float:
    est = ctx.latency.predict(c.opt, ctx.history, c.prefill_est)
    return c.ttft_ms if est is None else est


def value(ctx: Ctx, c: Candidate, use_predictor: bool = True, ignore_loss: bool = False) -> float:
    q = ctx.q.predict(c.opt[1], ctx.key, ctx.history)
    lost = 0.0 if ignore_loss else ctx.loss.predict(c.opt, ctx.key, use_predictor)
    return q - lost - ctx.lam * ttft_hat(ctx, c) - ctx.cost(c.opt[1])


def _best(cands, key):
    return max(cands, key=key) if cands else None


class Policy:
    name = "policy"
    uses_lambda = True
    start_large = False

    def choose(self, ctx: Ctx) -> Candidate | None:
        raise NotImplementedError


class Stay(Policy):
    uses_lambda = False

    def __init__(self, large: bool):
        self.start_large = large
        self.name = "always_large" if large else "always_small"

    def choose(self, ctx):
        return next((c for c in ctx.cands if c.opt[2] == "warm"), None)


class Restricted(Policy):
    """Learned objective over a subset of handoffs."""

    def __init__(self, name, allowed, use_predictor=True, ignore_loss=False):
        self.name, self.allowed = name, allowed
        self.use_predictor, self.ignore_loss = use_predictor, ignore_loss

    def choose(self, ctx):
        pool = [c for c in ctx.cands if self.allowed(c.opt[2])]
        return _best(pool, lambda c: value(ctx, c, self.use_predictor, self.ignore_loss))


class RandomHandoff(Policy):
    name = "random_handoff"

    def choose(self, ctx):
        pick = _best([c for c in ctx.cands if c.opt[2] in ("warm", "cold")], lambda c: value(ctx, c))
        if pick is None or pick.opt[2] == "warm":
            return pick
        same = [c for c in ctx.cands if c.opt[1] == pick.opt[1] and c.opt[2] != "warm"]
        return same[ctx.rng.integers(len(same))]


class Oracle(Policy):
    name = "oracle"

    def choose(self, ctx):
        def realised(c):
            s = c.score if c.score is not None else ctx.q.predict(c.opt[1], ctx.key, ctx.history)
            return s - ctx.lam * c.ttft_ms - ctx.cost(c.opt[1])

        return _best(ctx.cands, realised)


def build(names: list[str]) -> list[Policy]:
    every = {
        "always_small": lambda: Stay(large=False),
        "always_large": lambda: Stay(large=True),
        "mtrouter_cold": lambda: Restricted("mtrouter_cold", lambda c: c in ("warm", "cold")),
        "always_translate": lambda: Restricted(
            "always_translate", lambda c: c in ("warm", "translated"), ignore_loss=True
        ),
        "random_handoff": RandomHandoff,
        "ours_base_rate": lambda: Restricted("ours_base_rate", lambda c: True, use_predictor=False),
        "ours": lambda: Restricted("ours", lambda c: True),
        "oracle": Oracle,
    }
    unknown = set(names) - set(every)
    if unknown:
        raise ValueError(f"unknown policies {sorted(unknown)}; known: {sorted(every)}")
    return [every[n]() for n in names]
