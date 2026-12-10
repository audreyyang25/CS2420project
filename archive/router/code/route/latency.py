"""TTFT as a function of history length, per (from, to, handoff): what the router prices BEFORE acting.

One least-squares fit per group, TTFT ~ a + b*history + c*prefill, with every coefficient clipped at
0 so a sparse group can never predict a negative cost:

  (frm, to, condition)   src-rollout handoffs: translation and summarisation scale with the history
  (to, to, "own")        warm, resume_N and the tgt-rollout cold of model `to`, pooled: a target
                         reading its own cache pays for the tokens it prefills (c) plus attention over
                         what it holds (b). This is what prices resume at an arbitrary gap.

The router consults the fit; the simulator charges the RECORDED ttft_ms whenever a record exists
(resume at an unrecorded gap is the one exception, priced by the fit). Timings are results only from
a dedicated GPU -- see figures/f1_handoffs.py for the provenance check.
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np

from kvroute.route.table import Option, Outcome

OWN = "own"


def group_of(opt: Option) -> Option:
    frm, to, cond = opt
    # a resume is keyed by who handed over (frm != to) but costs what the target's own cache costs
    return (to, to, OWN) if frm == to or cond.startswith("resume_") else opt


class Latency:
    def __init__(self, coef: dict[Option, np.ndarray]):
        self.coef = coef

    @classmethod
    def fit(cls, cells: dict) -> Latency:
        rows: dict[Option, list[tuple[float, float, float]]] = defaultdict(list)
        for cell in cells.values():
            for opt, o in cell.items():
                p = o.prefill_tokens if o.prefill_tokens is not None else o.history_tokens
                rows[group_of(opt)].append((o.history_tokens, p, o.ttft_ms))
        coef = {}
        for g, rs in rows.items():
            a = np.asarray(rs, float)
            X = np.column_stack([np.ones(len(a)), a[:, 0], a[:, 1]])
            c, *_ = np.linalg.lstsq(X, a[:, 2], rcond=None)
            if (c < 0).any():  # refit without the offending terms rather than clip a biased fit
                keep = c >= 0
                keep[0] = True
                c2 = np.zeros(3)
                c2[keep], *_ = np.linalg.lstsq(X[:, keep], a[:, 2], rcond=None)
                c = np.clip(c2, 0, None)
            coef[g] = c
        return cls(coef)

    def predict(self, opt: Option, history: int, prefill: int) -> float | None:
        c = self.coef.get(group_of(opt))
        return None if c is None else float(c @ [1.0, history, prefill])

    def charge(self, opt: Option, outcome: Outcome | None, history: int, prefill: int) -> float:
        """What the simulator bills: the record when there is one, else the fit."""
        if outcome is not None:
            return outcome.ttft_ms
        est = self.predict(opt, history, prefill)
        if est is None:
            raise KeyError(f"no timing for {opt}: neither a record nor a fitted group")
        return est
