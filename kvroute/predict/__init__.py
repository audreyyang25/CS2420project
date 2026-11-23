"""Owner B. Features, probes, models.

Predicts per turn whether a condition will hold quality, judged before committing to it.

  features.py  pre-commit inputs (cheap / text / oracle_probe groups) and the leakage guard
  train.py     is_safe classifier + delta_nll_gold regressor per pair x condition; exhibit F3
               (fraction-transferred curve, gap_closed) and T2's feature ablations

Features and probes must be computable before the handoff happens; a post-hoc quality signal among
them is a leak, not a strong feature. The recorded `probe.*` is one (it needs the target's full
prefill), so it is reported only as an upper bound -- see features.py.

Trained on train, selected on dev, reported once on test -- split by conversation.
"""
