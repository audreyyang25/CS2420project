"""Owner B. Features, probes, models.

Predicts per turn whether a condition will hold quality, judged before committing to it. Fits on
TurnRecord.probe + .features -> .is_safe.

Probes are cheap cache-geometry signals (rel_l2_64, cos_64: the translated vs true KV of the last
64 positions). Features and probes must be computable before the handoff happens; a post-hoc
quality signal among them is a leak, not a strong feature.

Trained on train, selected on dev, reported once on test -- split by conversation.

Not implemented yet.
"""
