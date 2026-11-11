"""Owner C. Objective, policies, simulator, live runner.

A policy maps (conversation state, turn) -> (tgt_model, condition). Holds the cost/quality
objective, the fixed baselines (always-small, always-large, always-cold-escalate, oracle) and the
quality-aware policy that consults predict/.

The simulator replays labelled TurnRecords, so comparing policies costs no GPU time; the live
runner then confirms the chosen policy end to end, emitting TurnRecords in the same schema.

Not implemented yet.
"""
