"""Owner A. Run the conditions, write turn records.

For each turn, runs every available condition against the cold-prefill reference and emits one
TurnRecord per condition: ttft_ms / prefill_ms / translate_ms, task_score, kl_cold_vs_cond,
nll_ref, probe. Sets `is_safe` from the threshold in the experiment config.

The only stage that measures quality. Everything downstream reads its JSONL and never re-measures.

Not implemented yet.
"""
