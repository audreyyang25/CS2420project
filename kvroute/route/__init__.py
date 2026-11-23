"""Owner C. Objective, policies, simulator, live runner.

  table.py      every recorded outcome, keyed (benchmark, conv, turn) -> (from, to, handoff)
  latency.py    TTFT-hat per handoff from history / prefill tokens; prices resume at any gap
  estimates.py  q-hat (per-turn cold quality per model) and l-hat (handoff loss, from Part B)
  policies.py   ours, its ablation, and the baselines -- all share one model-choice objective
  simulate.py   replays test conversations under every policy x lambda x mu (exhibit F4's data)
  mtrouter.py   MTRouter's own estimator (vendored upstream code), retrained on our records
  live.py       one policy executed on real models with real caches (C3)

Simulation assumes path-independence (see table.py); live.py is what measures it.
"""
