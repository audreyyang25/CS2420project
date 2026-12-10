"""Owner D. One script per paper figure.

Reads TurnRecord JSONL and RunMeta only -- never a model, never the GPU, never a hand-edited
number. `make figures` regenerates all of them, and each writes its source data alongside the PNG
so every plotted point is traceable to the records behind it.

  f1_handoffs.py  TTFT by handoff vs. history length, and quality per handoff, from labels/ records
  f7_teaser.py    the report teaser: loss vs. TTFT per selector, from results/fulltest_2026-12-06.csv
  (f4_frontier.py, the router frontier, is in archive/router/code/ with the router)
  f5_rebuild.py   loss and KL vs. share of the history recomputed (hybrid_N, recompute_S)
"""
