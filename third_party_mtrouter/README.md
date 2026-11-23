# third_party_mtrouter

Vendored, unmodified files from MTRouter's official implementation
(Zhang et al., "MTRouter: Cost-Aware Multi-Turn LLM Routing with History-Model Joint Embeddings",
ACL 2026, arXiv 2604.23530).

- Source: https://github.com/ZhangYiqun018/MTRouter
- Commit: ee9e4573a128c3e54aa8c83800318bfb783c4dfe (2026-06-16)
- Licence: MIT, see `LICENSE.md`

Only the router is vendored: the outcome estimator and its decision rule. Every file is
byte-identical to upstream; do not edit them. Our adapter is `kvroute/route/mtrouter.py`.

| file (under `src/miniagenticrouter/research/`) | what we use |
|---|---|
| `training/q_network.py` | `NeuralQFunction`, `QNetwork`: the estimator, its `predict`, `save`/`load` |
| `training/model_encoder.py` | `ModelEncoder`: metadata MLP + per-model residual embedding |
| `training/encoders.py` | `HistoryEncoder` (frozen Qwen3-Embedding-0.6B), `segment_history_standalone` |
| `routers/policies.py` | `GreedyPolicy`: the per-turn argmax |
| `routers/learned.py` | `QFunction` base class, `validate_model_names` (imported by `q_network.py`) |
| `../config/research/training.yaml` | reference for the training hyperparameters we copy |

Not vendored, and why:

- The agent loop and model clients (`agents/`, `models/`, `routers/base.py`): a "switch" there
  re-sends the whole message list as text to an API through litellm. Our handoffs act on KV caches,
  so execution and timing stay in `kvroute/`. `routers/base.py` is stubbed at import time by the
  adapter, because `learned.py` imports `BaseRouter` at module level.
- The training script and dataset (`scripts/train_q_function.py`, `training/dataset.py`): tied to
  their trajectory format. `kvroute/route/mtrouter.py::train` follows the same recipe.
- Checkpoints: upstream releases none, and a checkpoint is tied to its model pool.
