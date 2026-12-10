"""kvroute -- question-aware selective recompute for translated KV caches.

    bench/ -> translate/ -> labels/ -> predict/ -> figures/

The name is from the project's first goal, per-turn routing between models with KV-cache
transfer; the router itself (route/) is set aside in archive/router/ (see README.md).
"""

__version__ = "0.1.0"

from kvroute.schema import MODEL_PAIRS, MODEL_SLUGS, SPLITS, RunMeta, TurnRecord

__all__ = ["MODEL_PAIRS", "MODEL_SLUGS", "SPLITS", "RunMeta", "TurnRecord", "__version__"]
