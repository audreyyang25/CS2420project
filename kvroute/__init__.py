"""kvroute -- quality-aware per-turn LLM routing with KV cache transfer.

    bench/ -> translate/ -> labels/ -> predict/ -> route/ -> figures/

Only `kvroute.schema` is implemented; the stage subpackages are stubs by design.
"""

__version__ = "0.1.0"

from kvroute.schema import MODEL_PAIRS, MODEL_SLUGS, SPLITS, RunMeta, TurnRecord

__all__ = ["MODEL_PAIRS", "MODEL_SLUGS", "SPLITS", "RunMeta", "TurnRecord", "__version__"]
