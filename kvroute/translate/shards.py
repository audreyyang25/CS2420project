"""Streaming KV activations to disk in shards, so a fit never needs a model and the statistics
resident at the same time.

Why this exists: for llama-3.1-8b -> llama-3.1-70b the 70B is ~70 GB and the cross-layer moment
statistics are ~30 GB (see `ridge.estimate_fit_memory`). Holding both, plus the 8B, does not fit
comfortably on one 80 GB card. Writing content-space activations to disk first turns one
large-memory job into three small ones:

    pass 1   source model resident      -> shards/src/*.safetensors
    pass 2   target model resident      -> shards/tgt/*.safetensors
    pass 3   no model resident          -> moments -> selection -> per-layer ridge

Layout: one safetensors file per shard per role, holding `"{kind}.{layer}"` -> [n_tok, width] fp16
(fp16 is ~2% relative error on a feature whose ridge is regularised at lambda=0.01; the moments
themselves accumulate in fp32/fp64). `safe_open` reads only the layers a given solve asks for, so
peak host memory is a few layers, not the whole shard set.
"""

from __future__ import annotations

import json
import shutil
from collections.abc import Iterator, Sequence
from pathlib import Path

import torch
from safetensors.torch import load_file, safe_open, save_file

KINDS = ("K", "V")


class ShardWriter:
    """Buffers per-layer [T, width] features and flushes a shard once it holds `tokens_per_shard`."""

    def __init__(
        self,
        root: str | Path,
        role: str,
        n_layers: int,
        width: int,
        tokens_per_shard: int = 16_384,
        dtype: torch.dtype = torch.float16,
    ):
        self.dir = Path(root) / role
        self.dir.mkdir(parents=True, exist_ok=True)
        self.role, self.n_layers, self.width = role, n_layers, width
        self.tokens_per_shard, self.dtype = tokens_per_shard, dtype
        self.buf: dict[str, list[torch.Tensor]] = {f"{k}.{li}": [] for k in KINDS for li in range(n_layers)}
        self.buffered = 0
        self.n_shards = 0
        self.n_tokens = 0
        self.shard_tokens: list[int] = []

    def add(self, feats: Sequence[tuple[torch.Tensor, torch.Tensor]]) -> None:
        """One sequence's per-layer (K_content, V), each [T, width]."""
        if len(feats) != self.n_layers:
            raise ValueError(f"expected {self.n_layers} layers, got {len(feats)}")
        n = feats[0][0].shape[0]
        for li, (k, v) in enumerate(feats):
            self.buf[f"K.{li}"].append(k.detach().to("cpu", self.dtype))
            self.buf[f"V.{li}"].append(v.detach().to("cpu", self.dtype))
        self.buffered += n
        self.n_tokens += n
        if self.buffered >= self.tokens_per_shard:
            self.flush()

    def flush(self) -> None:
        if not self.buffered:
            return
        tensors = {key: torch.cat(parts).contiguous() for key, parts in self.buf.items()}
        save_file(tensors, str(self.dir / f"shard{self.n_shards:05d}.safetensors"))
        self.shard_tokens.append(self.buffered)
        self.n_shards += 1
        for key in self.buf:
            self.buf[key] = []
        self.buffered = 0

    def close(self) -> dict:
        self.flush()
        meta = {
            "role": self.role,
            "n_layers": self.n_layers,
            "width": self.width,
            "n_shards": self.n_shards,
            "n_tokens": self.n_tokens,
            "shard_tokens": self.shard_tokens,
            "dtype": str(self.dtype).replace("torch.", ""),
        }
        (self.dir / "meta.json").write_text(json.dumps(meta, indent=2))
        return meta

    def __enter__(self) -> ShardWriter:
        return self

    def __exit__(self, *exc) -> None:
        self.close()


class ShardReader:
    """Reads shards written by `ShardWriter`, optionally only selected layers."""

    def __init__(self, root: str | Path, role: str):
        self.dir = Path(root) / role
        meta_path = self.dir / "meta.json"
        if not meta_path.exists():
            raise FileNotFoundError(f"no shard metadata at {meta_path}; run the capture pass first")
        self.meta = json.loads(meta_path.read_text())
        self.n_layers = int(self.meta["n_layers"])
        self.width = int(self.meta["width"])
        self.n_tokens = int(self.meta["n_tokens"])
        self.paths = sorted(self.dir.glob("shard*.safetensors"))
        if len(self.paths) != int(self.meta["n_shards"]):
            raise RuntimeError(
                f"{self.dir}: metadata says {self.meta['n_shards']} shards but {len(self.paths)} are on "
                f"disk; the capture pass did not finish. Delete the directory and re-run it."
            )

    def __len__(self) -> int:
        return len(self.paths)

    def read(
        self, i: int, kind: str, layers: Sequence[int] | None = None, device=None, dtype=torch.float32
    ) -> torch.Tensor:
        """Shard `i`, kind `K`/`V`, layers concatenated along the feature axis -> [n_tok, len(layers)*width].

        Only the requested layers are read off disk.
        """
        layers = list(range(self.n_layers)) if layers is None else list(layers)
        with safe_open(str(self.paths[i]), framework="pt", device="cpu") as f:
            parts = [f.get_tensor(f"{kind}.{li}") for li in layers]
        x = torch.cat(parts, dim=1) if len(parts) > 1 else parts[0]
        return x.to(device=device, dtype=dtype) if (device is not None or dtype is not None) else x

    def iter_batches(
        self, kind: str, layers: Sequence[int] | None = None, device=None, dtype=torch.float32
    ) -> Iterator[torch.Tensor]:
        for i in range(len(self.paths)):
            yield self.read(i, kind, layers, device=device, dtype=dtype)

    def all_tokens(
        self, kind: str, layers: Sequence[int] | None = None, device=None, dtype=torch.float32
    ) -> torch.Tensor:
        """Every token, concatenated. Only for held-out evaluation sets small enough to fit."""
        return torch.cat(list(self.iter_batches(kind, layers, device=device, dtype=dtype)))


def shard_bytes(root: str | Path) -> int:
    root = Path(root)
    return sum(p.stat().st_size for p in root.rglob("*.safetensors"))


def estimate_shard_bytes(n_tokens: int, n_layers: int, width: int, itemsize: int = 2) -> int:
    """Both kinds (K and V) for one role."""
    return 2 * n_tokens * n_layers * width * itemsize


def clear_shards(root: str | Path) -> None:
    """Remove a shard tree. Shards are large and reproducible, so they are scratch, not results."""
    root = Path(root)
    if root.exists():
        shutil.rmtree(root)


def load_shard_file(path: str | Path) -> dict[str, torch.Tensor]:
    return load_file(str(path))
