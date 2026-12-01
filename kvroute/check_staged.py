"""Check that staged Hugging Face checkpoints are complete before a GPU job loads them (2026-11-30).

On a Runpod pod (2026-11-30), the 3B's and the 8B's snapshot files on the `/workspace` volume were
all EMPTY (0 bytes), though staging had reported no error; the labels run then died at its first
model load, on "config.json is not a valid JSON file". Downloading again with the Xet backend off
(`HF_HUB_DISABLE_XET=1`, which stage_models.sh now sets) wrote them correctly. The root cause is not
established, so this check runs after every staging and in a job's preflight: for each snapshot,
every JSON file parses, every safetensors file has a readable header and is exactly as long as that
header says, every shard an index names exists, and no file is empty. It reads headers only -- no
torch, no GPU -- so it takes a second.

    python -m kvroute.check_staged llama-3.2-3b llama-3.1-8b        # slugs, HF ids, or snapshot dirs

Exit status 1 if anything is missing or broken, with the folder to delete before staging again.
"""

from __future__ import annotations

import argparse
import json
import os
import struct
import sys
from pathlib import Path


def _safetensors_problem(path: Path) -> str | None:
    size = path.stat().st_size
    with path.open("rb") as f:
        raw = f.read(8)
        if len(raw) < 8:
            return "shorter than a safetensors header"
        (n,) = struct.unpack("<Q", raw)
        if n == 0 or 8 + n > size:
            return f"header length {n} does not fit in {size} bytes"
        try:
            header = json.loads(f.read(n))
        except ValueError:
            return "header is not JSON"
    ends = [v["data_offsets"][1] for k, v in header.items() if k != "__metadata__"]
    expected = 8 + n + max(ends, default=0)
    if size != expected:
        return f"{size} bytes, header says {expected} (truncated or padded)"
    return None


def problems(snapshot: Path) -> list[str]:
    """Every problem found in one snapshot folder; [] when it is complete."""
    snapshot = Path(snapshot)
    out: list[str] = []
    if not (snapshot / "config.json").exists():
        out.append("config.json: missing")
    for p in sorted(snapshot.rglob("*")):
        name = p.relative_to(snapshot).as_posix()
        if p.is_dir():
            continue
        if not p.exists():  # a snapshot entry is a symlink into blobs/; this one dangles
            out.append(f"{name}: missing (dangling link)")
            continue
        if p.stat().st_size == 0:
            out.append(f"{name}: empty (0 bytes)")
            continue
        if p.suffix == ".json":
            try:
                obj = json.loads(p.read_text(encoding="utf-8"))
            except ValueError:
                out.append(f"{name}: not valid JSON")
                continue
            if name.endswith(".index.json") and isinstance(obj, dict):
                for shard in sorted(set((obj.get("weight_map") or {}).values())):
                    if not (snapshot / shard).exists():
                        out.append(f"{name}: names {shard}, which is missing")
        elif p.suffix == ".safetensors" and (why := _safetensors_problem(p)) is not None:
            out.append(f"{name}: {why}")
    return out


def _resolve(arg: str) -> tuple[str, Path | None, str | None]:
    """(label, snapshot dir or None, why not found)."""
    if Path(arg).is_dir():
        return arg, Path(arg), None
    from kvroute.schema import MODEL_SLUGS

    repo = MODEL_SLUGS.get(arg, arg)
    # The cache's own pointer first: refs/main names the snapshot folder. Asking huggingface_hub
    # instead (snapshot_download(local_files_only=True)) fails on recent versions whenever any repo
    # file is absent, and stage_models.sh leaves out original/* (Meta's raw checkpoint) on purpose:
    # on 2026-11-30 that read every correctly staged model as IncompleteSnapshotError. `problems`
    # checks what labelling actually loads.
    cached = _cached_snapshot(repo)
    if cached is not None:
        return repo, cached, None
    try:
        from huggingface_hub import snapshot_download

        return repo, Path(snapshot_download(repo, local_files_only=True)), None
    except Exception as e:  # not in the cache, or no huggingface_hub
        return repo, None, f"{type(e).__name__}: {e}".splitlines()[0]


def _cached_snapshot(repo: str, revision: str = "main") -> Path | None:
    """The snapshot folder the HF cache's refs/<revision> points at, or None."""
    root = Path(os.path.expandvars(_cache_folder(repo)))
    ref = root / "refs" / revision
    if not ref.is_file():
        return None
    snap = root / "snapshots" / ref.read_text().strip()
    return snap if snap.is_dir() else None


def _cache_folder(repo: str) -> str:
    try:
        from huggingface_hub.constants import HF_HUB_CACHE
    except ImportError:
        HF_HUB_CACHE = "$HF_HOME/hub"
    return f"{HF_HUB_CACHE}/models--{repo.replace('/', '--')}"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("models", nargs="+", help="model slugs (schema.MODEL_SLUGS), HF ids, or snapshot folders")
    args = ap.parse_args(argv)
    bad = 0
    for arg in args.models:
        label, snap, why = _resolve(arg)
        if snap is None:
            bad += 1
            print(
                f"[check] NOT STAGED {label}: {why}\n        is HF_HOME set to where stage_models.sh put it?"
            )
            continue
        found = problems(snap)
        if not found:
            n = sum(1 for p in snap.rglob("*") if not p.is_dir())
            print(f"[check] ok {label} ({n} files)")
            continue
        bad += 1
        print(f"[check] BROKEN {label}: {len(found)} problem(s) in {snap}")
        for line in found[:12]:
            print(f"        {line}")
        if not Path(arg).is_dir():
            print(f"        fix: rm -rf {_cache_folder(label)}  and stage again (stage_models.sh)")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
