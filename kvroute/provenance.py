"""Git sha / config provenance, and the JSONL writer every stage uses.

CLAUDE.md > Conventions: every output file records its git sha and its config. That is enforced
here rather than remembered -- `JsonlWriter` writes a `RunMeta` as the file's first line, and
`TurnRecord`s carry `seed` and `git_sha` per line so concatenated runs stay traceable.
"""
from __future__ import annotations

import json
import os
import platform
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Iterator

from kvroute import __version__
from kvroute.schema import RunMeta, TurnRecord

REPO = Path(__file__).resolve().parents[1]


def git_sha(short: bool = False) -> str:
    """HEAD of the repo, or 'unknown' outside a git tree (never raises: a run must not die on this)."""
    args = ["git", "rev-parse", "--short", "HEAD"] if short else ["git", "rev-parse", "HEAD"]
    try:
        return subprocess.run(args, cwd=REPO, capture_output=True, text=True, check=True).stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"


def git_dirty() -> bool:
    """True if the tree has uncommitted changes. A number produced from a dirty tree is not a
    result yet -- flag it or re-run it clean."""
    try:
        out = subprocess.run(["git", "status", "--porcelain"], cwd=REPO, capture_output=True,
                             text=True, check=True).stdout
    except (subprocess.CalledProcessError, FileNotFoundError):
        return False
    # Untracked files alone do not make a run unreproducible; tracked modifications do.
    return any(line[:2] != "??" for line in out.splitlines() if line.strip())


def gpu_name() -> str | None:
    try:
        import torch
    except ImportError:
        return None
    return torch.cuda.get_device_name(0) if torch.cuda.is_available() else None


def run_meta(config_name: str, config_sha256: str, seed: int, notes: str | None = None) -> RunMeta:
    return RunMeta(
        git_sha=git_sha(),
        git_dirty=git_dirty(),
        config_name=config_name,
        config_sha256=config_sha256,
        seed=seed,
        created_utc=datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
        kvroute_version=__version__,
        host=os.environ.get("RUNPOD_POD_ID") or platform.node(),
        gpu=gpu_name(),
        notes=notes,
    )


# ------------------------------------------------------------------------------------ jsonl i/o

META_KEY = "_meta"


class JsonlWriter:
    """Append-only TurnRecord JSONL with a RunMeta first line.

    Opened on an existing file it appends and leaves the original header in place, so a resumed or
    re-sharded run does not lose the provenance of what is already there.
    """

    def __init__(self, path: str | Path, meta: RunMeta):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.meta = meta
        fresh = not self.path.exists() or self.path.stat().st_size == 0
        self.fh = self.path.open("a", encoding="utf-8")
        if fresh:
            self.fh.write(json.dumps({META_KEY: meta.model_dump()}) + "\n")
            self.fh.flush()

    def write(self, rec: TurnRecord) -> None:
        self.fh.write(rec.model_dump_json() + "\n")
        self.fh.flush()   # a GPU run can die at any time; a flushed line is a resumable line

    def close(self) -> None:
        self.fh.close()

    def __enter__(self) -> "JsonlWriter":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def read_jsonl(path: str | Path) -> Iterator[TurnRecord]:
    """Yield TurnRecords, skipping the RunMeta header. Validates every line."""
    with Path(path).open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if META_KEY in obj:
                continue
            yield TurnRecord(**obj)


def read_meta(path: str | Path) -> RunMeta | None:
    with Path(path).open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                obj = json.loads(line)
                return RunMeta(**obj[META_KEY]) if META_KEY in obj else None
    return None


def read_many(paths: Iterable[str | Path]) -> list[TurnRecord]:
    return [r for p in paths for r in read_jsonl(p)]


def existing_keys(paths: Iterable[str | Path]) -> set[tuple[str, str, int, str]]:
    """Record keys already on disk, for resuming. Unreadable or truncated files are skipped with a
    warning rather than killing the run: a half-written last line is normal after a crash."""
    done: set[tuple[str, str, int, str]] = set()
    for p in paths:
        p = Path(p)
        if not p.exists():
            continue
        try:
            for rec in read_jsonl(p):
                done.add(rec.key)
        except Exception as e:  # noqa: BLE001 - truncated tail or a bad line; keep what parsed
            print(f"[resume] {p}: stopped reading at {type(e).__name__}: {e}", flush=True)
    return done
