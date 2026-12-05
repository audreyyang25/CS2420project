"""A manifest for an archive of fitted models: a checksum per file, the git sha, and the library
versions that must match where the models are loaded (scikit-learn pickles do not travel across
versions). Written on the machine that fits; verified on every pod before it labels.

    python -m kvroute.manifest write ROOT OUT FILE...
    python -m kvroute.manifest verify ROOT MANIFEST
"""

from __future__ import annotations

import hashlib
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

from kvroute.provenance import git_dirty, git_sha

PINNED = ("sklearn", "torch", "transformers", "numpy")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def versions() -> dict:
    out = {}
    for name in PINNED:
        try:
            out[name] = __import__(name).__version__
        except ImportError:
            out[name] = None
    return out


def public(version: str | None) -> str | None:
    """The PEP 440 public version: `2.14.0+cu130` -> `2.14.0`. A local suffix names a build (the CUDA
    wheel on a pod, the CPU wheel on a laptop), not a different release, so it is not compared."""
    return None if version is None else str(version).split("+", 1)[0]


def _norm(root: Path, rel: str) -> str:
    """The normalised relative path, or ValueError if absolute or outside the root."""
    if Path(rel).is_absolute():
        raise ValueError(f"{rel}: absolute path not allowed")
    norm = Path(rel).as_posix()
    while norm.startswith("./"):
        norm = norm[2:]
    if not (root / norm).resolve().is_relative_to(root.resolve()):
        raise ValueError(f"{rel}: resolves outside the root")
    return norm


def write_manifest(root: Path, files: list[str], out: Path) -> dict:
    root = Path(root)
    digests: dict[str, str] = {}
    for f in files:
        norm = _norm(root, f)
        if norm in digests:
            raise ValueError(f"{f}: duplicate path {norm}")
        if not (root / norm).is_file():
            raise ValueError(f"{f}: missing under {root}")
        digests[norm] = _sha256(root / norm)
    m = {
        "git_sha": git_sha(),
        "git_dirty": git_dirty(),
        "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "versions": versions(),
        "files": dict(sorted(digests.items())),
    }
    Path(out).write_text(json.dumps(m, indent=1) + "\n")
    return m


def verify_manifest(root: Path, manifest: Path) -> list[str]:
    root = Path(root)
    try:
        m = json.loads(Path(manifest).read_text())
        if not isinstance(m, dict):
            raise ValueError("not a JSON object")
    except (OSError, ValueError) as e:  # JSONDecodeError is a ValueError
        return [f"manifest unreadable: {e}"]
    problems = []
    want_v, files = m.get("versions"), m.get("files")
    if not isinstance(want_v, dict):
        problems.append("manifest has no versions section")
        want_v = {}
    if not isinstance(files, dict) or not files:
        problems.append("manifest has no files (nothing to verify)")
        files = {}
    here = versions()
    for name in PINNED:
        if name not in want_v:
            problems.append(f"manifest has no version for {name}")
    for name, want in want_v.items():
        have = here.get(name)
        if want is None or have is None or public(want) != public(have):
            problems.append(f"version mismatch: {name} {have} here, {want} where the models were fitted")
    seen: set[str] = set()
    for rel, digest in files.items():
        try:
            norm = _norm(root, rel)
        except ValueError as e:
            problems.append(str(e))
            continue
        if norm in seen:
            problems.append(f"{rel}: duplicate path {norm}")
            continue
        seen.add(norm)
        p = root / norm
        if not p.is_file():
            problems.append(f"{rel}: missing")
        elif _sha256(p) != digest:
            problems.append(f"{rel}: checksum differs from the manifest")
    return problems


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) >= 3 and argv[0] == "write":
        try:
            m = write_manifest(Path(argv[1]), argv[3:], Path(argv[2]))
        except ValueError as e:
            print(f"[manifest] {e}")
            return 1
        sha = (m["git_sha"] or "unknown")[:7]
        print(f"[manifest] {len(m['files'])} files, git {sha} dirty={m['git_dirty']}")
        return 0
    if len(argv) == 3 and argv[0] == "verify":
        problems = verify_manifest(Path(argv[1]), Path(argv[2]))
        for p in problems:
            print(f"[manifest] {p}")
        print("[manifest] OK" if not problems else f"[manifest] {len(problems)} problem(s)")
        return 1 if problems else 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
