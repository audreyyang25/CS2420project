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


def write_manifest(root: Path, files: list[str], out: Path) -> dict:
    root = Path(root)
    m = {
        "git_sha": git_sha(),
        "git_dirty": git_dirty(),
        "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "versions": versions(),
        "files": {f: _sha256(root / f) for f in sorted(files)},
    }
    Path(out).write_text(json.dumps(m, indent=1) + "\n")
    return m


def verify_manifest(root: Path, manifest: Path) -> list[str]:
    root, m = Path(root), json.loads(Path(manifest).read_text())
    problems = []
    for name, want in m.get("versions", {}).items():
        have = versions().get(name)
        if want != have:
            problems.append(f"version mismatch: {name} {have} here, {want} where the models were fitted")
    for rel, digest in m.get("files", {}).items():
        p = root / rel
        if not p.exists():
            problems.append(f"{rel}: missing")
        elif _sha256(p) != digest:
            problems.append(f"{rel}: checksum differs from the manifest")
    return problems


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) >= 3 and argv[0] == "write":
        m = write_manifest(Path(argv[1]), argv[3:], Path(argv[2]))
        print(f"[manifest] {len(m['files'])} files, git {m['git_sha'][:7]} dirty={m['git_dirty']}")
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
