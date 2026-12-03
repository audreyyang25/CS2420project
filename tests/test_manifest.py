"""manifest: one archive of fitted models, checked on every pod before it labels."""

from __future__ import annotations

import json

from kvroute.manifest import verify_manifest, write_manifest


def _tree(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "a" / "m.pkl").write_bytes(b"model")
    (tmp_path / "b.bin").write_bytes(b"weights")
    return ["a/m.pkl", "b.bin"]


def test_a_written_manifest_verifies(tmp_path):
    files = _tree(tmp_path)
    m = write_manifest(tmp_path, files, tmp_path / "MANIFEST.json")
    assert set(m["files"]) == set(files) and "git_sha" in m and "sklearn" in m["versions"]
    assert verify_manifest(tmp_path, tmp_path / "MANIFEST.json") == []


def test_a_changed_or_missing_file_is_caught(tmp_path):
    files = _tree(tmp_path)
    write_manifest(tmp_path, files, tmp_path / "MANIFEST.json")
    (tmp_path / "b.bin").write_bytes(b"other")
    (tmp_path / "a" / "m.pkl").unlink()
    problems = verify_manifest(tmp_path, tmp_path / "MANIFEST.json")
    assert any("b.bin" in p and "checksum" in p for p in problems)
    assert any("a/m.pkl" in p and "missing" in p for p in problems)


def test_a_version_mismatch_is_caught(tmp_path):
    files = _tree(tmp_path)
    write_manifest(tmp_path, files, tmp_path / "MANIFEST.json")
    m = json.loads((tmp_path / "MANIFEST.json").read_text())
    m["versions"]["sklearn"] = "0.0.1"
    (tmp_path / "MANIFEST.json").write_text(json.dumps(m))
    assert any("sklearn" in p for p in verify_manifest(tmp_path, tmp_path / "MANIFEST.json"))
