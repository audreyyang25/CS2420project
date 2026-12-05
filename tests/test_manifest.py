"""manifest: one archive of fitted models, checked on every pod before it labels."""

from __future__ import annotations

import json

from kvroute.manifest import verify_manifest, write_manifest


def _tree(tmp_path):
    (tmp_path / "a").mkdir(exist_ok=True)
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


def _written(tmp_path):
    files = _tree(tmp_path)
    mf = tmp_path / "MANIFEST.json"
    write_manifest(tmp_path, files, mf)
    return mf


def _edit(mf, fn):
    m = json.loads(mf.read_text())
    fn(m)
    mf.write_text(json.dumps(m))


def test_unreadable_manifest_is_a_problem_not_a_crash(tmp_path):
    p = verify_manifest(tmp_path, tmp_path / "nope.json")
    assert len(p) == 1 and p[0].startswith("manifest unreadable")
    (tmp_path / "bad.json").write_text("{not json")
    assert verify_manifest(tmp_path, tmp_path / "bad.json")[0].startswith("manifest unreadable")
    (tmp_path / "list.json").write_text("[1]")
    assert verify_manifest(tmp_path, tmp_path / "list.json")[0].startswith("manifest unreadable")


def test_missing_sections_fail_closed(tmp_path):
    mf = _written(tmp_path)
    _edit(mf, lambda m: m.pop("versions"))
    assert any("versions" in p for p in verify_manifest(tmp_path, mf))
    mf = _written(tmp_path)
    _edit(mf, lambda m: m.update(files={}))
    assert any("files" in p for p in verify_manifest(tmp_path, mf))
    mf = _written(tmp_path)
    _edit(mf, lambda m: m.pop("files"))
    assert any("files" in p for p in verify_manifest(tmp_path, mf))
    mf = _written(tmp_path)
    _edit(mf, lambda m: m["versions"].pop("torch"))
    assert any("torch" in p for p in verify_manifest(tmp_path, mf))


def test_none_version_is_never_equal(tmp_path, monkeypatch):
    import kvroute.manifest as mm

    mf = _written(tmp_path)
    _edit(mf, lambda m: m["versions"].update(sklearn=None))
    monkeypatch.setattr(mm, "versions", lambda: {**dict.fromkeys(mm.PINNED, "1"), "sklearn": None})
    assert any("sklearn" in p for p in verify_manifest(tmp_path, mf))


def test_bad_paths_rejected_on_write(tmp_path):
    import pytest

    _tree(tmp_path)
    out = tmp_path / "M.json"
    with pytest.raises(ValueError, match="absolute"):
        write_manifest(tmp_path, [str(tmp_path / "b.bin")], out)
    (tmp_path.parent / "x").write_bytes(b"x")
    with pytest.raises(ValueError, match="outside"):
        write_manifest(tmp_path, ["../x"], out)
    with pytest.raises(ValueError, match="duplicate"):
        write_manifest(tmp_path, ["./b.bin", "b.bin"], out)
    with pytest.raises(ValueError, match="missing"):
        write_manifest(tmp_path, ["nope.bin"], out)


def test_bad_paths_rejected_on_verify(tmp_path):
    mf = _written(tmp_path)
    digest = json.loads(mf.read_text())["files"]["b.bin"]
    _edit(mf, lambda m: m["files"].update({"/etc/hosts": digest}))
    assert any("absolute" in p for p in verify_manifest(tmp_path, mf))
    mf = _written(tmp_path)
    _edit(mf, lambda m: m["files"].update({"../x": digest}))
    assert any("outside" in p for p in verify_manifest(tmp_path, mf))
    mf = _written(tmp_path)
    _edit(mf, lambda m: m["files"].update({"./b.bin": digest}))
    assert any("duplicate" in p for p in verify_manifest(tmp_path, mf))


def test_cli_exit_codes(tmp_path, capsys):
    from kvroute.manifest import main

    _tree(tmp_path)
    mf = str(tmp_path / "M.json")
    assert main(["write", str(tmp_path), mf, "a/m.pkl", "b.bin"]) == 0
    assert main(["verify", str(tmp_path), mf]) == 0
    assert main(["write", str(tmp_path), mf, "nope.bin"]) == 1
    assert "[manifest]" in capsys.readouterr().out
    assert main(["verify", str(tmp_path), str(tmp_path / "missing.json")]) == 1
    assert main([]) == 2


def test_a_local_version_suffix_is_ignored_but_the_public_version_is_not(tmp_path, monkeypatch):
    """Pods report torch `2.14.0+cu130` where the laptop reports `2.14.0`: same public version."""
    import kvroute.manifest as mm

    laptop = {**dict.fromkeys(mm.PINNED, "1.0"), "torch": "2.14.0"}
    monkeypatch.setattr(mm, "versions", lambda: laptop)
    mf = _written(tmp_path)
    assert json.loads(mf.read_text())["versions"]["torch"] == "2.14.0", "the raw string is recorded"
    monkeypatch.setattr(mm, "versions", lambda: {**laptop, "torch": "2.14.0+cu130"})
    assert verify_manifest(tmp_path, mf) == []
    _edit(mf, lambda m: m["versions"].update(torch="2.13.0"))
    assert any("torch" in p for p in verify_manifest(tmp_path, mf))
    _edit(mf, lambda m: m["versions"].update(torch="2.14.0+cu126", sklearn="1.0+local"))
    assert verify_manifest(tmp_path, mf) == []
