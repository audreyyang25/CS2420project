"""check_staged: a staged checkpoint with empty, truncated or missing files fails before a GPU job."""

from __future__ import annotations

import json
import struct

from kvroute.check_staged import main, problems


def _safetensors(path, n_floats=2, cut=0):
    header = json.dumps(
        {"w": {"dtype": "F32", "shape": [n_floats], "data_offsets": [0, 4 * n_floats]}}
    ).encode()
    blob = struct.pack("<Q", len(header)) + header + b"\0" * (4 * n_floats)
    path.write_bytes(blob[: len(blob) - cut])


def _snapshot(d):
    d.mkdir()
    (d / "config.json").write_text('{"model_type": "llama"}')
    _safetensors(d / "model-00001-of-00002.safetensors")
    _safetensors(d / "model-00002-of-00002.safetensors")
    idx = {"weight_map": {"a": "model-00001-of-00002.safetensors", "b": "model-00002-of-00002.safetensors"}}
    (d / "model.safetensors.index.json").write_text(json.dumps(idx))
    return d


def test_a_complete_snapshot_passes(tmp_path):
    d = _snapshot(tmp_path / "snap")
    assert problems(d) == []
    assert main([str(d)]) == 0


def test_the_2026_11_30_failure_empty_files_is_caught(tmp_path):
    d = _snapshot(tmp_path / "snap")
    (d / "config.json").write_bytes(b"")
    (d / "model-00001-of-00002.safetensors").write_bytes(b"")
    found = problems(d)
    assert "config.json: empty (0 bytes)" in found
    assert "model-00001-of-00002.safetensors: empty (0 bytes)" in found
    assert main([str(d)]) == 1


def test_truncation_bad_json_and_a_missing_shard_are_caught(tmp_path):
    d = _snapshot(tmp_path / "snap")
    _safetensors(d / "model-00001-of-00002.safetensors", cut=3)
    (d / "model-00002-of-00002.safetensors").unlink()
    (d / "generation_config.json").write_text("{not json")
    found = " | ".join(problems(d))
    assert "model-00001-of-00002.safetensors" in found and "truncated" in found
    assert "names model-00002-of-00002.safetensors, which is missing" in found
    assert "generation_config.json: not valid JSON" in found


def test_an_unstaged_model_is_reported_not_crashed_on(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    assert main([str(tmp_path / "no_such_snapshot_dir"), "no-such-org/no-such-model"]) == 1


def test_a_model_staged_without_original_is_found_through_the_cache_ref(tmp_path, monkeypatch):
    """stage_models.sh excludes original/* (Meta's raw checkpoint); recent huggingface_hub then calls
    the snapshot incomplete. The cache's refs/main still names it, and what labelling loads is there."""
    import kvroute.check_staged as cs

    repo = "meta-llama/Llama-3.2-3B-Instruct"
    root = tmp_path / f"models--{repo.replace('/', '--')}"
    (root / "refs").mkdir(parents=True)
    (root / "refs" / "main").write_text("abc123\n")
    (root / "snapshots").mkdir()
    _snapshot(root / "snapshots" / "abc123")
    monkeypatch.setattr(cs, "_cache_folder", lambda r: str(tmp_path / f"models--{r.replace('/', '--')}"))
    assert cs._resolve("llama-3.2-3b")[1] == root / "snapshots" / "abc123"
    assert main(["llama-3.2-3b"]) == 0
