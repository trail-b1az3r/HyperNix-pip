from __future__ import annotations

import hashlib
import json

import pytest

from hypernix.weights_hash import hash_file, hash_safetensors, safetensors_files, write_manifest


def test_hash_file_streams_and_matches_sha256(tmp_path):
    path = tmp_path / "model.safetensors"
    payload = b"finished weights" * 100
    path.write_bytes(payload)
    assert hash_file(path, chunk_size=7) == hashlib.sha256(payload).hexdigest()


def test_hash_directory_is_stable_and_includes_all_shards(tmp_path):
    (tmp_path / "model-00002-of-00002.safetensors").write_bytes(b"second")
    (tmp_path / "model-00001-of-00002.safetensors").write_bytes(b"first")
    result = hash_safetensors(tmp_path)
    assert result["algorithm"] == "sha256"
    assert result["file_count"] == 2
    assert [x["path"] for x in result["files"]] == [
        "model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"
    ]
    assert result["digest"] == hash_safetensors(tmp_path)["digest"]
    assert result["digest"] != hash_safetensors(tmp_path, algorithm="sha3-256")["digest"]


def test_manifest_is_valid_json(tmp_path):
    weights = tmp_path / "model.safetensors"
    weights.write_bytes(b"weights")
    manifest = tmp_path / "weights.sha256.json"
    report = write_manifest(weights, manifest)
    assert json.loads(manifest.read_text()) == report


def test_rejects_non_safetensors_and_empty_directory(tmp_path):
    wrong = tmp_path / "weights.bin"
    wrong.write_bytes(b"x")
    with pytest.raises(ValueError):
        safetensors_files(wrong)
    with pytest.raises(FileNotFoundError):
        safetensors_files(tmp_path / "empty")


def test_rejects_invalid_algorithm(tmp_path):
    path = tmp_path / "model.safetensors"
    path.write_bytes(b"x")
    with pytest.raises(ValueError):
        hash_safetensors(path, algorithm="md5")
