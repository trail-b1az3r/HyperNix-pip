"""A model's limits change when its registry entry changes, without a
restart: edited in the file, or set through ``PATCH /models/{id}/limits``.

Requires `pip install hypernix[t1api-test]`.
"""
from __future__ import annotations

import json
import os

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from hypernix.security.gatekeeper import Gatekeeper  # noqa: E402
from hypernix.security.keymaster import Keymaster, KeyScope, KeyType  # noqa: E402
from hypernix.t1api.app import create_app  # noqa: E402
from hypernix.t1api.config import T1APIConfig  # noqa: E402
from hypernix.t1api.registry import (  # noqa: E402
    ModelEntry,
    ModelPricing,
    ModelRegistry,
    ModelStatus,
)


def _entry(model_id: str, limit: int = 1000) -> ModelEntry:
    return ModelEntry(
        model_id=model_id, display_name=model_id, version="1.0", total_parameters=1.0,
        active_parameters=None, architecture="dense", supported_tasks=["chat"],
        availability="public", minimum_plan="free", free_tier_available=True,
        api_available=True, local_available=True, remote_available=False,
        context_limit=4096, input_token_limit=limit, output_token_limit=limit,
        tool_call_limit=4, pricing=ModelPricing(), routing_priority=10,
        fallback_model=None, license="mit", status=ModelStatus.AVAILABLE,
    )


def _write(path, *entries: ModelEntry, bump: int = 0) -> None:
    path.write_text(json.dumps([e.to_dict() for e in entries], indent=2), encoding="utf-8")
    if bump:
        # Some file systems keep a coarse mtime; make the edit visible.
        st = path.stat()
        os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns + bump))


def test_edited_limits_are_picked_up(tmp_path):
    path = tmp_path / "models.json"
    _write(path, _entry("m", 1000))
    reg = ModelRegistry.load(path)
    assert reg.require("m").input_token_limit == 1000
    _write(path, _entry("m", 50_000), bump=10**9)
    assert reg.require("m").input_token_limit == 50_000


def test_runtime_entries_survive_a_reload_until_the_file_names_them(tmp_path):
    path = tmp_path / "models.json"
    _write(path, _entry("m"))
    reg = ModelRegistry.load(path)
    reg.register(_entry("runner-model", 10))
    _write(path, _entry("m", 2000), bump=10**9)
    assert reg.require("runner-model").input_token_limit == 10
    _write(path, _entry("m", 2000), _entry("runner-model", 99), bump=2 * 10**9)
    assert reg.require("runner-model").input_token_limit == 99


def test_removed_from_the_file_means_removed(tmp_path):
    path = tmp_path / "models.json"
    _write(path, _entry("m"), _entry("gone"))
    reg = ModelRegistry.load(path)
    _write(path, _entry("m"), bump=10**9)
    assert reg.get("gone") is None


def test_a_half_written_file_keeps_the_last_good_entries(tmp_path):
    path = tmp_path / "models.json"
    _write(path, _entry("m", 1000))
    reg = ModelRegistry.load(path)
    path.write_text('[{"model_id": "m", "inp', encoding="utf-8")
    st = path.stat()
    os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns + 10**9))
    assert reg.require("m").input_token_limit == 1000


def _server(tmp_path, registry):
    km = Keymaster(store_dir=tmp_path / "keymaster", auto_rotate=False)
    gk = Gatekeeper(keymaster=km, data_dir=tmp_path / "gatekeeper", log_to_file=False)
    cfg = T1APIConfig(
        token_secret="test-secret-value-that-is-long-enough",
        db_path=str(tmp_path / "t1.sqlite3"),
        module_storage_dir=str(tmp_path / "modules"),
        default_plan="free",
    )
    app = create_app(config=cfg, keymaster=km, gatekeeper=gk, registry=registry)
    admin = km.create(key_type=KeyType.ADMIN, scopes={KeyScope.ADMIN, KeyScope.READ, KeyScope.WRITE})
    return app, TestClient(app, client=("127.0.0.1", 5000)), admin


def _chat(client, key):
    return client.post(
        "/inference/chat", headers={"Authorization": f"Bearer {key}"},
        json={"model": "m", "messages": [{"role": "user", "content": "hi"}]},
    )


def test_exhausted_model_runs_again_after_its_limit_is_raised_in_the_file(tmp_path):
    path = tmp_path / "models.json"
    _write(path, _entry("m", 1000))
    app, client, admin = _server(tmp_path, ModelRegistry.load(path))
    app.state.t1_usage_meter.record(key_id=admin.key_id, model_id="m",
                                    input_tokens=1000, output_tokens=1000)
    headers = {"Authorization": f"Bearer {admin.key}"}
    assert client.get("/models/m/usage", headers=headers).json()["is_exhausted"] is True
    assert _chat(client, admin.key).status_code == 429

    _write(path, _entry("m", 100_000), bump=10**9)
    assert client.get("/models/m/usage", headers=headers).json()["is_exhausted"] is False
    # Past the quota gate: no backend is configured here, so not a 429.
    assert _chat(client, admin.key).status_code != 429


def test_limits_endpoint_applies_and_writes_the_file(tmp_path):
    path = tmp_path / "models.json"
    _write(path, _entry("m", 1000))
    app, client, admin = _server(tmp_path, ModelRegistry.load(path))
    app.state.t1_usage_meter.record(key_id=admin.key_id, model_id="m",
                                    input_tokens=1000, output_tokens=1000)
    headers = {"Authorization": f"Bearer {admin.key}"}
    r = client.patch("/models/m/limits", headers=headers,
                     json={"input_token_limit": 5000, "output_token_limit": 5000})
    assert r.status_code == 200, r.text
    assert r.json()["persisted_to"] == str(path)
    assert client.get("/models/m/usage", headers=headers).json()["is_exhausted"] is False
    assert _chat(client, admin.key).status_code != 429
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert saved[0]["input_token_limit"] == 5000


def test_limits_endpoint_is_admin_only(tmp_path):
    path = tmp_path / "models.json"
    _write(path, _entry("m"))
    app, client, _admin = _server(tmp_path, ModelRegistry.load(path))
    km = app.state.t1_keymaster if hasattr(app.state, "t1_keymaster") else None
    if km is None:
        pytest.skip("no keymaster on app.state")
    user = km.create(key_type=KeyType.USER, scopes={KeyScope.READ, KeyScope.WRITE})
    r = client.patch("/models/m/limits", headers={"Authorization": f"Bearer {user.key}"},
                     json={"input_token_limit": 5})
    assert r.status_code == 403, r.text


def test_runner_entry_is_written_to_the_followed_file(tmp_path):
    from types import SimpleNamespace

    from hypernix.t1api.routers.runner import RUNNER_DAILY_INPUT_TOKENS, _ensure_registered

    path = tmp_path / "models.json"
    _write(path, _entry("m"))
    reg = ModelRegistry.load(path)
    _ensure_registered(reg, "local/tiny", SimpleNamespace(context_length=4096), {})
    saved = {e["model_id"]: e for e in json.loads(path.read_text(encoding="utf-8"))}
    assert saved["local/tiny"]["input_token_limit"] >= RUNNER_DAILY_INPUT_TOKENS
    assert "m" in saved
    # The operator's edit then wins.
    saved["local/tiny"]["input_token_limit"] = 7
    path.write_text(json.dumps(list(saved.values())), encoding="utf-8")
    st = path.stat()
    os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns + 10**9))
    assert reg.require("local/tiny").input_token_limit == 7


def test_a_read_only_registry_file_is_not_a_500(tmp_path, monkeypatch):
    from pathlib import Path

    path = tmp_path / "models.json"
    _write(path, _entry("m", 1000))
    app, client, admin = _server(tmp_path, ModelRegistry.load(path))

    def refuse(self, *a, **k):
        raise PermissionError("read-only")

    monkeypatch.setattr(Path, "replace", refuse)
    r = client.patch("/models/m/limits", headers={"Authorization": f"Bearer {admin.key}"},
                     json={"input_token_limit": 5000})
    assert r.status_code == 200, r.text
    assert r.json()["persisted_to"] is None
    assert r.json()["model"]["input_token_limit"] == 5000
