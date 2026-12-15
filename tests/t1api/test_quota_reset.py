"""Admin quota reset (``POST /models/{id}/usage/reset``) and the free-plan
token-limit env settings (``T1_FREE_PLAN_*_TOKEN_LIMIT``).

Requires `pip install hypernix[t1api-test]`.
"""
from __future__ import annotations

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


def _model(model_id: str, **overrides) -> ModelEntry:
    defaults = dict(
        model_id=model_id, display_name=model_id, version="1.0", total_parameters=7.0,
        active_parameters=None, architecture="dense", supported_tasks=["chat"],
        availability="public", minimum_plan="free", free_tier_available=True,
        api_available=True, local_available=True, remote_available=True,
        context_limit=8000, input_token_limit=8000, output_token_limit=2000,
        tool_call_limit=4, pricing=ModelPricing(input_price_per_1k=1.0, output_price_per_1k=2.0),
        routing_priority=10, fallback_model=None, license="apache-2.0",
        status=ModelStatus.AVAILABLE,
    )
    defaults.update(overrides)
    return ModelEntry(**defaults)


def _build(tmp_path, **config_overrides):
    km = Keymaster(store_dir=tmp_path / "keymaster", auto_rotate=False)
    gk = Gatekeeper(keymaster=km, data_dir=tmp_path / "gatekeeper", log_to_file=False)
    reg = ModelRegistry()
    reg.register(_model("model-a"))
    reg.register(_model("model-b"))
    cfg = T1APIConfig(
        token_secret="test-secret-value-that-is-long-enough",
        db_path=str(tmp_path / "t1.sqlite3"),
        module_storage_dir=str(tmp_path / "modules"),
        default_plan="free",
        **config_overrides,
    )
    app = create_app(config=cfg, keymaster=km, gatekeeper=gk, registry=reg)
    return km, app, TestClient(app, client=("127.0.0.1", 5000))


def _auth(key: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {key}"}


def _admin(km):
    return km.create(key_type=KeyType.ADMIN, scopes={KeyScope.ADMIN, KeyScope.READ, KeyScope.WRITE})


def _user(km):
    return km.create(key_type=KeyType.USER, scopes={KeyScope.READ, KeyScope.WRITE})


def _burn(app, key_id: str, model_id: str = "model-a", tokens: int = 8000):
    app.state.t1_usage_meter.record(
        key_id=key_id, model_id=model_id, input_tokens=tokens, output_tokens=tokens
    )


def _usage(client, key: str, model_id: str = "model-a") -> dict:
    r = client.get(f"/models/{model_id}/usage", headers=_auth(key))
    assert r.status_code == 200, r.text
    return r.json()


def test_admin_resets_own_key(tmp_path):
    km, app, client = _build(tmp_path)
    admin = _admin(km)
    _burn(app, admin.key_id)
    assert _usage(client, admin.key)["is_exhausted"] is True

    r = client.post("/models/model-a/usage/reset", headers=_auth(admin.key), json={})
    assert r.status_code == 200, r.text
    assert r.json()["usage"]["is_exhausted"] is False
    after = _usage(client, admin.key)
    assert after["input_tokens_used"] == 0 and after["is_exhausted"] is False


def test_reset_keeps_usage_history_and_later_usage_counts(tmp_path):
    km, app, client = _build(tmp_path)
    admin = _admin(km)
    _burn(app, admin.key_id)
    client.post("/models/model-a/usage/reset", headers=_auth(admin.key), json={})
    _burn(app, admin.key_id, tokens=100)
    assert _usage(client, admin.key)["input_tokens_used"] == 100
    window = app.state.t1_usage_meter.current(admin.key_id)["all_time"]
    assert window["input_tokens"] == 8100  # history untouched


def test_reset_is_per_model(tmp_path):
    km, app, client = _build(tmp_path)
    admin = _admin(km)
    _burn(app, admin.key_id, "model-a")
    _burn(app, admin.key_id, "model-b")
    client.post("/models/model-a/usage/reset", headers=_auth(admin.key), json={})
    assert _usage(client, admin.key, "model-a")["is_exhausted"] is False
    assert _usage(client, admin.key, "model-b")["is_exhausted"] is True


def test_reset_of_unregistered_model_is_refused(tmp_path):
    km, app, client = _build(tmp_path)
    admin = _admin(km)
    r = client.post("/models/model-zzz/usage/reset", headers=_auth(admin.key), json={})
    assert r.status_code in (404, 422), r.text


def test_non_admin_cannot_reset_even_their_own_quota(tmp_path):
    km, app, client = _build(tmp_path)
    user = _user(km)
    _burn(app, user.key_id)
    r = client.post("/models/model-a/usage/reset", headers=_auth(user.key), json={})
    assert r.status_code == 403, r.text
    assert _usage(client, user.key)["is_exhausted"] is True


def test_admin_resets_another_key_by_masked_id(tmp_path):
    km, app, client = _build(tmp_path)
    admin, user = _admin(km), _user(km)
    _burn(app, user.key_id)
    listed = client.get("/keys", headers=_auth(admin.key)).json()["keys"]
    masked = next(k["key_id"] for k in listed if user.key_id.startswith(k["key_id"].rstrip("…")))
    r = client.post("/models/model-a/usage/reset", headers=_auth(admin.key), json={"key_id": masked})
    assert r.status_code == 200, r.text
    assert _usage(client, user.key)["is_exhausted"] is False


def test_unknown_key_is_404(tmp_path):
    km, app, client = _build(tmp_path)
    admin = _admin(km)
    r = client.post("/models/model-a/usage/reset", headers=_auth(admin.key),
                    json={"key_id": "nope-nope-nope"})
    assert r.status_code == 404, r.text


def test_free_plan_limits_cap_free_keys_only(tmp_path):
    km, app, client = _build(
        tmp_path, free_plan_input_token_limit=500, free_plan_output_token_limit=300
    )
    user = _user(km)
    snap = _usage(client, user.key)
    assert snap["input_token_limit"] == 500 and snap["output_token_limit"] == 300

    # A key assigned to another plan keeps the model's registry limits.
    admin = _admin(km)
    pro = _user(km)
    r = client.post("/keys/assign", headers=_auth(admin.key),
                    json={"key_id": pro.key_id, "plan": "pro"})
    assert r.status_code == 200, r.text
    snap = _usage(client, pro.key)
    assert snap["input_token_limit"] == 8000 and snap["output_token_limit"] == 2000


def test_free_plan_limit_never_raises_a_models_cap(tmp_path):
    km, app, client = _build(tmp_path, free_plan_input_token_limit=10**9)
    user = _user(km)
    assert _usage(client, user.key)["input_token_limit"] == 8000


def test_free_plan_limits_unset_by_default(tmp_path):
    km, app, client = _build(tmp_path)
    user = _user(km)
    assert _usage(client, user.key)["input_token_limit"] == 8000


def test_free_plan_limits_read_from_env(monkeypatch):
    monkeypatch.setenv("T1_FREE_PLAN_INPUT_TOKEN_LIMIT", "1234")
    monkeypatch.setenv("T1_FREE_PLAN_OUTPUT_TOKEN_LIMIT", "-5")
    cfg = T1APIConfig()
    assert cfg.free_plan_input_token_limit == 1234
    assert cfg.free_plan_output_token_limit == 0
