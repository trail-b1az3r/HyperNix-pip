"""``T1_ADMIN_UNLIMITED``: no quota, usage cap, rate limit or token limit on
admin keys — current ones and any minted later — and nothing changes for
anyone else, or when the setting is off.
"""
from __future__ import annotations

import json

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from hypernix.security.gatekeeper import Gatekeeper, QuotaViolation  # noqa: E402
from hypernix.security.keymaster import Keymaster, KeyScope, KeyType  # noqa: E402
from hypernix.t1api.app import create_app  # noqa: E402
from hypernix.t1api.config import T1APIConfig  # noqa: E402
from hypernix.t1api.errors import T1APIError  # noqa: E402
from hypernix.t1api.ratelimit import RateLimiter, RateRule, Subject  # noqa: E402
from hypernix.t1api.registry import (  # noqa: E402
    ModelEntry,
    ModelPricing,
    ModelRegistry,
    ModelStatus,
)
from hypernix.t1api.usage import UNLIMITED_TOKENS  # noqa: E402


def _model(model_id: str) -> ModelEntry:
    return ModelEntry(
        model_id=model_id, display_name=model_id, version="1.0", total_parameters=7.0,
        active_parameters=None, architecture="dense", supported_tasks=["chat"],
        availability="public", minimum_plan="free", free_tier_available=True,
        api_available=True, local_available=True, remote_available=True,
        context_limit=8000, input_token_limit=1000, output_token_limit=500,
        tool_call_limit=4, pricing=ModelPricing(input_price_per_1k=1.0, output_price_per_1k=2.0),
        routing_priority=10, fallback_model=None, license="apache-2.0",
        status=ModelStatus.AVAILABLE,
    )


def _build(tmp_path, *, unlimited: bool, rules=None):
    km = Keymaster(store_dir=tmp_path / "keymaster", auto_rotate=False)
    gk = Gatekeeper(keymaster=km, data_dir=tmp_path / "gatekeeper", log_to_file=False,
                    admin_unlimited=False)
    reg = ModelRegistry()
    reg.register(_model("model-a"))
    extra = {"rate_limit_rules_json": json.dumps(rules)} if rules else {}
    cfg = T1APIConfig(
        token_secret="test-secret-value-that-is-long-enough",
        db_path=str(tmp_path / "t1.sqlite3"),
        module_storage_dir=str(tmp_path / "modules"),
        admin_unlimited=unlimited,
        **extra,
    )
    app = create_app(config=cfg, keymaster=km, gatekeeper=gk, registry=reg)
    return km, gk, app, TestClient(app, client=("127.0.0.1", 5000))


def _auth(key: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {key}"}


def _admin(km, **kw):
    return km.create(key_type=KeyType.ADMIN,
                     scopes={KeyScope.ADMIN, KeyScope.READ, KeyScope.WRITE}, **kw)


def _user(km, **kw):
    return km.create(key_type=KeyType.USER, scopes={KeyScope.READ, KeyScope.WRITE}, **kw)


def _burn(app, key_id: str, tokens: int = 5000):
    app.state.t1_usage_meter.record(
        key_id=key_id, model_id="model-a", input_tokens=tokens, output_tokens=tokens
    )


def _usage(client, key: str) -> dict:
    r = client.get("/models/model-a/usage", headers=_auth(key))
    assert r.status_code == 200, r.text
    return r.json()


# --- token quota -----------------------------------------------------------

def test_admin_has_no_token_limit_and_usage_is_still_recorded(tmp_path):
    km, _, app, client = _build(tmp_path, unlimited=True)
    admin = _admin(km)
    _burn(app, admin.key_id)
    body = _usage(client, admin.key)
    assert body["unlimited"] is True and body["is_exhausted"] is False
    assert body["input_token_limit"] == UNLIMITED_TOKENS
    assert body["input_remaining"] == UNLIMITED_TOKENS - 5000
    assert body["input_tokens_used"] == 5000  # still counted


def test_non_admin_is_still_limited(tmp_path):
    km, _, app, client = _build(tmp_path, unlimited=True)
    user = _user(km)
    _burn(app, user.key_id)
    body = _usage(client, user.key)
    assert body["unlimited"] is False and body["is_exhausted"] is True
    assert body["input_token_limit"] == 1000


def test_off_by_default_admin_is_limited_as_before(tmp_path):
    km, _, app, client = _build(tmp_path, unlimited=False)
    admin = _admin(km)
    _burn(app, admin.key_id)
    body = _usage(client, admin.key)
    assert body["unlimited"] is False and body["is_exhausted"] is True


def test_admin_key_minted_after_startup_is_covered(tmp_path):
    km, _, app, client = _build(tmp_path, unlimited=True)
    _admin(km)  # an earlier one, to prove the later one isn't just "the first"
    later = _admin(km)
    _burn(app, later.key_id)
    assert _usage(client, later.key)["is_exhausted"] is False


def test_admin_can_route_and_count_tokens_past_the_cap(tmp_path):
    km, _, app, client = _build(tmp_path, unlimited=True)
    admin = _admin(km)
    _burn(app, admin.key_id)
    r = client.post("/models/route", headers=_auth(admin.key), json={"model_id": "model-a"})
    assert r.status_code == 200, r.text
    r = client.get("/usage/remaining", params={"model_id": "model-a"}, headers=_auth(admin.key))
    assert r.status_code == 200 and r.json()["is_exhausted"] is False


# --- gatekeeper lifetime caps / quotas ---------------------------------------

def test_gatekeeper_skips_lifetime_caps_for_admin_only(tmp_path):
    km = Keymaster(store_dir=tmp_path / "km", auto_rotate=False)
    gk = Gatekeeper(keymaster=km, data_dir=tmp_path / "gk", log_to_file=False,
                    admin_unlimited=True)
    admin = _admin(km, usage_cap=1, request_limit=1)
    user = _user(km, usage_cap=1, request_limit=1)
    for meta in (admin, user):
        gk.record_usage(meta.key_id, endpoint="/x", tokens_used=50)
    gk.check_quota(admin.key_id, endpoint="/x", tokens_requested=10**9)  # no raise
    with pytest.raises(QuotaViolation):
        gk.check_quota(user.key_id, endpoint="/x")


def test_gatekeeper_still_enforces_for_admin_when_off(tmp_path):
    km = Keymaster(store_dir=tmp_path / "km", auto_rotate=False)
    gk = Gatekeeper(keymaster=km, data_dir=tmp_path / "gk", log_to_file=False,
                    admin_unlimited=False)
    admin = _admin(km, usage_cap=1)
    gk.record_usage(admin.key_id, endpoint="/x", tokens_used=50)
    with pytest.raises(QuotaViolation):
        gk.check_quota(admin.key_id, endpoint="/x")


def test_gatekeeper_unknown_key_is_still_refused_when_unlimited(tmp_path):
    km = Keymaster(store_dir=tmp_path / "km", auto_rotate=False)
    gk = Gatekeeper(keymaster=km, data_dir=tmp_path / "gk", log_to_file=False,
                    admin_unlimited=True)
    with pytest.raises(QuotaViolation):
        gk.check_quota("no-such-key")


def test_gatekeeper_reads_env_when_not_told(tmp_path, monkeypatch):
    km = Keymaster(store_dir=tmp_path / "km", auto_rotate=False)
    monkeypatch.setenv("T1_ADMIN_UNLIMITED", "1")
    assert Gatekeeper(keymaster=km, data_dir=tmp_path / "a", log_to_file=False).admin_unlimited
    monkeypatch.delenv("T1_ADMIN_UNLIMITED")
    assert not Gatekeeper(keymaster=km, data_dir=tmp_path / "b", log_to_file=False).admin_unlimited


# --- HTTP rate limiting ------------------------------------------------------

_TIGHT = [{"name": "tight", "capacity": 2, "refill_per_second": 0, "applies_to": ["key"]}]


def _hits(client, key: str, n: int = 6) -> list[int]:
    return [client.get("/models", headers=_auth(key)).status_code for _ in range(n)]


def test_admin_is_not_rate_limited_but_users_are(tmp_path):
    km, _, _, client = _build(tmp_path, unlimited=True, rules=_TIGHT)
    admin, user = _admin(km), _user(km)
    assert set(_hits(client, admin.key)) == {200}
    codes = _hits(client, user.key)
    assert codes[:2] == [200, 200] and 429 in codes


def test_admin_is_rate_limited_when_setting_is_off(tmp_path):
    km, _, _, client = _build(tmp_path, unlimited=False, rules=_TIGHT)
    assert 429 in _hits(client, _admin(km).key)


def test_a_bad_credential_is_not_exempt(tmp_path):
    _, _, _, client = _build(tmp_path, unlimited=True, rules=_TIGHT)
    codes = _hits(client, "T1_not-a-real-key")
    assert 429 in codes  # rejected by the limiter before auth even speaks


def test_limiter_exempt_skips_rules_and_forced_limits():
    forced_calls = []
    limiter = RateLimiter(
        [RateRule(name="r", capacity=1, refill_per_second=0, applies_to=("key",))],
        forced_limit_lookup=lambda kind, ident: forced_calls.append((kind, ident)),
    )
    subjects = [Subject("key", "k")]
    for _ in range(5):
        limiter.check(subjects, exempt=True)
    assert forced_calls == []
    limiter.check(subjects)  # first one fits the bucket, and was not pre-drained
    with pytest.raises(T1APIError):
        limiter.check(subjects)


# --- config ------------------------------------------------------------------

def test_config_reads_env(monkeypatch):
    monkeypatch.delenv("T1_ADMIN_UNLIMITED", raising=False)
    assert T1APIConfig().admin_unlimited is False
    monkeypatch.setenv("T1_ADMIN_UNLIMITED", "1")
    cfg = T1APIConfig()
    assert cfg.admin_unlimited is True
    assert cfg.public_dict()["admin_unlimited"] is True


def test_production_mode_still_starts_with_it_on(tmp_path):
    """It is a choice, not a fault: it must never be what stops a server."""
    cfg = T1APIConfig(
        admin_unlimited=True, environment="production",
        token_secret="test-secret-value-that-is-long-enough",
    )
    assert not any("T1_ADMIN_UNLIMITED" in p for p in cfg.production_problems())


def test_startup_logs_a_warning(tmp_path, caplog):
    import logging

    with caplog.at_level(logging.WARNING, logger="hypernix.t1api.app"):
        _build(tmp_path, unlimited=True)
    assert any("T1_ADMIN_UNLIMITED" in r.getMessage() for r in caplog.records)
