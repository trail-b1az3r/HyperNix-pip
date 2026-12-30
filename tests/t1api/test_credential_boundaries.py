"""What a credential may do, and what follows a key when it is rotated (0.73.3.post1)."""
from __future__ import annotations

import contextlib
import secrets
import threading
import time

import pytest

fastapi = pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from hypernix.security.gatekeeper import Gatekeeper  # noqa: E402
from hypernix.security.keymaster import Keymaster, KeyScope, KeyType  # noqa: E402
from hypernix.security.t2keys import T2KeyGenerator  # noqa: E402
from hypernix.t1api.app import create_app  # noqa: E402
from hypernix.t1api.config import T1APIConfig  # noqa: E402
from hypernix.t1api.errors import T1APIError  # noqa: E402
from hypernix.t1api.maintenance import MaintenanceScheduler  # noqa: E402
from hypernix.t1api.registry import ModelEntry, ModelPricing, ModelRegistry, ModelStatus  # noqa: E402

ALL = {KeyScope.ADMIN, KeyScope.READ, KeyScope.WRITE}


def _model(model_id: str) -> ModelEntry:
    return ModelEntry(
        model_id=model_id, display_name=model_id, version="1.0", total_parameters=7.0,
        active_parameters=None, architecture="dense", supported_tasks=["chat"], availability="public",
        minimum_plan="free", free_tier_available=True, api_available=True, local_available=True,
        remote_available=True, context_limit=8000, input_token_limit=8000, output_token_limit=2000,
        tool_call_limit=4, pricing=ModelPricing(input_price_per_1k=1.0, output_price_per_1k=2.0),
        routing_priority=10, fallback_model=None, license="apache-2.0", status=ModelStatus.AVAILABLE,
    )


@pytest.fixture
def km(tmp_path) -> Keymaster:
    return Keymaster(store_dir=tmp_path / "keymaster", auto_rotate=False)


@pytest.fixture
def app(km, tmp_path, monkeypatch):
    monkeypatch.setenv("T1_ACCOUNTS_ENABLED", "1")
    monkeypatch.setenv("T1_ACCOUNTS_REGISTRATION", "open")
    registry = ModelRegistry()
    registry.register(_model("model-a"))
    registry.register(_model("model-b"))
    config = T1APIConfig(
        token_secret=secrets.token_hex(32), db_path=str(tmp_path / "t1.sqlite3"),
        module_storage_dir=str(tmp_path / "modules"), hyperlink_files_dir=str(tmp_path / "files"),
        backup_dir=str(tmp_path / "backups"), default_plan="free", hf_token="", mcp_enabled=True)
    gk = Gatekeeper(keymaster=km, data_dir=tmp_path / "gatekeeper", log_to_file=False)
    return create_app(config=config, keymaster=km, gatekeeper=gk, registry=registry)


@pytest.fixture
def client(app) -> TestClient:
    return TestClient(app, client=("203.0.113.9", 5000), raise_server_exceptions=False)


@pytest.fixture
def admin(km):
    return km.create(key_type=KeyType.ADMIN, scopes=ALL)


@pytest.fixture
def user(km):
    return km.create(key_type=KeyType.USER, scopes={KeyScope.READ})


def _auth(key: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {key}"}


class TestRotatingNeedsTheWholeKey:
    @pytest.mark.parametrize("scopes", [["read"], None])
    def test_a_scoped_token_cannot_trade_itself_for_the_key(self, client, km, admin, scopes):
        token = client.post("/auth/token", json={"key": admin.key, "scopes": scopes}).json()["token"]
        r = client.post("/auth/t1/rotate", headers=_auth(token))
        assert r.status_code == 403 and "T1_" not in r.text
        assert km.get(admin.key_id) is not None, "the owner's key must still work"

    def test_nor_can_a_t2s_spelling_of_an_admin_key(self, client, km, admin):
        admin = km.create(key_type=KeyType.ADMIN, scopes=ALL, body_length=26)
        short = T2KeyGenerator.from_t1(admin.key, access_level=1, family="T2S").raw
        assert client.post("/auth/t1/rotate", headers=_auth(short)).status_code == 403

    def test_the_key_itself_still_rotates(self, client, user):
        r = client.post("/auth/t1/rotate", headers=_auth(user.key))
        assert r.status_code == 200 and r.json()["key"] != user.key

    @pytest.mark.parametrize("scopes", [[], ["bogus"]])
    def test_a_token_for_no_scope_or_an_unknown_one_is_refused(self, client, user, scopes):
        assert client.post("/auth/token", json={"key": user.key, "scopes": scopes}).status_code == 422


class TestUndoingAPromotion:
    def _promote(self, client, admin, user):
        r = client.post("/auth/t1/admin/rotate", headers=_auth(admin.key),
                        json={"target_key_id": user.key_id, "promote_to_admin": True})
        assert r.status_code == 200
        return r.json()

    def test_the_old_key_is_what_it_was(self, client, admin, user):
        self._promote(client, admin, user)
        assert client.post("/t1/auth/undo", json={}, headers=_auth(admin.key)).status_code == 200
        who = client.post("/auth/t1/validate", json={"key": user.key}).json()
        assert (who["key_type"], who["scopes"], who["is_admin"]) == ("user", ["read"], False)
        assert client.get("/t1/auth/history", headers=_auth(user.key)).status_code == 403

    def test_redo_promotes_it_again(self, client, admin, user):
        promoted = self._promote(client, admin, user)
        client.post("/t1/auth/undo", json={}, headers=_auth(admin.key))
        assert client.post("/t1/auth/redo", json={}, headers=_auth(admin.key)).status_code == 200
        assert client.post("/auth/t1/validate", json={"key": promoted["key"]}).json()["is_admin"] is True

    def test_an_entry_recorded_before_scopes_were(self, client, app, admin, user):
        promoted = self._promote(client, admin, user)
        history = app.state.t1_auth_history
        from hypernix.t1api.authhistory import AuthOp

        history.record(AuthOp.ROTATE, actor="t", target_key_id=promoted["key_id"], summary="old",
                       payload={"previous_key": user.key, "new_key": promoted["key"],
                                "previous_type": "user", "new_type": "admin"})
        client.post("/t1/auth/undo", json={}, headers=_auth(admin.key))
        who = client.post("/auth/t1/validate", json={"key": user.key}).json()
        assert who["is_admin"] is False and who["scopes"] == ["read"]


class TestARotatedKeyKeepsItsRestrictions:
    def _restrict(self, client, app, admin, key_id):
        app.state.t1_key_directory.assign(key_id, assigned_by="test", allowed_models=["model-b"])
        app.state.t1_usage_meter.record(key_id=key_id, model_id="model-b", input_tokens=8000)
        assert client.post("/security/limits", headers=_auth(admin.key), json={
            "subject_type": "key", "subject_id": key_id, "requests_per_window": 50,
            "window_seconds": 3600}).status_code == 200
        app.state.t1_conceal.set(key_id, True)

    def _check(self, app, key_id):
        assert app.state.t1_key_directory.get_assignment(key_id).allowed_models == ["model-b"]
        assert app.state.t1_usage_meter.snapshot_for_model(key_id, "model-b").is_exhausted
        assert app.state.t1_network_policy.get_limit("key", key_id).requests_per_window == 50
        assert app.state.t1_conceal.is_concealed(key_id)

    def test_after_rotating_itself(self, client, app, admin, user):
        self._restrict(client, app, admin, user.key_id)
        new = client.post("/auth/t1/rotate", headers=_auth(user.key)).json()
        self._check(app, new["key_id"])
        assert app.state.t1_key_directory.get_assignment(user.key_id) is None

    def test_after_a_promotion(self, client, app, admin, user):
        self._restrict(client, app, admin, user.key_id)
        new = client.post("/auth/t1/admin/rotate", headers=_auth(admin.key),
                          json={"target_key_id": user.key_id, "promote_to_admin": True}).json()
        assert app.state.t1_key_directory.get_assignment(new["key_id"]).allowed_models == ["model-b"]

    def test_its_web_account_can_still_see_and_revoke_it(self, app, client):
        web = TestClient(app, client=("127.0.0.1", 5000), base_url="http://127.0.0.1")
        r = web.post("/accounts/register", json={"username": "ada", "password": "correct horse battery"})
        assert r.status_code == 200, r.text
        csrf = {"X-T1-CSRF": r.json()["csrf_token"]}
        web.cookies.set("t1_session", r.cookies.get("t1_session") or next(iter(r.cookies.values()), ""))
        minted = web.post("/accounts/keys", json={}, headers=csrf)
        assert minted.status_code == 200, minted.text
        new = client.post("/auth/t1/rotate", headers=_auth(minted.json()["key"])).json()
        assert [k["key_id"] for k in web.get("/accounts/keys").json()["keys"]] == [new["key_id"]]
        assert web.delete(f"/accounts/keys/{new['key_id']}", headers=csrf).status_code == 200
        assert client.get("/usage/current", headers=_auth(new["key"])).status_code == 401


class TestForcedLimits:
    def _limit(self, client, admin, user, **limit):
        r = client.post("/security/limits", headers=_auth(admin.key), json={
            "subject_type": "key", "subject_id": user.key_id, "window_seconds": 3600, **limit})
        assert r.status_code == 200, r.text

    def test_a_request_limit_is_enforced(self, client, admin, user):
        self._limit(client, admin, user, requests_per_window=2)
        codes = [client.get("/usage/current", headers=_auth(user.key)).status_code for _ in range(4)]
        assert codes == [200, 200, 429, 429]

    def test_a_scoped_token_counts_against_its_key(self, client, admin, user):
        self._limit(client, admin, user, requests_per_window=1)
        token = client.post("/auth/token", json={"key": user.key}).json()["token"]
        assert client.get("/usage/current", headers=_auth(user.key)).status_code == 200
        assert client.get("/usage/current", headers=_auth(token)).status_code == 429

    def test_a_token_limit_is_enforced(self, client, app, admin, user):
        self._limit(client, admin, user, tokens_per_window=100)
        assert client.get("/usage/current", headers=_auth(user.key)).status_code == 200
        app.state.t1_usage_meter.record(key_id=user.key_id, model_id="model-a", output_tokens=100)
        assert client.get("/usage/current", headers=_auth(user.key)).status_code == 429

    def test_the_caller_sees_the_budget_it_is_held_to(self, client, user):
        for _ in range(5):
            r = client.get("/security/rate-limits", headers=_auth(user.key))
        rule = next(x for x in r.json()["rules"] if x["rule"] == "per_key_default")
        assert rule["remaining"] < rule["capacity"]


    def test_a_t2_key_and_a_phone_on_hyperlink_spend_it_too(self, client, app, admin, user):
        self._limit(client, admin, user, requests_per_window=1)
        t2 = T2KeyGenerator.from_t1(user.key, access_level=1).raw
        assert client.get("/hyperlink/sessions", headers=_auth(t2)).status_code == 200
        assert client.get("/hyperlink/sessions", headers=_auth(t2)).status_code == 429
        registry = app.state.t1_device_registry
        code = registry.create_code(created_by=user.key_id).code
        phone = registry.redeem(code, device_name="phone")[1]
        assert client.get("/hyperlink/sessions", headers=_auth(phone)).status_code == 429


class TestForcedLimitsOnAServer:
    def _limit(self, client, admin, server_id, **limit):
        r = client.post("/security/limits", headers=_auth(admin.key), json={
            "subject_type": "server", "subject_id": server_id, "window_seconds": 3600, **limit})
        assert r.status_code == 200, r.text

    def _get(self, client, key):
        return client.get("/usage/current", headers=_auth(key)).status_code

    def test_this_server_is_shared_by_every_key(self, client, app, km, admin, user):
        app.state.t1_config.server_id = "00007-A1"
        other = km.create(key_type=KeyType.USER, scopes={KeyScope.READ}).key
        self._limit(client, admin, "00007-A1", requests_per_window=2)
        assert [self._get(client, k) for k in (user.key, other, user.key, other)] == [200, 200, 429, 429]

    def test_another_server_covers_only_the_keys_assigned_to_it(self, client, app, km, admin, user):
        other = km.create(key_type=KeyType.USER, scopes={KeyScope.READ}).key
        app.state.t1_key_directory.assign(user.key_id, assigned_by="test", server_ids=["edge-1"])
        self._limit(client, admin, "edge-1", requests_per_window=1)
        assert [self._get(client, user.key), self._get(client, user.key)] == [200, 429]
        assert [self._get(client, other), self._get(client, other)] == [200, 200]

    def test_tokens(self, client, app, admin, user):
        app.state.t1_config.server_id = "00007-A1"
        self._limit(client, admin, "00007-A1", tokens_per_window=100)
        assert self._get(client, user.key) == 200
        app.state.t1_usage_meter.record(key_id="someone-else", model_id="model-a", output_tokens=100)
        assert self._get(client, user.key) == 429

    def test_an_admin_can_always_take_it_off(self, client, app, admin, user):
        app.state.t1_config.server_id = "00007-A1"
        app.state.t1_config.admin_unlimited = False
        self._limit(client, admin, "00007-A1", requests_per_window=1)
        assert [self._get(client, admin.key), self._get(client, admin.key)] == [200, 429]
        assert client.delete("/security/limits/server/00007-A1", headers=_auth(admin.key)).status_code == 200
        assert self._get(client, user.key) == 200


class TestJobsAndEventsNeedACredential:
    @pytest.fixture
    def job(self, app, user):
        running = threading.Event()

        def wait(_payload, cancel):
            running.set()
            cancel.wait(20)
            raise RuntimeError("cancelled")

        app.state.t1_job_queue.register_handler("wait", wait)
        entry = app.state.t1_job_queue.submit("wait", {}, created_by=user.key_id)
        assert running.wait(10)
        yield entry.job_id
        with contextlib.suppress(T1APIError):    # already cancelled by the test
            app.state.t1_job_queue.cancel(entry.job_id)

    def test_without_one_is_a_401(self, client, job):
        assert client.get("/events").status_code == 401
        assert client.get("/events/stream").status_code == 401
        assert client.get(f"/jobs/{job}").status_code == 401
        assert client.post(f"/jobs/{job}/cancel").status_code == 401

    def test_somebody_elses_job_is_not_found(self, client, km, admin, user, job):
        other = km.create(key_type=KeyType.USER, scopes={KeyScope.READ, KeyScope.WRITE}).key
        assert client.get(f"/jobs/{job}", headers=_auth(other)).status_code == 404
        assert client.post(f"/jobs/{job}/cancel", headers=_auth(other)).status_code == 404
        assert client.get(f"/jobs/{job}", headers=_auth(user.key)).status_code == 200
        assert client.get(f"/jobs/{job}", headers=_auth(admin.key)).status_code == 200

    def test_a_job_that_raises_because_it_was_cancelled_is_cancelled(self, client, user, job):
        assert client.post(f"/jobs/{job}/cancel", headers=_auth(user.key)).status_code == 200
        deadline = time.monotonic() + 10
        while (status := client.get(f"/jobs/{job}", headers=_auth(user.key)).json()["job"]["status"]) == "running":
            assert time.monotonic() < deadline
            time.sleep(0.02)
        assert status == "cancelled"


class TestBadInputIsNotA500:
    def test_a_token_that_is_not_ascii(self, client):
        r = client.get("/usage/current", headers={"Authorization": "Bearer T1S.é.x".encode()})
        assert r.status_code == 401

    @pytest.mark.parametrize("path", ["/accounts/login", "/accounts/register"])
    @pytest.mark.parametrize("raw", [b"[]", b"nope", b'{"username": "ada", "password": 12345678901234}',
                                     b'{"username": "ada", "password": "\\ud800 long enough password"}'])
    def test_an_accounts_body(self, client, path, raw):
        assert client.post(path, content=raw).status_code == 422

    @pytest.mark.parametrize("path", ["/security/network?kind=x", "/keys?key_type=x",
                                      "/t1/auth/history?limit=99999999999999999999",
                                      "/usage/history?offset=99999999999999999999"])
    def test_a_query(self, client, admin, path):
        assert client.get(path, headers=_auth(admin.key)).status_code == 422


def test_a_restart_timer_stops_what_shutdown_would(app, monkeypatch):
    """exec replaces the process, so the app's own shutdown never runs."""
    from hypernix.t1api import maintenance

    order: list[str] = []
    monkeypatch.setattr(app.state.t1_runner, "unload", lambda: order.append("unload"))
    monkeypatch.setattr(maintenance, "restart_process", lambda before=None: (before(), order.append("exec")))
    scheduler: MaintenanceScheduler = app.state.t1_maintenance
    scheduler._restart()
    assert order == ["unload", "exec"]


def test_a_slow_mcp_tool_does_not_run_on_the_event_loop(client, user, monkeypatch):
    from hypernix.t1api.routers import mcp

    seen: dict[str, bool] = {}

    class Server:
        def handle_text(self, *_a, **_k):
            import asyncio

            try:
                asyncio.get_running_loop()
                seen["on_loop"] = True
            except RuntimeError:
                seen["on_loop"] = False
            return {"jsonrpc": "2.0", "id": 1, "result": {}}

    monkeypatch.setattr(mcp, "_server_for", lambda *a, **k: Server())
    r = client.post("/mcp", headers=_auth(user.key), json={"jsonrpc": "2.0", "id": 1, "method": "ping"})
    assert r.status_code == 200 and seen == {"on_loop": False}


def test_a_bootstrap_key_is_refused_through_a_proxy_on_the_same_machine(app, km):
    """cloudflared or caddy here makes every request arrive from 127.0.0.1."""
    from hypernix.t1api.bootstrap import BOOTSTRAP_TAG

    boot = km.create(key_type=KeyType.ADMIN, scopes=ALL, prefix="bootstrap",
                     tags={BOOTSTRAP_TAG: "1", "local_only": "1"}).key
    local = TestClient(app, client=("127.0.0.1", 5000))
    assert local.get("/usage/current", headers=_auth(boot)).status_code == 200
    proxied = local.get("/usage/current", headers={**_auth(boot), "X-Forwarded-For": "198.51.100.7"})
    assert proxied.status_code == 403
