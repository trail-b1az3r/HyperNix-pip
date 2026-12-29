"""``/ai/v1`` (the OpenAI API) and ``/authme``, new in 0.73.4.

Routed against a fake OpenAI backend, as ``/v1/messages`` is tested.
"""
from __future__ import annotations

import json
from unittest import mock

import pytest

fastapi = pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from hypernix.security.gatekeeper import Gatekeeper  # noqa: E402
from hypernix.security.keymaster import Keymaster, KeyScope, KeyType  # noqa: E402
from hypernix.t1api.app import create_app  # noqa: E402
from hypernix.t1api.bootstrap import BOOTSTRAP_TAG  # noqa: E402
from hypernix.t1api.config import T1APIConfig  # noqa: E402
from hypernix.t1api.registry import ModelEntry, ModelPricing, ModelRegistry, ModelStatus  # noqa: E402

BRIDGE = "hypernix.t1api.routers.inference.LMStudioBridge"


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


def _config(tmp_path, **kw) -> T1APIConfig:
    return T1APIConfig(token_secret="test-secret-value-that-is-long-enough",
                       db_path=str(tmp_path / "t1.sqlite3"), module_storage_dir=str(tmp_path / "modules"),
                       hyperlink_files_dir=str(tmp_path / "files"), lmstudio_url="http://lmstudio.test:1234",
                       default_plan="free", claude_code_model="model-a", **kw)


def _app(km, tmp_path, *more_models, **kw):
    gk = Gatekeeper(keymaster=km, data_dir=tmp_path / "gatekeeper", log_to_file=False)
    registry = ModelRegistry()
    for model_id in ("model-a", *more_models):
        registry.register(_model(model_id))
    return create_app(config=_config(tmp_path, **kw), keymaster=km, gatekeeper=gk, registry=registry)


@pytest.fixture
def client(km, tmp_path) -> TestClient:
    return TestClient(_app(km, tmp_path), client=("203.0.113.9", 5000))


@pytest.fixture
def key(km) -> str:
    return km.create(key_type=KeyType.USER, scopes={KeyScope.READ, KeyScope.WRITE}).key


def _backend(content="hi there"):
    instance = mock.MagicMock()
    instance.base_url = "http://lmstudio.test:1234"
    instance.chat.return_value = {"id": "x", "choices": [{"index": 0, "message": {"role": "assistant",
                                  "content": content}, "finish_reason": "stop"}],
                                  "usage": {"prompt_tokens": 12, "completion_tokens": 3}}
    instance.chat_stream.return_value = iter([
        {"choices": [{"index": 0, "delta": {"content": "hi"}}]},
        {"choices": [{"index": 0, "delta": {"content": " there"}, "finish_reason": "stop"}]},
        {"choices": [], "usage": {"prompt_tokens": 12, "completion_tokens": 2}},
    ])
    instance.embeddings.return_value = {"data": [{"embedding": [0.1, 0.2]}], "usage": {"prompt_tokens": 2}}
    return instance


BODY = {"model": "model-a", "messages": [{"role": "user", "content": "hello"}]}


def _auth(key):
    return {"Authorization": f"Bearer {key}"}


class TestOpenAI:
    def test_needs_a_key_from_a_public_address(self, client):
        r = client.post("/ai/v1/chat/completions", json=BODY)
        assert r.status_code == 401
        assert r.json()["error"]["type"] == "invalid_request_error"

    def test_a_chat_completion(self, client, key):
        with mock.patch(BRIDGE) as bridge:
            bridge.return_value = _backend()
            r = client.post("/ai/v1/chat/completions", json=BODY, headers=_auth(key))
        assert r.status_code == 200, r.text
        body = r.json()
        assert body["object"] == "chat.completion" and body["model"] == "model-a"
        assert body["choices"][0]["message"]["content"] == "hi there"
        assert body["usage"] == {"prompt_tokens": 12, "completion_tokens": 3, "total_tokens": 15}

    def test_a_gpt_name_means_the_default_model(self, client, key):
        with mock.patch(BRIDGE) as bridge:
            bridge.return_value = _backend()
            r = client.post("/ai/v1/chat/completions", json={**BODY, "model": "gpt-4o-mini"}, headers=_auth(key))
        assert r.status_code == 200 and r.json()["model"] == "model-a"
        assert bridge.return_value.chat.call_args.kwargs["model"] == "model-a"

    def test_options_reach_the_backend(self, client, key):
        with mock.patch(BRIDGE) as bridge:
            bridge.return_value = _backend()
            client.post("/ai/v1/chat/completions", headers=_auth(key),
                        json={**BODY, "max_tokens": 9, "stop": "END", "seed": 3, "temperature": 0.2})
        kwargs = bridge.return_value.chat.call_args.kwargs
        assert kwargs["max_tokens"] == 9 and kwargs["stop"] == ["END"] and kwargs["temperature"] == 0.2
        assert kwargs["extra"] == {"seed": 3}

    def test_a_stream(self, client, key):
        with mock.patch(BRIDGE) as bridge:
            bridge.return_value = _backend()
            r = client.post("/ai/v1/chat/completions", headers=_auth(key),
                            json={**BODY, "stream": True, "stream_options": {"include_usage": True}})
        assert r.status_code == 200 and r.headers["content-type"].startswith("text/event-stream")
        lines = [ln[6:] for ln in r.text.splitlines() if ln.startswith("data: ")]
        assert lines[-1] == "[DONE]"
        chunks = [json.loads(ln) for ln in lines[:-1]]
        text = "".join(c["choices"][0]["delta"].get("content", "") for c in chunks if c["choices"])
        assert text == "hi there"
        assert all(c["object"] == "chat.completion.chunk" and c["model"] == "model-a" for c in chunks)
        assert chunks[-1]["usage"]["completion_tokens"] == 2

    def test_legacy_completions(self, client, key):
        with mock.patch(BRIDGE) as bridge:
            bridge.return_value = _backend("42")
            r = client.post("/ai/v1/completions", headers=_auth(key), json={"model": "model-a", "prompt": "6*7="})
        assert r.status_code == 200
        assert r.json()["object"] == "text_completion" and r.json()["choices"][0]["text"] == "42"
        assert bridge.return_value.chat.call_args.args[0] == [{"role": "user", "content": "6*7="}]

    def test_embeddings(self, client, key):
        with mock.patch(BRIDGE) as bridge:
            bridge.return_value = _backend()
            r = client.post("/ai/v1/embeddings", headers=_auth(key), json={"model": "model-a", "input": "hi"})
        assert r.status_code == 200, r.text
        assert r.json()["data"][0]["embedding"] == [0.1, 0.2]

    def test_models(self, client, key):
        r = client.get("/ai/v1/models", headers=_auth(key))
        assert r.status_code == 200
        assert [m["id"] for m in r.json()["data"]] == ["model-a"]
        assert client.get("/ai/v1/models/model-a", headers=_auth(key)).json()["id"] == "model-a"
        assert client.get("/ai/v1/models/nope", headers=_auth(key)).status_code == 404

    def test_bad_requests(self, client, key):
        assert client.post("/ai/v1/chat/completions", headers=_auth(key), json={"model": "model-a"}).status_code == 400
        assert client.post("/ai/v1/chat/completions", headers=_auth(key), content=b"nope").status_code == 400
        r = client.post("/ai/v1/chat/completions", headers=_auth(key), json={**BODY, "max_tokens": 0})
        assert r.status_code == 400 and r.json()["error"]["param"] == "max_tokens"

    def test_can_be_turned_off(self, km, tmp_path, key):
        off = TestClient(_app(km, tmp_path, openai_enabled=False), client=("203.0.113.9", 5000))
        assert off.get("/ai/v1/models", headers=_auth(key)).status_code == 404

    def test_a_registered_model_named_like_openais_is_itself(self, km, tmp_path, key):
        client = TestClient(_app(km, tmp_path, "gpt-oss-20b"), client=("203.0.113.9", 5000))
        with mock.patch(BRIDGE) as bridge:
            bridge.return_value = _backend()
            r = client.post("/ai/v1/chat/completions", json={**BODY, "model": "gpt-oss-20b"}, headers=_auth(key))
        assert r.json()["model"] == "gpt-oss-20b"
        assert bridge.return_value.chat.call_args.kwargs["model"] == "gpt-oss-20b"

    def test_models_lists_only_what_a_narrowed_key_may_call(self, km, tmp_path):
        meta = km.create(key_type=KeyType.USER, scopes={KeyScope.READ, KeyScope.WRITE})
        app = _app(km, tmp_path, "model-b")
        client = TestClient(app, client=("203.0.113.9", 5000))
        app.state.t1_key_directory.assign(meta.key_id, assigned_by="test", allowed_models=["model-b"])
        assert [m["id"] for m in client.get("/ai/v1/models", headers=_auth(meta.key)).json()["data"]] == ["model-b"]
        assert client.get("/ai/v1/models/model-a", headers=_auth(meta.key)).status_code == 404

    @pytest.mark.parametrize("change", [
        {"messages": ["hi"]}, {"stream": True, "stream_options": "yes"}, {"max_tokens": True},
    ])
    def test_a_body_of_the_wrong_shape_is_a_400(self, client, key, change):
        r = client.post("/ai/v1/chat/completions", headers=_auth(key), json={**BODY, **change})
        assert r.status_code == 400 and r.json()["error"]["param"] in ("messages", "stream_options", "max_tokens")

    @pytest.mark.parametrize("raw", [b'{"a": "\xff"}', b"[" * 200_000])
    def test_a_body_that_cannot_be_decoded_is_a_400(self, client, key, raw):
        assert client.post("/ai/v1/chat/completions", headers=_auth(key), content=raw).status_code == 400

    @pytest.mark.parametrize("prompt", [[1, 2, 3], ["one", "two"]])
    def test_a_prompt_list_is_not_run_together(self, client, key, prompt):
        with mock.patch(BRIDGE) as bridge:
            bridge.return_value = _backend()
            r = client.post("/ai/v1/completions", headers=_auth(key), json={"model": "model-a", "prompt": prompt})
            assert r.status_code == 400 and r.json()["error"]["param"] == "prompt"
            bridge.return_value.chat.assert_not_called()
            one = client.post("/ai/v1/completions", headers=_auth(key), json={"model": "model-a", "prompt": ["one"]})
        assert one.status_code == 200

    def test_tool_calls_and_reasoning_are_metered_without_backend_usage(self, km, tmp_path):
        meta = km.create(key_type=KeyType.USER, scopes={KeyScope.READ, KeyScope.WRITE})
        app = _app(km, tmp_path)
        client = TestClient(app, client=("203.0.113.9", 5000))
        with mock.patch(BRIDGE) as bridge:
            bridge.return_value = _backend()
            bridge.return_value.chat_stream.return_value = iter([
                {"choices": [{"index": 0, "delta": {"reasoning_content": "r" * 400}}]},
                {"choices": [{"index": 0, "delta": {"tool_calls": [
                    {"index": 0, "function": {"name": "f", "arguments": "a" * 399}}]}}]},
            ])
            client.post("/ai/v1/chat/completions", headers=_auth(meta.key), json={**BODY, "stream": True})
        assert app.state.t1_usage_meter.snapshot_for_model(meta.key_id, "model-a").output_tokens_used == 200


class TestAuthme:
    def test_the_page(self, client):
        r = client.get("/authme")
        assert r.status_code == 200 and "T1 key" in r.text
        assert "connect-src 'self'" in r.headers["content-security-policy"]

    def test_whoami(self, client, key, km):
        r = client.get("/authme/whoami", headers=_auth(key))
        assert r.status_code == 200, r.text
        body = r.json()
        assert body["authenticated"] and not body["keyless"] and body["key_type"] == "user"
        assert body["scopes"] == ["read", "write"] and body["openai_base_path"] == "/ai/v1"

    def test_whoami_without_a_key(self, client):
        r = client.get("/authme/whoami")
        assert r.status_code == 401 and r.json()["authenticated"] is False

    def test_can_be_turned_off(self, km, tmp_path):
        off = TestClient(_app(km, tmp_path, authme_enabled=False))
        assert off.get("/authme").status_code == 404


class TestThroughATunnel:
    """cloudflared or caddy on the same machine: every request is from 127.0.0.1."""

    def test_keyless_mode_never_reaches_through_a_proxy(self, km, tmp_path):
        app = _app(km, tmp_path, trusted_network=True)
        local = TestClient(app, client=("127.0.0.1", 5000))
        assert local.get("/authme/whoami").json()["keyless"] is True
        proxied = local.get("/authme/whoami", headers={"X-Forwarded-For": "198.51.100.7"})
        assert proxied.status_code == 401

    def test_a_bootstrap_key_is_refused_through_a_proxy(self, km, tmp_path):
        boot = km.create(key_type=KeyType.ADMIN, scopes={KeyScope.ADMIN, KeyScope.READ, KeyScope.WRITE},
                         prefix="bootstrap", tags={BOOTSTRAP_TAG: "1", "local_only": "1"}).key
        local = TestClient(_app(km, tmp_path), client=("127.0.0.1", 5000))
        assert local.get("/authme/whoami", headers=_auth(boot)).status_code == 200
        proxied = local.get("/authme/whoami", headers={**_auth(boot), "X-Forwarded-For": "198.51.100.7"})
        assert proxied.status_code == 403


def test_a_backend_failure_does_not_leak_its_details(km, tmp_path, key):
    from hypernix.bridge.lmstudio import LMStudioError

    client = TestClient(_app(km, tmp_path), client=("203.0.113.9", 5000))
    with mock.patch(BRIDGE) as bridge:
        backend = _backend()
        backend.chat.side_effect = LMStudioError("connection refused at /home/ceo/secret/path")
        bridge.return_value = backend
        r = client.post("/ai/v1/chat/completions", json=BODY, headers=_auth(key))
    assert r.status_code == 503
    assert "/home/ceo" not in r.text and "could not answer" in r.json()["error"]["message"]
