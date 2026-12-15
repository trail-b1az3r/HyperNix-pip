"""HyperLink notifications (0.73.3): a finished chat reply and a new
release land in a feed every client can read, and a device that
registered an APNs token also gets the push queued.
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from hypernix.hyperlink.inbox import BROADCAST, Inbox, UpdateWatcher
from hypernix.t1api.db import SQLiteBackend


def _inbox(tmp_path):
    return Inbox(SQLiteBackend(str(tmp_path / "inbox.sqlite3")))


class TestTheInbox:
    def test_items_are_per_owner_and_broadcasts_reach_everyone(self, tmp_path):
        box = _inbox(tmp_path)
        box.post(owner="ann", event="chat.reply", title="Bread", body="Knead it")
        box.post(owner="bob", event="chat.reply", title="Cars", body="Vroom")
        box.post(owner=BROADCAST, event="update.available", title="HyperNix 9 is out")
        items, unread, latest = box.list("ann")
        assert [i.title for i in items] == ["HyperNix 9 is out", "Bread"]
        assert unread == 2 and latest == items[0].seq

    def test_after_returns_only_what_is_new(self, tmp_path):
        box = _inbox(tmp_path)
        box.post(owner="ann", event="chat.reply", title="one")
        _, _, latest = box.list("ann")
        box.post(owner="ann", event="chat.reply", title="two")
        items, _, _ = box.list("ann", after=latest)
        assert [i.title for i in items] == ["two"]

    def test_mark_read(self, tmp_path):
        box = _inbox(tmp_path)
        box.post(owner="ann", event="chat.reply", title="one")
        box.post(owner="ann", event="chat.reply", title="two")
        items, _, _ = box.list("ann")
        box.mark_read("ann", items[-1].seq)
        assert box.list("ann")[1] == 1
        box.mark_read("ann")
        items, unread, _ = box.list("ann")
        assert unread == 0 and all(i.read for i in items)

    def test_dedupe_key_posts_once(self, tmp_path):
        box = _inbox(tmp_path)
        assert box.post(owner=BROADCAST, event="update.available", title="x", dedupe_key="update:1")
        assert not box.post(owner=BROADCAST, event="update.available", title="x", dedupe_key="update:1")
        assert len(box.list("ann")[0]) == 1


class TestTheUpdateWatcher:
    def test_a_newer_release_is_posted_once(self, tmp_path):
        box = _inbox(tmp_path)
        info = SimpleNamespace(status="outdated", latest="0.74.0", installed="0.73.3")
        watch = UpdateWatcher(box, checker=lambda: info)
        assert watch.check() is True
        assert watch.check() is False
        items, _, _ = box.list("anyone")
        assert items[0].event == "update.available" and "0.74.0" in items[0].title
        assert items[0].data == {"latest": "0.74.0", "installed": "0.73.3"}

    @pytest.mark.parametrize("status", ["current", "unknown", "prerelease"])
    def test_nothing_when_not_outdated(self, tmp_path, status):
        box = _inbox(tmp_path)
        watch = UpdateWatcher(box, checker=lambda: SimpleNamespace(status=status, latest="1", installed="1"))
        assert watch.check() is False and box.list("a")[0] == []


# ---------------------------------------------------------------------------
# Through the API
# ---------------------------------------------------------------------------

pytest.importorskip("fastapi")


class Loaded:
    model_id = "local-gguf"


class FakeRunner:
    base_url = "http://127.0.0.1:1"
    current = Loaded()


class Model:
    base_url = "http://127.0.0.1:1/v1"

    def chat(self, messages, *, model=None, tools=None, **kwargs):
        system = str(messages[0].get("content", "")) if messages else ""
        text = "Bread notes" if "You name conversations" in system else "Knead the dough for ten minutes."
        return {"choices": [{"message": {"role": "assistant", "content": text},
                             "finish_reason": "stop"}], "model": "local-gguf", "usage": {}}


@pytest.fixture
def client(tmp_path, monkeypatch):
    from conftest import clear_t1_config
    from fastapi.testclient import TestClient

    from hypernix.hyperlink import inference

    clear_t1_config(monkeypatch)
    monkeypatch.setenv("T1_DB_PATH", str(tmp_path / "t.sqlite3"))
    monkeypatch.setenv("T1_CONFIG_DIR", str(tmp_path))
    monkeypatch.setenv("T1_TRUSTED_NETWORK", "1")
    monkeypatch.setenv("T1_HYPERLINK_SHARED_KEYLESS_CHATS", "1")
    monkeypatch.setenv("T1_LMSTUDIO_ENABLED", "0")
    monkeypatch.setattr(inference, "_openai_client", lambda base_url, timeout=300.0: Model())
    from hypernix.t1api.app import create_app

    app = create_app()
    app.state.t1_runner = FakeRunner()
    return TestClient(app, client=("192.168.1.9", 5000))


def test_a_chat_reply_is_a_notification(client):
    session = client.post("/hyperlink/sessions", json={}).json()["session"]["session_id"]
    assert client.post(f"/hyperlink/sessions/{session}/chat", json={"content": "how?"}).status_code == 200
    got = client.get("/hyperlink/notifications").json()
    assert got["unread"] == 1
    note = got["notifications"][0]
    assert note["event"] == "chat.reply"
    assert note["body"].startswith("Knead the dough")
    assert note["data"]["session_id"] == session
    assert note["title"]                                  # the chat's title, not empty

    r = client.post("/hyperlink/notifications/read", json={})
    assert r.status_code == 200 and r.json()["read_seq"] == got["latest"]
    assert client.get("/hyperlink/notifications").json()["unread"] == 0
    assert client.get(f"/hyperlink/notifications?after={got['latest']}").json()["notifications"] == []


def test_a_registered_device_gets_the_push_queued(client):
    token = "ab" * 32
    assert client.post("/hyperlink/push", json={"token": token}).status_code == 200
    session = client.post("/hyperlink/sessions", json={}).json()["session"]["session_id"]
    client.post(f"/hyperlink/sessions/{session}/chat", json={"content": "how?"})
    assert client.get("/hyperlink/push").json()["pending"] == 1


def test_update_is_an_event_a_device_can_subscribe_to(client):
    assert "update.available" in client.get("/hyperlink/push/events").json()["events"]


def test_read_rejects_a_bad_marker(client):
    assert client.post("/hyperlink/notifications/read", json={"upto": "x"}).status_code in (400, 422)
