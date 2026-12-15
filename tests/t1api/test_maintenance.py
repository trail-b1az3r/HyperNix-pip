"""/maintenance and /util (T1 v1.2.26.12.0.1).

The module under them has no FastAPI in it, so most of this runs with
nothing but pytest: the ring that keeps the log, the tracker that counts
connections and the timers that restart or update the server. The HTTP
tests at the end skip when FastAPI is not installed.

The two timers never restart anything here: every scheduler in this file
is built with stand-ins for ``restart`` and ``update``.
"""
from __future__ import annotations

import logging
import threading
import time

import pytest

from hypernix.t1api import maintenance as m


class TestTheLogRing:
    def _ring(self, capacity=5):
        ring = m.LogRing(capacity=capacity)
        log = logging.getLogger("hypernix.test.maintenance.ring")
        log.handlers = [ring]
        log.propagate = False
        log.setLevel(logging.DEBUG)
        return ring, log

    def test_it_keeps_only_the_newest(self):
        ring, log = self._ring(capacity=3)
        for n in range(5):
            log.info("line %d", n)
        assert [e.message for e in ring.entries(limit=10)] == ["line 2", "line 3", "line 4"]

    def test_sequence_numbers_let_a_reader_resume(self):
        ring, log = self._ring()
        log.info("one")
        seen = ring.entries()[-1].seq
        log.info("two")
        assert [e.message for e in ring.entries(after=seen)] == ["two"]

    def test_it_filters_by_level(self):
        ring, log = self._ring()
        log.debug("quiet")
        log.warning("loud")
        assert [e.message for e in ring.entries(level="warning")] == ["loud"]

    def test_an_unknown_level_is_an_error_not_everything(self):
        ring, _ = self._ring()
        with pytest.raises(ValueError):
            ring.entries(level="verbose")

    def test_a_huge_message_is_cut(self):
        ring, log = self._ring()
        log.error("x" * 10_000)
        assert len(ring.entries()[-1].message) < 2100

    def test_one_ring_per_process(self):
        assert m.log_ring() is m.log_ring()


class TestTheConnectionTracker:
    def test_it_counts_in_flight_and_finished(self):
        tracker = m.ConnectionTracker()
        tracker.begin("100.101.102.103", "/hyperlink/sessions", "HyperLink-iOS/1.2")
        tracker.begin("100.101.102.103", "/maintenance/ping")
        tracker.end("100.101.102.103")
        [entry] = tracker.snapshot()
        assert entry["requests"] == 2
        assert entry["in_flight"] == 1
        assert entry["user_agent"] == "HyperLink-iOS/1.2"

    def test_idle_clients_are_forgotten(self):
        tracker = m.ConnectionTracker(window_seconds=0)
        tracker.begin("192.168.1.9", "/health")
        tracker.end("192.168.1.9")
        time.sleep(0.01)
        assert tracker.snapshot() == []

    def test_a_client_mid_request_is_never_forgotten(self):
        tracker = m.ConnectionTracker(window_seconds=0)
        tracker.begin("192.168.1.9", "/hyperlink/sessions/x/chat/stream")
        time.sleep(0.01)
        assert len(tracker.snapshot()) == 1

    def test_it_is_bounded(self):
        tracker = m.ConnectionTracker(max_clients=3)
        for n in range(10):
            tracker.begin(f"10.0.0.{n}", "/health")
            tracker.end(f"10.0.0.{n}")
        assert len(tracker.snapshot()) <= 3


class TestTheTimers:
    def _scheduler(self):
        fired = []
        done = threading.Event()

        def restart():
            fired.append("reboot")
            done.set()

        def update():
            fired.append("update")
            done.set()

        return m.MaintenanceScheduler(restart=restart, update=update), fired, done

    def test_too_short_a_delay_is_refused(self):
        scheduler, _, _ = self._scheduler()
        with pytest.raises(m.MaintenanceError):
            scheduler.schedule("reboot", 1, by="test")

    def test_too_long_a_delay_is_refused(self):
        scheduler, _, _ = self._scheduler()
        with pytest.raises(m.MaintenanceError):
            scheduler.schedule("reboot", m.MAX_DELAY_SECONDS + 1, by="test")

    def test_a_scheduled_timer_reports_its_countdown(self):
        scheduler, _, _ = self._scheduler()
        try:
            action = scheduler.schedule("reboot", 60, by="rayla", reason="config")
            data = action.to_dict()
            assert 55 < data["seconds_left"] <= 60
            assert data["scheduled_by"] == "rayla"
            assert scheduler.get("reboot") is action
        finally:
            scheduler.cancel_all()

    def test_cancelling_stops_it(self, monkeypatch):
        monkeypatch.setattr(m, "MIN_DELAY_SECONDS", 0)
        scheduler, fired, done = self._scheduler()
        scheduler.schedule("reboot", 0.2, by="test")
        assert scheduler.cancel("reboot", by="test") is not None
        assert not done.wait(0.5)
        assert fired == []

    def test_it_fires_once(self, monkeypatch):
        monkeypatch.setattr(m, "MIN_DELAY_SECONDS", 0)
        scheduler, fired, done = self._scheduler()
        scheduler.schedule("reboot", 0.05, by="test")
        assert done.wait(2)
        time.sleep(0.05)
        assert fired == ["reboot"]
        assert scheduler.get("reboot") is None
        assert scheduler.last_result["reboot"] == "ok"

    def test_scheduling_again_replaces_the_old_timer(self, monkeypatch):
        monkeypatch.setattr(m, "MIN_DELAY_SECONDS", 0)
        scheduler, fired, done = self._scheduler()
        scheduler.schedule("reboot", 0.1, by="first")
        scheduler.schedule("reboot", 30, by="second")
        assert not done.wait(0.4), "the replaced timer fired"
        assert scheduler.get("reboot").scheduled_by == "second"
        scheduler.cancel_all()

    def test_the_two_kinds_are_independent(self, monkeypatch):
        monkeypatch.setattr(m, "update_refusal", lambda: "")
        scheduler, _, _ = self._scheduler()
        try:
            scheduler.schedule("reboot", 60, by="t")
            scheduler.schedule("update", 120, by="t")
            assert [a.kind for a in scheduler.pending()] == ["reboot", "update"]
        finally:
            scheduler.cancel_all()

    def test_an_editable_install_will_not_update_itself(self, monkeypatch):
        monkeypatch.setattr(m, "update_refusal", lambda: "editable install")
        scheduler, _, _ = self._scheduler()
        with pytest.raises(m.MaintenanceError, match="editable"):
            scheduler.schedule("update", 60, by="t")

    def test_a_failure_is_recorded_not_raised(self, monkeypatch):
        monkeypatch.setattr(m, "MIN_DELAY_SECONDS", 0)
        done = threading.Event()

        def broken():
            done.set()
            raise RuntimeError("pip failed")

        scheduler = m.MaintenanceScheduler(restart=broken, update=broken)
        scheduler.schedule("reboot", 0.05, by="t")
        assert done.wait(2)
        time.sleep(0.05)
        assert scheduler.last_result["reboot"].startswith("failed")

    def test_unknown_kinds_are_refused(self):
        scheduler, _, _ = self._scheduler()
        with pytest.raises(ValueError):
            scheduler.schedule("shutdown", 60, by="t")


class TestTheVersion:
    def test_maintenance_arrived_in_this_release(self):
        from hypernix.t1api.version import MAINTENANCE_VERSION, T1_VERSION

        assert MAINTENANCE_VERSION.short == "1.2.26.12.0.1"
        assert T1_VERSION.compatible_with(MAINTENANCE_VERSION.short)


class TestTheEndpoints:
    @pytest.fixture
    def app(self, tmp_path, monkeypatch):
        pytest.importorskip("fastapi")
        monkeypatch.setenv("HOME", str(tmp_path))
        monkeypatch.setattr(
            "hypernix.security.keymaster._DEFAULT_STORE", tmp_path / "keymaster"
        )
        monkeypatch.setattr(
            "hypernix.security.gatekeeper._DEFAULT_DATA", tmp_path / "gatekeeper"
        )
        monkeypatch.setenv("T1_TOKEN_SECRET", "x" * 64)
        monkeypatch.setenv("T1_DB_PATH", str(tmp_path / "t1api.sqlite3"))
        monkeypatch.setenv("T1_HYPERLINK_ENABLED", "1")
        from hypernix.t1api.app import create_app

        app = create_app()
        fired = []
        app.state.t1_maintenance = m.MaintenanceScheduler(
            restart=lambda: fired.append("reboot"),
            update=lambda: fired.append("update"),
        )
        app.state.fired = fired
        yield app
        app.state.t1_maintenance.cancel_all()

    @pytest.fixture
    def client(self, app):
        from fastapi.testclient import TestClient

        with TestClient(app, client=("127.0.0.1", 5000)) as client:
            client.headers["Authorization"] = "Bearer " + app.state.t1_bootstrap_key.key
            yield client

    def test_ping(self, client):
        body = client.get("/maintenance/ping").json()
        assert body["pong"] is True
        assert body["t1_version"] == "1.2.26.12.0.1"
        assert abs(body["server_time"] - time.time()) < 5

    def test_reading_a_timer_needs_no_admin_and_shows_none(self, client):
        body = client.get("/maintenance/reboot-timer").json()
        assert body["timer"] is None
        assert "not rebooted" in body["action"]

    def test_scheduling_needs_confirmation(self, client):
        response = client.post("/maintenance/reboot-timer", json={"delay_seconds": 60})
        assert response.status_code == 409
        assert response.json()["error"]["code"] == "CONFIRMATION_REQUIRED"

    def test_schedule_read_and_cancel(self, client, app):
        response = client.post(
            "/maintenance/reboot-timer?confirm=true",
            json={"delay_seconds": 120, "reason": "testing"},
        )
        assert response.status_code == 200, response.text
        assert response.json()["timer"]["reason"] == "testing"
        assert client.get("/maintenance/ping").json()["pending"][0]["kind"] == "reboot"
        assert client.delete("/maintenance/reboot-timer?confirm=true").status_code == 200
        assert client.get("/maintenance/reboot-timer").json()["timer"] is None
        assert app.state.fired == []

    def test_cancelling_nothing_is_a_404(self, client):
        assert client.delete("/maintenance/update-timer?confirm=true").status_code == 404

    def test_a_too_short_delay_is_a_validation_error(self, client):
        response = client.post("/maintenance/reboot-timer?confirm=true", json={"delay_seconds": 1})
        assert response.status_code in (400, 422)

    def test_connections_list_this_client(self, client):
        client.get("/health")
        body = client.get("/util/get-connections").json()
        assert any(c["address"] == "127.0.0.1" for c in body["clients"])
        assert "devices" in body and "generations" in body

    def test_debug_log(self, client):
        logging.getLogger("hypernix.t1api").warning("a line for the ring")
        body = client.get("/util/debug/log?level=warning").json()
        assert any("a line for the ring" in e["message"] for e in body["entries"])
        assert body["last_seq"] >= body["entries"][-1]["seq"]

    def test_debug_log_rejects_a_bad_level(self, client):
        assert client.get("/util/debug/log?level=chatty").status_code in (400, 422)

    def test_without_a_credential_nothing_is_shown(self, app):
        from fastapi.testclient import TestClient

        with TestClient(app, client=("203.0.113.9", 5000)) as anonymous:
            assert anonymous.get("/util/debug/log").status_code in (401, 403)
            assert anonymous.post(
                "/maintenance/reboot-timer?confirm=true", json={"delay_seconds": 60}
            ).status_code in (401, 403)
