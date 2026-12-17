"""The runner's port already held: by a model server a previous T1 left
running, or by something else. Before this, the old server answered the
new one's health check, the new one died on the bind, and the load was
reported as a success with nothing of the runner's own running."""
from __future__ import annotations

import os
import socket
import subprocess
import sys
import time

import pytest

from hypernix.hyperlink import managed
from hypernix.hyperlink.managed import ManagedError, ManagedRunner

pytestmark = pytest.mark.skipif(not os.path.isdir("/proc"), reason="needs /proc (Linux)")

SERVE = ("import http.server,sys;p=int(sys.argv[sys.argv.index('--port')+1]);"
         "http.server.HTTPServer(('127.0.0.1',p),http.server.SimpleHTTPRequestHandler).serve_forever()")


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _serve(tmp_path, name: str, port: int) -> subprocess.Popen:
    exe = tmp_path / name
    exe.symlink_to(sys.executable)
    proc = subprocess.Popen([str(exe), "-c", SERVE, "--port", str(port)], cwd=tmp_path,
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    deadline = time.monotonic() + 10
    while not managed._port_in_use("127.0.0.1", port):
        assert time.monotonic() < deadline, "the stand-in server did not start"
        time.sleep(0.1)
    return proc


def test_a_model_server_left_on_the_port_is_stopped(tmp_path):
    port = _free_port()
    left = _serve(tmp_path, "llama-server", port)
    try:
        assert managed._left_behind_runners(port) == [left.pid]
        ManagedRunner(port=port)._free_port()
        assert left.wait(timeout=10) is not None
        assert not managed._port_in_use("127.0.0.1", port)
    finally:
        left.kill()


def test_another_program_on_the_port_is_refused_not_killed(tmp_path):
    port = _free_port()
    other = _serve(tmp_path, "someone-elses-server", port)
    try:
        with pytest.raises(ManagedError, match="T1_RUNNER_PORT"):
            ManagedRunner(port=port)._free_port()
        assert other.poll() is None
    finally:
        other.kill()
        other.wait()


def test_a_dead_server_is_not_ready_because_another_answers(tmp_path):
    port = _free_port()
    other = _serve(tmp_path, "someone-elses-server", port)
    try:
        dead = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(0.2)"])
        runner = ManagedRunner(port=port)
        # Answered by the other server while ours exits: not ready.
        assert runner._wait_until_ready(dead, timeout=5) is False
    finally:
        other.kill()
        other.wait()


def test_the_runner_signature():
    assert managed._is_runner_argv(["/x/llama-server", "-m", "m.gguf", "--port", "8781"], 8781)
    assert managed._is_runner_argv(["python", "-m", "hypernix.strife.server", "--port", "8781"], 8781)
    assert not managed._is_runner_argv(["/x/llama-server", "--port", "9000"], 8781)
    assert not managed._is_runner_argv(["/usr/bin/nginx", "--port", "8781"], 8781)


def test_the_t1_server_stops_its_runner_when_it_shuts_down(tmp_path, monkeypatch):
    pytest.importorskip("fastapi")
    from conftest import clear_t1_config
    from fastapi.testclient import TestClient

    clear_t1_config(monkeypatch)
    monkeypatch.setenv("T1_DB_PATH", str(tmp_path / "t.sqlite3"))
    monkeypatch.setenv("T1_CONFIG_DIR", str(tmp_path))
    monkeypatch.setenv("T1_WEB_ENABLED", "0")
    monkeypatch.setenv("T1_UPDATE_NOTIFICATIONS", "0")
    from hypernix.t1api.app import create_app

    app = create_app()
    calls = []

    class Runner:
        def unload(self):
            calls.append("unload")
            return True

    app.state.t1_runner = Runner()
    with TestClient(app):
        pass
    assert calls == ["unload"]
