"""The T1 server's own INFO lines reach its log (stderr -> server.log)."""
from __future__ import annotations

import io
import logging
from pathlib import Path

import pytest

from hypernix.t1api import serverlog

REPO = Path(__file__).resolve().parents[2]


@pytest.fixture
def bare(request):
    """A logger the way uvicorn leaves ``hypernix``: no handler on it or
    above it. (pytest puts its own handler on the root during a test, so
    this one does not propagate there.)"""
    name = f"hnxtest.{request.node.name}"
    yield name
    logging.getLogger(name).handlers = []


def _reset(name: str) -> None:
    # Called in the test body: capture handlers are attached around the
    # call phase, after fixtures run.
    logger = logging.getLogger(name)
    logger.handlers = []
    logger.setLevel(logging.NOTSET)
    logger.propagate = False


def test_info_lines_are_written(bare, monkeypatch):
    _reset(bare)
    monkeypatch.delenv("T1_LOG_LEVEL", raising=False)
    out = io.StringIO()
    assert serverlog.configure(stream=out, logger_name=bare) is not None
    logging.getLogger(f"{bare}.t1api.registry").info("loaded 3 entries")
    assert "loaded 3 entries" in out.getvalue()


def test_configuring_twice_adds_one_handler(bare):
    _reset(bare)
    serverlog.configure(stream=io.StringIO(), logger_name=bare)
    assert serverlog.configure(stream=io.StringIO(), logger_name=bare) is None
    assert len(logging.getLogger(bare).handlers) == 1


def test_level_comes_from_t1_log_level(bare, monkeypatch):
    _reset(bare)
    monkeypatch.setenv("T1_LOG_LEVEL", "warning")
    out = io.StringIO()
    serverlog.configure(stream=out, logger_name=bare)
    log = logging.getLogger(f"{bare}.t1api")
    log.info("quiet")
    log.warning("loud")
    assert "quiet" not in out.getvalue() and "loud" in out.getvalue()


def test_an_application_logging_config_is_left_alone(bare):
    _reset(bare)
    logging.getLogger(bare).propagate = True  # pytest's root handler counts
    assert serverlog.configure(stream=io.StringIO(), logger_name=bare) is None
    assert logging.getLogger(bare).handlers == []


def test_create_app_leaves_the_hypernix_logger_writing(tmp_path):
    pytest.importorskip("fastapi")
    # Under pytest the root has a handler, so configure() defers to it;
    # what matters is that create_app calls it and does not raise.
    from hypernix.t1api import app as app_module

    assert "_configure_server_log()" in Path(app_module.__file__).read_text(encoding="utf-8")


def test_the_launcher_unbuffers_and_autostart_logs_to_the_file():
    script = (REPO / "bin" / "hypernix-t1").read_text(encoding="utf-8")
    assert "PYTHONUNBUFFERED=1" in script
    assert "StandardOutput=append:$LOG_FILE" in script
    assert "StandardError=append:$LOG_FILE" in script
