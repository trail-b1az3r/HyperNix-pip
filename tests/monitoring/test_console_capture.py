"""tvtop-max following a run that writes no log, from the Linux console it prints to."""
from __future__ import annotations

import os

import pytest

from hypernix.monitoring import console_capture, tvtop_max_bridge


def test_new_lines_finds_the_scroll_overlap():
    assert console_capture.new_lines([], ["a", "b"]) == ["a", "b"]
    assert console_capture.new_lines(["a", "b"], ["a", "b", "c"]) == ["c"]          # screen filling up
    assert console_capture.new_lines(["a", "b", "c"], ["b", "c", "d", "e"]) == ["d", "e"]  # scrolled by 2
    assert console_capture.new_lines(["a", "b"], ["x", "y"]) == ["x", "y"]          # cleared, or a screen past
    assert console_capture.new_lines(["a", "b"], ["a", "b"]) == []


class FakeConsole:
    def __init__(self):
        self.screen: list[str] = []

    def __call__(self, n: int) -> list[str]:
        return list(self.screen)


def test_the_mirror_appends_settled_lines_and_holds_the_cursor_line(tmp_path):
    screen = FakeConsole()
    mirror = console_capture.ConsoleMirror(2, tmp_path / "tty2.log", reader=screen)
    if os.name != "nt":                 # Windows keeps no owner-only mode bits; os.stat reports 0o666
        assert oct(os.stat(mirror.path).st_mode & 0o777) == "0o600"
    screen.screen = ["loading", "step 1/10 loss=3.0", "step 2/1"]       # the last line is still being written
    assert mirror.poll() == 2 and mirror.pending == "step 2/1"
    screen.screen = ["step 1/10 loss=3.0", "step 2/10 loss=2.5", "step 3/10 loss=2.1", "epoch"]
    mirror.poll()
    assert mirror.path.read_text().splitlines() == ["loading", "step 1/10 loss=3.0", "step 2/10 loss=2.5",
                                                    "step 3/10 loss=2.1"]
    assert mirror.pending == "epoch"


def test_console_of_reads_the_process_descriptors(monkeypatch):
    links = {"/proc/7/fd/1": "/dev/tty2", "/proc/8/fd/1": "/dev/pts/3", "/proc/9/fd/2": "/dev/tty5"}

    def readlink(path):
        if path in links:
            return links[path]
        raise OSError(path)
    monkeypatch.setattr(console_capture.os, "readlink", readlink)
    monkeypatch.setitem(__import__("sys").modules, "psutil", None)      # no psutil fallback
    assert console_capture.console_of(7) == 2
    assert console_capture.console_of(8) is None                         # a pseudo-terminal: it has its own log path
    assert console_capture.console_of(9) is None                         # tty5 is not looked at by itself
    assert console_capture.console_of(9, consoles=(5,)) == 5


def test_console_zero_is_the_foreground_device():
    assert console_capture._device("vcs", 0) == ["/dev/vcs", "/dev/vcs0"]
    assert console_capture._device("vcsa", 3) == ["/dev/vcsa3"]


def test_the_bridge_follows_a_console_when_there_is_no_log(tmp_path, monkeypatch):
    monkeypatch.setattr(console_capture, "mirror_dir", lambda: tmp_path)
    screen = FakeConsole()
    screen.screen = ["step 1/100 loss=2.50 lr=3e-4", "step 2/100 loss=2.10 lr=3e-4", "UserWarning: x is deprecated",
                     "step 3/1"]
    monitor = tvtop_max_bridge.Monitor(discover=False, tty=2, screen_reader=screen)
    info = monitor.describe()
    assert info["console"] == "tty2" and info["log"] == str(tmp_path / "tty2.log")
    assert any("following tty2" in note for note in info["notes"])
    frame = monitor.frame()
    assert (frame["step"], frame["total_steps"]) == (2, 100)
    assert frame["log_lines"][-1] == "step 3/1"                          # the line still being written
    assert frame["log_findings"][0]["message"] == "UserWarning: x is deprecated"


def test_an_unreadable_console_says_how_to_fix_it(tmp_path, monkeypatch):
    monkeypatch.setattr(console_capture, "mirror_dir", lambda: tmp_path)

    def denied(n):
        raise PermissionError("/dev/vcs1")
    monitor = tvtop_max_bridge.Monitor(discover=False, tty=1, screen_reader=denied)
    assert monitor.log is None
    assert any("tty group" in note for note in monitor.describe()["notes"])


@pytest.mark.skipif(not os.path.exists("/dev/vcs1") or not os.access("/dev/vcs1", os.R_OK),
                    reason="no readable Linux virtual console here")
def test_a_real_console_reads():
    assert isinstance(console_capture.read_screen(1), list)
