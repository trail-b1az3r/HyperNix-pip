"""launch-script's steps after -1, `-K` key entry, `ls`, and never hanging on systemd.

The hang: a T1 key ends in five characters from ``!@#$%^&*()-_=+[]{};:',.<>?|~` ``,
so typed on a command line the shell acts on them first (an unmatched quote
or backtick leaves it waiting for more input). The fix is a way to give the
key that never passes through the shell, plus timeouts on systemd.
"""
from __future__ import annotations

import io
import subprocess
import sys
import time
from pathlib import Path

import pytest

from hypernix.security.keymaster import generate_t1_key
from hypernix.system import launcher
from hypernix.system.launchchain import ChainError, Step, max_steps, parse_step_flags
from hypernix.system.launcher import JobStore, chain_of, launch_shell, read_logs, refresh
from hypernix.t1api import launchscript_cli

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="POSIX-only, like launch-script")
ROOT = Path(__file__).resolve().parents[2]


def settle(job, store, timeout=30.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        refresh(job, store)
        if job.is_terminal:
            return job
        time.sleep(0.1)
    return job


class TestParsing:
    def test_short_and_long_forms(self):
        rest, steps = parse_step_flags(
            ["-1", "a", "-2c", "b", "--alt2", "c", "-back3=d", "--name", "j"], limit=9)
        assert rest == ["-1", "a", "--name", "j"]
        assert [(s.number, s.mode, s.command) for s in steps] == [
            (2, "and", "b"), (3, "alt", "c"), (4, "back", "d")]

    def test_steps_run_in_number_order_whatever_the_flag_order(self):
        _, steps = parse_step_flags(["-3b", "x", "-2c", "y"], limit=9)
        assert [s.number for s in steps] == [2, 3]

    def test_plain_numbers_are_still_answers(self):
        rest, steps = parse_step_flags(["-2", "", "-3", "y"], limit=9)
        assert rest == ["-2", "", "-3", "y"] and steps == []

    def test_a_command_may_start_with_a_dash(self):
        _, steps = parse_step_flags(["-2c", "-rf-looking-thing"], limit=9)
        assert steps[0].command == "-rf-looking-thing"

    @pytest.mark.parametrize("argv, message", [
        (["-2c", "a", "-2b", "b"], "given twice"),
        (["-10c", "a"], "past the limit"),
        (["-1c", "a"], "numbered from 2"),
        (["-2c"], "needs a command"),
        (["-2c", "  "], "not an empty one"),
    ])
    def test_mistakes_are_explained(self, argv, message):
        with pytest.raises(ChainError, match=message):
            parse_step_flags(argv, limit=9)

    def test_the_limit_comes_from_the_environment(self):
        assert max_steps({}) == 9
        assert max_steps({"T1_LAUNCH_MAX_STEPS": "40"}) == 40
        with pytest.raises(ChainError):
            max_steps({"T1_LAUNCH_MAX_STEPS": "1"})
        with pytest.raises(ChainError):
            max_steps({"T1_LAUNCH_MAX_STEPS": "lots"})

    def test_flags(self):
        assert Step(3, "alt", "x").flag == "-3b" and Step(1, "first", "x").flag == "-1"


class TestChains:
    def test_and_or_and_background_follow_the_shell(self, tmp_path):
        store = JobStore(tmp_path / "jobs")
        job = launch_shell("echo one; exit 3", store=store, cwd=tmp_path, steps=[
            Step(2, "and", "echo never"), Step(3, "alt", "echo rescued"),
            Step(4, "and", "echo after-rescue"), Step(5, "back", "sleep 0.3; echo bg")])
        settle(job, store)
        log = read_logs(job, tail=0)
        assert "never" not in log.replace("-2c) skipped", "")
        assert "rescued" in log and "after-rescue" in log and "bg" in log
        assert "step 2 (-2c) skipped" in log
        assert job.exit_status == 0

    def test_the_exit_status_is_the_last_foreground_step(self, tmp_path):
        store = JobStore(tmp_path / "jobs")
        job = launch_shell("true", store=store, cwd=tmp_path,
                           steps=[Step(2, "and", "exit 4"), Step(3, "back", "exit 0")])
        settle(job, store)
        assert job.exit_status == 4

    def test_answers_go_to_step_one_only(self, tmp_path):
        store = JobStore(tmp_path / "jobs")
        job = launch_shell("read a; echo got-$a", store=store, cwd=tmp_path, answers=["yes"],
                           steps=[Step(2, "and", "read b || echo nothing-for-two")])
        settle(job, store)
        log = read_logs(job, tail=0)
        assert "got-yes" in log and "nothing-for-two" in log

    def test_the_steps_are_kept_for_restart_and_private(self, tmp_path):
        store = JobStore(tmp_path / "jobs")
        job = launch_shell("true", store=store, cwd=tmp_path, steps=[Step(2, "and", "true")])
        settle(job, store)
        shell, steps = chain_of(job)
        assert Path(shell).name == "bash" or shell.endswith("sh")
        assert [s.flag for s in steps] == ["-1", "-2c"]
        assert Path(job.chain_file).stat().st_mode & 0o077 == 0
        # The spec is not mistaken for a job record.
        assert [j.job_id for j in store.list()] == [job.job_id]


class TestKeys:
    def _key(self):
        return generate_t1_key()

    def test_dash_k_capital_is_accepted(self, tmp_path, monkeypatch, capsys):
        monkeypatch.setenv("T1_CONFIG_DIR", str(tmp_path))
        for name in ("T1_API_KEY", "HYPERNIX_T1_KEY", "T1_KEY"):
            monkeypatch.delenv(name, raising=False)
        monkeypatch.setattr(sys, "stdin", io.StringIO(self._key() + "\n"))
        assert launchscript_cli.main(["--list", "-K", "-"]) == 0

    def test_dash_k_alone_reads_standard_input(self, tmp_path, monkeypatch):
        monkeypatch.setenv("T1_CONFIG_DIR", str(tmp_path))
        monkeypatch.setattr(sys, "stdin", io.StringIO(self._key() + "\n"))
        assert launchscript_cli.main(["--list", "-K"]) == 0

    def test_key_file(self, tmp_path, monkeypatch):
        monkeypatch.setenv("T1_CONFIG_DIR", str(tmp_path))
        for name in ("T1_API_KEY", "HYPERNIX_T1_KEY", "T1_KEY"):
            monkeypatch.delenv(name, raising=False)
        (tmp_path / "k").write_text(self._key() + "\n")
        assert launchscript_cli.main(["--list", "--key-file", str(tmp_path / "k")]) == 0

    def test_a_mangled_key_says_the_shell_did_it(self, tmp_path, monkeypatch, capsys):
        monkeypatch.setenv("T1_CONFIG_DIR", str(tmp_path))
        assert launchscript_cli.main(["--list", "-K", "T1_cut"]) == 1
        assert "shell probably changed it" in capsys.readouterr().err

    def test_a_prompt_when_there_is_a_terminal_and_no_key(self, tmp_path, monkeypatch):
        monkeypatch.setenv("T1_CONFIG_DIR", str(tmp_path))
        for name in ("T1_API_KEY", "HYPERNIX_T1_KEY", "T1_KEY"):
            monkeypatch.delenv(name, raising=False)
        key = self._key()

        class Tty(io.StringIO):
            def isatty(self):
                return True

        monkeypatch.setattr(sys, "stdin", Tty())
        monkeypatch.setattr("getpass.getpass", lambda prompt="": key)
        assert launchscript_cli.main(["--list"]) == 0


class TestNeverHangs:
    def test_a_silent_systemd_run_falls_back_to_detached(self, tmp_path, monkeypatch):
        real = subprocess.run

        def fake(argv, *a, **kw):
            if argv and str(argv[0]).endswith("systemd-run"):
                assert kw.get("timeout") and kw.get("stdin") is subprocess.DEVNULL
                assert "--no-ask-password" in argv
                raise subprocess.TimeoutExpired(argv, kw["timeout"])
            if argv and "systemctl" in str(argv[0]):
                return subprocess.CompletedProcess(argv, 0, "", "")
            return real(argv, *a, **kw)

        monkeypatch.setattr(launcher.subprocess, "run", fake)
        store = JobStore(tmp_path / "jobs")
        job = launch_shell("echo fell-back", store=store, cwd=tmp_path,
                           supervisor=launcher.Supervisor.SYSTEMD)
        assert job.supervisor == "setsid" and job.unit == ""
        monkeypatch.setattr(launcher.subprocess, "run", real)
        settle(job, store)
        assert "fell-back" in read_logs(job)

    def test_the_supervisor_can_be_chosen(self, monkeypatch):
        monkeypatch.setenv("T1_LAUNCH_SUPERVISOR", "setsid")
        assert launcher.available_supervisor() is launcher.Supervisor.SETSID


def test_ls_is_launch_script():
    script = (ROOT / "bin" / "hypernix-t1").read_text(encoding="utf-8")
    assert "    launch-script|ls) cmd_launch_script" in script
