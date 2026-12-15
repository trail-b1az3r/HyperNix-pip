"""Entry points that used to end in a traceback instead of a message.

Each class pins one path found by running every console script and every
``hnx`` subcommand with stdin closed (``</dev/null``):

* ``hnx cli`` raised EOFError when stdin closed at its prompt, and the
  rich-missing fallback referred to a ``Console`` it had never bound.
* ``hnx fetch-llama-quantize`` printed a RuntimeError traceback when the
  llama.cpp release lookup failed, instead of the message that says what
  to pass instead.
"""
from __future__ import annotations

import importlib.util
import io
from contextlib import redirect_stderr, redirect_stdout

import pytest

from hypernix.interfaces import cli


def _run(*argv: str) -> tuple[int, str, str]:
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        code = cli.main(list(argv))
    return code, out.getvalue(), err.getvalue()


def _closed_stdin(*_args, **_kwargs):
    raise EOFError


# The menu chats with a model, so it needs torch; without it `hnx cli`
# prints how to get torch and returns 2, which is tested elsewhere.
@pytest.mark.skipif(importlib.util.find_spec("torch") is None,
                    reason="hnx cli runs a model, and torch has no wheel for this Python")
class TestHnxCliMenuLeavesCleanly:
    def test_simple_menu_exits_0_when_stdin_closes(self, monkeypatch):
        monkeypatch.setattr("builtins.input", _closed_stdin)
        code, _out, _err = _run("cli", "--simple")
        assert code == 0

    def test_rich_menu_exits_0_when_stdin_closes(self, monkeypatch):
        pytest.importorskip("rich.prompt")
        import rich.prompt

        monkeypatch.setattr(rich.prompt.Prompt, "ask", classmethod(_closed_stdin))
        code, _out, _err = _run("cli")
        assert code == 0

    def test_ctrl_c_at_the_menu_is_130_not_a_traceback(self, monkeypatch):
        def interrupted(*_a, **_k):
            raise KeyboardInterrupt

        monkeypatch.setattr("builtins.input", interrupted)
        code, _out, _err = _run("cli", "--simple")
        assert code == 130

    def test_menu_without_rich_falls_back_to_simple_mode(self, monkeypatch):
        """Rich missing used to raise NameError on ``Console`` in the fallback."""
        monkeypatch.setitem(__import__("sys").modules, "rich.console", None)
        monkeypatch.setattr("builtins.input", _closed_stdin)
        code, _out, err = _run("cli")
        assert code == 0
        assert "Rich not installed" in err
        assert "NameError" not in err

    def test_web_ui_entry_names_no_missing_command(self, monkeypatch):
        answers = iter(["8", "q"])
        monkeypatch.setattr("builtins.input", lambda *_a: next(answers))
        code, out, _err = _run("cli", "--simple")
        assert code == 0
        assert "hypernix webui" not in out


class TestFetchLlamaQuantizeFailureIsAMessage:
    def test_fetch_failure_prints_the_fetchers_advice_and_returns_1(self, monkeypatch):
        import hypernix.quant.fetcher as fetcher

        def failing(**_kwargs):
            raise RuntimeError("Could not reach the GitHub API. Provide --llama-quantize /path")

        monkeypatch.setattr(fetcher, "cached_binary", lambda: None)
        monkeypatch.setattr(fetcher, "fetch_llama_quantize", failing)

        code, _out, err = _run("fetch-llama-quantize")
        assert code == 1
        assert "--llama-quantize" in err
        assert "Traceback" not in err
