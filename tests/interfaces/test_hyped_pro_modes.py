"""hyped-pro's permission modes (0.73.4.dev1): default asks before edits, acceptEdits
does not, plan refuses every change. Clients that send no mode behave as before."""
from __future__ import annotations

import pytest

from hypernix.interfaces import hyped_pro_tools as tools
from hypernix.interfaces.hyped_pro_tools import ToolError


@pytest.fixture(autouse=True)
def _workspace(tmp_path, monkeypatch):
    monkeypatch.setenv("HYPED_PRO_WORKSPACE", str(tmp_path))
    monkeypatch.delenv("HYPERNIX_TOOL_POLICY", raising=False)
    return tmp_path


def _asker(answer: bool):
    seen: list[str] = []

    def consent(name, arguments):
        seen.append(name)
        return answer, "" if answer else "refused by the person."
    return consent, seen


def test_default_mode_asks_before_an_edit(_workspace):
    consent, seen = _asker(True)
    with tools.hooks(consent=consent, mode="default"):
        tools.execute_tool("create_file", {"path": "a.txt", "content": "x"})
    assert seen == ["create_file"] and (_workspace / "a.txt").read_text() == "x"


def test_default_mode_refused_edit_changes_nothing(_workspace):
    consent, _ = _asker(False)
    with tools.hooks(consent=consent, mode="default"), pytest.raises(ToolError) as caught:
        tools.execute_tool("create_file", {"path": "a.txt", "content": "x"})
    assert "refused" in caught.value.message
    assert not (_workspace / "a.txt").exists()


def test_reads_never_ask(_workspace):
    (_workspace / "a.txt").write_text("hi")
    consent, seen = _asker(False)
    with tools.hooks(consent=consent, mode="default"):
        assert "hi" in tools.execute_tool("read_file", {"path": "a.txt"})
    assert seen == []


def test_accept_edits_runs_edits_without_asking(_workspace):
    consent, seen = _asker(False)
    with tools.hooks(consent=consent, mode="acceptEdits"):
        tools.execute_tool("create_file", {"path": "a.txt", "content": "x"})
    assert seen == []


def test_default_mode_without_anyone_to_ask_keeps_the_old_behaviour(_workspace):
    with tools.hooks(mode="default"):
        tools.execute_tool("create_file", {"path": "a.txt", "content": "x"})
    assert (_workspace / "a.txt").exists()


def test_plan_mode_refuses_edits_and_gated_tools_without_asking(_workspace):
    (_workspace / "a.txt").write_text("hi")
    consent, seen = _asker(True)
    with tools.hooks(consent=consent, mode="plan"):
        for name, args in (("edit_file", {"path": "a.txt", "old_str": "hi", "new_str": "yo"}),
                           ("delete_file", {"path": "a.txt"})):
            with pytest.raises(ToolError) as caught:
                tools.execute_tool(name, args)
            assert "plan mode" in caught.value.message
        assert "hi" in tools.execute_tool("read_file", {"path": "a.txt"})
    assert seen == [] and (_workspace / "a.txt").read_text() == "hi"


def test_an_unknown_mode_counts_as_accept_edits_and_the_mode_is_restored(_workspace):
    consent, seen = _asker(False)
    with tools.hooks(consent=consent, mode="plan"):
        with tools.hooks(consent=consent, mode="yolo"):
            tools.execute_tool("create_file", {"path": "a.txt", "content": "x"})
        with pytest.raises(ToolError):
            tools.execute_tool("create_file", {"path": "b.txt", "content": "x"})
    assert seen == []


def test_edits_are_described_readably():
    shown = tools.describe_call("edit_file", {"path": "a.py", "old_str": "x = 1", "new_str": "x = 2"})
    assert shown.splitlines() == ["a.py", "- x = 1", "+ x = 2"]
    assert tools.describe_call("create_file", {"path": "b.py", "content": "a\nb"}).startswith("b.py (2 lines)")
    assert tools.describe_call("move_file", {"source": "a", "destination": "b"}) == "a → b"
    many = tools.describe_call("write_file", {"path": "c", "content": "\n".join(map(str, range(30)))})
    assert "10 more lines" in many


def test_the_bridge_passes_the_mode_through(monkeypatch):
    from hypernix.interfaces import hyped_pro_bridge as bridge

    seen = {}
    real = tools.hooks

    def spy(consent=None, progress=None, mode="acceptEdits"):
        seen["mode"] = mode
        return real(consent=consent, progress=progress, mode=mode)

    monkeypatch.setattr(tools, "hooks", spy)
    with bridge._tool_hooks(1, None, "plan"):
        assert tools._hooks.mode == "plan"
    assert seen["mode"] == "plan"
