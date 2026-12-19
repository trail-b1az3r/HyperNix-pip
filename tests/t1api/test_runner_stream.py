"""``hypernix-t1 runner stream`` (0.73.4) — the served model's reply as it arrives.

What the command promises, and so what is tested here:

- it asks the model the runner is serving unless told otherwise, and
  says so plainly when nothing is loaded rather than sending a request
  that can only fail;
- it goes through ``/inference/chat/stream``, the governed path, with
  only the fields that were given (the server's defaults stay the
  server's);
- the reply goes to stdout untouched and everything else (who answered,
  the timing) to stderr, so ``> file`` captures only the reply;
- a failure mid-stream, a refusal and a stall each end with a message
  and a non-zero exit, never a traceback or a silent hang.
"""
from __future__ import annotations

import contextlib
import io
import json

import pytest

from hypernix.t1api import runner_cli


def _sse(*frames: object, header: dict | None = None, done: bool = True) -> list[bytes]:
    lines = []
    if header is not None:
        lines.append(f": hypernix inference open {json.dumps(header)}\n".encode())
        lines.append(b"\n")
    for frame in frames:
        lines.append(f"data: {json.dumps(frame)}\n".encode())
        lines.append(b"\n")
    if done:
        lines.append(b"data: [DONE]\n")
    return lines


def _delta(text: str, finish: str | None = None) -> dict:
    choice: dict = {"delta": {"content": text}}
    if finish:
        choice["finish_reason"] = finish
    return {"choices": [choice]}


class FakeResponse:
    def __init__(self, lines, *, stall_after: int | None = None):
        self.lines = list(lines)
        self.stall_after = stall_after
        self.closed = False

    def __iter__(self):
        for index, line in enumerate(self.lines):
            if self.stall_after is not None and index >= self.stall_after:
                raise TimeoutError("timed out")
            yield line

    def close(self):
        self.closed = True


@pytest.fixture
def server(monkeypatch):
    """Status replies for ``/runner/status``; the stream for the POST."""
    state: dict = {"status": (200, {"loaded": True, "model": {"model_id": "qwen3-8b"}}),
                   "requests": [], "opened": [], "response": None, "refuse": None}

    def fake_request(method, url, key, payload=None):
        state["requests"].append((method, url, payload))
        return state["status"]

    def fake_open(url, key, payload, timeout):
        state["opened"].append((url, payload, timeout))
        if state["refuse"] is not None:
            raise runner_cli._StreamRefused(*state["refuse"])
        return state["response"]

    monkeypatch.setattr(runner_cli, "_request", fake_request)
    monkeypatch.setattr(runner_cli, "_open_stream", fake_open)
    return state


class TestWhatItAsks:
    def test_the_loaded_model_is_asked_through_the_governed_path(self, server, capsys):
        server["response"] = FakeResponse(_sse(_delta("hi")))
        assert runner_cli.main(["stream", "hello", "there"]) == 0
        url, payload, _timeout = server["opened"][0]
        assert url.endswith("/inference/chat/stream")
        assert payload == {"model": "qwen3-8b",
                           "messages": [{"role": "user", "content": "hello there"}]}

    def test_only_the_options_given_are_sent(self, server):
        server["response"] = FakeResponse(_sse(_delta("x")))
        runner_cli.main(["stream", "-s", "Be terse.", "-n", "64", "-t", "0.2", "--top-p", "0.9",
                         "--stop", "END", "--stop", "###", "hi"])
        _url, payload, _timeout = server["opened"][0]
        assert payload["messages"][0] == {"role": "system", "content": "Be terse."}
        assert payload["max_tokens"] == 64
        assert payload["temperature"] == 0.2
        assert payload["top_p"] == 0.9
        assert payload["stop"] == ["END", "###"]

    def test_a_named_model_skips_the_status_check(self, server):
        server["response"] = FakeResponse(_sse(_delta("x")))
        runner_cli.main(["stream", "-m", "other", "hi"])
        assert server["requests"] == []
        assert server["opened"][0][1]["model"] == "other"

    def test_the_prompt_can_be_piped_in(self, server, monkeypatch):
        server["response"] = FakeResponse(_sse(_delta("x")))
        monkeypatch.setattr("sys.stdin", io.StringIO("from a pipe\n"))
        assert runner_cli.main(["stream"]) == 0
        assert server["opened"][0][1]["messages"][-1]["content"] == "from a pipe"

    def test_the_timeout_bounds_each_read(self, server):
        server["response"] = FakeResponse(_sse(_delta("x")))
        runner_cli.main(["stream", "--timeout", "12", "hi"])
        assert server["opened"][0][2] == 12.0


class TestWhatItPrints:
    def test_the_reply_alone_goes_to_stdout(self, server, capsys):
        server["response"] = FakeResponse(_sse(
            _delta("Hel"), _delta("lo"), _delta("!", finish="stop"),
            header={"model": "qwen3-8b", "backend_name": "hypernix"},
        ))
        assert runner_cli.main(["stream", "hi"]) == 0
        out, err = capsys.readouterr()
        assert out == "Hello!\n"
        assert "→ qwen3-8b on hypernix" in err
        assert "first token" in err and "~3 tokens" in err

    def test_the_servers_own_count_is_used_when_it_sends_one(self, server, capsys):
        server["response"] = FakeResponse(_sse(
            _delta("a"), _delta("b"), {"choices": [], "usage": {"completion_tokens": 7}},
        ))
        runner_cli.main(["stream", "hi"])
        err = capsys.readouterr().err
        assert "7 tokens" in err and "~" not in err

    def test_quiet_prints_only_the_reply(self, server, capsys):
        server["response"] = FakeResponse(_sse(_delta("ok"), header={"model": "m"}))
        runner_cli.main(["stream", "-q", "hi"])
        out, err = capsys.readouterr()
        assert out == "ok\n" and err == ""

    def test_events_prints_each_chunk_as_json(self, server, capsys):
        server["response"] = FakeResponse(_sse(_delta("a"), _delta("b")))
        runner_cli.main(["stream", "--events", "hi"])
        lines = capsys.readouterr().out.splitlines()
        assert [json.loads(line)["choices"][0]["delta"]["content"] for line in lines] == ["a", "b"]

    def test_a_length_stop_is_named(self, server, capsys):
        server["response"] = FakeResponse(_sse(_delta("a", finish="length")))
        runner_cli.main(["stream", "hi"])
        assert "length" in capsys.readouterr().err

    def test_the_connection_is_closed(self, server):
        response = FakeResponse(_sse(_delta("a")))
        server["response"] = response
        runner_cli.main(["stream", "hi"])
        assert response.closed


class TestWhenItCannot:
    def test_nothing_loaded_is_said_and_nothing_is_sent(self, server, capsys):
        server["status"] = (200, {"loaded": False})
        assert runner_cli.main(["stream", "hi"]) == 1
        assert server["opened"] == []
        assert "runner start" in capsys.readouterr().err

    def test_no_prompt_is_refused(self, server, monkeypatch, capsys):
        monkeypatch.setattr("sys.stdin", io.StringIO(""))
        assert runner_cli.main(["stream"]) == 2
        assert server["opened"] == []

    def test_a_refusal_is_printed_as_the_server_phrased_it(self, server, capsys):
        server["refuse"] = (404, {"error": {"message": "model 'x' is not registered"}})
        assert runner_cli.main(["stream", "hi"]) == 1
        assert "not registered" in capsys.readouterr().err

    def test_a_failure_mid_stream_ends_the_line_and_exits_1(self, server, capsys):
        server["response"] = FakeResponse(_sse(
            _delta("partial"), {"error": {"message": "backend died"}},
        ))
        assert runner_cli.main(["stream", "hi"]) == 1
        out, err = capsys.readouterr()
        assert out == "partial\n"
        assert "backend died" in err

    def test_a_stall_is_reported_not_waited_on_forever(self, server, capsys):
        server["response"] = FakeResponse(_sse(_delta("a"), _delta("b")), stall_after=0)
        assert runner_cli.main(["stream", "--timeout", "5", "hi"]) == 1
        err = capsys.readouterr().err
        assert "first token" in err and "5s" in err

    def test_ctrl_c_stops_cleanly(self, server, capsys):
        class Interrupted(FakeResponse):
            def __iter__(self):
                yield f"data: {json.dumps(_delta('par'))}\n".encode()
                raise KeyboardInterrupt

        response = Interrupted([])
        server["response"] = response
        assert runner_cli.main(["stream", "hi"]) == 130
        out, err = capsys.readouterr()
        assert out == "par\n" and "Stopped." in err
        assert response.closed


class TestTheSummary:
    def test_rate_counts_the_tokens_after_the_first(self):
        line = runner_cli._stream_summary("m", 0.0, 0.5, 2.5, 5, None, "stop")
        assert line == "— m · first token 0.50s · ~5 tokens in 2.50s (2.0 tok/s)"

    def test_no_tokens_is_said(self):
        assert runner_cli._stream_summary("m", 0.0, None, 1.0, 0, None, "") == "— m · no tokens"


class TestAgainstARealServer:
    def test_what_the_route_writes_is_what_the_command_prints(self, tmp_path, monkeypatch, capsys):
        """The opening comment and data frames of the real
        ``/inference/chat/stream`` are the ones the command reads."""
        pytest.importorskip("fastapi")
        from unittest import mock

        from fastapi.testclient import TestClient
        from test_inference_endpoints import BRIDGE, _model

        from hypernix.security.gatekeeper import Gatekeeper
        from hypernix.security.keymaster import Keymaster, KeyScope, KeyType
        from hypernix.t1api.app import create_app
        from hypernix.t1api.config import T1APIConfig
        from hypernix.t1api.registry import ModelRegistry

        km = Keymaster(store_dir=tmp_path / "keymaster", auto_rotate=False)
        gk = Gatekeeper(keymaster=km, data_dir=tmp_path / "gatekeeper", log_to_file=False)
        config = T1APIConfig(
            token_secret="test-secret-value-that-is-long-enough",
            db_path=str(tmp_path / "t1.sqlite3"),
            module_storage_dir=str(tmp_path / "modules"),
            hyperlink_files_dir=str(tmp_path / "files"),
            lmstudio_url="http://lmstudio.test:1234",
            default_plan="free",
        )
        registry = ModelRegistry()
        registry.register(_model("model-a"))
        client = TestClient(create_app(config=config, keymaster=km, gatekeeper=gk, registry=registry),
                            client=("127.0.0.1", 5000))
        key = km.create(key_type=KeyType.USER, scopes={KeyScope.READ, KeyScope.WRITE}).key

        def open_through_the_app(url, _key, payload, _timeout):
            path = "/" + url.split("/", 3)[3]
            with mock.patch(BRIDGE) as factory:
                factory.return_value.chat_stream.return_value = iter([
                    {"choices": [{"delta": {"content": "he"}}]},
                    {"choices": [{"delta": {"content": "llo"}, "finish_reason": "stop"}]},
                ])
                factory.return_value.base_url = "http://x:1234"
                # The app's own startup output (its banner) is not the reply.
                with contextlib.redirect_stdout(io.StringIO()):
                    response = client.post(path, json=payload,
                                           headers={"Authorization": f"Bearer {key}"})
            assert response.status_code == 200, response.text
            return FakeResponse(line.encode() for line in response.text.splitlines(keepends=True))

        monkeypatch.setattr(runner_cli, "_open_stream", open_through_the_app)
        capsys.readouterr()
        assert runner_cli.main(["--url", "http://127.0.0.1:8000", "stream", "-m", "model-a", "hi"]) == 0
        out, err = capsys.readouterr()
        assert out == "hello\n"
        assert "→ model-a" in err and "~2 tokens" in err
