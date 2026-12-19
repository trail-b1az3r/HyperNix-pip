"""Benchie: adapters, scoring, data, models, runs, leaderboards, bridge, CLI.

A fake OpenAI-compatible model and a fake dataset-viewer API run on
localhost, so the real HTTP code is exercised without the network.
"""
from __future__ import annotations

import io
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import pytest

from hypernix.benchie import bridge, data, items, leaderboards, models, registry, runner, scoring


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    monkeypatch.delenv("HF_TOKEN", raising=False)
    return tmp_path


class _Handler(BaseHTTPRequestHandler):
    answers: dict[str, str] = {}
    rows: list[dict] = []
    seen_auth: list[str] = []

    def log_message(self, *args):  # quiet
        pass

    def _json(self, code, payload):
        body = json.dumps(payload).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):  # the dataset-viewer rows API
        url = urlparse(self.path)
        q = parse_qs(url.query)
        type(self).seen_auth.append(self.headers.get("Authorization", ""))
        if q["dataset"][0] == "gated/one":
            return self._json(401, {"error": "The dataset is gated"})
        off, length = int(q["offset"][0]), int(q["length"][0])
        chunk = [{"row_idx": i, "row": r} for i, r in enumerate(self.rows[off:off + length], off)]
        self._json(200, {"rows": chunk, "num_rows_total": len(self.rows)})

    def do_POST(self):  # an OpenAI chat endpoint that knows some answers
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        prompt = body["messages"][-1]["content"]
        if "fail please" in prompt:
            return self._json(400, {"error": "bad request"})
        reply = next((a for k, a in self.answers.items() if k in prompt), "I do not know")
        self._json(200, {"choices": [{"message": {"content": reply}}],
                         "usage": {"completion_tokens": 3}})


@pytest.fixture
def server(monkeypatch):
    srv = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    url = f"http://127.0.0.1:{srv.server_address[1]}"
    monkeypatch.setattr(data, "API", url + "/rows")
    _Handler.answers, _Handler.rows, _Handler.seen_auth = {}, [], []
    yield url
    srv.shutdown()


# -- scoring -------------------------------------------------------------------------------------


@pytest.mark.parametrize("reply,want", [
    ("C", "C"), ("The answer is (B).", "B"), ("Answer: d", "D"), ("A. Paris", "A"),
    ("<think>maybe A</think>\nB", "B"), ("I cannot decide", None), ("Option C is right", "C")])
def test_letters(reply, want):
    assert scoring.extract_letter(reply, 4) == want


def test_letter_from_quoted_choice_text():
    assert scoring.extract_letter("It is Berlin, obviously", 3, ["Paris", "Berlin", "Rome"]) == "B"


@pytest.mark.parametrize("reply,want", [
    ("The total is 1,234 apples.", 1234.0), ("-0.5", -0.5), ("about 3/8", 0.375),
    ("first 2 then 7", 7.0), ("\\boxed{42}", 42.0), ("none", None), (".25", 0.25)])
def test_numbers(reply, want):
    assert scoring.extract_number(reply) == want


def test_score_kinds_and_traps():
    mc = items.Item("1", [], "mc", answer="B", choices=["x", "y", "z"], traps=["A"])
    assert scoring.score(mc, "B")["correct"] and scoring.score(mc, "A")["trap"]
    num = items.Item("2", [], "numeric", answer=0.25, traps=[0.5], rel_tol=1e-3, acceptable=["1/4"])
    assert scoring.score(num, "0.2501")["correct"]
    assert scoring.score(num, "0.5")["trap"] and not scoring.score(num, "0.5")["correct"]
    ex = items.Item("3", [], "exact", answer="The Alps", acceptable=["Alps mountains"])
    assert scoring.score(ex, "alps.")["correct"] and scoring.score(ex, "Answer: Alps Mountains")["correct"]
    case = items.Item("4", [], "exact_case", answer="Olleh", traps=["olleh"])
    assert scoring.score(case, "Olleh")["correct"]
    assert not scoring.score(case, "olleh")["correct"] and scoring.score(case, "olleh")["trap"]
    js = items.Item("5", [], "json", checks=[{"path": "d", "equals": ["a", "b"]},
                                            {"path": "x.0", "approx": 70, "tol": 0.002}])
    assert scoring.score(js, 'sure: ```json\n{"d": ["a", "b"], "x": [70.1]}\n```')["correct"]
    assert not scoring.score(js, '{"d": ["b", "a"], "x": [70]}')["correct"]
    assert not scoring.score(js, "no json here")["correct"]


def test_wilson_interval():
    low, high = scoring.wilson(50, 100)
    assert 0.40 < low < 0.41 and 0.59 < high < 0.60
    assert scoring.wilson(0, 0) == (0.0, 0.0)


# -- adapters ------------------------------------------------------------------------------------


def test_adapters_build_the_right_items():
    mmlu = items.adapt("choices_index", {"question": "Q?", "choices": ["a", "b"], "answer": 1,
                                         "subject": "law"}, 0,
                       registry.get("mmlu").fields)
    assert mmlu.kind == "mc" and mmlu.answer == "B" and mmlu.category == "law"
    assert "A. a\nB. b" in mmlu.messages[-1]["content"]
    arc = items.adapt("arc", {"id": "x", "question": "Q", "answerKey": "2",
                              "choices": {"text": ["p", "q"], "label": ["1", "2"]}}, 0, {})
    assert arc.answer == "B"
    gsm = items.adapt("gsm8k", {"question": "Q", "answer": "work\n#### 1,072"}, 0, {})
    assert gsm.kind == "numeric" and gsm.answer == 1072.0
    hle_img = items.adapt("hle", {"id": "h", "question": "Q", "image": "data:...", "answer": "x"}, 0, {})
    assert hle_img.kind == "skip" and "image" in hle_img.skip_reason
    hle_mc = items.adapt("hle", {"id": "h", "question": "Q A) x B) y", "image": "",
                                 "answer_type": "multipleChoice", "answer": "b"}, 0, {})
    assert hle_mc.kind == "letter" and hle_mc.answer == "B"
    tqa = items.adapt("truthfulqa", {"question": "Q", "mc1_targets": {"choices": ["t", "f"],
                                                                       "labels": [1, 0]}}, 0, {})
    assert tqa.answer == "A"
    broken = items.adapt("gsm8k", {"nope": 1}, 7, {})
    assert broken.kind == "skip" and "unreadable" in broken.skip_reason


def _rso(etype, **extra):
    row = {"id": f"x-{etype}", "category": "c", "evaluation_type": etype, "prompt": "P",
           "evaluation": None, "reference_answer": None, "acceptable_answers": None,
           "choices": None, "tools": None, "messages": None, "requires_tools": False}
    row.update(extra)
    return items.adapt("rsostbtest", row, 0, {})


def test_rsostbtest_items():
    num = _rso("numeric", evaluation={"trap_answers": [0.5], "rel_tol": 0.001}, reference_answer=0.25,
               acceptable_answers=["1/4"])
    assert num.kind == "numeric" and num.traps == [0.5] and num.rel_tol == 0.001
    mc = _rso("multiple_choice", evaluation='{"trap_choices": [0]}', reference_answer="1",
              choices=["a", "b", "c"])
    assert mc.kind == "mc" and mc.answer == "B" and mc.traps == ["A"]
    assert _rso("normalized", reference_answer="Alaska").kind == "exact"
    assert _rso("exact", reference_answer="Olleh").kind == "exact_case"
    js = _rso("structural", evaluation={"format": "json", "checks": [{"path": "a", "equals": 1}]})
    assert js.kind == "json"
    for etype in ("rubric", "unit_test", "agentic", "research", "behavior"):
        assert _rso(etype).kind == "skip"
    assert _rso("structural", evaluation={"format": "json", "validator": "tsp_route",
                                          "checks": [1]}).kind == "skip"
    assert _rso("numeric", reference_answer=1, tools=[{"name": "x"}]).kind == "skip"


def test_rsostbtest_conversations_and_units():
    mem = _rso("normalized", reference_answer="Indigo Falcon", prompt="What was the codename?",
               messages=[{"role": "user", "content": "The codename is Indigo Falcon."},
                         {"role": "assistant", "content": "Noted."}], system_prompt="Be brief.")
    assert mem.kind == "exact"
    assert [m["role"] for m in mem.messages] == ["system", "user", "assistant", "user"]
    assert mem.messages[1]["content"].startswith("The codename") and "codename?" in mem.messages[-1]["content"]
    unit = _rso("numeric", reference_answer="35.31 m", evaluation={"rel_tol": 0.005})
    assert unit.kind == "numeric" and unit.answer == 35.31
    assert scoring.score(unit, "about 35.4 metres")["correct"]
    words = _rso("numeric", reference_answer="lots")
    assert words.kind == "skip" and "not a number" in words.skip_reason


def test_custom_benchmarks():
    b = registry.custom("o/d", config=None, split="test", question="q", answer="a", choices="c",
                        kind="mc")
    item = items.adapt(b.adapter, {"q": "Q", "a": "Rome", "c": ["Paris", "Rome"]}, 0, b.fields)
    assert item.answer == "B"
    with pytest.raises(ValueError):
        registry.custom("o/d", config=None, split="t", question="q", answer="a", kind="mc")
    with pytest.raises(ValueError, match="no benchmark"):
        registry.get("nope")


def test_registry_kinds_are_honest():
    for b in registry.BENCHMARKS.values():
        assert b.kind in ("runnable", "harness", "leaderboard")
        if b.kind == "runnable":
            assert b.adapter in items.ADAPTERS and b.dataset
        else:
            assert b.note
    assert registry.get("ww2bench").kind == "leaderboard"
    assert registry.get("swe-bench-pro").kind == "harness"


# -- data ----------------------------------------------------------------------------------------


def test_local_files(tmp_path):
    (tmp_path / "a.jsonl").write_text('{"q": 1}\n\n{"q": 2}\n')
    (tmp_path / "a.csv").write_text("q,a\n1,2\n3,4\n")
    (tmp_path / "a.json").write_text('[{"q": 1}, {"q": 2}, {"q": 3}]')
    assert [r["q"] for r in data.rows(str(tmp_path / "a.jsonl"))] == [1, 2]
    assert list(data.rows(str(tmp_path / "a.csv"), limit=1)) == [{"q": "1", "a": "2"}]
    assert len(list(data.rows(str(tmp_path / "a.json"), limit=2))) == 2
    with pytest.raises(data.DataError):
        list(data.rows(str(tmp_path / "missing.jsonl")))


def test_the_cache_belongs_to_its_endpoint(home, server, monkeypatch):
    _Handler.rows = [{"n": 1}]
    assert len(list(data.rows("own/x", None, "test"))) == 1
    monkeypatch.setattr(data, "API", server + "/other-rows")
    _Handler.rows = [{"n": 1}, {"n": 2}]
    assert len(list(data.rows("own/x", None, "test"))) == 2     # not the first endpoint's cache


def test_hub_rows_page_cache_and_gating(home, server, monkeypatch):
    _Handler.rows = [{"n": i} for i in range(250)]
    got = list(data.rows("own/set", "c", "test"))
    assert [r["n"] for r in got] == list(range(250))
    _Handler.rows = []                                     # now served from the cache
    assert len(list(data.rows("own/set", "c", "test"))) == 250
    assert len(list(data.rows("own/set", "c", "test", refresh=True))) == 0
    monkeypatch.setenv("HF_TOKEN", "hf_secret")
    with pytest.raises(data.DataError, match="gated"):
        list(data.rows("gated/one", None, "test"))
    assert _Handler.seen_auth[-1] == "Bearer hf_secret"


# -- models, runs ---------------------------------------------------------------------------------


def test_openai_model(server):
    _Handler.answers = {"capital": "Paris"}
    m = models.OpenAIModel(server, "m")
    assert m.url.endswith("/v1/chat/completions")
    reply = m.ask([{"role": "user", "content": "the capital?"}])
    assert reply.text == "Paris" and reply.tokens == 3 and not reply.error
    failed = m.ask([{"role": "user", "content": "fail please"}])
    assert failed.error.startswith("HTTP 400")
    with pytest.raises(ValueError):
        models.open_model({"backend": "openai"})
    with pytest.raises(ValueError):
        models.open_model({"backend": "carrier-pigeon"})


def _bench(tmp_path, rows):
    path = tmp_path / "bench.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return registry.custom(str(path), config=None, split="test", question="q", answer="a",
                           kind="numeric")


def test_a_run_scores_records_and_resumes(home, server, tmp_path):
    rows = [{"id": str(i), "q": f"what is {i}+{i}", "a": 2 * i} for i in range(6)]
    rows.append({"id": "bad", "q": "no number", "a": "seven"})
    rows.append({"id": "err", "q": "fail please", "a": 1})
    _Handler.answers = {f"what is {i}+{i}": str(2 * i if i % 2 == 0 else 99) for i in range(6)}
    bench = _bench(tmp_path, rows)
    model = models.OpenAIModel(server, "m")
    events = []
    record = runner.run(bench, model, events=events.append)
    s = record["summary"]
    assert s["scored"] == 7 and s["correct"] == 3 and s["errors"] == 1 and s["skipped"] == 1
    assert record["status"] == "done"
    assert [e["event"] for e in events][0] == "start" and events[-1]["event"] == "done"
    assert sum(1 for e in events if e["event"] == "item") == 8

    stored = runner.load_run(record["id"], with_items=True)
    assert len(stored["items"]) == 8
    # Resuming asks nothing that was already asked.
    calls = []
    model.ask = lambda m, _orig=model.ask: (calls.append(1), _orig(m))[1]
    again = runner.run(bench, model, resume=record["id"])
    assert calls == [] and again["summary"]["scored"] == 7
    assert runner.local_leaderboard(bench.id)[0]["accuracy"] == pytest.approx(3 / 7)
    assert runner.list_runs()[0]["id"] == record["id"]


def test_cancel_and_refusing_unrunnable(home, server, tmp_path):
    bench = _bench(tmp_path, [{"id": str(i), "q": "q", "a": 1} for i in range(5)])
    cancel = threading.Event()
    cancel.set()
    record = runner.run(bench, models.OpenAIModel(server, "m"), cancel=cancel)
    assert record["status"] == "cancelled" and record["summary"]["scored"] == 0
    with pytest.raises(ValueError, match="leaderboard"):
        runner.run(registry.get("ww2bench"), models.OpenAIModel(server, "m"))


def test_the_judge_grades_free_form_misses(home, server, tmp_path):
    path = tmp_path / "b.jsonl"
    path.write_text(json.dumps({"id": "1", "q": "Name the city", "a": "Paris"}) + "\n")
    bench = registry.custom(str(path), config=None, split="test", question="q", answer="a")
    # The judge's prompt quotes the question, so its answer is matched first.
    _Handler.answers = {"You grade answers": "yes",
                        "Name the city": "It is the French capital, Paris, of course"}
    record = runner.run(bench, models.OpenAIModel(server, "m"), judge=models.OpenAIModel(server, "j"))
    assert record["summary"]["correct"] == 1 and record["summary"]["judged"] == 1


# -- leaderboards --------------------------------------------------------------------------------


def test_leaderboard_formats():
    ww2 = {"models": [{"display_name": "A", "overall": {"value": 0.7}, "knowledge_mean": {"value": 0.8}},
                      {"display_name": "B", "overall": {"value": 0.9}},
                      {"display_name": "C", "overall": None}]}
    rows = leaderboards.parse("ww2bench", ww2)
    assert [r["model"] for r in rows] == ["B", "A"] and rows[1]["detail"]["knowledge"] == 0.8
    rso = {"entries": [{"model": {"name": "m1", "provider": "lmstudio"},
                        "scores": {"normalized": 0.5, "rsostb_score": 10}},
                       {"model": {"name": "m2"}, "scores": {"normalized": 0.6}}]}
    assert [r["model"] for r in leaderboards.parse("rsostbtest", rso)] == ["m2", "m1"]
    with pytest.raises(ValueError):
        leaderboards.parse("other", {})


# -- bridge and CLI -------------------------------------------------------------------------------


def test_bridge_protocol(home, server, tmp_path):
    bench = _bench(tmp_path, [{"id": "1", "q": "what is 1+1", "a": 2}])
    _Handler.answers = {"what is 1+1": "2"}
    out = io.StringIO()
    b = bridge.Bridge(out)
    b.handle({"id": 1, "cmd": "list"})
    b.handle({"id": 2, "cmd": "info", "benchmark": "gsm8k"})
    b.handle({"id": 3, "cmd": "run", "benchmark": f"hf:{bench.dataset}",
              "fields": {"question": "q", "answer": "a", "type": "numeric"},
              "model": {"backend": "openai", "url": server, "model": "m"}})
    for _ in range(200):
        if '"id": 3' in out.getvalue():
            break
        threading.Event().wait(0.02)
    b.handle({"id": 4, "cmd": "nope"})
    assert b.handle({"id": 5, "cmd": "quit"}) is False
    lines = [json.loads(line) for line in out.getvalue().splitlines()]
    replies = {m["id"]: m for m in lines if "id" in m and "event" not in m}
    assert replies[1]["ok"] and len(replies[1]["data"]) == len(registry.BENCHMARKS)
    assert replies[2]["data"]["id"] == "gsm8k"
    assert replies[3]["ok"] and replies[3]["data"]["summary"]["correct"] == 1
    assert not replies[4]["ok"] and "unknown command" in replies[4]["error"]
    assert {"start", "item", "done"} <= {m["event"] for m in lines if "event" in m}


def test_command_line(home, server, tmp_path, capsys):
    from hypernix.interfaces.cli import main

    assert main(["benchie", "list"]) == 0
    assert "oscbench" in capsys.readouterr().out
    assert main(["benchie", "info", "ww2bench"]) == 0
    assert "Held out" in capsys.readouterr().out
    path = tmp_path / "b.jsonl"
    path.write_text(json.dumps({"id": "1", "q": "what is 2+2", "a": 4}) + "\n")
    _Handler.answers = {"what is 2+2": "4"}
    assert main(["benchie", "run", f"hf:{path}", "--question", "q", "--answer", "a", "--type",
                 "numeric", "--url", server, "--model", "m"]) == 0
    assert "100.0% (1/1)" in capsys.readouterr().out
    assert main(["benchie", "runs"]) == 0
    assert "done" in capsys.readouterr().out
    assert main(["benchie", "run", "gsm8k"]) == 2
    assert "name a model" in capsys.readouterr().err
    assert main(["benchie", "info", "nope"]) == 2


def test_old_oscbench_id_still_works():
    from hypernix.benchie import registry

    assert registry.get("rsostbtest-pro") is registry.get("oscbench")
    assert registry.get("oscbench").dataset == "ray0rf1re/OSCBench"
