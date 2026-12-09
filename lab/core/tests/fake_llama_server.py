#!/usr/bin/env python3
"""A stand-in llama-server for the Lab's tool-calling tests.

Started by the Lab exactly like the real one (as `llama-server -m MODEL --port N ...`). It
answers /health and streams /v1/chat/completions deterministically:

* tools offered, the last message the user's: a call to fixture__add with {"a": 2, "b": 3},
  its arguments split across chunks (as real servers stream them);
* the last message a tool result: "The sum is <result>.";
* no tools: "No tools here.";
* a model file whose name holds "notools" answers 500 to any request with tools (a chat
  template without tool support), so the Lab's fallback can be tested.
"""
import json
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

if "--version" in sys.argv:
    print("version: 1 (fa4e001)")
    sys.exit(0)
if "--help" in sys.argv:
    print("--port N --host H --alias A -m FNAME --ctx-size N --jinja --no-webui --parallel N --embeddings")
    sys.exit(0)

args = sys.argv[1:]
port = int(args[args.index("--port") + 1])
model = args[args.index("-m") + 1] if "-m" in args else ""
alias = args[args.index("--alias") + 1] if "--alias" in args else "fake"


def chunk(delta, finish=None):
    return {"choices": [{"index": 0, "delta": delta, "finish_reason": finish}], "model": alias}


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_GET(self):
        body = json.dumps({"status": "ok"}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        tools = req.get("tools") or []
        if tools and "notools" in model:
            body = b'{"error": {"message": "this template does not support tools"}}'
            self.send_response(500)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        last = (req.get("messages") or [{}])[-1]
        if last.get("role") == "tool":
            parts = [chunk({"content": "The sum is "}), chunk({"content": last.get("content", "") + "."}),
                     chunk({}, "stop")]
        elif tools:
            name = next((t["function"]["name"] for t in tools if t["function"]["name"].endswith("__add")), "missing")
            parts = [chunk({"content": "Let me add them."}),
                     chunk({"tool_calls": [{"index": 0, "id": "call_1", "type": "function",
                                            "function": {"name": name, "arguments": '{"a": 2,'}}]}),
                     chunk({"tool_calls": [{"index": 0, "function": {"arguments": ' "b": 3}'}}]}),
                     chunk({}, "tool_calls")]
        else:
            parts = [chunk({"content": "No tools here."}), chunk({}, "stop")]
        parts.append({"choices": [], "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}})
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        for p in parts:
            self.wfile.write(b"data: " + json.dumps(p).encode() + b"\n\n")
            self.wfile.flush()
        self.wfile.write(b"data: [DONE]\n\n")


ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()
