#!/usr/bin/env python3
"""A small MCP server over stdio for the Lab's tests: tools add, echo and fail.

JSON-RPC 2.0, one message per line. Standard library only. Logs go to stderr,
as MCP requires, so the tests can check that stderr never reaches the protocol.
"""
import json
import sys

TOOLS = [
    {"name": "add", "description": "Add two integers and return the sum.",
     "inputSchema": {"type": "object", "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}},
                     "required": ["a", "b"]}},
    {"name": "echo", "description": "Return the text unchanged.",
     "inputSchema": {"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]}},
    {"name": "fail", "description": "Always fails.", "inputSchema": {"type": "object", "properties": {}}},
]


def reply(id_, result=None, error=None):
    msg = {"jsonrpc": "2.0", "id": id_}
    if error is not None:
        msg["error"] = error
    else:
        msg["result"] = result
    sys.stdout.write(json.dumps(msg) + "\n")
    sys.stdout.flush()


def main():
    print("mcp fixture starting", file=sys.stderr, flush=True)
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        msg = json.loads(line)
        method, id_ = msg.get("method"), msg.get("id")
        params = msg.get("params") or {}
        print(f"got {method}", file=sys.stderr, flush=True)
        if id_ is None:
            continue                      # a notification
        if method == "initialize":
            reply(id_, {"protocolVersion": params.get("protocolVersion", "2025-06-18"),
                        "capabilities": {"tools": {}}, "serverInfo": {"name": "fixture", "version": "1"}})
        elif method == "tools/list":
            reply(id_, {"tools": TOOLS})
        elif method == "tools/call":
            name, args = params.get("name"), params.get("arguments") or {}
            if name == "add":
                reply(id_, {"content": [{"type": "text", "text": str(int(args["a"]) + int(args["b"]))}]})
            elif name == "echo":
                reply(id_, {"content": [{"type": "text", "text": str(args.get("text", ""))}]})
            elif name == "fail":
                reply(id_, {"content": [{"type": "text", "text": "it failed on purpose"}], "isError": True})
            else:
                reply(id_, error={"code": -32602, "message": f"no tool {name}"})
        else:
            reply(id_, error={"code": -32601, "message": f"no method {method}"})


if __name__ == "__main__":
    main()
