"""hypernix.benchie.bridge — the Python side of the Benchie TUI.

The protocol is hyped-pro's and tvtop-max's: one JSON object per line each
way. Requests carry an ``id`` and get one reply with that id; a run also
sends ``{"event": ...}`` lines while it goes::

    -> {"id": 3, "cmd": "run", "benchmark": "gsm8k", "model": {...}, "limit": 50}
    <- {"event": "start", "run": "...", ...}
    <- {"event": "item", "scored": 12, "accuracy": 0.58, ...}
    <- {"id": 3, "ok": true, "data": {...the finished run...}}

Commands: ``list``, ``info``, ``leaderboard``, ``runs``, ``show``, ``run``,
``cancel``, ``quit``. A run executes on its own thread, so ``cancel`` and
``list`` are answered while it is going.
"""
from __future__ import annotations

import json
import sys
import threading
from typing import Any, TextIO

from . import leaderboards, registry, runner
from .data import DataError
from .models import open_model

__all__ = ["Bridge", "serve"]


class Bridge:
    def __init__(self, out: TextIO = sys.stdout) -> None:
        self.out = out
        self.lock = threading.Lock()
        self.cancels: dict[int, threading.Event] = {}

    def send(self, message: dict[str, Any]) -> None:
        line = json.dumps(message, ensure_ascii=False, default=str)
        with self.lock:
            self.out.write(line + "\n")
            self.out.flush()

    def reply(self, rid: Any, data: Any = None, error: str | None = None, code: str = "BENCHIE") -> None:
        if error is None:
            self.send({"id": rid, "ok": True, "data": data})
        else:
            self.send({"id": rid, "ok": False, "code": code, "error": error})

    def _benchmark(self, msg: dict[str, Any]) -> registry.Benchmark:
        bid = str(msg.get("benchmark", ""))
        if bid.startswith("hf:"):
            f = msg.get("fields") or {}
            return registry.custom(bid[3:], config=f.get("config"), split=f.get("split") or "test",
                                   question=f.get("question", "question"),
                                   answer=f.get("answer", "answer"), choices=f.get("choices"),
                                   kind=f.get("type", "exact"))
        return registry.get(bid)

    def handle(self, msg: dict[str, Any]) -> bool:
        rid, cmd = msg.get("id"), msg.get("cmd")
        try:
            if cmd == "list":
                self.reply(rid, [b.as_dict() for b in registry.BENCHMARKS.values()])
            elif cmd == "info":
                bench = self._benchmark(msg)
                self.reply(rid, {**bench.as_dict(), "local": runner.local_leaderboard(bench.id)})
            elif cmd == "leaderboard":
                bench = self._benchmark(msg)
                published = leaderboards.fetch(bench) if bench.leaderboard else None
                self.reply(rid, {"published": published, "local": runner.local_leaderboard(bench.id)})
            elif cmd == "runs":
                self.reply(rid, runner.list_runs())
            elif cmd == "show":
                self.reply(rid, runner.load_run(str(msg.get("run")), with_items=bool(msg.get("items"))))
            elif cmd == "run":
                self._start_run(rid, msg)
            elif cmd == "cancel":
                event = self.cancels.get(int(msg.get("request", -1)))
                if event is not None:
                    event.set()
                self.reply(rid, {"cancelled": event is not None})
            elif cmd == "quit":
                for event in self.cancels.values():
                    event.set()
                self.reply(rid, {"bye": True})
                return False
            else:
                self.reply(rid, error=f"unknown command {cmd!r}", code="BENCHIE-CMD")
        except (ValueError, DataError) as exc:
            self.reply(rid, error=str(exc))
        return True

    def _start_run(self, rid: Any, msg: dict[str, Any]) -> None:
        bench = self._benchmark(msg)
        model = open_model(dict(msg.get("model") or {}))
        judge = open_model(dict(msg["judge"])) if msg.get("judge") else None
        cancel = threading.Event()
        self.cancels[int(rid)] = cancel

        def work() -> None:
            try:
                record = runner.run(bench, model, limit=msg.get("limit"), judge=judge,
                                    resume=msg.get("resume"), events=self.send, cancel=cancel)
                self.reply(rid, record)
            except Exception as exc:  # noqa: BLE001 - reported to the screen, not raised
                self.reply(rid, error=f"{type(exc).__name__}: {exc}", code="BENCHIE-RUN")
            finally:
                self.cancels.pop(int(rid), None)
                close = getattr(model, "close", None)  # a server Benchie started for this run
                if callable(close):
                    close()

        threading.Thread(target=work, daemon=True).start()


def serve(stdin: TextIO = sys.stdin, stdout: TextIO = sys.stdout) -> int:
    bridge = Bridge(stdout)
    for line in stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except ValueError:
            bridge.reply(None, error="not JSON", code="BENCHIE-JSON")
            continue
        if not bridge.handle(msg):
            break
    return 0


if __name__ == "__main__":
    sys.exit(serve())
