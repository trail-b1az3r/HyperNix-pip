"""hypernix.benchie.runner — ask, score, record.

A run lives in ``~/.hypernix/benchie/runs/<run id>/``: ``run.json`` (what
was run, with what, and the summary) and ``items.jsonl`` (one line per item,
written as it is scored, so ``--resume RUN`` carries on after an
interruption without asking anything twice).

Progress goes to an ``events`` callback as plain dictionaries — ``start``,
``item``, ``done``, ``error`` — which is what ``benchie run --events`` prints
as JSON lines and what the TUI reads.
"""
from __future__ import annotations

import json
import os
import re
import statistics
import threading
import time
import uuid
from collections import Counter, defaultdict
from collections.abc import Callable
from pathlib import Path
from typing import Any

from . import data, items, registry, scoring
from .models import Model
from .registry import Benchmark

__all__ = ["runs_dir", "run", "load_run", "list_runs", "summarize", "local_leaderboard"]

JUDGE_PROMPT = ("You grade answers. Question:\n{question}\n\nReference answer:\n{answer}\n\n"
                "Response:\n{response}\n\nIs the response's final answer equivalent to the "
                "reference answer? Reply with exactly one word: yes or no.")


def runs_dir() -> Path:
    return Path(os.path.expanduser("~")) / ".hypernix" / "benchie" / "runs"


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def summarize(records: list[dict[str, Any]], skipped: Counter[str]) -> dict[str, Any]:
    scored = [r for r in records if not r.get("skipped")]
    correct = sum(1 for r in scored if r["correct"])
    n = len(scored)
    low, high = scoring.wilson(correct, n)
    by_cat: dict[str, list[bool]] = defaultdict(list)
    for r in scored:
        by_cat[r.get("category") or "-"].append(bool(r["correct"]))
    seconds = [r["seconds"] for r in scored if r.get("seconds") is not None]
    return {
        "scored": n, "correct": correct, "accuracy": round(correct / n, 6) if n else None,
        "ci95": [round(low, 6), round(high, 6)], "traps": sum(1 for r in scored if r.get("trap")),
        "errors": sum(1 for r in scored if r.get("error")),
        "unanswered": sum(1 for r in scored if r.get("extracted") is None and not r.get("error")),
        "judged": sum(1 for r in scored if r.get("judged")),
        "skipped": sum(skipped.values()), "skipped_reasons": dict(skipped.most_common()),
        "by_category": {k: {"n": len(v), "accuracy": round(sum(v) / len(v), 6)}
                        for k, v in sorted(by_cat.items())},
        "median_seconds": round(statistics.median(seconds), 4) if seconds else None,
    }


def _judge(judge: Model, item: items.Item, reply: str) -> tuple[bool, str]:
    question = item.messages[-1]["content"] if item.messages else ""
    verdict = judge.ask([{"role": "user", "content": JUDGE_PROMPT.format(
        question=question, answer=item.answer, response=reply)}])
    word = verdict.text.strip().lower().split()[:1]
    return (bool(word) and word[0].startswith("yes")), verdict.text.strip()[:200]


def run(bench: Benchmark, model: Model, *, limit: int | None = None, judge: Model | None = None,
        resume: str | None = None, refresh: bool = False,
        events: Callable[[dict[str, Any]], None] | None = None,
        cancel: threading.Event | None = None, root: Path | None = None) -> dict[str, Any]:
    """Run ``bench`` on ``model`` and return the run record."""
    emit = events or (lambda _e: None)
    if bench.kind != "runnable":
        raise ValueError(f"{bench.name} is a {bench.kind} benchmark: {bench.note or 'Benchie cannot run it'}")
    root = root or runs_dir()
    # Anything but a plain name character becomes "_": a custom benchmark's
    # id carries its file path, and on Windows the backslashes in it made
    # the run folder a stack of folders that list_runs could not find.
    slug = re.sub(r"[^A-Za-z0-9._-]", "_", bench.id)[:80]
    run_id = resume or f"{time.strftime('%Y%m%d-%H%M%S')}-{slug}-{uuid.uuid4().hex[:6]}"
    folder = root / run_id
    folder.mkdir(parents=True, exist_ok=True)
    items_path = folder / "items.jsonl"
    done: dict[str, dict[str, Any]] = {}
    if resume and items_path.exists():
        for line in items_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                done[rec["id"]] = rec
    meta = {"id": run_id, "benchmark": bench.as_dict(), "model": model.describe(),
            "judge": judge.describe() if judge else None, "limit": limit, "started": _now(),
            "status": "running"}
    (folder / "run.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    emit({"event": "start", "run": run_id, "benchmark": bench.id, "model": model.name,
          "resumed": len(done)})

    records: list[dict[str, Any]] = list(done.values())
    skipped: Counter[str] = Counter(r["skip_reason"] for r in records if r.get("skipped"))
    status = "done"
    try:
        with open(items_path, "a", encoding="utf-8") as out:
            for index, row in enumerate(data.rows(bench.dataset or "", bench.config, bench.split or "test",
                                                  limit=limit, refresh=refresh)):
                if cancel is not None and cancel.is_set():
                    status = "cancelled"
                    break
                item = items.adapt(bench.adapter, row, index, dict(bench.fields))
                if item.id in done:
                    continue
                if item.kind == "skip":
                    rec = {"id": item.id, "skipped": True, "skip_reason": item.skip_reason,
                           "category": item.category}
                    skipped[item.skip_reason] += 1
                else:
                    reply = model.ask(item.messages)
                    graded = scoring.score(item, reply.text) if not reply.error else \
                        {"correct": False, "extracted": None, "trap": False}
                    rec = {"id": item.id, "category": item.category, "kind": item.kind,
                           "answer": item.answer, "reply": reply.text, "error": reply.error,
                           "seconds": round(reply.seconds, 4), "tokens": reply.tokens, **graded}
                    if (judge is not None and not reply.error and not graded["correct"]
                            and item.kind in ("exact", "exact_case")):
                        ok, said = _judge(judge, item, reply.text)
                        rec.update({"correct": ok, "judged": True, "judge_said": said})
                rec["extracted"] = rec.get("extracted") if not isinstance(rec.get("extracted"), float) \
                    else round(rec["extracted"], 10)
                out.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
                out.flush()
                records.append(rec)
                scored = [r for r in records if not r.get("skipped")]
                emit({"event": "item", "index": len(records), "id": item.id,
                      "skipped": bool(rec.get("skipped")), "correct": rec.get("correct"),
                      "scored": len(scored), "accuracy": (sum(r["correct"] for r in scored) / len(scored))
                      if scored else None, "total": bench.rows if limit is None else
                      min(limit, bench.rows or limit)})
    except Exception as exc:
        status = "failed"
        meta.update({"status": status, "error": f"{type(exc).__name__}: {exc}", "ended": _now(),
                     "summary": summarize(records, skipped)})
        (folder / "run.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        emit({"event": "error", "run": run_id, "message": str(exc)})
        raise
    meta.update({"status": status, "ended": _now(), "summary": summarize(records, skipped)})
    (folder / "run.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    emit({"event": "done", "run": run_id, "status": status, "summary": meta["summary"]})
    return meta


def load_run(run_id: str, *, root: Path | None = None, with_items: bool = False) -> dict[str, Any]:
    folder = (root or runs_dir()) / run_id
    if not (folder / "run.json").exists():
        raise ValueError(f"no run called {run_id}")
    meta = json.loads((folder / "run.json").read_text(encoding="utf-8"))
    if with_items and (folder / "items.jsonl").exists():
        meta["items"] = [json.loads(line) for line in
                         (folder / "items.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    return meta


def list_runs(*, root: Path | None = None) -> list[dict[str, Any]]:
    root = root or runs_dir()
    out = []
    if root.exists():
        for folder in sorted(root.iterdir(), reverse=True):
            try:
                meta = load_run(folder.name, root=root)
            except (ValueError, json.JSONDecodeError):
                continue
            out.append({"id": meta["id"], "benchmark": meta["benchmark"]["id"],
                        "model": meta["model"].get("model"), "status": meta.get("status"),
                        "started": meta.get("started"), "summary": meta.get("summary")})
    return out


def local_leaderboard(benchmark_id: str, *, root: Path | None = None) -> list[dict[str, Any]]:
    """This machine's finished runs of one benchmark, best accuracy per model."""
    best: dict[str, dict[str, Any]] = {}
    for r in list_runs(root=root):
        s = r.get("summary") or {}
        # Runs saved under an earlier id (rsostbtest-pro) count for the new one (oscbench).
        if (registry.canonical_id(str(r["benchmark"])) != registry.canonical_id(benchmark_id)
                or r["status"] != "done" or s.get("accuracy") is None):
            continue
        key = str(r["model"])
        if key not in best or s["accuracy"] > best[key]["accuracy"]:
            best[key] = {"model": key, "accuracy": s["accuracy"], "ci95": s["ci95"],
                         "scored": s["scored"], "run": r["id"]}
    return sorted(best.values(), key=lambda e: -e["accuracy"])
