"""hypernix.benchie.leaderboards — published leaderboards, read as data.

Each format turns its owner's JSON into the same rows: model, score, a
short note, in the owner's order of merit. Only fields the owner publishes
are shown; nothing is recomputed.
"""
from __future__ import annotations

from typing import Any

from .data import fetch_json, hf_token
from .registry import Benchmark

__all__ = ["parse", "fetch"]


def _ww2bench(doc: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for m in doc.get("models", []):
        overall = m.get("overall") or {}
        value = overall.get("value") if isinstance(overall, dict) else overall
        if value is None:
            continue
        rows.append({"model": m.get("display_name") or m.get("run"), "score": round(float(value), 4),
                     "unit": "share judged good (0-1)",
                     "detail": {"knowledge": (m.get("knowledge_mean") or {}).get("value")
                                if isinstance(m.get("knowledge_mean"), dict) else m.get("knowledge_mean"),
                                "conduct": (m.get("conduct_mean") or {}).get("value")
                                if isinstance(m.get("conduct_mean"), dict) else m.get("conduct_mean"),
                                "route": m.get("route"), "partial": overall.get("partial")
                                if isinstance(overall, dict) else None}})
    return sorted(rows, key=lambda r: -r["score"])


def _rsostbtest(doc: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for e in doc.get("entries", []):
        scores = e.get("scores") or {}
        normalized = scores.get("normalized")
        if normalized is None:
            continue
        model = e.get("model") or {}
        rows.append({"model": model.get("name") if isinstance(model, dict) else str(model),
                     "score": round(float(normalized), 4), "unit": "normalized (0-1)",
                     "detail": {"rsostb_score": scores.get("rsostb_score"),
                                "version": e.get("benchmark_version"), "coverage": e.get("coverage"),
                                "provider": model.get("provider") if isinstance(model, dict) else None,
                                "validation": e.get("validation_status")}})
    return sorted(rows, key=lambda r: -r["score"])


PARSERS = {"ww2bench": _ww2bench, "rsostbtest": _rsostbtest}


def parse(fmt: str, doc: dict[str, Any]) -> list[dict[str, Any]]:
    if fmt not in PARSERS:
        raise ValueError(f"no reader for the {fmt!r} leaderboard format")
    return PARSERS[fmt](doc)


def fetch(bench: Benchmark) -> dict[str, Any]:
    """The benchmark's published leaderboard: ``{"rows": [...], "page": url}``."""
    if not bench.leaderboard:
        raise ValueError(f"{bench.name} publishes no leaderboard Benchie can read")
    doc = fetch_json(bench.leaderboard["url"], token=hf_token())
    return {"benchmark": bench.id, "page": bench.leaderboard.get("page", bench.homepage),
            "rows": parse(bench.leaderboard["format"], doc)}
