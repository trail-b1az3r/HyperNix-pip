"""Two dependencies ship a cache that unpickles files from disk, with no fixed
release: lm-eval's request cache (sqlitedict, used only when ``use_cache=`` is
given) and llama-cpp-python's ``LlamaDiskCache`` (diskcache). HyperNix must
never turn either on; a file someone can write into such a cache would run
code when it is read back.
"""
from __future__ import annotations

import re
from pathlib import Path

SRC = Path(__file__).resolve().parents[2] / "src" / "hypernix"


def _sources():
    for path in SRC.rglob("*.py"):
        yield path, path.read_text(encoding="utf-8", errors="replace")


def test_lm_eval_never_gets_a_request_cache():
    offenders = []
    for path, text in _sources():
        if "lm_eval" not in text:
            continue
        for call in re.finditer(r"simple_evaluate\((.*?)\)", text, re.S):
            if "use_cache" in call.group(1) or "cache_requests" in call.group(1):
                offenders.append(path.name)
        if re.search(r"\bcommon\b.*\buse_cache\s*=", text):
            offenders.append(path.name)
    assert offenders == []


def test_nothing_uses_a_pickling_disk_cache():
    pattern = re.compile(r"LlamaDiskCache|import diskcache|from diskcache|import sqlitedict|from sqlitedict")
    assert [p.name for p, text in _sources() if pattern.search(text)] == []
