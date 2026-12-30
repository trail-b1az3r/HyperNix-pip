#!/usr/bin/env python3
"""Which of CI's macOS jobs ran, failed, or were never given a Mac.

GitHub drops a macOS job that waits too long for a runner ("The job was
not acquired by Runner of type hosted"). It ends as ``cancelled`` with no
runner's name on it, and used to turn CI red with no test failing. ci.yml
asks here which Pythons, and whether the iPhone simulator job, that
happened to and queues those again.

    gh api .../actions/runs/ID/jobs | macos_jobs.py missed    # JSON list for the next try
    gh api .../actions/runs/ID/jobs | macos_jobs.py missed-ios  # true or false
    gh api .../actions/runs/ID/jobs | macos_jobs.py verdict   # exit 1 unless all passed

Only a job that never started is tried again. One that ran and failed,
or was cancelled while running, is a failure.
"""
from __future__ import annotations

import json
import re
import sys
from collections.abc import Iterable
from typing import Any

VERSIONS = ("3.11", "3.12", "3.14", "3.15")
#: The simulator job, beside the Pythons in every answer.
IOS = "iPhone simulator"
_IOS_NAME = "integration — iPhone simulator + live API"
_NAME = re.compile(r"test all series \(py(\d+\.\d+) on macOS\)")


def outcomes(jobs: Iterable[dict[str, Any]]) -> dict[str, str]:
    """``{python or IOS: "passed" | "failed" | "missed"}``."""
    seen: dict[str, set[str]] = {what: set() for what in (*VERSIONS, IOS)}
    for job in jobs:
        name = job.get("name") or ""
        match = _NAME.search(name)
        what = match.group(1) if match else IOS if name.endswith(_IOS_NAME) else ""
        if what not in seen:
            continue
        if job.get("conclusion") == "success":
            state = "passed"
        elif job.get("conclusion") == "cancelled" and not job.get("runner_name"):
            state = "missed"
        else:
            state = "failed"
        seen[what].add(state)
    return {what: "failed" if "failed" in states else "passed" if "passed" in states else "missed"
            for what, states in seen.items()}


def read_jobs(text: str) -> list[dict[str, Any]]:
    """The jobs of one or more concatenated API pages."""
    decoder, jobs, at = json.JSONDecoder(), [], 0
    while text[at:].strip():
        at += len(text[at:]) - len(text[at:].lstrip())
        page, at = decoder.raw_decode(text, at)
        jobs += page["jobs"]
    return jobs


def main(argv: list[str]) -> int:
    result = outcomes(read_jobs(sys.stdin.read()))
    if argv == ["missed"]:
        print(json.dumps([v for v in VERSIONS if result[v] == "missed"]))
        return 0
    if argv == ["missed-ios"]:
        print("true" if result[IOS] == "missed" else "false")
        return 0
    if argv == ["verdict"]:
        for what, state in result.items():
            label = what if what == IOS else f"Python {what}"
            print(f"{label} on macOS: {state}")
            if state == "missed":
                print(f"::error::GitHub never gave {label} a macOS runner, in any try")
        return 0 if all(state == "passed" for state in result.values()) else 1
    print(__doc__, file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
