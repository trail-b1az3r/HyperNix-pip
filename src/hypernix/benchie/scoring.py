"""hypernix.benchie.scoring — read a reply and decide whether it is right.

Rules, deterministic and plain, so a score can be reproduced by reading
this file:

* ``mc`` / ``letter``: the option letter the reply commits to. "Answer: C",
  "(C)", "C." or a lone "C" count; failing that, a reply that quotes exactly
  one option's text counts as that option. Anything else is unanswered.
* ``exact``: equal after lower-casing, removing punctuation, articles
  (a, an, the) and extra spaces; or equal to an acceptable answer.
  ``exact_case`` keeps case.
* ``numeric``: the last number in the reply (``1,234``, ``-0.5``, ``3/8``,
  ``45%`` as written), within the item's relative tolerance of the answer.
* ``json``: the first JSON object in the reply, with every check's path
  equal to its ``equals`` value, or within ``tol`` (relative) of ``approx``.

A reply matching one of the item's trap answers is wrong and flagged
``trap``. :func:`wilson` gives the 95% interval of an accuracy.
"""
from __future__ import annotations

import json
import math
import re
import string
from fractions import Fraction
from typing import Any

from .items import Item, letters

__all__ = ["score", "extract_letter", "extract_number", "normalize", "wilson", "first_json"]

_THINK = re.compile(r"<think>.*?</think>", re.S | re.I)
_NUMBER = re.compile(r"-?\d[\d,]*(?:\.\d+)?(?:\s*/\s*\d+)?|-?\.\d+")


def _clean(reply: str) -> str:
    return _THINK.sub("", reply or "").strip()


def normalize(text: str) -> str:
    text = text.lower().strip()
    text = "".join(ch for ch in text if ch not in string.punctuation)
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())


def extract_letter(reply: str, n_choices: int, choices: list[str] | None = None) -> str | None:
    text = _clean(reply)
    valid = "".join(letters(n_choices))
    if not valid:
        return None
    patterns = [rf"(?:answer|option|choice)\s*(?:is|:)?\s*\(?([{valid}])\)?\b",
                rf"^\(?([{valid}])\)?[.:)\s]*$", rf"^\(?([{valid}])\)?[.:)]\s",
                rf"\(([{valid}])\)", rf"\b([{valid}])\.\s*$"]
    for pat in patterns:
        found = re.findall(pat, text, flags=re.I | re.M)
        if found:
            return found[-1].upper()
    if re.fullmatch(rf"[{valid}]", text.strip().upper()):
        return text.strip().upper()
    if choices:
        quoted = [i for i, c in enumerate(choices) if c and normalize(c) and normalize(c) in normalize(text)]
        if len(quoted) == 1:
            return letters(n_choices)[quoted[0]]
    return None


def extract_number(reply: str) -> float | None:
    text = _clean(reply)
    boxed = re.findall(r"\\boxed\{([^}]*)\}", text)
    if boxed:
        text = boxed[-1]
    found = _NUMBER.findall(text)
    if not found:
        return None
    raw = found[-1].replace(",", "").replace(" ", "")
    try:
        return float(Fraction(raw)) if "/" in raw else float(raw)
    except (ValueError, ZeroDivisionError):
        return None


def first_json(reply: str) -> Any:
    text = _clean(reply)
    fenced = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    if fenced:
        text = fenced.group(1)
    start = text.find("{")
    while start >= 0:
        depth = 0
        for end in range(start, len(text)):
            if text[end] == "{":
                depth += 1
            elif text[end] == "}":
                depth -= 1
                if depth == 0:
                    try:
                        return json.loads(text[start:end + 1])
                    except ValueError:
                        break
        start = text.find("{", start + 1)
    return None


def _path(obj: Any, path: str) -> Any:
    for part in str(path).split("."):
        if isinstance(obj, dict) and part in obj:
            obj = obj[part]
        elif isinstance(obj, list) and part.isdigit() and int(part) < len(obj):
            obj = obj[int(part)]
        else:
            return _MISSING
    return obj


_MISSING = object()


def _check(obj: Any, check: dict[str, Any]) -> bool:
    """One structural check: ``equals`` (the value itself) or ``approx`` with
    a relative ``tol``."""
    value = _path(obj, check.get("path", ""))
    if value is _MISSING:
        return False
    if "equals" in check:
        return value == check["equals"]
    if "approx" in check:
        try:
            return _close(float(value), float(check["approx"]), float(check.get("tol", 1e-6)))
        except (TypeError, ValueError):
            return False
    return False


def _close(a: float, b: float, rel_tol: float) -> bool:
    return math.isclose(a, b, rel_tol=rel_tol, abs_tol=1e-9)


def score(item: Item, reply: str) -> dict[str, Any]:
    """``{"correct": bool, "extracted": ..., "trap": bool}`` for a reply."""
    out: dict[str, Any] = {"correct": False, "extracted": None, "trap": False}
    if item.kind in ("mc", "letter"):
        n = len(item.choices) or 26
        got = extract_letter(reply, n, item.choices or None)
        out["extracted"] = got
        out["correct"] = got is not None and got == item.answer
        out["trap"] = got is not None and got in item.traps
    elif item.kind in ("exact", "exact_case"):
        text = _clean(reply).splitlines()[0].strip() if _clean(reply) else ""
        text = re.sub(r"^(final answer|answer)\s*[:\-]\s*", "", text, flags=re.I)
        out["extracted"] = text
        if item.kind == "exact_case":
            def eq(a, b):
                return a.strip().strip(".") == b.strip().strip(".")
        else:
            def eq(a, b):
                return normalize(a) == normalize(b)
        targets = [str(item.answer), *item.acceptable]
        out["correct"] = any(eq(text, t) for t in targets)
        out["trap"] = not out["correct"] and any(eq(text, str(t)) for t in item.traps)
    elif item.kind == "numeric":
        got = extract_number(reply)
        out["extracted"] = got
        if got is not None:
            targets = [float(item.answer)]
            for a in item.acceptable:
                try:
                    targets.append(float(Fraction(a.replace(" ", ""))))
                except (ValueError, ZeroDivisionError):
                    pass
            out["correct"] = any(_close(got, t, item.rel_tol) for t in targets)
            out["trap"] = not out["correct"] and any(
                isinstance(t, int | float) and _close(got, float(t), item.rel_tol) for t in item.traps)
    elif item.kind == "json":
        obj = first_json(reply)
        out["extracted"] = obj
        if isinstance(obj, dict | list):
            out["correct"] = bool(item.checks) and all(_check(obj, c) for c in item.checks)
    return out


def wilson(correct: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """The Wilson 95% interval of ``correct / n``."""
    if n == 0:
        return (0.0, 0.0)
    p = correct / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))
