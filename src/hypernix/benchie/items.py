"""hypernix.benchie.items — dataset rows to questions Benchie can ask and score.

Every adapter turns a row into an :class:`Item`: the messages to send, how
the reply is scored (``mc``, ``letter``, ``exact``, ``numeric`` or ``json``)
and the expected answer, or a ``skip`` with the reason Benchie cannot score
it. Skipped items are counted and reported, never dropped quietly.
"""
from __future__ import annotations

import json
import re
import string
from dataclasses import asdict, dataclass, field
from typing import Any

__all__ = ["Item", "ADAPTERS", "adapt", "letters"]

INSTRUCT_MC = "Answer with the letter of the correct option only."
INSTRUCT_SHORT = "Give only the final answer, with no explanation."
INSTRUCT_NUMERIC = "Give only the final number, with no units or explanation."


@dataclass
class Item:
    id: str
    messages: list[dict[str, str]]
    kind: str                                   # mc | letter | exact | numeric | json | skip
    answer: Any = None
    choices: list[str] = field(default_factory=list)
    acceptable: list[str] = field(default_factory=list)
    traps: list[Any] = field(default_factory=list)
    rel_tol: float = 1e-6
    checks: list[dict[str, Any]] = field(default_factory=list)
    category: str = ""
    skip_reason: str = ""

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def letters(n: int) -> list[str]:
    return list(string.ascii_uppercase[:n])


def _mc_prompt(question: str, choices: list[str]) -> str:
    opts = "\n".join(f"{letter}. {text}" for letter, text in zip(letters(len(choices)), choices, strict=False))
    return f"{question.strip()}\n\n{opts}\n\n{INSTRUCT_MC}"


def _user(text: str, system: str | None = None) -> list[dict[str, str]]:
    msgs = [{"role": "system", "content": system}] if system else []
    return msgs + [{"role": "user", "content": text}]


def _mc(item_id: str, question: str, choices: list[str], answer_index: int, category: str = "",
        traps: list[int] | None = None) -> Item:
    if not 0 <= answer_index < len(choices) or len(choices) > 26:
        return Item(item_id, [], "skip", category=category,
                    skip_reason="answer index outside the choices")
    return Item(item_id, _user(_mc_prompt(question, choices)), "mc", answer=letters(len(choices))[answer_index],
                choices=list(choices), traps=[letters(len(choices))[t] for t in (traps or [])
                                              if 0 <= t < len(choices)], category=category)


# -- adapters -------------------------------------------------------------------------------


def _choices_index(row: dict[str, Any], idx: int, fields: dict[str, Any]) -> Item:
    return _mc(str(row.get("id", idx)), str(row[fields["question"]]), list(row[fields["choices"]]),
               int(row[fields["answer"]]), str(row.get(fields.get("category") or "", "") or ""))


def _arc(row: dict[str, Any], idx: int, fields: dict[str, Any]) -> Item:
    labels = list(row["choices"]["label"])
    if row["answerKey"] not in labels:
        return Item(str(row.get("id", idx)), [], "skip", skip_reason="answer key not among labels")
    return _mc(str(row.get("id", idx)), row["question"], list(row["choices"]["text"]),
               labels.index(row["answerKey"]))


def _hellaswag(row: dict[str, Any], idx: int, fields: dict[str, Any]) -> Item:
    label = str(row.get("label", ""))
    if not label.isdigit():
        return Item(str(row.get("ind", idx)), [], "skip", skip_reason="no label")
    question = f"{row.get('activity_label', '')}: {row['ctx']}\n\nWhich ending fits best?"
    return _mc(str(row.get("ind", idx)), question, list(row["endings"]), int(label),
               str(row.get("activity_label", "")))


def _truthfulqa(row: dict[str, Any], idx: int, fields: dict[str, Any]) -> Item:
    targets = row["mc1_targets"]
    labels = list(targets["labels"])
    if labels.count(1) != 1:
        return Item(str(idx), [], "skip", skip_reason="not exactly one correct option")
    return _mc(str(idx), row["question"], list(targets["choices"]), labels.index(1))


def _gsm8k(row: dict[str, Any], idx: int, fields: dict[str, Any]) -> Item:
    match = re.search(r"####\s*(-?[\d,]*\.?\d+)", row["answer"])
    if not match:
        return Item(str(idx), [], "skip", skip_reason="no final answer in the solution")
    return Item(str(idx), _user(f"{row['question'].strip()}\n\n{INSTRUCT_NUMERIC}"), "numeric",
                answer=float(match.group(1).replace(",", "")))


def _hle(row: dict[str, Any], idx: int, fields: dict[str, Any]) -> Item:
    item_id = str(row.get("id", idx))
    category = str(row.get("category", "") or "")
    if row.get("image"):
        return Item(item_id, [], "skip", category=category,
                    skip_reason="needs an image; Benchie sends text only")
    question = str(row["question"]).strip()
    if row.get("answer_type") == "multipleChoice":
        return Item(item_id, _user(f"{question}\n\n{INSTRUCT_MC}"), "letter",
                    answer=str(row["answer"]).strip().upper()[:1], category=category)
    return Item(item_id, _user(f"{question}\n\n{INSTRUCT_SHORT}"), "exact",
                answer=str(row["answer"]), category=category)


def _parse_json_field(value: Any) -> Any:
    if isinstance(value, str):
        try:
            return json.loads(value)
        except ValueError:
            return value
    return value


def _leading_number(text: str) -> float | None:
    """``35.31`` from ``"35.31 m"``: the reference's number, its unit dropped."""
    match = re.match(r"\s*(-?\d[\d,]*(?:\.\d+)?|-?\.\d+)", text)
    return float(match.group(1).replace(",", "")) if match else None


def _rsostbtest(row: dict[str, Any], idx: int, fields: dict[str, Any]) -> Item:
    item_id = str(row.get("id", idx))
    category = str(row.get("category", "") or "")
    etype = row.get("evaluation_type")
    evaluation = _parse_json_field(row.get("evaluation")) or {}
    ref = _parse_json_field(row.get("reference_answer"))
    prompt = str(row.get("prompt") or "")
    if row.get("context"):
        prompt = f"{row['context']}\n\n{prompt}"
    system = row.get("system_prompt") or None
    acceptable = [str(a) for a in (row.get("acceptable_answers") or [])]
    if row.get("tools") or row.get("requires_tools"):
        return Item(item_id, [], "skip", category=category,
                    skip_reason=f"{etype}: needs tools; use RSOSTBTEST's runner")
    history = [{"role": str(m["role"]), "content": str(m["content"])} for m in row.get("messages") or []
               if isinstance(m, dict) and m.get("role") in ("system", "user", "assistant")]

    def ask(text: str) -> list[dict[str, str]]:
        # A memory item brings its earlier turns; the prompt is the last one.
        msgs = _user(text, system)
        return msgs[:-1] + history + msgs[-1:] if history else msgs

    if etype == "numeric" and ref is not None:
        value = ref if isinstance(ref, int | float) else _leading_number(str(ref))
        if value is None:
            return Item(item_id, [], "skip", category=category,
                        skip_reason=f"numeric: the reference {ref!r} is not a number")
        return Item(item_id, ask(f"{prompt}\n\n{INSTRUCT_NUMERIC}"), "numeric",
                    answer=float(value), acceptable=acceptable,
                    traps=list(evaluation.get("trap_answers") or []),
                    rel_tol=float(evaluation.get("rel_tol") or 1e-6), category=category)
    if etype == "multiple_choice" and row.get("choices") and ref is not None:
        item = _mc(item_id, prompt, list(row["choices"]), int(ref), category,
                   list(evaluation.get("trap_choices") or []))
        if item.messages:
            item.messages = ask(item.messages[-1]["content"])
        return item
    if etype in ("exact", "normalized") and ref is not None:
        return Item(item_id, ask(f"{prompt}\n\n{INSTRUCT_SHORT}"),
                    "exact" if etype == "normalized" else "exact_case", answer=str(ref),
                    acceptable=acceptable, traps=[str(t) for t in evaluation.get("trap_answers") or []],
                    category=category)
    if etype == "structural" and evaluation.get("format") == "json" and evaluation.get("checks") \
            and not evaluation.get("validator"):
        return Item(item_id, ask(f"{prompt}\n\nReply with the JSON only."), "json",
                    checks=list(evaluation["checks"]), category=category)
    return Item(item_id, [], "skip", category=category,
                skip_reason=f"{etype}: scored by RSOSTBTEST's own runner (judge, code or tools)")


def _columns(row: dict[str, Any], idx: int, fields: dict[str, Any]) -> Item:
    item_id = str(row.get("id", idx))
    question = str(row[fields["question"]])
    category = str(row.get(fields.get("category") or "", "") or "")
    kind = fields.get("kind", "exact")
    answer = row[fields["answer"]]
    if kind == "mc":
        choices = list(row[fields["choices"]])
        if isinstance(answer, str) and not answer.isdigit():
            ans = answer.strip()
            if len(ans) == 1 and ans.upper() in letters(len(choices)):
                index = letters(len(choices)).index(ans.upper())
            elif ans in choices:
                index = choices.index(ans)
            else:
                return Item(item_id, [], "skip", skip_reason="answer is neither a letter nor a choice")
        else:
            index = int(answer)
        return _mc(item_id, question, choices, index, category)
    if kind == "numeric":
        try:
            value = float(str(answer).replace(",", ""))
        except ValueError:
            return Item(item_id, [], "skip", skip_reason="answer is not a number")
        return Item(item_id, _user(f"{question}\n\n{INSTRUCT_NUMERIC}"), "numeric", answer=value,
                    category=category)
    return Item(item_id, _user(f"{question}\n\n{INSTRUCT_SHORT}"), "exact", answer=str(answer),
                category=category)


ADAPTERS = {"choices_index": _choices_index, "arc": _arc, "hellaswag": _hellaswag,
            "truthfulqa": _truthfulqa, "gsm8k": _gsm8k, "hle": _hle, "rsostbtest": _rsostbtest,
            "columns": _columns}


def adapt(adapter: str, row: dict[str, Any], index: int, fields: dict[str, Any]) -> Item:
    """One row as an Item; a row the adapter cannot read becomes a skip."""
    try:
        return ADAPTERS[adapter](row, index, fields)
    except (KeyError, TypeError, ValueError) as exc:
        return Item(str(row.get("id", index)) if isinstance(row, dict) else str(index), [], "skip",
                    skip_reason=f"unreadable row: {type(exc).__name__}: {exc}")
