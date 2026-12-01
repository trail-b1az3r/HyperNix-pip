"""hypernix.system.launchchain — the steps after ``launch-script -1``.

``launch-script -1 'A' -2c 'B' -3b 'C' -4a 'D'`` runs A, then B if A
succeeded, then C if the last step that ran failed, and starts D in the
background. The steps are:

======  ==========  ==================================================
flag    long form   runs
======  ==========  ==================================================
-Na     -backM      in the background, straight away; the chain goes on
-Nb     -altM       only if the last step that ran in the foreground failed
-Nc     -andM       only if the last step that ran in the foreground succeeded
======  ==========  ==================================================

``N`` is the step's number, from 2; ``M`` is ``N - 1`` (``-and1`` is
``-2c``, "the first step after -1"). Steps run in number order, and as many
as ``T1_LAUNCH_MAX_STEPS`` allows (9 by default). A plain ``-2`` … ``-9``
is still an answer to the -1 command's questions.

"Failed" and "succeeded" follow the shell's ``||`` and ``&&``: a skipped
step leaves the status as it was, so ``-1 A -2b B -3c C`` runs C when A
succeeded or when B rescued it. Background steps are waited for before the
job ends, so the job lives as long as they do and their output is in its
log; the job's exit status is the last foreground step's.

The chain is run by this module (``python -m hypernix.system.launchchain
SPEC``) rather than glued into one shell line, so each step is given to
the chosen shell whole and fish's syntax works as well as bash's.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

__all__ = ["Step", "MODES", "max_steps", "parse_step_flags", "write_spec", "read_spec", "run", "main"]

#: Letter → mode, and the long form's word → mode.
MODES = {"a": "back", "b": "alt", "c": "and"}
_WORDS = {"back": "back", "alt": "alt", "and": "and"}

_SHORT = re.compile(r"^-(\d+)([abc])$")
_LONG = re.compile(r"^--?(back|alt|and)(\d+)(?:=(.*))?$", re.S)

DEFAULT_MAX = 9


class ChainError(ValueError):
    """A step flag that cannot be used; the message says why."""


@dataclass(frozen=True)
class Step:
    number: int          # 1 for -1, then 2, 3, …
    mode: str            # first | back | alt | and
    command: str

    @property
    def flag(self) -> str:
        if self.mode == "first":
            return "-1"
        return f"-{self.number}{ {v: k for k, v in MODES.items()}[self.mode] }"


def max_steps(env: dict[str, str] | None = None) -> int:
    """The highest step number allowed: ``T1_LAUNCH_MAX_STEPS`` (default 9)."""
    raw = (env if env is not None else os.environ).get("T1_LAUNCH_MAX_STEPS", "").strip()
    if not raw:
        return DEFAULT_MAX
    try:
        value = int(raw)
    except ValueError:
        raise ChainError(f"T1_LAUNCH_MAX_STEPS={raw!r} is not a number") from None
    if value < 2:
        raise ChainError("T1_LAUNCH_MAX_STEPS must be 2 or more (step 1 is -1 itself)")
    return value


def parse_step_flags(argv: list[str], *, limit: int | None = None) -> tuple[list[str], list[Step]]:
    """Take ``-Na/-Nb/-Nc`` and ``-backM/-altM/-andM`` out of *argv*.

    Returns the remaining arguments and the steps, in number order. Each
    flag takes the next argument as its command, whatever it looks like
    (a command can start with ``-``); ``--and1=CMD`` works too.
    """
    limit = max_steps() if limit is None else limit
    rest: list[str] = []
    steps: dict[int, Step] = {}
    i = 0
    while i < len(argv):
        token = argv[i]
        short, long = _SHORT.match(token), _LONG.match(token)
        if not (short or long):
            rest.append(token)
            i += 1
            continue
        if short:
            number, mode, inline = int(short.group(1)), MODES[short.group(2)], None
        else:
            assert long is not None
            number, mode, inline = int(long.group(2)) + 1, _WORDS[long.group(1)], long.group(3)
        if inline is None:
            if i + 1 >= len(argv):
                raise ChainError(f"{token} needs a command: {token} 'make test'")
            inline = argv[i + 1]
            i += 2
        else:
            i += 1
        if number < 2:
            raise ChainError(f"{token}: steps after -1 are numbered from 2 (-2c, or -and1)")
        if number > limit:
            raise ChainError(f"{token}: step {number} is past the limit of {limit}; "
                             "raise it with T1_LAUNCH_MAX_STEPS")
        if number in steps:
            raise ChainError(f"step {number} is given twice ({steps[number].flag} and {token}); "
                             "each number is one step")
        if not inline.strip():
            raise ChainError(f"{token} needs a command, not an empty one")
        steps[number] = Step(number, mode, inline)
    return rest, [steps[n] for n in sorted(steps)]


def write_spec(path: str | Path, shell: str, steps: list[Step]) -> Path:
    """Save the chain for the runner (and for ``--restart``), owner-only."""
    path = Path(path)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        json.dump({"shell": shell, "steps": [asdict(s) for s in steps]}, fh, indent=2)
    return path


def read_spec(path: str | Path) -> tuple[str, list[Step]]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return str(data["shell"]), [Step(int(s["number"]), str(s["mode"]), str(s["command"]))
                                for s in data["steps"]]


def _say(text: str) -> None:
    print(f"[launch-script {time.strftime('%H:%M:%S')}] {text}", flush=True)


def run(shell: str, steps: list[Step]) -> int:
    """Run the chain; return the last foreground step's exit status."""
    status = 0
    background: list[tuple[Step, subprocess.Popen]] = []
    for step in steps:
        if step.mode == "alt" and status == 0:
            _say(f"step {step.number} ({step.flag}) skipped: the step before it succeeded")
            continue
        if step.mode == "and" and status != 0:
            _say(f"step {step.number} ({step.flag}) skipped: the step before it failed ({status})")
            continue
        _say(f"step {step.number} ({step.flag}{', background' if step.mode == 'back' else ''}): "
             f"{step.command}")
        # Step 1 reads the job's input (the -2 … -9 answers); the others
        # read nothing, so a question they ask ends instead of waiting.
        stdin = None if step.mode == "first" else subprocess.DEVNULL
        try:
            proc = subprocess.Popen([shell, "-c", step.command], stdin=stdin)  # noqa: S603
        except OSError as exc:
            _say(f"step {step.number} could not start: {exc}")
            if step.mode != "back":
                status = 127
            continue
        if step.mode == "back":
            background.append((step, proc))
            continue
        status = proc.wait()
        _say(f"step {step.number} exited {status}")
    for step, proc in background:
        code = proc.wait()
        _say(f"background step {step.number} exited {code}")
    return status


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 1:
        print("usage: python -m hypernix.system.launchchain SPEC.json", file=sys.stderr)
        return 2
    shell, steps = read_spec(args[0])
    return run(shell, steps)


if __name__ == "__main__":
    raise SystemExit(main())
