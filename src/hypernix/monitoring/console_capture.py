"""Read a run that writes no log, from the Linux virtual console it prints to.

A training script started on a text console (``tty0``–``tty3``: Ctrl+Alt+F1…F3,
or the console a headless box boots to) often logs nothing to a file: its
output is on the screen and nowhere else. Linux keeps every virtual console's
screen in ``/dev/vcsN`` (one byte per cell), ``/dev/vcsuN`` (UTF-32 per cell)
and ``/dev/vcsaN`` (a 4-byte header of rows, columns and cursor, then cells
with attributes). ``N = 0`` is the console in the foreground, the one
``/dev/tty0`` writes to; those device files are ``/dev/vcs``, ``/dev/vcsu``
and ``/dev/vcsa``.

:class:`ConsoleMirror` reads the screen on every poll and appends the lines
that scrolled onto it since the last poll to a private file under
``~/.hypernix/tvtop-max/``, so tvtop-max follows that file like any training
log: loss and step parsing, warnings, log age. The line the cursor is on may
still be being written (a progress bar redrawn with ``\\r``), so it is held
back as :attr:`ConsoleMirror.pending` until it moves up.

Reading ``/dev/vcs*`` needs root or the ``tty`` group on most distributions;
:func:`permission_hint` says how to get it.
"""
from __future__ import annotations

import os
import re
import stat
import struct
from collections.abc import Callable
from pathlib import Path

__all__ = ["CONSOLES", "console_of", "screen_size", "read_screen", "new_lines", "ConsoleMirror", "permission_hint",
           "mirror_dir"]

#: The consoles tvtop-max looks at by itself. ``--tty N`` reads any other.
CONSOLES = (0, 1, 2, 3)

_TTY = re.compile(r"^/dev/tty(\d+)$")


def _device(kind: str, n: int) -> list[str]:
    """``/dev/vcsN`` and friends; console 0 (the foreground one) is ``/dev/vcs``."""
    return [f"/dev/{kind}", f"/dev/{kind}0"] if n == 0 else [f"/dev/{kind}{n}"]


def console_of(pid: int, consoles: tuple[int, ...] = CONSOLES) -> int | None:
    """The virtual console *pid* prints to (its stdout, stderr or stdin is ``/dev/ttyN``), or None."""
    for fd in (1, 2, 0):
        try:
            target = os.readlink(f"/proc/{pid}/fd/{fd}")
        except OSError:
            continue
        match = _TTY.match(target)
        if match and int(match.group(1)) in consoles:
            return int(match.group(1))
    try:
        import psutil

        terminal = psutil.Process(pid).terminal() or ""
    except Exception:  # noqa: BLE001 - psutil missing, denied, or gone
        return None
    match = _TTY.match(terminal)
    return int(match.group(1)) if match and int(match.group(1)) in consoles else None


def _read(paths: list[str]) -> bytes:
    error: OSError | None = None
    for path in paths:
        try:
            with open(path, "rb") as fh:
                return fh.read()
        except FileNotFoundError as exc:
            error = exc
        except PermissionError:
            raise
    raise error or FileNotFoundError(paths[0])


def screen_size(n: int) -> tuple[int, int]:
    """``(rows, columns)`` of console *n*, from ``/dev/vcsaN``'s header, else the tty's window size."""
    try:
        rows, cols = _read(_device("vcsa", n))[:2]
        if rows and cols:
            return rows, cols
    except OSError:
        pass
    import fcntl
    import termios

    fd = os.open(f"/dev/tty{n}", os.O_RDONLY | os.O_NOCTTY)
    try:
        rows, cols = struct.unpack("hhhh", fcntl.ioctl(fd, termios.TIOCGWINSZ, b"\0" * 8))[:2]
    finally:
        os.close(fd)
    return rows, cols


def read_screen(n: int) -> list[str]:
    """Console *n*'s screen, top to bottom, trailing spaces and blank bottom rows removed.

    Raises PermissionError when the device cannot be read (see :func:`permission_hint`)."""
    rows, cols = screen_size(n)
    try:
        cells = _read(_device("vcsu", n))          # UTF-32 per cell (Linux 4.19+)
        text = cells.decode("utf-32-le", errors="replace")
    except FileNotFoundError:
        cells = _read(_device("vcs", n))           # a byte per cell: the console's 8-bit charset
        text = cells.decode("latin-1")
    lines = [text[r * cols:(r + 1) * cols].rstrip() for r in range(min(rows, len(text) // max(1, cols)))]
    while lines and not lines[-1]:
        lines.pop()
    return lines


def new_lines(before: list[str], after: list[str]) -> list[str]:
    """The lines of *after* not already in *before*, when *after* is *before* scrolled up and added to.

    The longest tail of *before* that *after* starts with is the overlap; with
    none (the screen was cleared, or more than a screen scrolled by between
    polls) all of *after* is new."""
    if not before:
        return list(after)
    for k in range(min(len(before), len(after)), 0, -1):
        if before[-k:] == after[:k]:
            return list(after[k:])
    return list(after)


def mirror_dir() -> Path:
    return Path(os.path.expanduser("~")) / ".hypernix" / "tvtop-max"


def permission_hint(n: int) -> str:
    device = "/dev/vcs" if n == 0 else f"/dev/vcs{n}"
    return (f"cannot read tty{n}'s screen ({device} needs root or the tty group): run "
            f"`sudo usermod -aG tty $USER` and log in again, or run tvtop-max with sudo")


class ConsoleMirror:
    """Console *n*'s output, appended to a private file as it scrolls by."""

    def __init__(self, n: int, path: str | Path | None = None,
                 reader: Callable[[int], list[str]] = read_screen) -> None:
        self.n = n
        self.reader = reader
        if path is None:
            folder = mirror_dir()
            folder.mkdir(parents=True, exist_ok=True)
            os.chmod(folder, stat.S_IRWXU)     # owner only: the mirror holds what the console showed
            path = folder / f"tty{n}.log"
        self.path = Path(path)
        fd = os.open(self.path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        os.close(fd)
        self.settled: list[str] = []
        self.pending = ""
        self.lines_written = 0

    def poll(self) -> int:
        """Read the screen once; append the lines that settled since the last poll. Returns how many."""
        screen = self.reader(self.n)
        settled, self.pending = (screen[:-1], screen[-1]) if screen else ([], "")
        fresh = new_lines(self.settled, settled)
        self.settled = settled
        if fresh:
            with open(self.path, "a", encoding="utf-8") as fh:
                fh.write("\n".join(fresh) + "\n")
            self.lines_written += len(fresh)
        return len(fresh)
