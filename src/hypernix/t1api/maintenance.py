"""Maintenance and diagnostics behind ``/maintenance/*`` and ``/util/*``.

Three small pieces, kept free of FastAPI so they can be tested alone:

* :class:`LogRing` -- a logging handler that keeps the last few hundred
  records in memory, for ``GET /util/debug/log``. Reading the server's
  own log from a phone is what makes "why did that fail" answerable away
  from the PC, and a ring never grows, so leaving it on costs nothing.
* :class:`ConnectionTracker` -- a pure ASGI middleware that counts
  in-flight and recent requests per client address, for
  ``GET /util/get-connections``.
* :class:`MaintenanceScheduler` -- one timer per kind (``reboot``,
  ``update``) that fires once, can be cancelled before it does, and says
  how long is left. Behind ``/maintenance/reboot-timer`` and
  ``/maintenance/update-timer``.

"Reboot" restarts the T1 server *process*, not the machine. Rebooting a
computer needs root and takes the user's desktop down with it; a phone
button should not be able to do that. Restarting the process is what an
operator wants after an update or a config change, and it is what
:func:`restart_process` does: ``os.execv`` the same interpreter with the
same arguments, so the server comes back on the same port.

A timer, rather than "now", because an action that takes the server away
mid-conversation should give everyone talking to it a moment's warning
and give whoever scheduled it a chance to change their mind.
"""
from __future__ import annotations

import logging
import os
import subprocess  # nosec B404 - runs pip with fixed arguments only
import sys
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

logger = logging.getLogger(__name__)

#: Shortest delay a timer accepts. Enough for a phone that just tapped
#: "reboot" to see the countdown and tap cancel.
MIN_DELAY_SECONDS = 10
#: Longest: a day. Anything further out is a cron job, not a timer.
MAX_DELAY_SECONDS = 24 * 60 * 60

KINDS = ("reboot", "update")


# ---------------------------------------------------------------------------
# The debug log
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LogEntry:
    seq: int
    time: float
    level: str
    logger: str
    message: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "seq": self.seq,
            "time": self.time,
            "level": self.level,
            "logger": self.logger,
            "message": self.message,
        }


class LogRing(logging.Handler):
    """The last ``capacity`` log records, newest last.

    Messages are formatted once, when logged, and cut to 2,000
    characters: a traceback is useful, a megabyte of request body is not.
    The server already redacts credentials before logging them; this
    keeps exactly what the log file would have.
    """

    MAX_MESSAGE = 2000

    def __init__(self, capacity: int = 500, level: int = logging.DEBUG) -> None:
        super().__init__(level)
        self._entries: deque[LogEntry] = deque(maxlen=capacity)
        self._seq = 0
        self._ring_lock = threading.Lock()
        self.setFormatter(logging.Formatter("%(message)s"))

    @property
    def capacity(self) -> int:
        return self._entries.maxlen or 0

    def emit(self, record: logging.LogRecord) -> None:
        try:
            message = self.format(record)
        except Exception:  # a bad %-format must not take logging down
            message = str(record.msg)
        if len(message) > self.MAX_MESSAGE:
            message = message[: self.MAX_MESSAGE] + " [cut]"
        with self._ring_lock:
            self._seq += 1
            self._entries.append(
                LogEntry(self._seq, record.created, record.levelname, record.name, message)
            )

    def entries(
        self, *, limit: int = 100, level: str | None = None, after: int = 0
    ) -> list[LogEntry]:
        """Newest ``limit`` entries at or above ``level``, after ``after``."""
        floor = logging.getLevelName(level.upper()) if level else logging.NOTSET
        if not isinstance(floor, int):
            raise ValueError(f"unknown log level: {level!r}")
        with self._ring_lock:
            items = list(self._entries)
        chosen = [
            e for e in items
            if e.seq > after and logging.getLevelName(e.level) >= floor
        ]
        return chosen[-limit:] if limit > 0 else []


_RING: LogRing | None = None
_RING_LOCK = threading.Lock()
#: Where the ring listens. "hypernix" is every module in the package;
#: the uvicorn loggers carry startup, bind and access errors.
_RING_LOGGERS = ("hypernix", "uvicorn", "uvicorn.error")


def log_ring() -> LogRing:
    """The process's one ring, attached on first use.

    One per process rather than per app: tests build many apps, and a
    handler per app would duplicate every record into each of them.
    """
    global _RING
    with _RING_LOCK:
        if _RING is None:
            ring = LogRing()
            # Levels are left alone: the ring keeps what the server already
            # logs (T1_LOG_LEVEL decides), so turning it on changes nothing
            # about what reaches the console.
            for name in _RING_LOGGERS:
                logging.getLogger(name).addHandler(ring)
            _RING = ring
        return _RING


# ---------------------------------------------------------------------------
# Connections
# ---------------------------------------------------------------------------


@dataclass
class ClientActivity:
    address: str
    first_seen: float
    last_seen: float
    requests: int = 0
    in_flight: int = 0
    last_path: str = ""
    user_agent: str = ""

    def to_dict(self, now: float) -> dict[str, Any]:
        return {
            "address": self.address,
            "first_seen": self.first_seen,
            "last_seen": self.last_seen,
            "idle_seconds": round(max(0.0, now - self.last_seen), 2),
            "requests": self.requests,
            "in_flight": self.in_flight,
            "last_path": self.last_path,
            "user_agent": self.user_agent,
        }


class ConnectionTracker:
    """Who has talked to this server recently, by client address.

    Keeps at most ``max_clients`` addresses and forgets any idle for
    ``window_seconds``. Paths only, never query strings: a query can
    carry a token.
    """

    def __init__(self, *, window_seconds: float = 15 * 60, max_clients: int = 256) -> None:
        self.window_seconds = window_seconds
        self.max_clients = max_clients
        self._clients: dict[str, ClientActivity] = {}
        self._lock = threading.Lock()

    def begin(self, address: str, path: str, user_agent: str = "") -> None:
        now = time.time()
        with self._lock:
            entry = self._clients.get(address)
            if entry is None:
                self._prune(now)
                entry = ClientActivity(address=address, first_seen=now, last_seen=now)
                self._clients[address] = entry
            entry.requests += 1
            entry.in_flight += 1
            entry.last_seen = now
            entry.last_path = path[:200]
            if user_agent:
                entry.user_agent = user_agent[:200]

    def end(self, address: str) -> None:
        with self._lock:
            entry = self._clients.get(address)
            if entry is not None:
                entry.in_flight = max(0, entry.in_flight - 1)
                entry.last_seen = time.time()

    def snapshot(self) -> list[dict[str, Any]]:
        now = time.time()
        with self._lock:
            self._prune(now)
            items = list(self._clients.values())
        items.sort(key=lambda e: e.last_seen, reverse=True)
        return [e.to_dict(now) for e in items]

    def _prune(self, now: float) -> None:
        stale = [
            a for a, e in self._clients.items()
            if e.in_flight == 0 and now - e.last_seen > self.window_seconds
        ]
        for address in stale:
            del self._clients[address]
        if len(self._clients) >= self.max_clients:
            idle = sorted(
                (e for e in self._clients.values() if e.in_flight == 0),
                key=lambda e: e.last_seen,
            )
            for entry in idle[: len(self._clients) - self.max_clients + 1]:
                del self._clients[entry.address]


class ConnectionTrackerMiddleware:
    """Pure ASGI, so it sees streaming responses end when they really do."""

    def __init__(self, app: Any, tracker: ConnectionTracker) -> None:
        self.app = app
        self.tracker = tracker

    async def __call__(self, scope: dict, receive: Any, send: Any) -> None:
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return
        client = scope.get("client") or ("unknown", 0)
        address = str(client[0])
        agent = ""
        for key, value in scope.get("headers") or ():
            if key == b"user-agent":
                agent = value.decode("latin-1", "replace")
                break
        self.tracker.begin(address, str(scope.get("path", "")), agent)
        try:
            await self.app(scope, receive, send)
        finally:
            self.tracker.end(address)


# ---------------------------------------------------------------------------
# Timers
# ---------------------------------------------------------------------------


@dataclass
class ScheduledAction:
    kind: str
    due_at: float
    scheduled_at: float
    scheduled_by: str
    reason: str = ""
    timer: threading.Timer | None = field(default=None, repr=False)

    def to_dict(self, now: float | None = None) -> dict[str, Any]:
        now = time.time() if now is None else now
        return {
            "kind": self.kind,
            "due_at": self.due_at,
            "scheduled_at": self.scheduled_at,
            "seconds_left": round(max(0.0, self.due_at - now), 1),
            "scheduled_by": self.scheduled_by,
            "reason": self.reason,
        }


class MaintenanceError(Exception):
    """A timer request that cannot be honoured, with a reason to show."""


class MaintenanceScheduler:
    """One pending timer per kind. Scheduling again replaces it."""

    def __init__(
        self,
        *,
        restart: Callable[[], None] | None = None,
        update: Callable[[], None] | None = None,
        before_restart: Callable[[], None] | None = None,
    ) -> None:
        # exec replaces the process without running the app's shutdown, so
        # what shutdown would stop (the model server) is stopped here.
        self._restart = restart or (lambda: restart_process(before_restart))
        self._update = update or (lambda: update_and_restart(before_restart))
        self._pending: dict[str, ScheduledAction] = {}
        self._lock = threading.Lock()
        self.last_result: dict[str, str] = {}

    def get(self, kind: str) -> ScheduledAction | None:
        self._check_kind(kind)
        with self._lock:
            return self._pending.get(kind)

    def pending(self) -> list[ScheduledAction]:
        with self._lock:
            return sorted(self._pending.values(), key=lambda a: a.due_at)

    def schedule(
        self, kind: str, delay_seconds: float, *, by: str, reason: str = ""
    ) -> ScheduledAction:
        self._check_kind(kind)
        if not MIN_DELAY_SECONDS <= delay_seconds <= MAX_DELAY_SECONDS:
            raise MaintenanceError(
                f"delay_seconds must be between {MIN_DELAY_SECONDS} and "
                f"{MAX_DELAY_SECONDS}."
            )
        if kind == "update":
            refusal = update_refusal()
            if refusal:
                raise MaintenanceError(refusal)
        now = time.time()
        action = ScheduledAction(
            kind=kind, due_at=now + delay_seconds, scheduled_at=now,
            scheduled_by=by, reason=reason[:200],
        )
        timer = threading.Timer(delay_seconds, self._fire, args=(action,))
        timer.daemon = True
        action.timer = timer
        with self._lock:
            previous = self._pending.pop(kind, None)
            if previous is not None and previous.timer is not None:
                previous.timer.cancel()
            self._pending[kind] = action
        timer.start()
        logger.warning(
            "maintenance: %s scheduled in %.0fs by %s%s",
            kind, delay_seconds, by, f" ({reason})" if reason else "",
        )
        return action

    def cancel(self, kind: str, *, by: str) -> ScheduledAction | None:
        self._check_kind(kind)
        with self._lock:
            action = self._pending.pop(kind, None)
        if action is not None and action.timer is not None:
            action.timer.cancel()
            logger.warning("maintenance: %s cancelled by %s", kind, by)
        return action

    def cancel_all(self) -> None:
        """For shutdown and tests: nothing fires after this."""
        with self._lock:
            actions = list(self._pending.values())
            self._pending.clear()
        for action in actions:
            if action.timer is not None:
                action.timer.cancel()

    def _fire(self, action: ScheduledAction) -> None:
        with self._lock:
            if self._pending.get(action.kind) is not action:
                return  # replaced or cancelled after the timer started
            del self._pending[action.kind]
        logger.warning("maintenance: running %s", action.kind)
        try:
            (self._restart if action.kind == "reboot" else self._update)()
            self.last_result[action.kind] = "ok"
        except Exception as exc:
            self.last_result[action.kind] = f"failed: {exc}"
            logger.exception("maintenance: %s failed", action.kind)

    @staticmethod
    def _check_kind(kind: str) -> None:
        if kind not in KINDS:
            raise ValueError(f"unknown maintenance kind: {kind!r}")


def restart_process(before: Callable[[], None] | None = None) -> None:
    """Replace this process with a fresh copy of itself.

    Same interpreter, same arguments, same environment, so uvicorn binds
    the same address again. Logging is flushed first, because ``execv``
    does not run ``atexit`` handlers. ``sys.orig_argv`` rather than
    ``sys.argv``, so a server started with ``python -m ...`` comes back
    the same way instead of as a bare script path.
    """
    if before is not None:
        before()
    logging.shutdown()
    argv = [sys.executable, *sys.orig_argv[1:]]
    # The arguments are this process's own command line, not request data.
    # nosemgrep: python.lang.security.audit.dangerous-os-exec-tainted-env-args.dangerous-os-exec-tainted-env-args
    os.execv(sys.executable, argv)  # nosec B606 - own argv


def update_refusal() -> str:
    """Why this install cannot update itself, or "" when it can."""
    try:
        from .upgrade import describe
    except Exception:  # pragma: no cover - upgrade is part of the package
        return ""
    try:
        installation = describe()
    except Exception as exc:
        return f"Could not tell how HyperNix is installed: {exc}"
    if getattr(installation, "editable", False):
        return (
            "This is an editable (development) install. Update it with git "
            "on the PC; a timer will not pip-install over a checkout."
        )
    return ""


def update_and_restart(before: Callable[[], None] | None = None) -> None:
    """``pip install -U hypernix`` into this interpreter, then restart.

    Restarts only when pip succeeded: a failed update leaves the running
    server as it was, which is better than restarting into a half
    installed package.
    """
    from .upgrade import PACKAGE

    result = subprocess.run(  # nosec B603 - fixed arguments, own interpreter
        [sys.executable, "-m", "pip", "install", "--upgrade", PACKAGE],
        capture_output=True, text=True, timeout=30 * 60, check=False,
    )
    if result.returncode != 0:
        tail = (result.stderr or result.stdout or "").strip().splitlines()[-5:]
        raise RuntimeError("pip failed: " + " | ".join(tail))
    restart_process(before)
