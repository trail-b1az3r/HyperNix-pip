"""hyperlink.inbox — notifications a HyperLink client can actually receive.

:mod:`hyperlink.notify` queues pushes for Apple's servers, which only
works on a machine with an Apple team key and an operator-supplied
transport. Without one, nothing was ever delivered -- and nothing was
ever queued either: no code path enqueued an event. A finished chat, a
new release, a model that had been downloading for forty minutes: all
of it happened silently.

The inbox is the part that works everywhere. Every event is written to
a per-owner feed in the server's own database; a client asks for what
is newer than the last thing it saw (``GET /hyperlink/notifications``)
and shows it -- the HyperLink web app as a badge, a toast and, when the
tab is in the background and the person allowed it, a browser
notification. Devices that registered an APNs token still get the push
queued, as before.

Two kinds of events come from here today:

* ``chat.reply`` -- a chat turn finished. Its title is the chat's title,
  its body the start of the reply.
* ``update.available`` -- a newer HyperNix release is on PyPI. Posted
  once per version, to everyone (owner ``*``), by :class:`UpdateWatcher`,
  which honours the same opt-outs as every other version check
  (``HYPERNIX_NO_VERSION_CHECK``, ``HYPERNIX_OFFLINE``).
"""
from __future__ import annotations

import json
import logging
import threading
import time
from dataclasses import dataclass, field
from typing import Any

from ..t1api.db import SQLiteBackend

logger = logging.getLogger(__name__)

__all__ = ["BROADCAST", "Inbox", "InboxItem", "UpdateWatcher", "notify", "chat_reply"]

#: The owner of an item every owner sees (a release, say).
BROADCAST = "*"

#: Items older than this are deleted when new ones are posted.
KEEP_SECONDS = 30 * 24 * 3600
#: Characters of a reply put in a notification's body.
BODY_CHARS = 180

_SCHEMA = """
CREATE TABLE IF NOT EXISTS hyperlink_inbox (
    seq INTEGER PRIMARY KEY AUTOINCREMENT,
    owner TEXT NOT NULL,
    event TEXT NOT NULL,
    title TEXT NOT NULL,
    body TEXT NOT NULL DEFAULT '',
    data TEXT NOT NULL DEFAULT '{}',
    dedupe_key TEXT NOT NULL DEFAULT '',
    created_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_hyperlink_inbox_owner ON hyperlink_inbox (owner, seq);
CREATE INDEX IF NOT EXISTS idx_hyperlink_inbox_dedupe ON hyperlink_inbox (owner, dedupe_key);
CREATE TABLE IF NOT EXISTS hyperlink_inbox_read (
    owner TEXT PRIMARY KEY,
    read_seq INTEGER NOT NULL DEFAULT 0
);
"""


@dataclass
class InboxItem:
    seq: int
    event: str
    title: str
    body: str = ""
    data: dict[str, Any] = field(default_factory=dict)
    created_at: float = 0.0
    read: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {"seq": self.seq, "event": self.event, "title": self.title, "body": self.body,
                "data": self.data, "created_at": self.created_at, "read": self.read}


class Inbox:
    """A feed per owner, plus broadcasts, with a read marker per owner."""

    def __init__(self, backend: SQLiteBackend | None = None) -> None:
        self.backend = backend or SQLiteBackend()
        self._lock = threading.Lock()
        self.backend.executescript(_SCHEMA)

    def post(self, *, owner: str, event: str, title: str, body: str = "",
             data: dict[str, Any] | None = None, dedupe_key: str = "",
             now: float | None = None) -> bool:
        """Add an item. With *dedupe_key*, an owner gets it once. Returns
        False when it was a duplicate."""
        moment = time.time() if now is None else now
        with self._lock, self.backend.connect() as conn:
            if dedupe_key:
                row = conn.execute(
                    "SELECT seq FROM hyperlink_inbox WHERE owner = ? AND dedupe_key = ?",
                    (owner, dedupe_key),
                ).fetchone()
                if row is not None:
                    return False
            conn.execute(
                """INSERT INTO hyperlink_inbox (owner, event, title, body, data, dedupe_key, created_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?)""",
                (owner, event, title[:300], body[:2000], json.dumps(data or {}), dedupe_key, moment),
            )
            conn.execute("DELETE FROM hyperlink_inbox WHERE created_at < ?", (moment - KEEP_SECONDS,))
        return True

    def _read_seq(self, conn: Any, owner: str) -> int:
        row = conn.execute("SELECT read_seq FROM hyperlink_inbox_read WHERE owner = ?", (owner,)).fetchone()
        return int(row["read_seq"]) if row is not None else 0

    def list(self, owner: str, *, after: int = 0, limit: int = 50) -> tuple[list[InboxItem], int, int]:
        """``(items newest first, unread count, newest seq)`` for *owner*."""
        with self.backend.connect() as conn:
            read_seq = self._read_seq(conn, owner)
            rows = conn.execute(
                """SELECT * FROM hyperlink_inbox WHERE owner IN (?, ?) AND seq > ?
                   ORDER BY seq DESC LIMIT ?""",
                (owner, BROADCAST, max(0, int(after)), max(1, min(200, int(limit)))),
            ).fetchall()
            unread = conn.execute(
                "SELECT COUNT(*) AS n FROM hyperlink_inbox WHERE owner IN (?, ?) AND seq > ?",
                (owner, BROADCAST, read_seq),
            ).fetchone()
            newest = conn.execute(
                "SELECT MAX(seq) AS s FROM hyperlink_inbox WHERE owner IN (?, ?)",
                (owner, BROADCAST),
            ).fetchone()
        items = []
        for r in rows:
            try:
                data = json.loads(r["data"] or "{}")
            except ValueError:
                data = {}
            items.append(InboxItem(seq=int(r["seq"]), event=r["event"], title=r["title"], body=r["body"],
                                   data=data if isinstance(data, dict) else {},
                                   created_at=float(r["created_at"]), read=int(r["seq"]) <= read_seq))
        return items, int(unread["n"] if unread else 0), int((newest["s"] if newest else 0) or 0)

    def mark_read(self, owner: str, upto: int | None = None) -> int:
        """Mark everything up to *upto* (default: all) read. Returns the marker."""
        with self._lock, self.backend.connect() as conn:
            if upto is None:
                row = conn.execute(
                    "SELECT MAX(seq) AS s FROM hyperlink_inbox WHERE owner IN (?, ?)", (owner, BROADCAST),
                ).fetchone()
                upto = int((row["s"] if row else 0) or 0)
            current = self._read_seq(conn, owner)
            marker = max(current, int(upto))
            conn.execute("DELETE FROM hyperlink_inbox_read WHERE owner = ?", (owner,))
            conn.execute("INSERT INTO hyperlink_inbox_read (owner, read_seq) VALUES (?, ?)", (owner, marker))
        return marker


def notify(state: Any, *, owner: str, event: str, title: str, body: str = "",
           data: dict[str, Any] | None = None, dedupe_key: str = "", collapse_id: str = "") -> None:
    """Post to the inbox, and queue a push for devices that registered one.

    *state* is ``app.state``. Never raises: a notification is never worth
    failing the thing it is about.
    """
    try:
        inbox = getattr(state, "t1_inbox", None)
        if inbox is not None:
            inbox.post(owner=owner, event=event, title=title, body=body, data=data, dedupe_key=dedupe_key)
        store = getattr(state, "t1_notification_store", None)
        if store is not None and owner != BROADCAST:
            from .notify import build_apns_payload

            payload = build_apns_payload(title=title, body=body, event=event, data=data,
                                         thread_id=str((data or {}).get("session_id", "")))
            store.enqueue(owner=owner, event=event, payload=payload, collapse_id=collapse_id)
    except Exception:  # noqa: BLE001
        logger.warning("hyperlink.inbox: could not record a %s notification", event, exc_info=True)


def chat_reply(state: Any, *, owner: str, session_id: str, session_title: str, message_id: str,
               content: str, model_id: str = "", error: str = "") -> None:
    """A chat turn finished (or failed): tell whoever is not looking at it."""
    from .notify import EventKind

    text = " ".join((content or "").split())
    if error and not text:
        body = f"The reply stopped: {error}"
    else:
        body = text[:BODY_CHARS] + ("…" if len(text) > BODY_CHARS else "")
    notify(state, owner=owner, event=EventKind.CHAT_REPLY,
           title=session_title or "New chat", body=body or "(empty reply)",
           data={"session_id": session_id, "message_id": message_id, "model_id": model_id},
           collapse_id=f"chat:{session_id}")


class UpdateWatcher:
    """Posts ``update.available`` once per new HyperNix release.

    Checks at start and then every ``interval`` seconds, through
    :func:`hypernix.system.release.current_release` (cached, short
    timeout, opt-outs honoured). A daemon thread; :meth:`stop` ends it.
    """

    def __init__(self, inbox: Inbox, *, interval: float = 6 * 3600, checker: Any = None) -> None:
        self.inbox = inbox
        self.interval = interval
        self._checker = checker
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def check(self) -> bool:
        """One check. True when a notification was posted."""
        from .notify import EventKind

        if self._checker is not None:
            info = self._checker()
        else:
            from ..system.release import current_release

            info = current_release()
        if getattr(info, "status", "") != "outdated" or not getattr(info, "latest", None):
            return False
        latest, installed = str(info.latest), str(info.installed)
        return self.inbox.post(
            owner=BROADCAST, event=EventKind.UPDATE_AVAILABLE,
            title=f"HyperNix {latest} is out",
            body=f"This server runs {installed}. Settings → Upgrade shows the command for this machine.",
            data={"latest": latest, "installed": installed},
            dedupe_key=f"update:{latest}",
        )

    def _run(self) -> None:
        while True:
            try:
                self.check()
            except Exception:  # noqa: BLE001 - a version check never takes the server down
                logger.debug("hyperlink.inbox: update check failed", exc_info=True)
            if self._stop.wait(self.interval):
                return

    def start(self) -> None:
        if self._thread is None:
            self._thread = threading.Thread(target=self._run, name="hyperlink-update-watch", daemon=True)
            self._thread.start()

    def stop(self) -> None:
        self._stop.set()
