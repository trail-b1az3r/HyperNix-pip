"""Make the T1 server's own log lines reach its log.

uvicorn configures logging for its own loggers only. Every ``hypernix.*``
logger was left with no handler, and Python's last-resort handler prints
WARNING and above, so a server that loaded its registry, registered a
model, reloaded a file or refused a request at INFO wrote nothing at all.
Whether anything appeared depended on whether something happened to go
wrong: the "doesn't always log anything" people saw.

:func:`configure` gives the ``hypernix`` logger one stderr handler (the
stream ``hypernix-t1 start`` sends to ``server.log``, and systemd to the
journal or the same file), at ``T1_LOG_LEVEL`` (default ``INFO``). It
does nothing when the process already routes ``hypernix`` records
somewhere -- an embedding application's own logging config wins -- and
adding it twice is a no-op, since tests build many apps per process.
"""
from __future__ import annotations

import logging
import os
import sys

_MARK = "_hypernix_t1_server_log"
DEFAULT_LEVEL = "INFO"
FORMAT = "%(asctime)s %(levelname)-7s %(name)s: %(message)s"


def _level(raw: str | None) -> int:
    name = (raw or DEFAULT_LEVEL).strip().upper()
    if name.isdigit():
        return int(name)
    value = logging.getLevelName(name)
    return value if isinstance(value, int) else logging.INFO


def _already_routed(logger: logging.Logger) -> bool:
    """True if records from *logger* already reach a real handler."""
    current: logging.Logger | None = logger
    while current is not None:
        # The in-memory ring prints nothing, so it does not count.
        if any(not isinstance(h, logging.NullHandler) and type(h).__name__ != "LogRing"
               for h in current.handlers):
            return True
        if not current.propagate:
            return False
        current = current.parent  # type: ignore[assignment]
    return False


def configure(
    level: str | None = None, *, stream=None, logger_name: str = "hypernix",
) -> logging.Handler | None:
    """Attach the server's handler to ``hypernix``. Returns it, or None
    when one is already there or something else already handles it."""
    logger = logging.getLogger(logger_name)
    for handler in logger.handlers:
        if getattr(handler, _MARK, False):
            handler.setLevel(_level(level or os.environ.get("T1_LOG_LEVEL")))
            return None
    wanted = _level(level or os.environ.get("T1_LOG_LEVEL"))
    if _already_routed(logger):
        if logger.level == logging.NOTSET or logger.level > wanted:
            logger.setLevel(wanted)
        return None
    handler = logging.StreamHandler(stream if stream is not None else sys.stderr)
    handler.setFormatter(logging.Formatter(FORMAT))
    handler.setLevel(wanted)
    setattr(handler, _MARK, True)
    logger.addHandler(handler)
    if logger.level == logging.NOTSET or logger.level > wanted:
        logger.setLevel(wanted)
    return handler


__all__ = ["configure", "DEFAULT_LEVEL", "FORMAT"]
