"""t1api.rotation — what this server knows about a key follows it when it rotates.

``Keymaster.rotate`` issues a new ``key_id``. Everything T1 records
against a key is filed under that id, so without this a rotated key lost
its plan and model list, its forced limits, its place in its web account
and the usage its quota is counted from: rotating was a way out of every
restriction an operator had set. Billing bindings already followed
(:meth:`hypernix.t1api.billingkeys.BillingBindingStore.attach_to`).

HyperLink chats, files and memories are filed under an owner of their
own and are not moved here.
"""
from __future__ import annotations

import logging
from typing import Any

from .db import SQLBackend

logger = logging.getLogger(__name__)

__all__ = ["follow_rotations", "move_key_records"]

#: ``(table, column)`` that hold one row per key: the old row replaces any
#: the new id already has.
_ONE_PER_KEY = (("key_assignments", "key_id"), ("t1_conceal", "key_id"))
#: ``(table, column)`` that hold any number of rows per key.
_MANY_PER_KEY = (("usage_events", "key_id"), ("quota_resets", "key_id"), ("jobs", "created_by"))


def _statements(old: str, new: str) -> list[list[tuple[str, tuple[str, ...]]]]:
    groups = []
    for table, column in _ONE_PER_KEY:
        held = f"EXISTS (SELECT 1 FROM {table} WHERE {column} = ?)"  # nosec B608 - fixed names
        groups.append([
            (f"DELETE FROM {table} WHERE {column} = ? AND {held}", (new, old)),  # nosec B608 - fixed names
            (f"UPDATE {table} SET {column} = ? WHERE {column} = ?", (new, old)),  # nosec B608 - fixed names
        ])
    for table, column in _MANY_PER_KEY:
        groups.append([(f"UPDATE {table} SET {column} = ? WHERE {column} = ?", (new, old))])  # nosec B608 - fixed names
    groups.append([
        ("DELETE FROM forced_limits WHERE subject_type = 'key' AND subject_id = ? AND EXISTS "
         "(SELECT 1 FROM forced_limits WHERE subject_type = 'key' AND subject_id = ?)", (new, old)),
        ("UPDATE forced_limits SET subject_id = ? WHERE subject_type = 'key' AND subject_id = ?", (new, old)),
    ])
    return groups


def move_key_records(backend: SQLBackend, old: str, new: str, *, conceal: Any = None, accounts: Any = None) -> None:
    """File everything recorded against key id *old* under *new*."""
    for group in _statements(old, new):
        # Each table in its own transaction: one that cannot be moved must
        # not leave the key without the restrictions the others hold.
        try:
            with backend.connect() as conn:
                for sql, params in group:
                    conn.execute(sql, params)
        except Exception:  # noqa: BLE001 - the rotation has already happened
            logger.exception("t1api.rotation: could not move records of key %s", old[:8])
    if conceal is not None:
        conceal.forget_cached(old, new)
    if accounts is not None:
        accounts.replace_key(old, new)


def follow_rotations(keymaster: Any, backend: SQLBackend, *, conceal: Any = None, accounts: Any = None) -> None:
    """Run :func:`move_key_records` whenever *keymaster* rotates a key."""
    if hasattr(keymaster, "on_rotate"):
        keymaster.on_rotate(lambda old, new: move_key_records(backend, old, new, conceal=conceal, accounts=accounts))
