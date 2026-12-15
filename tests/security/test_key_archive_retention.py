"""Archived (revoked or rotated) key records are deleted after two weeks."""
from __future__ import annotations

import json
import os
import time

from hypernix.security.keymaster import ARCHIVE_MAX_AGE_DAYS, Keymaster, KeyType

DAY = 86400.0


def _km(tmp_path):
    return Keymaster(store_dir=tmp_path, auto_rotate=False)


def _age(tmp_path, key_id: str, days: float) -> None:
    """Make an archived record look *days* old, by its own timestamps."""
    path = tmp_path / "archive" / f"{key_id}.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    then = time.time() - days * DAY
    if data.get("revoked_at"):
        data["revoked_at"] = then
    if data.get("rotated_at"):
        data["rotated_at"] = then
    path.write_text(json.dumps(data), encoding="utf-8")
    os.utime(path, (then, then))


def test_default_retention_is_two_weeks():
    assert ARCHIVE_MAX_AGE_DAYS == 14


def test_old_revoked_records_go_new_ones_stay(tmp_path, monkeypatch):
    monkeypatch.delenv("HNX_KEY_ARCHIVE_DAYS", raising=False)
    km = _km(tmp_path)
    old = km.create(key_type=KeyType.USER)
    fresh = km.create(key_type=KeyType.USER)
    km.revoke(old.key_id)
    km.revoke(fresh.key_id)
    _age(tmp_path, old.key_id, 15)
    _age(tmp_path, fresh.key_id, 13)
    assert km.prune_archive() == [old.key_id]
    assert not (tmp_path / "archive" / f"{old.key_id}.json").exists()
    assert (tmp_path / "archive" / f"{fresh.key_id}.json").exists()


def test_rotated_records_are_pruned_too(tmp_path, monkeypatch):
    monkeypatch.delenv("HNX_KEY_ARCHIVE_DAYS", raising=False)
    km = _km(tmp_path)
    key = km.create(key_type=KeyType.USER)
    new = km.rotate(key.key_id)
    _age(tmp_path, key.key_id, 20)
    assert km.prune_archive() == [key.key_id]
    assert km.get(new.key_id) is not None  # the live key is untouched


def test_startup_prunes(tmp_path, monkeypatch):
    monkeypatch.delenv("HNX_KEY_ARCHIVE_DAYS", raising=False)
    km = _km(tmp_path)
    key = km.create(key_type=KeyType.USER)
    km.revoke(key.key_id)
    _age(tmp_path, key.key_id, 30)
    _km(tmp_path)
    assert not (tmp_path / "archive" / f"{key.key_id}.json").exists()


def test_zero_days_keeps_everything(tmp_path, monkeypatch):
    monkeypatch.setenv("HNX_KEY_ARCHIVE_DAYS", "0")
    km = _km(tmp_path)
    key = km.create(key_type=KeyType.USER)
    km.revoke(key.key_id)
    _age(tmp_path, key.key_id, 400)
    assert km.prune_archive() == []
    assert (tmp_path / "archive" / f"{key.key_id}.json").exists()


def test_other_files_in_the_archive_are_left_alone(tmp_path, monkeypatch):
    monkeypatch.delenv("HNX_KEY_ARCHIVE_DAYS", raising=False)
    km = _km(tmp_path)
    stray = tmp_path / "archive" / "notes.txt"
    stray.write_text("keep me", encoding="utf-8")
    weird = tmp_path / "archive" / "not a key.json"
    weird.write_text("{}", encoding="utf-8")
    old = time.time() - 100 * DAY
    os.utime(stray, (old, old))
    os.utime(weird, (old, old))
    km.prune_archive()
    assert stray.exists() and weird.exists()


def test_an_unrevoked_key_is_never_deleted(tmp_path, monkeypatch):
    monkeypatch.delenv("HNX_KEY_ARCHIVE_DAYS", raising=False)
    km = _km(tmp_path)
    key = km.create(key_type=KeyType.USER)
    km.revoke(key.key_id)
    km.set_revoked(key.key_id, False)
    assert km.get(key.key_id) is not None
    assert km.prune_archive(max_age_days=0.000001, now=time.time() + DAY) == []
