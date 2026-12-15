"""TUI quota reset: the controller side of the ``R`` keybind."""
from __future__ import annotations

from hypernix.t1sdk.errors import T1Error
from hypernix.t1sdk.models import KeyInfo
from hypernix.waiter.tui import HELP_LINES, DashboardController, _same_key


class Fake:
    credential = "T1_x"
    base_url = "http://t1"

    def __init__(self, keys=None, refuse=False):
        self.calls = []
        self._keys = keys if keys is not None else []
        self.refuse = refuse

    def list_models(self):
        return {"models": [{"model_id": "m1"}, {"model_id": "m2"}, {"display_name": "no id"}]}

    def model_availability(self, _):
        return {"available": True}

    def model_usage(self, _):
        return {}

    def usage_current(self):
        return {}

    def usage_cost(self, **_):
        class R:
            raw = {}
        return R()

    def billing_balance(self):
        return {}

    def list_servers(self):
        return {"servers": []}

    def list_modules(self):
        return {"modules": []}

    def list_events(self, **_):
        return {"events": []}

    def status(self):
        return {}

    def validate(self):
        return {"key_id": "aaaaaaaaaaaa…"}

    def list_keys(self):
        return self._keys

    def reset_model_usage(self, model_id, key_id=None):
        if self.refuse:
            raise T1Error("admin required")
        self.calls.append((model_id, key_id))
        return {}


def _keys():
    return [
        KeyInfo(key_id="aaaaaaaaaaaa…", key_type="admin", scopes=["admin"]),
        KeyInfo(key_id="bbbbbbbbbbbb…", key_type="user", scopes=["read"],
                assignment={"plan": "free"}),
        KeyInfo(key_id="cccccccccccc…", key_type="user", scopes=["read"], active=False),
    ]


def test_catalog_lists_only_models_with_ids():
    c = DashboardController(Fake())
    c.refresh()
    assert [m["model_id"] for m in c.catalog_models()] == ["m1", "m2"]


def test_targets_current_key_first_then_other_active_keys():
    c = DashboardController(Fake(_keys()))
    c.refresh()
    targets = c.reset_targets()
    assert targets[0] == {"label": "Reset current key", "key_id": None}
    assert [t["key_id"] for t in targets[1:]] == ["bbbbbbbbbbbb…"]  # not self, not inactive
    assert "free" in targets[1]["label"]


def test_reset_current_key_sends_no_key_id():
    fake = Fake()
    c = DashboardController(fake)
    c.refresh()
    assert "reset" in c.reset_quota("m1").lower()
    assert fake.calls == [("m1", None)]


def test_reset_other_key_sends_its_id():
    fake = Fake(_keys())
    c = DashboardController(fake)
    c.refresh()
    c.reset_quota("m2", "bbbbbbbbbbbb…")
    assert fake.calls == [("m2", "bbbbbbbbbbbb…")]


def test_refusal_is_reported_not_raised():
    c = DashboardController(Fake(refuse=True))
    c.refresh()
    assert "refused" in c.reset_quota("m1")


def test_same_key_handles_masked_and_full():
    assert _same_key("abcdef123456…", "abcdef123456XYZ")
    assert not _same_key("abcdef123456…", "zzzzzz123456…")
    assert not _same_key("", "abc")


def test_help_mentions_the_keybind():
    assert any(line.startswith("R ") for line in HELP_LINES)


class LimitsFake(Fake):
    def set_model_limits(self, model_id, **limits):
        if self.refuse:
            raise T1Error("admin required")
        self.calls.append((model_id, limits))
        return {"persisted_to": "/srv/models.json"}


def test_set_limits_sends_only_what_was_typed():
    fake = LimitsFake()
    c = DashboardController(fake)
    note = c.set_limits("m1", "200,000", "")
    assert fake.calls == [("m1", {"input_token_limit": 200000})]
    assert "saved to /srv/models.json" in note


def test_set_limits_refuses_non_numbers_and_reports_refusals():
    fake = LimitsFake()
    c = DashboardController(fake)
    assert "whole number" in c.set_limits("m1", "lots", "")
    assert fake.calls == []
    assert "unchanged" in c.set_limits("m1", "", " ")
    assert "refused" in DashboardController(LimitsFake(refuse=True)).set_limits("m1", "5", "5")


def test_help_mentions_the_limits_key():
    assert any(line.startswith("L ") for line in HELP_LINES)
