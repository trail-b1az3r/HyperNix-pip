"""t1api.usage — Beta 1 "basic usage tracking".

``hypernix.gatekeeper.Gatekeeper`` already tracks per-key request/token
counts and enforces sliding-window quotas — the T1 API integrates with it
rather than re-implementing key-level accounting (see
``t1api.auth.T1AuthService``). What Gatekeeper does *not* do is slice usage
by model, which the spec requires ("Support usage accounting by model").
:class:`UsageMeter` adds that slice on top of :class:`t1api.storage.UsageStore`
and cross-checks against :class:`t1api.registry.ModelRegistry` limits.

Scope note: this module reports usage and tells the caller whether a
model's absolute token cap has been reached (``MODEL_QUOTA_EXHAUSTED``
semantics from the spec). It deliberately does NOT implement the
quota-cascade / automatic-fallback routing engine — that is Beta 2
("QUOTA CASCADE", "MODEL ROUTING" in the spec). Beta 1 only needs the
model's allowance to be reported and enforced as exhausted; deciding what
to do next (fall back, stop) is the router's job.
"""
from __future__ import annotations

import logging
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from .errors import T1APIError, T1ErrorCode
from .registry import ModelEntry, ModelRegistry
from .storage import UsageStore

logger = logging.getLogger(__name__)

_DAY_SECONDS = 86400.0

#: The plan name the free-plan token limits (``T1_FREE_PLAN_INPUT_TOKEN_LIMIT``
#: / ``T1_FREE_PLAN_OUTPUT_TOKEN_LIMIT``) apply to.
FREE_PLAN = "free"

#: Reported as the limit (and, less usage, the remainder) for a key that has
#: no token limit. The largest integer every JSON client reads exactly, so
#: arithmetic on it stays correct everywhere; ``unlimited`` is the flag.
UNLIMITED_TOKENS = 2**53 - 1


@dataclass
class ModelUsageSnapshot:
    model_id: str
    input_tokens_used: int
    output_tokens_used: int
    requests: int
    input_token_limit: int
    output_token_limit: int
    unlimited: bool = False

    @property
    def input_remaining(self) -> int:
        return max(0, self.input_token_limit - self.input_tokens_used)

    @property
    def output_remaining(self) -> int:
        return max(0, self.output_token_limit - self.output_tokens_used)

    @property
    def is_exhausted(self) -> bool:
        """A model's allowance is FULLY EXHAUSTED if EITHER the input or
        output cap has been reached — the spec's "either/or, absolute"
        rule, not an average or a combined budget. Never true for an
        unlimited key, which has no cap to reach."""
        if self.unlimited:
            return False
        return self.input_remaining == 0 or self.output_remaining == 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "input_tokens_used": self.input_tokens_used,
            "output_tokens_used": self.output_tokens_used,
            "requests": self.requests,
            "input_token_limit": self.input_token_limit,
            "output_token_limit": self.output_token_limit,
            "input_remaining": self.input_remaining,
            "output_remaining": self.output_remaining,
            "is_exhausted": self.is_exhausted,
            "unlimited": self.unlimited,
        }


class UsageMeter:
    """Records usage events and answers "how much does this key have left
    for this model" questions against the model registry's absolute caps.

    Reset period: Beta 1 uses a fixed rolling 24h window (``reset_period``
    is a config value, not hard-coded logic — see ``t1api.config``). Plan-
    aware multi-tier reset windows (daily/monthly per plan) are Beta 2/3.
    """

    def __init__(
        self,
        store: UsageStore,
        registry: ModelRegistry,
        *,
        reset_period_seconds: float = _DAY_SECONDS,
        free_plan_input_token_limit: int = 0,
        free_plan_output_token_limit: int = 0,
        plan_resolver: Callable[[str], str] | None = None,
        unlimited_resolver: Callable[[str], bool] | None = None,
    ) -> None:
        self.store = store
        self.registry = registry
        self.reset_period_seconds = reset_period_seconds
        # 0 = no override: the registry entry's own limit applies. A value
        # is a cap, never a grant — it can lower a limit, not raise it
        # past what the model's registry entry allows.
        self.free_plan_input_token_limit = max(0, int(free_plan_input_token_limit))
        self.free_plan_output_token_limit = max(0, int(free_plan_output_token_limit))
        # key_id -> plan name. Wired by create_app once the key directory
        # exists; without it no key is treated as free-plan.
        self.plan_resolver = plan_resolver
        # key_id -> True when that key has no token limits (T1_ADMIN_UNLIMITED
        # and an admin key). Wired by create_app; without it every key is
        # metered as before. Usage is still recorded for an unlimited key —
        # only the cap goes away, so statements and history stay complete.
        self.unlimited_resolver = unlimited_resolver
        # (key_id, tokens) after each recording: how forced token limits
        # learn what was spent. Wired by create_app.
        self.on_tokens: Callable[[str, int], None] | None = None

    def _spent(self, key_id: str, tokens: int) -> None:
        if self.on_tokens is not None and tokens > 0:
            self.on_tokens(key_id, tokens)

    def is_unlimited(self, key_id: str) -> bool:
        if self.unlimited_resolver is None:
            return False
        try:
            return bool(self.unlimited_resolver(key_id))
        except Exception:  # noqa: BLE001 - failing to look up must mean "metered", never "free"
            logger.exception("t1api.usage: could not resolve unlimited status for a key")
            return False

    def _since(self) -> float:
        return time.time() - self.reset_period_seconds

    def _limits_for(self, key_id: str, entry: ModelEntry) -> tuple[int, int]:
        """``(input_limit, output_limit)`` for this key on this model."""
        input_limit, output_limit = entry.input_token_limit, entry.output_token_limit
        if not (self.free_plan_input_token_limit or self.free_plan_output_token_limit):
            return input_limit, output_limit
        if self.plan_resolver is None:
            return input_limit, output_limit
        try:
            plan = self.plan_resolver(key_id)
        except Exception:  # noqa: BLE001 - an unresolvable plan must not break metering
            logger.exception("t1api.usage: could not resolve plan for a key")
            return input_limit, output_limit
        if plan != FREE_PLAN:
            return input_limit, output_limit
        if self.free_plan_input_token_limit:
            input_limit = min(input_limit, self.free_plan_input_token_limit)
        if self.free_plan_output_token_limit:
            output_limit = min(output_limit, self.free_plan_output_token_limit)
        return input_limit, output_limit

    def _window_start(self, key_id: str, model_id: str) -> float:
        """Start of the current quota window: the rolling-period start,
        or the latest admin reset for this key and model if that is later."""
        start = self._since()
        reset = self.store.last_quota_reset(key_id, model_id)
        return max(start, reset) if reset is not None else start

    def reset_quota(self, key_id: str, model_id: str, *, reset_by: str = "") -> ModelUsageSnapshot:
        """Start a fresh window for one key on one registered model.

        Usage history is untouched; only the quota window restarts.
        """
        self.registry.require(model_id)
        self.store.record_quota_reset(key_id=key_id, model_id=model_id, reset_by=reset_by)
        return self.snapshot_for_model(key_id, model_id)

    def record(
        self,
        *,
        key_id: str,
        model_id: str,
        input_tokens: int = 0,
        output_tokens: int = 0,
        requests: int = 1,
        endpoint: str = "",
        server_id: str = "",
        module_id: str = "",
        feature: str = "",
        units: float = 0.0,
        unit: str = "",
    ) -> None:
        # Always validate against the registry first — never record usage
        # against a model that isn't explicitly registered.
        self.registry.require(model_id)
        self.store.record(
            key_id=key_id,
            model_id=model_id,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            requests=requests,
            endpoint=endpoint,
            server_id=server_id,
            module_id=module_id,
            feature=feature,
            units=units,
            unit=unit,
        )
        self._spent(key_id, int(input_tokens) + int(output_tokens))

    def record_feature(
        self,
        *,
        key_id: str,
        feature: str,
        endpoint: str = "",
        model_id: str = "",
        input_tokens: int = 0,
        output_tokens: int = 0,
        unit: str = "",
        units: float = 0.0,
        requests: int = 1,
    ) -> None:
        """Record use of a feature that may have no registered model: a
        sandbox run (``unit="code_second"``), a web search
        (``unit="web_search"``), a compaction by whatever model the
        server had loaded.

        A model that is not registered is recorded as no model: the
        tokens still show on the statement, as unpriced, rather than
        being priced from a registry entry that does not exist or being
        dropped.
        """
        if model_id and self.registry.get(model_id) is None:
            model_id = ""
        self.store.record(
            key_id=key_id, model_id=model_id, requests=requests, endpoint=endpoint,
            input_tokens=max(0, int(input_tokens)), output_tokens=max(0, int(output_tokens)),
            feature=feature, units=max(0.0, float(units)), unit=unit,
        )
        self._spent(key_id, max(0, int(input_tokens)) + max(0, int(output_tokens)))

    def record_quietly(self, **kwargs: Any) -> None:
        """:meth:`record_feature`, logging rather than raising: a feature
        that already ran must not fail because its accounting did."""
        try:
            self.record_feature(**kwargs)
        except Exception:  # noqa: BLE001
            logger.exception("t1api.usage: could not record %s usage", kwargs.get("feature"))

    def snapshot_for_model(self, key_id: str, model_id: str) -> ModelUsageSnapshot:
        entry: ModelEntry = self.registry.require(model_id)
        totals = self.store.totals_for_key(
            key_id, since=self._window_start(key_id, model_id), model_id=model_id
        )
        unlimited = self.is_unlimited(key_id)
        if unlimited:
            input_limit = output_limit = UNLIMITED_TOKENS
        else:
            input_limit, output_limit = self._limits_for(key_id, entry)
        return ModelUsageSnapshot(
            model_id=model_id,
            input_tokens_used=totals["input_tokens"],
            output_tokens_used=totals["output_tokens"],
            requests=totals["requests"],
            input_token_limit=input_limit,
            output_token_limit=output_limit,
            unlimited=unlimited,
        )

    def assert_not_exhausted(self, key_id: str, model_id: str) -> ModelUsageSnapshot:
        """Raise ``MODEL_QUOTA_EXHAUSTED`` if this key has hit *model_id*'s
        absolute cap for the current reset window."""
        snap = self.snapshot_for_model(key_id, model_id)
        if snap.is_exhausted:
            raise T1APIError(
                T1ErrorCode.MODEL_QUOTA_EXHAUSTED,
                f"Model '{model_id}' allowance is fully exhausted for this reset period.",
                details=snap.to_dict(),
                http_status=429,
            )
        return snap

    def current(self, key_id: str) -> dict[str, Any]:
        """All-time + current-window totals across every model, for
        GET /usage/current."""
        all_time = self.store.totals_for_key(key_id)
        window = self.store.totals_for_key(key_id, since=self._since())
        by_model = self.store.breakdown_by_model(key_id, since=self._since())
        return {
            "key_id": key_id,
            "window_seconds": self.reset_period_seconds,
            "current_window": window,
            "all_time": all_time,
            "by_model": by_model,
        }

    def remaining(self, key_id: str, model_id: str) -> dict[str, Any]:
        return self.assert_not_exhausted_safe(key_id, model_id).to_dict()

    def assert_not_exhausted_safe(self, key_id: str, model_id: str) -> ModelUsageSnapshot:
        """Like :meth:`snapshot_for_model` but does not raise — used by
        read-only endpoints (GET /usage/remaining) that should report
        exhaustion rather than error on it."""
        return self.snapshot_for_model(key_id, model_id)


__all__ = ["UNLIMITED_TOKENS", "ModelUsageSnapshot", "UsageMeter"]
