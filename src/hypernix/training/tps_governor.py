"""Token-per-second regulation for a training loop.

Throughput on a small GPU is not a constant.  As the context curriculum
grows, the kernel mix changes, the allocator fragments, and a step that
ran at 18k tok/s at 512 tokens can fall to 9k at 4096.  A loop that only
watches loss will happily keep growing the context until the run is
slower than the one it replaced.

:class:`TPSGovernor` watches measured tokens/second and moves a context
scale in small steps.  It is deliberately conservative: it never changes
the model or the optimizer, only the number of tokens the next batch
uses.  The scale is bounded, and a warm-up period establishes a target
when the caller does not supply one.

It works with or without a curriculum regulator:

* ``governor.regulate(batch)`` applies the scale to a raw batch;
* ``governor.regulate(batch, regulator)`` lets Abbicus/TurboAbbicus do
  its own regulation first, then applies the TPS cap;
* ``governor.wrap(regulator)`` returns a drop-in
  :class:`GovernedRegulator` for loops that expect
  ``step()``/``regulate()``/``current_max_length``.

Nothing here imports CUDA.  The timing comes from the caller, so the
module is testable on a CPU and has no opinion about how a step is run.

Added in HyperNix 0.73.1.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch

__all__ = [
    "GovernedRegulator",
    "TPSDecision",
    "TPSGovernor",
    "TPSGovernorConfig",
    "tokens_in_batch",
]


@dataclass
class TPSGovernorConfig:
    """How aggressively to trade context length for throughput."""

    #: Desired tokens/second.  ``None`` adopts the warm-up average.
    target_tps: float | None = None
    #: Fraction around the target treated as "fine, do not move".
    tolerance: float = 0.10
    #: Steps averaged for the EMA.
    window: int = 8
    #: How far the context may shrink / how far it may recover.
    min_context_scale: float = 0.5
    max_context_scale: float = 1.0
    #: Multiplicative adjustment per decision.
    step: float = 0.05
    #: Observations ignored before the target is trusted.
    warmup: int = 3
    enabled: bool = True

    def to_dict(self) -> dict[str, Any]:
        return dict(self.__dict__)


@dataclass(frozen=True)
class TPSDecision:
    """One observation's outcome."""

    tps: float
    ema_tps: float
    target_tps: float | None
    context_scale: float
    action: str
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "tps": round(self.tps, 3),
            "ema_tps": round(self.ema_tps, 3),
            "target_tps": None if self.target_tps is None else round(self.target_tps, 3),
            "context_scale": round(self.context_scale, 4),
            "action": self.action,
            "reason": self.reason,
        }


def tokens_in_batch(batch: dict[str, Any]) -> int:
    """Tokens in a batch dict, counting ``input_ids`` (or the first tensor)."""
    ids = batch.get("input_ids")
    if isinstance(ids, torch.Tensor):
        return int(ids.numel())
    if ids is not None:
        try:
            return int(torch.as_tensor(ids).numel())
        except Exception:  # noqa: BLE001
            pass
    for value in batch.values():
        if isinstance(value, torch.Tensor):
            return int(value.numel())
    return 0


class TPSGovernor:
    """Keep tokens/second near a target by moving a context scale."""

    def __init__(self, config: TPSGovernorConfig | None = None) -> None:
        self.config = config or TPSGovernorConfig()
        self.context_scale = float(self.config.max_context_scale)
        self.ema_tps: float | None = None
        self.last_decision: TPSDecision | None = None
        self.observations = 0
        self._base_length: int | None = None

    # -- measurement ---------------------------------------------------------

    def observe(self, tokens: int | torch.Tensor, elapsed_seconds: float) -> TPSDecision:
        """Record one step and return the new decision."""
        if isinstance(tokens, torch.Tensor):
            tokens = int(tokens.numel())
        tokens = max(0, int(tokens))
        elapsed = max(float(elapsed_seconds), 1e-9)
        tps = tokens / elapsed
        self.observations += 1

        alpha = 2.0 / (max(1, self.config.window) + 1.0)
        self.ema_tps = tps if self.ema_tps is None else (
            alpha * tps + (1.0 - alpha) * self.ema_tps
        )

        cfg = self.config
        if not cfg.enabled:
            decision = TPSDecision(tps, self.ema_tps, cfg.target_tps, self.context_scale,
                                   "disabled", "governor is disabled")
            self.last_decision = decision
            return decision

        target = cfg.target_tps
        if target is None:
            if self.observations <= cfg.warmup:
                decision = TPSDecision(
                    tps, self.ema_tps, None, self.context_scale, "warmup",
                    f"establishing a target ({self.observations}/{cfg.warmup})",
                )
                self.last_decision = decision
                return decision
            target = self.ema_tps

        low = target * (1.0 - cfg.tolerance)
        high = target * (1.0 + cfg.tolerance)
        if self.ema_tps < low and self.context_scale > cfg.min_context_scale:
            self.context_scale = max(
                cfg.min_context_scale, self.context_scale - cfg.step,
            )
            action = "reduce_context"
            reason = (
                f"{self.ema_tps:.0f} tok/s is below {low:.0f}; context scale "
                f"-> {self.context_scale:.2f}"
            )
        elif self.ema_tps > high and self.context_scale < cfg.max_context_scale:
            self.context_scale = min(
                cfg.max_context_scale, self.context_scale + cfg.step,
            )
            action = "increase_context"
            reason = (
                f"{self.ema_tps:.0f} tok/s is above {high:.0f}; context scale "
                f"-> {self.context_scale:.2f}"
            )
        else:
            action = "hold"
            reason = f"{self.ema_tps:.0f} tok/s is inside the band around {target:.0f}"

        decision = TPSDecision(tps, self.ema_tps, target, self.context_scale, action, reason)
        self.last_decision = decision
        return decision

    def observe_batch(self, batch: dict[str, Any], elapsed_seconds: float) -> TPSDecision:
        return self.observe(tokens_in_batch(batch), elapsed_seconds)

    # -- regulation ----------------------------------------------------------

    def _limit(self, length: int | None, scale: float) -> int | None:
        if length is None:
            return None
        return max(1, int(length * scale))

    def regulate(
        self, batch: dict[str, Any], regulator: Any | None = None,
    ) -> dict[str, Any]:
        """Apply the context scale to *batch*, after *regulator* if given."""
        if regulator is not None and hasattr(regulator, "regulate"):
            batch = regulator.regulate(batch)
        ids = batch.get("input_ids")
        if not isinstance(ids, torch.Tensor) or ids.dim() < 2:
            return batch

        if self._base_length is None:
            self._base_length = int(ids.shape[1])
        base = self._base_length
        if regulator is not None and hasattr(regulator, "current_max_length"):
            base = int(regulator.current_max_length)
        limit = self._limit(base, self.context_scale)
        if limit is None or ids.shape[1] <= limit:
            return batch

        for key in ("input_ids", "labels", "attention_mask", "position_ids"):
            value = batch.get(key)
            if isinstance(value, torch.Tensor) and value.dim() >= 2:
                batch[key] = value[:, :limit].contiguous()
        return batch

    def wrap(self, regulator: Any) -> GovernedRegulator:
        return GovernedRegulator(regulator, self)

    def describe(self) -> dict[str, Any]:
        return {
            "config": self.config.to_dict(),
            "context_scale": self.context_scale,
            "ema_tps": self.ema_tps,
            "observations": self.observations,
            "last_decision": self.last_decision.to_dict() if self.last_decision else None,
        }


class GovernedRegulator:
    """A curriculum regulator with the TPS scale layered on top.

    Implements the three methods the training loop uses (``step``,
    ``regulate``, ``current_max_length``) and delegates everything else
    to the wrapped object, so Abbicus and TurboAbbicus both work.
    """

    def __init__(self, regulator: Any, governor: TPSGovernor) -> None:
        self.regulator = regulator
        self.governor = governor
        self._step = 0

    def step(self, global_step: int) -> None:
        self._step = int(global_step)
        if hasattr(self.regulator, "step"):
            self.regulator.step(global_step)

    def regulate(self, batch: dict[str, Any]) -> dict[str, Any]:
        return self.governor.regulate(batch, self.regulator)

    def observe(self, tokens: int | torch.Tensor, elapsed_seconds: float) -> TPSDecision:
        return self.governor.observe(tokens, elapsed_seconds)

    @property
    def current_max_length(self) -> int:
        inner = getattr(self.regulator, "current_max_length", None)
        if inner is None:
            inner = self.governor._base_length or 1
        return max(1, int(int(inner) * self.governor.context_scale))

    @property
    def context_scale(self) -> float:
        return self.governor.context_scale

    def __getattr__(self, name: str) -> Any:
        return getattr(self.regulator, name)
