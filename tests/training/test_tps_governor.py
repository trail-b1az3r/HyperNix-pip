"""TPS governor: throughput regulation with and without a curriculum regulator."""
from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from hypernix.training import tps_governor as tg  # noqa: E402
from hypernix.training.tps_governor import (  # noqa: E402
    GovernedRegulator,
    TPSGovernor,
    TPSGovernorConfig,
    tokens_in_batch,
)


class _Regulator:
    """A minimal Abbicus-shaped regulator."""

    def __init__(self, length: int = 64) -> None:
        self.current_max_length = length
        self.steps: list[int] = []

    def step(self, global_step: int) -> None:
        self.steps.append(global_step)

    def regulate(self, batch):
        return batch


def _batch(length: int = 64, batch: int = 2) -> dict:
    ids = torch.arange(batch * length).reshape(batch, length)
    return {
        "input_ids": ids,
        "labels": ids.clone(),
        "attention_mask": torch.ones_like(ids),
        "position_ids": torch.arange(length).repeat(batch, 1),
    }


def test_tokens_in_batch_counts_input_ids_and_falls_back():
    assert tokens_in_batch(_batch(length=10, batch=3)) == 30
    assert tokens_in_batch({"input_ids": [[1, 2, 3]]}) == 3
    assert tokens_in_batch({"x": torch.zeros(2, 5)}) == 10
    assert tokens_in_batch({}) == 0


def test_warmup_establishes_a_target_before_moving():
    governor = TPSGovernor(TPSGovernorConfig(warmup=2, window=4))
    first = governor.observe(1000, 1.0)
    assert first.action == "warmup"
    second = governor.observe(1000, 1.0)
    assert second.action == "warmup"
    assert governor.context_scale == 1.0
    third = governor.observe(1000, 1.0)
    assert third.action in {"hold", "reduce_context", "increase_context"}


def test_slow_steps_reduce_the_context_scale_and_never_go_below_the_floor():
    governor = TPSGovernor(TPSGovernorConfig(
        target_tps=1000.0, tolerance=0.05, step=0.2, min_context_scale=0.6, warmup=0,
    ))
    actions = [governor.observe(100, 1.0).action for _ in range(10)]
    assert "reduce_context" in actions
    assert governor.context_scale == pytest.approx(0.6)
    assert actions[-1] == "hold"  # at the floor, nothing left to give


def test_fast_steps_recover_the_context_scale_up_to_the_cap():
    governor = TPSGovernor(TPSGovernorConfig(
        target_tps=1000.0, tolerance=0.05, step=0.3, min_context_scale=0.5, warmup=0,
    ))
    governor.context_scale = 0.5
    actions = [governor.observe(5000, 1.0).action for _ in range(10)]
    assert "increase_context" in actions
    assert governor.context_scale == pytest.approx(1.0)
    assert actions[-1] == "hold"  # at the cap, no room to grow


def test_inside_the_band_the_governor_holds():
    governor = TPSGovernor(TPSGovernorConfig(target_tps=1000.0, tolerance=0.2, warmup=0))
    decision = governor.observe(1000, 1.0)
    assert decision.action == "hold"
    assert governor.context_scale == 1.0


def test_disabled_governor_only_reports():
    governor = TPSGovernor(TPSGovernorConfig(enabled=False))
    decision = governor.observe(100, 1.0)
    assert decision.action == "disabled"
    assert governor.context_scale == 1.0


def test_regulate_truncates_the_batch_and_keeps_shapes_consistent():
    governor = TPSGovernor(TPSGovernorConfig(warmup=0))
    governor.context_scale = 0.5
    batch = governor.regulate(_batch(length=64, batch=2))
    assert batch["input_ids"].shape == (2, 32)
    assert batch["labels"].shape == (2, 32)
    assert batch["attention_mask"].shape == (2, 32)
    assert batch["position_ids"].shape == (2, 32)


def test_regulate_is_a_no_op_when_the_batch_is_already_short():
    governor = TPSGovernor(TPSGovernorConfig(warmup=0))
    batch = _batch(length=16, batch=2)
    out = governor.regulate(batch)
    assert out["input_ids"].shape == (2, 16)


def test_regulate_applies_the_wrapped_regulator_first():
    calls: list[str] = []

    class Recording(_Regulator):
        def regulate(self, batch):
            calls.append("regulator")
            return batch

    governor = TPSGovernor(TPSGovernorConfig(warmup=0))
    governor.context_scale = 0.5
    batch = governor.regulate(_batch(length=64), Recording())
    assert calls == ["regulator"]
    assert batch["input_ids"].shape[1] == 32


def test_wrapped_regulator_delegates_and_scales_current_max_length():
    governor = TPSGovernor(TPSGovernorConfig(warmup=0))
    inner = _Regulator(length=64)
    wrapped = governor.wrap(inner)
    assert isinstance(wrapped, GovernedRegulator)
    assert wrapped.current_max_length == 64
    governor.context_scale = 0.5
    assert wrapped.current_max_length == 32
    wrapped.step(7)
    assert inner.steps == [7]
    wrapped.regulate(_batch(length=64))
    assert governor._base_length == 64


def test_describe_is_serialisable():
    governor = TPSGovernor(TPSGovernorConfig(target_tps=10.0, warmup=0))
    governor.observe(20, 1.0)
    info = governor.describe()
    assert info["observations"] == 1
    assert info["last_decision"]["action"] in {"hold", "reduce_context", "increase_context"}
    assert info["config"]["target_tps"] == 10.0
