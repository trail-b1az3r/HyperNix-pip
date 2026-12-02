"""Pressure Cooker V7R (CUDA step) and V7X (Tensor Core state)."""
from __future__ import annotations

import types

import pytest
import torch
from _v7_helpers import make_model, train

from hypernix.optimizers import pressure_cooker_v7r as v7r
from hypernix.optimizers.optimizer_framework_v2 import OPTIMIZERS, OptimizerFrameworkV2
from hypernix.optimizers.pressure_cooker_v7 import PressureCookerV7
from hypernix.optimizers.pressure_cooker_v7r import PressureCookerV7R
from hypernix.optimizers.pressure_cooker_v7x import PressureCookerV7X


@pytest.fixture(autouse=True)
def _reset_loader(monkeypatch):
    monkeypatch.setattr(v7r, "_LOAD", {"tried": False, "module": None, "reason": "not tried"})


def test_v7r_and_v7x_are_in_the_framework():
    assert {"v7r", "v7x"} <= set(OPTIMIZERS)
    assert OptimizerFrameworkV2.spec("v7-r").key == "v7r"
    assert OptimizerFrameworkV2.spec("V7X").key == "v7x"
    assert "cuda_kernel" in OPTIMIZERS["v7r"].features
    assert "tensor_core" in OPTIMIZERS["v7x"].features


def test_v7r_constructs_and_trains_on_cpu_through_v7():
    model = make_model()
    optimizer = PressureCookerV7R(model.parameters(), lr=1e-3)
    assert isinstance(optimizer, PressureCookerV7)
    losses = train(model, optimizer, steps=10)
    assert all(torch.isfinite(torch.tensor(losses)))
    info = optimizer.describe()
    assert info["kernel"] == "foreach"
    assert info["cuda_kernel"] is False
    assert any("no CUDA" in reason for reason in info["fallback_reasons"])


def test_v7r_can_be_told_not_to_use_cuda():
    model = make_model()
    optimizer = PressureCookerV7R(model.parameters(), lr=1e-3, cuda=False)
    assert any("turned off" in reason for reason in optimizer.fallback_reasons)
    train(model, optimizer, steps=3)


def test_v7r_reports_a_missing_extension_without_raising(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    module, reason = v7r._load_extension()
    assert module is None
    assert "CUDA is not available" in reason


def test_v7r_uses_the_cuda_kernels_when_the_bucket_fits(monkeypatch):
    calls = {"momentum": 0, "apply": 0}

    def momentum(params, grads, moms, beta_t, gscale, beta, one_minus_beta):
        calls["momentum"] += 1
        for g, m in zip(grads, moms, strict=True):
            m.mul_(beta).add_(g.float(), alpha=one_minus_beta)

    def apply(params, moms, coef, decay, step):
        calls["apply"] += 1
        for p, m in zip(params, moms, strict=True):
            p.mul_(decay).add_(m, alpha=-step)

    fake = types.SimpleNamespace(v7r_momentum=momentum, v7r_apply=apply)
    monkeypatch.setattr(v7r, "_load_extension", lambda: (fake, "loaded"))
    model = make_model()
    optimizer = PressureCookerV7R(model.parameters(), lr=1e-3)
    optimizer._on_cuda = True
    monkeypatch.setattr(optimizer, "_can_cuda", lambda bucket: True)

    train(model, optimizer, steps=3)
    assert calls == {"momentum": 3, "apply": 3}
    assert optimizer.describe()["kernel"] == "cuda"


def test_v7r_declines_buckets_it_cannot_model():
    model = make_model()
    optimizer = PressureCookerV7R(model.parameters(), lr=1e-3, factored=True)
    optimizer._module = lambda: object()  # type: ignore[method-assign]
    optimizer._on_cuda = True
    for p in model.parameters():
        p.grad = torch.randn_like(p)
    bucket = optimizer._collect()[0]
    assert optimizer._can_cuda(bucket) is False


def test_v7x_is_v7v_with_fp32_state_without_tensor_cores():
    model = make_model()
    optimizer = PressureCookerV7X(model.parameters(), lr=1e-3)
    assert optimizer.tensor_core is False
    assert optimizer.state_dtype == "fp32"
    losses = train(model, optimizer, steps=10)
    assert all(torch.isfinite(torch.tensor(losses)))
    info = optimizer.describe()
    assert info["tensor_core"] is False
    assert "FP32" in info["tensor_core_reason"]


def test_v7x_uses_bf16_state_on_a_tensor_core_device(monkeypatch):
    monkeypatch.setattr(
        "hypernix.optimizers.pressure_cooker_v7x._tensor_core_capability", lambda: (8, 6)
    )
    model = make_model()
    optimizer = PressureCookerV7X(model.parameters(), lr=1e-3, compile=False)
    assert optimizer.tensor_core is True
    assert optimizer.state_dtype == "bf16"
    losses = train(model, optimizer, steps=10)
    assert all(torch.isfinite(torch.tensor(losses)))


def test_v7x_explicit_state_dtype_wins(monkeypatch):
    monkeypatch.setattr(
        "hypernix.optimizers.pressure_cooker_v7x._tensor_core_capability", lambda: (8, 6)
    )
    model = make_model()
    optimizer = PressureCookerV7X(
        model.parameters(), lr=1e-3, compile=False, state_dtype="fp32",
    )
    assert optimizer.tensor_core is True
    assert optimizer.state_dtype == "fp32"
