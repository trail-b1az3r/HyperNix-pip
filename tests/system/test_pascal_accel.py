"""Pascal acceleration: settings, the FP16-storage linear, and the no-op path."""
from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from hypernix.system import pascal_accel as pa  # noqa: E402


def test_fp16_storage_linear_computes_in_fp32():
    torch.manual_seed(0)
    linear = torch.nn.Linear(8, 4)
    wrapped = pa.FP16StorageLinear(linear)
    x = torch.randn(3, 8, dtype=torch.float16)
    out = wrapped(x)
    reference = torch.nn.functional.linear(x.float(), linear.weight, linear.bias)
    assert out.dtype == torch.float16
    assert torch.allclose(out.float(), reference, atol=2e-2)
    assert wrapped.weight.dtype == torch.float16


def test_fp16_storage_linear_gradients_reach_parameters():
    wrapped = pa.FP16StorageLinear(torch.nn.Linear(4, 3))
    x = torch.randn(2, 4, dtype=torch.float16)
    wrapped(x).float().sum().backward()
    assert wrapped.weight.grad is not None
    assert wrapped.bias.grad is not None


def test_convert_linear_to_half_storage_recurses_and_skips():
    model = torch.nn.Sequential(
        torch.nn.Linear(4, 4),
        torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.ReLU()),
    )
    model.lm_head = torch.nn.Linear(4, 2)
    count = pa.convert_linear_to_half_storage(model, skip=("lm_head",))
    assert count == 2
    assert isinstance(model[0], pa.FP16StorageLinear)
    assert isinstance(model[1][0], pa.FP16StorageLinear)
    assert isinstance(model.lm_head, torch.nn.Linear)


def test_apply_is_a_no_op_without_cuda():
    accelerator = pa.PascalAccelerator()
    report = accelerator.apply()
    assert report.applied is False
    assert "not available" in report.reason
    assert report.to_dict()["capability"] is None


def test_apply_sets_the_pascal_switches_on_sm61(monkeypatch):
    monkeypatch.setattr(pa, "_capability", lambda device=None: (6, 1))
    model = torch.nn.Sequential(torch.nn.Linear(4, 4))
    accelerator = pa.PascalAccelerator(pa.PascalAccelConfig(half_storage=True))
    report = accelerator.apply(model)
    assert report.applied is True
    assert report.capability == (6, 1)
    assert report.settings["tf32"] is False
    assert report.settings["cudnn.benchmark"] is True
    assert report.converted_layers == 1
    assert isinstance(model[0], pa.FP16StorageLinear)


def test_apply_refuses_a_non_pascal_gpu(monkeypatch):
    monkeypatch.setattr(pa, "_capability", lambda device=None: (8, 6))
    report = pa.PascalAccelerator().apply()
    assert report.applied is False
    assert "not Pascal" in report.reason


def test_pascal_optimizer_options_are_fp32_and_foreach():
    options = pa.pascal_optimizer_options()
    assert options == {"foreach": True, "state_dtype": "fp32", "factored": False}
