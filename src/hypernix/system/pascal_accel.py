"""Pascal acceleration: make a GTX 1080 / P100 use what it actually has.

Pascal is not a slow modern GPU with pieces missing; it is a different
balance point, and the settings that help an Ampere card can hurt it.
This module collects the switches that matter and offers one optional
model transform.

What it changes
---------------
* **CUDNN benchmark on.** The convolution/matmul heuristics are chosen
  once for the shapes in use; with a fixed training shape this is free
  speed.
* **TF32 off, everywhere.** Pascal has no TF32. Asking for it silently
  selects a slower or emulated path on some builds; being explicit keeps
  the FP32 kernels.
* **Reduced-precision reductions off.** ``allow_fp16_reduced_precision_reduction``
  trades accuracy for speed on Tensor Core parts; on Pascal it is not a
  win and it can change results.
* **Expandable segments.** Long training runs fragment the caching
  allocator. Setting ``expandable_segments:True`` before the first
  allocation lets it grow instead of OOM-ing at 90% utilisation.
* **Channels-last** for convolutional models, where it reduces the
  memory traffic that Pascal is short of.
* **Half storage, FP32 compute** (opt-in): :class:`FP16StorageLinear`
  stores weights in FP16 but casts to FP32 for the multiply.  On a
  consumer Pascal card FP16 arithmetic is 1/64 speed, but FP16 *storage*
  halves the bytes read; the compute stays on the fast FP32 units.  This
  is the same policy :func:`hypernix.training.train._autocast_context`
  applies, at the layer level.

Nothing here is required. :meth:`PascalAccelerator.apply` on a non-Pascal
machine returns a report saying so and changes nothing.

Added in HyperNix 0.73.1.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = [
    "FP16StorageLinear",
    "PascalAccelConfig",
    "PascalAccelerator",
    "PascalReport",
    "convert_linear_to_half_storage",
    "pascal_optimizer_options",
]


@dataclass
class PascalAccelConfig:
    """Switches the accelerator may turn on."""

    cudnn_benchmark: bool = True
    tf32: bool = False
    reduced_precision_reductions: bool = False
    expandable_segments: bool = True
    channels_last: bool = False
    half_storage: bool = False
    prefer_foreach: bool = True
    pin_memory: bool = True

    def to_dict(self) -> dict[str, Any]:
        return dict(self.__dict__)


@dataclass
class PascalReport:
    """What was applied, and why (or why not)."""

    applied: bool
    capability: tuple[int, int] | None = None
    reason: str = ""
    settings: dict[str, Any] = field(default_factory=dict)
    converted_layers: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "applied": self.applied,
            "capability": self.capability,
            "reason": self.reason,
            "settings": dict(self.settings),
            "converted_layers": self.converted_layers,
        }


def _capability(device: torch.device | str | None = None) -> tuple[int, int] | None:
    if not torch.cuda.is_available():
        return None
    try:
        return tuple(torch.cuda.get_device_capability(device))  # type: ignore[return-value]
    except Exception:  # noqa: BLE001
        return None


class FP16StorageLinear(nn.Module):
    """A ``nn.Linear`` that stores FP16 weights and computes in FP32.

    The forward is ``F.linear(x.float(), weight.float(), bias.float())``
    followed by a cast back to the input dtype.  On Pascal the multiply
    therefore runs on the FP32 units while the weight is read at half
    width.  Backward is PyTorch's ordinary autograd through those casts.

    This is opt-in: FP16 weights are lossy, and an optimizer that keeps
    FP32 master weights should own the conversion itself.
    """

    def __init__(self, linear: nn.Linear) -> None:
        super().__init__()
        if not isinstance(linear, nn.Linear):
            raise TypeError(f"FP16StorageLinear needs nn.Linear, got {type(linear).__name__}")
        self.in_features = linear.in_features
        self.out_features = linear.out_features
        self.weight = nn.Parameter(linear.weight.detach().to(torch.float16).clone())
        if linear.bias is not None:
            self.bias = nn.Parameter(linear.bias.detach().to(torch.float16).clone())
        else:
            self.register_parameter("bias", None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weight = self.weight.float()
        bias = self.bias.float() if self.bias is not None else None
        return F.linear(x.float(), weight, bias).to(x.dtype)

    def extra_repr(self) -> str:
        return f"in_features={self.in_features}, out_features={self.out_features}, bias={self.bias is not None}"


def convert_linear_to_half_storage(
    module: nn.Module, *, skip: tuple[str, ...] = (),
) -> int:
    """Replace every ``nn.Linear`` in *module* with FP16 storage; returns the count.

    *skip* names attributes to leave alone (for example ``"lm_head"``,
    whose output logits are usually kept in the model dtype).
    """
    converted = 0
    for name, child in list(module.named_children()):
        if name in skip:
            continue
        if isinstance(child, nn.Linear):
            setattr(module, name, FP16StorageLinear(child))
            converted += 1
        else:
            converted += convert_linear_to_half_storage(child, skip=skip)
    return converted


def pascal_optimizer_options(*, state_dtype: str = "fp32") -> dict[str, Any]:
    """Optimizer options that suit Pascal's balance point.

    ``foreach`` keeps the update as one multi-tensor call; FP32 state
    avoids the slow FP16 arithmetic path.  ``factored`` is left off
    because its extra passes cost more than they save when bandwidth,
    not state size, is the limit.
    """
    return {"foreach": True, "state_dtype": state_dtype, "factored": False}


class PascalAccelerator:
    """Apply the Pascal runtime settings, and optionally the layer transform."""

    def __init__(self, config: PascalAccelConfig | None = None) -> None:
        self.config = config or PascalAccelConfig()
        self.report: PascalReport | None = None

    def apply(
        self,
        model: nn.Module | None = None,
        *,
        device: torch.device | str | None = None,
    ) -> PascalReport:
        capability = _capability(device)
        if capability is None:
            report = PascalReport(False, None, "CUDA is not available; nothing changed")
            self.report = report
            return report
        if capability[0] != 6:
            report = PascalReport(
                False, capability,
                f"compute capability {capability[0]}.{capability[1]} is not Pascal; "
                "the Pascal settings were not applied",
            )
            self.report = report
            return report

        settings: dict[str, Any] = {}
        cfg = self.config
        try:
            torch.backends.cudnn.benchmark = cfg.cudnn_benchmark
            settings["cudnn.benchmark"] = cfg.cudnn_benchmark
        except Exception:  # noqa: BLE001 - optional backend
            pass
        try:
            torch.backends.cuda.matmul.allow_tf32 = cfg.tf32
            torch.backends.cudnn.allow_tf32 = cfg.tf32
            settings["tf32"] = cfg.tf32
        except Exception:  # noqa: BLE001
            pass
        try:
            torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = (
                cfg.reduced_precision_reductions
            )
            torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = (
                cfg.reduced_precision_reductions
            )
            settings["reduced_precision_reductions"] = cfg.reduced_precision_reductions
        except Exception:  # noqa: BLE001
            pass
        try:
            torch.set_float32_matmul_precision("high" if cfg.tf32 else "highest")
            settings["float32_matmul_precision"] = "high" if cfg.tf32 else "highest"
        except Exception:  # noqa: BLE001
            pass
        if cfg.expandable_segments:
            try:
                # 2.x moved this to torch._C; torch.cuda.memory still works
                # but warns.  Prefer the new entry point when it exists.
                setter = getattr(torch._C, "_accelerator_setAllocatorSettings", None)
                if setter is None:
                    setter = getattr(torch.cuda.memory, "_set_allocator_settings", None)
                if setter is not None:
                    setter("expandable_segments:True")
                    settings["expandable_segments"] = True
            except Exception:  # noqa: BLE001 - already initialised allocator
                settings["expandable_segments"] = "requested (allocator already initialised)"

        converted = 0
        if model is not None:
            if cfg.half_storage:
                converted = convert_linear_to_half_storage(model)
                settings["half_storage_layers"] = converted
            if cfg.channels_last:
                try:
                    model.to(memory_format=torch.channels_last)
                    settings["channels_last"] = True
                except Exception:  # noqa: BLE001
                    settings["channels_last"] = False

        report = PascalReport(
            True, capability,
            f"applied Pascal settings for SM {capability[0]}.{capability[1]}",
            settings, converted,
        )
        self.report = report
        return report

    def describe(self) -> dict[str, Any]:
        return {
            "config": self.config.to_dict(),
            "report": self.report.to_dict() if self.report else None,
        }
