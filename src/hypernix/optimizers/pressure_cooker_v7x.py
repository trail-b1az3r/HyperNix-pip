"""hypernix.pressure_cooker_v7x — Pressure Cooker V7X for Tensor Core GPUs.

V7X is the V7 family tuned for hardware with Tensor Cores (SM 7.0 and
newer).  Two things change, and both are about the format the GPU is
fast in:

* momentum defaults to **BF16** instead of FP32, halving the state
  traffic on a bandwidth-bound update.  The arithmetic still accumulates
  through PyTorch's foreach kernels; only the stored buffer is narrow.
* the per-bucket step is wrapped in ``torch.compile`` where it is
  available (via :class:`~hypernix.optimizers.pressure_cooker_v7v.PressureCookerV7V`),
  so the elementwise sequence can be fused into fewer kernels.

On a machine without Tensor Cores -- or without CUDA -- it constructs
with FP32 momentum and runs exactly V7V's portable path.  Nothing about
the update rule changes; :meth:`describe` reports the format and the
reason.

Added in HyperNix 0.73.1.
"""
from __future__ import annotations

from typing import Any

import torch

from hypernix.optimizers.pressure_cooker_v7v import PressureCookerV7V

__all__ = ["PressureCookerV7X", "V7X"]

TENSOR_CORE_MIN_SM = (7, 0)


def _tensor_core_capability() -> tuple[int, int] | None:
    if not torch.cuda.is_available():
        return None
    try:
        return tuple(torch.cuda.get_device_capability(0))  # type: ignore[return-value]
    except Exception:  # noqa: BLE001
        return None


class PressureCookerV7X(PressureCookerV7V):
    """V7V with BF16 momentum on Tensor Core hardware.

    Args:
        params: Parameters or param-group dicts.
        **kwargs: Everything :class:`PressureCookerV7V` takes.  An
            explicit ``state_dtype`` wins over the Tensor Core default.
    """

    variant = "tensor-core"
    lineage = "V7"

    def __init__(self, params: Any, **kwargs: Any) -> None:
        capability = _tensor_core_capability()
        self.tensor_core_capability = capability
        self.tensor_core = capability is not None and capability >= TENSOR_CORE_MIN_SM
        if "state_dtype" not in kwargs:
            kwargs["state_dtype"] = "bf16" if self.tensor_core else "fp32"
        kwargs.setdefault("compile", "auto")
        super().__init__(params, **kwargs)
        self.tensor_core_reason = (
            f"SM {capability[0]}.{capability[1]} has Tensor Cores; BF16 momentum"
            if self.tensor_core
            else f"no Tensor Core device (capability={capability}); FP32 momentum"
        )

    def describe(self) -> dict[str, Any]:
        base = super().describe()
        base.update({
            "tensor_core": self.tensor_core,
            "tensor_core_capability": self.tensor_core_capability,
            "tensor_core_reason": self.tensor_core_reason,
        })
        return base


V7X = PressureCookerV7X
