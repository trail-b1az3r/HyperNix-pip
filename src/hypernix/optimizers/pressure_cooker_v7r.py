"""hypernix.pressure_cooker_v7r — Pressure Cooker V7R, the CUDA step.

V7R is V7's balanced update rule executed by a small, purpose-built CUDA
extension instead of a sequence of ``torch._foreach_*`` calls.  The two
kernels live in ``native/pressure-cooker-v7r/v7r_update.cu``:

``v7r_momentum``
    ``m = beta_t * m + (1 - beta) * gscale * g`` in one pass.
``v7r_apply``
    ``p = p * decay - eff_lr * coef * m`` in one pass.

They are launched only for the case they model exactly: CUDA parameters,
FP32 momentum, no factored statistics, no diffusion.  Every other V7
feature (int8/bf16 momentum, factoring, diffusion, EMA) is still handled
by V7's own code, so V7R is a drop-in V7 with a faster common path rather
than a second optimizer with a second set of semantics.

If CUDA is unavailable, the extension cannot be built, or a tensor is not
in the supported case, the bucket is handed to
:class:`~hypernix.optimizers.pressure_cooker_v7.PressureCookerV7` and the
run continues.  :meth:`describe` reports ``kernel="cuda"`` only when the
extension actually ran.

Added in HyperNix 0.73.1.
"""
from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any

import torch

from hypernix.optimizers.pressure_cooker_v7 import PressureCookerV7, _Bucket

__all__ = ["PressureCookerV7R", "V7R"]

_LOAD: dict[str, Any] = {"tried": False, "module": None, "reason": "not tried"}


def _source_path() -> Path:
    return (
        Path(__file__).resolve().parents[3]
        / "native" / "pressure-cooker-v7r" / "v7r_update.cu"
    )


def _load_extension() -> tuple[Any | None, str]:
    """Build/load the V7R kernels once; a failure is recorded, not raised."""
    if _LOAD["tried"]:
        return _LOAD["module"], _LOAD["reason"]
    _LOAD["tried"] = True
    source = _source_path()
    if not source.is_file():
        _LOAD["reason"] = f"native source missing at {source}"
        return None, _LOAD["reason"]
    if not torch.cuda.is_available():
        _LOAD["reason"] = "CUDA is not available"
        return None, _LOAD["reason"]
    try:
        from torch.utils.cpp_extension import load

        module = load(
            name="hypernix_v7r",
            sources=[str(source)],
            extra_cuda_cflags=[
                "-O3",
                "--use_fast_math",
                "-gencode=arch=compute_60,code=sm_60",
                "-gencode=arch=compute_61,code=sm_61",
                "-gencode=arch=compute_70,code=sm_70",
                "-gencode=arch=compute_80,code=sm_80",
                "-gencode=arch=compute_86,code=sm_86",
                "-gencode=arch=compute_89,code=sm_89",
            ],
            verbose=False,
        )
    except Exception as exc:  # noqa: BLE001 - missing nvcc must not kill training
        _LOAD["reason"] = f"build failed: {exc.__class__.__name__}: {exc}"
        return None, _LOAD["reason"]
    _LOAD["module"] = module
    _LOAD["reason"] = "loaded"
    return module, "loaded"


class PressureCookerV7R(PressureCookerV7):
    """V7 with the momentum and parameter updates fused in CUDA.

    Args:
        params: Parameters or param-group dicts.
        cuda: ``True`` (default) to use the extension when it applies,
            ``False`` to stay on V7's foreach path.
        **kwargs: Everything :class:`PressureCookerV7` takes.
    """

    variant = "cuda"
    lineage = "V7"

    def __init__(self, params: Any, *, cuda: bool = True, **kwargs: Any) -> None:
        kwargs.setdefault("state_dtype", "fp32")
        super().__init__(params, **kwargs)
        self.cuda_kernel = bool(cuda)
        self.fallback_reasons: list[str] = []
        self._used_cuda = False
        self._on_cuda = any(
            p.device.type == "cuda" for g in self.param_groups for p in g["params"]
        )
        if not cuda:
            self.fallback_reasons.append("cuda kernel: turned off")
        elif not self._on_cuda:
            self.fallback_reasons.append("cuda kernel: no CUDA parameters")
        if self.state_dtype != "fp32":
            self.fallback_reasons.append(
                f"cuda kernel: state_dtype={self.state_dtype!r}, the kernels are FP32"
            )
        if self.factored:
            self.fallback_reasons.append("cuda kernel: factored statistics are not in the kernel")
        if self.diffusion:
            self.fallback_reasons.append("cuda kernel: diffusion is not in the kernel")

    # -- dispatch -------------------------------------------------------------

    def _module(self) -> Any | None:
        if not self.cuda_kernel or not self._on_cuda:
            return None
        module, reason = _load_extension()
        if module is None and reason not in self.fallback_reasons:
            self.fallback_reasons.append(f"cuda kernel: {reason}")
            warnings.warn(f"V7R could not load its CUDA kernels ({reason}); using V7's "
                          "foreach path for this run.", RuntimeWarning, stacklevel=2)
        return module

    def _can_cuda(self, bucket: _Bucket) -> bool:
        if self._module() is None:
            return False
        if self.state_dtype != "fp32" or bucket.has_factored:
            return False
        if self.diffusion and self._osc_host > 1e-4:
            return False
        for p in bucket.params:
            if p.device.type != "cuda" or not p.is_contiguous():
                return False
            if p.grad is None or p.grad.device != p.device:
                return False
            if p.dtype not in (torch.float32, torch.float16, torch.bfloat16):
                return False
            mom = self.state[p].get("momentum")
            if mom is None or mom.dtype != torch.float32 or not mom.is_contiguous():
                return False
        return True

    # -- one bucket -----------------------------------------------------------

    def _step_bucket(self, bucket: _Bucket, measure: bool,
                     raw_gnorm: torch.Tensor | None) -> list[torch.Tensor]:
        module = self._module()
        if module is None or not self._can_cuda(bucket):
            return super()._step_bucket(bucket, measure, raw_gnorm)
        self._used_cuda = True

        group = bucket.group
        lr, wd = group["lr"], group["weight_decay"]
        params = bucket.params
        grads = [p.grad for p in params]  # type: ignore[misc]
        eps = self.eps

        need_gnorm = (self.clip_norm is not None
                      or (self.adaptive_pressure and self.spike_power > 0) or measure)
        gnorm = None if not need_gnorm else (
            raw_gnorm if raw_gnorm is not None else self._norms(grads)
        )

        gscale = None
        if gnorm is not None and (self.clip_norm is not None
                                  or (self.adaptive_pressure and self.spike_power > 0)):
            gscale = torch.ones_like(gnorm)
            if self.adaptive_pressure and self.spike_power > 0:
                seeded = torch.where(bucket.gnorm_ema > 0, bucket.gnorm_ema, gnorm)
                ratio = (gnorm / seeded.clamp_min(eps)).clamp_min(1.0)
                gscale = gscale * ratio.pow(-self.spike_power)
                bucket.gnorm_ema = torch.where(
                    torch.isfinite(gnorm), 0.9 * seeded + 0.1 * gnorm, bucket.gnorm_ema)
            if self.clip_norm is not None and self._clip_total is not None:
                gscale = gscale * (self.clip_norm / self._clip_total.clamp_min(eps)).clamp(max=1.0)

        beta_t = None
        if self.stability and self.momentum_damping > 0:
            osc = (-bucket.score).clamp_min(0.0)
            beta_t = self.momentum_beta * (1.0 - self.momentum_damping * osc)

        moms = [self.state[p]["momentum"] for p in params]
        device = params[0].device
        module.v7r_momentum(
            params, grads, moms,
            beta_t if beta_t is not None else torch.empty(0, device=device),
            gscale if gscale is not None else torch.empty(0, device=device),
            float(self.momentum_beta), float(1.0 - self.momentum_beta),
        )

        if measure:
            self._measure(bucket, grads, moms,
                          gnorm if gnorm is not None else self._norms(grads))

        decay = 1.0
        if wd != 0.0:
            factor = 1.0 - lr * wd
            if self.lazy_weight_decay:
                bucket.decay_acc *= factor
                if measure:
                    factor, bucket.decay_acc = bucket.decay_acc, 1.0
                else:
                    factor = 1.0
            decay = factor

        correction = 1.0 - self.momentum_beta ** (self._global_step + 1)
        eff_lr = lr / max(correction, eps)
        module.v7r_apply(params, moms, bucket.coef.float(), float(decay), float(eff_lr))

        if self.ema_decay is not None:
            emas = [self.state[p]["ema"] for p in params]
            if self._foreach_ok(emas):
                torch._foreach_lerp_(emas, params, 1.0 - self.ema_decay)
            else:
                for e, p in zip(emas, params, strict=True):
                    e.lerp_(p, 1.0 - self.ema_decay)

        return [bucket.score.mean(), bucket.pressure.mean(), bucket.trust.mean()]

    def _kernel_name(self) -> str:
        if self._used_cuda:
            return "cuda"
        return super()._kernel_name()

    def describe(self) -> dict[str, Any]:
        base = super().describe()
        base["cuda_kernel"] = self._used_cuda
        base["cuda_loaded"] = _LOAD["module"] is not None
        base["cuda_reason"] = _LOAD["reason"]
        base["fallback_reasons"] = list(self.fallback_reasons)
        return base


V7R = PressureCookerV7R
