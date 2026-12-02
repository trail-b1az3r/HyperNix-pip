"""Fused attention with an architecture dispatcher.

Two implementations sit behind one function:

* **Triton** on SM 8.0 and newer.  A tiled, online-softmax causal
  attention kernel that keeps Q in registers and streams K/V in
  ``BLOCK_N`` tiles, using ``tl.dot`` so FP16/BF16 inputs map onto Tensor
  Cores.  It understands GQA/MQA (K/V are read with ``hq // group``).
* **Native CUDA** on Pascal (SM 6.0/6.1).  Pascal has no Tensor Cores, so
  the mirror kernel computes in FP32, exactly as
  :mod:`hypernix.system.pascal` says it should.  It is compiled on first
  use with ``sm_60``/``sm_61`` gencode flags; a machine without ``nvcc``
  or a matching toolchain records the failure and falls back instead of
  raising through a training run.

Everything else -- CPU, older/newer GPUs the kernels do not target,
non-half dtypes, packed varlen batches -- falls back to
:func:`hypernix.runtime.attention_backend.attention_forward`, i.e. SDPA
or the legacy FlashAttention package.

The Triton path's backward is SDPA: the forward kernel saves Q/K/V and
the backward recomputes attention with PyTorch's fused kernels.  That
keeps the module usable for training today without pretending the
backward is also hand-written; a future revision can add the tiled
backward without changing the dispatcher.

Added in HyperNix 0.73.1.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from hypernix.runtime.attention_backend import attention_forward

__all__ = [
    "FusedBackend",
    "backend_status",
    "fused_attention",
    "select_backend",
]

TRITON_MIN_SM = (8, 0)
PASCAL_SM = {(6, 0), (6, 1)}

_WARNED: set[str] = set()
_NATIVE: dict[str, Any] = {"tried": False, "module": None, "reason": "not tried"}

try:  # Triton is optional; importing this module must never require it.
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception as exc:  # noqa: BLE001 - any import failure means "absent"
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _HAS_TRITON = False
    _TRITON_IMPORT_ERROR = repr(exc)
else:
    _TRITON_IMPORT_ERROR = ""


def _warn_once(key: str, message: str) -> None:
    if key in _WARNED:
        return
    _WARNED.add(key)
    warnings.warn(message, RuntimeWarning, stacklevel=3)


def _capability(device: torch.device) -> tuple[int, int] | None:
    if device.type != "cuda":
        return None
    try:
        return tuple(torch.cuda.get_device_capability(device))  # type: ignore[return-value]
    except Exception:  # noqa: BLE001 - CPU-only torch, broken driver
        return None


@dataclass(frozen=True)
class FusedBackend:
    """The backend chosen for one call, and why."""

    name: str            # "triton" | "native" | "sdpa"
    reason: str
    capability: tuple[int, int] | None = None

    @property
    def fused(self) -> bool:
        return self.name in ("triton", "native")


def _native_source() -> Path:
    # src/hypernix/runtime/fused_attention.py -> repository root
    return Path(__file__).resolve().parents[3] / "native" / "fused-attention" / "attention_sm61.cu"


def _load_native() -> tuple[Any | None, str]:
    """Compile/load the Pascal extension once; never raise."""
    if _NATIVE["tried"]:
        return _NATIVE["module"], _NATIVE["reason"]
    _NATIVE["tried"] = True
    source = _native_source()
    if not source.is_file():
        _NATIVE["reason"] = f"native source missing at {source}"
        return None, _NATIVE["reason"]
    if not torch.cuda.is_available():
        _NATIVE["reason"] = "CUDA is not available"
        return None, _NATIVE["reason"]
    try:
        from torch.utils.cpp_extension import load

        module = load(
            name="hypernix_attn_sm61",
            sources=[str(source)],
            extra_cuda_cflags=[
                "-O3",
                "--use_fast_math",
                "-gencode=arch=compute_60,code=sm_60",
                "-gencode=arch=compute_61,code=sm_61",
            ],
            verbose=False,
        )
    except Exception as exc:  # noqa: BLE001 - a missing nvcc must not kill the run
        _NATIVE["reason"] = f"native build failed: {exc.__class__.__name__}: {exc}"
        return None, _NATIVE["reason"]
    _NATIVE["module"] = module
    _NATIVE["reason"] = "loaded"
    return module, "loaded"


def backend_status() -> dict[str, Any]:
    """What the dispatcher can use on this machine, without compiling."""
    capability = None
    if torch.cuda.is_available():
        try:
            capability = tuple(torch.cuda.get_device_capability(0))
        except Exception:  # noqa: BLE001
            capability = None
    return {
        "triton_importable": _HAS_TRITON,
        "triton_error": _TRITON_IMPORT_ERROR,
        "cuda": torch.cuda.is_available(),
        "capability": capability,
        "native_loaded": _NATIVE["module"] is not None,
        "native_reason": _NATIVE["reason"],
        "native_source": str(_native_source()),
    }


def select_backend(
    *,
    device: torch.device | str | None = None,
    dtype: torch.dtype | None = None,
    implementation: str | None = "auto",
    capability: tuple[int, int] | None = None,
) -> FusedBackend:
    """Pick a backend without touching a tensor.

    ``implementation`` may be ``"auto"``, ``"triton"``, ``"native"`` or
    ``"sdpa"``.  An explicit choice that this machine cannot honour falls
    back with a reason rather than raising.
    """
    name = (implementation or "auto").strip().lower()
    if name not in {"auto", "triton", "native", "sdpa", "flash", "flash_attn_legacy"}:
        raise ValueError(
            "fused attention implementation must be 'auto', 'triton', "
            f"'native' or 'sdpa', not {implementation!r}"
        )
    if name in {"sdpa", "flash", "flash_attn_legacy"}:
        return FusedBackend("sdpa", f"{name} requested")

    dev = torch.device(device) if device is not None else None
    if capability is None and dev is not None:
        capability = _capability(dev)
    half = dtype in (torch.float16, torch.bfloat16)

    if name in {"auto", "triton"}:
        if capability is not None and capability >= TRITON_MIN_SM and _HAS_TRITON and half:
            return FusedBackend("triton", "SM 8.0+ with Triton and half precision", capability)
        if name == "triton":
            reason = (
                f"triton requested but capability={capability}, "
                f"triton={_HAS_TRITON}, half={half}"
            )
            return FusedBackend("sdpa", reason, capability)

    if name in {"auto", "native"}:
        if capability in PASCAL_SM:
            module, reason = _load_native()
            if module is not None:
                return FusedBackend("native", "Pascal SM 6.x native mirror", capability)
            return FusedBackend("sdpa", f"Pascal but {reason}", capability)
        if name == "native":
            return FusedBackend("sdpa", f"native requested on capability={capability}", capability)

    return FusedBackend("sdpa", "no fused backend applies", capability)


if _HAS_TRITON:

    @triton.jit
    def _attn_fwd_kernel(
        Q, K, V, O,  # noqa: E741 - the attention papers' names
        sqb, sqh, sqt, sqd,
        skb, skh, skt, skd,
        svb, svh, svt, svd,
        sob, soh, sot, sod,
        T, scale,
        H: tl.constexpr, HKV: tl.constexpr,
        D: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
        CAUSAL: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_bh = tl.program_id(1)
        b = pid_bh // H
        hq = pid_bh % H
        group: tl.constexpr = H // HKV
        hkv = hq // group

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_d = tl.arange(0, D)
        # Contiguous head dimension: vectorised block loads.
        offs_d = tl.max_contiguous(tl.multiple_of(offs_d, D), D)
        q_ptrs = (
            Q + b * sqb + hq * sqh
            + offs_m[:, None] * sqt + offs_d[None, :] * sqd
        )
        q = tl.load(q_ptrs, mask=offs_m[:, None] < T, other=0.0)

        m_i = tl.full([BLOCK_M], float("-inf"), tl.float32)
        l_i = tl.zeros([BLOCK_M], tl.float32)
        acc = tl.zeros([BLOCK_M, D], tl.float32)

        if CAUSAL:
            hi = tl.cdiv((pid_m + 1) * BLOCK_M, BLOCK_N)
        else:
            hi = tl.cdiv(T, BLOCK_N)

        for start_n in range(0, hi * BLOCK_N, BLOCK_N):
            offs_n = start_n + tl.arange(0, BLOCK_N)
            offs_n = tl.max_contiguous(tl.multiple_of(offs_n, BLOCK_N), BLOCK_N)
            k_ptrs = (
                K + b * skb + hkv * skh
                + offs_n[:, None] * skt + offs_d[None, :] * skd
            )
            k = tl.load(k_ptrs, mask=offs_n[:, None] < T, other=0.0)
            qk = tl.dot(q, tl.trans(k)) * scale
            if CAUSAL:
                qk = tl.where(offs_m[:, None] >= offs_n[None, :], qk, float("-inf"))
            qk = tl.where(offs_n[None, :] < T, qk, float("-inf"))

            m_ij = tl.maximum(m_i, tl.max(qk, 1))
            p = tl.exp(qk - m_ij[:, None])
            alpha = tl.exp(m_i - m_ij)
            l_i = l_i * alpha + tl.sum(p, 1)
            acc = acc * alpha[:, None]

            v_ptrs = (
                V + b * svb + hkv * svh
                + offs_n[:, None] * svt + offs_d[None, :] * svd
            )
            v = tl.load(v_ptrs, mask=offs_n[:, None] < T, other=0.0)
            acc += tl.dot(p.to(v.dtype), v)
            m_i = m_ij

        acc = acc / l_i[:, None]
        o_ptrs = (
            O + b * sob + hq * soh
            + offs_m[:, None] * sot + offs_d[None, :] * sod
        )
        tl.store(o_ptrs, acc.to(O.dtype.element_ty), mask=offs_m[:, None] < T)


def _next_power_of_two(n: int) -> int:
    value = 1
    while value < n:
        value *= 2
    return value


class _TritonAttention(torch.autograd.Function):
    """Triton forward, SDPA recomputation for the backward."""

    @staticmethod
    def forward(ctx, q, k, v, causal, scale):
        B, H, T, D = q.shape
        HKV = k.shape[1]
        out = torch.empty_like(q)
        block_m = 64 if T >= 64 else max(16, _next_power_of_two(T))
        block_n = 64 if T >= 64 else max(16, _next_power_of_two(T))
        block_m = min(block_m, 128)
        block_n = min(block_n, 128)
        grid = (triton.cdiv(T, block_m), B * H)
        _attn_fwd_kernel[grid](
            q, k, v, out,
            *q.stride(), *k.stride(), *v.stride(), *out.stride(),
            T, float(scale),
            H=H, HKV=HKV, D=D,
            BLOCK_M=block_m, BLOCK_N=block_n,
            CAUSAL=bool(causal),
        )
        ctx.save_for_backward(q, k, v)
        ctx.causal = bool(causal)
        ctx.scale = float(scale)
        return out

    @staticmethod
    def backward(ctx, grad_out):
        q, k, v = ctx.saved_tensors
        group = q.shape[1] // k.shape[1]
        with torch.enable_grad():
            qq = q.detach().requires_grad_(True)
            kk = k.detach().repeat_interleave(group, dim=1).requires_grad_(True)
            vv = v.detach().repeat_interleave(group, dim=1).requires_grad_(True)
            out = F.scaled_dot_product_attention(
                qq, kk, vv, is_causal=ctx.causal, scale=ctx.scale,
            )
            gq, gk, gv = torch.autograd.grad(out, (qq, kk, vv), grad_out)
        if group > 1:
            gk = gk.reshape(gk.shape[0], k.shape[1], group, *gk.shape[2:]).sum(2)
            gv = gv.reshape(gv.shape[0], v.shape[1], group, *gv.shape[2:]).sum(2)
        return gq, gk, gv, None, None


def _triton_attention(q, k, v, *, causal: bool, scale: float) -> torch.Tensor:
    if not _HAS_TRITON:
        raise RuntimeError("the Triton kernel needs the triton package, which is not installed; "
                           "select_backend() falls back to SDPA without it")
    return _TritonAttention.apply(q, k, v, causal, scale)


def _native_attention(module, q, k, v, *, causal: bool, scale: float) -> torch.Tensor:
    # The mirror computes in FP32; convert in, convert out.
    original = q.dtype
    out = module.attention_forward(
        q.float(), k.float(), v.float(), bool(causal), float(scale),
    )
    return out.to(original)


def _expand_kv(k: torch.Tensor, v: torch.Tensor, heads: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Repeat K/V to ``heads`` for a backend that has no GQA support."""
    group = heads // k.shape[1]
    if group == 1:
        return k, v
    return (
        k.repeat_interleave(group, dim=1),
        v.repeat_interleave(group, dim=1),
    )


def fused_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    causal: bool = True,
    scale: float | None = None,
    implementation: str | None = "auto",
    cu_seqlens_q: torch.Tensor | None = None,
    cu_seqlens_k: torch.Tensor | None = None,
    max_seqlen_q: int | None = None,
    max_seqlen_k: int | None = None,
) -> torch.Tensor:
    """Attention in ``(B, H, T, D)`` with automatic backend dispatch.

    A packed batch (``cu_seqlens_*``) always goes to the varlen-capable
    SDPA/legacy path; the dense fused kernels do not take ``cu_seqlens``.
    """
    if scale is None:
        scale = q.shape[-1] ** -0.5
    if cu_seqlens_q is not None:
        k_sdpa, v_sdpa = _expand_kv(k, v, q.shape[1])
        return attention_forward(
            q, k_sdpa, v_sdpa, causal=causal, softmax_scale=scale,
            implementation="sdpa", cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_k=cu_seqlens_k, max_seqlen_q=max_seqlen_q,
            max_seqlen_k=max_seqlen_k,
        )
    if q.dim() != 4 or k.dim() != 4 or v.dim() != 4:
        raise ValueError("fused_attention expects (B, H, T, D) tensors")
    if q.shape[0] != k.shape[0] or q.shape[2:] != k.shape[2:]:
        raise ValueError("fused_attention q/k batch or sequence mismatch")

    backend = select_backend(
        device=q.device, dtype=q.dtype, implementation=implementation,
    )
    if backend.name == "triton":
        try:
            return _triton_attention(q.contiguous(), k.contiguous(), v.contiguous(),
                                     causal=causal, scale=scale)
        except Exception as exc:  # noqa: BLE001 - kernel failure must not kill the run
            _warn_once(
                f"triton-{type(exc).__name__}",
                f"fused Triton attention raised ({exc!r}); using SDPA.",
            )
    elif backend.name == "native":
        module, reason = _load_native()
        if module is not None:
            try:
                return _native_attention(module, q.contiguous(), k.contiguous(), v.contiguous(),
                                         causal=causal, scale=scale)
            except Exception as exc:  # noqa: BLE001
                _warn_once(
                    f"native-{type(exc).__name__}",
                    f"native Pascal attention raised ({exc!r}); using SDPA.",
                )
        else:
            _warn_once("native-missing", f"native Pascal attention unavailable ({reason}); using SDPA.")

    if implementation not in (None, "auto", "sdpa") and backend.name == "sdpa":
        _warn_once(
            f"fused-fallback-{implementation}",
            f"fused attention implementation={implementation!r} fell back to "
            f"SDPA ({backend.reason}).",
        )
    k_sdpa, v_sdpa = _expand_kv(k, v, q.shape[1])
    return attention_forward(
        q, k_sdpa, v_sdpa, causal=causal, softmax_scale=scale, implementation="sdpa",
    )
