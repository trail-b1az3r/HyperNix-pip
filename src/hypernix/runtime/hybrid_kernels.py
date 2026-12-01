"""Fused kernels for Qwen3.5-class hybrid models.

Qwen3.5 alternates full attention with a **Gated DeltaNet** linear-attention
block.  That block is three small kernels in a row:

* a depthwise causal ``conv1d`` over the packed token stream,
* the gated delta-rule recurrence, and
* a ``linear`` projection back to the model width.

The optional ``flash-attention-legacy`` package ships CUDA builds of the
first two (``causal_conv1d_fn`` and ``chunk_gated_delta_rule``).  This
module uses them when they are installed and numerically usable, and
otherwise runs a portable PyTorch implementation with exactly the same
semantics.  Nothing here imports CUDA at module load time.

``patch_linear`` is the Pascal escape hatch.  On an SM 6.0 P100 the
default FP16 matmul path is slower than an FP32 multiply with FP32
accumulation, so :func:`patch_linear` is available to route a projection
through FP32.  It is **opt-in**, refuses to run on anything that is not an
SM 6.0 device, and is a no-op elsewhere.

Added in HyperNix 0.73.1.
"""
from __future__ import annotations

import warnings
from typing import Any

import torch
import torch.nn.functional as F

from hypernix.runtime.attention_backend import legacy_ops

__all__ = [
    "causal_conv1d",
    "gated_delta_rule",
    "hybrid_kernels_available",
    "patch_linear",
]

_WARNED: set[str] = set()


def _warn_once(key: str, message: str) -> None:
    if key in _WARNED:
        return
    _WARNED.add(key)
    warnings.warn(message, RuntimeWarning, stacklevel=3)


def hybrid_kernels_available() -> dict[str, bool]:
    """Which optional hybrid entry points the legacy package provides."""
    ops = legacy_ops()
    return {
        "causal_conv1d": ops.causal_conv1d_fn is not None,
        "causal_conv1d_update": ops.causal_conv1d_update is not None,
        "gated_delta_rule": ops.chunk_gated_delta_rule is not None
        or ops.fused_chunk_gated_delta_rule is not None
        or ops.fused_recurrent_gated_delta_rule is not None,
        "linear": ops.linear is not None,
    }


# ---------------------------------------------------------------------------
# Causal depthwise conv1d
# ---------------------------------------------------------------------------

def _conv1d_torch(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    *,
    activation: str | None,
) -> torch.Tensor:
    """Depthwise causal conv1d, ``(B, D, T)`` in and out.

    ``weight`` is ``(D, 1, K)``.  Causal means the kernel only looks
    left: ``K - 1`` zeros are prepended so output ``t`` sees inputs
    ``t - K + 1 .. t``.
    """
    kernel = weight.shape[-1]
    padded = F.pad(x, (kernel - 1, 0))
    out = F.conv1d(padded, weight, bias, groups=weight.shape[0])
    if activation in ("silu", "swish"):
        out = F.silu(out)
    elif activation == "relu":
        out = F.relu(out)
    elif activation not in (None, "", "identity"):
        raise ValueError(f"unsupported conv1d activation {activation!r}")
    return out


def causal_conv1d(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    *,
    activation: str | None = "silu",
    implementation: str | None = "auto",
) -> torch.Tensor:
    """Causal depthwise convolution used by the Qwen3.5 linear-attention block.

    Args:
        x: ``(B, D, T)`` activations.
        weight: ``(D, 1, K)`` depthwise kernel.
        bias: optional ``(D,)``.
        activation: ``"silu"`` (default), ``"relu"`` or ``None``.
        implementation: ``"auto"``, ``"legacy"`` or ``"torch"``.

    The legacy kernel takes ``(B, D, T)`` and returns the same layout, so
    the two paths are drop-in replacements.
    """
    if x.dim() != 3:
        raise ValueError(f"causal_conv1d expects (B, D, T), got {tuple(x.shape)}")
    if weight.dim() == 2:  # (D, K) is a common way to store the kernel
        weight = weight.unsqueeze(1)
    if weight.dim() != 3 or weight.shape[1] != 1:
        raise ValueError(
            f"causal_conv1d weight must be (D, 1, K), got {tuple(weight.shape)}"
        )
    name = (implementation or "auto").lower()
    if name in ("auto", "legacy"):
        ops = legacy_ops()
        if ops.causal_conv1d_fn is not None:
            try:
                return ops.causal_conv1d_fn(
                    x, weight, bias, activation=activation,
                )
            except Exception as exc:  # noqa: BLE001 - fall back, never crash a run
                if name == "legacy":
                    raise
                _warn_once(
                    f"conv1d-{type(exc).__name__}",
                    f"causal_conv1d_fn raised ({exc!r}); using the PyTorch path.",
                )
        elif name == "legacy":
            raise RuntimeError(
                "causal_conv1d(implementation='legacy') needs the "
                "flash-attention-legacy package, which is not installed"
            )
    return _conv1d_torch(x, weight, bias, activation=activation)


# ---------------------------------------------------------------------------
# Gated delta rule
# ---------------------------------------------------------------------------

def _gated_delta_rule_torch(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    *,
    scale: float | None,
    initial_state: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reference gated delta-rule recurrence.

    Shapes follow the ``flash-linear-attention`` convention:

    * ``q``, ``k``: ``(B, T, H, K)``
    * ``v``: ``(B, T, H, V)``
    * ``g``: ``(B, T, H)`` log decay
    * ``beta``: ``(B, T, H)``

    The state is ``(B, H, K, V)``.  For each token::

        state = exp(g) * state + k (.) beta * (v - state^T k)
        out   = state^T q
    """
    B, T, H, K = q.shape
    V = v.shape[-1]
    state = (
        torch.zeros(B, H, K, V, device=q.device, dtype=torch.float32)
        if initial_state is None
        else initial_state.to(torch.float32)
    )
    qf, kf, vf = q.float(), k.float(), v.float()
    decay = g.float().exp()
    step_beta = beta.float()
    if scale is None:
        scale = K ** -0.5

    outputs = []
    for t in range(T):
        k_t = kf[:, t]                      # (B, H, K)
        v_t = vf[:, t]                      # (B, H, V)
        # (B, H, V)
        correction = torch.einsum("bhk,bhkv->bhv", k_t, state)
        delta = (v_t - correction) * step_beta[:, t, :, None]
        state = state * decay[:, t, :, None, None] + k_t.unsqueeze(-1) * delta.unsqueeze(-2)
        # (B, H, V)
        outputs.append(torch.einsum("bhk,bhkv->bhv", qf[:, t] * scale, state))

    out = torch.stack(outputs, dim=1)       # (B, T, H, V)
    return out.to(q.dtype), state.to(q.dtype)


def gated_delta_rule(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    *,
    scale: float | None = None,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    implementation: str | None = "auto",
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Chunked gated delta-rule attention.

    ``g`` is the per-token log decay and ``beta`` the per-token write
    strength.  The optional legacy kernels are tried first; the portable
    recurrence is the fallback and the reference the tests compare
    against.
    """
    if q.shape != k.shape:
        raise ValueError(f"q and k shapes differ: {tuple(q.shape)} vs {tuple(k.shape)}")
    if q.dim() != 4:
        raise ValueError(f"q must be (B, T, H, K), got {tuple(q.shape)}")
    name = (implementation or "auto").lower()
    if name in ("auto", "legacy"):
        ops = legacy_ops()
        fn = (
            ops.chunk_gated_delta_rule
            or ops.fused_chunk_gated_delta_rule
            or ops.fused_recurrent_gated_delta_rule
        )
        if fn is not None:
            try:
                result = fn(
                    q, k, v, g, beta,
                    scale=scale,
                    initial_state=initial_state,
                    output_final_state=output_final_state,
                )
                if isinstance(result, tuple):
                    return result
                return (result, None) if output_final_state else result
            except Exception as exc:  # noqa: BLE001 - portable fallback
                if name == "legacy":
                    raise
                _warn_once(
                    f"delta-{type(exc).__name__}",
                    f"gated delta-rule kernel raised ({exc!r}); using the "
                    "portable recurrence.",
                )
        elif name == "legacy":
            raise RuntimeError(
                "gated_delta_rule(implementation='legacy') needs the "
                "flash-attention-legacy package, which is not installed"
            )
    out, final_state = _gated_delta_rule_torch(
        q, k, v, g, beta, scale=scale, initial_state=initial_state,
    )
    return (out, final_state) if output_final_state else out


# ---------------------------------------------------------------------------
# P100 linear patch
# ---------------------------------------------------------------------------

def _device_capability(device: torch.device) -> tuple[int, int] | None:
    if device.type != "cuda":
        return None
    try:
        return tuple(torch.cuda.get_device_capability(device))  # type: ignore[return-value]
    except Exception:  # noqa: BLE001 - CPU-only builds and broken drivers
        return None


def patch_linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    *,
    enabled: bool = False,
) -> torch.Tensor:
    """``x @ weight.T + bias`` with a P100-specific FP32 compute path.

    Args:
        x: ``(..., in_features)``.
        weight: ``(out_features, in_features)``.
        bias: optional ``(out_features,)``.
        enabled: the opt-in switch.  When false this is plain ``F.linear``.

    On an SM 6.0 device with ``enabled=True`` the multiply is promoted to
    FP32 and the result cast back to the input dtype.  The P100 has no
    tensor cores; FP32 accumulation avoids the slow FP16 GEMM path.  On
    any other device, or when CUDA is unavailable, this is a transparent
    no-op so a recipe can leave it switched on.
    """
    if not enabled:
        return F.linear(x, weight, bias)
    capability = _device_capability(x.device)
    if capability != (6, 0):
        _warn_once(
            "patch-linear-device",
            "patch_linear is only active on SM 6.0 (P100); this device "
            f"reports {capability or 'no CUDA'}, so plain F.linear is used.",
        )
        return F.linear(x, weight, bias)
    out = F.linear(x.float(), weight.float(), bias.float() if bias is not None else None)
    return out.to(x.dtype)
