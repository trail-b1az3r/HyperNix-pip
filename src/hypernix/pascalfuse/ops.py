"""hypernix.pascalfuse.ops — the fused ops, with PyTorch's answer wherever there is no kernel.

Each op runs its sm_61 kernel only when :func:`hypernix.pascalfuse.kernels.available`
says that kernel was built and verified on this GPU, the tensors are float32 on
CUDA, and autograd can be served (the backward pass has a kernel too).
Everywhere else (CPU, fp16/bf16 autocast, unbuilt kernels) the same math runs in
PyTorch, so a model gives the same numbers on any machine.

* :func:`rms_norm` — ``x * rsqrt(mean(x²) + eps) * weight * scale``.
* :func:`swiglu` — ``silu(gate) * up``.
* :func:`linear_cross_entropy` — the LM head and the loss in chunks of tokens:
  the gradients of the hidden states and the head weight are computed in the
  forward pass, a chunk of logits at a time, so the ``(tokens, vocab)`` logits
  and probabilities never exist at once (the "chunked LM head" of LLMQ,
  arXiv:2512.15306). Optional z-loss (IMU-1, arXiv:2602.02522).
* :func:`kda_step` — one decoding step of the KDA+ recurrence, state in place.
"""
from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F

from . import launch

__all__ = ["rms_norm", "swiglu", "linear_cross_entropy", "kda_step", "kernel_for", "reference_kda_step"]


def kernel_for(name: str, *tensors: torch.Tensor) -> Any:
    """The verified module that runs *name* on these tensors' GPU, or None."""
    if not tensors or any(t.device.type != "cuda" or t.dtype != torch.float32 for t in tensors):
        return None
    if torch.is_autocast_enabled():
        return None
    try:
        from . import kernels
    except Exception:  # noqa: BLE001
        return None
    return kernels.available(name, tensors[0].device)


# ---------------------------------------------------------------------------
# RMSNorm
# ---------------------------------------------------------------------------

class _RMSNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, x: torch.Tensor, weight: torch.Tensor, eps: float, scale: float, mod: Any) -> torch.Tensor:
        shape = x.shape
        flat = x.reshape(-1, shape[-1]).contiguous()
        y, rstd = launch.rmsnorm_fwd(mod, flat, weight, eps, scale)
        ctx.save_for_backward(flat, weight, rstd)
        ctx.scale, ctx.mod = scale, mod
        return y.view(shape)

    @staticmethod
    def backward(ctx: Any, dy: torch.Tensor):  # type: ignore[override]
        flat, weight, rstd = ctx.saved_tensors
        dyf = dy.reshape(flat.shape).contiguous().float()
        dx = launch.rmsnorm_bwd(ctx.mod, flat, weight, dyf, rstd, ctx.scale)
        dw = (dyf * flat * rstd[:, None]).sum(0) * ctx.scale if weight.requires_grad else None
        return dx.view(dy.shape), dw, None, None, None


def _rms_torch(x: torch.Tensor, weight: torch.Tensor, eps: float, scale: float) -> torch.Tensor:
    dtype = x.dtype
    xf = x.float()
    y = (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)).to(dtype) * weight
    return y * scale if scale != 1.0 else y


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6, scale: float = 1.0) -> torch.Tensor:
    mod = kernel_for("pk_rmsnorm_fwd", x, weight)
    if mod is not None and "pk_rmsnorm_bwd" in mod.verified:
        return _RMSNorm.apply(x, weight, eps, scale, mod)
    return _rms_torch(x, weight, eps, scale)


# ---------------------------------------------------------------------------
# SwiGLU
# ---------------------------------------------------------------------------

class _SwiGLU(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, gate: torch.Tensor, up: torch.Tensor, mod: Any) -> torch.Tensor:
        gate, up = gate.contiguous(), up.contiguous()
        ctx.save_for_backward(gate, up)
        ctx.mod = mod
        return launch.swiglu_fwd(mod, gate, up)

    @staticmethod
    def backward(ctx: Any, dy: torch.Tensor):  # type: ignore[override]
        gate, up = ctx.saved_tensors
        dg, du = launch.swiglu_bwd(ctx.mod, gate, up, dy.contiguous().float())
        return dg, du, None


def swiglu(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    mod = kernel_for("pk_swiglu_fwd", gate, up)
    if mod is not None and "pk_swiglu_bwd" in mod.verified:
        return _SwiGLU.apply(gate, up, mod)
    return F.silu(gate) * up


# ---------------------------------------------------------------------------
# Chunked linear cross-entropy
# ---------------------------------------------------------------------------

def _ce_chunk_torch(logits: torch.Tensor, targets: torch.Tensor, scale: float, z_loss: float,
                    ignore_index: int) -> tuple[torch.Tensor, torch.Tensor]:
    """The kernel's contract in PyTorch: ``(loss per row, gradient of the summed scaled loss)``."""
    logits = logits.float()
    lse = torch.logsumexp(logits, dim=-1)
    valid = (targets != ignore_index) & (targets >= 0) & (targets < logits.shape[-1])
    safe = torch.where(valid, targets, torch.zeros_like(targets))
    picked = logits.gather(1, safe[:, None]).squeeze(1)
    loss = torch.where(valid, lse - picked + z_loss * lse * lse, torch.zeros_like(lse))
    p = torch.exp(logits - lse[:, None]) * (1 + 2 * z_loss * lse)[:, None]
    p.scatter_add_(1, safe[:, None], -torch.ones_like(p[:, :1]))
    grad = p * (valid.float() * scale)[:, None]
    return loss, grad


class _LinearCE(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, h: torch.Tensor, weight: torch.Tensor, targets: torch.Tensor, chunk: int,
                z_loss: float, ignore_index: int) -> torch.Tensor:
        N = h.shape[0]
        valid = int(((targets != ignore_index) & (targets >= 0)).sum())
        scale = 1.0 / max(1, valid)
        mod = kernel_for("pk_ce_rows", h.float(), weight.float())
        dh = torch.empty_like(h, dtype=torch.float32) if h.requires_grad else None
        dw = torch.zeros_like(weight, dtype=torch.float32) if weight.requires_grad else None
        total = h.new_zeros((), dtype=torch.float32)
        w32 = weight.float()
        for s in range(0, N, chunk):
            hc = h[s:s + chunk].float()
            tc = targets[s:s + chunk]
            logits = (hc @ w32.t()).contiguous()
            if mod is not None:
                loss, _ = launch.ce_rows(mod, logits, tc, scale, z_loss, ignore_index)
                grad = logits
            else:
                loss, grad = _ce_chunk_torch(logits, tc, scale, z_loss, ignore_index)
            total = total + loss.sum()
            if dh is not None:
                dh[s:s + chunk] = grad @ w32
            if dw is not None:
                dw.addmm_(grad.t(), hc)
        ctx.save_for_backward(*(t for t in (dh, dw) if t is not None))
        ctx.has = (dh is not None, dw is not None)
        ctx.dtypes = (h.dtype, weight.dtype)
        return total * scale

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor):  # type: ignore[override]
        saved = list(ctx.saved_tensors)
        dh = (saved.pop(0) * grad_out).to(ctx.dtypes[0]) if ctx.has[0] else None
        dw = (saved.pop(0) * grad_out).to(ctx.dtypes[1]) if ctx.has[1] else None
        return dh, dw, None, None, None, None


def linear_cross_entropy(h: torch.Tensor, weight: torch.Tensor, targets: torch.Tensor, *, chunk: int = 2048,
                         z_loss: float = 0.0, ignore_index: int = -100) -> torch.Tensor:
    """Mean cross-entropy of ``h @ weight.T`` against *targets*, never holding all the logits.

    h ``(..., d)``, weight ``(V, d)``, targets ``(...)``. Rows whose target is
    *ignore_index* count for nothing. The value is the mean over counted rows of
    ``lse - logit[target] + z_loss * lse²``."""
    d = h.shape[-1]
    return _LinearCE.apply(h.reshape(-1, d), weight, targets.reshape(-1), max(1, int(chunk)), float(z_loss),
                           int(ignore_index))


# ---------------------------------------------------------------------------
# KDA+ decoding step
# ---------------------------------------------------------------------------

def reference_kda_step(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, g: torch.Tensor, b: torch.Tensor,
                       w: torch.Tensor, S: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """``(o, S_new)`` for one token; q, k, g, b ``(..., dk)``, v, w ``(..., dv)``, S ``(..., dk, dv)``."""
    d = torch.exp(g)
    u = b.sqrt() * k
    r = torch.sqrt((1 - d * d).clamp(min=0)) * (k - u)
    z = w * v
    DS = d[..., None] * S
    a = torch.einsum("...k,...kv->...v", u, DS)
    S = DS - u[..., None] * a[..., None, :] + (u + r)[..., None] * z[..., None, :]
    return torch.einsum("...kv,...k->...v", S, q), S


def kda_step(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, g: torch.Tensor, b: torch.Tensor,
             w: torch.Tensor, S: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """One decoding step without autograd. On a verified GPU the state is updated in place."""
    mod = kernel_for("pk_kda_step", q, k, v, g, b, w, S)
    if mod is None or torch.is_grad_enabled() and any(t.requires_grad for t in (q, k, v, g, b, w)):
        return reference_kda_step(q, k, v, g, b, w, S)
    dk, dv = k.shape[-1], v.shape[-1]
    lead = k.shape[:-1]
    St = S.contiguous().view(-1, dk, dv)
    o = launch.kda_step(mod, q.reshape(-1, dk), k.reshape(-1, dk), v.reshape(-1, dv), g.reshape(-1, dk),
                        b.reshape(-1, dk), w.reshape(-1, dv), St)
    return o.view(*lead, dv), St.view(*lead, dk, dv)
