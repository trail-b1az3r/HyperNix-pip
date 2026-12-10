"""hypernix.flashlegacy.ops — the operations, on a verified kernel or the reference.

* :func:`attention` — varlen (packed) causal attention with autograd.
* :func:`canon_rope` — Canon convolution then rotary embeddings, with autograd.
* :func:`lm_head_loss` — cross-entropy over a vocabulary in row chunks, so the
  full ``[tokens, vocab]`` logit matrix never exists; exact, any device.

Each call uses a kernel only when :mod:`hypernix.flashlegacy.kernels` has
verified that kernel on this GPU, and the PyTorch reference otherwise, so the
same model code runs on a CPU, on an unbuilt GPU and on a built one. Pass
``backend="reference"`` to force the reference, ``"kernels"`` to require a
kernel (``RuntimeError`` if there is none).
"""
from __future__ import annotations

import torch

from . import abi, kernels, launch, reference

__all__ = ["attention", "canon_rope", "lm_head_loss", "backend_for"]


def backend_for(name: str, device: torch.device, backend: str):
    if backend not in ("auto", "kernels", "reference"):
        raise ValueError(f"backend is auto, kernels or reference, not {backend!r}")
    if backend == "reference":
        return None
    loaded = kernels.available(name, device)
    if loaded is None and backend == "kernels":
        raise RuntimeError(f"no verified {name} kernel on {device}: "
                           f"{kernels.status().get('reason', 'see `hnx flash status`')}")
    return loaded


class _KernelAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, cu_seqlens, causal, scale, fwd, bwd, window=0):
        out, lse = launch.attention_forward(fwd, q, k, v, cu_seqlens, causal=causal, scale=scale,
                                            window=window)
        ctx.save_for_backward(q, k, v, out, lse, cu_seqlens)
        ctx.causal, ctx.scale, ctx.bwd, ctx.window = causal, scale, bwd, window
        return out

    @staticmethod
    def backward(ctx, dout):
        q, k, v, out, lse, cu_seqlens = ctx.saved_tensors
        if ctx.bwd is None:
            # No verified backward kernel: recompute through the reference.
            with torch.enable_grad():
                qr, kr, vr = (t.detach().requires_grad_() for t in (q, k, v))
                ref = reference.attention(qr, kr, vr, cu_seqlens, causal=ctx.causal, scale=ctx.scale,
                                          window=ctx.window)
                dq, dk, dv = torch.autograd.grad(ref, (qr, kr, vr), dout)
            return dq, dk, dv, None, None, None, None, None, None
        dq, dk, dv = launch.attention_backward(ctx.bwd, q, k, v, out, dout, lse, cu_seqlens,
                                               causal=ctx.causal, scale=ctx.scale, window=ctx.window)
        return (dq.to(q.dtype), dk.to(k.dtype), dv.to(v.dtype), None, None, None, None, None, None)


def attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, cu_seqlens: torch.Tensor, *,
              causal: bool = True, scale: float | None = None, int8: bool = False,
              rotate: bool = True, backend: str = "auto", window: int = 0) -> torch.Tensor:
    """Attention over packed documents: q ``[T, H, D]``, k and v ``[T, Hk, D]``,
    ``cu_seqlens`` ``[B + 1]`` int32. Returns ``[T, H, D]`` in q's dtype.

    ``int8=True`` scores with int8 q and k (Hadamard-rotated unless
    ``rotate=False``, one scale per token and head), FlashAttention-3's
    low-precision idea on Pascal's dp4a. It is an approximation and forward
    only: it refuses inputs that need gradients.

    ``window`` > 0 (causal only) is a sliding window: each query sees itself
    and the ``window - 1`` keys before it, as HyperNix0xV4's sliding-window
    attention layers do. Kernels skip the key tiles wholly outside it.
    """
    if window and not causal:
        raise ValueError("a sliding window needs causal attention")
    launch.check_inputs(q, k, v, cu_seqlens)
    dim = q.shape[-1]
    if int8:
        if torch.is_grad_enabled() and (q.requires_grad or k.requires_grad or v.requires_grad):
            raise ValueError("the int8 attention path is forward only; use int8=False to train")
        fwd = backend_for(abi.fwd_kernel(dim, v.dtype, True), q.device, backend)
        if fwd is None:
            return reference.attention_int8(q, k, v, cu_seqlens, causal=causal, scale=scale,
                                            rotate=rotate, window=window)[0]
        qp, qs = reference.quantize_int8_rows(q, rotate=rotate)
        kp, ks = reference.quantize_int8_rows(k, rotate=rotate)
        return launch.attention_forward(fwd, qp, kp, v, cu_seqlens, causal=causal, scale=scale,
                                        int8=True, q_scale=qs, k_scale=ks, window=window)[0]
    fwd = backend_for(abi.fwd_kernel(dim, q.dtype), q.device, backend)
    if fwd is None:
        return reference.attention(q, k, v, cu_seqlens, causal=causal, scale=scale, window=window)
    bwd = kernels.available(abi.bwd_kernel(dim, q.dtype), q.device) if backend != "reference" else None
    return _KernelAttention.apply(q, k, v, cu_seqlens.to(torch.int32), causal, scale, fwd, bwd,
                                  int(window))


class _KernelCanon(torch.autograd.Function):
    @staticmethod
    def forward(ctx, qkv, weight, cu_seqlens, rope_base, residual, rope, fwd):
        ctx.save_for_backward(qkv, weight, cu_seqlens)
        ctx.args = (rope_base, residual, rope)
        return launch.canon_forward(fwd, qkv, weight, cu_seqlens, rope_base=rope_base,
                                    residual=residual, rope=rope)

    @staticmethod
    def backward(ctx, dq, dk, dv):
        # The paper fuses the forward only; the backward is elementwise work
        # PyTorch does well, recomputed through the reference.
        qkv, weight, cu_seqlens = ctx.saved_tensors
        rope_base, residual, rope = ctx.args
        with torch.enable_grad():
            x = qkv.detach().requires_grad_(ctx.needs_input_grad[0])
            w = weight.detach().requires_grad_(ctx.needs_input_grad[1])
            outs = reference.canon_rope(x, w, cu_seqlens, rope_base=rope_base, residual=residual,
                                        rope=rope)
            wanted = [t for t, need in ((x, ctx.needs_input_grad[0]), (w, ctx.needs_input_grad[1]))
                      if need]
            grads = iter(torch.autograd.grad(outs, wanted, (dq, dk, dv), allow_unused=True))
        gx = next(grads) if ctx.needs_input_grad[0] else None
        gw = next(grads) if ctx.needs_input_grad[1] else None
        return gx, gw, None, None, None, None, None


def canon_rope(qkv: torch.Tensor, weight: torch.Tensor, cu_seqlens: torch.Tensor, *,
               rope_base: float = 10000.0, residual: bool = True, rope: bool = True,
               backend: str = "auto") -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``(q, k, v)`` from the fused projection ``qkv`` ``[T, 3, H, D]``: Canon's
    causal 3-tap depthwise convolution (zero across documents; plus the input
    when ``residual``), then rotary embeddings on q and k with positions that
    restart at every document."""
    fwd = backend_for(abi.canon_kernel(qkv.dtype), qkv.device, backend) \
        if qkv.dtype in (torch.float16, torch.float32) else None
    if fwd is None:
        return reference.canon_rope(qkv, weight, cu_seqlens, rope_base=rope_base,
                                    residual=residual, rope=rope)
    return _KernelCanon.apply(qkv, weight, cu_seqlens.to(torch.int32), rope_base, residual, rope,
                              fwd)


class _ChunkedHead(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, labels, chunk, ignore_index, grad_enabled):
        n = x.shape[0]
        valid = labels != ignore_index
        count = int(valid.sum())
        want_dx = grad_enabled and ctx.needs_input_grad[0]
        want_dw = grad_enabled and ctx.needs_input_grad[1]
        dx = torch.zeros(x.shape, dtype=torch.float32, device=x.device) if want_dx else None
        dw = torch.zeros(weight.shape, dtype=torch.float32, device=x.device) if want_dw else None
        w32 = weight.float()
        total = torch.zeros((), dtype=torch.float64, device=x.device)
        for s in range(0, n, chunk):
            xc = x[s:s + chunk].float()
            yc = labels[s:s + chunk]
            vc = valid[s:s + chunk]
            logits = xc @ w32.t()                                     # [c, V], fp32
            lse = torch.logsumexp(logits, dim=-1)
            safe = torch.where(vc, yc, torch.zeros_like(yc))
            picked = logits.gather(1, safe.unsqueeze(1)).squeeze(1)
            total += ((lse - picked) * vc).sum().double()
            if want_dx or want_dw:
                grad = torch.softmax(logits, dim=-1)
                grad[torch.arange(grad.shape[0], device=x.device), safe] -= 1.0
                grad *= (vc.float() / max(count, 1)).unsqueeze(1)
                if want_dx:
                    dx[s:s + chunk] = grad @ w32
                if want_dw:
                    dw += grad.t() @ xc
            del logits
        ctx.save_for_backward(*(t for t in (dx, dw) if t is not None))
        ctx.has = (want_dx, want_dw)
        ctx.dtypes = (x.dtype, weight.dtype)
        return (total / max(count, 1)).to(torch.float32)

    @staticmethod
    def backward(ctx, grad_out):
        saved = iter(ctx.saved_tensors)
        dx = next(saved) * grad_out if ctx.has[0] else None
        dw = next(saved) * grad_out if ctx.has[1] else None
        return (dx.to(ctx.dtypes[0]) if dx is not None else None,
                dw.to(ctx.dtypes[1]) if dw is not None else None, None, None, None, None)


def lm_head_loss(x: torch.Tensor, weight: torch.Tensor, labels: torch.Tensor, *,
                 chunk_rows: int | None = None, ignore_index: int = -100) -> torch.Tensor:
    """Mean cross-entropy of ``x @ weight.T`` against ``labels``, ``chunk_rows``
    rows at a time (default: about 64 MiB of logits per chunk).

    The gradients are computed during the forward pass, chunk by chunk, in
    fp32 (dW is accumulated in fp32, never rounded to fp16), and kept for the
    backward: two buffers the size of x and of the weight instead of the full
    logit matrix. On a GTX 1080 fp16 matmuls run at 1/64 of fp32, so every
    GEMM here is fp32.
    """
    if x.dim() != 2 or labels.shape != x.shape[:1]:
        raise ValueError("x is [tokens, width] and labels [tokens]")
    if chunk_rows is None:
        chunk_rows = max(1, (64 << 20) // (4 * max(1, weight.shape[0])))
    if chunk_rows < 1:
        raise ValueError("chunk_rows must be at least 1")
    return _ChunkedHead.apply(x, weight, labels, int(chunk_rows), int(ignore_index),
                              torch.is_grad_enabled())

