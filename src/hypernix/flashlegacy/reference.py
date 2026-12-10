"""hypernix.flashlegacy.reference — the same mathematics in plain PyTorch.

Each function here is what a kernel in ``csrc/flashlegacy.cu`` computes,
written to be obviously right rather than fast. They are the path everything
takes on a CPU or on a GPU whose kernels are not built or not verified, the
yardstick :mod:`hypernix.flashlegacy.kernels` verifies a build against, and
what the tests compare the kernels with.

Layouts (``T`` is the total number of tokens of the packed batch):

* q ``[T, H, D]``, k and v ``[T, Hk, D]`` with ``H % Hk == 0`` (MHA, GQA, MQA);
* ``cu_seqlens`` ``[B + 1]`` int32: document ``b`` is tokens
  ``cu_seqlens[b]:cu_seqlens[b + 1]``, and attention never crosses it;
* qkv ``[T, 3, H, D]`` for Canon + RoPE, its weight ``[3, H * D, 3]`` with tap
  0 on ``x[t]``, 1 on ``x[t-1]``, 2 on ``x[t-2]``.
"""
from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn.functional as F

__all__ = ["attention", "attention_lse", "canon_rope", "doc_starts", "hadamard",
           "quantize_int8_rows", "attention_int8", "lm_head_loss"]


def _docs(cu_seqlens: torch.Tensor) -> list[tuple[int, int]]:
    cu = cu_seqlens.detach().to("cpu", torch.int64).tolist()
    return [(cu[i], cu[i + 1]) for i in range(len(cu) - 1)]


def attention_lse(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                  cu_seqlens: torch.Tensor, *, causal: bool = True,
                  scale: float | None = None, window: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    """``(out, lse)``: out ``[T, H, D]`` in q's dtype, lse ``[H, T]`` fp32 (natural
    log), computed in fp32 one document at a time. ``window`` > 0: each query
    sees itself and the ``window - 1`` keys before it (HyperNix0xV4's SWA)."""
    total, heads, dim = q.shape
    groups = heads // k.shape[1]
    scale = 1.0 / math.sqrt(dim) if scale is None else scale
    out = torch.zeros(total, heads, dim, dtype=torch.float32, device=q.device)
    lse = torch.full((heads, total), -math.inf, dtype=torch.float32, device=q.device)
    for start, end in _docs(cu_seqlens):
        if end <= start:
            continue
        qd = q[start:end].float().transpose(0, 1)                         # [H, n, D]
        kd = k[start:end].float().transpose(0, 1).repeat_interleave(groups, 0)
        vd = v[start:end].float().transpose(0, 1).repeat_interleave(groups, 0)
        scores = qd @ kd.transpose(1, 2) * scale                          # [H, n, n]
        if causal:
            n = end - start
            mask = _window_mask(n, window, q.device)
            scores = scores.masked_fill(mask, -math.inf)
        doc_lse = torch.logsumexp(scores, dim=-1)                         # [H, n]
        out[start:end] = (torch.softmax(scores, dim=-1) @ vd).transpose(0, 1)
        lse[:, start:end] = doc_lse
    return out.to(q.dtype), lse


def _window_mask(n: int, window: int, device: Any) -> torch.Tensor:
    """True where a score is masked: a later key, or (window > 0) one at least window back."""
    ones = torch.ones(n, n, dtype=torch.bool, device=device)
    mask = ones.triu(1)
    if window and window > 0:
        mask |= ones.tril(-window)
    return mask


def attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, cu_seqlens: torch.Tensor,
              *, causal: bool = True, scale: float | None = None, window: int = 0) -> torch.Tensor:
    """Varlen attention with autograd, through PyTorch's own SDPA per document."""
    total, heads, dim = q.shape
    groups = heads // k.shape[1]
    outs = []
    for start, end in _docs(cu_seqlens):
        qd = q[start:end].transpose(0, 1).unsqueeze(0)
        kd = k[start:end].transpose(0, 1).repeat_interleave(groups, 0).unsqueeze(0)
        vd = v[start:end].transpose(0, 1).repeat_interleave(groups, 0).unsqueeze(0)
        if causal and window and window > 0:
            keep = ~_window_mask(end - start, window, q.device)
            o = F.scaled_dot_product_attention(qd, kd, vd, attn_mask=keep, scale=scale)
        else:
            o = F.scaled_dot_product_attention(qd, kd, vd, is_causal=causal, scale=scale)
        outs.append(o.squeeze(0).transpose(0, 1))
    return torch.cat(outs, 0) if outs else q.new_zeros(q.shape)


def doc_starts(cu_seqlens: torch.Tensor, total: int) -> torch.Tensor:
    """``[T]`` int32: the index of the first token of each token's document."""
    cu = cu_seqlens.to(torch.int64)
    lengths = cu[1:] - cu[:-1]
    return torch.repeat_interleave(cu[:-1], lengths, output_size=total).to(torch.int32)


def canon_rope(qkv: torch.Tensor, weight: torch.Tensor, cu_seqlens: torch.Tensor, *,
               rope_base: float = 10000.0, residual: bool = True,
               rope: bool = True) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Canon (a depthwise causal 3-tap convolution over the sequence, zero
    across a document boundary) on q, k and v, then rotary embeddings on q and
    k with the position counted from each document's start. Rotary pairs are
    ``(i, i + D/2)``. With autograd."""
    total, three, heads, dim = qkv.shape
    x = qkv.float().reshape(total, 3, heads * dim)
    starts = doc_starts(cu_seqlens, total).to(qkv.device).long()
    idx = torch.arange(total, device=qkv.device)
    w = weight.float()                                                    # [3, HD, 3]
    y = x * w[:, :, 0].unsqueeze(0)
    if residual:
        y = y + x
    for tap in (1, 2):
        keep = (idx - tap >= starts).float().view(total, 1, 1)
        shifted = torch.zeros_like(x)
        shifted[tap:] = x[:-tap]
        y = y + shifted * keep * w[:, :, tap].unsqueeze(0)
    y = y.reshape(total, 3, heads, dim)
    q, k, v = y[:, 0], y[:, 1], y[:, 2]
    if rope:
        half = dim // 2
        pos = (idx - starts).float()
        inv = torch.exp2(-(2.0 * torch.arange(half, device=qkv.device, dtype=torch.float32) / dim)
                         * math.log2(rope_base))
        ang = pos[:, None] * inv[None, :]                                  # [T, D/2]
        cos, sin = ang.cos()[:, None, :], ang.sin()[:, None, :]

        def rot(t: torch.Tensor) -> torch.Tensor:
            a, b = t[..., :half], t[..., half:]
            return torch.cat([a * cos - b * sin, b * cos + a * sin], dim=-1)

        q, k = rot(q), rot(k)
    return q.to(qkv.dtype), k.to(qkv.dtype), v.to(qkv.dtype)


def hadamard(n: int, *, device: torch.device | str = "cpu") -> torch.Tensor:
    """The ``n x n`` orthonormal Hadamard matrix (Sylvester), ``n`` a power of 2.

    Rotating q and k by it leaves q·k unchanged and spreads a few large
    channels over all of them, so per-row int8 scales lose less; FlashAttention
    3 does the same before its fp8 matmul ("incoherent processing").
    """
    if n < 1 or n & (n - 1):
        raise ValueError(f"a Hadamard matrix needs a power of two, not {n}")
    h = torch.ones(1, 1, device=device)
    while h.shape[0] < n:
        h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
    return h / math.sqrt(n)


def quantize_int8_rows(x: torch.Tensor, *, rotate: bool = True
                       ) -> tuple[torch.Tensor, torch.Tensor]:
    """``(packed, scale)`` for the int8 attention path.

    x ``[T, H, D]`` becomes int8 with one fp32 scale per ``(token, head)``
    (``max|x| / 127``), after the Hadamard rotation unless ``rotate`` is false,
    and is packed four to an int32 ``[T, H, D/4]`` the way ``dp4a`` reads it
    (byte 0 is the lowest dimension).
    """
    xf = x.float()
    if rotate:
        xf = xf @ hadamard(x.shape[-1], device=x.device)
    scale = xf.abs().amax(dim=-1).clamp_min(1e-30) / 127.0
    q8 = torch.round(xf / scale.unsqueeze(-1)).clamp_(-127, 127).to(torch.int8)
    packed = q8.contiguous().view(torch.int32)
    return packed, scale.contiguous()


def attention_int8(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                   cu_seqlens: torch.Tensor, *, causal: bool = True,
                   scale: float | None = None, rotate: bool = True, window: int = 0
                   ) -> tuple[torch.Tensor, torch.Tensor]:
    """What the int8 forward computes: scores from the int8 q and k (rotated
    and per-row scaled), softmax and P·V in fp32. ``(out, lse)``."""
    qp, qs = quantize_int8_rows(q, rotate=rotate)
    kp, ks = quantize_int8_rows(k, rotate=rotate)
    out, lse = attention_int8_packed(qp, qs, kp, ks, v, cu_seqlens, causal=causal, scale=scale,
                                     dtype=torch.float32, window=window)
    return out.to(v.dtype), lse


def attention_int8_packed(q_packed: torch.Tensor, q_scale: torch.Tensor, k_packed: torch.Tensor,
                          k_scale: torch.Tensor, v: torch.Tensor, cu_seqlens: torch.Tensor, *,
                          causal: bool = True, scale: float | None = None,
                          dtype: torch.dtype = torch.float64, window: int = 0
                          ) -> tuple[torch.Tensor, torch.Tensor]:
    """Attention on int8 q and k that are already quantised: the very values a kernel gets.

    Checking a kernel against :func:`attention_int8` quantises twice -- once
    on the GPU for the kernel and once here -- and the Hadamard rotation
    before rounding is a float32 matmul that rounds differently on the two.
    One int8 value in 92,672 landing on the other side of a rounding step
    moved a 128-wide head's output by 1.14e-4, over the 1e-4 allowed, and a
    correct kernel was refused (``fl_fwd_d128_f32_i8`` on a GTX 1080). Given
    the kernel's own packed values, only the kernel's arithmetic is tested.
    """
    dim = q_packed.shape[-1] * 4
    qd = q_packed.view(torch.int8).to(dtype) * q_scale.to(dtype).unsqueeze(-1)
    kd = k_packed.view(torch.int8).to(dtype) * k_scale.to(dtype).unsqueeze(-1)
    return attention_lse(qd, kd, v.to(dtype), cu_seqlens, causal=causal,
                         scale=1.0 / math.sqrt(dim) if scale is None else scale, window=window)


def lm_head_loss(x: torch.Tensor, weight: torch.Tensor, labels: torch.Tensor, *,
                 ignore_index: int = -100) -> torch.Tensor:
    """Mean cross-entropy of ``x @ weight.T`` against ``labels``, materialising
    every logit: the baseline the chunked head is measured against."""
    logits = x.float() @ weight.float().t()
    return F.cross_entropy(logits, labels, ignore_index=ignore_index)
