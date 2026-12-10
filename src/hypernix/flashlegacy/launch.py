"""hypernix.flashlegacy.launch — the host side of each kernel call.

Allocating the outputs, building the tile schedule and the parameter block,
and finishing what the kernel leaves to the host (``D = rowsum(dO * O)``
before the backward pass, summing a grouped head's key/value gradients
after it). It takes a *launcher* — anything with
``launch(name, grid, threads, smem, params)`` — so the same code drives the
GPU (:class:`hypernix.flashlegacy.runtime.Module`) and, in the tests, the
CPU emulator of the very same kernels.
"""
from __future__ import annotations

import math
from typing import Protocol

import torch

from . import abi
from .reference import doc_starts

__all__ = ["Launcher", "attention_forward", "attention_backward", "canon_forward", "check_inputs"]


class Launcher(Protocol):
    def launch(self, name: str, grid: tuple[int, int], threads: int, smem: int,
               params: object) -> None: ...


def check_inputs(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                 cu_seqlens: torch.Tensor) -> None:
    """Raise ``ValueError`` for anything the kernels do not take."""
    if q.dim() != 3 or k.dim() != 3 or v.dim() != 3:
        raise ValueError("q, k and v are [tokens, heads, head_dim]")
    if q.shape[-1] not in abi.HEAD_DIMS or v.shape[-1] != q.shape[-1]:
        raise ValueError(f"the kernels take head_dim in {abi.HEAD_DIMS}, not {q.shape[-1]}")
    if q.shape[1] % k.shape[1] or k.shape != v.shape or k.shape[0] != q.shape[0]:
        raise ValueError("k and v need the same shape, and query heads a multiple of theirs")
    if cu_seqlens.dtype != torch.int32 or cu_seqlens.dim() != 1:
        raise ValueError("cu_seqlens is a 1-D int32 tensor")
    if q.dtype not in (torch.float16, torch.float32) or k.dtype != q.dtype or v.dtype != q.dtype:
        raise ValueError("q, k and v are all float16 or all float32")


def _i32(values: list[int], device: torch.device) -> torch.Tensor:
    return torch.tensor(values, dtype=torch.int32, device=device)


def attention_forward(launcher: Launcher, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                      cu_seqlens: torch.Tensor, *, causal: bool = True,
                      scale: float | None = None, int8: bool = False,
                      q_scale: torch.Tensor | None = None, k_scale: torch.Tensor | None = None,
                      window: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    """``(out [T, H, D], lse [H, T] fp32)``. With ``int8``, q and k are the
    packed int8 values and per-row scales of
    :func:`hypernix.flashlegacy.reference.quantize_int8_rows`. ``window`` > 0
    (causal only): each query sees itself and the ``window - 1`` keys before it."""
    if window and not causal:
        raise ValueError("a sliding window needs causal attention")
    total, heads = q.shape[0], q.shape[1]
    dim = v.shape[-1]
    shape = abi.FWD[dim]
    docs, q0s = abi.fwd_tiles(cu_seqlens, shape.br)
    device = v.device
    out = torch.empty(total, heads, dim, dtype=v.dtype, device=device)
    lse = torch.empty(heads, total, dtype=torch.float32, device=device)
    if not docs:
        return out, lse
    tile_doc, tile_q0 = _i32(docs, device), _i32(q0s, device)
    q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
    cu = cu_seqlens.to(device).contiguous()
    scale = 1.0 / math.sqrt(dim) if scale is None else scale
    qs = q_scale.contiguous() if int8 and q_scale is not None else None
    ks = k_scale.contiguous() if int8 and k_scale is not None else None
    if int8 and (qs is None or ks is None):
        raise ValueError("the int8 path needs q_scale and k_scale")
    params = abi.FwdParams(q.data_ptr(), k.data_ptr(), v.data_ptr(), out.data_ptr(),
                           lse.data_ptr(), cu.data_ptr(), tile_doc.data_ptr(),
                           tile_q0.data_ptr(), qs.data_ptr() if qs is not None else None,
                           ks.data_ptr() if ks is not None else None,
                           scale * math.log2(math.e), heads, k.shape[1], total, int(causal),
                           max(0, int(window)))
    launcher.launch(abi.fwd_kernel(dim, v.dtype, int8), (len(docs), heads), shape.threads,
                    abi.fwd_smem_bytes(dim, int8), params)
    return out, lse


def attention_backward(launcher: Launcher, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                       out: torch.Tensor, dout: torch.Tensor, lse: torch.Tensor,
                       cu_seqlens: torch.Tensor, *, causal: bool = True,
                       scale: float | None = None, window: int = 0
                       ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``(dq, dk, dv)`` in fp32, dk and dv in k's head count."""
    total, heads, dim = q.shape
    kv_heads = k.shape[1]
    shape = abi.BWD[dim]
    device = q.device
    dq = torch.zeros(total, heads, dim, dtype=torch.float32, device=device)
    dk = torch.zeros(total, heads, dim, dtype=torch.float32, device=device)
    dv = torch.zeros(total, heads, dim, dtype=torch.float32, device=device)
    docs, k0s = abi.bwd_tiles(cu_seqlens, shape.bc)
    if docs:
        tile_doc, tile_k0 = _i32(docs, device), _i32(k0s, device)
        q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
        dout = dout.to(q.dtype).contiguous()
        # D = rowsum(dO * O), outside the kernel (the paper measured inside as 68% slower).
        dvec = (dout.float() * out.float()).sum(-1).t().contiguous()
        cu = cu_seqlens.to(device).contiguous()
        scale = 1.0 / math.sqrt(dim) if scale is None else scale
        params = abi.BwdParams(q.data_ptr(), k.data_ptr(), v.data_ptr(), dout.data_ptr(),
                               lse.contiguous().data_ptr(), dvec.data_ptr(), dq.data_ptr(),
                               dk.data_ptr(), dv.data_ptr(), cu.data_ptr(), tile_doc.data_ptr(),
                               tile_k0.data_ptr(), scale, scale * math.log2(math.e), heads,
                               kv_heads, total, int(causal), max(0, int(window)), 0)
        launcher.launch(abi.bwd_kernel(dim, q.dtype), (len(docs), heads), shape.threads,
                        abi.bwd_smem_bytes(dim), params)
    groups = heads // kv_heads
    dk = dk.view(total, kv_heads, groups, dim).sum(2)
    dv = dv.view(total, kv_heads, groups, dim).sum(2)
    return dq, dk, dv


def canon_forward(launcher: Launcher, qkv: torch.Tensor, weight: torch.Tensor,
                  cu_seqlens: torch.Tensor, *, rope_base: float = 10000.0,
                  residual: bool = True, rope: bool = True, blocks: int | None = None,
                  threads: int = 256) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    total, three, heads, dim = qkv.shape
    if three != 3 or dim % 2:
        raise ValueError("qkv is [tokens, 3, heads, head_dim] with an even head_dim")
    device = qkv.device
    qkv = qkv.contiguous()
    weight = weight.to(device=device, dtype=torch.float32).contiguous()
    starts = doc_starts(cu_seqlens, total).to(device)
    q = torch.empty(total, heads, dim, dtype=qkv.dtype, device=device)
    k = torch.empty_like(q)
    v = torch.empty_like(q)
    work = total * 3 * heads * (dim // 2)
    if work:
        if blocks is None:
            blocks = max(1, min((work + threads - 1) // threads, 65535))
        params = abi.CanonParams(qkv.data_ptr(), weight.data_ptr(), starts.data_ptr(),
                                 q.data_ptr(), k.data_ptr(), v.data_ptr(), None,
                                 math.log2(rope_base), total, heads, dim, int(residual),
                                 int(rope))
        launcher.launch(abi.canon_kernel(qkv.dtype), (blocks, 1), threads, 0, params)
    return q, k, v
