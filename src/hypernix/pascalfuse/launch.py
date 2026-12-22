"""hypernix.pascalfuse.launch — the host side of each kernel call.

Each function takes a *launcher* (anything with ``launch(name, grid,
threads, smem, params)``), so the same code drives the GPU
(:class:`hypernix.flashlegacy.runtime.Module`) and, in the tests, the CPU
emulator of the same kernels. Inputs are float32 and made contiguous here.
"""
from __future__ import annotations

from typing import Protocol

import torch

from . import abi

__all__ = ["Launcher", "rmsnorm_fwd", "rmsnorm_bwd", "swiglu_fwd", "swiglu_bwd", "ce_rows", "kda_step"]

_REDUCE_SMEM = 32 * 4      # pk_block_reduce's scratch
_MAX_GRID = 65535


class Launcher(Protocol):
    def launch(self, name: str, grid: tuple[int, int], threads: int, smem: int,
               params: object) -> None: ...


def _f32(t: torch.Tensor) -> torch.Tensor:
    if t.dtype != torch.float32:
        raise ValueError("the pascalfuse kernels take float32")
    return t.contiguous()


def _rows(n: int, launcher: Launcher, name: str, threads: int, smem: int, make) -> None:
    """Launch one block per row, in slices of at most 65535 rows (the grid's x limit on sm_61)."""
    for start in range(0, n, _MAX_GRID):
        count = min(_MAX_GRID, n - start)
        launcher.launch(name, (count, 1), threads, smem, make(start, count))


def rmsnorm_fwd(launcher: Launcher, x: torch.Tensor, weight: torch.Tensor, eps: float,
                scale: float = 1.0) -> tuple[torch.Tensor, torch.Tensor]:
    """``(y, rstd)`` for x of shape ``(rows, D)``."""
    x, weight = _f32(x), _f32(weight)
    rows, D = x.shape
    y = torch.empty_like(x)
    rstd = torch.empty(rows, dtype=torch.float32, device=x.device)
    threads = abi.block_threads(D)
    es = x.element_size()

    def make(start: int, count: int) -> abi.PkParams:
        return abi.params([x.data_ptr() + start * D * es, weight.data_ptr(), y.data_ptr() + start * D * es,
                           rstd.data_ptr() + start * es], [eps, scale], [count, D])
    if rows:
        _rows(rows, launcher, "pk_rmsnorm_fwd", threads, _REDUCE_SMEM, make)
    return y, rstd


def rmsnorm_bwd(launcher: Launcher, x: torch.Tensor, weight: torch.Tensor, dy: torch.Tensor,
                rstd: torch.Tensor, scale: float = 1.0) -> torch.Tensor:
    x, weight, dy, rstd = _f32(x), _f32(weight), _f32(dy), _f32(rstd)
    rows, D = x.shape
    dx = torch.empty_like(x)
    threads = abi.block_threads(D)
    es = x.element_size()

    def make(start: int, count: int) -> abi.PkParams:
        off = start * D * es
        return abi.params([x.data_ptr() + off, weight.data_ptr(), dy.data_ptr() + off,
                           rstd.data_ptr() + start * es, dx.data_ptr() + off], [scale], [count, D])
    if rows:
        _rows(rows, launcher, "pk_rmsnorm_bwd", threads, _REDUCE_SMEM, make)
    return dx


def _grid(n: int, threads: int = 256) -> tuple[int, int]:
    return (max(1, min((n + threads - 1) // threads, 4096)), 1)


def swiglu_fwd(launcher: Launcher, gate: torch.Tensor, up: torch.Tensor,
               blocks: int | None = None, threads: int = 256) -> torch.Tensor:
    gate, up = _f32(gate), _f32(up)
    y = torch.empty_like(gate)
    n = gate.numel()
    if n:
        grid = (blocks, 1) if blocks else _grid(n, threads)
        # n as rows * cols in two ints, so tensors past 2**31 elements still count right
        cols = gate.shape[-1]
        launcher.launch("pk_swiglu_fwd", grid, threads, 0,
                        abi.params([gate.data_ptr(), up.data_ptr(), y.data_ptr()], [], [n // cols, cols]))
    return y


def swiglu_bwd(launcher: Launcher, gate: torch.Tensor, up: torch.Tensor, dy: torch.Tensor,
               blocks: int | None = None, threads: int = 256) -> tuple[torch.Tensor, torch.Tensor]:
    gate, up, dy = _f32(gate), _f32(up), _f32(dy)
    dg, du = torch.empty_like(gate), torch.empty_like(up)
    n = gate.numel()
    if n:
        grid = (blocks, 1) if blocks else _grid(n, threads)
        cols = gate.shape[-1]
        launcher.launch("pk_swiglu_bwd", grid, threads, 0,
                        abi.params([gate.data_ptr(), up.data_ptr(), dy.data_ptr(), dg.data_ptr(), du.data_ptr()],
                                   [], [n // cols, cols]))
    return dg, du


def ce_rows(launcher: Launcher, logits: torch.Tensor, targets: torch.Tensor, grad_scale: float,
            z_loss: float = 0.0, ignore_index: int = -100) -> tuple[torch.Tensor, torch.Tensor]:
    """``(loss per row, lse per row)``; *logits* (float32, contiguous) is overwritten by d(loss)/d(logits)."""
    if logits.dtype != torch.float32 or not logits.is_contiguous():
        raise ValueError("ce_rows overwrites its logits: pass a contiguous float32 tensor")
    rows, V = logits.shape
    tgt = targets.to(torch.int32).contiguous()
    loss = torch.empty(rows, dtype=torch.float32, device=logits.device)
    lse = torch.empty_like(loss)
    threads = abi.block_threads(V)
    es = 4

    def make(start: int, count: int) -> abi.PkParams:
        return abi.params([logits.data_ptr() + start * V * es, tgt.data_ptr() + start * es,
                           loss.data_ptr() + start * es, lse.data_ptr() + start * es],
                          [grad_scale, z_loss], [count, V, ignore_index])
    if rows:
        _rows(rows, launcher, "pk_ce_rows", threads, _REDUCE_SMEM, make)
    return loss, lse


def kda_step(launcher: Launcher, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, g: torch.Tensor,
             b: torch.Tensor, w: torch.Tensor, S: torch.Tensor) -> torch.Tensor:
    """One KDA+ step. q, k, g, b: ``(BH, dk)``; v, w: ``(BH, dv)``; S ``(BH, dk, dv)`` is updated in place.
    Returns o ``(BH, dv)``."""
    q, k, v, g, b, w = (_f32(t) for t in (q, k, v, g, b, w))
    if S.dtype != torch.float32 or not S.is_contiguous():
        raise ValueError("kda_step updates S in place: pass a contiguous float32 tensor")
    BH, dk = k.shape
    dv = v.shape[-1]
    if dv > 1024:
        raise ValueError("kda_step takes at most 1024 value columns")
    o = torch.empty(BH, dv, dtype=torch.float32, device=v.device)
    threads = abi.block_threads(dv, cap=1024)
    if BH:
        launcher.launch("pk_kda_step", (BH, 1), threads, 4 * dk * 4,
                        abi.params([q.data_ptr(), k.data_ptr(), g.data_ptr(), b.data_ptr(), v.data_ptr(),
                                    w.data_ptr(), S.data_ptr(), o.data_ptr()], [], [BH, dk, dv]))
    return o
