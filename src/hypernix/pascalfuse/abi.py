"""hypernix.pascalfuse.abi — what the host and the kernels agree on.

Every kernel in ``csrc/pascalfuse.cu`` takes one :class:`PkParams` block by
value: eight pointers, four floats, eight ints. The ctypes mirror is here so
the GPU runtime and the CPU emulator in the tests use one copy.
"""
from __future__ import annotations

import ctypes
from pathlib import Path

__all__ = ["ABI", "SOURCE", "KERNELS", "PkParams", "params", "source_text", "block_threads"]

#: Bumped when a kernel's parameters or meaning change; part of the build key.
ABI = 1
SOURCE = Path(__file__).resolve().parent / "csrc" / "pascalfuse.cu"
KERNELS = ("pk_rmsnorm_fwd", "pk_rmsnorm_bwd", "pk_swiglu_fwd", "pk_swiglu_bwd", "pk_ce_rows", "pk_kda_step")


class PkParams(ctypes.Structure):
    _fields_ = [("p", ctypes.c_void_p * 8), ("f", ctypes.c_float * 4), ("i", ctypes.c_int * 8)]


def params(pointers: list[int | None], floats: list[float] = (), ints: list[int] = ()) -> PkParams:  # type: ignore[assignment]
    if len(pointers) > 8 or len(floats) > 4 or len(ints) > 8:
        raise ValueError("a PkParams block holds 8 pointers, 4 floats and 8 ints")
    out = PkParams()
    for n, ptr in enumerate(pointers):
        out.p[n] = ptr
    for n, value in enumerate(floats):
        out.f[n] = float(value)
    for n, value in enumerate(ints):
        out.i[n] = int(value)
    return out


def block_threads(width: int, cap: int = 256) -> int:
    """Threads for a one-row-per-block kernel: a multiple of 32, at most *cap*."""
    return max(32, min(cap, 32 * ((width + 31) // 32)))


def source_text() -> str:
    return SOURCE.read_text(encoding="utf-8")
