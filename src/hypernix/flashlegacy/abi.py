"""hypernix.flashlegacy.abi — what the host and the kernels agree on.

The kernels' tile shapes, the shared memory each needs, the parameter blocks
as ctypes structures (the mirror of ``FwdParams``, ``BwdParams`` and
``CanonParams`` in ``csrc/flashlegacy.cu``), and the tile schedule. The
runtime that launches the kernels on a GPU and the emulator the tests run
them in both use this module, so there is one copy of each.
"""
from __future__ import annotations

import ctypes
from dataclasses import dataclass
from pathlib import Path

import torch

__all__ = ["ABI", "SOURCE", "HEAD_DIMS", "FwdShape", "BwdShape", "FWD", "BWD", "FwdParams",
           "BwdParams", "CanonParams", "fwd_kernel", "bwd_kernel", "canon_kernel",
           "fwd_smem_bytes", "bwd_smem_bytes", "fwd_tiles", "bwd_tiles", "source_text"]

#: Bumped when a parameter block or a kernel's meaning changes; part of the
#: build cache key.
ABI = 2   # 2: FwdParams/BwdParams carry a sliding window
SOURCE = Path(__file__).resolve().parent / "csrc" / "flashlegacy.cu"
HEAD_DIMS = (32, 64, 128)


@dataclass(frozen=True)
class FwdShape:
    br: int        # query rows per CTA
    bc: int        # keys per tile
    threads: int


@dataclass(frozen=True)
class BwdShape:
    bq: int        # query rows per tile
    bc: int        # keys per CTA
    threads: int


#: The FL_FWD / FL_BWD lines at the end of csrc/flashlegacy.cu.
FWD = {32: FwdShape(64, 32, 256), 64: FwdShape(64, 32, 256), 128: FwdShape(32, 16, 128)}
BWD = {32: BwdShape(32, 32, 128), 64: BwdShape(32, 32, 128), 128: BwdShape(16, 16, 64)}


def source_text() -> str:
    return SOURCE.read_text(encoding="utf-8")


def _dtype_tag(dtype: torch.dtype) -> str:
    if dtype == torch.float16:
        return "f16"
    if dtype == torch.float32:
        return "f32"
    raise ValueError(f"the kernels take float16 or float32, not {dtype}")


def fwd_kernel(head_dim: int, dtype: torch.dtype, int8: bool = False) -> str:
    return f"fl_fwd_d{head_dim}_{_dtype_tag(dtype)}" + ("_i8" if int8 else "")


def bwd_kernel(head_dim: int, dtype: torch.dtype) -> str:
    return f"fl_bwd_d{head_dim}_{_dtype_tag(dtype)}"


def canon_kernel(dtype: torch.dtype) -> str:
    return f"fl_canon_{_dtype_tag(dtype)}"


def fwd_smem_bytes(head_dim: int, int8: bool = False) -> int:
    """The layout at the top of ``fl_fwd``: sQ, sK, sV, sP, sKs (floats)."""
    s = FWD[head_dim]
    qp = (head_dim // 4 if int8 else head_dim) + 1
    floats = s.br * qp + s.bc * qp + s.bc * head_dim + s.br * (s.bc + 1) + s.bc
    return 4 * floats


def bwd_smem_bytes(head_dim: int) -> int:
    """The layout at the top of ``fl_bwd``: sK, sV, sQ, sO, sP, sS, sL, sDv."""
    s = BWD[head_dim]
    dp = head_dim + 1
    floats = 2 * s.bc * dp + 2 * s.bq * dp + 2 * s.bq * (s.bc + 1) + 2 * s.bq
    return 4 * floats


class FwdParams(ctypes.Structure):
    _fields_ = [("q", ctypes.c_void_p), ("k", ctypes.c_void_p), ("v", ctypes.c_void_p),
                ("o", ctypes.c_void_p), ("lse", ctypes.c_void_p),
                ("cu_seqlens", ctypes.c_void_p), ("tile_doc", ctypes.c_void_p),
                ("tile_q0", ctypes.c_void_p), ("q_scale", ctypes.c_void_p),
                ("k_scale", ctypes.c_void_p), ("scale_log2", ctypes.c_float),
                ("H", ctypes.c_int), ("Hk", ctypes.c_int), ("total", ctypes.c_int),
                ("causal", ctypes.c_int), ("window", ctypes.c_int)]


class BwdParams(ctypes.Structure):
    _fields_ = [("q", ctypes.c_void_p), ("k", ctypes.c_void_p), ("v", ctypes.c_void_p),
                ("dout", ctypes.c_void_p), ("lse", ctypes.c_void_p), ("dvec", ctypes.c_void_p),
                ("dq", ctypes.c_void_p), ("dk", ctypes.c_void_p), ("dv", ctypes.c_void_p),
                ("cu_seqlens", ctypes.c_void_p), ("tile_doc", ctypes.c_void_p),
                ("tile_k0", ctypes.c_void_p), ("scale", ctypes.c_float),
                ("scale_log2", ctypes.c_float), ("H", ctypes.c_int), ("Hk", ctypes.c_int),
                ("total", ctypes.c_int), ("causal", ctypes.c_int),
                ("window", ctypes.c_int), ("pad_", ctypes.c_int)]


class CanonParams(ctypes.Structure):
    _fields_ = [("qkv", ctypes.c_void_p), ("weight", ctypes.c_void_p),
                ("doc_start", ctypes.c_void_p), ("q", ctypes.c_void_p), ("k", ctypes.c_void_p),
                ("v", ctypes.c_void_p), ("pad_ptr_", ctypes.c_void_p),
                ("rope_log2_base", ctypes.c_float), ("total", ctypes.c_int),
                ("H", ctypes.c_int), ("D", ctypes.c_int), ("residual", ctypes.c_int),
                ("rope", ctypes.c_int)]


def _lengths(cu_seqlens: torch.Tensor) -> list[int]:
    cu = cu_seqlens.detach().to("cpu", torch.int64).tolist()
    return [cu[i + 1] - cu[i] for i in range(len(cu) - 1)]


def fwd_tiles(cu_seqlens: torch.Tensor, block_rows: int) -> tuple[list[int], list[int]]:
    """``(tile_doc, tile_q0)``: longest document first, and inside a document
    its last query tile first (under a causal mask it reads the most keys)."""
    lengths = _lengths(cu_seqlens)
    docs, starts = [], []
    for doc in sorted(range(len(lengths)), key=lambda d: (-lengths[d], d)):
        n = (lengths[doc] + block_rows - 1) // block_rows
        for t in reversed(range(n)):
            docs.append(doc)
            starts.append(t * block_rows)
    return docs, starts


def bwd_tiles(cu_seqlens: torch.Tensor, block_keys: int) -> tuple[list[int], list[int]]:
    """``(tile_doc, tile_k0)``: longest document first, and inside a document
    its first key tile first (under a causal mask it meets the most queries)."""
    lengths = _lengths(cu_seqlens)
    docs, starts = [], []
    for doc in sorted(range(len(lengths)), key=lambda d: (-lengths[d], d)):
        n = (lengths[doc] + block_keys - 1) // block_keys
        for t in range(n):
            docs.append(doc)
            starts.append(t * block_keys)
    return docs, starts
