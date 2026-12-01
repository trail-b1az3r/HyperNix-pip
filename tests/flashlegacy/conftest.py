"""Build the CPU emulator of csrc/flashlegacy.cu once per session.

The emulator compiles the kernels' own source with a host C++20 compiler and
runs each CUDA thread as an OS thread (see emu.cpp). Without such a compiler
the tests that need it are skipped; the reference tests still run.
"""
from __future__ import annotations

import ctypes
import math
import shutil
import subprocess
from pathlib import Path

import pytest
import torch

from hypernix.flashlegacy import abi

HERE = Path(__file__).resolve().parent


def _compiler() -> str | None:
    for name in ("clang++", "g++", "c++"):
        if shutil.which(name):
            return name
    return None


class Emulator:
    def __init__(self, path: Path) -> None:
        self.lib = ctypes.CDLL(str(path))
        self.lib.emu_launch.restype = ctypes.c_int
        self.lib.emu_launch.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                                        ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
        self.lib.emu_layout.restype = ctypes.c_int
        self.lib.emu_layout.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_longlong)]

    def layout(self, kind: int) -> list[int]:
        out = (ctypes.c_longlong * 32)()
        n = self.lib.emu_layout(kind, out)
        return list(out[:n])

    def launch(self, name: str, kind: int, grid: tuple[int, int], threads: int, smem: int,
               params: ctypes.Structure) -> None:
        fn = ctypes.cast(getattr(self.lib, name), ctypes.c_void_p).value
        rc = self.lib.emu_launch(fn, kind, grid[0], grid[1], threads, smem, ctypes.byref(params))
        assert rc == 0, f"{name} wrote past the {smem} bytes of shared memory the host gives it"

    # -- the three kernels, launched the way hypernix.flashlegacy.runtime launches them --

    def fwd(self, q, k, v, cu_seqlens, *, causal=True, scale=None, int8=False,
            q_scale=None, k_scale=None, v_dtype=None):
        total, heads = q.shape[0], q.shape[1]
        dim = v.shape[-1]
        shape = abi.FWD[dim]
        docs, q0s = abi.fwd_tiles(cu_seqlens, shape.br)
        tile_doc = torch.tensor(docs, dtype=torch.int32)
        tile_q0 = torch.tensor(q0s, dtype=torch.int32)
        out = torch.zeros(total, heads, dim, dtype=v.dtype)
        lse = torch.full((heads, total), float("nan"), dtype=torch.float32)
        scale = 1.0 / math.sqrt(dim) if scale is None else scale
        p = abi.FwdParams(q.data_ptr(), k.data_ptr(), v.data_ptr(), out.data_ptr(), lse.data_ptr(),
                          cu_seqlens.data_ptr(), tile_doc.data_ptr(), tile_q0.data_ptr(),
                          q_scale.data_ptr() if int8 else None, k_scale.data_ptr() if int8 else None,
                          scale * math.log2(math.e), heads, k.shape[1], total, int(causal), 0)
        self.launch(abi.fwd_kernel(dim, v.dtype, int8), 0, (len(docs), heads), shape.threads,
                    abi.fwd_smem_bytes(dim, int8), p)
        return out, lse

    def bwd(self, q, k, v, out, dout, lse, cu_seqlens, *, causal=True, scale=None):
        total, heads, dim = q.shape
        shape = abi.BWD[dim]
        docs, k0s = abi.bwd_tiles(cu_seqlens, shape.bc)
        tile_doc = torch.tensor(docs, dtype=torch.int32)
        tile_k0 = torch.tensor(k0s, dtype=torch.int32)
        dvec = (dout.float() * out.float()).sum(-1).t().contiguous()          # [H, T]
        dq = torch.zeros(total, heads, dim, dtype=torch.float32)
        dk = torch.zeros(total, heads, dim, dtype=torch.float32)
        dv = torch.zeros(total, heads, dim, dtype=torch.float32)
        scale = 1.0 / math.sqrt(dim) if scale is None else scale
        p = abi.BwdParams(q.data_ptr(), k.data_ptr(), v.data_ptr(), dout.data_ptr(),
                          lse.data_ptr(), dvec.data_ptr(), dq.data_ptr(), dk.data_ptr(),
                          dv.data_ptr(), cu_seqlens.data_ptr(), tile_doc.data_ptr(),
                          tile_k0.data_ptr(), scale, scale * math.log2(math.e), heads,
                          k.shape[1], total, int(causal))
        self.launch(abi.bwd_kernel(dim, q.dtype), 1, (len(docs), heads), shape.threads,
                    abi.bwd_smem_bytes(dim), p)
        groups = heads // k.shape[1]
        dk = dk.view(total, k.shape[1], groups, dim).sum(2)
        dv = dv.view(total, k.shape[1], groups, dim).sum(2)
        return dq, dk, dv

    def canon(self, qkv, weight, cu_seqlens, *, rope_base=10000.0, residual=True, rope=True,
              blocks=3, threads=64):
        from hypernix.flashlegacy.reference import doc_starts

        total, _, heads, dim = qkv.shape
        starts = doc_starts(cu_seqlens, total)
        q = torch.empty(total, heads, dim, dtype=qkv.dtype)
        k = torch.empty_like(q)
        v = torch.empty_like(q)
        p = abi.CanonParams(qkv.data_ptr(), weight.data_ptr(), starts.data_ptr(), q.data_ptr(),
                            k.data_ptr(), v.data_ptr(), None, math.log2(rope_base), total, heads,
                            dim, int(residual), int(rope))
        self.launch(abi.canon_kernel(qkv.dtype), 2, (blocks, 1), threads, 0, p)
        return q, k, v


@pytest.fixture(scope="session")
def emu(tmp_path_factory) -> Emulator:
    cc = _compiler()
    if cc is None:
        pytest.skip("no C++ compiler to build the kernel emulator")
    out = tmp_path_factory.mktemp("flemu") / "libflemu.so"
    run = subprocess.run([cc, "-std=c++20", "-O2", "-fPIC", "-shared", "-pthread",
                          "-Wno-unknown-pragmas", str(HERE / "emu.cpp"), "-o", str(out)],
                         capture_output=True, text=True)
    if run.returncode != 0:
        if "barrier" in run.stderr or "atomic_ref" in run.stderr:
            pytest.skip(f"{cc} lacks C++20 <barrier> or atomic_ref")
        raise AssertionError(f"the emulator did not compile:\n{run.stderr[-3000:]}")
    return Emulator(out)

