"""Build the CPU emulator of csrc/flashlegacy.cu once per session.

Not a conftest.py: a second conftest without an __init__.py is imported as
the module ``conftest`` and hides the root one from tests that import it.
Test modules import the fixture by name instead.

The emulator compiles the kernels' own source with a host C++20 compiler and
runs each CUDA thread as an OS thread (see emu.cpp). Without such a compiler
the tests that need it are skipped; the reference tests still run.
"""
from __future__ import annotations

import ctypes
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from hypernix.flashlegacy import launch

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

    def launch(self, name: str, grid: tuple[int, int], threads: int, smem: int,
               params: ctypes.Structure) -> None:
        """The launcher interface hypernix.flashlegacy.launch drives."""
        kind = 0 if name.startswith("fl_fwd") else 1 if name.startswith("fl_bwd") else 2
        fn = ctypes.cast(getattr(self.lib, name), ctypes.c_void_p).value
        rc = self.lib.emu_launch(fn, kind, grid[0], grid[1], threads, smem, ctypes.byref(params))
        assert rc == 0, f"{name} wrote past the {smem} bytes of shared memory the host gives it"

    # -- the three kernels, through the host code the GPU path uses --

    def fwd(self, q, k, v, cu_seqlens, *, causal=True, scale=None, int8=False,
            q_scale=None, k_scale=None, window=0):
        return launch.attention_forward(self, q, k, v, cu_seqlens, causal=causal, scale=scale,
                                        int8=int8, q_scale=q_scale, k_scale=k_scale, window=window)

    def bwd(self, q, k, v, out, dout, lse, cu_seqlens, *, causal=True, scale=None, window=0):
        return launch.attention_backward(self, q, k, v, out, dout, lse, cu_seqlens,
                                         causal=causal, scale=scale, window=window)

    def canon(self, qkv, weight, cu_seqlens, *, rope_base=10000.0, residual=True, rope=True):
        return launch.canon_forward(self, qkv, weight, cu_seqlens, rope_base=rope_base,
                                    residual=residual, rope=rope, blocks=3, threads=64)


@pytest.fixture(scope="session", name="emu")
def emu_fixture(tmp_path_factory) -> Emulator:
    # Every CUDA thread is an OS thread waiting at std::barrier. That is
    # quick on Linux (the whole emulated suite takes a few minutes) and
    # hundreds of times slower on the macOS runners, where these tests ran
    # for most of an hour and then past the 15-minute test limit. The
    # kernels are the same CUDA source everywhere, so Linux checks them.
    if not sys.platform.startswith("linux"):
        pytest.skip("the CPU kernel emulator is checked on Linux; it is far too slow elsewhere")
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

