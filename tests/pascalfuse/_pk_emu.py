"""Build the CPU emulator of csrc/pascalfuse.cu once per session (see tests/flashlegacy/_fl_emu.py)."""
from __future__ import annotations

import ctypes
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from hypernix.pascalfuse import abi

HERE = Path(__file__).resolve().parent


class Emulator:
    """The launcher interface hypernix.pascalfuse.launch drives, on the CPU."""

    verified = set(abi.KERNELS)

    def __init__(self, path: Path) -> None:
        self.lib = ctypes.CDLL(str(path))
        self.lib.emu_launch.restype = ctypes.c_int
        self.lib.emu_launch.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
        self.lib.emu_layout.restype = ctypes.c_int
        self.lib.emu_layout.argtypes = [ctypes.POINTER(ctypes.c_longlong)]

    def layout(self) -> list[int]:
        out = (ctypes.c_longlong * 4)()
        n = self.lib.emu_layout(out)
        return list(out[:n])

    def launch(self, name: str, grid: tuple[int, int], threads: int, smem: int, params: ctypes.Structure) -> None:
        assert grid[1] == 1
        fn = ctypes.cast(getattr(self.lib, name), ctypes.c_void_p).value
        rc = self.lib.emu_launch(fn, grid[0], threads, smem, ctypes.byref(params))
        assert rc == 0, f"{name} wrote past the {smem} bytes of shared memory the host gives it"


@pytest.fixture(scope="session", name="pk_emu")
def pk_emu_fixture(tmp_path_factory) -> Emulator:
    if not sys.platform.startswith("linux"):
        pytest.skip("the CPU kernel emulator is checked on Linux; it is far too slow elsewhere")
    cc = next((c for c in ("clang++", "g++", "c++") if shutil.which(c)), None)
    if cc is None:
        pytest.skip("no C++ compiler to build the kernel emulator")
    out = tmp_path_factory.mktemp("pkemu") / "libpkemu.so"
    run = subprocess.run([cc, "-std=c++20", "-O2", "-fPIC", "-shared", "-pthread", str(HERE / "emu.cpp"),
                          "-o", str(out)], capture_output=True, text=True)
    if run.returncode != 0:
        if "barrier" in run.stderr:
            pytest.skip(f"{cc} lacks C++20 <barrier>")
        raise AssertionError(f"the emulator did not compile:\n{run.stderr[-3000:]}")
    return Emulator(out)
