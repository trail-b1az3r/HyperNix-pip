"""hypernix.flashlegacy.runtime — compile with NVRTC, launch with the CUDA driver.

No CUDA toolkit is needed. PyTorch's CUDA 12 wheels ship NVRTC (NVIDIA's
runtime compiler, ``nvidia-cuda-nvrtc-cu12``) and the NVIDIA driver ships
``libcuda``; this module finds both with ctypes, compiles
``csrc/flashlegacy.cu`` for the exact architecture of the GPU, loads the
result into the primary context PyTorch itself uses, and launches kernels on
PyTorch's current stream, so they order with everything else PyTorch does.

Nothing here decides whether a kernel may be used: that is
:mod:`hypernix.flashlegacy.kernels`, which verifies every kernel against the
reference before it is ever offered.
"""
from __future__ import annotations

import ctypes
import ctypes.util
import glob
import os
import site
import sys
from pathlib import Path
from typing import Any

import torch

__all__ = ["RuntimeUnavailable", "find_nvrtc", "nvrtc_version", "compile_source", "Driver",
           "Module", "driver"]

NVRTC_ENV = "HNX_NVRTC_LIB"


class RuntimeUnavailable(RuntimeError):
    """NVRTC, the CUDA driver or a CUDA device is missing; says which."""


# -- NVRTC ---------------------------------------------------------------------------------


def _nvrtc_candidates() -> list[str]:
    found: list[str] = []
    explicit = os.environ.get(NVRTC_ENV)
    if explicit:
        found.append(explicit)
    roots = list(site.getsitepackages()) + [site.getusersitepackages()]
    torch_dir = Path(torch.__file__).resolve().parent
    roots.append(str(torch_dir.parent))
    for root in roots:
        if sys.platform == "win32":
            found += sorted(glob.glob(os.path.join(root, "nvidia", "cuda_nvrtc", "bin", "nvrtc64_*.dll")))
        else:
            found += sorted(glob.glob(os.path.join(root, "nvidia", "cuda_nvrtc", "lib", "libnvrtc.so*")))
    pattern = "nvrtc64_*.dll" if sys.platform == "win32" else "libnvrtc*.so*"
    found += [p for p in sorted(glob.glob(str(torch_dir / "lib" / pattern)))
              if "builtins" not in os.path.basename(p)]
    for var in ("CUDA_PATH", "CUDA_HOME"):
        base = os.environ.get(var)
        if base:
            found += sorted(glob.glob(os.path.join(base, "lib64", "libnvrtc.so*")))
            found += sorted(glob.glob(os.path.join(base, "bin", "nvrtc64_*.dll")))
    name = ctypes.util.find_library("nvrtc")
    if name:
        found.append(name)
    return [p for p in dict.fromkeys(found) if "builtins" not in os.path.basename(p)]


_NVRTC: ctypes.CDLL | None = None


def find_nvrtc() -> ctypes.CDLL:
    """Load NVRTC: ``$HNX_NVRTC_LIB``, then the one PyTorch's wheels installed,
    then a CUDA toolkit's."""
    global _NVRTC
    if _NVRTC is not None:
        return _NVRTC
    errors = []
    for path in _nvrtc_candidates():
        try:
            lib = ctypes.CDLL(path)
            lib.nvrtcVersion  # noqa: B018 - is it really NVRTC?
        except (OSError, AttributeError) as exc:
            errors.append(f"{path}: {exc}")
            continue
        _NVRTC = lib
        return lib
    raise RuntimeUnavailable(
        "NVRTC was not found. It comes with PyTorch's CUDA wheels "
        "(nvidia-cuda-nvrtc-cu12); set HNX_NVRTC_LIB to its path if it lives elsewhere."
        + (f" Tried: {'; '.join(errors)}" if errors else ""))


def nvrtc_version() -> str:
    lib = find_nvrtc()
    major, minor = ctypes.c_int(), ctypes.c_int()
    lib.nvrtcVersion(ctypes.byref(major), ctypes.byref(minor))
    return f"{major.value}.{minor.value}"


def _supported_archs(lib: ctypes.CDLL) -> list[int]:
    try:
        n = ctypes.c_int()
        if lib.nvrtcGetNumSupportedArchs(ctypes.byref(n)) != 0:
            return []
        arr = (ctypes.c_int * n.value)()
        lib.nvrtcGetSupportedArchs(arr)
        return list(arr)
    except AttributeError:
        return []


def _version_of(lib) -> str:
    try:
        major, minor = ctypes.c_int(), ctypes.c_int()
        lib.nvrtcVersion(ctypes.byref(major), ctypes.byref(minor))
        return f"{major.value}.{minor.value}"
    except Exception:  # noqa: BLE001
        return "?"


def compile_source(source: str, arch: int, *, name: str = "flashlegacy.cu"
                   ) -> tuple[bytes, str, str]:
    """``(image, kind, log)``: a CUBIN for ``sm_<arch>`` when NVRTC knows that
    architecture, else PTX for the newest one it knows below it, which the
    driver finishes at load."""
    lib = find_nvrtc()
    supported = _supported_archs(lib)
    real = not supported or arch in supported
    older = [a for a in supported if a <= arch]
    if not real and not older:
        # CUDA 13's NVRTC starts at sm_75: PTX for a newer GPU will not load on this one.
        raise RuntimeUnavailable(
            f"NVRTC {_version_of(lib)} cannot compile for sm_{arch} (it knows sm_{min(supported)} and "
            f"up; CUDA 13 dropped Pascal). Install CUDA 12's: pip install nvidia-cuda-nvrtc-cu12, "
            f"and point HNX_NVRTC_LIB at its libnvrtc.so.12 if PyTorch's is the CUDA 13 one.")
    target = arch if real else max(older)
    prog = ctypes.c_void_p()
    rc = lib.nvrtcCreateProgram(ctypes.byref(prog), source.encode(), name.encode(), 0, None, None)
    if rc != 0:
        raise RuntimeUnavailable(f"nvrtcCreateProgram failed ({rc})")
    try:
        gpu = f"--gpu-architecture={'sm' if real else 'compute'}_{target}".encode()
        opts = [gpu, b"-std=c++17", b"--fmad=true"]
        arr = (ctypes.c_char_p * len(opts))(*opts)
        rc = lib.nvrtcCompileProgram(prog, len(opts), arr)
        size = ctypes.c_size_t()
        lib.nvrtcGetProgramLogSize(prog, ctypes.byref(size))
        buf = ctypes.create_string_buffer(size.value)
        lib.nvrtcGetProgramLog(prog, buf)
        log = buf.value.decode(errors="replace")
        if rc != 0:
            raise RuntimeUnavailable(f"NVRTC {_version_of(lib)} ({getattr(lib, '_name', '?')}) could not "
                                     f"compile the kernels for sm_{arch}:\n{log}")
        if real:
            lib.nvrtcGetCUBINSize(prog, ctypes.byref(size))
            image = ctypes.create_string_buffer(size.value)
            lib.nvrtcGetCUBIN(prog, image)
            return image.raw, "cubin", log
        lib.nvrtcGetPTXSize(prog, ctypes.byref(size))
        image = ctypes.create_string_buffer(size.value)
        lib.nvrtcGetPTX(prog, image)
        return image.raw, "ptx", log
    finally:
        lib.nvrtcDestroyProgram(ctypes.byref(prog))


# -- the CUDA driver -----------------------------------------------------------------------


class Module:
    """Kernels loaded into one device's primary context."""

    def __init__(self, drv: Driver, device: int, handle: ctypes.c_void_p) -> None:
        self._drv = drv
        self.device = device
        self._handle = handle
        self._functions: dict[str, ctypes.c_void_p] = {}

    def function(self, name: str) -> ctypes.c_void_p:
        fn = self._functions.get(name)
        if fn is None:
            fn = ctypes.c_void_p()
            self._drv.check(self._drv.lib.cuModuleGetFunction(ctypes.byref(fn), self._handle,
                                                              name.encode()), name)
            self._functions[name] = fn
        return fn

    def launch(self, name: str, grid: tuple[int, int], threads: int, smem: int,
               params: ctypes.Structure) -> None:
        """Launch ``name`` with one by-value parameter block on PyTorch's
        current stream of this module's device."""
        self._drv.make_current(self.device)
        stream = torch.cuda.current_stream(self.device).cuda_stream
        args = (ctypes.c_void_p * 1)(ctypes.cast(ctypes.pointer(params), ctypes.c_void_p))
        self._drv.check(self._drv.lib.cuLaunchKernel(
            self.function(name), grid[0], grid[1], 1, threads, 1, 1, smem,
            ctypes.c_void_p(stream), args, None), name)


class Driver:
    def __init__(self) -> None:
        names = ["nvcuda.dll"] if sys.platform == "win32" else ["libcuda.so.1", "libcuda.so"]
        errors = []
        self.lib: Any = None
        for nm in names:
            try:
                self.lib = ctypes.CDLL(nm)
                break
            except OSError as exc:
                errors.append(f"{nm}: {exc}")
        if self.lib is None:
            raise RuntimeUnavailable("the NVIDIA driver library was not found: " + "; ".join(errors))
        for fn in ("cuLaunchKernel", "cuModuleGetFunction", "cuModuleLoadData"):
            getattr(self.lib, fn).restype = ctypes.c_int
        self.lib.cuLaunchKernel.argtypes = [
            ctypes.c_void_p, ctypes.c_uint, ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
            ctypes.c_uint, ctypes.c_uint, ctypes.c_uint, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p]
        self.check(self.lib.cuInit(0), "cuInit")
        self._contexts: dict[int, ctypes.c_void_p] = {}

    def check(self, rc: int, what: str) -> None:
        if rc == 0:
            return
        text = ctypes.c_char_p()
        try:
            self.lib.cuGetErrorString(rc, ctypes.byref(text))
        except AttributeError:
            pass
        raise RuntimeError(f"CUDA driver error {rc} in {what}: "
                           f"{text.value.decode() if text.value else 'unknown'}")

    def make_current(self, device: int) -> None:
        ctx = self._contexts.get(device)
        if ctx is None:
            torch.cuda.init()
            dev = ctypes.c_int()
            self.check(self.lib.cuDeviceGet(ctypes.byref(dev), device), "cuDeviceGet")
            ctx = ctypes.c_void_p()
            self.check(self.lib.cuDevicePrimaryCtxRetain(ctypes.byref(ctx), dev),
                       "cuDevicePrimaryCtxRetain")
            self._contexts[device] = ctx
        current = ctypes.c_void_p()
        self.check(self.lib.cuCtxGetCurrent(ctypes.byref(current)), "cuCtxGetCurrent")
        if current.value != ctx.value:
            self.check(self.lib.cuCtxSetCurrent(ctx), "cuCtxSetCurrent")

    def load(self, image: bytes, device: int) -> Module:
        self.make_current(device)
        handle = ctypes.c_void_p()
        self.check(self.lib.cuModuleLoadData(ctypes.byref(handle), ctypes.c_char_p(image)),
                   "cuModuleLoadData")
        return Module(self, device, handle)


_DRIVER: Driver | None = None


def driver() -> Driver:
    global _DRIVER
    if _DRIVER is None:
        if not torch.cuda.is_available():
            raise RuntimeUnavailable("PyTorch sees no CUDA device")
        _DRIVER = Driver()
    return _DRIVER
