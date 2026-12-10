"""hypernix.flashlegacy.kernels — build, verify, then use.

    hnx flash build       # compile for this GPU with NVRTC, verify, record
    hnx flash status
    hnx flash verify      # check the built kernels again
    hnx flash remove

Nothing is compiled behind your back: until ``build`` has been run the ops in
:mod:`hypernix.flashlegacy` compute with the PyTorch reference.
``HNX_FLASH_LEGACY=build`` opts in to building on first use, ``off`` ignores
a built module.

A kernel is used only if it was **verified**: ``build`` runs every kernel on
this GPU, on packed documents of awkward lengths, and compares it with
:mod:`hypernix.flashlegacy.reference` computed in float64. Each kernel that
agrees is written to the manifest, and the ops use those and no others. A
kernel that disagrees costs that kernel, not the run its answers.

The compiled module lives under ``~/.hypernix/flashlegacy/<key>/``; the key
covers the source, the ABI, NVRTC's version and the GPU's architecture, so a
new GPU, driver toolchain or HyperNix gets a new build instead of a stale
one. The directory and module are refused if anyone but their owner can
write them: it is code this process will load.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import stat
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch

from . import abi, launch, reference
from .launch import Launcher

__all__ = ["ENV", "kernels_dir", "build", "verify", "verify_launcher", "load", "available",
           "status", "remove", "reset", "Loaded"]

ENV = "HNX_FLASH_LEGACY"
_MANIFEST = "manifest.json"
_IMAGE = {"cubin": "flashlegacy.cubin", "ptx": "flashlegacy.ptx"}

#: Relative L2 error allowed against the float64 reference.
TOLERANCE = {torch.float32: 1e-4, torch.float16: 5e-3}
INT8_TOLERANCE = 1e-4          # against the int8 reference (same quantised inputs)
_LENGTHS = (1, 32, 33, 97, 64, 5, 130)


def kernels_dir() -> Path:
    return Path(os.path.expanduser("~")) / ".hypernix" / "flashlegacy"


def _arch(device: int) -> int:
    major, minor = torch.cuda.get_device_capability(device)
    return major * 10 + minor


def _key(arch: int, nvrtc: str) -> str:
    h = hashlib.sha256()
    h.update(abi.source_text().encode())
    h.update(f"abi={abi.ABI};arch={arch};nvrtc={nvrtc}".encode())
    return f"sm{arch}-{h.hexdigest()[:16]}"


def _check_owner(path: Path) -> None:
    if os.name != "posix":
        return
    st = path.stat()
    if st.st_uid != os.getuid():
        raise PermissionError(f"{path} belongs to someone else; not loading it")
    if st.st_mode & (stat.S_IWGRP | stat.S_IWOTH):
        raise PermissionError(f"{path} can be written by others; not loading it")


# -- verification ---------------------------------------------------------------------------


def _rel(a: torch.Tensor, b: torch.Tensor) -> float:
    a64, b64 = a.detach().double().cpu(), b.detach().double().cpu()
    return float((a64 - b64).norm() / b64.norm().clamp_min(1e-30))


def _inputs(dim: int, dtype: torch.dtype, device: torch.device, seed: int, heads: int = 2,
            kv_heads: int = 2) -> tuple[torch.Tensor, ...]:
    g = torch.Generator().manual_seed(seed)
    total = sum(_LENGTHS)
    q = torch.randn(total, heads, dim, generator=g).to(dtype)
    k = torch.randn(total, kv_heads, dim, generator=g).to(dtype)
    v = torch.randn(total, kv_heads, dim, generator=g).to(dtype)
    cu = torch.tensor([0, *torch.tensor(_LENGTHS).cumsum(0).tolist()], dtype=torch.int32)
    return q.to(device), k.to(device), v.to(device), cu.to(device)


def verify_launcher(launcher: Launcher, device: torch.device | str,
                    head_dims: tuple[int, ...] = abi.HEAD_DIMS) -> dict[str, dict[str, Any]]:
    """Run every kernel through *launcher* and compare it with the reference.

    Returns ``{kernel: {"ok": bool, "error": float, "tolerance": float}}``,
    the worst error over the kernel's checks. Exceptions count as failures.
    """
    device = torch.device(device)
    results: dict[str, dict[str, Any]] = {}

    def record(name: str, error: float, tol: float, note: str = "") -> None:
        prev = results.get(name)
        if prev is not None and prev["error"] >= error:
            return
        results[name] = {"ok": error <= tol, "error": error, "tolerance": tol,
                         **({"note": note} if note else {})}

    def attempt(name: str, fn: Callable[[], None]) -> None:
        try:
            fn()
        except Exception as exc:  # noqa: BLE001 - a kernel that raises fails its check
            results[name] = {"ok": False, "error": float("inf"), "tolerance": 0.0,
                             "note": f"{type(exc).__name__}: {exc}"}

    for dim in head_dims:
        for dtype in (torch.float32, torch.float16):
            tol = TOLERANCE[dtype]
            fwd_name = abi.fwd_kernel(dim, dtype)
            bwd_name = abi.bwd_kernel(dim, dtype)

            def check_fwd(dim=dim, dtype=dtype, tol=tol, fwd_name=fwd_name) -> None:
                # The last two: a sliding window (HyperNix0xV4's SWA), shorter than a
                # tile and spanning several.
                for causal, (h, hk), window in ((True, (2, 2), 0), (False, (2, 2), 0), (True, (4, 1), 0),
                                                (True, (4, 1), 23), (True, (2, 2), 97)):
                    q, k, v, cu = _inputs(dim, dtype, device, dim + h + window, h, hk)
                    out, lse = launch.attention_forward(launcher, q, k, v, cu, causal=causal,
                                                        window=window)
                    ref, ref_lse = reference.attention_lse(q.cpu().double(), k.cpu().double(),
                                                           v.cpu().double(), cu.cpu(),
                                                           causal=causal, window=window)
                    record(fwd_name, max(_rel(out, ref), _rel(lse, ref_lse)), tol)

            def check_bwd(dim=dim, dtype=dtype, tol=tol, bwd_name=bwd_name) -> None:
                for window in (0, 41):
                    q, k, v, cu = _inputs(dim, dtype, device, 100 + dim + window, 4, 2)
                    g = torch.Generator().manual_seed(dim + window)
                    dout = torch.randn(q.shape, generator=g).to(dtype).to(device)
                    out, lse = launch.attention_forward(launcher, q, k, v, cu, window=window)
                    dq, dk, dv = launch.attention_backward(launcher, q, k, v, out, dout, lse, cu,
                                                           window=window)
                    qr, kr, vr = (t.detach().cpu().double().requires_grad_() for t in (q, k, v))
                    reference.attention(qr, kr, vr, cu.cpu(), window=window).backward(dout.cpu().double())
                    err = max(_rel(dq, qr.grad), _rel(dk, kr.grad), _rel(dv, vr.grad))
                    record(bwd_name, err, tol)

            def check_int8(dim=dim, dtype=dtype) -> None:
                q, k, v, cu = _inputs(dim, dtype, device, 200 + dim)
                # Quantise once and give the kernel and the reference the same int8
                # values: quantising again on the CPU rounds the rotation differently
                # from the GPU, and a correct kernel failed by that alone.
                qp, qs = reference.quantize_int8_rows(q.cpu())
                kp, ks = reference.quantize_int8_rows(k.cpu())
                out, lse = launch.attention_forward(launcher, qp.to(device), kp.to(device), v, cu, int8=True,
                                                    q_scale=qs.to(device), k_scale=ks.to(device))
                ref, ref_lse = reference.attention_int8_packed(qp, qs, kp, ks, v.cpu(), cu.cpu())
                exact, _ = reference.attention_lse(q.cpu().double(), k.cpu().double(),
                                                   v.cpu().double(), cu.cpu())
                tol8 = max(INT8_TOLERANCE, TOLERANCE[dtype])
                record(abi.fwd_kernel(dim, dtype, True), max(_rel(out, ref), _rel(lse, ref_lse)),
                       tol8, note=f"against exact attention: {_rel(out, exact):.2e}")

            attempt(fwd_name, check_fwd)
            attempt(bwd_name, check_bwd)
            attempt(abi.fwd_kernel(dim, dtype, True), check_int8)

    for dtype in (torch.float32, torch.float16):
        def check_canon(dtype=dtype) -> None:
            g = torch.Generator().manual_seed(7)
            lengths = [1, 2, 3, 40, 9]
            total, heads, dim = sum(lengths), 2, 64
            cu = torch.tensor([0, *torch.tensor(lengths).cumsum(0).tolist()], dtype=torch.int32)
            qkv = torch.randn(total, 3, heads, dim, generator=g).to(dtype)
            weight = torch.randn(3, heads * dim, 3, generator=g) * 0.5
            got = launch.canon_forward(launcher, qkv.to(device), weight.to(device), cu.to(device),
                                       blocks=3, threads=64)
            want = reference.canon_rope(qkv.double(), weight.double(), cu)
            err = max(_rel(a, b) for a, b in zip(got, want, strict=True))
            record(abi.canon_kernel(dtype), err, TOLERANCE[dtype])

        attempt(abi.canon_kernel(dtype), check_canon)
    return results


# -- build, load ----------------------------------------------------------------------------


class Loaded:
    """A verified module on one device: the launcher, and what it may run."""

    def __init__(self, module: Any, manifest: dict[str, Any]) -> None:
        self.module = module
        self.manifest = manifest
        self.verified = {name for name, r in manifest.get("verification", {}).items() if r["ok"]}

    def launch(self, name: str, grid: tuple[int, int], threads: int, smem: int,
               params: object) -> None:
        if name not in self.verified:
            raise RuntimeError(f"{name} did not pass verification on this GPU")
        self.module.launch(name, grid, threads, smem, params)


_LOADED: dict[int, Loaded | None] = {}


def reset() -> None:
    _LOADED.clear()


def _directory(device: int) -> Path:
    from .runtime import nvrtc_version

    return kernels_dir() / _key(_arch(device), nvrtc_version())


def build(device: int | None = None, *, force: bool = False) -> dict[str, Any]:
    """Compile for ``device``'s GPU, verify every kernel on it, write the manifest."""
    from .runtime import compile_source, driver, nvrtc_version

    if not torch.cuda.is_available():
        raise RuntimeError("there is no CUDA device to build for")
    device = torch.cuda.current_device() if device is None else device
    arch = _arch(device)
    nvrtc = nvrtc_version()
    directory = kernels_dir() / _key(arch, nvrtc)
    manifest_path = directory / _MANIFEST
    if manifest_path.exists() and not force:
        reset()
        return json.loads(manifest_path.read_text())
    started = time.time()
    image, kind, log = compile_source(abi.source_text(), arch)
    directory.mkdir(parents=True, exist_ok=True)
    os.chmod(kernels_dir(), 0o700)
    os.chmod(directory, 0o700)
    image_path = directory / _IMAGE[kind]
    image_path.write_bytes(image)
    os.chmod(image_path, 0o600)
    module = driver().load(image, device)
    results = verify_launcher(module, torch.device("cuda", device))
    manifest = {
        "abi": abi.ABI, "key": directory.name, "arch": arch, "image": kind, "nvrtc": nvrtc,
        "device": torch.cuda.get_device_name(device), "torch": torch.__version__,
        "built": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "seconds": round(time.time() - started, 2), "compiler_log": log.strip(),
        "verification": results,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    os.chmod(manifest_path, 0o600)
    reset()
    return manifest


def load(device: int | None = None) -> Loaded | None:
    """The verified module for ``device``, or ``None`` (not built, turned off,
    no CUDA, or refused); :func:`status` says which."""
    if os.environ.get(ENV, "").lower() == "off" or not torch.cuda.is_available():
        return None
    device = torch.cuda.current_device() if device is None else device
    if device in _LOADED:
        return _LOADED[device]
    loaded: Loaded | None = None
    try:
        directory = _directory(device)
        manifest_path = directory / _MANIFEST
        if not manifest_path.exists() and os.environ.get(ENV, "").lower() == "build":
            build(device)
        if manifest_path.exists():
            from .runtime import driver

            _check_owner(kernels_dir())
            _check_owner(directory)
            manifest = json.loads(manifest_path.read_text())
            image_path = directory / _IMAGE[manifest["image"]]
            _check_owner(image_path)
            module = driver().load(image_path.read_bytes(), device)
            loaded = Loaded(module, manifest)
    except Exception:  # noqa: BLE001 - no kernels is a working answer; status() explains
        loaded = None
    _LOADED[device] = loaded
    return loaded


def available(name: str, device: torch.device) -> Loaded | None:
    """The loaded module if ``name`` is verified for ``device``, else ``None``."""
    if device.type != "cuda":
        return None
    loaded = load(device.index if device.index is not None else torch.cuda.current_device())
    return loaded if loaded is not None and name in loaded.verified else None


def verify(device: int | None = None) -> dict[str, Any]:
    """Re-run verification on the built module and rewrite the manifest."""
    from .runtime import driver

    device = torch.cuda.current_device() if device is None else device
    directory = _directory(device)
    manifest_path = directory / _MANIFEST
    if not manifest_path.exists():
        raise RuntimeError("nothing is built for this GPU: run `hnx flash build`")
    manifest = json.loads(manifest_path.read_text())
    module = driver().load((directory / _IMAGE[manifest["image"]]).read_bytes(), device)
    manifest["verification"] = verify_launcher(module, torch.device("cuda", device))
    manifest["verified"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    reset()
    return manifest


def status() -> dict[str, Any]:
    """Plain data: whether kernels are in use here, and if not, why."""
    out: dict[str, Any] = {"env": os.environ.get(ENV, ""), "cuda": torch.cuda.is_available(),
                           "dir": str(kernels_dir())}
    if out["env"].lower() == "off":
        out["active"] = False
        out["reason"] = f"{ENV}=off"
        return out
    if not torch.cuda.is_available():
        out["active"] = False
        out["reason"] = "PyTorch sees no CUDA device; the ops use the PyTorch reference"
        return out
    device = torch.cuda.current_device()
    out["device"] = torch.cuda.get_device_name(device)
    out["arch"] = _arch(device)
    try:
        from .runtime import nvrtc_version

        out["nvrtc"] = nvrtc_version()
        directory = _directory(device)
    except Exception as exc:  # noqa: BLE001
        out["active"] = False
        out["reason"] = str(exc)
        return out
    manifest_path = directory / _MANIFEST
    if not manifest_path.exists():
        out["active"] = False
        out["reason"] = "not built for this GPU: run `hnx flash build`"
        return out
    manifest = json.loads(manifest_path.read_text())
    out["built"] = manifest.get("built")
    out["verification"] = manifest.get("verification", {})
    loaded = load(device)
    out["active"] = loaded is not None
    out["verified"] = sorted(loaded.verified) if loaded else []
    if loaded is None:
        out["reason"] = "built, but could not be loaded (ownership, permissions or driver)"
    return out


def remove() -> int:
    """Delete every build; returns how many there were."""
    root = kernels_dir()
    n = sum(1 for p in root.iterdir() if p.is_dir()) if root.exists() else 0
    if root.exists():
        shutil.rmtree(root)
    reset()
    return n
