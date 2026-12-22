"""hypernix.pascalfuse.kernels — build, verify, then use (the FlashLegacy way).

    python -m hypernix.pascalfuse build     # compile for this GPU with NVRTC, verify, record
    python -m hypernix.pascalfuse status
    python -m hypernix.pascalfuse verify
    python -m hypernix.pascalfuse remove

Nothing compiles behind your back: until ``build`` has run, :mod:`.ops`
computes with PyTorch. ``HNX_PASCALFUSE=build`` builds on first use, ``off``
ignores a built module. NVRTC and the CUDA driver are FlashLegacy's
(:mod:`hypernix.flashlegacy.runtime`), so no CUDA toolkit is needed; on a GTX
1080 that is CUDA 12's NVRTC (CUDA 13 dropped Pascal; see ``hnx cuda-cc61``).

A kernel is used only if it was **verified**: ``build`` runs each one on this
GPU and compares it with the PyTorch reference in float64, and only the ones
that agree go in the manifest. The module lives under
``~/.hypernix/pascalfuse/<key>/``; the key covers the source, the ABI, NVRTC's
version and the GPU, and the files are refused if anyone but their owner can
write them.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import stat
import time
from pathlib import Path
from typing import Any

import torch

from . import abi, launch

__all__ = ["ENV", "kernels_dir", "build", "verify", "verify_launcher", "load", "available", "status", "remove",
           "reset", "Loaded", "TOLERANCE"]

ENV = "HNX_PASCALFUSE"
_MANIFEST = "manifest.json"
_IMAGE = {"cubin": "pascalfuse.cubin", "ptx": "pascalfuse.ptx"}
#: Relative L2 error allowed against the float64 reference.
TOLERANCE = 2e-5


def kernels_dir() -> Path:
    return Path(os.path.expanduser("~")) / ".hypernix" / "pascalfuse"


def _arch(device: int) -> int:
    major, minor = torch.cuda.get_device_capability(device)
    return major * 10 + minor


def _key(arch: int, nvrtc: str) -> str:
    h = hashlib.sha256()
    h.update(abi.source_text().encode())
    h.update(f"abi={abi.ABI};arch={arch};nvrtc={nvrtc}".encode())
    return f"sm{arch}-{h.hexdigest()[:16]}"


def _rel(a: torch.Tensor, b: torch.Tensor) -> float:
    a, b = a.detach().double(), b.detach().double()
    return float((a - b).norm() / b.norm().clamp(min=1e-30))


def verify_launcher(launcher: Any, device: torch.device | str, seed: int = 0) -> dict[str, dict[str, Any]]:
    """Run every kernel through *launcher* and compare it with PyTorch in float64."""
    from . import ops

    device = torch.device(device)
    gen = torch.Generator().manual_seed(seed)

    def rnd(*shape: int, scale: float = 1.0) -> torch.Tensor:
        return (torch.randn(*shape, generator=gen) * scale).to(device)

    results: dict[str, dict[str, Any]] = {}

    def record(name: str, error: float) -> None:
        results[name] = {"ok": bool(error <= TOLERANCE), "error": error, "tolerance": TOLERANCE}

    def attempt(names: tuple[str, ...], fn: Any) -> None:
        try:
            fn()
        except Exception as exc:  # noqa: BLE001 - a failing kernel costs that kernel
            for name in names:
                results[name] = {"ok": False, "error": None, "note": f"{type(exc).__name__}: {exc}"}

    def rms() -> None:
        for rows, D in ((7, 96), (33, 320), (3, 1000)):
            x, w = rnd(rows, D), rnd(D, scale=0.5) + 1
            y, rstd = launch.rmsnorm_fwd(launcher, x, w, 1e-6, 0.7)
            ref = ops._rms_torch(x.double(), w.double(), 1e-6, 0.7)
            record("pk_rmsnorm_fwd", max(results.get("pk_rmsnorm_fwd", {}).get("error") or 0, _rel(y, ref)))
            xd = x.double().requires_grad_()
            dy = rnd(rows, D)
            (ops._rms_torch(xd, w.double(), 1e-6, 0.7) * dy.double()).sum().backward()
            dx = launch.rmsnorm_bwd(launcher, x, w, dy, rstd, 0.7)
            record("pk_rmsnorm_bwd", max(results.get("pk_rmsnorm_bwd", {}).get("error") or 0, _rel(dx, xd.grad)))

    def swi() -> None:
        g, u, dy = rnd(5, 777), rnd(5, 777), rnd(5, 777)
        y = launch.swiglu_fwd(launcher, g, u)
        gd, ud = g.double().requires_grad_(), u.double().requires_grad_()
        ref = torch.nn.functional.silu(gd) * ud
        record("pk_swiglu_fwd", _rel(y, ref))
        (ref * dy.double()).sum().backward()
        dg, du = launch.swiglu_bwd(launcher, g, u, dy)
        record("pk_swiglu_bwd", max(_rel(dg, gd.grad), _rel(du, ud.grad)))

    def ce() -> None:
        logits = rnd(9, 7498, scale=3.0)
        tgt = torch.randint(0, 7498, (9,), generator=gen).to(device)
        tgt[2] = -100
        loss_ref, grad_ref = ops._ce_chunk_torch(logits.double(), tgt, 1 / 8, 1e-4, -100)
        work = logits.clone()
        loss, _ = launch.ce_rows(launcher, work, tgt, 1 / 8, 1e-4, -100)
        record("pk_ce_rows", max(_rel(loss, loss_ref), _rel(work, grad_ref)))

    def kda() -> None:
        BH, dk, dv = 6, 32, 48
        q, k, v = rnd(BH, dk, scale=dk ** -0.5), torch.nn.functional.normalize(rnd(BH, dk), dim=-1), rnd(BH, dv)
        g = -torch.nn.functional.softplus(rnd(BH, dk))
        b, w = torch.sigmoid(rnd(BH, dk)), torch.sigmoid(rnd(BH, dv))
        S = rnd(BH, dk, dv)
        o_ref, S_ref = ops.reference_kda_step(*(t.double() for t in (q, k, v, g, b, w, S)))
        St = S.clone()
        o = launch.kda_step(launcher, q, k, v, g, b, w, St)
        record("pk_kda_step", max(_rel(o, o_ref), _rel(St, S_ref)))

    attempt(("pk_rmsnorm_fwd", "pk_rmsnorm_bwd"), rms)
    attempt(("pk_swiglu_fwd", "pk_swiglu_bwd"), swi)
    attempt(("pk_ce_rows",), ce)
    attempt(("pk_kda_step",), kda)
    return results


class Loaded:
    """A verified module on one device: the launcher, and what it may run."""

    def __init__(self, module: Any, manifest: dict[str, Any]) -> None:
        self.module = module
        self.manifest = manifest
        self.verified = {name for name, r in manifest.get("verification", {}).items() if r.get("ok")}

    def launch(self, name: str, grid: tuple[int, int], threads: int, smem: int, params: object) -> None:
        if name not in self.verified:
            raise RuntimeError(f"{name} did not pass verification on this GPU")
        self.module.launch(name, grid, threads, smem, params)


_LOADED: dict[int, Loaded | None] = {}


def reset() -> None:
    _LOADED.clear()


def _check_owner(path: Path) -> None:
    from hypernix.flashlegacy.kernels import _check_owner as check

    check(path)


def _directory(device: int) -> Path:
    from hypernix.flashlegacy.runtime import nvrtc_version

    return kernels_dir() / _key(_arch(device), nvrtc_version())


def build(device: int | None = None, *, force: bool = False) -> dict[str, Any]:
    """Compile for *device*'s GPU, verify every kernel on it, write the manifest."""
    from hypernix.flashlegacy.runtime import compile_source, driver, nvrtc_version

    if not torch.cuda.is_available():
        raise RuntimeError("there is no CUDA device to build for")
    device = torch.cuda.current_device() if device is None else device
    arch, nvrtc = _arch(device), nvrtc_version()
    directory = kernels_dir() / _key(arch, nvrtc)
    manifest_path = directory / _MANIFEST
    if manifest_path.exists() and not force:
        reset()
        return json.loads(manifest_path.read_text())
    started = time.time()
    image, kind, log = compile_source(abi.source_text(), arch, name="pascalfuse.cu")
    directory.mkdir(parents=True, exist_ok=True)
    os.chmod(kernels_dir(), stat.S_IRWXU)      # owner only: this directory holds code the process loads
    os.chmod(directory, stat.S_IRWXU)
    image_path = directory / _IMAGE[kind]
    image_path.write_bytes(image)
    os.chmod(image_path, 0o600)
    module = driver().load(image, device)
    results = verify_launcher(module, torch.device("cuda", device))
    manifest = {
        "abi": abi.ABI, "key": directory.name, "arch": arch, "image": kind, "nvrtc": nvrtc,
        "device": torch.cuda.get_device_name(device), "torch": torch.__version__,
        "built": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "seconds": round(time.time() - started, 2), "compiler_log": log.strip(), "verification": results,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    os.chmod(manifest_path, 0o600)
    reset()
    return manifest


def load(device: int | None = None) -> Loaded | None:
    """The verified module for *device*, or None (not built, turned off, no CUDA, or refused)."""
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
            from hypernix.flashlegacy.runtime import driver

            _check_owner(kernels_dir())
            _check_owner(directory)
            manifest = json.loads(manifest_path.read_text())
            image_path = directory / _IMAGE[manifest["image"]]
            _check_owner(image_path)
            loaded = Loaded(driver().load(image_path.read_bytes(), device), manifest)
    except Exception:  # noqa: BLE001 - no kernels is a working answer; status() explains
        loaded = None
    _LOADED[device] = loaded
    return loaded


def available(name: str, device: torch.device) -> Loaded | None:
    if device.type != "cuda":
        return None
    loaded = load(device.index if device.index is not None else torch.cuda.current_device())
    return loaded if loaded is not None and name in loaded.verified else None


def verify(device: int | None = None) -> dict[str, Any]:
    loaded = load(device)
    if loaded is None:
        raise RuntimeError("no built kernels to verify; run: python -m hypernix.pascalfuse build")
    return verify_launcher(loaded.module, torch.device("cuda", loaded.module.device))


def status() -> dict[str, Any]:
    out: dict[str, Any] = {"directory": str(kernels_dir()), "env": os.environ.get(ENV, ""),
                           "cuda": torch.cuda.is_available()}
    if not torch.cuda.is_available():
        out["state"] = "no CUDA device: every op uses PyTorch"
        return out
    device = torch.cuda.current_device()
    out["device"], out["arch"] = torch.cuda.get_device_name(device), _arch(device)
    try:
        directory = _directory(device)
    except Exception as exc:  # noqa: BLE001
        out["state"] = f"NVRTC unavailable: {exc}"
        return out
    manifest_path = directory / _MANIFEST
    if not manifest_path.exists():
        out["state"] = "not built: run python -m hypernix.pascalfuse build"
        return out
    manifest = json.loads(manifest_path.read_text())
    out["state"] = "built"
    out["verified"] = sorted(n for n, r in manifest["verification"].items() if r.get("ok"))
    out["failed"] = sorted(n for n, r in manifest["verification"].items() if not r.get("ok"))
    return out


def remove() -> int:
    if kernels_dir().exists():
        shutil.rmtree(kernels_dir())
    reset()
    return 0
