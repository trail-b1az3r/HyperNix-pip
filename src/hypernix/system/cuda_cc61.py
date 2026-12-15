"""hypernix.system.cuda_cc61 — give a CUDA 13.x install back its Pascal (sm_61).

CUDA 13.0 removed offline compilation and library support for Maxwell,
Pascal and Volta (compute capability 5.0 to 7.0). ``nvcc`` 13 rejects
``-arch=sm_61``, and cuBLAS, cuFFT, cuSPARSE and the rest ship no sm_61
kernels. NVIDIA's own guidance is to keep building those architectures with
a 12.x toolkit. On a rolling distribution that has moved its ``cuda``
package to 13.x (Arch did), a GTX 1080 owner is left with a toolkit that
cannot build anything their card runs.

What this module does, and what it cannot do
---------------------------------------------
The 13.x compiler backend and libraries are closed binaries with the sm_61
code generation removed. No patch to them can put it back, and a toolkit
that merely *accepted* ``sm_61`` would produce programs that fail at launch.
So this does not pretend to. It builds a **hybrid toolkit**:

1. **Clone** the system-packaged CUDA 13.x: every file the package manager
   says the package owns (``pacman -Ql``, ``dpkg -L`` or ``rpm -ql``), or
   the whole prefix when no package owns it.
2. **Modify** the clone: the real ``nvcc`` becomes ``nvcc.hnx-modern`` and
   a small router takes its place. A compile that targets anything below
   7.5 (``-arch=sm_61``, ``-gencode arch=compute_61,...``,
   ``TORCH_CUDA_ARCH_LIST=6.1``, CMake's ``--generate-code``) — or that names
   no architecture on a machine whose GPU is Pascal — goes to the 12.x
   toolkit's ``nvcc``, with an rpath to the 12.x libraries. Everything else
   goes to 13.x unchanged.
3. **Replace** the system package with the clone through the package manager
   (an Arch package that ``provides`` and ``conflicts`` with ``cuda``, so
   everything that depends on ``cuda`` stays satisfied and ``pacman`` can
   put the original back), or by swapping the prefix with a backup where
   there is no package manager to do it.

Nothing here changes the system by itself. :func:`build_clone` writes only
into a staging directory; the scripts it writes are what install and
restore, and ``hnx cuda-cc61 install`` runs them only when asked with
``--yes``.

Two facts outside this module decide whether the result runs on a 1080:

* **The driver.** CUDA 13 needs 580.65.06 or newer, and the 590 driver
  branch dropped Pascal. The 580 branch (``nvidia-580xx-dkms`` on Arch) is
  the one that runs both. :func:`make_plan` checks this.
* **The 12.x toolkit.** It has to be installed somewhere (the AUR
  ``cuda-12.9`` package, or NVIDIA's 12.9 runfile with ``--toolkitpath``).
  12.9 is the last release that targets sm_61.
"""
from __future__ import annotations

import json
import logging
import os
import re
import shlex
import shutil
import stat
import subprocess
import sys
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

__all__ = [
    "MODERN_MIN_ARCH",
    "PASCAL_LAST_DRIVER_BRANCH",
    "CUDA13_MIN_DRIVER",
    "ToolkitInfo",
    "PackageOwner",
    "Plan",
    "BuildResult",
    "parse_version",
    "read_toolkit",
    "find_system_toolkit",
    "find_legacy_toolkits",
    "package_owner",
    "detect_native_arch",
    "detect_driver",
    "make_plan",
    "route_args",
    "remap_paths",
    "render_wrapper",
    "render_pkgbuild",
    "build_clone",
    "default_stage_dir",
]

#: The lowest architecture CUDA 13.x can target (Turing, sm_75).
MODERN_MIN_ARCH = 75
#: The last NVIDIA driver branch that supports Pascal. 590 dropped it.
PASCAL_LAST_DRIVER_BRANCH = 580
#: CUDA 13.0's minimum Linux driver.
CUDA13_MIN_DRIVER = (580, 65, 6)
#: Name of the real 13.x nvcc once the router has taken its place.
MODERN_NVCC_NAME = "nvcc.hnx-modern"
#: Written into the cloned toolkit so a later run knows it is a clone.
MANIFEST_NAME = "hypernix-cc61.json"

Runner = Callable[..., "subprocess.CompletedProcess[str]"]


# ---------------------------------------------------------------------------
# Toolkits
# ---------------------------------------------------------------------------


def parse_version(text: str) -> tuple[int, ...]:
    """``"13.0.2"`` -> ``(13, 0, 2)``. Returns ``()`` when there is no number."""
    m = re.search(r"(\d+)(?:\.(\d+))?(?:\.(\d+))?", text or "")
    if not m:
        return ()
    return tuple(int(g) for g in m.groups() if g is not None)


@dataclass(frozen=True)
class ToolkitInfo:
    """One CUDA toolkit on disk."""

    root: Path
    version: tuple[int, ...]

    @property
    def major(self) -> int:
        return self.version[0] if self.version else 0

    @property
    def version_str(self) -> str:
        return ".".join(str(v) for v in self.version)

    @property
    def nvcc(self) -> Path:
        return self.root / "bin" / "nvcc"

    @property
    def can_target_sm61(self) -> bool:
        # 11.x and 12.x both target 5.0 and up; 13.x does not.
        return 0 < self.major < 13

    @property
    def lib_dir(self) -> Path:
        for cand in (self.root / "lib64", self.root / "targets" / "x86_64-linux" / "lib", self.root / "lib"):
            if cand.is_dir():
                return cand
        return self.root / "lib64"

    @property
    def is_hypernix_clone(self) -> bool:
        return (self.root / MANIFEST_NAME).is_file()

    def to_dict(self) -> dict[str, Any]:
        return {
            "root": str(self.root),
            "version": self.version_str,
            "can_target_sm61": self.can_target_sm61,
            "hypernix_clone": self.is_hypernix_clone,
        }


def read_toolkit(root: str | os.PathLike[str], run: Runner | None = None) -> ToolkitInfo | None:
    """Describe the toolkit at *root*, or ``None`` when it is not one.

    ``version.json`` (11.1 and later) first, ``version.txt`` second, and the
    compiler's own ``--version`` last because it means running it.
    """
    root = Path(root)
    if not (root / "bin" / "nvcc").exists() and not (root / "bin" / MODERN_NVCC_NAME).exists():
        return None
    version: tuple[int, ...] = ()
    vjson = root / "version.json"
    if vjson.is_file():
        try:
            data = json.loads(vjson.read_text(encoding="utf-8"))
            version = parse_version(str(data.get("cuda", {}).get("version", "")))
        except (OSError, ValueError, AttributeError):
            logger.debug("cuda_cc61: unreadable %s", vjson, exc_info=True)
    if not version and (root / "version.txt").is_file():
        try:
            version = parse_version((root / "version.txt").read_text(encoding="utf-8"))
        except OSError:
            pass
    if not version:
        nvcc = root / "bin" / MODERN_NVCC_NAME
        if not nvcc.exists():
            nvcc = root / "bin" / "nvcc"
        try:
            out = (run or subprocess.run)(
                [str(nvcc), "--version"], capture_output=True, text=True, timeout=30
            ).stdout
            m = re.search(r"release (\d+\.\d+)", out or "")
            version = parse_version(m.group(1)) if m else ()
        except (OSError, subprocess.SubprocessError):
            pass
    return ToolkitInfo(root=root, version=version)


def _candidates_from_env(env: Mapping[str, str], which: Callable[[str], str | None]) -> list[Path]:
    out: list[Path] = []
    for key in ("CUDA_HOME", "CUDA_PATH", "CUDA_ROOT"):
        if env.get(key):
            out.append(Path(env[key]))
    nvcc = which("nvcc")
    if nvcc:
        out.append(Path(os.path.realpath(nvcc)).parent.parent)
    out += [Path("/opt/cuda"), Path("/usr/local/cuda")]
    return out


def find_system_toolkit(
    env: Mapping[str, str] | None = None,
    which: Callable[[str], str | None] = shutil.which,
    candidates: Iterable[str | os.PathLike[str]] | None = None,
) -> ToolkitInfo | None:
    """The toolkit the system uses by default (``CUDA_HOME``, ``nvcc`` on PATH, /opt/cuda)."""
    env = os.environ if env is None else env
    paths = [Path(p) for p in candidates] if candidates is not None else _candidates_from_env(env, which)
    seen: set[str] = set()
    for p in paths:
        key = os.path.realpath(p)
        if key in seen:
            continue
        seen.add(key)
        info = read_toolkit(p)
        if info is not None:
            return info
    return None


_LEGACY_GLOBS = (
    "/opt/cuda-1[12]*",
    "/opt/cuda1[12]*",
    "/usr/local/cuda-1[12]*",
    "/opt/cuda/legacy/*",
)


def find_legacy_toolkits(
    globs: Sequence[str] = _LEGACY_GLOBS, extra: Iterable[str | os.PathLike[str]] = ()
) -> list[ToolkitInfo]:
    """Every toolkit that can still target sm_61, newest first."""
    import glob as _glob

    found: dict[str, ToolkitInfo] = {}
    paths = [Path(p) for p in extra]
    for pattern in globs:
        paths += [Path(p) for p in sorted(_glob.glob(pattern))]
    for p in paths:
        info = read_toolkit(p)
        if info is not None and info.can_target_sm61:
            found.setdefault(os.path.realpath(p), info)
    return sorted(found.values(), key=lambda t: t.version, reverse=True)


# ---------------------------------------------------------------------------
# The package that owns the toolkit
# ---------------------------------------------------------------------------


@dataclass
class PackageOwner:
    """Which package manager owns a toolkit, and what it says the package holds."""

    manager: str = "none"            # "pacman" | "dpkg" | "rpm" | "none"
    name: str = ""
    version: str = ""
    provides: list[str] = field(default_factory=list)
    files: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["files"] = len(self.files)
        return d


def _run_text(run: Runner, argv: list[str]) -> str | None:
    try:
        proc = run(argv, capture_output=True, text=True, timeout=120)
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0:
        return None
    return proc.stdout or ""


def _pacman_field(info: str, name: str) -> str:
    """One field of ``pacman -Qi`` output; continuation lines joined."""
    value: list[str] = []
    capture = False
    for line in info.splitlines():
        if re.match(rf"^{re.escape(name)}\s*:", line):
            value.append(line.split(":", 1)[1].strip())
            capture = True
        elif capture and line.startswith(" "):
            value.append(line.strip())
        else:
            capture = False
    return " ".join(value)


def package_owner(
    path: str | os.PathLike[str],
    run: Runner | None = None,
    which: Callable[[str], str | None] = shutil.which,
) -> PackageOwner:
    """Ask the package manager who owns *path* (normally ``<root>/bin/nvcc``)."""
    run = run or subprocess.run
    path = str(path)
    if which("pacman"):
        name = _run_text(run, ["pacman", "-Qoq", path])
        if name and name.strip():
            name = name.split()[0]
            info = _run_text(run, ["pacman", "-Qi", name]) or ""
            provides = _pacman_field(info, "Provides")
            files = _run_text(run, ["pacman", "-Qlq", name]) or ""
            return PackageOwner(
                manager="pacman",
                name=name,
                version=_pacman_field(info, "Version"),
                provides=[] if provides in ("", "None") else provides.split(),
                files=[f for f in files.splitlines() if f],
            )
    if which("dpkg"):
        out = _run_text(run, ["dpkg", "-S", path])
        if out and ":" in out:
            name = out.split(":", 1)[0].split(",")[0].strip()
            version = (_run_text(run, ["dpkg-query", "-W", "-f=${Version}", name]) or "").strip()
            files = _run_text(run, ["dpkg", "-L", name]) or ""
            return PackageOwner(manager="dpkg", name=name, version=version,
                                files=[f for f in files.splitlines() if f])
    if which("rpm"):
        name = _run_text(run, ["rpm", "-qf", "--qf", "%{NAME}", path])
        if name and name.strip():
            name = name.strip()
            version = (_run_text(run, ["rpm", "-q", "--qf", "%{VERSION}-%{RELEASE}", name]) or "").strip()
            files = _run_text(run, ["rpm", "-ql", name]) or ""
            return PackageOwner(manager="rpm", name=name, version=version,
                                files=[f for f in files.splitlines() if f])
    return PackageOwner()


# ---------------------------------------------------------------------------
# GPU and driver
# ---------------------------------------------------------------------------


def detect_native_arch() -> int | None:
    """The first GPU's compute capability as a number (61 for a 1080)."""
    try:
        from . import pascal

        info = pascal.detect(0)
        if info.compute:
            return info.compute[0] * 10 + info.compute[1]
    except Exception:  # noqa: BLE001 - detection is best-effort
        logger.debug("cuda_cc61: GPU detection failed", exc_info=True)
    return None


def detect_driver() -> str:
    """The NVIDIA driver version, through :mod:`hypernix.system.gpus`."""
    try:
        from . import gpus

        for card in gpus.detect():
            if card.vendor is gpus.Vendor.NVIDIA and card.driver:
                return card.driver
    except Exception:  # noqa: BLE001 - detection is best-effort
        logger.debug("cuda_cc61: driver detection failed", exc_info=True)
    return ""


# ---------------------------------------------------------------------------
# The plan
# ---------------------------------------------------------------------------


@dataclass
class Plan:
    """What a build would do, and what stands in the way. A pure value."""

    system: ToolkitInfo | None
    legacy: ToolkitInfo | None
    owner: PackageOwner
    native_arch: int | None
    driver: str
    status: str = "ready"            # "ready" | "not-needed" | "blocked" | "installed"
    problems: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    actions: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.status == "ready"

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "system": self.system.to_dict() if self.system else None,
            "legacy": self.legacy.to_dict() if self.legacy else None,
            "owner": self.owner.to_dict(),
            "native_arch": self.native_arch,
            "driver": self.driver,
            "problems": list(self.problems),
            "warnings": list(self.warnings),
            "actions": list(self.actions),
        }


def make_plan(
    system: ToolkitInfo | None,
    legacy: ToolkitInfo | None,
    owner: PackageOwner,
    native_arch: int | None,
    driver: str,
) -> Plan:
    plan = Plan(system=system, legacy=legacy, owner=owner, native_arch=native_arch, driver=driver)

    if system is None:
        plan.status = "blocked"
        plan.problems.append("No CUDA toolkit found (checked CUDA_HOME, nvcc on PATH, /opt/cuda, /usr/local/cuda).")
        return plan
    if system.is_hypernix_clone:
        plan.status = "installed"
        plan.actions.append(f"{system.root} is already a HyperNix cc6.1 clone; 'hnx cuda-cc61 restore' puts the original back.")
        return plan
    if system.major and system.major < 13:
        plan.status = "not-needed"
        plan.actions.append(f"CUDA {system.version_str} still targets sm_61; nothing to change.")
        return plan

    if legacy is None:
        plan.status = "blocked"
        plan.problems.append(
            "No CUDA 12.x toolkit found to build sm_61 with. Install one (on Arch the AUR "
            "package cuda-12.9; elsewhere NVIDIA's 12.9 runfile with --toolkit "
            "--toolkitpath=/opt/cuda-12.9), then run this again or pass --legacy-root."
        )
    elif not legacy.can_target_sm61:
        plan.status = "blocked"
        plan.problems.append(f"{legacy.root} is CUDA {legacy.version_str}, which cannot target sm_61.")

    if native_arch is not None and native_arch >= MODERN_MIN_ARCH:
        plan.warnings.append(
            f"This machine's GPU is compute {native_arch // 10}.{native_arch % 10}, which CUDA 13 "
            "already supports; the clone only matters for building for other cards."
        )
    if driver:
        drv = parse_version(driver)
        if drv and drv[0] > PASCAL_LAST_DRIVER_BRANCH and (native_arch or 0) < MODERN_MIN_ARCH:
            plan.warnings.append(
                f"Driver {driver} is past the {PASCAL_LAST_DRIVER_BRANCH} branch, which was the last "
                "to support Pascal. Programs will not run on a GTX 10-series card until the 580 "
                "driver is installed (nvidia-580xx-dkms on Arch)."
            )
        if drv and drv < CUDA13_MIN_DRIVER:
            plan.warnings.append(
                f"Driver {driver} is older than 580.65.06, which CUDA 13 programs need; "
                "programs built for sm_61 (with 12.x) still run."
            )

    if plan.status == "blocked":
        return plan

    assert legacy is not None
    if owner.manager == "pacman":
        plan.actions += [
            f"Copy the {len(owner.files)} files of pacman package '{owner.name}' {owner.version} into the staging directory.",
            f"Move bin/nvcc aside as bin/{MODERN_NVCC_NAME} and put the sm_61 router in its place.",
            f"Write a PKGBUILD for '{owner.name}-cc61' that provides and conflicts with '{owner.name}'.",
            f"Install: makepkg, then 'sudo pacman -U' (pacman asks before removing '{owner.name}').",
            f"Restore: 'sudo pacman -S {owner.name}'.",
        ]
    else:
        plan.actions += [
            f"Copy {system.root} into the staging directory.",
            f"Move bin/nvcc aside as bin/{MODERN_NVCC_NAME} and put the sm_61 router in its place.",
            f"Install: move {system.root} to a backup beside it and put the clone in its place (needs sudo).",
            "Restore: move the backup back.",
        ]
        if owner.manager in ("dpkg", "rpm"):
            plan.warnings.append(
                f"{owner.manager} owns {system.root}; swapping the prefix leaves the package database "
                "believing the original files are there. Restore before upgrading that package."
            )
    plan.actions.append(f"Compiles for anything below sm_{MODERN_MIN_ARCH} use CUDA {legacy.version_str} at {legacy.root}.")
    return plan


# ---------------------------------------------------------------------------
# The router
#
# route_args is written to run on its own: render_wrapper copies its source
# into the nvcc router script, which must not import hypernix (a build may
# run under any Python, or none of HyperNix's).
# ---------------------------------------------------------------------------


def route_args(argv, env=None, native_arch=None):
    """Decide which compiler an nvcc command line needs: ``"legacy"`` or ``"modern"``.

    Rules, first match wins:

    1. ``HNX_CUDA_FORCE=legacy|modern``.
    2. Architectures named on the command line (``-arch``, ``-code``,
       ``-gencode``/``--generate-code``): any below 7.5 means legacy.
       ``native`` means this machine's GPU; ``all``/``all-major`` follow it.
    3. With none named, ``TORCH_CUDA_ARCH_LIST`` and ``CUDAARCHS``.
    4. With none anywhere, this machine's GPU: a Pascal box gets the
       compiler that can build for it (so ``nvcc --version`` agrees with
       what a bare ``nvcc foo.cu`` would produce).
    """
    import re as _re

    env = {} if env is None else env
    min_arch = 75
    force = (env.get("HNX_CUDA_FORCE") or "").strip().lower()
    if force in ("legacy", "modern"):
        return force
    native = native_arch
    if env.get("HNX_CUDA_NATIVE_ARCH"):
        try:
            native = int(str(env["HNX_CUDA_NATIVE_ARCH"]).replace(".", ""))
        except ValueError:
            pass

    value_flags = ("-arch", "--gpu-architecture", "-code", "--gpu-code", "-gencode", "--generate-code")
    values = []
    i = 0
    args = list(argv)
    while i < len(args):
        a = args[i]
        for flag in value_flags:
            if a == flag and i + 1 < len(args):
                values.append(args[i + 1])
                i += 1
                break
            if a.startswith(flag + "="):
                values.append(a[len(flag) + 1:])
                break
        i += 1

    archs = []
    symbolic = False
    for v in values:
        for num in _re.findall(r"(?:compute|sm|lto)_(\d+)", v):
            archs.append(int(num))
        if _re.search(r"(?:^|[=,\[])(native|all|all-major)(?:$|[,\]])", v):
            symbolic = True
    if archs:
        if min(archs) < min_arch:
            return "legacy"
        if not symbolic:
            return "modern"
    if symbolic or archs:
        return "legacy" if native is not None and native < min_arch else "modern"

    env_archs = []
    for key in ("TORCH_CUDA_ARCH_LIST", "CUDAARCHS"):
        raw = env.get(key) or ""
        for tok in _re.split(r"[;\s,]+", raw):
            tok = tok.strip().upper().replace("+PTX", "")
            m = _re.match(r"^(\d+)(?:\.(\d+))?", tok)
            if not m:
                continue
            if m.group(2) is not None:
                env_archs.append(int(m.group(1)) * 10 + int(m.group(2)))
            else:
                n = int(m.group(1))
                env_archs.append(n if n >= 10 else n * 10)
    if env_archs:
        return "legacy" if min(env_archs) < min_arch else "modern"

    if native is not None and native < min_arch:
        return "legacy"
    return "modern"


def remap_paths(argv, modern_root, legacy_root):
    """Point toolkit paths in *argv* at the 12.x toolkit for a legacy compile.

    Build systems pass the toolkit they found as include and library
    paths (PyTorch's cpp_extension adds ``-I$CUDA_HOME/include`` and
    ``-L$CUDA_HOME/lib64``). A 12.x compiler fed 13.x headers or libcudart
    fails, so every path under the 13.x root is moved to the same place
    under the 12.x root. Paths already inside the 12.x root are left alone
    (it may live inside the 13.x tree when embedded).
    """
    modern = str(modern_root).rstrip("/") + "/"
    legacy = str(legacy_root).rstrip("/") + "/"
    out = []
    for arg in argv:
        idx = arg.find(modern)
        if idx < 0 or arg.find(legacy) == idx or arg[idx:].startswith(legacy):
            out.append(arg)
            continue
        out.append(arg[:idx] + legacy + arg[idx + len(modern):])
    return out


_NO_LINK_FLAGS = (
    "-c", "--compile", "-E", "--preprocess", "-M", "-MM", "--generate-dependencies",
    "--generate-nonsystem-dependencies", "-ptx", "--ptx", "-cubin", "--cubin",
    "-fatbin", "--fatbin", "-dc", "--device-c", "-dw", "--device-w", "-lib", "--lib",
    "-optix-ir", "--optix-ir", "--version", "-V", "--help", "-h", "-dryrun", "--dryrun",
)

_WRAPPER_TEMPLATE = '''#!/usr/bin/env python3
"""nvcc router written by HyperNix (hnx cuda-cc61).

Sends compiles for compute capability below 7.5 to CUDA {legacy_version}
({legacy_nvcc}) and everything else to CUDA {modern_version}
({modern_nvcc}). HNX_CUDA_FORCE=legacy|modern overrides it;
HNX_CUDA_ROUTE_DEBUG=1 prints the choice on stderr.
"""
import os
import sys

MODERN_NVCC = {modern_nvcc!r}
LEGACY_NVCC = {legacy_nvcc!r}
MODERN_ROOT = {modern_root!r}
LEGACY_ROOT = {legacy_root!r}
LEGACY_LIB = {legacy_lib!r}
NATIVE_ARCH = {native_arch!r}
NO_LINK_FLAGS = {no_link!r}


{route_source}


{remap_source}


def main():
    args = sys.argv[1:]
    route = route_args(args, os.environ, NATIVE_ARCH)
    target = LEGACY_NVCC if route == "legacy" else MODERN_NVCC
    if route == "legacy" and MODERN_ROOT and LEGACY_ROOT:
        args = remap_paths(args, MODERN_ROOT, LEGACY_ROOT)
    if (
        route == "legacy"
        and LEGACY_LIB
        and "," not in LEGACY_LIB
        and not os.environ.get("HNX_CC61_NO_RPATH")
        and not any(a in NO_LINK_FLAGS for a in args)
    ):
        # Programs built for sm_61 link 12.x libraries; find them first.
        args = args + ["-Xlinker", "-rpath=" + LEGACY_LIB]
    if os.environ.get("HNX_CUDA_ROUTE_DEBUG"):
        sys.stderr.write("hnx cuda-cc61: %s -> %s\\n" % (route, target))
    os.execv(target, [target] + args)


if __name__ == "__main__":
    main()
'''


def render_wrapper(
    modern_nvcc: str,
    legacy_nvcc: str,
    legacy_lib: str = "",
    native_arch: int | None = None,
    modern_version: str = "13",
    legacy_version: str = "12",
    modern_root: str | None = None,
    legacy_root: str | None = None,
) -> str:
    """The router script that replaces ``bin/nvcc`` in the clone."""
    import inspect

    return _WRAPPER_TEMPLATE.format(
        modern_nvcc=str(modern_nvcc),
        legacy_nvcc=str(legacy_nvcc),
        legacy_lib=str(legacy_lib),
        native_arch=native_arch,
        no_link=tuple(_NO_LINK_FLAGS),
        modern_version=modern_version,
        legacy_version=legacy_version,
        route_source=inspect.getsource(route_args),
        remap_source=inspect.getsource(remap_paths),
        modern_root=str(Path(modern_nvcc).parent.parent) if modern_root is None else str(modern_root),
        legacy_root=str(Path(legacy_nvcc).parent.parent) if legacy_root is None else str(legacy_root),
    )


# ---------------------------------------------------------------------------
# Building the clone
# ---------------------------------------------------------------------------


def default_stage_dir(system: ToolkitInfo) -> Path:
    base = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
    return base / "hypernix" / "cuda-cc61" / (system.version_str or "unknown")


def _pkgver(text: str) -> str:
    """A pacman pkgver: no hyphens or colons. ``1:13.0.2-1`` -> ``13.0.2``."""
    text = text.split(":", 1)[-1]
    text = text.rsplit("-", 1)[0] if "-" in text else text
    return re.sub(r"[^A-Za-z0-9._+]", "_", text) or "0"


def render_pkgbuild(owner: PackageOwner, system: ToolkitInfo, legacy: ToolkitInfo,
                    legacy_owner: PackageOwner | None) -> str:
    name = owner.name or "cuda"
    pkgver = _pkgver(owner.version or system.version_str)
    provides = [f"{name}={pkgver}"] + [p for p in owner.provides if p.split("=")[0] != name]
    depends = []
    if legacy_owner is not None and legacy_owner.manager == "pacman" and legacy_owner.name:
        depends.append(legacy_owner.name)
    q = lambda items: " ".join(shlex.quote(i) for i in items)  # noqa: E731
    return f"""# Written by HyperNix (hnx cuda-cc61). The files are a copy of the
# installed '{name}' package with bin/nvcc replaced by an sm_61 router that
# sends compiles below compute 7.5 to CUDA {legacy.version_str} at {legacy.root}.
# Rebuild after '{name}' is updated: hnx cuda-cc61 build && hnx cuda-cc61 install
pkgname={shlex.quote(name + '-cc61')}
pkgver={pkgver}
pkgrel=1
pkgdesc="CUDA {system.version_str} with compute capability 6.1 builds routed to CUDA {legacy.version_str} (HyperNix)"
arch=('x86_64')
url='https://github.com/trail-b1az3r/HyperNix-pip'
license=('custom:NVIDIA')
provides=({q(provides)})
conflicts=({shlex.quote(name)})
depends=({q(depends)})
options=('!strip' '!debug' 'staticlibs' '!emptydirs')

package() {{
  cp -a "$startdir/root/." "$pkgdir/"
}}
"""


@dataclass
class BuildResult:
    stage: Path
    root: Path
    clone_root: Path
    wrapper: Path
    pkgbuild: Path | None
    install_script: Path
    restore_script: Path
    manifest: Path
    copied_files: int

    def to_dict(self) -> dict[str, Any]:
        return {k: (str(v) if isinstance(v, Path) else v) for k, v in asdict(self).items()}


def _copy_entry(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if src.is_symlink():
        if dst.is_symlink() or dst.exists():
            dst.unlink()
        os.symlink(os.readlink(src), dst)
    elif src.is_dir():
        dst.mkdir(parents=True, exist_ok=True)
        shutil.copystat(src, dst, follow_symlinks=False)
    elif src.exists():
        try:
            if dst.exists():
                dst.unlink()
            os.link(src, dst)        # same filesystem: no second copy of gigabytes
        except OSError:
            shutil.copy2(src, dst, follow_symlinks=False)


def _under(base: Path, absolute: str | Path) -> Path:
    return base / str(absolute).lstrip("/")


def build_clone(
    plan: Plan,
    stage: str | os.PathLike[str] | None = None,
    *,
    embed_legacy: bool = False,
    legacy_owner: PackageOwner | None = None,
) -> BuildResult:
    """Clone and modify the toolkit into *stage*. Touches nothing outside it."""
    if plan.status != "ready" or plan.system is None or plan.legacy is None:
        raise RuntimeError("the plan is not ready: " + "; ".join(plan.problems or [plan.status]))
    system, legacy, owner = plan.system, plan.legacy, plan.owner
    stage = Path(stage) if stage is not None else default_stage_dir(system)
    root = stage / "root"
    if root.exists():
        shutil.rmtree(root)
    root.mkdir(parents=True)

    # 1. Clone.
    copied = 0
    sys_root = Path(os.path.realpath(system.root))
    if owner.manager in ("pacman", "dpkg", "rpm") and owner.files:
        for f in owner.files:
            src = Path(f.rstrip("/")) if f != "/" else None
            if src is None or str(src) in ("", "/"):
                continue
            _copy_entry(src, _under(root, src))
            copied += 1
    else:
        for dirpath, dirnames, filenames in os.walk(sys_root):
            d = Path(dirpath)
            _copy_entry(d, _under(root, d))
            for name in dirnames + filenames:
                p = d / name
                if p.is_symlink() or not p.is_dir():
                    _copy_entry(p, _under(root, p))
                    copied += 1
    clone_root = _under(root, sys_root)

    # 2. Bring the legacy toolkit in, or point at where it already is.
    legacy_root = Path(os.path.realpath(legacy.root))
    if embed_legacy:
        target = sys_root / "legacy" / (legacy.version_str or "12")
        for dirpath, dirnames, filenames in os.walk(legacy_root):
            d = Path(dirpath)
            rel = d.relative_to(legacy_root)
            _copy_entry(d, _under(root, target / rel))
            for name in dirnames + filenames:
                p = d / name
                if p.is_symlink() or not p.is_dir():
                    _copy_entry(p, _under(root, target / rel / name))
        legacy_root = target
    legacy_lib = legacy_root / legacy.lib_dir.relative_to(legacy.root)

    # 3. Modify: the real nvcc steps aside for the router.
    bin_dir = clone_root / "bin"
    real = bin_dir / "nvcc"
    moved = bin_dir / MODERN_NVCC_NAME
    if not real.exists() and not real.is_symlink():
        raise RuntimeError(f"the clone has no bin/nvcc at {real}")
    if moved.exists() or moved.is_symlink():
        moved.unlink()
    # A hard link shares the inode with the installed nvcc; rename, never
    # write through it.
    os.replace(real, moved)
    wrapper_text = render_wrapper(
        modern_nvcc=str(sys_root / "bin" / MODERN_NVCC_NAME),
        legacy_nvcc=str(legacy_root / "bin" / "nvcc"),
        legacy_lib=str(legacy_lib),
        native_arch=plan.native_arch,
        modern_version=system.version_str,
        legacy_version=legacy.version_str,
    )
    real.write_text(wrapper_text, encoding="utf-8")
    real.chmod(0o755)

    manifest = clone_root / MANIFEST_NAME
    manifest.write_text(json.dumps({
        "tool": "hypernix cuda-cc61",
        "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "system": system.to_dict(),
        "legacy": {"root": str(legacy_root), "version": legacy.version_str, "embedded": embed_legacy},
        "package": {"manager": owner.manager, "name": owner.name, "version": owner.version},
        "native_arch": plan.native_arch,
    }, indent=2) + "\n", encoding="utf-8")

    # 4. How to put it in place, and how to take it back out.
    pkgbuild: Path | None = None
    q = shlex.quote
    if owner.manager == "pacman":
        pkgbuild = stage / "PKGBUILD"
        pkgbuild.write_text(render_pkgbuild(owner, system, legacy, legacy_owner), encoding="utf-8")
        install = (
            "#!/bin/sh\nset -eu\n"
            f"cd {q(str(stage))}\n"
            "# Uncompressed: the toolkit is gigabytes and is only installed here.\n"
            "PKGEXT=.pkg.tar makepkg -f --noextract\n"
            f"sudo pacman -U ./{owner.name}-cc61-*.pkg.tar\n"
        )
        restore = f"#!/bin/sh\nset -eu\nsudo pacman -S {q(owner.name)}\n"
    else:
        backup = f"{sys_root}.hnx-backup-{system.version_str or 'orig'}"
        install = (
            "#!/bin/sh\nset -eu\n"
            f"test ! -e {q(backup)} || {{ echo 'backup already exists: {backup}' >&2; exit 1; }}\n"
            f"sudo mv {q(str(sys_root))} {q(backup)}\n"
            f"sudo cp -a {q(str(clone_root))} {q(str(sys_root))}\n"
        )
        restore = (
            "#!/bin/sh\nset -eu\n"
            f"test -d {q(backup)} || {{ echo 'no backup at {backup}' >&2; exit 1; }}\n"
            f"sudo rm -rf {q(str(sys_root))}\n"
            f"sudo mv {q(backup)} {q(str(sys_root))}\n"
        )
    install_script = stage / "install.sh"
    restore_script = stage / "restore.sh"
    for path, text in ((install_script, install), (restore_script, restore)):
        path.write_text(text, encoding="utf-8")
        path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)

    return BuildResult(
        stage=stage,
        root=root,
        clone_root=clone_root,
        wrapper=real,
        pkgbuild=pkgbuild,
        install_script=install_script,
        restore_script=restore_script,
        manifest=manifest,
        copied_files=copied,
    )


def gather(
    legacy_root: str | os.PathLike[str] | None = None,
    system_root: str | os.PathLike[str] | None = None,
) -> tuple[Plan, PackageOwner | None]:
    """Detect everything and make the plan. The one function that looks at the machine."""
    system = read_toolkit(system_root) if system_root else find_system_toolkit()
    if legacy_root:
        legacy = read_toolkit(legacy_root)
    else:
        legacies = [t for t in find_legacy_toolkits()
                    if system is None or os.path.realpath(t.root) != os.path.realpath(system.root)]
        legacy = legacies[0] if legacies else None
    owner = package_owner(system.nvcc) if system else PackageOwner()
    legacy_owner = package_owner(legacy.nvcc) if legacy else None
    plan = make_plan(system, legacy, owner, detect_native_arch(), detect_driver())
    return plan, legacy_owner


if __name__ == "__main__":  # pragma: no cover
    from .cuda_cc61_cli import main as _main

    sys.exit(_main())
