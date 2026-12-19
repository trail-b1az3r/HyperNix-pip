"""hyperlink.managed — running a model without LM Studio.

HyperLink could reach exactly one thing: an LM Studio server somebody had
started by hand, on the machine, with the right settings. So the server
could hold forty GGUFs and serve none of them, and "switch model" meant
alt-tabbing on the PC.

This owns a llama.cpp server process instead. It starts it, knows what it
is serving, and stops it — which is what makes load, unload and switch
real operations rather than instructions to go and do something manually.

Where the weights go
--------------------
The request was specific about this and it is the part that decides
whether a model runs at all on a given machine: a configurable number of
layers on the GPU with the remainder in system RAM, and placement across
GPU, RAM, swap and CPU.

``Placement`` is that decision, and it can be:

* **explicit** — "31 layers on the GPU", because somebody who has tuned
  their own machine should not have their number second-guessed, and
* **worked out** — from the model's size, the free VRAM and the free RAM,
  for somebody who has not.

The automatic path is deliberately conservative. Guessing one layer too
many does not degrade gracefully: CUDA returns out-of-memory at load and
the model does not run at all, so the headroom below is not timidity, it
is the difference between "slower than it could be" and "does not work".

Swap is reported and never targeted. A model paging through swap produces
tokens at a rate that reads as a hang, and offering it as a placement
would be offering something nobody wants; what swap is for here is
explaining *why* a model was refused.
"""
from __future__ import annotations

import logging
import os
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from hypernix.security.safeurl import urlopen as safe_urlopen

from .offload import Offload

logger = logging.getLogger(__name__)

__all__ = [
    "Placement",
    "plan_placement",
    "ManagedModel",
    "ManagedRunner",
    "ManagedError",
    "BACKENDS",
    "MULTILAMA_FORKS",
    "fork_argv",
]

#: Backends a caller may ask for. `auto` picks by what the machine has.
#:
#: The llama.cpp ones differ by compute API rather than by code path:
#: CUDA on NVIDIA, Vulkan on nearly anything with a GPU including AMD and
#: Intel, CPU when there is nothing to offload to.
#:
#: ``multilama`` (0.72.8) serves through a llama.cpp fork from
#: :mod:`hypernix.models.multilama` instead: ``multilama`` picks the fork
#: the file needs (ik_llama.cpp when it needs none), ``multilama-<fork>``
#: names one. ``auto`` also goes there by itself when a GGUF carries
#: types only a fork knows -- see :mod:`hypernix.quant.forktypes`.
MULTILAMA_FORKS = ("ik", "prismml", "kobold", "nanbeige")
BACKENDS = ("auto", "cuda", "vulkan", "cpu", "hnx-cuda", "hnx-cpu", "multilama",
            *(f"multilama-{fork}" for fork in MULTILAMA_FORKS),
            # 0.73.0: Strife, HyperNix's own GGUF runtime (hypernix.strife):
            # no llama.cpp at all. CPU in alpha 1.
            "strife")

#: Leave this much VRAM alone. The display server wants some, the CUDA
#: context itself wants some, and fragmentation takes more than the
#: arithmetic suggests. 12% plus a fixed floor is what stops an automatic
#: plan from being one layer too optimistic — which is not a small
#: degradation, it is a load that fails outright.
VRAM_HEADROOM_FRACTION = 0.12
VRAM_HEADROOM_BYTES = 512 * 1024 * 1024

#: The same for system RAM, and larger: everything else on the machine is
#: also using it, and an OOM killer takes the whole process.
RAM_HEADROOM_FRACTION = 0.20

#: How long to wait for a freshly started server to answer. Loading a 70B
#: off a spinning disk genuinely takes this long, and a timeout that
#: fires early looks exactly like a crash.
DEFAULT_START_TIMEOUT = 300.0


def _fork_for(backend: str, verdict) -> str:
    """The multilama fork to serve with, or ``""`` for the hnx build."""
    if backend.startswith("multilama-"):
        return backend.split("-", 1)[1]
    if backend == "multilama":
        return verdict.runtime if verdict.needs_fork else "ik"
    if backend == "auto" and verdict.needs_fork:
        return verdict.runtime
    if verdict.needs_fork:
        raise ManagedError(
            f"This model needs the {verdict.runtime} llama.cpp fork ({verdict.why}); the "
            f"{backend} backend cannot load it. Use --backend multilama, or auto."
        )
    return ""


class _OutputTail:
    """Reads a server's output as it is written, keeping the last lines.

    llama-server logs every tensor it loads -- hundreds of kilobytes for
    an ordinary model -- and its output went to a pipe nothing read until
    a load had already failed. Past the pipe's 64 KB the server blocks on
    its next write, mid-load: `runner start` waited out its timeout on a
    model that never finished loading (0.72.8.post2), and one that did
    load could freeze later on its request logs. Reading as it arrives
    keeps the server writing; the tail is still what a failure reports.
    """

    def __init__(self, process: subprocess.Popen, keep: int = 400) -> None:
        self._lines: deque[str] = deque(maxlen=keep)
        self._thread = threading.Thread(
            target=self._read, args=(getattr(process, "stdout", None),),
            name="hnx-runner-output", daemon=True)
        self._thread.start()

    def _read(self, stream: Any) -> None:
        if stream is None:
            return
        try:
            for line in stream:
                self._lines.append(line)
        except (OSError, ValueError):  # the pipe closed under us: the process is gone
            pass

    def text(self, wait: float = 2.0) -> str:
        """What was said so far, after up to *wait* seconds for the rest."""
        self._thread.join(wait)
        return "".join(self._lines)


def _start_server(argv: list[str], **kwargs: Any) -> subprocess.Popen:
    """Start a model server with its output drained (see :class:`_OutputTail`)."""
    process = subprocess.Popen(  # noqa: S603 - argv list, never a shell
        argv, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, **kwargs,
    )
    process.output_tail = _OutputTail(process)  # type: ignore[attr-defined]
    return process


#: Programs a runner starts. A process holding the runner's port is taken
#: for one of ours, left behind, only when it is one of these.
_RUNNER_PROGRAMS = ("llama-server", "koboldcpp")
_RUNNER_MODULES = ("hypernix.strife.server", "hypernix.hyperlink.brewed_server", "hypernix.strife")


def _port_in_use(host: str, port: int) -> bool:
    """True if something already listens on *host*:*port*."""
    import socket

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.5)
        # A connect probe, not a bind: a wildcard listen address is probed on loopback.
        wildcard = host in ("0.0.0.0", "")  # nosec B104 - compared, never bound
        return sock.connect_ex(("127.0.0.1" if wildcard else host, int(port))) == 0


def _is_runner_argv(argv: list[str], port: int) -> bool:
    """Whether *argv* is a model server a runner starts, on *port*."""
    if not argv:
        return False
    on_port = any(a == "--port" and i + 1 < len(argv) and argv[i + 1] == str(port)
                  for i, a in enumerate(argv))
    if not on_port:
        return False
    program = os.path.basename(argv[0]).lower()
    if any(program.startswith(name) for name in _RUNNER_PROGRAMS):
        return True
    return any(module in argv for module in _RUNNER_MODULES)


def _left_behind_runners(port: int) -> list[int]:
    """Process ids of this user's model servers on *port* (Linux /proc).

    A T1 server that stopped without unloading -- a crash, a kill, a
    restart -- leaves its llama-server running and holding the port. The
    next runner's server then cannot bind, and the old one answers the
    health check in its place.
    """
    proc = Path("/proc")
    if not proc.is_dir():
        return []
    uid = os.getuid() if hasattr(os, "getuid") else None
    found = []
    for entry in proc.iterdir():
        if not entry.name.isdigit() or int(entry.name) == os.getpid():
            continue
        try:
            if uid is not None and entry.stat().st_uid != uid:
                continue
            raw = (entry / "cmdline").read_bytes()
        except OSError:
            continue
        argv = [part.decode("utf-8", "replace") for part in raw.split(b"\0") if part]
        if _is_runner_argv(argv, port):
            found.append(int(entry.name))
    return found


def _with_offload(placement: Placement, offload: Offload) -> Placement:
    """*placement*, saying what CPU offloading keeps in RAM."""
    if not offload.any:
        return placement
    from dataclasses import replace

    said = offload.describe()
    return replace(placement, offload=said,
                   reason=f"{placement.reason}; {said}" if placement.reason else said)


def fork_argv(fork: str, binary: str | Path, model: Path, *, host: str, port: int,
              gpu_layers: int, context: int, alias: str, extra: tuple[str, ...] | list[str] = ()) -> list[str]:
    """The command line that starts a fork's server.

    KoboldCpp spells its flags its own way; the others are llama-server.
    """
    if fork == "kobold":
        argv = [str(binary), "--model", str(model), "--host", host, "--port", str(int(port))]
        if gpu_layers:
            argv += ["--gpulayers", str(int(gpu_layers))]
        if context:
            argv += ["--contextsize", str(int(context))]
        return argv
    argv = [str(binary), "-m", str(model), "--host", host, "--port", str(int(port))]
    if gpu_layers:
        argv += ["-ngl", str(int(gpu_layers))]
    if context:
        argv += ["-c", str(int(context))]
    if alias:
        argv += ["--alias", alias]
    return argv + [str(a) for a in extra]


def _library_env(bin_dir: Path) -> dict[str, str]:
    """The environment llama-server needs to find its own libraries.

    A build tree keeps libggml, libllama and the rest next to the binary
    rather than installing them, and the binary does not always carry an
    rpath that finds them. Inheriting the parent environment unchanged
    gets "error while loading shared libraries: libggml.so" — which reads
    like a broken build and is a missing search path.

    Prepended, not replaced: an operator who has set one for a reason
    keeps it.
    """
    import os

    environment = dict(os.environ)
    variable = "DYLD_LIBRARY_PATH" if sys.platform == "darwin" else "LD_LIBRARY_PATH"
    existing = environment.get(variable, "")
    environment[variable] = (
        f"{bin_dir}{os.pathsep}{existing}" if existing else str(bin_dir)
    )
    return environment


class ManagedError(RuntimeError):
    """A model could not be started, stopped, or asked about."""


@dataclass
class Placement:
    """Where a model's weights are going to sit."""

    #: Layers to put on the GPU. 0 means everything in system RAM.
    gpu_layers: int = 0
    #: What the model has in total, so "31 of 33" can be shown rather
    #: than a bare number that means nothing without it.
    total_layers: int = 0
    backend: str = "cpu"
    #: Bytes expected on the card and in RAM. Estimates — the real split
    #: is llama.cpp's to make — but close enough to refuse a model that
    #: cannot fit anywhere.
    vram_bytes: int = 0
    ram_bytes: int = 0
    #: Swap in use on this machine. Reported, never planned into: a model
    #: paging through swap produces tokens at a rate that reads as a
    #: hang.
    swap_used_bytes: int = 0
    #: Why this plan, in a sentence somebody can disagree with.
    reason: str = ""
    #: True when the caller said so rather than this working it out.
    explicit: bool = False
    #: What else is kept in system RAM (0.72.8rc1): experts, the KV cache.
    offload: str = ""

    @property
    def fully_offloaded(self) -> bool:
        return bool(self.total_layers) and self.gpu_layers >= self.total_layers

    def to_dict(self) -> dict[str, Any]:
        return {
            "gpu_layers": self.gpu_layers,
            "total_layers": self.total_layers,
            "backend": self.backend,
            "vram_bytes": self.vram_bytes,
            "ram_bytes": self.ram_bytes,
            "swap_used_bytes": self.swap_used_bytes,
            "fully_offloaded": self.fully_offloaded,
            "offload": self.offload,
            "explicit": self.explicit,
            "reason": self.reason,
        }


def _free_memory() -> tuple[int, int, int]:
    """``(free_ram, total_ram, swap_used)``, or zeros when unknowable."""
    try:
        import psutil
    except ImportError:
        return 0, 0, 0
    try:
        virtual = psutil.virtual_memory()
        swap = psutil.swap_memory()
        return int(virtual.available), int(virtual.total), int(swap.used)
    except Exception:  # noqa: BLE001 - a missing reading is not an error
        return 0, 0, 0


def _free_vram() -> tuple[int, int]:
    """``(free, total)`` VRAM in bytes across every card."""
    try:
        from ..system import gpus

        cards = gpus.detect()
    except Exception as exc:  # noqa: BLE001 - no vendor tool is guaranteed
        logger.debug("managed: no GPU detected: %s", exc)
        return 0, 0
    total = used = 0
    for card in cards:
        card_total = getattr(card, "memory_total_mb", None)
        card_used = getattr(card, "memory_used_mb", None)
        if card_total:
            total += int(card_total) * 1024 * 1024
        if card_used:
            used += int(card_used) * 1024 * 1024
    return max(0, total - used), total


def _detect_backend(vram_total: int) -> str:
    """What this machine can actually use.

    CUDA when there is an NVIDIA card, Vulkan when there is some other
    one, CPU otherwise. Asked of the hardware rather than configured,
    because a configured backend that is not there fails at load with a
    message about a shared library.
    """
    try:
        from ..system import gpus

        cards = gpus.detect()
    except Exception:  # noqa: BLE001
        return "cpu"
    vendors = {str(getattr(c, "vendor", "")).lower() for c in cards}
    if "nvidia" in vendors:
        return "cuda"
    if vendors & {"amd", "intel"}:
        return "vulkan"
    return "cpu" if not vram_total else "vulkan"


def plan_placement(
    *,
    file_bytes: int,
    total_layers: int = 0,
    gpu_layers: int | None = None,
    backend: str = "auto",
    context_length: int = 0,
    vram_free: int | None = None,
    ram_free: int | None = None,
) -> Placement:
    """Decide where the weights go.

    *gpu_layers* is honoured when given — somebody who has tuned their
    own machine should not have their number second-guessed — and worked
    out otherwise.
    """
    if backend not in BACKENDS:
        raise ManagedError(
            f"Unknown backend {backend!r}. Available: {', '.join(BACKENDS)}"
        )
    if backend == "strife":
        ram_available, _ram_total, swap_used = _free_memory()
        if ram_free is not None:
            ram_available = ram_free
        reason = "Strife (HyperNix's own runtime): every layer on the CPU, weights memory-mapped"
        if gpu_layers:
            reason += "; Strife alpha 1 has no GPU offload yet"
        if ram_available and file_bytes > ram_available:
            reason += "; the file is larger than free RAM and will be read from disk as needed"
        return Placement(gpu_layers=0, total_layers=total_layers, backend="cpu",
                         ram_bytes=file_bytes, swap_used_bytes=swap_used, reason=reason,
                         explicit=True)

    ram_available, _ram_total, swap_used = _free_memory()
    if ram_free is not None:
        ram_available = ram_free
    vram_available, vram_total = _free_vram()
    if vram_free is not None:
        vram_available, vram_total = vram_free, max(vram_total, vram_free)

    resolved = (_detect_backend(vram_total) if backend == "auto" or backend.startswith("multilama")
                else backend)
    on_cpu = resolved in ("cpu", "hnx-cpu")

    if on_cpu or not vram_available:
        reason = (
            "running entirely on the CPU"
            if on_cpu
            else "no GPU memory is free, so everything is in system RAM"
        )
        # The tightest fit there is, and the one most worth warning
        # about: everything is in RAM, so if it does not fit there the
        # machine starts swapping and generation slows to something that
        # reads as a hang. Said rather than refused -- somebody may know
        # something this does not -- but not silent.
        if ram_available and file_bytes > ram_available * (1 - RAM_HEADROOM_FRACTION):
            reason += (
                f" — and this will be tight: {file_bytes} bytes against "
                f"{ram_available} free, so expect swapping"
            )
        return Placement(
            gpu_layers=0, total_layers=total_layers, backend=resolved,
            ram_bytes=file_bytes, swap_used_bytes=swap_used,
            explicit=gpu_layers is not None,
            reason=reason,
        )

    # The KV cache lives on the card too, and it scales with context. A
    # plan that budgets only for weights is the plan that loads and then
    # runs out of memory on a long conversation.
    kv_bytes = int(context_length * 0.5 * 1024) if context_length else 0
    usable = max(
        0,
        int(vram_available * (1 - VRAM_HEADROOM_FRACTION))
        - VRAM_HEADROOM_BYTES
        - kv_bytes,
    )

    if gpu_layers is not None:
        chosen = max(0, int(gpu_layers))
        if total_layers:
            chosen = min(chosen, total_layers)
        per_layer = file_bytes / total_layers if total_layers else 0
        return Placement(
            gpu_layers=chosen, total_layers=total_layers, backend=resolved,
            vram_bytes=int(per_layer * chosen),
            ram_bytes=int(file_bytes - per_layer * chosen),
            swap_used_bytes=swap_used, explicit=True,
            reason=f"{chosen} layer(s) on the GPU, as asked",
        )

    if not total_layers:
        # No layer count to divide by. All or nothing, decided on whether
        # the whole file fits — a partial offload needs a denominator.
        if file_bytes and usable >= file_bytes:
            return Placement(
                gpu_layers=999, total_layers=0, backend=resolved,
                vram_bytes=file_bytes, swap_used_bytes=swap_used,
                reason="the whole model fits in VRAM (layer count unknown, so all of it)",
            )
        return Placement(
            gpu_layers=0, total_layers=0, backend=resolved,
            ram_bytes=file_bytes, swap_used_bytes=swap_used,
            reason="layer count unknown and the model does not clearly fit, so RAM",
        )

    per_layer = file_bytes / total_layers
    fit = int(usable // per_layer) if per_layer else 0
    fit = max(0, min(fit, total_layers))

    if fit >= total_layers:
        reason = f"all {total_layers} layers fit in VRAM with room for the KV cache"
    elif fit:
        reason = (
            f"{fit} of {total_layers} layers fit in the VRAM that is free; "
            f"the rest run from system RAM"
        )
    else:
        reason = "not enough free VRAM for even one layer, so everything is in RAM"

    remaining = int(file_bytes - per_layer * fit)
    if ram_available and remaining > ram_available * (1 - RAM_HEADROOM_FRACTION):
        reason += (
            f" — and this will be tight: {remaining} bytes in RAM against "
            f"{ram_available} free"
        )

    return Placement(
        gpu_layers=fit, total_layers=total_layers, backend=resolved,
        vram_bytes=int(per_layer * fit), ram_bytes=remaining,
        swap_used_bytes=swap_used, reason=reason,
    )


@dataclass
class ManagedModel:
    """What is loaded right now."""

    model_id: str
    path: str
    port: int
    placement: Placement
    started_at: float
    context_length: int = 0
    pid: int = 0
    #: What a client talks to. OpenAI-compatible, so the existing bridge
    #: client works against it unchanged — which is the point: nothing
    #: downstream has to learn a second protocol.
    base_url: str = ""
    #: The vision projector loaded with it, "" for none. A model takes
    #: images through the runner exactly when this is set.
    mmproj: str = ""

    @property
    def supports_images(self) -> bool:
        return bool(self.mmproj)

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "path": self.path,
            "port": self.port,
            "pid": self.pid,
            "base_url": self.base_url,
            "context_length": self.context_length,
            "started_at": self.started_at,
            "uptime_seconds": round(max(0.0, time.time() - self.started_at), 1),
            "placement": self.placement.to_dict(),
            "mmproj": self.mmproj,
            "supports_images": self.supports_images,
        }


class ManagedRunner:
    """The llama.cpp server process this server owns.

    One model at a time, on purpose. Two would need VRAM accounting
    between them and a policy for what to evict, and "switch model" is
    what was asked for — not "run several and route between them", which
    the registry and the routing cascade already do for backends that
    exist.
    """

    def __init__(self, *, port: int = 8781, host: str = "127.0.0.1") -> None:
        self.host = host
        self.port = port
        self._lock = threading.Lock()
        self._process: subprocess.Popen | None = None
        self._current: ManagedModel | None = None

    # -- state ----------------------------------------------------------

    @property
    def current(self) -> ManagedModel | None:
        """What is loaded, or None.

        Checks the process is still alive rather than trusting the
        record: llama.cpp exits on its own when a load fails after the
        fork — a GGUF it cannot read, a CUDA allocation it cannot make —
        and a runner that kept reporting it as loaded would send every
        request to a socket nobody is listening on.
        """
        with self._lock:
            process = self._process
            if process is not None:
                returncode = process.poll()
                if returncode is not None:
                    model_id = self._current.model_id if self._current else "?"
                    output_tail = getattr(process, "output_tail", None)
                    try:
                        output = output_tail.text(wait=0.25).strip() if output_tail else ""
                    except Exception:  # noqa: BLE001 - diagnostics must not break status reads
                        output = ""
                    if output:
                        logger.warning(
                            "managed: the server for %s exited with %s\nLast output:\n%s",
                            model_id, returncode, output[-2000:],
                        )
                    else:
                        logger.warning(
                            "managed: the server for %s exited with %s", model_id, returncode,
                        )
                    self._process = None
                    self._current = None
            return self._current

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}"

    # -- lifecycle ------------------------------------------------------

    def load(
        self,
        path: str | Path,
        *,
        model_id: str = "",
        gpu_layers: int | None = None,
        backend: str = "auto",
        context_length: int = 0,
        total_layers: int = 0,
        timeout: float = DEFAULT_START_TIMEOUT,
        mmproj: str | None = None,
        offload: Offload | None = None,
        strife_build: str | None = None,
    ) -> ManagedModel:
        """Start serving *path*, replacing whatever was running.

        *strife_build* (backend ``strife`` only) names a Strife build the
        user registered with ``hnx strife build``; ``None`` uses the default
        build, ``"builtin"`` the Strife in this package.

        *offload* keeps parts of the model in system RAM
        (:class:`hypernix.hyperlink.offload.Offload`): a mixture-of-experts
        model's experts, the KV cache. A native HyperNix model is split by
        *gpu_layers* instead -- the rest of its blocks stay in RAM.

        *mmproj* is the vision projector: ``None`` finds the one beside
        the model (``mmproj-*.gguf``), ``""`` loads none.

        Unloads first rather than starting a second process: two
        llama.cpp servers on one machine will each try to take the VRAM
        the other has, and the failure is an out-of-memory on the one
        that was working.
        """
        model_path = Path(path).expanduser()
        from .brewed import is_brewed_dir

        if is_brewed_dir(model_path) and backend == "strife":
            # Strife runs the GGUF form: hnx0xv4 for V4, hnx0xv4-1 / hnx0xv3* (through
            # PyTorch) for V4.1 and the V3 family, llama for V2.
            import json as _json

            config = _json.loads((model_path / "config.json").read_text(encoding="utf-8"))
            model_id = model_id or str(config.get("name") or model_path.name).lower()
            model_path = brewed_gguf_for_strife(model_path)
        elif is_brewed_dir(model_path):
            converted = brewed_gguf_for(model_path)
            if converted is None:
                return self._load_brewed(model_path, model_id=model_id, backend=backend,
                                         timeout=timeout, gpu_layers=gpu_layers)
            # The same model through llama.cpp: a KV cache, quantised
            # weights, and the GPU layer split, none of which the PyTorch
            # server has.
            import json as _json

            config = _json.loads((model_path / "config.json").read_text(encoding="utf-8"))
            model_id = model_id or str(config.get("name") or model_path.name).lower()
            total_layers = total_layers or int(config.get("n_layers") or 0)
            model_path = converted
        if not model_path.is_file():
            raise ManagedError(f"No such model: {model_path}")
        if backend == "strife":
            return self._load_strife(model_path, model_id=model_id, timeout=timeout,
                                     context_length=context_length, gpu_layers=gpu_layers,
                                     build_name=strife_build)

        from ..quant.gguf import GGUFError, GGUFFile
        from ..quant.runtime_bridge import BridgeError, find_build, find_mmproj, serve_argv

        try:
            header = GGUFFile.read(model_path)
        except (GGUFError, OSError):
            header = None           # llama-server says what is wrong with it
        types = (frozenset(int(t.ggml_type) for t in header.tensors)
                 if header is not None else frozenset())
        if header is not None and header.metadata.get("general.architecture") == "hypernix":
            raise ManagedError(_hypernix_architecture_message(model_path))
        from ..quant.forktypes import which_runtime

        verdict = which_runtime(types, header.metadata if header is not None else None)
        if header is not None and not verdict.runtime:
            raise ManagedError(f"{model_path.name} cannot be loaded: {verdict.why}.")
        offload = offload or Offload()
        fork = _fork_for(backend, verdict)
        if fork:
            return self._load_fork(
                fork, model_path, model_id=model_id, gpu_layers=gpu_layers,
                context_length=context_length, total_layers=total_layers,
                timeout=timeout, why=verdict.why if verdict.needs_fork else "",
                offload=offload,
            )
        arch = str(header.metadata.get("general.architecture") or "") if header is not None else ""
        try:
            build = find_build(need=types, gpu=backend not in CPU_BACKENDS,
                               stock_ok=not arch.startswith("hnx"))
        except BridgeError as exc:
            raise ManagedError(
                f"{exc}\n\nThis is what HyperNix serves models with when LM "
                f"Studio is not involved."
            ) from exc
        missing = build.missing(types)
        if missing:
            # Refused here, in words, rather than handed to llama-server
            # to fail on as "invalid ggml type 210. should be in [0, 43)".
            raise ManagedError(_unreadable_types_message(model_path, build, missing))
        if not getattr(build, "gpu_backends", None):
            if backend in GPU_ONLY_BACKENDS:
                # A CPU-only llama-server ignores -ngl: --backend hnx-cuda ran
                # every layer on the CPU at ~12 tokens/s while the runner said
                # the model was on the card (0.73.3).
                raise ManagedError(_no_gpu_build_message(build, backend))
            if backend == "auto":
                backend = "cpu"   # what the build will do anyway; say so in the plan

        placement = plan_placement(
            file_bytes=model_path.stat().st_size,
            total_layers=total_layers,
            # Experts in RAM: what is left is small, so every layer goes on
            # the GPU unless told otherwise -- the usual `-ngl 99 --cpu-moe`.
            gpu_layers=gpu_layers if gpu_layers is not None or not offload.cpu_moe else 999,
            backend=backend,
            context_length=context_length,
        )
        placement = _with_offload(placement, offload)

        self.unload()

        projector = find_mmproj(model_path) if mmproj is None else (
            Path(mmproj).expanduser() if mmproj else None)
        if projector is not None and not projector.is_file():
            raise ManagedError(f"No vision projector at {projector}.")
        argv = serve_argv(
            build, model_path, host=self.host, port=self.port,
            gpu_layers=placement.gpu_layers, context=context_length,
            alias=model_id or model_path.stem, mmproj=projector,
            extra=offload.llama_argv(),
        )
        logger.info("managed: starting %s", " ".join(argv))
        try:
            process = self._spawn(argv, env=_library_env(build.bin_dir))
        except OSError as exc:
            raise ManagedError(f"Could not start {argv[0]}: {exc}") from exc

        record = ManagedModel(
            model_id=model_id or model_path.stem,
            path=str(model_path),
            port=self.port,
            placement=placement,
            started_at=time.time(),
            context_length=context_length,
            pid=process.pid,
            base_url=self.base_url,
            mmproj=str(projector) if projector else "",
        )

        with self._lock:
            self._process = process
            self._current = record

        if not self._wait_until_ready(process, timeout):
            code = process.poll()
            output = self._drain(process)
            self.unload()
            what = (f"llama-server exited (code {code}) while loading {record.model_id}"
                    if code is not None
                    else f"{record.model_id} did not start within {timeout:.0f}s")
            raise ManagedError(
                f"{what}.\n"
                f"Placement was: {placement.reason}\n"
                f"Last output:\n{output[-2000:]}"
            )
        return record

    def _load_fork(self, fork: str, model_path: Path, *, model_id: str, gpu_layers: int | None,
                   offload: Offload | None = None,
                   context_length: int, total_layers: int, timeout: float, why: str) -> ManagedModel:
        """Serve *model_path* through a multilama fork's own server binary."""
        from ..models import multilama

        offload = offload or Offload()
        placement = _with_offload(plan_placement(
            file_bytes=model_path.stat().st_size, total_layers=total_layers,
            gpu_layers=gpu_layers if gpu_layers is not None or not offload.cpu_moe else 999,
            backend=f"multilama-{fork}", context_length=context_length,
        ), offload)
        try:
            extra = offload.llama_argv(fork)
        except ValueError as exc:
            raise ManagedError(str(exc)) from exc
        try:
            binary = multilama.ensure_binary(multilama.get_backend(fork), quiet=True)
        except multilama.MultiLlamaError as exc:
            raise ManagedError(
                f"{model_path.name} needs the {fork} llama.cpp fork"
                f"{' (' + why + ')' if why else ''}, and it is not available: {exc.message}"
            ) from exc
        self.unload()
        argv = fork_argv(fork, binary, model_path, host=self.host, port=self.port,
                         gpu_layers=placement.gpu_layers, context=context_length,
                         alias=model_id or model_path.stem, extra=extra)
        logger.info("managed: starting %s", " ".join(argv))
        try:
            process = self._spawn(argv, env=_library_env(Path(binary).parent))
        except OSError as exc:
            raise ManagedError(f"Could not start {argv[0]}: {exc}") from exc
        record = ManagedModel(
            model_id=model_id or model_path.stem, path=str(model_path), port=self.port,
            placement=placement, started_at=time.time(), context_length=context_length,
            pid=process.pid, base_url=self.base_url,
        )
        with self._lock:
            self._process = process
            self._current = record
        if not self._wait_until_ready(process, timeout):
            code = process.poll()
            output = self._drain(process)
            self.unload()
            raise ManagedError(
                f"the {fork} server {'exited (code ' + str(code) + ')' if code is not None else 'did not start'} "
                f"while loading {record.model_id}.\nLast output:\n{output[-2000:]}"
            )
        return record

    def _load_strife(self, path: Path, *, model_id: str, timeout: float,
                     context_length: int = 0, gpu_layers: int | None = None,
                     build_name: str | None = None) -> ManagedModel:
        """Serve a GGUF on Strife (:mod:`hypernix.strife.server`).

        The same contract as every other load: what was running is
        unloaded first, the process is watched until it answers
        ``/health``, and its last output is in the error if it does not.
        The model is checked before anything starts, so a model Strife
        cannot run is refused with Strife's reason rather than a crash.
        """
        from ..strife import builds as strife_builds
        from ..strife.errors import StrifeError
        from ..strife.inspect import inspect_model

        try:
            build = (strife_builds.default_build() if build_name is None
                     else strife_builds.get_build(build_name))
        except StrifeError as exc:
            raise ManagedError(f"{exc} {exc.remedy}".strip()) from exc
        report = inspect_model(path)
        if not report.runnable:
            first = report.problems[0]
            raise ManagedError(f"Strife cannot run {path.name}: {first['message']} "
                               f"[{first['code']}]. {first['remedy']}".strip())
        layers = report.n_layers
        context = int(context_length or min(report.context_length or 4096, 8192))
        wanted_gpu = int(gpu_layers or 0)
        reason = "Strife (HyperNix's own runtime), every layer on the CPU"
        if build is not None:
            reason += f"; your build {build.name!r} ({build.version or 'unknown version'})"
        if wanted_gpu:
            reason += f"; {wanted_gpu} GPU layers asked for, which Strife alpha 1 does not do yet"
        placement = Placement(gpu_layers=0, total_layers=layers, backend="cpu",
                              ram_bytes=report.weight_bytes, explicit=True, reason=reason)
        self.unload()
        alias = model_id or path.stem.lower()
        argv = [*strife_builds.launch_argv(build), "--model", str(path),
                "--host", self.host, "--port", str(self.port), "--alias", alias,
                "--ctx", str(context)]
        logger.info("managed: starting %s", " ".join(argv))
        try:
            process = self._spawn(argv, env=strife_builds.launch_env(build))
        except OSError as exc:
            raise ManagedError(f"Could not start Strife: {exc}") from exc
        record = ManagedModel(
            model_id=alias, path=str(path), port=self.port, placement=placement,
            started_at=time.time(), context_length=context, pid=process.pid,
            base_url=self.base_url,
        )
        with self._lock:
            self._process = process
            self._current = record
        if not self._wait_until_ready(process, timeout):
            code = process.poll()
            output = self._drain(process)
            self.unload()
            what = (f"Strife exited (code {code}) while loading {alias}"
                    if code is not None else f"{alias} did not start on Strife within {timeout:.0f}s")
            raise ManagedError(f"{what}.\nLast output:\n{output[-2000:]}")
        return record

    def _load_brewed(self, folder: Path, *, model_id: str, backend: str,
                     timeout: float, gpu_layers: int | None = None) -> ManagedModel:
        """Serve a native HyperNix checkpoint (see :mod:`.brewed_server`).

        Same contract as a GGUF load: whatever was running is unloaded,
        the process is watched until it answers ``/health``, and its last
        output is in the error if it never does. On a GPU the first
        *gpu_layers* blocks go on it and the rest stay in RAM (0.72.8rc1;
        it used to be the whole model on one device, so a model bigger
        than the card ran on the CPU). ``None`` fits as many as the free
        VRAM holds.
        """
        import json as _json

        if backend not in BACKENDS:
            raise ManagedError(f"Unknown backend {backend!r}. Available: {', '.join(BACKENDS)}")
        device = ("cpu" if backend in ("cpu", "hnx-cpu")
                  else "cuda" if backend in ("cuda", "hnx-cuda") else "auto")
        try:
            config = _json.loads((folder / "config.json").read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise ManagedError(f"{folder}/config.json is unreadable: {exc}") from exc
        layers = int(config.get("n_layers") or 0)
        context = int(config.get("max_seq_len") or 0)
        # Automatic placement with no card to put layers on: the server runs
        # on the CPU (preheat_brewed falls back the same way), so say that
        # rather than claiming every layer is on a GPU. An explicit
        # --gpu-layers is the caller's request and is recorded as asked.
        no_card = device == "cpu" or (
            device == "auto" and gpu_layers is None and not _free_vram()[1])
        if no_card:
            on_gpu, where = 0, f"all {layers} layers on the CPU"
        elif gpu_layers is None:
            on_gpu, where = layers, "as many layers as fit on the GPU, the rest in RAM"
        else:
            on_gpu = max(0, min(int(gpu_layers), layers or int(gpu_layers)))
            where = (f"all {layers} layers on the GPU" if layers and on_gpu >= layers
                     else f"{on_gpu} of {layers} layers on the GPU, the rest in RAM")
        placement = Placement(
            gpu_layers=on_gpu, total_layers=layers,
            backend=device, explicit=device != "auto" or gpu_layers is not None,
            reason=f"native HyperNix model in PyTorch (no llama.cpp): {where}",
            offload="" if on_gpu >= layers or no_card else "later layers in RAM",
        )
        self.unload()
        alias = model_id or str(config.get("name") or folder.name).lower()
        argv = [sys.executable, "-m", "hypernix.hyperlink.brewed_server",
                "--model", str(folder), "--host", self.host, "--port", str(self.port),
                "--alias", alias, "--device", device]
        if gpu_layers is not None and device != "cpu":
            argv += ["--gpu-layers", str(int(gpu_layers))]
        logger.info("managed: starting %s", " ".join(argv))
        try:
            process = self._spawn(argv)
        except OSError as exc:
            raise ManagedError(f"Could not start the HyperNix model server: {exc}") from exc
        record = ManagedModel(
            model_id=alias, path=str(folder), port=self.port, placement=placement,
            started_at=time.time(), context_length=context, pid=process.pid,
            base_url=self.base_url,
        )
        with self._lock:
            self._process = process
            self._current = record
        if not self._wait_until_ready(process, timeout):
            code = process.poll()
            output = self._drain(process)
            self.unload()
            what = (f"the HyperNix model server exited (code {code}) while loading {alias}"
                    if code is not None else f"{alias} did not start within {timeout:.0f}s")
            raise ManagedError(
                f"{what}.\n"
                f"Last output:\n{output[-2000:]}"
            )
        return record

    # -- the port ------------------------------------------------------

    def _free_port(self) -> None:
        """Make sure the runner's port is free before starting a server.

        Something already answering there would be taken for the new
        server: the load would report success with nothing of its own
        running. A model server this user left there (a T1 server that
        did not unload) is stopped; anything else is refused, in words.
        """
        if not _port_in_use(self.host, self.port):
            return
        import signal

        stale = _left_behind_runners(self.port)
        if not stale:
            raise ManagedError(
                f"Port {self.port} is already in use by another program, so the runner cannot "
                f"start its model server there. Stop that program, or set T1_RUNNER_PORT to a "
                f"free port and restart the server."
            )
        for pid in stale:
            logger.warning("managed: stopping a model server left on port %d (pid %d)", self.port, pid)
            try:
                os.kill(pid, signal.SIGTERM)
            except OSError:
                continue
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline and _port_in_use(self.host, self.port):
            time.sleep(0.25)
        if _port_in_use(self.host, self.port):
            for pid in stale:
                try:
                    os.kill(pid, getattr(signal, "SIGKILL", signal.SIGTERM))
                except OSError:
                    pass
            deadline = time.monotonic() + 10
            while time.monotonic() < deadline and _port_in_use(self.host, self.port):
                time.sleep(0.25)
        if _port_in_use(self.host, self.port):
            raise ManagedError(f"Port {self.port} is still in use after stopping the model server left there.")

    def _spawn(self, argv: list[str], **kwargs: Any) -> subprocess.Popen:
        """:func:`_start_server`, on a port that is free first."""
        self._free_port()
        return _start_server(argv, **kwargs)

    def unload(self) -> bool:
        """Stop whatever is running. True if something was."""
        with self._lock:
            process, self._process, self._current = self._process, None, None
        if process is None:
            return False
        if process.poll() is not None:
            return True
        process.terminate()
        try:
            process.wait(timeout=15)
        except subprocess.TimeoutExpired:
            # A server mid-load holds the GPU allocation it has already
            # made. Waiting politely for ever means the next load fails
            # on memory that belongs to a process nobody is using.
            logger.warning("managed: server did not stop; killing it")
            process.kill()
            process.wait(timeout=10)
        return True

    # -- readiness ------------------------------------------------------

    def _wait_until_ready(self, process: subprocess.Popen, timeout: float) -> bool:
        """Poll until the server answers, or it dies, or time runs out.

        Polling the health endpoint rather than sleeping a fixed time:
        loading a 70B off a slow disk takes minutes and loading a 1B
        takes a second, and a fixed wait is either a stall or a race.
        """
        deadline = time.monotonic() + timeout
        url = f"{self.base_url}/health"
        while time.monotonic() < deadline:
            if process.poll() is not None:
                return False
            try:
                with safe_urlopen(url, timeout=2) as response:
                    if response.status == 200:
                        # Ours only if it is still running: another server on
                        # the port answers too, while ours dies on the bind.
                        time.sleep(0.3)
                        return process.poll() is None
            except (urllib.error.URLError, OSError, TimeoutError):
                pass
            time.sleep(0.5)
        return False

    @staticmethod
    def _drain(process: subprocess.Popen) -> str:
        """Whatever the server said before it gave up.

        The reason a load failed is in here — "cannot allocate", "unknown
        model architecture" — and throwing it away leaves a caller with
        "it did not start" and nothing to act on.
        """
        if process.stdout is None:
            return ""
        try:
            process.terminate()
            tail = getattr(process, "output_tail", None)
            return tail.text() if tail is not None else (process.stdout.read() or "")
        except Exception:  # noqa: BLE001
            return ""


# ---------------------------------------------------------------------------
# Several instances of one model
# ---------------------------------------------------------------------------


class ManagedPool:
    """N copies of one model, on N consecutive ports.

    :class:`ManagedRunner`'s one-at-a-time rule is the right default and
    the docstring above says why. This is the opt-in exception, for the
    case it does not cover: several people (or one person with several
    tabs) waiting on one server, where the serialisation is the whole
    of the latency.

    Three things it has to get right, none of which a loop over
    ``ManagedRunner`` gets for free.

    **Ports.** Instances sit on ``port, port+1, …`` and none of them may
    land on the T1 server's own port — a collision there does not fail
    loudly, it takes the API down and leaves llama.cpp answering on it.

    **All or nothing.** If instance three of four fails to start, the
    two that did are orphans: holding VRAM, answering nothing, invisible
    to the next load's placement arithmetic. A partial load unwinds
    completely and reports the failure.

    **Eviction is the same operation.** ``load`` replaces whatever the
    pool was running, on every instance, exactly as the single runner
    does — so "switch model" means the same thing whichever mode the
    server is in.
    """

    def __init__(
        self,
        *,
        instances: int = 2,
        port: int = 8781,
        host: str = "127.0.0.1",
        avoid_ports: Iterable[int] = (),
    ) -> None:
        if instances < 1:
            raise ValueError("a pool needs at least one instance")
        self.host = host
        self.base_port = port
        self.avoid = {int(p) for p in avoid_ports}
        self._lock = threading.Lock()
        self._runners = [
            ManagedRunner(port=p, host=host)
            for p in allocate_ports(port, instances, avoid=self.avoid)
        ]

    @property
    def instances(self) -> int:
        return len(self._runners)

    @property
    def ports(self) -> list[int]:
        return [r.port for r in self._runners]

    @property
    def current(self) -> ManagedModel | None:
        """What the pool is serving, from the first live instance."""
        for runner in self._runners:
            found = runner.current
            if found is not None:
                return found
        return None

    @property
    def live(self) -> list[ManagedRunner]:
        return [r for r in self._runners if r.current is not None]

    @property
    def base_urls(self) -> list[str]:
        return [r.base_url for r in self.live]

    def load(self, path: str | Path, **kwargs: Any) -> list[ManagedModel]:
        """Start every instance on *path*, or leave none of them running."""
        with self._lock:
            self._unload_all()
            started: list[ManagedModel] = []
            try:
                for runner in self._runners:
                    started.append(runner.load(path, **kwargs))
            except Exception as exc:
                # The unwind is the point. Without it a failed third
                # instance leaves two holding VRAM that the next load's
                # placement arithmetic cannot see and will not get.
                logger.warning(
                    "managed: instance %d of %d failed to start (%s); "
                    "stopping the %d that did",
                    len(started) + 1, len(self._runners), exc, len(started),
                )
                self._unload_all()
                raise ManagedError(
                    f"instance {len(started) + 1} of {len(self._runners)} "
                    f"did not start: {exc}. The pool was rolled back, so "
                    f"nothing is running and no memory is held."
                ) from exc
            return started

    def unload(self) -> bool:
        with self._lock:
            return self._unload_all()

    def _unload_all(self) -> bool:
        stopped = False
        for runner in self._runners:
            stopped = runner.unload() or stopped
        return stopped

    def to_dict(self) -> dict[str, Any]:
        current = self.current
        return {
            "mode": "pool",
            "instances": self.instances,
            "ports": self.ports,
            "live": len(self.live),
            "base_urls": self.base_urls,
            "model": current.to_dict() if current else None,
        }


#: Backends that put nothing on a GPU, and ones that mean nothing without it.
CPU_BACKENDS = ("cpu", "hnx-cpu", "strife")
GPU_ONLY_BACKENDS = ("cuda", "hnx-cuda", "vulkan")


def _no_gpu_build_message(build: Any, backend: str) -> str:
    gpu = "Vulkan" if backend == "vulkan" else "CUDA"
    checkout = getattr(build, "root", None) or "native/ggml-hnx/llama.cpp"
    # --cuda picks the toolkit, GPU architecture and host compiler itself.
    rebuild = (f"./native/ggml-hnx/build.sh {checkout} -DGGML_VULKAN=ON" if backend == "vulkan"
               else f"./native/ggml-hnx/build.sh --cuda {checkout}")
    return (
        f"--backend {backend} needs a llama.cpp built with {gpu}, and the one HyperNix found "
        f"({getattr(build, 'bin_dir', build)}) was built for the CPU only. It would ignore the "
        f"GPU layers and run the whole model on the CPU, many times slower, while looking "
        f"loaded.\n"
        f"Rebuild it with {gpu}:  {rebuild}\n"
        f"or point HNX_LLAMA_BUILD at a {gpu} build, or load with --backend cpu."
    )


def _hypernix_architecture_message(model: Path) -> str:
    """Why a GGUF labelled `hypernix` will not load, and how to remake it."""
    return (
        f"{model.name} says its architecture is 'hypernix', which no llama.cpp "
        f"knows -- the HyperNix patch adds number formats, not architectures, so "
        f"a patched build refuses it too (\"unknown model architecture: "
        f"'hypernix'\").\n"
        f"It was written by the generic converter, which older versions also used "
        f"for hyperNix0x-v2 models saved without a config.json. Export it again "
        f"from the model folder -- it is now written as 'llama', as "
        f"HyperNix.3-mini is:\n"
        f"  hnx convert /path/to/model-folder -o {model.stem}.gguf\n"
        f"or, for a training run's checkpoint: hnx brew gguf runs/<name>/checkpoints/latest.pt"
    )


def _unreadable_types_message(model: Path, build: Any, missing: list[int]) -> str:
    """Why *build* cannot open *model*, and the one command that fixes it."""
    from ..quant.ggufcheck import _type_name  # noqa: PLC2701

    names = ", ".join(f"{_type_name(t)} ({t})" for t in missing)
    if build.patched:
        why = (f"The llama.cpp at {build.bin_dir} was patched before these "
               f"types were added.")
        fix = "Rebuild it: ./native/ggml-hnx/build.sh"
    else:
        why = (f"The llama.cpp at {build.bin_dir} is a stock build, which reads "
               f"no HyperNix types.")
        fix = ("Build the patched one: ./native/ggml-hnx/build.sh (it records "
               "where it built, so this server finds it), or point at one with "
               "HNX_LLAMA_BUILD=/path/to/build")
    return (f"{model.name} uses {names}, and no llama.cpp build here can read "
            f"{'it' if len(missing) == 1 else 'them'}.\n{why}\n{fix}")


def allocate_ports(
    start: int, count: int, *, avoid: Iterable[int] = (), ceiling: int = 65535
) -> list[int]:
    """*count* ports from *start* upwards, skipping *avoid*.

    Skipping rather than failing: the port to avoid is normally the T1
    server's own, and a pool that refuses to start because its third
    instance would have landed on it is worse than one that takes the
    next port up.
    """
    if count < 1:
        raise ValueError("need at least one port")
    blocked = {int(p) for p in avoid}
    found: list[int] = []
    port = int(start)
    while len(found) < count:
        if port > ceiling:
            raise ManagedError(
                f"ran out of ports above {start} before finding {count}"
            )
        if port not in blocked:
            found.append(port)
        port += 1
    return found


#: ``auto`` serves a brewed model through llama.cpp when there is a build,
#: converting it once; ``torch`` always uses the PyTorch server; ``llama``
#: requires llama.cpp and says why when it cannot.
BREWED_BACKEND_ENV = "HYPERNIX_BREWED_BACKEND"


def brewed_cache_dir() -> Path:
    """``<T1_CONFIG_DIR>/cache/brewed-gguf``: beside the server, not in the model."""
    import os

    base = os.environ.get("T1_CONFIG_DIR") or str(Path.home() / ".hypernix" / "t1api")
    return Path(base) / "cache" / "brewed-gguf"


def brewed_gguf_for_strife(folder: Path) -> Path:
    """The brewed model in *folder* as a GGUF Strife runs, converted once and cached.

    HyperNix0xV4 / V4-MoE become ``hnx0xv4``, V4.1 ``hnx0xv4-1``, the V3
    family ``hnx0xv3`` / ``-2`` / ``-3`` (those two run in Strife through
    PyTorch), a V2 model ``llama``.
    """
    import hashlib
    import json as _json

    try:
        arch = str(_json.loads((folder / "config.json").read_text(encoding="utf-8")).get("arch") or "").lower()
    except (OSError, ValueError, AttributeError) as exc:
        raise ManagedError(f"{folder} has no readable config.json: {exc}") from exc
    weights = next((folder / n for n in ("model.safetensors", "model.pt", "pytorch_model.bin", "weights.pt")
                    if (folder / n).is_file()), None)
    if weights is None:
        raise ManagedError(f"{folder} has no weights to convert")
    stat = weights.stat()
    key = hashlib.sha256(f"strife|{folder.resolve()}|{stat.st_size}|{stat.st_mtime_ns}".encode()).hexdigest()[:16]
    target = brewed_cache_dir() / f"{folder.name}-strife-{key}.f16.gguf"
    if target.is_file():
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(".partial")
    try:
        if arch in ("hypernix0x-v4", "hypernix0x-v4-moe"):
            from ..models.hnx0xv4_gguf import export_v4_folder

            report = export_v4_folder(folder, partial, outtype="f16")
        elif arch in ("hypernix0x-v4.1", "hypernix0x-v4.1-moe"):
            from ..models.hnx0xv4_1_gguf import export_v41_folder

            report = export_v41_folder(folder, partial, outtype="f16")
        elif arch.startswith("hypernix0x-v3"):
            from ..models.hnx0xv3_gguf import export_v3_folder

            report = export_v3_folder(folder, partial, outtype="f16")
        else:
            from ..models.brewer_gguf import export_gguf

            report = export_gguf(folder, partial, outtype="f16", arch="llama")
    except Exception as exc:  # noqa: BLE001 - said to the caller, who asked for Strife
        partial.unlink(missing_ok=True)
        raise ManagedError(f"{folder} could not be converted for Strife: {exc}") from exc
    partial.replace(target)
    logger.info("managed: %s converted for Strife: %s", folder, report.summary())
    for stale in target.parent.glob(f"{folder.name}-strife-*.f16.gguf"):
        if stale != target:
            stale.unlink(missing_ok=True)
    return target


def brewed_gguf_for(folder: Path) -> Path | None:
    """A GGUF of the brewed model in *folder* for llama.cpp, or ``None``.

    ``None`` means "serve it with the PyTorch server": the setting says so,
    there is no llama.cpp build, or the model cannot be converted (no
    tokenizer, for one). The conversion is cached by the weights' size
    and modification time, outside the model folder, which may be a
    read-only mirror of symlinks.
    """
    import os

    mode = os.environ.get(BREWED_BACKEND_ENV, "auto").strip().lower() or "auto"
    if mode == "torch":
        return None
    try:
        import json as _json

        arch = str(_json.loads((folder / "config.json").read_text(encoding="utf-8")).get("arch") or "")
    except (OSError, ValueError, AttributeError):
        arch = ""
    # The V3 family and V4, each with the fork's architecture name. V3-3 is
    # the V3-2 weights plus serving settings, and has its own GGUF arch.
    gguf_arch_for = {"hypernix0x-v3": "hnx0xv3", "hypernix0x-v3-2": "hnx0xv3-2",
                     "hypernix0x-v3-3": "hnx0xv3-3", "hypernix0x-v4": "hnx0xv4",
                     "hypernix0x-v4-moe": "hnx0xv4", "hypernix0x-v4.1": "hnx0xv4-1",
                     "hypernix0x-v4.1-moe": "hnx0xv4-1"}
    v3 = arch.lower() in gguf_arch_for
    try:
        from ..quant.runtime_bridge import BridgeError, find_build

        build = find_build()
    except BridgeError as exc:
        if mode == "llama":
            raise ManagedError(f"{BREWED_BACKEND_ENV}=llama, but there is no llama.cpp build: {exc}") from exc
        return None
    if v3:
        # V3 and its successors (brew new -E) need the fork's architectures,
        # which native/ggml-hnx/build.sh adds; a stock build cannot run them.
        gguf_arch = gguf_arch_for[arch.lower()]
        if gguf_arch not in getattr(build, "hnx_archs", frozenset()):
            if mode == "llama":
                raise ManagedError(
                    f"{BREWED_BACKEND_ENV}=llama, but the llama.cpp build at {build.bin_dir} does not "
                    f"have the {gguf_arch} architecture; rebuild it with native/ggml-hnx/build.sh, "
                    "or unset it to serve the model in PyTorch.")
            return None

    weights = next((folder / n for n in ("model.safetensors", "model.pt", "pytorch_model.bin",
                                         "weights.pt") if (folder / n).is_file()), None)
    if weights is None:
        return None
    stat = weights.stat()
    import hashlib

    key = hashlib.sha256(
        # The build's architectures too: a build that gains hnx0xv2 converts again.
        f"{folder.resolve()}|{stat.st_size}|{stat.st_mtime_ns}|{sorted(getattr(build, 'hnx_archs', ()))}".encode()
    ).hexdigest()[:16]
    target = brewed_cache_dir() / f"{folder.name}-{key}.f16.gguf"
    if target.is_file():
        return target
    try:
        from ..models.brewer_gguf import export_gguf

        target.parent.mkdir(parents=True, exist_ok=True)
        partial = target.with_suffix(".partial")
        if gguf_arch_for.get(arch.lower()) == "hnx0xv4":
            from ..models.hnx0xv4_gguf import export_v4_folder

            report = export_v4_folder(folder, partial, outtype="f16")
        elif v3:
            from ..models.hnx0xv3_gguf import export_v3_folder

            report = export_v3_folder(folder, partial, outtype="f16")
        else:
            # The fork's own V2 architecture when the build has it: exact at
            # the whole trained context, where "llama" stops at the window.
            native = "hnx0xv2" in getattr(build, "hnx_archs", frozenset())
            report = export_gguf(folder, partial, outtype="f16",
                                 arch="hnx0xv2" if native else "llama")
        partial.replace(target)
        logger.info("managed: %s converted for llama.cpp: %s", folder, report.summary())
        for stale in target.parent.glob(f"{folder.name}-*.f16.gguf"):
            if stale != target:
                stale.unlink(missing_ok=True)
        return target
    except Exception as exc:  # noqa: BLE001 - the PyTorch server still runs it
        if mode == "llama":
            raise ManagedError(f"{folder} could not be converted for llama.cpp: {exc}") from exc
        logger.warning("managed: %s stays on the PyTorch server: %s", folder, exc)
        return None
