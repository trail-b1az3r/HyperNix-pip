"""How many watts the machine is drawing, by part, and how it is known.

* **CPU**: the kernel's RAPL energy counters (``/sys/class/powercap``,
  Intel and AMD) or an energy hwmon (``amd_energy``, ``zenpower``): the
  joules used between two readings, which is the real package power. On
  many systems those counters are readable only by root (since the
  Platypus side-channel fix in 2020); then the CPU's power is *estimated*
  from its load, and says so (``source == "estimate"``). ``TVTOP_CPU_TDP``
  (watts) sets the estimate's full-load power; ``TVTOP_CPU_WATTS`` fixes
  the CPU's power outright.
* **GPU**: every card :mod:`hypernix.system.gpus` sees (``nvidia-smi``,
  ``rocm-smi`` or ``amd-smi``), summed; the ``amdgpu`` driver's
  ``power1_average`` for an AMD card those tools report no power for; on a Mac
  ``powermetrics`` when it may run without a password (it needs root).
* **The rest** (board, memory, drives, fans, the power supply's losses)
  is not measured by anything a program can read. ``TVTOP_BASE_WATTS``
  adds a fixed amount for it, 0 unless set.

Nothing here needs a network or writes anything.
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

__all__ = ["PowerMeter", "PowerReading"]

POWERCAP = Path("/sys/class/powercap")
HWMON = Path("/sys/class/hwmon")
DRM = Path("/sys/class/drm")


def _env_float(name: str) -> float | None:
    try:
        value = float(os.environ.get(name, ""))
    except ValueError:
        return None
    return value if value >= 0 else None


def _read_int(path: Path) -> int | None:
    try:
        return int(path.read_text().strip())
    except (OSError, ValueError):
        return None


@dataclass
class PowerReading:
    cpu_w: float | None = None
    cpu_source: str = ""                  # "rapl", "hwmon", "set", "estimate", ""
    gpu_w: float | None = None
    gpu_source: str = ""                  # "nvidia", "amd", "amdgpu", "powermetrics", "" (joined with +)
    base_w: float = 0.0
    total_w: float | None = None
    notes: list[str] = field(default_factory=list)


#: How long one powermetrics sample stands for.
APPLE_SAMPLE_SECONDS = 2.0


class PowerMeter:
    """Call :meth:`read` once a frame; energy counters need two readings for a rate."""

    def __init__(self) -> None:
        self._counters = self._find_counters()
        self._last: tuple[float, dict[str, int]] | None = None
        self._amd = self._find_amdgpu()
        self._powermetrics_ok: bool | None = None
        self._apple_last: tuple[float, tuple[float | None, float | None]] | None = None

    # -- CPU ---------------------------------------------------------------------

    @staticmethod
    def _find_counters() -> list[tuple[str, Path, int | None]]:
        """Readable package-level energy counters: (name, file, wrap-around range)."""
        found: list[tuple[str, Path, int | None]] = []
        if POWERCAP.is_dir():
            for zone in sorted(POWERCAP.glob("*-rapl:*")):
                if not re.fullmatch(r"[a-z]+-rapl:\d+", zone.name):   # packages, not their sub-zones
                    continue
                energy = zone / "energy_uj"
                if _read_int(energy) is not None:
                    found.append((zone.name, energy, _read_int(zone / "max_energy_range_uj")))
        if not found and HWMON.is_dir():
            for mon in sorted(HWMON.iterdir()):
                name = (mon / "name").read_text().strip() if (mon / "name").is_file() else ""
                if name not in {"amd_energy", "zenpower"}:
                    continue
                for label in sorted(mon.glob("energy*_label")):
                    if "socket" in label.read_text().lower() or "Esocket" in label.read_text():
                        energy = mon / label.name.replace("_label", "_input")
                        if _read_int(energy) is not None:
                            found.append((f"{name}:{energy.name}", energy, None))
        return found

    def _cpu_from_counters(self, now: float) -> float | None:
        if not self._counters:
            return None
        values = {}
        for name, path, _ in self._counters:
            v = _read_int(path)
            if v is None:
                return None
            values[name] = v
        last, self._last = self._last, (now, values)
        if last is None or now - last[0] < 0.2:
            return None
        joules = 0.0
        for name, _, wrap in self._counters:
            d = values[name] - last[1].get(name, values[name])
            if d < 0 and wrap:
                d += wrap                                       # the counter wrapped
            joules += max(0, d) / 1e6
        return joules / (now - last[0])

    @staticmethod
    def _estimate_cpu(cpu_percent: float | None) -> float | None:
        if cpu_percent is None:
            return None
        cores = os.cpu_count() or 4
        tdp = _env_float("TVTOP_CPU_TDP") or min(250.0, max(15.0, 5.0 * cores))
        idle = 0.15 * tdp
        return idle + (tdp - idle) * max(0.0, min(100.0, cpu_percent)) / 100.0

    # -- GPU ---------------------------------------------------------------------

    @staticmethod
    def _find_amdgpu() -> list[Path]:
        out = []
        if DRM.is_dir():
            for card in sorted(DRM.glob("card[0-9]*")):
                if not re.fullmatch(r"card\d+", card.name):
                    continue
                for mon in sorted((card / "device" / "hwmon").glob("hwmon*")):
                    for name in ("power1_average", "power1_input"):
                        if _read_int(mon / name) is not None:
                            out.append(mon / name)
                            break
        return out

    def _cards(self) -> tuple[float | None, str, bool]:
        """Watts from every card hypernix.system.gpus sees, summed; asked at most every two seconds.

        Returns (watts, the vendors that reported it, whether an AMD card did)."""
        cached = getattr(self, "_cards_cache", None)
        if cached and time.monotonic() - cached[0] < 2.0:
            return cached[1]
        value = self._cards_query()
        self._cards_cache = (time.monotonic(), value)
        return value

    @staticmethod
    def _cards_query() -> tuple[float | None, str, bool]:
        try:
            from ..system import gpus

            cards = gpus.detect()
        except Exception:  # noqa: BLE001 - no GPU layer, no GPU power
            return None, "", False
        powered = [c for c in cards if c.power_w is not None]
        if not powered:
            return None, "", False
        vendors = sorted({str(c.vendor.value if hasattr(c.vendor, "value") else c.vendor).lower() for c in powered})
        amd = any("amd" in v for v in vendors)
        return sum(c.power_w for c in powered), "+".join(vendors), amd

    def _apple(self) -> tuple[float | None, float | None]:
        """CPU and GPU watts from powermetrics, when it runs without a password."""
        if sys.platform != "darwin" or self._powermetrics_ok is False:
            return None, None
        # A sample blocks for its 200 ms interval plus sudo's start-up, and
        # the dashboard asks every frame: reuse one for a couple of seconds.
        if self._apple_last is not None and time.monotonic() - self._apple_last[0] < APPLE_SAMPLE_SECONDS:
            return self._apple_last[1]
        exe = shutil.which("powermetrics")
        if not exe:
            self._powermetrics_ok = False
            return None, None
        try:
            out = subprocess.run(["sudo", "-n", exe, "-n", "1", "-i", "200", "--samplers", "cpu_power,gpu_power"],
                                 capture_output=True, text=True, timeout=5)
        except (OSError, subprocess.SubprocessError):
            self._powermetrics_ok = False
            return None, None
        if out.returncode != 0:
            self._powermetrics_ok = False
            return None, None
        self._powermetrics_ok = True
        cpu = re.search(r"CPU Power:\s*([\d.]+)\s*mW", out.stdout)
        gpu = re.search(r"GPU Power:\s*([\d.]+)\s*mW", out.stdout)
        watts = (float(cpu.group(1)) / 1000 if cpu else None, float(gpu.group(1)) / 1000 if gpu else None)
        self._apple_last = (time.monotonic(), watts)
        return watts

    # -- together ------------------------------------------------------------------

    def read(self, *, cpu_percent: float | None = None, gpu_w: float | None = None,
             now: float | None = None) -> PowerReading:
        """*gpu_w*: a reading already taken this frame, to use instead of asking the cards."""
        now = time.monotonic() if now is None else now
        r = PowerReading(base_w=_env_float("TVTOP_BASE_WATTS") or 0.0)
        apple_cpu, apple_gpu = self._apple()
        fixed = _env_float("TVTOP_CPU_WATTS")
        if fixed is not None:
            r.cpu_w, r.cpu_source = fixed, "set"
        elif apple_cpu is not None:
            r.cpu_w, r.cpu_source = apple_cpu, "powermetrics"
        else:
            measured = self._cpu_from_counters(now)
            if measured is not None:
                r.cpu_w, r.cpu_source = measured, ("rapl" if "rapl" in self._counters[0][0] else "hwmon")
            elif self._counters and self._last is not None:
                pass                                            # the first reading: a rate next frame
            else:
                r.cpu_w, r.cpu_source = self._estimate_cpu(cpu_percent), "estimate"
                if r.cpu_w is not None and POWERCAP.is_dir() and not self._counters:
                    r.notes.append("the CPU's energy counters are readable only by root here: its power is "
                                   "estimated from its load (set TVTOP_CPU_TDP, or run as root to measure)")
        amd_reported = False
        if gpu_w is not None:
            r.gpu_w, r.gpu_source = gpu_w, "given"
        else:
            watts, vendors, amd_reported = self._cards()
            if watts is not None:
                r.gpu_w, r.gpu_source = watts, vendors
        amd = [] if amd_reported else [v for v in (_read_int(p) for p in self._amd) if v is not None]
        if amd:
            r.gpu_w = (r.gpu_w or 0.0) + sum(amd) / 1e6
            r.gpu_source = "+".join(x for x in (r.gpu_source, "amdgpu") if x)
        if apple_gpu is not None and r.gpu_w is None:
            r.gpu_w, r.gpu_source = apple_gpu, "powermetrics"
        parts = [x for x in (r.cpu_w, r.gpu_w) if x is not None]
        r.total_w = sum(parts) + r.base_w if parts else None
        return r
