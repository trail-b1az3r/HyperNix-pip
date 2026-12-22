"""The Python side of tvtop-max.

tvtop-max's screen is an OpenTUI app (TypeScript on Bun, like
hyped-pro). Everything it shows is worked out here and sent as JSON,
one object per line each way, on the protocol hyped-pro's bridge uses::

    -> {"id": 3, "cmd": "frame"}
    <- {"id": 3, "ok": true, "data": {...}}
    <- {"id": 3, "ok": false, "code": "TVM-...", "error": "..."}

Commands:

``info``
    What the run is: the script and log in use, the process, and the
    script's analysis from :mod:`hypernix.monitoring.run_inspect`
    (modules, libraries, model architecture, Pressure Cooker, warnings).
    Slow the first time -- reading the architecture presets imports
    torch -- so it runs on its own thread and ``frame`` is not held up.
``frame``
    What the machine and the run are doing now: tvtop-pro's statistics,
    the busiest Python processes, the log's last lines and the warnings
    in it.
``rescan``
    Look for the script and log again, as at start.

A run that writes no log but prints to a Linux text console (tty0–tty3, or
any console named with ``--tty N``) is followed from the console's screen:
:mod:`hypernix.monitoring.console_capture` mirrors what scrolls by into a
private file, and that file is the log.
``kill``
    End one of the processes the processes panel lists (``{"pid": N}``),
    with SIGTERM, then SIGKILL if it is still there after a few seconds.
    Only a pid from that list, and never tvtop-max itself or what started
    it. The screen asks for two clicks before it sends this.

The statistics come from the same source as tvtop-pro
(:class:`~hypernix.monitoring.tvtop_plus_plus.TVTopPlusPlus`), so the
two dashboards always agree about the numbers.
"""
from __future__ import annotations

import dataclasses
import json
import os
import signal
import sys
import threading
import time
from pathlib import Path
from typing import Any

from .run_inspect import analyze_script, arch_from_folder, findings_from_log, script_from_command

__all__ = ["Monitor", "serve"]

#: Lines of log sent with each frame. The logs panel scrolls through
#: these; the warnings panel reads further back (run_inspect.LOG_WINDOW_LINES).
LOG_LINES = 400

#: Seconds between process-table scans, which are slow on some systems.
PROCESS_REFRESH_SECONDS = 5.0
# How long `kill` waits after SIGTERM before SIGKILL.
KILL_GRACE_SECONDS = 3.0


def _resolved(path: Path) -> Path:
    try:
        return path.resolve()
    except OSError:
        return path


def _own_family() -> set[int]:
    """This process and its ancestors: the tvtop-max launcher, bun, the
    shell. None of them is the run being watched."""
    pids = {os.getpid()}
    try:
        import psutil

        pids.update(parent.pid for parent in psutil.Process().parents())
        return pids
    except Exception:  # noqa: BLE001 - psutil missing: walk /proc instead
        pass
    pid = os.getpid()
    for _ in range(32):
        try:
            with open(f"/proc/{pid}/stat", encoding="ascii") as fh:
                pid = int(fh.read().rsplit(")", 1)[1].split()[1])
        except (OSError, ValueError, IndexError):
            break
        if pid <= 1:
            break
        pids.add(pid)
    return pids


def _tail_lines(path: Path, *, limit_bytes: int = 256 * 1024) -> list[str]:
    try:
        with path.open("rb") as fh:
            fh.seek(0, os.SEEK_END)
            size = fh.tell()
            fh.seek(max(0, size - limit_bytes))
            data = fh.read()
    except OSError:
        return []
    lines = data.decode("utf-8", errors="replace").splitlines()
    if size > limit_bytes and lines:
        lines = lines[1:]  # the first line was cut in half by the seek
    return lines


class Monitor:
    """The run being watched, and the answers to the bridge's commands."""

    def __init__(self, *, log: str | None = None, script: str | None = None,
                 pid: int | None = None, discover: bool = True,
                 background: bool = False, price: float | None = None,
                 currency: str | None = None, region: str | None = None,
                 tty: int | None = None, screen_reader: Any = None) -> None:
        self.price = (price, currency, region)
        self.explicit_tty = tty
        self._screen_reader = screen_reader     # tests: a stand-in for console_capture.read_screen
        self.console: int | None = None
        self.mirror: Any = None
        self.explicit_log = Path(log).expanduser() if log else None
        self.explicit_script = Path(script).expanduser() if script else None
        self.explicit_pid = pid
        self.discover = discover
        self.log: Path | None = None
        self.script: Path | None = None
        self.pid: int | None = None
        self.process: dict[str, Any] | None = None
        self.notes: list[str] = []
        self._stats = None
        self._processes: list[dict[str, Any]] = []
        self._processes_at = 0.0
        self._info: dict[str, Any] | None = None
        self._log_findings: tuple[int, float, list[dict[str, Any]]] | None = None
        self._lock = threading.Lock()
        self._ready = threading.Event()
        if background:
            # The bridge answers from its first request. Finding the run
            # (the process table, the script, a log somewhere under the
            # working directory) can take seconds; done first, it held
            # every reply back, and tvtop-max sat on empty panels with no
            # header, which is what a phone over SSH in a big home
            # directory showed. Frames go out meanwhile, saying so.
            threading.Thread(target=self._discover, name="tvtop-max-discover", daemon=True).start()
        else:
            self._discover()

    def _discover(self) -> None:
        try:
            self.rescan()
        except Exception as exc:  # noqa: BLE001 - a failed search must not leave info waiting
            self.notes = [f"could not look for the run: {type(exc).__name__}: {exc}"]
        finally:
            self._ready.set()

    # -- finding the run -------------------------------------------------

    def rescan(self) -> dict[str, Any]:
        from .stale_log import _process_cwd

        self.notes = []
        self.pid, self.process = self.explicit_pid, None
        candidate = None
        if self.discover and (self.explicit_pid is None):
            candidate = self._pick_process()
            if candidate is not None:
                self.pid = candidate.pid
                self.process = candidate.to_dict()
        cwd = _process_cwd(self.pid) if self.pid else None

        self.script = self.explicit_script
        if self.script is None and self.process:
            self.script = script_from_command(self.process.get("command", ""), cwd=cwd)
            if self.script is None:
                self.notes.append("the busiest Python process is not running a .py file "
                                  "(pass --script to name one)")
        if self.script is None and not self.process and self.discover:
            self.notes.append("no Python process is running; pass --script to read one")

        self.log = self.explicit_log
        self.console, self.mirror = None, None
        if self.log is None and self.discover and self.explicit_tty is None:
            self.log = self._find_log(cwd)
        if self.log is None and (self.discover or self.explicit_tty is not None):
            self.log = self._console_log()
        if self.log is None and self.discover:
            self.notes.append("no training log found (pass --log to name one, or --tty N for a console)")
        with self._lock:
            self._stats = None
            self._info = None
            self._log_findings = None
        return self.describe()

    def _pick_process(self):
        """The process to watch.

        With a script named, only a process running that script: the
        busiest Python on the machine is somebody else's run as often as
        it is this one, and naming it in the header would be a guess
        presented as a fact.
        """
        from .stale_log import _process_cwd, rank_python_processes

        family = _own_family()
        try:
            ranked = [c for c in rank_python_processes(limit=20) if c.pid not in family]
        except Exception:  # noqa: BLE001 - discovery is best-effort
            return None
        if self.explicit_script is None and self.explicit_tty is not None:
            # --tty N: the run on that console, not the busiest Python elsewhere.
            from .console_capture import console_of

            consoles = (self.explicit_tty,)
            return next((c for c in ranked if console_of(c.pid, consoles) is not None), None)
        if self.explicit_script is None:
            return ranked[0] if ranked else None
        wanted = _resolved(self.explicit_script)
        for candidate in ranked:
            # The script it *runs*, not any mention of it: the tvtop-max
            # launcher's own command line says `-S train.py` too.
            runs = script_from_command(candidate.command, cwd=_process_cwd(candidate.pid))
            if runs is not None and _resolved(runs) == wanted:
                return candidate
        return None

    def _find_log(self, cwd: Path | None) -> Path | None:
        from .tv import _autodetect_log

        for start in [p for p in (cwd, Path.cwd()) if p is not None]:
            try:
                found = _autodetect_log(start)
            except Exception:  # noqa: BLE001
                found = None
            if found is not None:
                return found
        if self.pid:
            from .stale_log import _open_logs

            logs = _open_logs(self.pid, self.notes)
            if logs:
                return logs[0]
        return None

    def _console_log(self) -> Path | None:
        """A mirror of the console the run prints to (``--tty N``, or found from its file descriptors)."""
        from . import console_capture

        n = self.explicit_tty
        if n is None and self.pid:
            n = console_capture.console_of(self.pid)
        if n is None:
            return None
        try:
            kwargs = {"reader": self._screen_reader} if self._screen_reader is not None else {}
            mirror = console_capture.ConsoleMirror(n, **kwargs)
            mirror.poll()
        except PermissionError:
            self.notes.append(console_capture.permission_hint(n))
            return None
        except OSError as exc:
            self.notes.append(f"cannot read tty{n}'s screen: {exc}")
            return None
        self.console, self.mirror = n, mirror
        self.notes.append(f"no log file: following tty{n}'s screen (mirrored to {mirror.path})")
        return mirror.path

    def describe(self) -> dict[str, Any]:
        return {
            "script": str(self.script) if self.script else "",
            "log": str(self.log) if self.log else "",
            "console": f"tty{self.console}" if self.console is not None else "",
            "pid": self.pid,
            "process": self.process,
            "notes": list(self.notes),
            "discovering": not self._ready.is_set(),
        }

    # -- info: what the run is ---------------------------------------------

    def info(self) -> dict[str, Any]:
        # What the run is depends on having found it; the search is
        # bounded (tv._log_candidates), so this wait is too.
        self._ready.wait(timeout=60)
        with self._lock:
            if self._info is not None:
                return self._info
        from hypernix import __version__

        report = analyze_script(self.script).to_dict() if self.script else None
        arch = (report or {}).get("arch") or {}
        if arch.get("source", "none") in ("none", "") or arch.get("repo"):
            folder = self._checkpoint_folder()
            if folder is not None:
                found = dataclasses.asdict(arch_from_folder(folder))
                if found.get("source") != "none":
                    arch = found
        result = {
            **self.describe(),
            "hypernix_version": __version__,
            "report": report,
            "arch": arch,
        }
        with self._lock:
            self._info = result
        return result

    def _checkpoint_folder(self) -> Path | None:
        from .map import discover_model

        base = self.script.parent if self.script else None
        try:
            found = discover_model(base)
        except Exception:  # noqa: BLE001
            return None
        if found is None:
            return None
        return found if found.is_dir() else found.parent

    # -- frame: what it is doing -------------------------------------------

    def frame(self) -> dict[str, Any]:
        from .tvtop_plus_plus import TVTopPlusPlus

        with self._lock:
            if self._stats is None:
                price, currency, region = self.price
                self._stats = TVTopPlusPlus(log_path=self.log, price_per_kwh=price, currency=currency, region=region)
            stats = self._stats
        pending = self._poll_console()
        data = dataclasses.asdict(stats.latest_frame())
        data.pop("log_tail", None)  # the frame's own tail is 8 lines; the logs panel wants more
        lines = _tail_lines(self.log) if self.log else []
        if pending:
            lines = [*lines, pending]  # the console line still being written
        data["log_lines"] = lines[-LOG_LINES:]
        data["log_findings"] = self._findings_for(lines)
        data["log_age_seconds"] = self._log_age()
        data["processes"] = self._process_table()
        data.update(self._machine(len(data.get("cpu_per_core") or [])))
        data["time"] = time.time()
        data["discovering"] = not self._ready.is_set()
        return data

    def _poll_console(self) -> str:
        """Bring the console mirror up to date; the line under the cursor, not yet in the file."""
        mirror = self.mirror
        if mirror is None:
            return ""
        try:
            mirror.poll()
        except OSError as exc:
            note = f"lost tty{mirror.n}'s screen: {exc}"
            if note not in self.notes:
                self.notes.append(note)
            return ""
        return str(mirror.pending)

    def _machine(self, cores: int) -> dict[str, Any]:
        """Temperatures, sound, disks, network and the memory users
        (hostprobe). Each part on its own, so one failing source leaves
        the others."""
        from . import hostprobe

        parts = {
            "cpu_temps": lambda: hostprobe.cpu_temperatures(cores or (os.cpu_count() or 0)),
            "audio": hostprobe.audio,
            "disks": hostprobe.disks,
            "network": hostprobe.network,
            "system": hostprobe.system,
            "memory_users": hostprobe.memory_users,
        }
        out: dict[str, Any] = {}
        for key, probe in parts.items():
            try:
                out[key] = probe()
            except Exception as exc:  # noqa: BLE001 - one probe must not cost the frame
                out[key] = None
                self.notes.append(f"{key}: {type(exc).__name__}: {exc}")
        return out

    def _log_age(self) -> float | None:
        try:
            return max(0.0, time.time() - self.log.stat().st_mtime) if self.log else None
        except OSError:
            return None

    def _findings_for(self, lines: list[str]) -> list[dict[str, Any]]:
        # Recomputed only when the log changed: a quiet log is the common case.
        try:
            stat = self.log.stat() if self.log else None
        except OSError:
            stat = None
        key = (stat.st_size, stat.st_mtime) if stat else (0, 0.0)
        cached = self._log_findings
        if cached is not None and (cached[0], cached[1]) == key:
            return cached[2]
        found = [dataclasses.asdict(f) for f in findings_from_log(lines)]
        self._log_findings = (key[0], key[1], found)
        return found

    def _process_table(self) -> list[dict[str, Any]]:
        now = time.monotonic()
        if now - self._processes_at >= PROCESS_REFRESH_SECONDS or not self._processes_at:
            from .stale_log import rank_python_processes

            try:
                self._processes = [c.to_dict() for c in rank_python_processes(limit=6)]
            except Exception:  # noqa: BLE001
                self._processes = []
            self._processes_at = now
        return self._processes

    def kill(self, pid: Any) -> dict[str, Any]:
        """End a process the processes panel shows. Raises ValueError for
        anything else, which the reply carries as its error."""
        if isinstance(pid, bool) or not isinstance(pid, int) or pid <= 0:
            raise ValueError("kill needs a process id")
        if pid in _own_family():
            raise ValueError(f"{pid} is tvtop-max itself (or what started it)")
        listed = {row.get("pid"): row for row in self._process_table()}
        if pid not in listed:
            raise ValueError(f"{pid} is not in the processes panel")
        row = listed[pid]
        name = str(row.get("name") or row.get("command") or "")
        try:
            import psutil
        except ImportError:
            psutil = None  # type: ignore[assignment]
        if psutil is not None:
            try:
                proc = psutil.Process(pid)
                proc.terminate()
                try:
                    proc.wait(timeout=KILL_GRACE_SECONDS)
                except psutil.TimeoutExpired:
                    proc.kill()
            except psutil.NoSuchProcess:
                pass  # already gone: what was asked for
            except psutil.AccessDenied as exc:
                raise PermissionError(f"not allowed to end {pid} ({name or 'process'})") from exc
        else:
            os.kill(pid, signal.SIGTERM)
        # The next frame must not list it.
        self._processes_at = 0.0
        return {"pid": pid, "name": name}

    # -- the protocol ------------------------------------------------------

    def handle(self, message: dict[str, Any]) -> dict[str, Any]:
        """One reply for one request. Never raises."""
        request_id = message.get("id")
        command = message.get("cmd")
        try:
            if command == "info":
                data = self.info()
            elif command == "frame":
                data = self.frame()
            elif command == "rescan":
                data = self.rescan()
            elif command == "kill":
                data = self.kill(message.get("pid"))
            elif command == "ping":
                data = {"pong": True}
            else:
                return {"id": request_id, "ok": False, "code": "TVM-BRIDGE-001",
                        "error": f"unknown command {command!r}"}
        except Exception as exc:  # noqa: BLE001 - a bad frame must not end the bridge
            return {"id": request_id, "ok": False, "code": "TVM-BRIDGE-002",
                    "error": f"{type(exc).__name__}: {exc}"}
        return {"id": request_id, "ok": True, "data": data}


def serve(monitor: Monitor, stdin=None, stdout=None) -> int:
    """Answer requests from *stdin* until it closes. Each on its own thread."""
    stdin = stdin or sys.stdin
    stdout = stdout or sys.stdout
    write_lock = threading.Lock()

    def answer(message: dict[str, Any]) -> None:
        reply = monitor.handle(message)
        text = json.dumps(reply, default=str)
        with write_lock:
            stdout.write(text + "\n")
            stdout.flush()

    threads: list[threading.Thread] = []
    for raw in stdin:
        line = raw.strip()
        if not line:
            continue
        try:
            message = json.loads(line)
        except ValueError:
            continue
        if not isinstance(message, dict):
            continue
        thread = threading.Thread(target=answer, args=(message,), daemon=True)
        thread.start()
        threads.append(thread)
        threads = [t for t in threads if t.is_alive()]
    for thread in threads:
        thread.join(timeout=5)
    return 0


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(prog="python -m hypernix.monitoring.tvtop_max_bridge")
    parser.add_argument("serve", nargs="?")
    parser.add_argument("--log")
    parser.add_argument("--script")
    parser.add_argument("--pid", type=int)
    parser.add_argument("--tty", type=int, help="follow the screen of Linux console N (tty0-tty3 are found by "
                                                 "themselves when the run writes no log)")
    parser.add_argument("--price", type=float, help="electricity price per kWh")
    parser.add_argument("--currency")
    parser.add_argument("--region", help="a price table entry: US-CA, DE, GB, ...")
    args = parser.parse_args(argv)
    # Anything imported code prints goes to stderr, never into the protocol.
    real_stdout = sys.stdout
    sys.stdout = sys.stderr
    monitor = Monitor(log=args.log, script=args.script, pid=args.pid, background=True,
                      price=args.price, currency=args.currency, region=args.region, tty=args.tty)
    return serve(monitor, stdout=real_stdout)


if __name__ == "__main__":
    sys.exit(main())
