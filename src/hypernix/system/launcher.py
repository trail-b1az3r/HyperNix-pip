"""Run a script so it outlives the terminal that started it.

The problem is ordinary and the usual answers do not solve it. Start a
training run over SSH, close the laptop, and the job dies — because the
shell that owned it received SIGHUP when the connection dropped and
passed it to its process group. ``&`` does not help: a backgrounded
process is still in that group and still attached to the tty.

What actually survives is a process in its **own session**, with no
controlling terminal and nothing of the connection left in its file
descriptors. Two ways to get there, in preference order:

``systemd-run --user``
    A real supervisor. systemd owns the process, records its exit
    status, restarts it if asked, and keeps it after the user logs out
    when lingering is enabled. Used whenever there is a user bus.

``setsid`` + a recording wrapper
    The portable fallback: a new session, stdio redirected to the log
    file, and a small shell wrapper that writes the exit status to a
    file when the command finishes. No supervisor, but the job survives
    and the outcome is still recorded, which is the part that matters.

Everything about a job lives on disk under the config directory, so
``--status`` and ``--logs`` work from a completely different SSH session,
after a reboot, and whether or not the T1 server happens to be running.
"""
from __future__ import annotations

import json
import logging
import os
import re
import shlex
import shutil
import signal
import subprocess
import time
import uuid
from dataclasses import asdict, dataclass, field
from enum import StrEnum
from pathlib import Path

from hypernix.system import pids

logger = logging.getLogger(__name__)

__all__ = [
    "Job",
    "JobStatus",
    "LaunchError",
    "Supervisor",
    "JobStore",
    "launch",
    "default_root",
    "available_supervisor",
]


class LaunchError(RuntimeError):
    """A job could not be started, stopped or found.

    ``hx_code`` is its registered HyperNix code (0.72.8a4): S1-02070.a3
    unless the raise site says otherwise.
    """

    def __init__(self, message: str, *, hx=None):
        super().__init__(message)
        from .errorcatalogue import LAUNCH_REFUSED

        self.hx_code = (hx or LAUNCH_REFUSED).code


class JobStatus(StrEnum):
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    STOPPED = "stopped"
    #: Started, and the outcome can no longer be determined — the record
    #: outlived the process without an exit status being written.
    UNKNOWN = "unknown"


class Supervisor(StrEnum):
    SYSTEMD = "systemd"
    SETSID = "setsid"


def _require_posix() -> None:
    """Refuse on Windows, and say what is actually missing.

    Both supervisors are POSIX. ``systemd-run`` is obviously so; the
    fallback needs ``setsid(2)`` for the new session and ``/bin/sh`` for
    the wrapper that records the exit status. Neither exists on Windows,
    and detaching there is a different mechanism altogether
    (``DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP``, with no session or
    SIGHUP to escape in the first place).

    Without this the failure was ``FileNotFoundError: [WinError 2] The
    system cannot find the file specified`` -- which names no file, and
    reads as a missing *script* rather than a missing platform.
    """
    if os.name == "nt":
        raise LaunchError(
            "launch-script is POSIX only. It detaches a job by putting it in "
            "its own session -- setsid(2) plus a /bin/sh wrapper that records "
            "the exit status -- and Windows has neither, nor the SIGHUP on "
            "disconnect that this exists to escape. On Windows, use a "
            "Scheduled Task or `start /b`, or run the trainer under WSL, "
            "where this works normally."
        )


def default_root() -> Path:
    """Where job records live."""
    configured = os.environ.get("T1_CONFIG_DIR", "")
    base = Path(configured) if configured else Path.home() / ".hypernix" / "t1api"
    return base / "jobs"


@dataclass
class Job:
    job_id: str
    name: str
    command: list[str]
    cwd: str
    log_path: str
    supervisor: str
    created_at: float
    unit: str = ""
    pid: int = 0
    status: str = JobStatus.RUNNING.value
    exit_status: int | None = None
    finished_at: float | None = None
    timeout: int = 0
    priority: int = 0
    gpu: str = ""
    cpu: str = ""
    #: Names only. The values are the caller's environment and several of
    #: them are credentials; a job record is read by anything that can
    #: read the config directory.
    env_keys: list[str] = field(default_factory=list)
    #: A file the job's standard input reads from: the answers to the
    #: questions it asks, one per line (``launch-script -2 … -9``).
    answers_file: str = ""
    #: The steps after -1 (``-2c``, ``-3b`` …), for the chain runner and
    #: ``--restart``. See :mod:`hypernix.system.launchchain`.
    chain_file: str = ""

    @property
    def exit_file(self) -> Path:
        return Path(self.log_path).with_suffix(".exit")

    def to_dict(self) -> dict:
        return asdict(self)

    @property
    def is_terminal(self) -> bool:
        return self.status in (
            JobStatus.SUCCEEDED.value, JobStatus.FAILED.value,
            JobStatus.STOPPED.value, JobStatus.UNKNOWN.value,
        )


_SAFE_NAME = re.compile(r"[^A-Za-z0-9._-]+")


def _slug(text: str) -> str:
    return _SAFE_NAME.sub("-", text).strip("-").lower() or "job"


class JobStore:
    """Job records as one JSON file each, under *root*."""

    def __init__(self, root: str | Path | None = None) -> None:
        self.root = Path(root) if root is not None else default_root()

    def _path(self, job_id: str) -> Path:
        return self.root / f"{job_id}.json"

    def save(self, job: Job) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        target = self._path(job.job_id)
        # Write-then-rename: a reader polling --status must never catch a
        # half-written record, and this is polled in a loop by design.
        scratch = target.with_suffix(".tmp")
        scratch.write_text(json.dumps(job.to_dict(), indent=2), encoding="utf-8")
        scratch.replace(target)

    def load(self, job_id: str) -> Job | None:
        try:
            data = json.loads(self._path(job_id).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        known = {f for f in Job.__dataclass_fields__}
        if not isinstance(data, dict):
            return None
        try:
            return Job(**{k: v for k, v in data.items() if k in known})
        except TypeError:
            # Not a job record: some other JSON file in the folder.
            return None

    def list(self) -> list[Job]:
        jobs = []
        if not self.root.is_dir():
            return jobs
        for path in sorted(self.root.glob("*.json")):
            job = self.load(path.stem)
            if job is not None:
                jobs.append(job)
        return sorted(jobs, key=lambda j: j.created_at, reverse=True)

    def find(self, needle: str) -> Job | None:
        """By job id, or by name — whichever the caller had to hand."""
        exact = self.load(needle)
        if exact is not None:
            return exact
        matches = [j for j in self.list() if j.name == needle]
        if not matches:
            matches = [j for j in self.list() if j.job_id.startswith(needle)]
        return matches[0] if matches else None


def _user_bus_available() -> bool:
    """Whether systemd will accept a --user unit from here.

    Asked by trying, not by looking for the binary: a container can have
    systemd-run installed and no user bus to talk to, and the difference
    is only visible when something connects.
    """
    if shutil.which("systemd-run") is None or shutil.which("systemctl") is None:
        return False
    try:
        probe = subprocess.run(
            [shutil.which("systemctl") or "systemctl", "--user", "show-environment"],
            capture_output=True, timeout=5, check=False, stdin=subprocess.DEVNULL,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    return probe.returncode == 0


class _SystemdStuck(RuntimeError):
    """systemd-run or systemctl did not answer in time."""


#: Seconds to wait for systemd before giving up on it. A user manager that
#: has stopped answering (a stale bus after the session that started it
#: ended, a logind that is shutting the user down) never answers, and
#: waiting on it is what made launch-script sit there for good.
SYSTEMD_TIMEOUT = 15.0


def available_supervisor() -> Supervisor:
    """systemd when a user bus answers, setsid otherwise.

    ``T1_LAUNCH_SUPERVISOR=setsid`` (or ``systemd``) decides instead.
    """
    forced = os.environ.get("T1_LAUNCH_SUPERVISOR", "").strip().lower()
    if forced in ("setsid", "detached"):
        return Supervisor.SETSID
    if forced == "systemd":
        return Supervisor.SYSTEMD
    return Supervisor.SYSTEMD if _user_bus_available() else Supervisor.SETSID


def _interpreter_for(script: Path) -> list[str]:
    """How to run *script*: its shebang, or an interpreter by suffix.

    An executable file with a shebang runs itself. Anything else gets an
    interpreter chosen from the extension, because "permission denied"
    for a .py file someone forgot to chmod is a worse first experience
    than just running it with python.
    """
    if os.access(script, os.X_OK):
        try:
            with script.open("rb") as handle:
                if handle.read(2) == b"#!":
                    return [str(script)]
        except OSError:
            pass
    suffix = script.suffix.lower()
    if suffix == ".py":
        import sys

        return [sys.executable, str(script)]
    if suffix in (".sh", ".bash"):
        return [shutil.which("bash") or "/bin/sh", str(script)]
    if os.access(script, os.X_OK):
        return [str(script)]
    raise LaunchError(
        f"{script} is not executable and has no extension this knows how to "
        f"run (.py, .sh). Either chmod +x it with a #! line, or rename it."
    )


def launch(
    script: str | Path,
    *,
    args: list[str] | None = None,
    name: str = "",
    cwd: str | Path | None = None,
    env: dict[str, str] | None = None,
    timeout: int = 0,
    log_file: str | Path | None = None,
    priority: int = 0,
    gpu: str = "",
    cpu: str = "",
    store: JobStore | None = None,
    supervisor: Supervisor | None = None,
) -> Job:
    """Start *script* detached, and return its :class:`Job` record.

    POSIX only. See :func:`_require_posix`.
    """
    _require_posix()
    path = Path(script).expanduser()
    if not path.exists():
        raise LaunchError(f"No such script: {path}")
    if path.is_dir():
        raise LaunchError(f"{path} is a directory, not a script.")
    return _start(
        _interpreter_for(path) + list(args or []),
        label=_slug(name or path.stem), cwd=cwd, env=env, timeout=timeout,
        log_file=log_file, priority=priority, gpu=gpu, cpu=cpu, store=store,
        supervisor=supervisor,
    )


#: What `--shell auto` picks, in order. Bash first, deliberately: a
#: launched job is scripting, and a command written in the syntax nearly
#: every snippet online uses — `export X=1 && ...`, `$(...)` — fails in
#: fish. Fish is used when named, or when there is no bash at all.
SHELL_PREFERENCE: tuple[str, ...] = ("bash", "fish", "sh")


def resolve_shell(shell: str = "auto") -> str:
    """The path of the shell to run a command with."""
    choice = (shell or "auto").strip().lower()
    candidates = SHELL_PREFERENCE if choice == "auto" else (choice,)
    if choice not in ("auto", "bash", "fish", "sh", "zsh"):
        raise LaunchError(
            f"--shell {shell}: pick fish, bash, zsh, sh or auto"
        )
    for name in candidates:
        found = shutil.which(name)
        if found:
            return found
    raise LaunchError(
        f"{choice} is not installed here"
        + ("" if choice == "auto" else "; --shell auto uses whatever is")
    )


def write_answers(store: JobStore, job_id: str, answers: list[str]) -> Path:
    """The answers a job's questions get, one per line, readable only by you.

    ``""`` is an empty line: pressing Enter, which takes the program's
    default. Saved beside the job's record so ``--restart`` answers the
    same way.
    """
    store.root.mkdir(parents=True, exist_ok=True)
    path = store.root / f"{job_id}.answers"
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        for answer in answers:
            if "\n" in answer:
                raise LaunchError("an answer is one line; give each line its own -N")
            fh.write(answer + "\n")
    return path


def launch_shell(
    command_text: str,
    *,
    shell: str = "auto",
    name: str = "",
    cwd: str | Path | None = None,
    env: dict[str, str] | None = None,
    timeout: int = 0,
    log_file: str | Path | None = None,
    priority: int = 0,
    gpu: str = "",
    cpu: str = "",
    store: JobStore | None = None,
    supervisor: Supervisor | None = None,
    answers: list[str] | None = None,
    steps: list | None = None,
) -> Job:
    """Start a shell command detached — ``launch-script -1 '...'``.

    *answers* are fed to the command's standard input, one line each, in
    order: the replies to the questions it asks (``yay``'s "packages to
    exclude", a ``[Y/n]``). ``""`` presses Enter.

    The same job as a script gets: it survives the SSH connection
    closing, has logs, a status, and can be stopped. The command is
    passed to the shell as one ``-c`` argument, never re-split, so its
    own quoting and pipes are the shell's to interpret.
    """
    _require_posix()
    if not (command_text or "").strip():
        raise LaunchError("-1 needs a command, e.g. -1 'make -j8 && ./run'")
    binary = resolve_shell(shell)
    label = _slug(name or Path(binary).name + "-command")
    if not steps:
        return _start(
            [binary, "-c", command_text],
            label=label, cwd=cwd, env=env,
            timeout=timeout, log_file=log_file, priority=priority, gpu=gpu,
            cpu=cpu, store=store, supervisor=supervisor, answers=answers,
        )
    # -2a/-2b/-2c …: the chain runner runs -1 and the steps after it.
    import sys

    from .launchchain import Step, write_spec

    store = store or JobStore()
    store.root.mkdir(parents=True, exist_ok=True)
    job_id = uuid.uuid4().hex[:12]
    chain = [Step(1, "first", command_text), *steps]
    spec = write_spec(store.root / f"{job_id}.steps", binary, chain)
    return _start(
        [sys.executable, "-m", "hypernix.system.launchchain", str(spec)],
        label=label, cwd=cwd, env=env,
        timeout=timeout, log_file=log_file, priority=priority, gpu=gpu,
        cpu=cpu, store=store, supervisor=supervisor, answers=answers,
        job_id=job_id, chain_file=str(spec),
    )


def chain_of(job: Job) -> tuple[str, list] | None:
    """``(shell, steps)`` if *job* is a -1 command with steps after it."""
    if not getattr(job, "chain_file", ""):
        return None
    from .launchchain import read_spec

    try:
        return read_spec(job.chain_file)
    except (OSError, ValueError, KeyError):
        return None


def shell_command_of(job: Job) -> tuple[str, str] | None:
    """``(shell, command)`` if *job* was started by :func:`launch_shell`."""
    cmd = list(job.command)
    if len(cmd) == 3 and cmd[1] == "-c" and Path(cmd[0]).name in (
        "bash", "fish", "sh", "zsh"
    ):
        return Path(cmd[0]).name, cmd[2]
    return None


def _start(
    command: list[str],
    *,
    label: str,
    cwd: str | Path | None,
    env: dict[str, str] | None,
    timeout: int,
    log_file: str | Path | None,
    priority: int,
    gpu: str,
    cpu: str,
    store: JobStore | None,
    supervisor: Supervisor | None,
    answers: list[str] | None = None,
    job_id: str = "",
    chain_file: str = "",
) -> Job:
    """Detach *command* under a supervisor. Shared by script and shell jobs."""
    store = store or JobStore()
    job_id = job_id or uuid.uuid4().hex[:12]
    if cwd:
        working = str(Path(cwd).expanduser().resolve())
    else:
        # The shell that is launching this can be sitting in a directory
        # that has been deleted or moved — over SSH, on a tree that a
        # deploy replaced, this is ordinary. `os.getcwd()` raises there,
        # and the very next line is already the right answer for it, so
        # the traceback bought nothing.
        try:
            working = os.getcwd()
        except OSError:
            raise LaunchError(
                "This shell has no working directory any more — the one it "
                "started in was deleted or moved. Pass --cwd, or cd somewhere "
                "that exists."
            ) from None
    if not Path(working).is_dir():
        raise LaunchError(f"No such working directory: {working}")

    store.root.mkdir(parents=True, exist_ok=True)
    log_path = (
        Path(log_file).expanduser().resolve()
        if log_file else store.root / f"{job_id}.log"
    )
    log_path.parent.mkdir(parents=True, exist_ok=True)

    child_env = dict(os.environ)
    child_env.update(env or {})
    if gpu:
        # Checked against what is actually present. Setting
        # CUDA_VISIBLE_DEVICES=3 on a two-card machine does not fail: the
        # job starts, sees no GPU, and either runs on the CPU at a
        # hundredth of the speed or dies deep in a framework — hours
        # later, in a log nobody is watching.
        from . import gpus as _gpus

        visible = _gpus.detect()
        if visible:
            try:
                _gpus.select(gpu, visible)
            except ValueError as exc:
                raise LaunchError(f"--gpu {gpu}: {exc}") from None
        else:
            # Nothing detected. That is *not* proof there is no GPU: a
            # container without nvidia-smi installed sees none while the
            # device is right there, and refusing here would block a job
            # that would have run. An index we cannot check is passed
            # through and left to the framework.
            logger.warning(
                "launcher: no GPU is visible from here, so --gpu %s could not "
                "be checked. If the job needs one, make sure the vendor tool "
                "(nvidia-smi / rocm-smi) is available in this environment.",
                gpu,
            )
        # The vendor-neutral pair. Setting both is right rather than
        # sloppy: which one a runtime reads depends on whether it ends up
        # on CUDA or ROCm, and the job should not have to know.
        child_env["CUDA_VISIBLE_DEVICES"] = gpu
        child_env["HIP_VISIBLE_DEVICES"] = gpu
    child_env["HNX_JOB_ID"] = job_id
    child_env["HNX_JOB_NAME"] = label
    # What a training run reports itself under. The id rather than the
    # label, so relaunching a job of the same name supersedes nothing —
    # the monitor still resolves the label, because it falls back to
    # matching on name when an id does not exist.
    child_env["HNX_RUN_ID"] = job_id
    child_env["HNX_LOG_PATH"] = str(log_path)

    chosen = supervisor or available_supervisor()
    job = Job(
        job_id=job_id, name=label, command=command, cwd=working,
        log_path=str(log_path), supervisor=chosen.value,
        created_at=time.time(), timeout=timeout, priority=priority,
        gpu=gpu, cpu=cpu, env_keys=sorted(env or {}), chain_file=chain_file,
    )
    if answers is not None:
        job.answers_file = str(write_answers(store, job_id, answers))

    if chosen is Supervisor.SYSTEMD:
        try:
            _launch_systemd(job, command, working, child_env, log_path, timeout, priority, cpu)
        except _SystemdStuck as exc:
            # systemd-run did not answer. Run it detached instead: a job
            # that starts beats a command that never returns.
            logger.warning("launcher: %s; starting the job detached instead", exc)
            job.supervisor = Supervisor.SETSID.value
            job.unit = ""
            _launch_setsid(job, command, working, child_env, log_path, timeout, priority)
    else:
        _launch_setsid(job, command, working, child_env, log_path, timeout, priority)

    store.save(job)
    logger.info(
        "launcher: started %s (%s) under %s", job.name, job.job_id, job.supervisor
    )
    return job


def _exit_recording_script(
    job: Job, command: list[str], *, timeout: int = 0, priority: int = 0
) -> str:
    """A shell wrapper that records how the command ended.

    Used by *both* supervisors, and that is the point. systemd knows how
    a unit ended right up until it collects it, at which point
    ``systemctl show`` answers for a unit that no longer exists — with
    *defaults*, not an error: ``ActiveState=inactive``, ``Result=success``,
    ``ExecMainStatus=0``. Read naively that is indistinguishable from a
    clean run, so a job that exited 7 was reported as having succeeded.

    A file the job writes itself cannot lie about that. It is the ground
    truth for the outcome on either path, and systemd is consulted only
    for "is it still going".
    """
    inner = " ".join(shlex.quote(part) for part in command)
    if job.answers_file:
        # The answers, as the job's standard input: each question it
        # reads from stdin gets the next line.
        inner = f"{inner} < {shlex.quote(job.answers_file)}"
    if timeout > 0 and shutil.which("timeout"):
        inner = f"timeout {int(timeout)} {inner}"
    if priority and shutil.which("nice"):
        inner = f"nice -n {int(priority)} {inner}"
    return (
        f"{inner}\n"
        f"printf '%s' \"$?\" > {shlex.quote(str(job.exit_file))}\n"
    )


def _systemd_main_pid(unit: str) -> int:
    """The pid systemd started, or 0.

    Asked for straight after the unit starts, because it is the only
    moment it is reliably knowable: ``--collect`` reaps the unit when it
    exits and then there is no pid to ask about. It is worth having at
    all because everything that is not systemd -- `--status`, the
    training monitor's pause and resume -- addresses a job by pid.

    A short retry: ``systemd-run`` returns once the job is *queued*, and
    MainPID is 0 for the moment between that and the fork.
    """
    deadline = time.monotonic() + 3.0
    for _ in range(20):
        if time.monotonic() > deadline:
            return 0
        try:
            result = subprocess.run(
                [shutil.which("systemctl") or "systemctl", "--user", "show", unit, "--property=MainPID"],
                capture_output=True, text=True, timeout=3, check=False, stdin=subprocess.DEVNULL,
            )
        except (OSError, subprocess.SubprocessError):
            return 0
        value = result.stdout.strip().partition("=")[2].strip()
        if value.isdigit() and int(value) > 0:
            return int(value)
        time.sleep(0.05)
    return 0


def _launch_systemd(job, command, working, env, log_path, timeout, priority, cpu) -> None:
    unit = f"hnx-{job.name}-{job.job_id}"
    argv = [
        "systemd-run", "--user", f"--unit={unit}",
        "--collect",  # keep the unit around only until it is queried
        "--property=KillMode=mixed",
        f"--working-directory={working}",
        # Output to the same file the setsid path uses, so --logs does
        # not have to care which supervisor ran the job.
        f"--property=StandardOutput=append:{log_path}",
        f"--property=StandardError=append:{log_path}",
    ]
    if timeout > 0:
        argv.append(f"--property=RuntimeMaxSec={timeout}")
    if priority:
        argv.append(f"--nice={priority}")
    if cpu:
        argv.append(f"--property=CPUAffinity={cpu}")
    # Environment goes through --setenv rather than the command line, so
    # nothing here lands in `ps`.
    for key in ("HNX_JOB_ID", "HNX_JOB_NAME", "HNX_RUN_ID", "HNX_LOG_PATH",
                "CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES"):
        if key in env:
            argv.append(f"--setenv={key}={env[key]}")
    for key in job.env_keys:
        if key in env:
            argv.append(f"--setenv={key}={env[key]}")
    argv.append("--")
    # Wrapped rather than exec'd directly, so the job records its own
    # exit status. See _exit_recording_script: without it, a collected
    # unit reports a failed job as successful.
    argv.extend(["/bin/sh", "-c", _exit_recording_script(job, command)])

    # Never inherits the terminal (it would ask for a password there, and
    # wait), and never waits for ever: see SYSTEMD_TIMEOUT.
    argv.insert(1, "--no-ask-password")
    try:
        result = subprocess.run(argv, capture_output=True, text=True, check=False,
                                stdin=subprocess.DEVNULL, timeout=SYSTEMD_TIMEOUT)
    except subprocess.TimeoutExpired:
        # It may have queued the unit before it stopped answering; make
        # sure it does not start as well as the detached copy.
        try:
            subprocess.run([shutil.which("systemctl") or "systemctl", "--user", "stop", unit],
                           capture_output=True, timeout=5, check=False, stdin=subprocess.DEVNULL)
        except (OSError, subprocess.SubprocessError):
            pass
        raise _SystemdStuck(f"systemd-run gave no answer in {SYSTEMD_TIMEOUT:.0f}s") from None
    if result.returncode != 0:
        from .errorcatalogue import LAUNCH_SUPERVISOR_FAILED

        raise LaunchError(
            f"systemd-run refused to start the job: "
            f"{(result.stderr or result.stdout).strip()}",
            hx=LAUNCH_SUPERVISOR_FAILED,
        )
    job.unit = unit
    job.pid = _systemd_main_pid(unit)


def _launch_setsid(job, command, working, env, log_path, timeout, priority) -> None:
    """A new session, stdio on the log, and the exit status recorded.

    ``setsid`` is what makes this survive: a new session has no
    controlling terminal, so the SIGHUP that follows the connection
    dropping is never delivered here. The wrapper exists because without
    a supervisor nothing else would record how the job ended.
    """
    script = _exit_recording_script(job, command, timeout=timeout, priority=priority)

    # No `setsid` binary here, deliberately. It forks when it is already
    # a process-group leader and the parent then exits, so the pid we
    # would record is a process that has already gone -- and --status
    # reports "unknown" for a job that is running perfectly well.
    # Popen's start_new_session already calls setsid(2) in the child,
    # which is the same new session with the pid we actually want.
    argv = ["/bin/sh", "-c", script]

    with open(log_path, "ab") as log:
        proc = subprocess.Popen(  # noqa: S603
            argv, cwd=working, env=env,
            stdin=subprocess.DEVNULL, stdout=log, stderr=log,
            # Its own process group even without setsid, so a Ctrl-C in
            # the launching shell is not delivered to the job.
            start_new_session=True,
        )
    job.pid = proc.pid


def refresh(job: Job, store: JobStore | None = None) -> Job:
    """Update *job*'s status from the system, and persist any change."""
    if job.is_terminal:
        return job

    previous = job.status
    if job.supervisor == Supervisor.SYSTEMD.value and job.unit:
        _refresh_systemd(job)
    else:
        _refresh_setsid(job)

    if job.status != previous and store is not None:
        store.save(job)
    return job


def _refresh_systemd(job: Job) -> None:
    """How the unit ended, from the job's own exit file where possible.

    The exit file comes first because ``systemctl show`` cannot be
    trusted for a unit that has been collected: it answers with property
    *defaults* rather than an error, and those defaults —
    ``ActiveState=inactive``, ``Result=success``, ``ExecMainStatus=0`` —
    are indistinguishable from a clean run. Reading them was reporting
    every collected job as a success, including one that exited 7.

    systemd is still asked, for the one thing the exit file cannot say:
    whether the job is still going.
    """
    if _record_exit_file(job):
        return

    try:
        result = subprocess.run(
            [shutil.which("systemctl") or "systemctl", "--user", "show", job.unit,
             "--property=LoadState,ActiveState,Result,ExecMainStatus"],
            capture_output=True, text=True, timeout=10, check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return
    values = dict(
        line.split("=", 1) for line in result.stdout.splitlines() if "=" in line
    )
    # systemctl failing to answer (a busy bus on a loaded machine) says
    # nothing about the job. Reading its empty output as "inactive" called
    # a running job unknown -- for good, since unknown is final.
    if result.returncode != 0 or "ActiveState" not in values:
        return
    if values["ActiveState"] in ("activating", "active", "reloading", "deactivating"):
        job.status = JobStatus.RUNNING.value
        return

    # Either the unit was never there or it has been collected. Both mean
    # the same thing here, and neither is evidence of an outcome: the
    # wrapper writes the exit file as its last act, so reaching this
    # point without one is a job that was killed outright.
    #
    # Unless it finished while systemd was being asked. A short job can
    # write its exit file, exit and be collected between the first look
    # and systemctl's answer; calling that "unknown" is terminal, so the
    # file it did write would never be read.
    if _record_exit_file(job):
        return
    # And never while its process is still there, whatever systemd said.
    if job.pid and _alive(job.pid):
        job.status = JobStatus.RUNNING.value
        return
    job.status = JobStatus.UNKNOWN.value
    job.finished_at = job.finished_at or time.time()


def _record_exit_file(job: Job) -> bool:
    """Read ``<log>.exit`` into *job*. True when there was one."""
    exit_file = job.exit_file
    if not exit_file.exists():
        return False
    try:
        job.exit_status = int(exit_file.read_text(encoding="utf-8").strip() or 1)
    except (OSError, ValueError):
        job.exit_status = 1
    try:
        job.finished_at = job.finished_at or exit_file.stat().st_mtime
    except OSError:
        job.finished_at = job.finished_at or time.time()
    job.status = (
        JobStatus.SUCCEEDED.value if job.exit_status == 0 else JobStatus.FAILED.value
    )
    return True


def _refresh_setsid(job: Job) -> None:
    if _record_exit_file(job):
        return
    if job.pid and _alive(job.pid):
        job.status = JobStatus.RUNNING.value
        return
    # No process -- and, looked at again, no exit file. The wrapper writes
    # the status as its last act, so a job can finish between the first
    # look and the liveness check; only without the file was it killed
    # outright.
    if _record_exit_file(job):
        return
    job.status = JobStatus.UNKNOWN.value
    job.finished_at = job.finished_at or time.time()


def _alive(pid: int) -> bool:
    # Not os.kill(pid, 0): on Windows that sends Ctrl+C to the console.
    return pids.alive(pid)


def stop(job: Job, store: JobStore | None = None, *, timeout: float = 10.0) -> Job:
    """Ask the job to stop, then insist."""
    if job.supervisor == Supervisor.SYSTEMD.value and job.unit:
        subprocess.run(
            [shutil.which("systemctl") or "systemctl", "--user", "stop", job.unit],
            capture_output=True, timeout=30, check=False,
        )
    elif job.pid:
        try:
            # The whole group: the wrapper shell and the command it ran.
            os.killpg(os.getpgid(job.pid), signal.SIGTERM)
        except (ProcessLookupError, PermissionError, OSError):
            pass
        deadline = time.time() + timeout
        while time.time() < deadline and _alive(job.pid):
            time.sleep(0.1)
        if _alive(job.pid):
            try:
                os.killpg(os.getpgid(job.pid), signal.SIGKILL)
            except (ProcessLookupError, PermissionError, OSError):
                pass
    job.status = JobStatus.STOPPED.value
    job.finished_at = job.finished_at or time.time()
    if store is not None:
        store.save(job)
    return job


def follow_logs(job: Job, *, tail: int = 200, out=None, store: JobStore | None = None,
                poll: float = 0.5, until=None) -> None:
    """Print the last *tail* lines, then everything written after, as it
    is written, until Ctrl-C (``--logs JOB -F``).

    Says once when the job finishes, and keeps following: a restarted job
    writes to the same file. *until* (tests) is a callable that ends it.
    """
    import sys

    out = out or sys.stdout
    path = Path(job.log_path)
    # The tail and the starting position come from one read. Reading the
    # text and then stat()ing the file skipped whatever the job wrote in
    # between, which is how a fast job's first line went missing.
    try:
        data = path.read_bytes() if path.exists() else b""
    except OSError as exc:
        data = b""
        out.write(f"(could not read {path}: {exc})\n")
    position = len(data)
    lines = data.decode("utf-8", errors="replace").splitlines()
    text = "\n".join(lines[-tail:]) if tail > 0 else "\n".join(lines)
    if text:
        out.write(text + "\n")
        out.flush()
    said_done = job.is_terminal
    completion_printed = False
    try:
        while until is None or not until():
            # Check the supervisor before reading. When it reports that the
            # process has exited, its final log writes are complete; drain them
            # before printing the completion marker so followers cannot stop
            # on the marker while missing the final line.
            if not said_done:
                refresh(job, store)
                if job.is_terminal:
                    said_done = True
            if path.exists():
                size = path.stat().st_size
                if size < position:  # truncated or replaced: start again
                    position = 0
                if size > position:
                    with path.open("rb") as fh:
                        fh.seek(position)
                        chunk = fh.read(size - position)
                    position = size
                    out.write(chunk.decode("utf-8", errors="replace"))
                    out.flush()
            if said_done and not completion_printed:
                note = "" if job.exit_status is None else f" (exit {job.exit_status})"
                out.write(f"\n-- {job.name} {job.status}{note}; still following, Ctrl-C to stop --\n")
                out.flush()
                completion_printed = True
            time.sleep(poll)
    except KeyboardInterrupt:
        out.write("\n")


def read_logs(job: Job, *, tail: int = 200) -> str:
    path = Path(job.log_path)
    if not path.exists():
        return ""
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError as exc:
        return f"(could not read {path}: {exc})"
    return "\n".join(lines[-tail:]) if tail > 0 else "\n".join(lines)
