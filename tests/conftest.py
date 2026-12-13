"""Test-wide safety rails.

One job: **no test writes to the real ``~/.hypernix``.**

The T1 stores default to ``~/.hypernix/t1api/t1api.sqlite3`` when nothing
says otherwise, and ``create_app()`` with no configuration is the natural
way to build a TestClient. So a suite written the obvious way reads and
writes whatever the person running it actually has — their sessions,
their memories, their keys — and, because rows persist between tests,
produces counts that are right when a file runs alone and wrong in a full
run. Both are confusing in a way that costs an afternoon.

Two layers, because the environment variable alone is not enough:

1. The paths are redirected for the whole session, before anything is
   imported.
2. ``SQLiteBackend`` itself refuses the real path. That is the one that
   matters: ``T1APIConfig`` reads ``T1_DB_PATH`` *at construction*, so a
   config built by a test that had just cleared every ``T1_*`` variable
   carries ``db_path=None`` and falls back to the real file, past every
   environment-level guard. Several suites clear the environment like
   that on purpose and are right to.
"""
from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

import pytest

# Tests live in one folder per package they cover (tests/t1api,
# tests/quant, ...), and a few import a helper from a test in another
# folder (test_hnxrun's model writer, test_hyprslug_headers' GGUF
# builder). Every test folder is on the path, after everything else so it
# never shadows a real module, and those imports work wherever the file
# lives.
_TESTS = Path(__file__).resolve().parent
for _folder in sorted(p for p in _TESTS.iterdir()
                      if p.is_dir() and not p.name.startswith(("_", "."))):
    if str(_folder) not in sys.path:
        sys.path.append(str(_folder))

# Child Python processes write UTF-8 to their pipes. On Windows they
# would otherwise write the code page (cp1252): a deprecation line's
# em dash arrives as byte 0x97, the suite's UTF-8 decode of it fails in
# subprocess's reader thread, and the test sees stdout=None. Python 3.15
# makes this the default (PEP 686); until then it is asked for.
os.environ.setdefault("PYTHONUTF8", "1")
os.environ.setdefault("PYTHONIOENCODING", "utf-8")

# On Python 3.15+ the first ``hnx`` command that finds torch missing
# installs it (hypernix.system.torch_shim). The suite's ``hnx``
# subprocesses must not download PyTorch mid-run.
os.environ.setdefault("HYPERNIX_NO_TORCH_SHIM", "1")

#: Where the stores land unless told otherwise.
REAL_HOME = Path.home() / ".hypernix"

_SESSION_ROOT = Path(tempfile.mkdtemp(prefix="hypernix-tests-"))


#: The variables that decide *where things are written*, as opposed to
#: how the server behaves.
#:
#: The distinction matters because several suites clear every ``T1_*``
#: variable to get a known configuration, and they are right to — but
#: "no trusted network, no partial admin" and "use the real
#: ``~/.hypernix``" are two different requests, and clearing the lot
#: makes the second one by accident. Use :func:`clear_t1_config` to ask
#: for the first without the second.
STORAGE_KEYS = (
    "T1_DB_PATH",
    "T1_BACKUP_DIR",
    "T1_MODULE_STORAGE_DIR",
    "T1_CONFIG_DIR",
    # Not storage, but kept for the same reason: a suite that clears its
    # configuration still must not have every server it starts bind the
    # real port 37965 for the HyperLink web site. Tests of the site turn
    # it on themselves.
    "T1_WEB_ENABLED",
    # Likewise: a server started by a test must not mirror the real
    # ~/.hypernix/models. Tests of the sync pass their own folders.
    "T1_MODEL_SYNC",
)


def _redirect_environment() -> None:
    os.environ.setdefault("T1_DB_PATH", str(_SESSION_ROOT / "t1api.sqlite3"))
    os.environ.setdefault("T1_BACKUP_DIR", str(_SESSION_ROOT / "backups"))
    os.environ.setdefault("T1_MODULE_STORAGE_DIR", str(_SESSION_ROOT / "modules"))
    # T1_CONFIG_DIR, not T1_HYPERLINK_DIR: the latter was the name this
    # file invented and nothing in the package reads it, so the redirect
    # it was making had no effect at all. What actually decides where
    # HyperLink's server identity is written is
    # `hyperlink.identity._config_root`, which reads T1_CONFIG_DIR and
    # otherwise falls back to ~/.hypernix/t1api -- so every test that
    # built the app wrote a seed file, which is *key material*, into the
    # real home. The same variable covers the registry, the launcher and
    # the training monitor.
    os.environ.setdefault("T1_CONFIG_DIR", str(_SESSION_ROOT / "config"))
    os.environ.setdefault("T1_WEB_ENABLED", "0")
    os.environ.setdefault("T1_MODEL_SYNC", "0")


def clear_t1_config(monkeypatch) -> None:
    """Drop every ``T1_*`` variable except the storage redirects.

    What a suite means by "clear the environment" is a server with no
    configuration, not a server writing to the person's real home. The
    two came apart in a full run only: the storage keys are set by this
    file at session start, so a suite that cleared them got the real
    ``~/.hypernix/t1api`` and created it — the modules directory, the
    hyperlink directory, and, whenever it got past the
    ``SQLiteBackend`` guard, the database.
    """
    for name in [k for k in os.environ if k.startswith("T1_")]:
        if name not in STORAGE_KEYS:
            monkeypatch.delenv(name, raising=False)
    _redirect_environment()


_redirect_environment()


@pytest.fixture(scope="session", autouse=True)
def _no_real_database() -> None:
    """Make ``SQLiteBackend`` incapable of opening the real database.

    Patched at class level for the whole session rather than per test,
    because the leak happens inside ``create_app()`` — which a test may
    call at any point, including from a module-level helper that no
    function-scoped fixture is wrapping.

    This is a redirect rather than a refusal on purpose: raising would
    turn "this test did not isolate itself" into a failure in an
    unrelated place, where redirecting makes it simply work on a
    throwaway file. The assertion that nothing escaped lives in
    ``test_conftest_rails.py``.
    """
    from hypernix.t1api.db import SQLiteBackend

    original = SQLiteBackend.__init__

    def guarded(self, db_path=None):  # noqa: ANN001 - mirrors the real signature
        if db_path is None or str(REAL_HOME) in str(db_path):
            db_path = os.environ.get("T1_DB_PATH") or str(
                _SESSION_ROOT / "t1api.sqlite3"
            )
        return original(self, db_path)

    SQLiteBackend.__init__ = guarded
    try:
        yield
    finally:
        SQLiteBackend.__init__ = original


@pytest.fixture(autouse=True)
def _isolate_the_environment() -> None:
    """Every ``T1_*`` variable is restored after each test.

    Two problems, one fix.

    **Configuration leaks between files.** A helper that does
    ``os.environ["T1_TRUSTED_NETWORK"] = "1"`` — rather than going through
    monkeypatch — leaves it set for everything that runs afterwards, so a
    later file's ``test_it_needs_a_key`` gets a 200 from a server that is
    now in trusted-network mode. That failure shows up in a full run and
    not when the file is run alone, which is the most expensive kind to
    diagnose. Restoring here makes it impossible, rather than asking
    every helper in every file to remember.

    **The storage redirect gets cleared.** Several suites drop every
    ``T1_*`` variable on purpose to get a known configuration, which also
    removes the paths set above. Re-applied on the way in, so "clear the
    config" cannot quietly come to mean "and use the real database".
    """
    saved = {k: v for k, v in os.environ.items() if k.startswith("T1_")}
    _redirect_environment()
    try:
        yield
    finally:
        for name in [k for k in os.environ if k.startswith("T1_")]:
            del os.environ[name]
        os.environ.update(saved)
        _redirect_environment()


# A Python with no torch installed (CPython 3.15 had no wheel until torch 2.15)
# A Python that torch has no wheel for (CPython 3.15, as of torch 2.14.1)
# ---------------------------------------------------------------------------

import importlib.util  # noqa: E402

#: True when torch cannot be imported here at all -- not installed, because
#: PyTorch publishes no wheel for this interpreter. Never true where torch
#: is installed, so a broken torch still fails loudly.
TORCH_MISSING = importlib.util.find_spec("torch") is None


@pytest.hookimpl(hookwrapper=True)
def pytest_make_collect_report(collector):
    """A test module that imports torch is skipped, by name and reason,
    where torch does not exist -- rather than stopping the whole run with a
    collection error. Any other import failure still fails."""
    outcome = yield
    report = outcome.get_result()
    if (TORCH_MISSING and report.failed
            and "No module named 'torch'" in str(report.longrepr)):
        report.outcome = "skipped"
        report.longrepr = (str(collector.path), 0,
                           "Skipped: needs torch, which has no wheel for this Python")


def _needs_missing_torch(excinfo) -> bool:
    """Whether a test failed only because torch is not installed here."""
    exc = excinfo.value
    while exc is not None:
        if isinstance(exc, ModuleNotFoundError) and (exc.name or "").split(".")[0] == "torch":
            return True
        if "PyTorch is not installed" in str(exc):
            return True
        exc = exc.__cause__ or exc.__context__
    return False


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    """The same, for a test that imports torch inside its body or a fixture."""
    outcome = yield
    report = outcome.get_result()
    if (TORCH_MISSING and report.failed and call.excinfo is not None
            and _needs_missing_torch(call.excinfo)):
        report.outcome = "skipped"
        report.longrepr = (str(item.path), item.location[1] or 0,
                           "Skipped: needs torch, which has no wheel for this Python")


# A trail for CI. When HNX_TEST_TRACE names a file, every test's start and
# every failure is appended to it, so a run that hangs (and never reaches its
# summary) still says which test it was in and what had already failed.
_TRACE = os.environ.get("HNX_TEST_TRACE")


if _TRACE:
    # `kill -USR1 <pytest pid>` writes every thread's Python stack beside
    # the trail, which is what a hang that never times out needs.
    import faulthandler as _faulthandler
    import signal as _signal

    if hasattr(_signal, "SIGUSR1"):
        _STACKS = open(_TRACE + ".stacks", "a", encoding="utf-8")  # noqa: SIM115 - lives for the run
        _faulthandler.register(_signal.SIGUSR1, file=_STACKS, all_threads=True)


def _trace(line: str) -> None:
    if not _TRACE:
        return
    try:
        with open(_TRACE, "a", encoding="utf-8") as fh:
            fh.write(line + "\n")
    except OSError:
        pass


def pytest_runtest_logstart(nodeid, location):
    _trace(f"START {nodeid}")


def pytest_runtest_logreport(report):
    if report.failed:
        _trace(f"FAILED {report.nodeid} ({report.when})")
        for line in str(report.longreprtext).splitlines()[-40:]:
            _trace(f"    {line}")


# A maintenance timer that fires for real would execv the test run into a
# fresh copy of itself (or run an update). Every test that wants one passes
# its own restart and update; anything that reaches the real ones is a bug,
# and should fail loudly rather than replace pytest.
def _refuse(*_a, **_k):
    raise RuntimeError("a test reached the real maintenance restart or update")


try:
    from hypernix.t1api import maintenance as _maintenance
except Exception:  # noqa: BLE001 - the T1 extras may not be installed
    _maintenance = None
if _maintenance is not None:
    _maintenance.restart_process = _refuse
    for _name in ("update_and_restart",):
        if hasattr(_maintenance, _name):
            setattr(_maintenance, _name, _refuse)


# ---------------------------------------------------------------------------
# One release series at a time: ``pytest --series 0.72``
# ---------------------------------------------------------------------------
#
# CI runs one pytest job per release series instead of one job for the whole
# suite. tests/release_series.json says which series added each test file; a
# file it does not list belongs to the newest series, so a new test is never
# left out of every job.

import json  # noqa: E402

_SERIES_FILE = _TESTS / "release_series.json"


def load_release_series() -> dict[str, list[str]]:
    """``{series: [test file, ...]}`` in release order, oldest first."""
    data = json.loads(_SERIES_FILE.read_text(encoding="utf-8"))
    return data["series"]


def series_of(path: Path, series: dict[str, list[str]]) -> str:
    """The series a test file belongs to: its listed one, else the newest."""
    try:
        rel = path.resolve().relative_to(_TESTS.parent).as_posix()
    except ValueError:
        rel = path.as_posix()
    for name, files in series.items():
        if rel in files:
            return name
    return list(series)[-1]


def pytest_addoption(parser):
    parser.addoption(
        "--series",
        action="store",
        default=None,
        help="run only the test files the given release series added "
             "(older, 0.5x, 0.6x, 0.70, 0.71, 0.72, 0.73); "
             "see tests/release_series.json",
    )


def pytest_configure(config):
    wanted = config.getoption("--series")
    if wanted is None:
        return
    series = load_release_series()
    if wanted not in series:
        raise pytest.UsageError(
            f"--series {wanted!r}: choose one of {', '.join(series)}")
    config._hnx_series = (wanted, series)


def pytest_ignore_collect(collection_path, config):
    chosen = getattr(config, "_hnx_series", None)
    if chosen is None or collection_path.is_dir():
        return None
    name = collection_path.name
    if not (name.startswith("test_") and name.endswith(".py")):
        return None
    wanted, series = chosen
    return True if series_of(collection_path, series) != wanted else None
