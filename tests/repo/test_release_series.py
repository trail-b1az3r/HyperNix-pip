"""tests/release_series.json, which CI's per-series pytest jobs read."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SERIES = json.loads((ROOT / "tests" / "release_series.json").read_text(encoding="utf-8"))["series"]
CI = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")


def test_every_listed_file_exists():
    missing = [f for files in SERIES.values() for f in files if not (ROOT / f).is_file()]
    assert not missing, f"listed in release_series.json but gone: {missing}"


def test_no_file_is_in_two_series():
    seen: dict[str, str] = {}
    for name, files in SERIES.items():
        for f in files:
            assert f not in seen, f"{f} is in both {seen[f]} and {name}"
            seen[f] = name


def test_series_are_in_release_order():
    assert list(SERIES) == ["older", "0.5x", "0.6x", "0.70", "0.71", "0.72", "0.73"]


def test_ci_runs_every_series():
    for name in SERIES:
        assert f'"{name}"' in CI, f"ci.yml has no pytest job for series {name}"


class TestMacosJobs:
    """GitHub drops macOS jobs that wait too long; CI queues those again."""

    WORKFLOW = (ROOT / ".github" / "workflows" / "macos-tests.yml").read_text(encoding="utf-8")

    @staticmethod
    def _script():
        path = ROOT / ".github" / "scripts" / "macos_jobs.py"
        spec = importlib.util.spec_from_file_location("macos_jobs", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    @staticmethod
    def _job(version, conclusion, runner="", call="test-macos"):
        return {"name": f"{call} / test all series (py{version} on macOS)", "conclusion": conclusion,
                "runner_name": runner}

    def test_a_job_runs_every_series_and_has_the_name_the_script_knows(self):
        script = self._script()
        assert "tests/release_series.json" in self.WORKFLOW and 'pytest -q --series "$series"' in self.WORKFLOW
        assert "name: test all series (py${{ matrix.python-version }} on macOS)" in self.WORKFLOW
        assert f"versions: '{json.dumps(list(script.VERSIONS))}'" in CI

    def test_only_a_job_that_never_started_is_tried_again(self):
        script = self._script()
        simulator = {"name": "integration-ios / integration — iPhone simulator + live API", "conclusion": "cancelled"}
        assert script.outcomes([
            self._job("3.11", "success", "mac-1"), self._job("3.12", "failure", "mac-2"),
            self._job("3.14", "cancelled"), self._job("3.15", "cancelled", "mac-3"), simulator,
        ]) == {"3.11": "passed", "3.12": "failed", "3.14": "missed", "3.15": "failed", script.IOS: "missed"}
        ios = (ROOT / ".github" / "workflows" / "ios-integration.yml").read_text(encoding="utf-8")
        assert "name: integration — iPhone simulator + live API" in ios

    def test_the_jobs_that_ask_are_not_taken_for_the_ones_asked_about(self):
        """macos-complete reads a job list it is itself on, still running."""
        script = self._script()
        import yaml

        jobs = yaml.safe_load(CI)["jobs"]
        asking = [{"name": job["name"], "conclusion": None} for key, job in jobs.items() if "steps" in job]
        assert {"macOS stage (all Pythons, iPhone simulator)"} <= {job["name"] for job in asking}
        assert set(script.outcomes(asking).values()) == {"missed"}

    def test_a_later_try_counts_but_never_hides_a_failure(self):
        script = self._script()
        dropped = [self._job(v, "cancelled") for v in script.VERSIONS]
        later = [self._job(v, "success", "mac", "test-macos-again") for v in ("3.11", "3.12", "3.14")]
        assert script.outcomes(dropped + later)["3.15"] == "missed"
        failed = self._job("3.15", "failure", "mac", "test-macos-again")
        passed = self._job("3.15", "success", "mac", "test-macos-last")
        assert script.outcomes([*dropped, *later, failed, passed])["3.15"] == "failed"

    def test_pages_are_read_one_after_another(self):
        page = json.dumps({"jobs": [self._job("3.11", "success", "mac")]})
        assert len(self._script().read_jobs(f"{page}\n{page}\n")) == 2
