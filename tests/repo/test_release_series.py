"""tests/release_series.json, which CI's per-series pytest jobs read."""
from __future__ import annotations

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


def test_macos_is_one_job_per_python_and_runs_every_series():
    """28 macOS jobs queued past GitHub's limit and were dropped unrun."""
    macos = CI[CI.index("  test-macos:\n"):CI.index("  test-linux:\n")]
    assert "matrix.series" not in macos and 'python-version: ["3.11", "3.12", "3.14", "3.15"]' in macos
    assert "tests/release_series.json" in macos and 'pytest -q --series "$series"' in macos
