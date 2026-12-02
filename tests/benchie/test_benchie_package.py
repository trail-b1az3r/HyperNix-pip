"""Benchie's screen ships like hyped-pro's and tvtop-max's, and is released with them."""
from __future__ import annotations

import json
import tomllib
from pathlib import Path

import hypernix
from hypernix.benchie import cli
from hypernix.interfaces import hyped_pro_otui as otui

ROOT = Path(__file__).resolve().parents[2]
APP = cli.APP_DIR


def test_the_commands_exist():
    scripts = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]["scripts"]
    assert scripts["benchie"] == "hypernix.benchie.cli:main"


def test_the_app_ships_and_its_node_modules_do_not():
    pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    for item in ("package.json", "bun.lock", "tsconfig.json", "src/*.ts"):
        assert f'"benchie/benchie_app/{item}"' in pyproject
    manifest = (ROOT / "MANIFEST.in").read_text(encoding="utf-8")
    assert "recursive-include src/hypernix/benchie/benchie_app" in manifest
    assert "prune src/hypernix/benchie/benchie_app/node_modules" in manifest
    assert (APP / "src" / "index.ts").is_file() and (APP / "bun.lock").is_file()


def test_the_app_version_is_the_package_version():
    package = json.loads((APP / "package.json").read_text(encoding="utf-8"))
    assert package["version"] == otui.semver_of(hypernix.__version__)
    assert f'export const VERSION = "{package["version"]}"' in (APP / "src" / "app.ts").read_text(encoding="utf-8")


def test_the_release_bumps_and_commits_it():
    workflow = (ROOT / ".github" / "workflows" / "public-release.yml").read_text(encoding="utf-8")
    bump = workflow[workflow.index("Bump versions in source"):]
    bump = bump[:bump.index("- name: Lint")]
    assert 'src/hypernix/benchie/benchie_app")' in bump
    commit = workflow[workflow.index("- name: Commit version bump"):]
    staged = commit[commit.index("git add"):commit.index("git diff --cached")]
    for path in ("src/hypernix/benchie/benchie_app/package.json", "src/hypernix/benchie/benchie_app/src/app.ts"):
        assert path in staged


def test_ci_runs_its_tests():
    ci = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    job = ci[ci.index("  benchie:"):]
    assert "working-directory: src/hypernix/benchie/benchie_app" in job[:600]
    assert "bun test" in job[:900]
    assert "benchie_app" in ci[ci.index("for app in"):ci.index("for app in") + 80]
