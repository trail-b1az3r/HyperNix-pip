"""The architecture lineage page is generated from the model code and kept in step with it."""
from __future__ import annotations

import importlib.util
import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
PAGE = ROOT / "wiki" / "architecture" / "HyperNix-Lineage.html"


@pytest.fixture(scope="module")
def data() -> dict:
    html = PAGE.read_text(encoding="utf-8")
    m = re.search(r"const DATA = (\{.*?\});\n", html, re.S)
    assert m, "the page carries its data"
    return json.loads(m.group(1))


@pytest.fixture(scope="module")
def lineage():
    spec = importlib.util.spec_from_file_location("render_arch_lineage", ROOT / "scripts" / "render_arch_lineage.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_every_step_is_on_the_page(data: dict) -> None:
    assert [a["id"] for a in data["archs"]] == ["qwen2", "v2", "v3", "v3-2", "v3-3", "v4", "v4-moe"]
    for a in data["archs"]:
        assert data["default"] in a["presets"], a["id"]
        for p in a["presets"].values():
            assert p["stack"] and p["anatomy"] and p["params"] >= p["active"] > 0
            assert p["cache"] > 0 and p["full"] > 0


def test_the_page_matches_the_code(data: dict, lineage) -> None:
    """Regenerate with ``python scripts/render_arch_lineage.py`` when this fails."""
    by_id = {a["id"]: a for a in data["archs"]}
    for arch_id, build in (("qwen2", lineage.describe_qwen2), ("v2", lineage.describe_v2),
                           ("v3", lineage.describe_v3), ("v3-3", lineage.describe_v33),
                           ("v4", lambda n: lineage.describe_v4(n, False))):
        fresh = json.loads(json.dumps(build("cpu-nano")))
        page = by_id[arch_id]["presets"]["cpu-nano"]
        assert {k: fresh[k] for k in ("params", "active", "cache", "stack")} == \
               {k: page[k] for k in ("params", "active", "cache", "stack")}, arch_id


def test_the_shared_core_is_counted_once(data: dict) -> None:
    p = next(a for a in data["archs"] if a["id"] == "v3-2")["presets"]["small"]
    shared = [layer for layer in p["stack"] if layer["s"]]
    assert shared, "repeat passes of the core are marked"
    assert len(p["stack"]) - len(shared) == p["unique"]
