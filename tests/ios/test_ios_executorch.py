"""ExecuTorch is built into the iPhone app: the package, the guards and the file format."""
from __future__ import annotations

import re
from pathlib import Path

import yaml

from hypernix.hyperlink import executorch_export

ROOT = Path(__file__).resolve().parents[2]
IOS = ROOT / "ios"
SPEC = yaml.safe_load((IOS / "project.yml").read_text(encoding="utf-8"))
ENGINE = (IOS / "HyperLink/Sources/OnDevice/ExecuTorchEngine.swift").read_text(encoding="utf-8")
VIEW = (IOS / "HyperLink/Sources/Views/ExecuTorchView.swift").read_text(encoding="utf-8")


def _et_deps():
    return [d for d in SPEC["targets"]["HyperLink"]["dependencies"] if d.get("package") == "ExecuTorch"]


def test_the_package_is_a_release_branch():
    pkg = SPEC["packages"]["ExecuTorch"]
    assert pkg["url"] == "https://github.com/pytorch/executorch.git"
    assert re.fullmatch(r"swiftpm-\d+\.\d+\.\d+", pkg["branch"])


def test_the_runtime_the_llm_runner_and_cpu_kernels_are_linked():
    products = {d["product"] for d in _et_deps()}
    assert {"executorch", "executorch_llm", "backend_xnnpack", "kernels_optimized"} <= products


def test_only_iphone_and_ipad_link_it():
    # Mac Catalyst leaves it out; the Swift checks canImport instead.
    assert all(d.get("platformFilter") == "iOS" for d in _et_deps())
    settings = SPEC["targets"]["HyperLink"]["settings"]["base"]
    assert "-all_load" in settings["OTHER_LDFLAGS[sdk=iphoneos*]"]
    assert "-all_load" in settings["OTHER_LDFLAGS[sdk=iphonesimulator*]"]
    assert "-all_load" not in settings["OTHER_LDFLAGS"]


def test_every_use_is_behind_canimport():
    assert "#if canImport(ExecuTorch)\nimport ExecuTorch\n#endif" in ENGINE
    assert "#if canImport(ExecuTorchLLM)\nimport ExecuTorchLLM\n#endif" in ENGINE
    assert "import ExecuTorch" not in VIEW


def test_the_app_reads_what_the_exporter_writes():
    assert f'static let format = "{executorch_export.FORMAT}"' in ENGINE
    for method in ("init_params", "train_step"):  # the app does not call forward
        assert f'"{method}"' in ENGINE
    for key in ("seq_len", "vocab_size", "num_params"):
        assert f'"{key}"' in ENGINE
