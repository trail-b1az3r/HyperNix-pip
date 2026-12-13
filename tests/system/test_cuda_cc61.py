"""hnx cuda-cc61: clone CUDA 13.x, route sm_61 builds to 12.x, swap it in.

No real toolkit is needed: each test builds a fake CUDA tree whose ``nvcc``
is a shell script that prints its own name and arguments, so the router can
be run end to end and seen to pick the right compiler.
"""
from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import pytest

from hypernix.system import cuda_cc61 as cc
from hypernix.system import cuda_cc61_cli as cli

posix_only = pytest.mark.skipif(os.name != "posix", reason="the router is a POSIX executable")


def make_toolkit(root: Path, version: str, label: str) -> Path:
    (root / "bin").mkdir(parents=True)
    (root / "lib64").mkdir()
    (root / "lib64" / "libcudart.so.12").write_text("lib")
    (root / "include").mkdir()
    (root / "include" / "cuda.h").write_text("/* header */")
    (root / "version.json").write_text(json.dumps({"cuda": {"name": "CUDA SDK", "version": version}}))
    nvcc = root / "bin" / "nvcc"
    nvcc.write_text(f'#!/bin/sh\necho {label} "$@"\n')
    nvcc.chmod(0o755)
    (root / "bin" / "nvcc.profile").write_text("TOP = $(_HERE_)/..\n")
    return root


# ---------------------------------------------------------------------------
# Versions and toolkits
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("text,expected", [
    ("13.0.2", (13, 0, 2)),
    ("CUDA Version 12.9.1", (12, 9, 1)),
    ("1:13.1.0-2", (1,)),
    ("", ()),
    ("580.95.05", (580, 95, 5)),
])
def test_parse_version(text, expected):
    assert cc.parse_version(text) == expected


def test_read_toolkit_from_version_json(tmp_path):
    root = make_toolkit(tmp_path / "cuda", "13.0.2", "modern")
    info = cc.read_toolkit(root)
    assert info is not None
    assert info.version == (13, 0, 2)
    assert info.major == 13
    assert not info.can_target_sm61
    assert info.lib_dir == root / "lib64"


def test_read_toolkit_version_txt_and_missing(tmp_path):
    assert cc.read_toolkit(tmp_path) is None
    root = tmp_path / "old"
    (root / "bin").mkdir(parents=True)
    (root / "bin" / "nvcc").write_text("")
    (root / "version.txt").write_text("CUDA Version 11.8.89\n")
    info = cc.read_toolkit(root)
    assert info.version == (11, 8, 89)
    assert info.can_target_sm61


def test_find_system_toolkit_uses_cuda_home_first(tmp_path):
    a = make_toolkit(tmp_path / "a", "13.0.2", "a")
    make_toolkit(tmp_path / "b", "12.9.1", "b")
    info = cc.find_system_toolkit(env={"CUDA_HOME": str(a)}, which=lambda _: str(tmp_path / "b" / "bin" / "nvcc"))
    assert info.root == a


def test_find_legacy_toolkits_newest_first_and_skips_13(tmp_path):
    make_toolkit(tmp_path / "cuda-12.4", "12.4.1", "x")
    make_toolkit(tmp_path / "cuda-12.9", "12.9.1", "y")
    make_toolkit(tmp_path / "cuda-13.0", "13.0.2", "z")
    found = cc.find_legacy_toolkits(globs=[str(tmp_path / "cuda-*")])
    assert [t.version_str for t in found] == ["12.9.1", "12.4.1"]


# ---------------------------------------------------------------------------
# The package manager
# ---------------------------------------------------------------------------


PACMAN_QI = """Name            : cuda
Version         : 13.0.2-1
Provides        : cuda-toolkit  cuda-sdk  libcudart.so=13-64
                  libcublas.so=13-64
Depends On      : gcc14
"""


def fake_runner(table):
    def run(argv, **_kw):
        key = tuple(argv)
        if key not in table:
            return subprocess.CompletedProcess(argv, 1, "", "")
        return subprocess.CompletedProcess(argv, 0, table[key], "")
    return run


def test_package_owner_pacman():
    run = fake_runner({
        ("pacman", "-Qoq", "/opt/cuda/bin/nvcc"): "cuda\n",
        ("pacman", "-Qi", "cuda"): PACMAN_QI,
        ("pacman", "-Qlq", "cuda"): "/opt/cuda/\n/opt/cuda/bin/\n/opt/cuda/bin/nvcc\n",
    })
    owner = cc.package_owner("/opt/cuda/bin/nvcc", run=run, which=lambda n: "/usr/bin/pacman" if n == "pacman" else None)
    assert owner.manager == "pacman"
    assert owner.name == "cuda"
    assert owner.version == "13.0.2-1"
    assert owner.provides == ["cuda-toolkit", "cuda-sdk", "libcudart.so=13-64", "libcublas.so=13-64"]
    assert owner.files[-1] == "/opt/cuda/bin/nvcc"


def test_package_owner_dpkg_and_none():
    run = fake_runner({
        ("dpkg", "-S", "/usr/local/cuda/bin/nvcc"): "cuda-nvcc-13-0: /usr/local/cuda/bin/nvcc\n",
        ("dpkg-query", "-W", "-f=${Version}", "cuda-nvcc-13-0"): "13.0.88-1",
        ("dpkg", "-L", "cuda-nvcc-13-0"): "/usr/local/cuda/bin/nvcc\n",
    })
    owner = cc.package_owner("/usr/local/cuda/bin/nvcc", run=run, which=lambda n: n == "dpkg" and "/usr/bin/dpkg")
    assert (owner.manager, owner.name, owner.version) == ("dpkg", "cuda-nvcc-13-0", "13.0.88-1")
    assert cc.package_owner("/x", run=run, which=lambda n: None).manager == "none"


# ---------------------------------------------------------------------------
# The plan
# ---------------------------------------------------------------------------


def tk(version, root="/opt/cuda"):
    return cc.ToolkitInfo(root=Path(root), version=cc.parse_version(version))


def test_plan_blocked_without_system():
    plan = cc.make_plan(None, None, cc.PackageOwner(), 61, "")
    assert plan.status == "blocked" and plan.problems


def test_plan_not_needed_on_cuda_12():
    plan = cc.make_plan(tk("12.9.1"), None, cc.PackageOwner(), 61, "")
    assert plan.status == "not-needed"


def test_plan_blocked_without_legacy_names_the_fix():
    plan = cc.make_plan(tk("13.0.2"), None, cc.PackageOwner(), 61, "580.95.05")
    assert plan.status == "blocked"
    assert "cuda-12.9" in plan.problems[0]


def test_plan_ready_with_pacman():
    owner = cc.PackageOwner(manager="pacman", name="cuda", version="13.0.2-1", files=["/opt/cuda/bin/nvcc"])
    plan = cc.make_plan(tk("13.0.2"), tk("12.9.1", "/opt/cuda-12.9"), owner, 61, "580.95.05")
    assert plan.ok
    assert plan.warnings == []
    assert any("pacman -U" in a for a in plan.actions)
    assert any("sudo pacman -S cuda" in a for a in plan.actions)


def test_plan_warns_about_590_driver_on_pascal():
    plan = cc.make_plan(tk("13.0.2"), tk("12.9.1", "/opt/cuda-12.9"), cc.PackageOwner(), 61, "590.44.01")
    assert plan.ok
    assert any("580" in w and "nvidia-580xx-dkms" in w for w in plan.warnings)


def test_plan_warns_about_driver_too_old_for_13_and_modern_gpu():
    plan = cc.make_plan(tk("13.0.2"), tk("12.9.1", "/opt/cuda-12.9"), cc.PackageOwner(), 86, "570.10")
    assert any("580.65.06" in w for w in plan.warnings)
    assert any("already supports" in w for w in plan.warnings)


def test_plan_sees_an_installed_clone(tmp_path):
    root = make_toolkit(tmp_path / "cuda", "13.0.2", "x")
    (root / cc.MANIFEST_NAME).write_text("{}")
    plan = cc.make_plan(cc.read_toolkit(root), None, cc.PackageOwner(), 61, "")
    assert plan.status == "installed"


# ---------------------------------------------------------------------------
# The router's decision
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("argv,env,native,expected", [
    (["-arch=sm_61", "x.cu"], {}, None, "legacy"),
    (["-arch", "sm_61", "x.cu"], {}, 86, "legacy"),
    (["--gpu-architecture=compute_61", "-code=sm_61"], {}, None, "legacy"),
    (["-gencode", "arch=compute_61,code=sm_61", "x.cu"], {}, None, "legacy"),
    (["--generate-code=arch=compute_61,code=[compute_61,sm_61]"], {}, None, "legacy"),   # CMake
    (["-gencode=arch=compute_61,code=sm_61", "-gencode=arch=compute_86,code=sm_86"], {}, None, "legacy"),
    (["-arch=sm_86", "x.cu"], {}, 61, "modern"),
    (["-gencode", "arch=compute_75,code=sm_75"], {}, 61, "modern"),
    (["-arch=native", "x.cu"], {}, 61, "legacy"),
    (["-arch=native", "x.cu"], {}, 89, "modern"),
    (["-arch=all-major"], {}, 61, "legacy"),
    (["-arch=all"], {}, 120, "modern"),
    (["--version"], {}, 61, "legacy"),
    (["--version"], {}, 86, "modern"),
    (["--version"], {}, None, "modern"),
    (["x.cu"], {"TORCH_CUDA_ARCH_LIST": "6.1+PTX"}, 86, "legacy"),
    (["x.cu"], {"TORCH_CUDA_ARCH_LIST": "7.5;8.6"}, 61, "modern"),
    (["x.cu"], {"CUDAARCHS": "61;86"}, None, "legacy"),
    (["-arch=sm_86"], {"HNX_CUDA_FORCE": "legacy"}, None, "legacy"),
    (["-arch=sm_61"], {"HNX_CUDA_FORCE": "modern"}, None, "modern"),
    (["x.cu"], {"HNX_CUDA_NATIVE_ARCH": "6.1"}, 86, "legacy"),
    (["-c", "x.cu", "-o", "x.o"], {}, None, "modern"),
])
def test_route_args(argv, env, native, expected):
    assert cc.route_args(argv, env, native) == expected


def test_remap_paths_moves_toolkit_paths_to_legacy():
    args = ["-I/opt/cuda/include", "-isystem", "/opt/cuda/targets/x86_64-linux/include",
            "-L/opt/cuda/lib64", "/opt/cuda/lib64/libcudart.so", "-I/opt/cudax/include", "x.cu"]
    assert cc.remap_paths(args, "/opt/cuda", "/opt/cuda-12.9") == [
        "-I/opt/cuda-12.9/include", "-isystem", "/opt/cuda-12.9/targets/x86_64-linux/include",
        "-L/opt/cuda-12.9/lib64", "/opt/cuda-12.9/lib64/libcudart.so", "-I/opt/cudax/include", "x.cu"]


def test_remap_paths_leaves_an_embedded_legacy_alone():
    args = ["-I/opt/cuda/legacy/12.9.1/include", "-I/opt/cuda/include"]
    assert cc.remap_paths(args, "/opt/cuda", "/opt/cuda/legacy/12.9.1") == [
        "-I/opt/cuda/legacy/12.9.1/include", "-I/opt/cuda/legacy/12.9.1/include"]


def test_route_args_source_stands_alone():
    # The router script carries route_args's source; it must not lean on
    # anything at module level.
    ns: dict = {}
    exec(compile(cc.render_wrapper("/m/nvcc", "/l/nvcc"), "nvcc", "exec"), ns)
    assert ns["route_args"](["-arch=sm_61"], {}, None) == "legacy"


# ---------------------------------------------------------------------------
# Building the clone, end to end on fake trees
# ---------------------------------------------------------------------------


@pytest.fixture
def trees(tmp_path):
    system = make_toolkit(tmp_path / "opt" / "cuda", "13.0.2", "MODERN")
    legacy = make_toolkit(tmp_path / "opt" / "cuda-12.9", "12.9.1", "LEGACY")
    return tmp_path, system, legacy


def ready_plan(system, legacy, owner=None, native=61):
    return cc.make_plan(cc.read_toolkit(system), cc.read_toolkit(legacy), owner or cc.PackageOwner(), native, "580.95.05")


def test_build_refuses_a_blocked_plan(trees):
    tmp, system, _ = trees
    plan = cc.make_plan(cc.read_toolkit(system), None, cc.PackageOwner(), 61, "")
    with pytest.raises(RuntimeError):
        cc.build_clone(plan, tmp / "stage")


@posix_only
def test_build_without_package_clones_prefix_and_leaves_original(trees):
    tmp, system, legacy = trees
    before = (system / "bin" / "nvcc").read_text()
    res = cc.build_clone(ready_plan(system, legacy), tmp / "stage")

    assert (system / "bin" / "nvcc").read_text() == before          # untouched
    assert not (system / "bin" / cc.MODERN_NVCC_NAME).exists()
    clone = res.clone_root
    assert clone == tmp / "stage" / "root" / str(os.path.realpath(system)).lstrip("/")
    assert (clone / "include" / "cuda.h").read_text() == "/* header */"
    assert (clone / "bin" / cc.MODERN_NVCC_NAME).read_text() == before
    assert "nvcc router written by HyperNix" in (clone / "bin" / "nvcc").read_text()
    assert os.access(clone / "bin" / "nvcc", os.X_OK)
    manifest = json.loads(res.manifest.read_text())
    assert manifest["system"]["version"] == "13.0.2"
    assert manifest["legacy"]["version"] == "12.9.1"
    assert res.pkgbuild is None
    install = res.install_script.read_text()
    assert "sudo mv" in install and ".hnx-backup-13.0.2" in install
    assert "sudo mv" in res.restore_script.read_text()


@posix_only
def test_router_runs_the_right_compiler(trees):
    tmp, system, legacy = trees
    res = cc.build_clone(ready_plan(system, legacy, native=86), tmp / "stage")
    # Point the router at the staged real nvcc (it is written with the
    # installed path, which in this test is the original tree).
    text = res.wrapper.read_text().replace(
        repr(str(Path(os.path.realpath(system)) / "bin" / cc.MODERN_NVCC_NAME)),
        repr(str(res.clone_root / "bin" / cc.MODERN_NVCC_NAME)),
    )
    res.wrapper.write_text(text)
    env = {k: v for k, v in os.environ.items() if not k.startswith(("HNX_", "TORCH_CUDA", "CUDAARCHS"))}

    def run(*args, **extra):
        return subprocess.run([str(res.wrapper), *args], capture_output=True, text=True,
                              env={**env, **extra}, check=True).stdout.split()

    out = run("-arch=sm_61", "x.cu", "-o", "x")
    assert out[0] == "LEGACY"
    assert "-Xlinker" in out and f"-rpath={os.path.realpath(legacy)}/lib64" in out
    modern_inc = f"-I{os.path.realpath(system)}/include"
    out = run("-arch=sm_61", modern_inc, "x.cu")
    assert f"-I{os.path.realpath(legacy)}/include" in out           # 13.x headers swapped for 12.x
    assert modern_inc in run("-arch=sm_86", modern_inc, "x.cu")
    out = run("-c", "-arch=sm_61", "x.cu")
    assert out[0] == "LEGACY" and "-Xlinker" not in out          # compile only: no link flags
    assert run("-arch=sm_86", "x.cu")[0] == "MODERN"
    assert run("--version")[0] == "MODERN"                         # native 8.6
    assert run("--version", HNX_CUDA_FORCE="legacy")[0] == "LEGACY"
    assert "-Xlinker" not in run("-arch=sm_61", "x.cu", HNX_CC61_NO_RPATH="1")


@posix_only
def test_build_with_pacman_writes_a_package_recipe(trees):
    tmp, system, legacy = trees
    real = Path(os.path.realpath(system))
    files = [f"{real}/", f"{real}/bin/", f"{real}/bin/nvcc", f"{real}/bin/nvcc.profile",
             f"{real}/include/", f"{real}/include/cuda.h", f"{real}/version.json"]
    owner = cc.PackageOwner(manager="pacman", name="cuda", version="13.0.2-1",
                            provides=["cuda-toolkit", "libcudart.so=13-64"], files=files)
    legacy_owner = cc.PackageOwner(manager="pacman", name="cuda-12.9", version="12.9.1-1")
    res = cc.build_clone(ready_plan(system, legacy, owner), tmp / "stage", legacy_owner=legacy_owner)

    assert res.copied_files == len(files)
    assert not (res.clone_root / "lib64").exists()                 # not in the package's list
    pkgbuild = res.pkgbuild.read_text()
    assert "pkgname=cuda-cc61" in pkgbuild
    assert "pkgver=13.0.2\n" in pkgbuild
    assert "provides=(cuda=13.0.2 cuda-toolkit libcudart.so=13-64)" in pkgbuild
    assert "conflicts=(cuda)" in pkgbuild
    assert "depends=(cuda-12.9)" in pkgbuild
    install = res.install_script.read_text()
    assert "makepkg" in install and "sudo pacman -U ./cuda-cc61-" in install
    assert res.restore_script.read_text().strip().endswith("sudo pacman -S cuda")


@posix_only
def test_embed_legacy_copies_it_into_the_clone(trees):
    tmp, system, legacy = trees
    res = cc.build_clone(ready_plan(system, legacy, native=86), tmp / "stage", embed_legacy=True)
    embedded = res.clone_root / "legacy" / "12.9.1"
    assert (embedded / "bin" / "nvcc").is_file()
    text = res.wrapper.read_text()
    assert repr(str(Path(os.path.realpath(system)) / "legacy" / "12.9.1" / "bin" / "nvcc")) in text


@posix_only
def test_rebuild_replaces_the_stage(trees):
    tmp, system, legacy = trees
    cc.build_clone(ready_plan(system, legacy), tmp / "stage")
    res = cc.build_clone(ready_plan(system, legacy), tmp / "stage")
    assert (res.clone_root / "bin" / cc.MODERN_NVCC_NAME).read_text().startswith("#!/bin/sh")


# ---------------------------------------------------------------------------
# The command line
# ---------------------------------------------------------------------------


@pytest.fixture
def quiet_machine(monkeypatch):
    monkeypatch.setattr(cc, "detect_native_arch", lambda: 61)
    monkeypatch.setattr(cc, "detect_driver", lambda: "580.95.05")
    monkeypatch.setattr(cc, "package_owner", lambda path, run=None, which=None: cc.PackageOwner())


def test_cli_status_json(trees, quiet_machine, capsys):
    _, system, legacy = trees
    code = cli.main(["status", "--json", "--system-root", str(system), "--legacy-root", str(legacy)])
    data = json.loads(capsys.readouterr().out)
    assert code == 0
    assert data["status"] == "ready"
    assert data["legacy"]["version"] == "12.9.1"


def test_cli_status_blocked_exit_code(tmp_path, quiet_machine, capsys):
    system = make_toolkit(tmp_path / "cuda", "13.0.2", "M")
    code = cli.main(["status", "--system-root", str(system), "--legacy-root", str(tmp_path / "nope")])
    assert code == 2
    assert "problem:" in capsys.readouterr().out


@posix_only
def test_cli_build_then_install_prints_without_yes(trees, quiet_machine, capsys):
    tmp, system, legacy = trees
    stage = tmp / "stage"
    args = ["--system-root", str(system), "--legacy-root", str(legacy), "--stage", str(stage)]
    assert cli.main(["build", *args]) == 0
    capsys.readouterr()
    assert cli.main(["install", *args]) == 0
    out = capsys.readouterr().out
    assert "--yes" in out and "sudo mv" in out
    assert cli.main(["restore", *args]) == 0


def test_cli_route(capsys, monkeypatch):
    monkeypatch.delenv("HNX_CUDA_FORCE", raising=False)
    monkeypatch.delenv("TORCH_CUDA_ARCH_LIST", raising=False)
    monkeypatch.delenv("CUDAARCHS", raising=False)
    monkeypatch.delenv("HNX_CUDA_NATIVE_ARCH", raising=False)
    assert cli.main(["route", "--native-arch", "86", "--", "-arch=sm_61", "x.cu"]) == 0
    assert capsys.readouterr().out.strip() == "legacy"


def test_hnx_knows_the_command():
    from hypernix.interfaces import cli as hnx

    assert "cuda-cc61" in hnx._SUBCOMMANDS
    import hypernix

    assert "cuda_cc61" in hypernix.MODULE_CATEGORIES["system"]
