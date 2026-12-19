"""A GPU backend on a CPU-only llama.cpp is refused, not run on the CPU.

From a real session (0.73.3): ``hnx-t1 runner start --backend hnx-cuda``
loaded a 1.7B model on a native/ggml-hnx build made without
-DGGML_CUDA=ON. llama-server ignored ``-ngl 999`` and ran every layer on
the CPU at 12 tokens/s, the runner reported "the whole model fits in
VRAM", and a 2048-token benchmark reply through T1 took three minutes,
which looked like T1 hanging. A build now says which GPU backends it has,
a GPU backend prefers a build that has one, and asks for it in words when
none does.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest
from test_runner_build_choice import (  # noqa: F401 - the fixture
    ALL,
    _isolated,
    fake_build,
    gguf_with,
)

from hypernix.hyperlink.managed import ManagedError, ManagedRunner
from hypernix.quant import runtime_bridge as bridge
from hypernix.quant.gguf import GGMLType


def with_gpu(build: Path, name: str = "cuda") -> Path:
    (build / "bin" / f"libggml-{name}{bridge._library_suffix()}").write_bytes(b"\x7fELF")
    return build


class TestWhatABuildRunsOn:
    def test_a_cpu_only_build_has_no_gpu_backend(self, tmp_path):
        assert bridge.find_build(fake_build(tmp_path / "cpu", types=ALL)).gpu_backends == frozenset()

    def test_a_backend_library_beside_the_others_is_found(self, tmp_path):
        build = bridge.find_build(with_gpu(fake_build(tmp_path / "gpu", types=ALL)))
        assert build.gpu_backends == {"cuda"}
        assert build.to_dict()["gpu_backends"] == ["cuda"]

    def test_a_static_build_is_read_from_its_symbols(self, tmp_path):
        root = fake_build(tmp_path / "static", types=ALL)
        lib = root / "bin" / f"libggml{bridge._library_suffix()}"
        lib.write_bytes(lib.read_bytes() + b"ggml_backend_vulkan_reg\0")
        assert bridge.find_build(root).gpu_backends == {"vulkan"}


class TestWhichBuildIsChosenForTheGpu:
    def test_a_patched_gpu_build_wins_when_the_gpu_is_wanted(self, tmp_path, monkeypatch):
        cpu = fake_build(tmp_path / "cpu", types=ALL)
        gpu = with_gpu(fake_build(tmp_path / "gpu", types=ALL))
        monkeypatch.setattr(bridge, "candidate_build_dirs", lambda: [cpu, gpu])
        assert bridge.find_build(gpu=True).bin_dir == gpu / "bin"
        assert bridge.find_build().bin_dir == cpu / "bin"      # unchanged without it

    def test_a_stock_gpu_build_serves_an_ordinary_model(self, tmp_path, monkeypatch):
        patched = fake_build(tmp_path / "hnx", types=ALL)
        stock = with_gpu(fake_build(tmp_path / "stock"))
        monkeypatch.setattr(bridge, "candidate_build_dirs", lambda: [patched, stock])
        assert bridge.find_build(gpu=True).bin_dir == stock / "bin"
        # ...but not one with HyperNix types, nor a HyperNix architecture.
        assert bridge.find_build(need={210}, gpu=True).bin_dir == patched / "bin"
        assert bridge.find_build(gpu=True, stock_ok=False).bin_dir == patched / "bin"


@pytest.mark.skipif(sys.platform == "win32", reason="the fake server is a shell script")
class TestTheRunner:
    @pytest.mark.parametrize("backend", ["hnx-cuda", "cuda", "vulkan"])
    def test_a_gpu_backend_on_a_cpu_only_build_is_refused(self, tmp_path, monkeypatch, backend):
        fake_build(Path.home() / "llama.cpp", types=ALL)
        model = gguf_with(tmp_path / "lfm.gguf", GGMLType.F32)

        def refuse(*a, **k):
            raise AssertionError("llama-server must not be started")
        monkeypatch.setattr(subprocess, "Popen", refuse)
        with pytest.raises(ManagedError) as caught:
            ManagedRunner(port=18997).load(model, backend=backend)
        text = str(caught.value)
        assert "CPU only" in text and "build.sh" in text and "--backend cpu" in text
        assert ("-DGGML_VULKAN=ON" if backend == "vulkan" else "build.sh --cuda") in text

    def test_auto_on_a_cpu_only_build_plans_for_the_cpu(self, tmp_path):
        fake_build(Path.home() / "llama.cpp", types=ALL,
                   server='echo "$@" > "$(dirname "$0")/argv"; exit 3')
        model = gguf_with(tmp_path / "lfm.gguf", GGMLType.F32)
        with pytest.raises(ManagedError) as caught:
            ManagedRunner(port=18997).load(model, timeout=20)
        text = str(caught.value)
        assert "exited (code 3)" in text
        assert "CPU" in text and "VRAM" not in text.split("Placement was:")[1].splitlines()[0]
        argv = (Path.home() / "llama.cpp" / "build" / "bin" / "argv").read_text()
        assert "-ngl" not in argv

    def test_a_gpu_build_is_started_for_hnx_cuda(self, tmp_path):
        with_gpu(fake_build(Path.home() / "llama.cpp", types=ALL, server="exit 3"))
        model = gguf_with(tmp_path / "lfm.gguf", GGMLType.F32)
        with pytest.raises(ManagedError) as caught:
            ManagedRunner(port=18997).load(model, backend="hnx-cuda", timeout=20)
        assert "exited (code 3)" in str(caught.value)    # got as far as starting it


@pytest.mark.skipif(sys.platform == "win32", reason="build.sh is bash")
class TestBuildShPicksACudaThatStillBuildsThisGpu:
    """``build.sh --cuda`` skips an nvcc that has dropped the GPU (NVIDIA is
    removing offline builds before sm_75) and a g++ newer than nvcc takes."""

    SCRIPT = Path(__file__).resolve().parents[2] / "native" / "ggml-hnx" / "build.sh"

    def _run(self, tmp_path, toolkits: dict[str, list[str]], gxx_ok: dict[str, bool], arch="61"):
        bin_dir = tmp_path / "bin"
        bin_dir.mkdir()
        for gxx in gxx_ok:
            (bin_dir / gxx).write_text("#!/bin/sh\n", encoding="utf-8")
            (bin_dir / gxx).chmod(0o755)
        nvccs = []
        for version, archs in toolkits.items():
            nvcc = tmp_path / f"cuda-{version}" / "bin" / "nvcc"
            nvcc.parent.mkdir(parents=True)
            ok = " ".join(g for g, good in gxx_ok.items() if good)
            nvcc.write_text(
                "#!/bin/sh\n"
                f'case "$1" in --list-gpu-arch) printf "%s\\n" {" ".join("compute_" + a for a in archs)}; exit 0;; '
                f'--version) echo "release {version}, V{version}"; exit 0;; esac\n'
                f'for g in {ok}; do [ "$2" = "{bin_dir}/$g" ] && exit 0; done\nexit 1\n',
                encoding="utf-8")
            nvcc.chmod(0o755)
            nvccs.append(str(nvcc))
        text = self.SCRIPT.read_text(encoding="utf-8")
        body = text[text.index("CUDA_ARGS=()"):text.index('[ "$CUDA_BUILD" = "1" ] && cuda_setup')]
        # Only the fakes: no real nvcc, nvidia-smi or /opt/cuda.
        body = body.replace("ls -d /opt/cuda*/bin/nvcc /usr/local/cuda*/bin/nvcc", "printf '%s\\n' " + " ".join(nvccs))
        script = tmp_path / "t.sh"
        script.write_text(f"set -euo pipefail\n{body}\ncuda_setup\nprintf '%s\\n' \"${{CUDA_ARGS[@]}}\"\n",
                          encoding="utf-8")
        env = {"PATH": f"{bin_dir}:/usr/bin:/bin", "HNX_CUDA_ARCH": arch, "HOME": str(tmp_path)}
        return subprocess.run(["bash", str(script)], capture_output=True, text=True, env=env)

    def test_a_newer_cuda_that_dropped_the_gpu_falls_back_to_an_older_one(self, tmp_path):
        out = self._run(tmp_path, {"14.0": ["75", "80"], "12.9": ["61", "75", "80"]},
                        {"g++": False, "g++-14": True})
        assert out.returncode == 0, out.stderr
        assert "can no longer build for sm_61" in out.stdout
        assert f"-DCMAKE_CUDA_COMPILER={tmp_path}/cuda-12.9/bin/nvcc" in out.stdout
        assert f"-DCMAKE_CUDA_HOST_COMPILER={tmp_path}/bin/g++-14" in out.stdout
        assert "-DCMAKE_CUDA_ARCHITECTURES=61" in out.stdout
        assert "-DCMAKE_CUDA_FLAGS=-Wno-deprecated-gpu-targets" in out.stdout
        # Linked and loaded from the older toolkit's own folder, without the
        # system NCCL that was built for the newer one.
        assert f"-DCUDAToolkit_ROOT={tmp_path}/cuda-12.9" in out.stdout
        assert f"-DCMAKE_EXE_LINKER_FLAGS=-Wl,-rpath,{tmp_path}/cuda-12.9/" in out.stdout
        assert "-DGGML_CUDA_NCCL=OFF" in out.stdout

    def test_the_default_toolkit_keeps_nccl(self, tmp_path):
        out = self._run(tmp_path, {"12.9": ["61", "75"]}, {"g++": True})
        assert out.returncode == 0, out.stderr
        assert "-DGGML_CUDA_NCCL=OFF" not in out.stdout

    def test_no_toolkit_for_the_gpu_says_what_to_install(self, tmp_path):
        out = self._run(tmp_path, {"14.0": ["75"]}, {"g++": True})
        assert out.returncode == 1 and "older CUDA" in out.stderr
