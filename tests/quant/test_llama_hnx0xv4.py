"""HyperNix0xV4 in the llama.cpp fork: the patcher, and the graph's logits.

* A tree patched by an older patcher (before hnx0xv3-3 and hnx0xv4 existed)
  is brought up to date in place -- the marker alone is no longer taken to
  mean "done", which is how a checkout ended up with the current hnx0xv3.cpp
  and an enum without ``LLM_ARCH_HNX0XV3_3``, and failed to build. Revert
  takes the older blocks out too.
* With ``HNX_LLAMA_SRC`` pointing at a patched, built checkout, the graph in
  native/ggml-hnx/arch/hnx0xv4.cpp is compared with PyTorch: the whole prompt,
  ubatches of 7 and one token at a time, dense and V4-MoE, with the n-gram
  memory live. Without it those skip.
"""
from __future__ import annotations

import importlib.util
import os
import shutil
import subprocess
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("gguf")
np = pytest.importorskip("numpy")

HERE = Path(__file__).resolve().parent
NATIVE = HERE.parents[1] / "native" / "ggml-hnx"


def _v3_tests():
    spec = importlib.util.spec_from_file_location("_hnx_v3_tests", HERE / "test_llama_hnx0xv3.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


#: What the patcher inserted before hnx0xv3-3 and hnx0xv4: the same markers, shorter blocks.
OLD_ENUM = ("    LLM_ARCH_HNX0XV3,   // GGML_HNX_ARCH_ENUM\n    LLM_ARCH_HNX0XV3_2,\n")
OLD_ROPE = ("        case LLM_ARCH_HNX0XV3:   // GGML_HNX_ARCH_ROPE\n        case LLM_ARCH_HNX0XV3_2:\n"
            "            return LLAMA_ROPE_TYPE_NONE;   // the graph applies its own (NeoX) rotation\n")


def test_an_older_patch_is_brought_up_to_date(tmp_path):
    v3 = _v3_tests()
    patcher = v3._patcher()
    root = v3._fake_tree(tmp_path / "llama.cpp")
    header = root / "src" / "llama-arch.h"
    model = root / "src" / "llama-model.cpp"
    header.write_text(header.read_text().replace("    LLM_ARCH_UNKNOWN,", OLD_ENUM + "    LLM_ARCH_UNKNOWN,"))
    model.write_text(model.read_text().replace("        // all model arches should be listed explicitly here",
                                               OLD_ROPE + "        // all model arches should be listed explicitly here"))
    assert patcher.main([str(root)]) == 0
    text = header.read_text()
    assert text.count("GGML_HNX_ARCH_ENUM") == 1
    for arch in ("LLM_ARCH_HNX0XV3,", "LLM_ARCH_HNX0XV3_2,", "LLM_ARCH_HNX0XV3_3,", "LLM_ARCH_HNX0XV2,",
                 "LLM_ARCH_HNX0XV4,"):
        assert text.count(arch) == 1, arch
    assert text.index("LLM_ARCH_HNX0XV4,") < text.index("LLM_ARCH_UNKNOWN,")
    rope = model.read_text()
    assert rope.count("case LLM_ARCH_HNX0XV3_2:") == 2          # the factory and the rope switch, once each
    assert "return LLAMA_ROPE_TYPE_NORM;   // V4 rotates adjacent pairs" in rope
    assert "if (arch == LLM_ARCH_HNX0XV4) {   // GGML_HNX_ARCH_MEMORY" in rope
    assert "if (arch == LLM_ARCH_HNX0XV4) { return true; }" in (root / "src" / "llama-arch.cpp").read_text()
    assert (root / "src" / "models" / "hnx0xv4.cpp").is_file()
    # Patching again changes nothing.
    before = {p: p.read_text() for p in (root / "src").glob("*.*")}
    assert patcher.main([str(root)]) == 0
    assert {p: p.read_text() for p in before} == before


def test_revert_takes_an_older_block_out(tmp_path):
    v3 = _v3_tests()
    patcher = v3._patcher()
    root = v3._fake_tree(tmp_path / "llama.cpp")
    header = root / "src" / "llama-arch.h"
    pristine = header.read_text()
    header.write_text(pristine.replace("    LLM_ARCH_UNKNOWN,", OLD_ENUM + "    LLM_ARCH_UNKNOWN,"))
    assert patcher.main([str(root), "--revert"]) == 0
    assert header.read_text() == pristine


#: The memory hook as a case in create_memory's switch, before upstream removed the switch.
OLD_MEMORY = ("        case LLM_ARCH_HNX0XV4:   // GGML_HNX_ARCH_MEMORY\n"
              "            res = llama_hnx0xv4_create_memory(*this, params, cparams);\n"
              "            break;\n")
CREATE_MEMORY = ("llama_memory_i * llama_model::create_memory(const llama_memory_params & params, "
                 "const llama_cparams & cparams) const {\n")
HOOK = "    if (arch == LLM_ARCH_HNX0XV4) {   // GGML_HNX_ARCH_MEMORY\n"


def test_the_memory_case_moves_to_the_top_of_create_memory(tmp_path):
    """A tree patched with the switch case gets the early return instead, and the case is gone."""
    v3 = _v3_tests()
    patcher = v3._patcher()
    root = v3._fake_tree(tmp_path / "llama.cpp")
    model = root / "src" / "llama-model.cpp"
    model.write_text(model.read_text().replace("        case LLM_ARCH_BERT:", OLD_MEMORY + "        case LLM_ARCH_BERT:"))
    assert patcher.main([str(root)]) == 0
    text = model.read_text()
    assert text.count("GGML_HNX_ARCH_MEMORY") == 1
    assert "case LLM_ARCH_HNX0XV4:   // GGML_HNX_ARCH_MEMORY" not in text
    assert text.index(CREATE_MEMORY) + len(CREATE_MEMORY) == text.index(HOOK)
    before = model.read_text()
    assert patcher.main([str(root)]) == 0
    assert model.read_text() == before


def test_create_memory_without_the_switch(tmp_path):
    """llama.cpp #35070 removed the per-architecture switch; the hook needs only the function."""
    v3 = _v3_tests()
    patcher = v3._patcher()
    root = v3._fake_tree(tmp_path / "llama.cpp")
    model = root / "src" / "llama-model.cpp"
    text = model.read_text()
    start = text.index(CREATE_MEMORY)
    end = text.index("\n}\n", start) + 3
    model.write_text(text[:start] + CREATE_MEMORY + "    return create_memory_attn(params, cparams, {});\n}\n"
                     + text[end:])
    pristine = model.read_text()
    assert patcher.main([str(root), "--check"]) == 0
    assert patcher.main([str(root)]) == 0
    assert HOOK in model.read_text()
    assert patcher.main([str(root), "--revert"]) == 0
    assert model.read_text() == pristine


UNITY_CMAKE = ("set_target_properties(llama PROPERTIES\n    UNITY_BUILD ON\n    UNITY_BUILD_BATCH_SIZE 16\n)\n"
               "# exclude non-model sources from unity build\n"
               "set_source_files_properties(${LLAMA_CORE_SOURCES} ../include/llama.h unicode.h\n"
               "    PROPERTIES SKIP_UNITY_BUILD_INCLUSION ON)\n")


def test_the_hnx_model_files_stay_out_of_the_unity_batches(tmp_path):
    """Four extra files in src/models shift upstream's unity batches; one upstream file relied on its
    batch for an include, so the HyperNix files are kept out of the batches instead."""
    v3 = _v3_tests()
    patcher = v3._patcher()
    root = v3._fake_tree(tmp_path / "llama.cpp")
    cmake = root / "src" / "CMakeLists.txt"
    cmake.write_text(UNITY_CMAKE)
    assert patcher.main([str(root)]) == 0
    text = cmake.read_text()
    assert text.count("GGML_HNX_ARCH_UNITY") == 1
    assert "models/hnx0xv4_1.cpp" in text and text.index("GGML_HNX_ARCH_UNITY") < text.index("# exclude non-model")
    assert patcher.main([str(root)]) == 0
    assert cmake.read_text() == text
    assert patcher.main([str(root), "--revert"]) == 0
    assert cmake.read_text() == UNITY_CMAKE


def test_a_tree_with_no_unity_build_skips_that_edit(tmp_path):
    v3 = _v3_tests()
    patcher = v3._patcher()
    root = v3._fake_tree(tmp_path / "llama.cpp")
    (root / "src" / "CMakeLists.txt").write_text("add_library(llama ${LLAMA_SOURCES})\n")
    assert patcher.main([str(root), "--check"]) == 0
    assert patcher.main([str(root)]) == 0
    assert "GGML_HNX_ARCH_UNITY" not in (root / "src" / "CMakeLists.txt").read_text()


# -- the logits, against a real build -------------------------------------------------------

SMALL = dict(d_model=32, n_layers=4, n_heads=2, attn_heads=4, n_kv_heads=2, max_seq_len=256, window=6,
             chunk_size=8, ngram_heads=2, ngram_table=53, name="t")
IDS = [5, 900, 77, 1234, 9, 9, 9, 40000, 3, 17, 222, 1000] * 3


@pytest.fixture(scope="module")
def logits_tool(tmp_path_factory):
    raw = os.environ.get("HNX_LLAMA_SRC")
    root = Path(raw).expanduser() if raw else None

    def unavailable(reason: str):
        if os.environ.get("HNX_LLAMA_REQUIRE"):
            pytest.fail(reason)
        pytest.skip(reason)

    if root is None or not (root / "include" / "llama.h").is_file():
        unavailable("set HNX_LLAMA_SRC to a patched, built llama.cpp checkout")
    assert root is not None
    lib = root / "build" / "bin"
    if not (lib / "libllama.so").is_file() or b"hnx0xv4\0" not in (lib / "libllama.so").read_bytes():
        unavailable(f"{lib} has no libllama.so with the hnx0xv4 architecture")
    cxx = shutil.which("c++") or shutil.which("g++") or shutil.which("clang++")
    if cxx is None:
        unavailable("no C++ compiler")
    exe = tmp_path_factory.mktemp("hnx4") / "hnx_logits"
    run = subprocess.run([cxx, "-std=c++17", "-O2", f"-I{root / 'include'}", f"-I{root / 'ggml' / 'include'}",
                          str(NATIVE / "arch" / "hnx_logits.cpp"), "-o", str(exe), f"-L{lib}", "-lllama",
                          f"-Wl,-rpath,{lib}"], capture_output=True, text=True)
    assert run.returncode == 0, run.stderr[-2000:]
    return exe


@pytest.fixture(scope="module", params=["dense", "moe"])
def v4_gguf(request, tmp_path_factory):
    from safetensors.torch import save_file

    from hypernix.models import hnx0xv4 as v4
    from hypernix.models.hnx0xv4_gguf import export_v4_folder
    from hypernix.vocab import load_hnx47847, write_tokenizer_files

    moe = request.param == "moe"
    cls = v4.HyperNix0xV4MoEConfig if moe else v4.HyperNix0xV4Config
    extra = dict(n_experts=4, n_shared_experts=2, tie_embeddings=False, ngram_orders=[2, 3, 4]) if moe else {}
    cfg = cls(**{**SMALL, **extra})
    torch.manual_seed(0)
    model = v4.HyperNix0xV4Model(cfg)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "conv" in name or "o_proj" in name or "down_proj" in name:
                p.normal_(0, 0.2)
    model.set_compression(load_hnx47847())
    model.eval()
    folder = tmp_path_factory.mktemp(f"v4-{request.param}")
    state = {k: v.contiguous() for k, v in model.state_dict().items()}
    if cfg.tie_embeddings:
        state.pop("lm_head.weight")
    save_file(state, str(folder / "model.safetensors"))
    cfg.save(folder / "config.json")
    write_tokenizer_files(folder)
    export_v4_folder(folder, folder / "m.gguf", outtype="f32")
    with torch.no_grad():
        ref = model(torch.tensor([IDS]))[0].numpy()
    return folder / "m.gguf", ref


@pytest.mark.parametrize("step", [len(IDS), 7, 1])
def test_llama_cpp_matches_pytorch_v4(logits_tool, v4_gguf, tmp_path, step):
    path, ref = v4_gguf
    out = tmp_path / "logits.f32"
    run = subprocess.run([str(logits_tool), str(path), str(out), str(step), *map(str, IDS)],
                         capture_output=True, text=True, timeout=600)
    assert run.returncode == 0, run.stderr[-3000:]
    got = np.fromfile(out, dtype=np.float32).reshape(ref.shape)
    # llama.cpp keeps the attention window's K/V in f16; everything else is f32.
    assert np.abs(got - ref).max() < 2e-3
    assert (got.argmax(1) == ref.argmax(1)).all()
