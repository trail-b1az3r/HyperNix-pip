"""HyperNix0xV3, V3-2 and V3-3 in the llama.cpp fork: GGUF, patcher and logits.

The graph itself (native/ggml-hnx/arch/hnx0xv3.cpp) can only be checked
against a real llama.cpp. Point ``HNX_LLAMA_SRC`` at a checkout that
``native/ggml-hnx/build.sh`` (or the patcher plus a cmake build of the
``llama`` target) has built, and the last tests compile a small program
against its libllama and compare its logits with PyTorch's: the whole prompt
at once, in ubatches of 7, and one token at a time. Without it they skip.
"""
from __future__ import annotations

import importlib.util
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
gguf = pytest.importorskip("gguf")
np = pytest.importorskip("numpy")

from hypernix.models.brewer_gguf import GGUFExportError  # noqa: E402
from hypernix.models.hnx0xv3 import HyperNix0xV3Config, HyperNix0xV3Model  # noqa: E402
from hypernix.models.hnx0xv3_2 import HyperNix0xV32Config, HyperNix0xV32Model  # noqa: E402
from hypernix.models.hnx0xv3_3 import HyperNix0xV33Config  # noqa: E402
from hypernix.models.hnx0xv3_gguf import export_v3_gguf, tensor_names  # noqa: E402
from hypernix.quant import runtime_bridge  # noqa: E402

NATIVE = Path(__file__).resolve().parents[2] / "native" / "ggml-hnx"
TOOLS = NATIVE / "tools"
CHARS = [chr(33 + i) for i in range(64)]
BASE = dict(vocab_size=64, d_model=32, n_heads=4, n_kv_heads=2, max_seq_len=96, window=16,
            chunk=8, n_slots=4, slot_dim=16, name="t")


def _v3():
    torch.manual_seed(0)
    cfg = HyperNix0xV3Config(n_layers=2, **BASE)
    return cfg, HyperNix0xV3Model(cfg).eval()


def _v32(**over):
    torch.manual_seed(0)
    cfg = HyperNix0xV32Config(**{**BASE, "n_prelude": 1, "n_core": 2, "n_loops": 2, "n_coda": 1, **over})
    model = HyperNix0xV32Model(cfg).eval()
    with torch.no_grad():                    # make the gates and the tool layer matter
        if model.tool_gate is not None:
            model.tool_gate.bias.fill_(0.5)
        model.core[1].skip.bias.fill_(-1.0)
        model.inject_scale.normal_(0, 0.5)
        model.loop_embed.weight.normal_(0, 0.1)
    return cfg, model


def _v33(**over):
    torch.manual_seed(0)
    cfg = HyperNix0xV33Config(**{**BASE, "n_prelude": 1, "n_core": 2, "n_loops": 2, "n_coda": 1, **over})
    model = HyperNix0xV32Model(cfg).eval()
    return cfg, model


def _randomise(model):
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "gamma" in name or "salience" in name:
                p.normal_(0, 0.5)
            if name.endswith(("gate1", "gate2")):
                p.normal_(0.5, 0.2)


# -- the file ---------------------------------------------------------------------------------


@pytest.mark.parametrize("make", [_v3, _v32, _v33, lambda: _v32(tool_layer=False)])
def test_every_weight_has_a_gguf_name(make):
    cfg, model = make()
    names = tensor_names(cfg)
    state = model.state_dict()
    assert set(state) <= set(names) | {"lm_head.weight"}
    assert len(set(names.values())) == len(names)       # no two weights share a name


def test_the_gguf_carries_the_architecture(tmp_path):
    cfg, model = _v32(loop_exit_threshold=0.3)
    out = tmp_path / "m.gguf"
    report = export_v3_gguf(model.state_dict(), cfg, out, char_vocab=CHARS, outtype="f32")
    reader = gguf.GGUFReader(str(out))
    arch = bytes(reader.fields["general.architecture"].parts[-1]).decode()
    assert arch == "hnx0xv3-2"
    for key in ("tidepool.window", "tidepool.chunk", "keel.slots", "keel.slot_dim", "loop.prelude",
                "loop.core", "loop.count", "loop.coda", "loop.max", "loop.exit_threshold",
                "skip.threshold", "tool.layer", "tool.threshold"):
        assert f"hnx0xv3-2.{key}" in reader.fields, key
    names = {t.name for t in reader.tensors}
    assert {"loop_embd", "tool_gate.weight", "blk.0.skip_gate.weight", "blk.4.tp_salience"} <= names
    assert "output.weight" not in names                 # tied
    assert report.n_tensors == len(names)
    # A vocabulary of single characters has no merges; llama.cpp needs the key anyway.
    assert "tokenizer.ggml.merges" in reader.fields


def test_v33_gguf_keeps_cache_metadata_and_uses_v32_tensor_layout(tmp_path):
    cfg, model = _v33(kv_bits=2.5, kv_key_quant="mse", kv_recent=24, kv_qat=0.1, kv_seed=7)
    out = tmp_path / "v33.gguf"
    export_v3_gguf(model.state_dict(), cfg, out, char_vocab=CHARS, outtype="f32")
    reader = gguf.GGUFReader(str(out))
    assert bytes(reader.fields["general.architecture"].parts[-1]).decode() == "hnx0xv3-3"
    for key in ("hnx0xv3-3.loop.core", "hnx0xv3-3.kv.bits", "hnx0xv3-3.kv.key_quant",
                "hnx0xv3-3.kv.recent", "hnx0xv3-3.kv.qat", "hnx0xv3-3.kv.seed"):
        assert key in reader.fields
    assert {"loop_embd", "tool_gate.weight", "blk.0.tp_salience"} <= {t.name for t in reader.tensors}


@pytest.mark.parametrize("over, message", [({"n_experts": 4, "experts_active": 2}, "experts"),
                                           ({"max_summaries": 2}, "max_summaries")])
def test_what_the_fork_cannot_run_is_refused(tmp_path, over, message):
    torch.manual_seed(0)
    cfg = HyperNix0xV3Config(n_layers=1, **dict(BASE, **over))
    with pytest.raises(GGUFExportError, match=message):
        export_v3_gguf(HyperNix0xV3Model(cfg).state_dict(), cfg, tmp_path / "x.gguf", char_vocab=CHARS)


def test_brewer_exports_v3_gguf(tmp_path):
    from hypernix.training import brewer

    b = brewer.Brewer(HyperNix0xV32Config(**dict(BASE, n_prelude=1, n_core=1, n_coda=1)),
                      save_dir=tmp_path / "m")
    b.build()
    with pytest.raises(GGUFExportError, match="No tokenizer"):
        b.export(tmp_path / "x.gguf", fmt="gguf")
    b.char_vocab = CHARS
    out = b.export(tmp_path / "x.gguf", fmt="gguf", outtype="f32")
    assert out.is_file() and gguf.GGUFReader(str(out)).fields["hnx0xv3-2.loop.core"]


def test_a_build_reports_its_architectures(tmp_path):
    lib = tmp_path / "libllama.so"
    lib.write_bytes(b"\0junk\0hnx0xv3\0more\0hnx0xv3-2\0also\0hnx0xv3-3\0")
    assert runtime_bridge._registered_archs(lib) == frozenset({"hnx0xv3", "hnx0xv3-2", "hnx0xv3-3"})
    lib.write_bytes(b"\0llama\0")
    assert runtime_bridge._registered_archs(lib) == frozenset()
    assert runtime_bridge._registered_archs(None) == frozenset()


# -- the patcher ------------------------------------------------------------------------------


def _patcher():
    sys.path.insert(0, str(TOOLS))
    try:
        import patch_llamacpp

        return patch_llamacpp
    finally:
        sys.path.pop(0)


def _fake_tree(root: Path) -> Path:
    spec = importlib.util.spec_from_file_location(
        "_hnx_types_tests", Path(__file__).with_name("test_ggml_hnx.py"))
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module._fake_llamacpp(root)
    src = root / "src"
    (src / "models").mkdir(parents=True)
    (src / "llama-arch.h").write_text(
        "enum llm_arch {\n    LLM_ARCH_LLAMA,\n    LLM_ARCH_UNKNOWN,\n};\n\n"
        "enum llm_tensor {\n    LLM_TENSOR_TOKEN_EMBD,\n};\n", encoding="utf-8")
    (src / "llama-arch.cpp").write_text(
        "static const std::map<llm_arch, const char *> LLM_ARCH_NAMES = {\n"
        '    { LLM_ARCH_LLAMA,            "llama"            },\n'
        '    { LLM_ARCH_UNKNOWN,          "(unknown)"        },\n};\n'
        "static const std::map<llm_tensor, const char *> LLM_TENSOR_NAMES = {\n};\n"
        "static const std::map<llm_tensor, llm_tensor_info> LLM_TENSOR_INFOS = {\n};\n"
        "bool llm_arch_is_recurrent(const llm_arch & arch) {\n    switch (arch) {\n"
        "        default: return false;\n    }\n}\n"
        "bool llm_arch_is_hybrid(const llm_arch & arch) {\n    switch (arch) {\n"
        "        default: return false;\n    }\n}\n", encoding="utf-8")
    (src / "llama-model.cpp").write_text(
        '#include "llama-model.h"\n\nstatic llama_model * make(llm_arch arch) {\n'
        "    switch (arch) {\n        case LLM_ARCH_MAMBA:\n            return new llama_model_mamba(params);\n"
        "    }\n}\n\nllama_memory_i * llama_model::create_memory(const llama_memory_params & params, "
        "const llama_cparams & cparams) const {\n    llama_memory_i * res;\n\n    switch (arch) {\n"
        "        // Models that need specific instantiation should be handled in the\n"
        "        // switch statement\n"
        "        case LLM_ARCH_BERT:\n            {\n                res = nullptr;\n            } break;\n"
        "    }\n}\n\nllama_rope_type rope(llm_arch arch) {\n    switch (arch) {\n"
        "        // all model arches should be listed explicitly here\n        case LLM_ARCH_UNKNOWN:\n"
        "            abort();\n    }\n}\n", encoding="utf-8")
    (src / "llama-context.cpp").write_text(
        '#include "llama-context.h"\n\nuint32_t nodes() {\n    if (x) {\n        res = 1;\n'
        "    } else {\n        res = std::max<uint32_t>(1024u, 8u*model.n_tensors());\n    }\n}\n",
        encoding="utf-8")
    return root


def test_no_marker_is_part_of_another():
    """Each edit is found by its marker; one inside another made the patcher
    think the node budget was already in place, and a real build failed."""
    patcher = _patcher()
    edits = (*patcher.EDITS, *patcher.ARCH_EDITS)
    assert len({e.marker for e in edits}) == len(edits)
    for one in edits:
        for other in edits:
            same_file = set(one.candidates) & set(other.candidates)
            assert one is other or not same_file or one.marker not in other.marker, (one.marker, other.marker)


def test_the_architectures_are_registered_and_revert_cleanly(tmp_path):
    patcher = _patcher()
    root = _fake_tree(tmp_path / "llama.cpp")
    originals = {p: p.read_text(encoding="utf-8") for p in (root / "src").glob("*.*")}
    assert patcher.main([str(root)]) == 0
    arch_h = (root / "src" / "llama-arch.h").read_text(encoding="utf-8")
    assert arch_h.index("LLM_ARCH_HNX0XV3_2") < arch_h.index("LLM_ARCH_HNX0XV3_3") < arch_h.index("LLM_ARCH_UNKNOWN")
    assert "LLM_TENSOR_HNX_KEEL_GATE," in arch_h
    arch_cpp = (root / "src" / "llama-arch.cpp").read_text(encoding="utf-8")
    assert '"hnx0xv3-2"' in arch_cpp and '"hnx0xv3-3"' in arch_cpp and '"blk.%d.keel_read_q"' in arch_cpp
    assert "LLM_ARCH_HNX0XV3_3) { return true; }" in arch_cpp
    model = (root / "src" / "llama-model.cpp").read_text(encoding="utf-8")
    assert model.index("return llama_hnx_new_model(params);") < model.index("case LLM_ARCH_MAMBA:")
    assert "LLAMA_ROPE_TYPE_NONE" in model
    context = (root / "src" / "llama-context.cpp").read_text(encoding="utf-8")
    assert "res = std::max(res, llama_hnx_graph_max_nodes(model, cparams.n_ctx, cparams.n_seq_max));" in context
    assert (root / "src" / "models" / "hnx0xv3.cpp").is_file()
    assert (root / "src" / "models" / "hnx0xv2.cpp").is_file()
    # Idempotent.
    once = {p: p.read_text(encoding="utf-8") for p in originals}
    assert patcher.main([str(root)]) == 0
    assert {p: p.read_text(encoding="utf-8") for p in originals} == once
    # And --revert puts every file back exactly.
    assert patcher.main([str(root), "--revert"]) == 0
    assert {p: p.read_text(encoding="utf-8") for p in originals} == originals
    assert not (root / "src" / "models" / "hnx0xv3.cpp").exists()
    assert not (root / "src" / "models" / "hnx0xv2.cpp").exists()


def test_a_ggml_only_tree_gets_the_types_only(tmp_path):
    patcher = _patcher()
    spec = importlib.util.spec_from_file_location(
        "_hnx_types_tests2", Path(__file__).with_name("test_ggml_hnx.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    root = module._fake_llamacpp(tmp_path / "ggml-only")
    assert patcher.main([str(root)]) == 0
    assert not (root / "src" / "models").exists()


# -- the logits, against a real build -------------------------------------------------------


def _llama_src() -> Path | None:
    raw = os.environ.get("HNX_LLAMA_SRC")
    if not raw:
        return None
    root = Path(raw).expanduser()
    return root if (root / "include" / "llama.h").is_file() else None


def _unavailable(reason: str):
    # CI builds the fork and sets HNX_LLAMA_REQUIRE: there, missing is a failure.
    if os.environ.get("HNX_LLAMA_REQUIRE"):
        pytest.fail(reason)
    pytest.skip(reason)


@pytest.fixture(scope="module")
def logits_tool(tmp_path_factory):
    root = _llama_src()
    if root is None:
        _unavailable("set HNX_LLAMA_SRC to a patched, built llama.cpp checkout")
    assert root is not None
    lib = root / "build" / "bin"
    if not (lib / "libllama.so").is_file() or b"hnx0xv2\0" not in (lib / "libllama.so").read_bytes():
        _unavailable(f"{lib} has no libllama.so with the hnx0xv3 architectures")
    cxx = shutil.which("c++") or shutil.which("g++") or shutil.which("clang++")
    if cxx is None:
        _unavailable("no C++ compiler")
    exe = tmp_path_factory.mktemp("hnx") / "hnx_logits"
    run = subprocess.run([cxx, "-std=c++17", "-O2", f"-I{root / 'include'}", f"-I{root / 'ggml' / 'include'}",
                          str(NATIVE / "arch" / "hnx_logits.cpp"), "-o", str(exe), f"-L{lib}", "-lllama",
                          f"-Wl,-rpath,{lib}"], capture_output=True, text=True)
    assert run.returncode == 0, run.stderr[-2000:]
    return exe


@pytest.mark.parametrize("make", [_v3, _v32, lambda: _v32(skip_threshold=0.5, loop_exit_threshold=0.3, n_loops=3)],
                         ids=["v3", "v3-2", "v3-2-thresholds"])
@pytest.mark.parametrize("step", [60, 7, 1])
def test_llama_cpp_matches_pytorch(logits_tool, tmp_path, make, step):
    cfg, model = make()
    _randomise(model)
    path = tmp_path / "m.gguf"
    export_v3_gguf(model.state_dict(), cfg, path, char_vocab=CHARS, outtype="f32")
    ids = torch.randint(0, 64, (1, 60), generator=torch.Generator().manual_seed(1))
    with torch.no_grad():
        ref = model(ids)[0].numpy()
    out = tmp_path / "logits.f32"
    run = subprocess.run([str(logits_tool), str(path), str(out), str(step), *map(str, ids[0].tolist())],
                         capture_output=True, text=True, timeout=600)
    assert run.returncode == 0, run.stderr[-3000:]
    got = np.fromfile(out, dtype=np.float32).reshape(ref.shape)
    assert np.abs(got - ref).max() < 1e-4
    assert (got.argmax(1) == ref.argmax(1)).all()


# -- HyperNix0xV2 as its own architecture ----------------------------------------------------


def _v2(window: int = 8, sliding: bool = True):
    from hypernix.training.brewer import BrewerConfig, BrewerModel

    torch.manual_seed(0)
    cfg = BrewerConfig(vocab_size=64, n_layers=3, n_heads=4, n_kv_heads=2, d_model=32, d_ff=64,
                       max_seq_len=96, use_sliding_window=sliding, sliding_window_size=window,
                       name="v2")
    return cfg, BrewerModel(cfg).eval()


def test_v2_native_gguf_keeps_the_window_and_the_rotation(tmp_path):
    from hypernix.models.brewer_gguf import export_gguf

    cfg, model = _v2()
    out = tmp_path / "v2.gguf"
    report = export_gguf(None, out, state_dict=model.state_dict(), config=cfg, char_vocab=CHARS,
                         outtype="f32", arch="hnx0xv2")
    reader = gguf.GGUFReader(str(out))
    assert bytes(reader.fields["general.architecture"].parts[-1]).decode() == "hnx0xv2"
    assert int(reader.fields["hnx0xv2.attention.sliding_window"].parts[-1][0]) == 8
    assert report.context_length == 96                  # not capped at the window
    q = next(t for t in reader.tensors if t.name == "blk.0.attn_q.weight")
    # Stored as Brewer holds it: the halves rotation needs no permutation.
    assert np.allclose(np.asarray(q.data).reshape(32, 32), model.blocks[0].attn.q_proj.weight.detach().numpy())
    with pytest.raises(GGUFExportError):
        export_gguf(None, tmp_path / "x.gguf", state_dict=model.state_dict(), config=cfg,
                    char_vocab=CHARS, arch="mistral")


def test_archs_only_leaves_ggml_alone(tmp_path):
    patcher = _patcher()
    root = _fake_tree(tmp_path / "llama.cpp")
    ggml = {p: p.read_text(encoding="utf-8") for p in (root / "ggml").rglob("*") if p.is_file()}
    try:
        assert patcher.main([str(root), "--archs-only"]) == 0
    finally:
        patcher.ARCHS_ONLY = False
    assert {p: p.read_text(encoding="utf-8") for p in ggml} == ggml
    assert not (root / "ggml" / "src" / "ggml-hnx.c").exists()
    arch_cpp = (root / "src" / "llama-arch.cpp").read_text(encoding="utf-8")
    assert '"hnx0xv2"' in arch_cpp and '"hnx0xv3-2"' in arch_cpp
    assert (root / "src" / "models" / "hnx0xv2.cpp").is_file()
    model = (root / "src" / "llama-model.cpp").read_text(encoding="utf-8")
    assert "return llama_hnx0xv2_new_model(params);" in model
    assert "LLAMA_ROPE_TYPE_NEOX" in model


@pytest.mark.parametrize("window, sliding", [(8, True), (8, False)], ids=["window", "no-window"])
@pytest.mark.parametrize("step", [40, 7, 1])
def test_llama_cpp_matches_pytorch_v2(logits_tool, tmp_path, window, sliding, step):
    from hypernix.models.brewer_gguf import export_gguf

    cfg, model = _v2(window, sliding)
    path = tmp_path / "v2.gguf"
    export_gguf(None, path, state_dict=model.state_dict(), config=cfg, char_vocab=CHARS,
                outtype="f32", arch="hnx0xv2")
    ids = torch.randint(0, 64, (1, 40), generator=torch.Generator().manual_seed(2))
    with torch.no_grad():
        ref = model(ids)[0].numpy()
    out = tmp_path / "logits.f32"
    run = subprocess.run([str(logits_tool), str(path), str(out), str(step), *map(str, ids[0].tolist())],
                         capture_output=True, text=True, timeout=600)
    assert run.returncode == 0, run.stderr[-3000:]
    got = np.fromfile(out, dtype=np.float32).reshape(ref.shape)
    assert np.abs(got - ref).max() < 1e-4
    assert (got.argmax(1) == ref.argmax(1)).all()
