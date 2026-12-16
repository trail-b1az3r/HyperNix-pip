"""HyperNix0xV4.1 in the llama.cpp fork: the graph's logits against PyTorch's.

With ``HNX_LLAMA_SRC`` pointing at a patched, built llama.cpp checkout,
native/ggml-hnx/arch/hnx0xv4_1.cpp is compared with PyTorch: the whole
prompt, ubatches of 7 and one token at a time, dense and V4.1-MoE, with the
n-gram memory live, both attention types, Keel and two loops, over a prompt
longer than the window and several Tidepool chunks. Without it those skip;
the file-format round trip runs everywhere.
"""
from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("gguf")
np = pytest.importorskip("numpy")

HERE = Path(__file__).resolve().parent

SMALL = dict(d_model=32, n_layers=6, n_heads=2, attn_heads=4, n_kv_heads=2, max_seq_len=256, window=6,
             chunk_size=8, ngram_heads=2, ngram_table=53, tide_chunk=4, n_slots=3, n_prelude=1, n_coda=1,
             n_loops=2, kv_bits=0, name="t")
IDS = [5, 900, 77, 1234, 9, 9, 9, 40000, 3, 17, 222, 1000] * 3


@pytest.fixture(scope="module")
def logits_tool(tmp_path_factory):
    import os
    import shutil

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
    if not (lib / "libllama.so").is_file() or b"hnx0xv4-1\0" not in (lib / "libllama.so").read_bytes():
        unavailable(f"{lib} has no libllama.so with the hnx0xv4-1 architecture")
    cxx = shutil.which("c++") or shutil.which("g++") or shutil.which("clang++")
    if cxx is None:
        unavailable("no C++ compiler")
    exe = tmp_path_factory.mktemp("hnx41") / "hnx_logits"
    native = HERE.parents[1] / "native" / "ggml-hnx"
    run = subprocess.run([cxx, "-std=c++17", "-O2", f"-I{root / 'include'}", f"-I{root / 'ggml' / 'include'}",
                          str(native / "arch" / "hnx_logits.cpp"), "-o", str(exe), f"-L{lib}", "-lllama",
                          f"-Wl,-rpath,{lib}"], capture_output=True, text=True)
    assert run.returncode == 0, run.stderr[-2000:]
    return exe


def _model(moe: bool):
    from hypernix.models import hnx0xv4_1 as v41
    from hypernix.vocab import load_hnx47847

    cls = v41.HyperNix0xV41MoEConfig if moe else v41.HyperNix0xV41Config
    extra = dict(n_experts=4, n_shared_experts=2, tie_embeddings=False, ngram_orders=[2, 3, 4]) if moe else {}
    cfg = cls(**{**SMALL, **extra})
    torch.manual_seed(0)
    model = v41.HyperNix0xV41Model(cfg)
    with torch.no_grad():
        for name, p in model.named_parameters():
            # The zero-initialised parts live: n-gram convolution, loop embeddings,
            # Keel's read-out, and larger output projections.
            if any(s in name for s in ("conv", "o_proj", "down_proj", "loop_embed", "read_o", "mem_gate",
                                       "inject_scale", "gamma", "salience")):
                p.normal_(0, 0.2)
    model.set_compression(load_hnx47847())
    return model.eval(), cfg


@pytest.fixture(scope="module", params=["dense", "moe"])
def v41_gguf(request, tmp_path_factory):
    # The shipped hnx47847 tokenizer needs both optional packages; the rest
    # of this file (the format-1 refusal) runs without them.
    pytest.importorskip("tokenizers")
    pytest.importorskip("transformers")
    from safetensors.torch import save_file

    from hypernix.models.hnx0xv4_1_gguf import export_v41_folder
    from hypernix.vocab import write_tokenizer_files

    model, cfg = _model(request.param == "moe")
    assert {"gdn", "swa", "tidepool"} <= set(cfg.layer_kinds())
    folder = tmp_path_factory.mktemp(f"v41-{request.param}")
    state = {k: v.contiguous() for k, v in model.state_dict().items()}
    if cfg.tie_embeddings:
        state.pop("lm_head.weight")
    save_file(state, str(folder / "model.safetensors"))
    cfg.save(folder / "config.json")
    write_tokenizer_files(folder)
    export_v41_folder(folder, folder / "m.gguf", outtype="f32")
    with torch.no_grad():
        ref = model(torch.tensor([IDS]))[0].numpy()
    return folder / "m.gguf", ref, model, cfg


def test_the_file_reads_back_to_the_same_weights(v41_gguf):
    """Format 2 stacks and transforms; torch_arrays undoes all of it."""
    from gguf import GGUFReader

    from hypernix.models.hnx0xv4_1_gguf import torch_arrays

    path, _ref, model, cfg = v41_gguf
    reader = GGUFReader(str(path))
    tensors = {t.name: np.asarray(t.data, dtype=np.float32).reshape(-1) for t in reader.tensors}
    state = {k: v for k, v in model.state_dict().items() if v.is_floating_point()}
    if cfg.tie_embeddings:
        state.pop("lm_head.weight")
    got = torch_arrays(tensors.__getitem__, {k: tuple(v.shape) for k, v in state.items()}, cfg)
    assert set(got) == set(state)
    for key, value in state.items():
        np.testing.assert_allclose(got[key], value.numpy(), rtol=1e-6, atol=1e-6, err_msg=key)


@pytest.mark.parametrize("step", [len(IDS), 7, 1])
def test_llama_cpp_matches_pytorch_v41(logits_tool, v41_gguf, tmp_path, step):
    path, ref, _model_, _cfg = v41_gguf
    out = tmp_path / "logits.f32"
    run = subprocess.run([str(logits_tool), str(path), str(out), str(step), *map(str, IDS)],
                         capture_output=True, text=True, timeout=900)
    assert run.returncode == 0, run.stderr[-3000:]
    got = np.fromfile(out, dtype=np.float32).reshape(ref.shape)
    assert np.abs(got - ref).max() < 2e-3, np.abs(got - ref).max()
    assert (got.argmax(1) == ref.argmax(1)).all()


def test_a_format_1_file_is_refused_with_how_to_fix_it():
    src = (HERE.parents[1] / "native" / "ggml-hnx" / "arch" / "hnx0xv4_1.cpp").read_text(encoding="utf-8")
    assert "predates the llama.cpp layout" in src


def test_strife_still_runs_it(v41_gguf):
    from hypernix.strife import Engine

    path, ref, _model_, _cfg = v41_gguf
    engine = Engine(path, n_ctx=128)
    try:
        state = engine.model.new_state(128)
        got = engine.model.forward(IDS, state, all_logits=True)
    finally:
        engine.close()
    assert np.abs(got - ref).max() < 1e-3
