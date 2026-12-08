"""HyperNix0xV3 through ``convert_to_gguf``, ``quantize_gguf(backend="hnx")`` and the runtime verdict."""
from __future__ import annotations

import json

import pytest

torch = pytest.importorskip("torch")
gguf = pytest.importorskip("gguf")
st = pytest.importorskip("safetensors.torch")

from hypernix.models.hnx0xv3 import HyperNix0xV3Config, HyperNix0xV3Model  # noqa: E402
from hypernix.quant.convert import convert_to_gguf  # noqa: E402
from hypernix.quant.forktypes import which_runtime  # noqa: E402
from hypernix.quant.quantize import quantize_gguf  # noqa: E402


@pytest.fixture()
def v3_folder(tmp_path):
    torch.manual_seed(0)
    cfg = HyperNix0xV3Config(vocab_size=64, d_model=64, n_layers=2, n_heads=4, n_kv_heads=2,
                             max_seq_len=64, window=16, chunk=8, n_slots=4, slot_dim=16, name="t")
    model = HyperNix0xV3Model(cfg).eval()
    folder = tmp_path / "v3"
    folder.mkdir()
    state = {k: v.contiguous() for k, v in model.state_dict().items()
             if not (cfg.tie_embeddings and k == "lm_head.weight")}
    st.save_file(state, str(folder / "model.safetensors"))
    data = dict(cfg.__dict__)
    data["arch"] = "hypernix0x-v3"
    (folder / "config.json").write_text(json.dumps(data), encoding="utf-8")
    (folder / "char_vocab.json").write_text(
        json.dumps({"type": "char", "chars": [chr(33 + i) for i in range(64)]}), encoding="utf-8")
    return folder


def _arch(path):
    return bytes(gguf.GGUFReader(str(path)).fields["general.architecture"].parts[-1]).decode()


@pytest.mark.parametrize("dtype", ["fp16", "fp32"])
def test_convert_to_gguf_writes_hnx0xv3_for_a_v3_folder(v3_folder, tmp_path, dtype):
    out = convert_to_gguf(v3_folder, tmp_path / f"o.{dtype}.gguf", dtype=dtype)
    assert _arch(out) == "hnx0xv3"


def test_hnx_backend_writes_upstream_types_and_names_unknown_ones(v3_folder, tmp_path):
    f16 = convert_to_gguf(v3_folder, tmp_path / "o.f16.gguf", dtype="fp16")
    q8 = quantize_gguf(f16, tmp_path / "o.q8.gguf", "q8_0", backend="hnx")
    reader = gguf.GGUFReader(str(q8))
    assert _arch(q8) == "hnx0xv3"
    assert any(t.tensor_type.name == "Q8_0" for t in reader.tensors)
    with pytest.raises(ValueError, match="Unknown target"):
        quantize_gguf(f16, tmp_path / "o.bad.gguf", "nonsense", backend="hnx")


@pytest.mark.parametrize("arch", ["hnx0xv2", "hnx0xv3", "hnx0xv3-2", "hnx0xv3-3"])
def test_hnx_architectures_need_the_patched_build(arch):
    verdict = which_runtime([0, 1], {"general.architecture": arch})
    assert verdict.runtime == "hnx"


def _types(path):
    return {t.name: t.tensor_type.name for t in gguf.GGUFReader(str(path)).tensors}


def test_keel_slots_and_gates_are_never_block_quantised(v3_folder, tmp_path):
    """keel_slots is the graph's activation in a mul_mat; a Q5_0 copy aborts ggml's scheduler."""
    f32 = convert_to_gguf(v3_folder, tmp_path / "o.f32.gguf", dtype="fp32")
    for target in ("Q5_0", "Q8_0"):
        out = quantize_gguf(f32, tmp_path / f"o.{target}.gguf", target, backend="hnx")
        types = _types(out)
        assert types["blk.0.keel_slots"] == "F32", target
        assert types["blk.0.keel_persist.weight"] == "F32", target
        assert types["blk.0.tp_salience"] == "F32", target
        assert types["blk.0.attn_q.weight"] == target, target


@pytest.mark.parametrize("width, wide", [("FP16", "F16"), ("BF16", "BF16")])
def test_width_conversions_keep_one_d_tensors_f32(v3_folder, tmp_path, width, wide):
    """ggml's CPU mul has no F16/BF16 second operand: a narrowed norm aborts at the first token."""
    f32 = convert_to_gguf(v3_folder, tmp_path / "o.f32.gguf", dtype="fp32")
    types = _types(quantize_gguf(f32, tmp_path / "o.w.gguf", width, backend="hnx"))
    assert types["output_norm.weight"] == "F32"
    assert types["blk.0.attn_norm.weight"] == "F32"
    assert types["blk.0.keel_slots"] == "F32"
    assert types["blk.0.attn_q.weight"] == wide
    assert types["token_embd.weight"] == wide


def test_a_tokenizer_json_without_an_eos_gets_its_end_of_text_token(v3_folder, tmp_path):
    """llama.cpp's BPE loader makes token 11 the EOS when the file names none."""
    (v3_folder / "char_vocab.json").unlink()
    vocab = {chr(33 + i): 3 + i for i in range(61)}
    tok = {"version": "1.0",
           "added_tokens": [{"id": i, "content": c, "special": True}
                            for i, c in enumerate(["<|endoftext|>", "<|im_start|>", "<|im_end|>"])],
           "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": False},
           "model": {"type": "BPE", "merges": [],
                     "vocab": {"<|endoftext|>": 0, "<|im_start|>": 1, "<|im_end|>": 2, **vocab}}}
    (v3_folder / "tokenizer.json").write_text(json.dumps(tok), encoding="utf-8")
    out = convert_to_gguf(v3_folder, tmp_path / "o.gguf", dtype="fp16")
    field = gguf.GGUFReader(str(out)).fields["tokenizer.ggml.eos_token_id"]
    assert int(field.parts[-1][0]) == 0
