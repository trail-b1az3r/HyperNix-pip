"""hypernix.models.hnx0xv3_gguf — HyperNix0xV3, V3-2 and V3-3 as GGUF for the llama.cpp fork.

Stock llama.cpp does not know Tidepool or Keel; the fork built by
``native/ggml-hnx/build.sh`` registers three architectures for them,
``hnx0xv3``, ``hnx0xv3-2`` and ``hnx0xv3-3`` (``native/ggml-hnx/arch/hnx0xv3.cpp``). This
writes the files it reads: the standard keys where llama.cpp has one, the
architecture's own under ``<arch>.tidepool.*``, ``<arch>.keel.*``,
``<arch>.loop.*``, ``<arch>.skip.*`` and ``<arch>.tool.*``, and every tensor
under a ``blk.N.*`` name.

Weights are written as PyTorch holds them (no Q/K permutation: the fork's
graph applies rotary embeddings the way HyperNix does, to dimension pairs
``i, i + D/2``). For V3-2, block ``N`` counts prelude blocks first, then the
core, the coda and the tool layer.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .brewer_gguf import OUTTYPES, ExportReport, GGUFExportError, _add_tensor, _find_vocab

__all__ = ["export_v3_gguf", "export_v3_folder", "gguf_arch", "tensor_names", "SUPPORTED_NOTE"]

SUPPORTED_NOTE = ("the fork runs dense V3/V3-2/V3-3 models without max_summaries; experts "
                  "(n_experts) and max_summaries are refused. V3-3 loads through the exact "
                  "V3-2 graph fallback; TurboQuant KV-cache acceleration is not implemented in llama.cpp.")

_BLOCK = {
    "norm1.weight": "attn_norm.weight",
    "tidepool.q_proj.weight": "attn_q.weight",
    "tidepool.k_proj.weight": "attn_k.weight",
    "tidepool.v_proj.weight": "attn_v.weight",
    "tidepool.o_proj.weight": "attn_output.weight",
    "tidepool.salience": "tp_salience",
    "tidepool.gamma": "tp_gamma",
    "gate1": "res_gate1",
    "norm2.weight": "keel_norm.weight",
    "keel.init_slots": "keel_slots",
    "keel.read_q.weight": "keel_read_q.weight",
    "keel.read_k.weight": "keel_read_k.weight",
    "keel.read_v.weight": "keel_read_v.weight",
    "keel.read_o.weight": "keel_read_o.weight",
    "keel.write_q.weight": "keel_write_q.weight",
    "keel.write_k.weight": "keel_write_k.weight",
    "keel.write_v.weight": "keel_write_v.weight",
    "keel.persist.weight": "keel_persist.weight",
    "keel.persist.bias": "keel_persist.bias",
    "keel.gate.weight": "keel_gate.weight",
    "keel.gate.bias": "keel_gate.bias",
    "keel.norm.weight": "keel_state_norm.weight",
    "gate2": "res_gate2",
    "norm3.weight": "ffn_norm.weight",
    "ffn.gate_proj.weight": "ffn_gate.weight",
    "ffn.up_proj.weight": "ffn_up.weight",
    "ffn.down_proj.weight": "ffn_down.weight",
}


def _strip_prefix(state: dict[str, Any]) -> dict[str, Any]:
    """Drop a wrapper prefix (``_orig_mod.`` from torch.compile, ``model.``)."""
    anchor = next((k for k in state if k == "embed.weight" or k.endswith(".embed.weight")), None)
    if anchor is None:
        raise GGUFExportError("Not a HyperNix0xV3 state dict: no embed.weight.")
    prefix = anchor[: -len("embed.weight")]
    return state if not prefix else {k[len(prefix):]: v for k, v in state.items() if k.startswith(prefix)}


def gguf_arch(config: Any) -> str:
    """The fork\'s architecture for a config (V3-3 has the tensors of V3-2)."""
    arch = str(getattr(config, "arch", "")).lower()
    if arch == "hypernix0x-v3-3":
        return "hnx0xv3-3"
    if arch == "hypernix0x-v3-2":
        return "hnx0xv3-2"
    return "hnx0xv3"


def _block_prefixes(config: Any) -> list[str]:
    """PyTorch module prefixes of the blocks, in llama.cpp's block order."""
    if gguf_arch(config) == "hnx0xv3":
        return [f"blocks.{i}." for i in range(int(config.n_layers))]
    out = [f"prelude.{i}.block." for i in range(config.n_prelude)]
    out += [f"core.{i}.block." for i in range(config.n_core)]
    out += [f"coda.{i}.block." for i in range(config.n_coda)]
    if config.tool_layer:
        out.append("tool.")
    return out


def _gated_prefixes(config: Any) -> list[str]:
    if gguf_arch(config) == "hnx0xv3":
        return []
    return ([f"prelude.{i}." for i in range(config.n_prelude)]
            + [f"core.{i}." for i in range(config.n_core)]
            + [f"coda.{i}." for i in range(config.n_coda)])


def tensor_names(config: Any) -> dict[str, str]:
    """PyTorch state-dict key → GGUF tensor name, for every tensor the fork reads."""
    names = {"embed.weight": "token_embd.weight", "norm_out.weight": "output_norm.weight",
             "lm_head.weight": "output.weight"}
    for n, prefix in enumerate(_block_prefixes(config)):
        for ours, theirs in _BLOCK.items():
            names[prefix + ours] = f"blk.{n}.{theirs}"
    for n, prefix in enumerate(_gated_prefixes(config)):
        names[prefix + "skip.weight"] = f"blk.{n}.skip_gate.weight"
        names[prefix + "skip.bias"] = f"blk.{n}.skip_gate.bias"
    if gguf_arch(config) != "hnx0xv3":
        names.update({"inject_norm.weight": "inject_norm.weight", "inject_scale": "inject_scale",
                      "loop_embed.weight": "loop_embd", "tool_gate.weight": "tool_gate.weight",
                      "tool_gate.bias": "tool_gate.bias"})
    return names


def export_v3_gguf(state_dict: dict[str, Any], config: Any, out_path: str | Path, *,
                   char_vocab: list[str] | None = None, tokenizer: str | Path | None = None,
                   folder: str | Path | None = None, outtype: str = "f16",
                   name: str | None = None) -> ExportReport:
    """Write a V3 or V3-2 model as a GGUF the llama.cpp fork loads."""
    import gguf
    import numpy as np
    import torch

    outtype = outtype.lower()
    if outtype not in OUTTYPES:
        raise GGUFExportError(f"outtype must be one of {', '.join(OUTTYPES)}, not {outtype!r}.")
    if int(getattr(config, "n_experts", 0) or 0):
        raise GGUFExportError("The llama.cpp fork runs dense HyperNix0xV3 models; this one has "
                              "experts (n_experts). Serve it with the HyperNix runner instead.")
    if int(getattr(config, "max_summaries", 0) or 0):
        raise GGUFExportError("The llama.cpp fork does not yet keep only the most salient "
                              "summaries (max_summaries); serve this model with the HyperNix runner.")
    arch = gguf_arch(config)
    state = _strip_prefix(dict(state_dict))
    extras: dict[str, Any] = {}
    if folder is not None:
        extras["folder"] = Path(folder)
    if char_vocab:
        extras["char_vocab"] = list(char_vocab)
    vocab = _find_vocab(extras, tokenizer)
    notes = list(vocab.notes)
    n_vocab = int(state["embed.weight"].shape[0])
    if len(vocab.tokens) > n_vocab:
        raise GGUFExportError(f"The tokenizer has {len(vocab.tokens)} tokens but the model only "
                              f"{n_vocab} embeddings: they are not a pair.")
    if len(vocab.tokens) < n_vocab:
        extra = n_vocab - len(vocab.tokens)
        vocab.tokens += [f"[PAD{i}]" for i in range(len(vocab.tokens), n_vocab)]
        vocab.types += [int(gguf.TokenType.UNUSED)] * extra

    out = Path(out_path).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    blocks = len(_block_prefixes(config))
    writer = gguf.GGUFWriter(str(out), arch)
    writer.add_name(name or getattr(config, "name", arch))
    writer.add_type("model")
    writer.add_context_length(int(config.max_seq_len))
    writer.add_embedding_length(int(config.d_model))
    writer.add_block_count(blocks)
    writer.add_feed_forward_length(int(config.d_ff))
    writer.add_head_count(int(config.n_heads))
    writer.add_head_count_kv(int(config.n_kv_heads))
    writer.add_key_length(int(config.head_dim))
    writer.add_value_length(int(config.head_dim))
    writer.add_rope_dimension_count(int(config.head_dim))
    writer.add_rope_freq_base(float(config.rope_theta))
    writer.add_layer_norm_rms_eps(float(config.norm_eps))
    writer.add_vocab_size(n_vocab)
    writer.add_uint32(f"{arch}.tidepool.window", int(config.window))
    writer.add_uint32(f"{arch}.tidepool.chunk", int(config.chunk))
    writer.add_uint32(f"{arch}.keel.slots", int(config.n_slots))
    writer.add_uint32(f"{arch}.keel.slot_dim", int(config.slot_dim))
    if arch != "hnx0xv3":
        writer.add_uint32(f"{arch}.loop.prelude", int(config.n_prelude))
        writer.add_uint32(f"{arch}.loop.core", int(config.n_core))
        writer.add_uint32(f"{arch}.loop.count", int(config.n_loops))
        writer.add_uint32(f"{arch}.loop.coda", int(config.n_coda))
        writer.add_uint32(f"{arch}.loop.max", int(config.max_loops))
        writer.add_float32(f"{arch}.loop.exit_threshold", float(config.loop_exit_threshold))
        writer.add_float32(f"{arch}.skip.threshold", float(config.skip_threshold))
        writer.add_uint32(f"{arch}.tool.layer", int(bool(config.tool_layer)))
        writer.add_float32(f"{arch}.tool.threshold", float(config.tool_threshold))
    if arch == "hnx0xv3-3":
        # These settings describe the V3-3 serving cache, not model weights.
        # llama.cpp currently runs the exact V3-2 full-history fallback.
        writer.add_float32(f"{arch}.kv.bits", float(config.kv_bits))
        writer.add_string(f"{arch}.kv.key_quant", str(config.kv_key_quant))
        writer.add_uint32(f"{arch}.kv.recent", int(config.kv_recent))
        writer.add_float32(f"{arch}.kv.qat", float(config.kv_qat))
        writer.add_uint32(f"{arch}.kv.seed", int(config.kv_seed))
    file_type = {"f32": gguf.LlamaFileType.ALL_F32, "f16": gguf.LlamaFileType.MOSTLY_F16,
                 "bf16": gguf.LlamaFileType.MOSTLY_BF16, "q8_0": gguf.LlamaFileType.MOSTLY_Q8_0}
    writer.add_file_type(int(file_type[outtype]))
    writer.add_quantization_version(gguf.GGML_QUANT_VERSION)
    writer.add_tokenizer_model("gpt2")
    writer.add_tokenizer_pre(vocab.pre)
    writer.add_token_list(vocab.tokens)
    writer.add_token_types(vocab.types)
    # Always present: llama.cpp's gpt2 tokenizer refuses a file without the
    # key, and a character vocabulary of single bytes has no merges at all.
    # llama.cpp's gpt2 tokenizer refuses a file without merges, and a
    # character vocabulary of single bytes has none (the gguf package cannot
    # write an empty array). One merge of two NUL bytes ("Ā" in GPT-2's byte
    # alphabet), which text never contains, keeps the key present and inert.
    writer.add_token_merges(vocab.merges or ["\u0100 \u0100"])
    for setter, value in ((writer.add_bos_token_id, vocab.bos), (writer.add_eos_token_id, vocab.eos),
                          (writer.add_pad_token_id, vocab.pad)):
        if value is not None:
            setter(int(value))
    writer.add_add_bos_token(vocab.add_bos)
    writer.add_add_eos_token(False)
    writer.add_string("hypernix.brewer.arch", str(config.arch))
    writer.add_string("hypernix.brewer.config", json.dumps(config.to_dict(), sort_keys=True))
    writer.add_string("hypernix.brewer.tokenizer", vocab.kind)

    names = tensor_names(config)
    tied = bool(config.tie_embeddings)
    missing = [k for k, v in names.items() if k not in state and not (v == "output.weight" and tied)]
    if missing:
        raise GGUFExportError(f"The weights do not match the config: missing {missing[:5]}")
    unused = [k for k in state if k not in names]
    written = 0
    for key, target in names.items():
        if target == "output.weight" and tied:
            continue
        t = state[key]
        t = t.detach().to("cpu", torch.float32) if hasattr(t, "detach") else torch.as_tensor(t, dtype=torch.float32)
        if t.ndim == 0:
            t = t.reshape(1)
        # Matrices the graph only multiplies element-wise stay f32 (and every 1-D tensor does).
        small = target.endswith(("tp_salience", "keel_slots", "loop_embd", ".bias")) or \
            ("persist" in target or "skip_gate" in target or "tool_gate" in target)
        _add_tensor(writer, target, t.contiguous().numpy(), "f32" if small else outtype, gguf, np)
        written += 1
    if unused:
        notes.append(f"not exported: {', '.join(unused[:5])}")
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    ff = int(config.d_ff)
    return ExportReport(path=str(out), outtype=outtype, context_length=int(config.max_seq_len),
                        tokenizer=vocab.kind, n_tensors=written, n_vocab=n_vocab, n_ff=ff,
                        n_ff_trained=ff, bytes=out.stat().st_size, notes=notes)


def export_v3_folder(folder: str | Path, out_path: str | Path, *, outtype: str = "f16") -> ExportReport:
    """A brewed V3/V3-2 folder (``config.json`` + ``model.safetensors``) as a GGUF.

    Reads tensors only, never a pickle. The tokenizer is the folder's
    ``tokenizer.json``, else its ``char_vocab.json``.
    """
    from safetensors.torch import load_file

    from .brewer_gguf import CHAR_VOCAB_FILE, read_char_vocab
    from .hnx0xv3_2 import config_from_dict, is_v3_family

    folder = Path(folder)
    data = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    if not is_v3_family(data):
        raise GGUFExportError(f"{folder} is not a HyperNix0xV3 or V3-2 model")
    weights = folder / "model.safetensors"
    if not weights.is_file():
        raise GGUFExportError(f"{folder} has no model.safetensors")
    chars = read_char_vocab(folder / CHAR_VOCAB_FILE) if (folder / CHAR_VOCAB_FILE).is_file() else None
    return export_v3_gguf(load_file(str(weights), device="cpu"), config_from_dict(data), out_path,
                          char_vocab=chars, folder=folder, outtype=outtype)
