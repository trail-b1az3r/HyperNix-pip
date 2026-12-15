"""hypernix.models.hnx0xv4_1_gguf — HyperNix0xV4.1 and V4.1-MoE as GGUF.

One architecture, ``hnx0xv4-1``, for both. Strife (``hnx strife``) runs these
files through PyTorch (:mod:`hypernix.strife.hnx_torch`); neither stock
llama.cpp, Ollama nor the llama.cpp fork knows the architecture yet.

The file carries the whole config as JSON (``hypernix.brewer.config``), the
model's integer tables (the n-gram hashing and the token folding) as JSON in
``hypernix.brewer.buffers``, the tokenizer and chat template, and one tensor
per parameter, named after its PyTorch key:

======================  =====================================================
``token_embd.weight``   ``embed.weight``
``output_norm.weight``  ``norm_out.weight``
``output.weight``       ``lm_head.weight`` (left out when tied)
``blk.N.<rest>``        ``blocks.N.<rest>``, as written (no transposes)
``hnx.<key>``           everything else: ``inject_norm.weight``,
                        ``inject_scale``, ``loop_embed.weight``
======================  =====================================================
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .brewer_gguf import OUTTYPES, ExportReport, GGUFExportError, _add_tensor, _find_vocab

__all__ = ["GGUF_ARCH", "export_v41_gguf", "export_v41_folder", "gguf_name", "torch_key"]

GGUF_ARCH = "hnx0xv4-1"

_FIXED = {"embed.weight": "token_embd.weight", "norm_out.weight": "output_norm.weight",
          "lm_head.weight": "output.weight"}
_BACK = {v: k for k, v in _FIXED.items()}
#: Kept in float32 whatever the outtype: element-wise or small.
_F32 = ("gamma", "salience", "mem_gate", "inject_scale", "init_slots", "A_log", "dt_bias", "conv.weight")


def gguf_name(key: str) -> str:
    """The GGUF tensor name of a V4.1 state-dict key."""
    if key in _FIXED:
        return _FIXED[key]
    if key.startswith("blocks."):
        return "blk." + key[len("blocks."):]
    return "hnx." + key


def torch_key(name: str) -> str:
    """The state-dict key of a V4.1 GGUF tensor name (the inverse of :func:`gguf_name`)."""
    if name in _BACK:
        return _BACK[name]
    if name.startswith("blk."):
        return "blocks." + name[len("blk."):]
    if name.startswith("hnx."):
        return name[len("hnx."):]
    raise KeyError(name)


def _strip_prefix(state: dict[str, Any]) -> dict[str, Any]:
    anchor = next((k for k in state if k == "embed.weight" or k.endswith(".embed.weight")), None)
    if anchor is None:
        raise GGUFExportError("Not a HyperNix0xV4.1 state dict: no embed.weight.")
    prefix = anchor[: -len("embed.weight")]
    return state if not prefix else {k[len(prefix):]: v for k, v in state.items() if k.startswith(prefix)}


def export_v41_gguf(state_dict: dict[str, Any], config: Any, out_path: str | Path, *,
                    tokenizer: str | Path | None = None, folder: str | Path | None = None,
                    outtype: str = "f16", name: str | None = None) -> ExportReport:
    """Write a V4.1 or V4.1-MoE model as an ``hnx0xv4-1`` GGUF."""
    import gguf
    import numpy as np
    import torch

    from .hnx0xv4_gguf import _chat_template

    outtype = outtype.lower()
    if outtype not in OUTTYPES:
        raise GGUFExportError(f"outtype must be one of {', '.join(OUTTYPES)}, not {outtype!r}.")
    state = _strip_prefix(dict(state_dict))
    tied = bool(config.tie_embeddings)
    floats: dict[str, Any] = {}
    buffers: dict[str, list[int]] = {}
    for key, value in state.items():
        t = torch.as_tensor(value).detach().cpu()
        if key == "lm_head.weight" and tied:
            continue
        if not t.is_floating_point():
            buffers[key] = [int(x) for x in t.reshape(-1).tolist()]
            continue
        tname = gguf_name(key)
        if len(tname) >= 64:
            raise GGUFExportError(f"tensor name {tname!r} is too long for GGUF")
        floats[tname] = t.float().reshape(-1 if t.ndim == 0 else t.shape).numpy()
    if "token_embd.weight" not in floats:
        raise GGUFExportError("Not a HyperNix0xV4.1 state dict: no embed.weight.")

    extras: dict[str, Any] = {}
    if folder is not None:
        extras["folder"] = Path(folder)
    vocab = _find_vocab(extras, tokenizer)
    notes = list(vocab.notes)
    n_vocab = int(floats["token_embd.weight"].shape[0])
    if len(vocab.tokens) > n_vocab:
        raise GGUFExportError(f"The tokenizer has {len(vocab.tokens)} tokens but the model only "
                              f"{n_vocab} embeddings: they are not a pair.")
    if len(vocab.tokens) < n_vocab:
        extra = n_vocab - len(vocab.tokens)
        vocab.tokens += [f"[PAD{i}]" for i in range(len(vocab.tokens), n_vocab)]
        vocab.types += [int(gguf.TokenType.UNUSED)] * extra

    out = Path(out_path).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    arch = GGUF_ARCH
    kinds = config.layer_kinds()
    w = gguf.GGUFWriter(str(out), arch)
    w.add_name(str(name or getattr(config, "name", None) or arch))
    w.add_type("model")
    w.add_context_length(int(config.max_seq_len))
    w.add_embedding_length(int(config.d_model))
    w.add_block_count(int(config.n_layers))
    w.add_feed_forward_length(int(config.expert_d_ff if config.n_experts else config.d_ff))
    w.add_head_count(int(config.attn_heads))
    w.add_head_count_kv(int(config.n_kv_heads))
    w.add_key_length(int(config.attn_head_dim))
    w.add_value_length(int(config.attn_head_dim))
    w.add_rope_freq_base(float(config.rope_theta))
    w.add_layer_norm_rms_eps(float(config.norm_eps))
    w.add_sliding_window(int(config.window))
    w.add_vocab_size(n_vocab)
    w.add_key_value(f"{arch}.layer_kinds", list(kinds), gguf.GGUFValueType.ARRAY,
                    sub_type=gguf.GGUFValueType.STRING)
    w.add_uint32(f"{arch}.n_loops", int(config.n_loops))
    w.add_float32(f"{arch}.kv_bits", float(config.kv_bits))
    if config.n_experts:
        w.add_expert_count(int(config.n_experts))
        w.add_expert_used_count(int(config.experts_active))
    file_type = {"f32": gguf.LlamaFileType.ALL_F32, "f16": gguf.LlamaFileType.MOSTLY_F16,
                 "bf16": gguf.LlamaFileType.MOSTLY_BF16, "q8_0": gguf.LlamaFileType.MOSTLY_Q8_0}
    w.add_file_type(int(file_type[outtype]))
    w.add_quantization_version(gguf.GGML_QUANT_VERSION)
    w.add_tokenizer_model("gpt2")
    w.add_tokenizer_pre(vocab.pre)
    w.add_token_list(vocab.tokens)
    w.add_token_types(vocab.types)
    w.add_token_merges(vocab.merges or ["Ā Ā"])
    for setter, value in ((w.add_bos_token_id, vocab.bos), (w.add_eos_token_id, vocab.eos)):
        if value is not None:
            setter(int(value))
    if "<|im_end|>" in vocab.tokens:
        w.add_eot_token_id(vocab.tokens.index("<|im_end|>"))
    w.add_add_bos_token(vocab.add_bos)
    w.add_add_eos_token(False)
    template = _chat_template(Path(folder) if folder is not None else None, tokenizer)
    if template:
        w.add_chat_template(template)
    w.add_string("hypernix.brewer.arch", str(config.arch))
    w.add_string("hypernix.brewer.config", json.dumps(config.to_dict(), sort_keys=True))
    w.add_string("hypernix.brewer.buffers", json.dumps(buffers, sort_keys=True))
    w.add_string("hypernix.brewer.tokenizer", vocab.kind)
    for tname, data in floats.items():
        keep = data.ndim == 1 or tname.endswith(_F32)
        _add_tensor(w, tname, data, "f32" if keep else outtype, gguf, np)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    ff = int(config.expert_d_ff if config.n_experts else config.d_ff)
    return ExportReport(path=str(out), outtype=outtype, context_length=int(config.max_seq_len),
                        tokenizer=vocab.kind, n_tensors=len(floats), n_vocab=n_vocab, n_ff=ff,
                        n_ff_trained=ff, bytes=out.stat().st_size, notes=notes)


def export_v41_folder(folder: str | Path, out_path: str | Path, *, outtype: str = "f16") -> ExportReport:
    """A brewed V4.1 folder (``config.json`` + ``model.safetensors`` + ``tokenizer.json``) as a GGUF."""
    from safetensors.torch import load_file

    from .hnx0xv4_1 import config_from_dict, is_v41_config

    folder = Path(folder)
    data = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    if not is_v41_config(data):
        raise GGUFExportError(f"{folder} is not a HyperNix0xV4.1 model")
    weights = folder / "model.safetensors"
    if not weights.is_file():
        raise GGUFExportError(f"{folder} has no model.safetensors")
    return export_v41_gguf(load_file(str(weights), device="cpu"), config_from_dict(data), out_path,
                           folder=folder, outtype=outtype)
