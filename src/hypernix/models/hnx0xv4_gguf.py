"""hypernix.models.hnx0xv4_gguf — HyperNix0xV4 and V4-MoE as GGUF.

One architecture, ``hnx0xv4``, for both (a V4-MoE file has
``hnx0xv4.expert_count`` > 0). Strife (``hnx strife``, :mod:`hypernix.strife`)
runs these files on the CPU, and the llama.cpp fork built by
``native/ggml-hnx/build.sh`` loads them as well. Neither stock llama.cpp nor
Ollama knows the architecture.

Metadata
--------
Standard keys where llama.cpp has one (attention, feed-forward, experts,
``ssm.*`` for the delta-net sizes), and the architecture's own:

==================================  ==========================================
``hnx0xv4.full_attention_interval`` every n-th layer is sliding-window attention
``hnx0xv4.attention.recurrent_layers``  per layer, true for Gated DeltaNet-2
``hnx0xv4.gdn2.erase_range``        the erase gate's upper bound
``hnx0xv4.gdn2.decay_floor``        the per-token log-decay floor
``hnx0xv4.engram.layers``           the layers with n-gram memory
``hnx0xv4.engram.orders``           the n-gram orders (2, 3)
``hnx0xv4.engram.heads``            hash heads per order
``hnx0xv4.engram.head_dim``         width of one table's rows
``hnx0xv4.engram.table_sizes``      rows of each table, layer by layer (primes)
``hnx0xv4.engram.multipliers``      the hash multipliers, layer by layer (int64)
``hnx0xv4.engram.compress``         token id -> folded id (case, accents, spacing)
``hnx0xv4.engram.pad``              the folded id of the padding token
``hnx0xv4.engram.conv_kernel``      the memory's causal convolution ...
``hnx0xv4.engram.conv_dilation``    ... and its dilation (the largest order)
==================================  ==========================================

Tensors
-------
Gated DeltaNet-2 layers: ``attn_qkv`` (q, k and v projections stacked),
``ssm_conv1d`` (their three depthwise convolutions stacked the same way),
``ssm_erase``, ``ssm_write``, ``ssm_alpha`` (the decay projection),
``ssm_dt.bias``, ``ssm_a`` (``-exp(A_log)``, one per head), ``attn_gate``
(the output gate), ``ssm_norm`` and ``ssm_out``. Attention layers:
``attn_q``/``attn_k``/``attn_v``/``attn_output`` (rotary on adjacent pairs,
as written: no permutation). Feed-forward: ``ffn_gate``/``ffn_up``/
``ffn_down``, or the experts stacked as ``ffn_*_exps`` with the router as
``ffn_gate_inp`` and the shared experts concatenated into one
``ffn_*_shexp`` (a sum of SwiGLUs is a SwiGLU over the joined width).
Engram: ``engram_table`` (all of a layer's tables, one after another),
``engram_key``, ``engram_value``, ``engram_h_norm``, ``engram_k_norm``,
``engram_v_norm`` and ``engram_conv``.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .brewer_gguf import OUTTYPES, ExportReport, GGUFExportError, _add_tensor, _find_vocab

__all__ = ["GGUF_ARCH", "export_v4_gguf", "export_v4_folder", "gguf_tensors"]

GGUF_ARCH = "hnx0xv4"

#: Tensors kept in float32 whatever the outtype: small, or used element-wise.
_F32 = ("ssm_a", "ssm_dt.bias", "ssm_conv1d.weight", "engram_conv.weight")


def _strip_prefix(state: dict[str, Any]) -> dict[str, Any]:
    anchor = next((k for k in state if k == "embed.weight" or k.endswith(".embed.weight")), None)
    if anchor is None:
        raise GGUFExportError("Not a HyperNix0xV4 state dict: no embed.weight.")
    prefix = anchor[: -len("embed.weight")]
    return state if not prefix else {k[len(prefix):]: v for k, v in state.items() if k.startswith(prefix)}


def gguf_tensors(state: dict[str, Any], config: Any) -> tuple[dict[str, Any], list[str]]:
    """GGUF tensor name -> float32 numpy array (PyTorch's (out, in) layout), and the state keys left out."""
    import torch

    state = _strip_prefix(dict(state))
    used: set[str] = set()

    def get(key: str) -> torch.Tensor:
        if key not in state:
            raise GGUFExportError(f"The weights do not match the config: missing {key}")
        used.add(key)
        t = state[key]
        return (t.detach() if hasattr(t, "detach") else torch.as_tensor(t)).to("cpu", torch.float32)

    out: dict[str, torch.Tensor] = {"token_embd.weight": get("embed.weight"),
                                    "output_norm.weight": get("norm_out.weight")}
    if not config.tie_embeddings:
        out["output.weight"] = get("lm_head.weight")
    else:
        used.add("lm_head.weight")
    used.add("compress")
    kinds = config.layer_kinds()
    for i, kind in enumerate(kinds):
        p, b = f"blocks.{i}.", f"blk.{i}."
        out[b + "attn_norm.weight"] = get(p + "mix_norm.weight")
        out[b + "ffn_norm.weight"] = get(p + "ffn_norm.weight")
        m = p + "mixer."
        if kind == "gdn":
            out[b + "attn_qkv.weight"] = torch.cat([get(m + f"{x}_proj.weight") for x in "qkv"], 0)
            out[b + "ssm_conv1d.weight"] = torch.cat(
                [get(m + f"{x}_conv.conv.weight").reshape(-1, config.conv_size) for x in "qkv"], 0)
            out[b + "ssm_erase.weight"] = get(m + "erase_proj.weight")
            out[b + "ssm_write.weight"] = get(m + "write_proj.weight")
            out[b + "ssm_alpha.weight"] = get(m + "decay_proj.weight")
            out[b + "ssm_dt.bias"] = get(m + "dt_bias")
            out[b + "ssm_a"] = -torch.exp(get(m + "A_log"))
            out[b + "attn_gate.weight"] = get(m + "gate_proj.weight")
            out[b + "ssm_norm.weight"] = get(m + "o_norm.weight")
            out[b + "ssm_out.weight"] = get(m + "o_proj.weight")
        else:
            for ours, theirs in (("q_proj", "attn_q"), ("k_proj", "attn_k"), ("v_proj", "attn_v"),
                                 ("o_proj", "attn_output")):
                out[b + theirs + ".weight"] = get(m + ours + ".weight")
        f = p + "ffn."
        if config.n_experts:
            out[b + "ffn_gate_inp.weight"] = get(f + "router.weight")
            for ours, theirs in (("gate_proj", "gate"), ("up_proj", "up"), ("down_proj", "down")):
                out[b + f"ffn_{theirs}_exps.weight"] = torch.stack(
                    [get(f + f"experts.{e}.{ours}.weight") for e in range(config.n_experts)], 0)
            if config.n_shared_experts:
                shared = range(config.n_shared_experts)
                out[b + "ffn_gate_shexp.weight"] = torch.cat([get(f + f"shared.{s}.gate_proj.weight") for s in shared], 0)
                out[b + "ffn_up_shexp.weight"] = torch.cat([get(f + f"shared.{s}.up_proj.weight") for s in shared], 0)
                out[b + "ffn_down_shexp.weight"] = torch.cat([get(f + f"shared.{s}.down_proj.weight") for s in shared], 1)
        else:
            for x in ("gate", "up", "down"):
                out[b + f"ffn_{x}.weight"] = get(f + f"{x}_proj.weight")
        e = p + "engram."
        if e + "table.weight" in state:
            out[b + "engram_table.weight"] = get(e + "table.weight")
            out[b + "engram_key.weight"] = get(e + "key_proj.weight")
            out[b + "engram_value.weight"] = get(e + "value_proj.weight")
            for norm in ("h", "k", "v"):
                out[b + f"engram_{norm}_norm.weight"] = get(e + f"{norm}_norm.weight")
            out[b + "engram_conv.weight"] = get(e + "conv.conv.weight").reshape(config.d_model, -1)
            used.update({e + "sizes", e + "offsets", e + "multipliers"})
    unused = [k for k in state if k not in used]
    return {k: v.contiguous().numpy() for k, v in out.items()}, unused


def _engram_metadata(state: dict[str, Any], config: Any) -> dict[str, Any]:
    """The n-gram memory's hashing, from the buffers the model saved."""
    import torch

    state = _strip_prefix(dict(state))
    layers = config.engram_layers()
    if not layers:
        return {}
    sizes: list[int] = []
    mults: list[int] = []
    for i in layers:
        e = f"blocks.{i}.engram."
        if e + "sizes" not in state or e + "multipliers" not in state:
            raise GGUFExportError(f"The weights have no n-gram hashing for layer {i} ({e}sizes, {e}multipliers)")
        sizes += [int(x) for x in torch.as_tensor(state[e + "sizes"]).tolist()]
        mults += [int(x) for x in torch.as_tensor(state[e + "multipliers"]).tolist()]
    compress = state.get("compress")
    table = (torch.as_tensor(compress).tolist() if compress is not None
             else list(range(int(config.vocab_size))))
    return {"layers": layers, "sizes": sizes, "multipliers": mults, "compress": [int(x) for x in table],
            "pad": int(table[0])}


def _chat_template(folder: Path | None, tokenizer: str | Path | None) -> str:
    places = []
    if tokenizer is not None:
        path = Path(tokenizer).expanduser()
        places.append(path if path.is_dir() else path.parent)
    if folder is not None:
        places.append(Path(folder))
    for place in places:
        jinja = place / "chat_template.jinja"
        if jinja.is_file():
            return jinja.read_text(encoding="utf-8")
        cfg = place / "tokenizer_config.json"
        if cfg.is_file():
            template = json.loads(cfg.read_text(encoding="utf-8")).get("chat_template")
            if isinstance(template, str) and template:
                return template
    return ""


def export_v4_gguf(state_dict: dict[str, Any], config: Any, out_path: str | Path, *,
                   tokenizer: str | Path | None = None, folder: str | Path | None = None,
                   outtype: str = "f16", name: str | None = None) -> ExportReport:
    """Write a V4 or V4-MoE model as an ``hnx0xv4`` GGUF (tokenizer, chat template and n-gram hashing inside)."""
    import gguf
    import numpy as np
    from gguf import GGUFValueType

    outtype = outtype.lower()
    if outtype not in OUTTYPES:
        raise GGUFExportError(f"outtype must be one of {', '.join(OUTTYPES)}, not {outtype!r}.")
    arch = GGUF_ARCH
    tensors, unused = gguf_tensors(state_dict, config)
    engram = _engram_metadata(state_dict, config)
    extras: dict[str, Any] = {}
    if folder is not None:
        extras["folder"] = Path(folder)
    vocab = _find_vocab(extras, tokenizer)
    notes = list(vocab.notes)
    n_vocab = int(tensors["token_embd.weight"].shape[0])
    if len(vocab.tokens) > n_vocab:
        raise GGUFExportError(f"The tokenizer has {len(vocab.tokens)} tokens but the model only "
                              f"{n_vocab} embeddings: they are not a pair.")
    if len(vocab.tokens) < n_vocab:
        extra = n_vocab - len(vocab.tokens)
        vocab.tokens += [f"[PAD{i}]" for i in range(len(vocab.tokens), n_vocab)]
        vocab.types += [int(gguf.TokenType.UNUSED)] * extra

    out = Path(out_path).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    kinds = config.layer_kinds()
    w = gguf.GGUFWriter(str(out), arch)
    w.add_name(str(name or getattr(config, "name", None) or arch))
    w.add_type("model")
    w.add_context_length(int(config.max_seq_len))
    w.add_embedding_length(int(config.d_model))
    w.add_block_count(int(config.n_layers))
    w.add_feed_forward_length(int(config.d_ff))
    w.add_head_count(int(config.attn_heads))
    w.add_head_count_kv(int(config.n_kv_heads))
    w.add_key_length(int(config.attn_head_dim))
    w.add_value_length(int(config.attn_head_dim))
    w.add_rope_dimension_count(int(config.attn_head_dim))
    w.add_rope_freq_base(float(config.rope_theta))
    w.add_layer_norm_rms_eps(float(config.norm_eps))
    w.add_sliding_window(int(config.window))
    w.add_vocab_size(n_vocab)
    w.add_uint32(f"{arch}.full_attention_interval", int(config.attn_every))
    w.add_key_value(f"{arch}.attention.recurrent_layers", [k == "gdn" for k in kinds],
                    GGUFValueType.ARRAY, sub_type=GGUFValueType.BOOL)
    inner = int(config.n_heads) * int(config.head_dim)
    w.add_ssm_conv_kernel(int(config.conv_size))
    w.add_ssm_state_size(int(config.head_dim))
    w.add_ssm_group_count(int(config.n_heads))
    w.add_ssm_time_step_rank(int(config.n_heads))
    w.add_ssm_inner_size(inner)
    w.add_float32(f"{arch}.gdn2.erase_range", float(config.erase_range))
    w.add_float32(f"{arch}.gdn2.decay_floor", float(config.decay_floor))
    if config.n_experts:
        w.add_expert_count(int(config.n_experts))
        w.add_expert_used_count(int(config.experts_active))
        w.add_expert_feed_forward_length(int(config.expert_d_ff))
        w.add_expert_shared_count(int(config.n_shared_experts))
        if config.n_shared_experts:
            w.add_expert_shared_feed_forward_length(int(config.n_shared_experts) * int(config.expert_d_ff))
        w.add_expert_weights_norm(True)
        w.add_expert_gating_func(gguf.ExpertGatingFuncType.SOFTMAX)
    if engram:
        U32, I32, I64 = GGUFValueType.UINT32, GGUFValueType.INT32, GGUFValueType.INT64
        A = GGUFValueType.ARRAY
        w.add_key_value(f"{arch}.engram.layers", engram["layers"], A, sub_type=U32)
        w.add_key_value(f"{arch}.engram.orders", list(config.ngram_orders), A, sub_type=U32)
        w.add_uint32(f"{arch}.engram.heads", int(config.ngram_heads))
        w.add_uint32(f"{arch}.engram.head_dim", int(config.head_size()))
        w.add_key_value(f"{arch}.engram.table_sizes", engram["sizes"], A, sub_type=U32)
        w.add_key_value(f"{arch}.engram.multipliers", engram["multipliers"], A, sub_type=I64)
        w.add_key_value(f"{arch}.engram.compress", engram["compress"], A, sub_type=I32)
        w.add_uint32(f"{arch}.engram.pad", int(engram["pad"]))
        w.add_uint32(f"{arch}.engram.conv_kernel", int(config.ngram_conv))
        w.add_uint32(f"{arch}.engram.conv_dilation", int(max(config.ngram_orders)))
    file_type = {"f32": gguf.LlamaFileType.ALL_F32, "f16": gguf.LlamaFileType.MOSTLY_F16,
                 "bf16": gguf.LlamaFileType.MOSTLY_BF16, "q8_0": gguf.LlamaFileType.MOSTLY_Q8_0}
    w.add_file_type(int(file_type[outtype]))
    w.add_quantization_version(gguf.GGML_QUANT_VERSION)
    w.add_tokenizer_model("gpt2")
    w.add_tokenizer_pre(vocab.pre)
    w.add_token_list(vocab.tokens)
    w.add_token_types(vocab.types)
    w.add_token_merges(vocab.merges or ["Ā Ā"])
    for setter, value in ((w.add_bos_token_id, vocab.bos), (w.add_eos_token_id, vocab.eos),
                          (w.add_pad_token_id, vocab.pad)):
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
    w.add_string("hypernix.brewer.tokenizer", vocab.kind)

    for tname, data in tensors.items():
        keep = tname.endswith(_F32) or data.ndim == 1
        _add_tensor(w, tname, data, "f32" if keep else outtype, gguf, np)
    if unused:
        notes.append(f"not exported: {', '.join(unused[:5])}")
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    ff = int(config.expert_d_ff if config.n_experts else config.d_ff)
    return ExportReport(path=str(out), outtype=outtype, context_length=int(config.max_seq_len),
                        tokenizer=vocab.kind, n_tensors=len(tensors), n_vocab=n_vocab, n_ff=ff,
                        n_ff_trained=ff, bytes=out.stat().st_size, notes=notes)


def export_v4_folder(folder: str | Path, out_path: str | Path, *, outtype: str = "f16") -> ExportReport:
    """A brewed V4 folder (``config.json`` + ``model.safetensors`` + ``tokenizer.json``) as a GGUF."""
    from safetensors.torch import load_file

    from .hnx0xv4 import config_from_dict, is_v4_config

    folder = Path(folder)
    data = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    if not is_v4_config(data):
        raise GGUFExportError(f"{folder} is not a HyperNix0xV4 model")
    weights = folder / "model.safetensors"
    if not weights.is_file():
        raise GGUFExportError(f"{folder} has no model.safetensors")
    return export_v4_gguf(load_file(str(weights), device="cpu"), config_from_dict(data), out_path,
                          folder=folder, outtype=outtype)
