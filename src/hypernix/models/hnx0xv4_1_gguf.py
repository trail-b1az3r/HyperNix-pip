"""hypernix.models.hnx0xv4_1_gguf — HyperNix0xV4.1 and V4.1-MoE as GGUF.

One architecture, ``hnx0xv4-1``, for both. Strife (``hnx strife``) runs these
files through PyTorch (:mod:`hypernix.strife.hnx_torch`), and the llama.cpp
fork that ``native/ggml-hnx/build.sh`` makes loads them (0.73.3.dev1);
stock llama.cpp and Ollama do not.

The file carries the whole config as JSON (``hypernix.brewer.config``), the
model's integer tables (the n-gram hashing and the token folding) as JSON in
``hypernix.brewer.buffers``, the tokenizer and chat template.

Tensors (``hnx0xv4-1.format`` 2): V4's layout for everything V4.1 shares
with V4 (:func:`hypernix.models.hnx0xv4_gguf.gguf_tensors`: Gated
DeltaNet-2 with q/k/v and their convolutions stacked, ``ssm_a`` as
``-exp(A_log)``, attention, SwiGLU or stacked experts, the n-gram memory),
and V3's names for what it takes from V3: ``tp_salience``/``tp_gamma`` on
Tidepool layers, the Keel tensors (``keel_*``, with ``mem_norm`` as
``keel_norm`` and ``mem_gate`` as ``res_gate2``), ``inject_norm``,
``inject_scale`` and ``loop_embd``. :func:`torch_arrays` reads it back.

Format 1 (the first V4.1 files) named one tensor per parameter after its
PyTorch key, as below; Strife still reads those:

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

__all__ = ["GGUF_ARCH", "FORMAT", "export_v41_gguf", "export_v41_folder", "gguf_name", "torch_key",
           "gguf_tensors", "torch_arrays", "LAYER_TYPES"]

#: The tensor layout this writes (see the module docstring).
FORMAT = 2
#: ``hnx0xv4-1.layer_types``: one per layer.
LAYER_TYPES = {"gdn": 0, "swa": 1, "tidepool": 2}

#: V3's Keel names, for V4.1's Tidepool layers.
_KEEL = {"keel.init_slots": "keel_slots", "keel.read_q.weight": "keel_read_q.weight",
         "keel.read_k.weight": "keel_read_k.weight", "keel.read_v.weight": "keel_read_v.weight",
         "keel.read_o.weight": "keel_read_o.weight", "keel.write_q.weight": "keel_write_q.weight",
         "keel.write_k.weight": "keel_write_k.weight", "keel.write_v.weight": "keel_write_v.weight",
         "keel.persist.weight": "keel_persist.weight", "keel.persist.bias": "keel_persist.bias",
         "keel.gate.weight": "keel_gate.weight", "keel.gate.bias": "keel_gate.bias",
         "keel.norm.weight": "keel_state_norm.weight", "mem_norm.weight": "keel_norm.weight",
         "mem_gate": "res_gate2", "mixer.salience": "tp_salience", "mixer.gamma": "tp_gamma"}
_GLOBAL = {"inject_norm.weight": "inject_norm.weight", "inject_scale": "inject_scale",
           "loop_embed.weight": "loop_embd"}

GGUF_ARCH = "hnx0xv4-1"

_FIXED = {"embed.weight": "token_embd.weight", "norm_out.weight": "output_norm.weight",
          "lm_head.weight": "output.weight"}
_BACK = {v: k for k, v in _FIXED.items()}
#: Kept in float32 whatever the outtype: element-wise or small.
_F32 = ("gamma", "salience", "mem_gate", "inject_scale", "init_slots", "A_log", "dt_bias", "conv.weight",
        "ssm_a", "ssm_dt.bias", "ssm_conv1d.weight", "engram_conv.weight", "tp_gamma", "tp_salience",
        "res_gate2", "keel_slots")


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


def gguf_tensors(state: dict[str, Any], config: Any) -> dict[str, Any]:
    """GGUF tensor name -> float32 numpy array, in format 2's layout."""
    import torch

    from .hnx0xv4_gguf import gguf_tensors as v4_tensors

    state = _strip_prefix(dict(state))
    out, _unused = v4_tensors(state, config)
    for i, kind in enumerate(config.layer_kinds()):
        if kind != "tidepool":
            continue
        for ours, theirs in _KEEL.items():
            key = f"blocks.{i}.{ours}"
            if key not in state:
                raise GGUFExportError(f"The weights do not match the config: missing {key}")
            out[f"blk.{i}.{theirs}"] = torch.as_tensor(state[key]).detach().float().cpu().contiguous().numpy()
    for ours, theirs in _GLOBAL.items():
        if ours not in state:
            raise GGUFExportError(f"The weights do not match the config: missing {ours}")
        out[theirs] = torch.as_tensor(state[ours]).detach().float().cpu().contiguous().numpy()
    return out


def torch_arrays(read: Any, shapes: dict[str, tuple[int, ...]], config: Any) -> dict[str, Any]:
    """The model's float parameters from a format-2 file.

    *read(name)* returns a tensor's values as a flat float32 array (PyTorch
    order); *shapes* is the model's ``{state key: shape}``. Undoes what
    :func:`gguf_tensors` stacked or transformed.
    """
    import numpy as np

    def r(name: str, shape: tuple[int, ...]) -> Any:
        return np.asarray(read(name), dtype=np.float32).reshape(shape)

    out: dict[str, Any] = {}

    def put(key: str, name: str) -> None:
        if key in shapes:
            out[key] = r(name, shapes[key])

    put("embed.weight", "token_embd.weight")
    put("norm_out.weight", "output_norm.weight")
    if not config.tie_embeddings:
        put("lm_head.weight", "output.weight")
    for ours, theirs in _GLOBAL.items():
        put(ours, theirs)
    inner = int(config.n_heads) * int(config.head_dim)
    K = int(config.conv_size)
    d = int(config.d_model)
    for i, kind in enumerate(config.layer_kinds()):
        p, b = f"blocks.{i}.", f"blk.{i}."
        put(p + "mix_norm.weight", b + "attn_norm.weight")
        put(p + "ffn_norm.weight", b + "ffn_norm.weight")
        m = p + "mixer."
        if kind == "gdn":
            qkv = r(b + "attn_qkv.weight", (3 * inner, d))
            conv = r(b + "ssm_conv1d.weight", (3 * inner, K))
            for j, x in enumerate("qkv"):
                out[m + f"{x}_proj.weight"] = qkv[j * inner:(j + 1) * inner]
                out[m + f"{x}_conv.conv.weight"] = conv[j * inner:(j + 1) * inner].reshape(shapes[m + f"{x}_conv.conv.weight"])
            for ours, theirs in (("erase_proj.weight", "ssm_erase.weight"), ("write_proj.weight", "ssm_write.weight"),
                                 ("decay_proj.weight", "ssm_alpha.weight"), ("dt_bias", "ssm_dt.bias"),
                                 ("gate_proj.weight", "attn_gate.weight"), ("o_norm.weight", "ssm_norm.weight"),
                                 ("o_proj.weight", "ssm_out.weight")):
                put(m + ours, b + theirs)
            out[m + "A_log"] = np.log(-r(b + "ssm_a", shapes[m + "A_log"]))
        else:
            for ours, theirs in (("q_proj", "attn_q"), ("k_proj", "attn_k"), ("v_proj", "attn_v"),
                                 ("o_proj", "attn_output")):
                put(m + ours + ".weight", b + theirs + ".weight")
            if kind == "tidepool":
                for ours, theirs in _KEEL.items():
                    put(p + ours, b + theirs)
        f = p + "ffn."
        if config.n_experts:
            E = int(config.n_experts)
            put(f + "router.weight", b + "ffn_gate_inp.weight")
            for ours, theirs in (("gate_proj", "gate"), ("up_proj", "up"), ("down_proj", "down")):
                one = shapes[f + f"experts.0.{ours}.weight"]
                stack = r(b + f"ffn_{theirs}_exps.weight", (E, *one))
                for e in range(E):
                    out[f + f"experts.{e}.{ours}.weight"] = stack[e]
            S = int(config.n_shared_experts)
            if S:
                g = shapes[f + "shared.0.gate_proj.weight"]          # (ff, d)
                gate = r(b + "ffn_gate_shexp.weight", (S * g[0], g[1]))
                up = r(b + "ffn_up_shexp.weight", (S * g[0], g[1]))
                down = r(b + "ffn_down_shexp.weight", (g[1], S * g[0]))
                for s_ in range(S):
                    rows = slice(s_ * g[0], (s_ + 1) * g[0])
                    out[f + f"shared.{s_}.gate_proj.weight"] = gate[rows]
                    out[f + f"shared.{s_}.up_proj.weight"] = up[rows]
                    out[f + f"shared.{s_}.down_proj.weight"] = down[:, rows]
        else:
            for x in ("gate", "up", "down"):
                put(f + f"{x}_proj.weight", b + f"ffn_{x}.weight")
        e = p + "engram."
        if e + "table.weight" in shapes:
            put(e + "table.weight", b + "engram_table.weight")
            put(e + "key_proj.weight", b + "engram_key.weight")
            put(e + "value_proj.weight", b + "engram_value.weight")
            for norm in ("h", "k", "v"):
                put(e + f"{norm}_norm.weight", b + f"engram_{norm}_norm.weight")
            put(e + "conv.conv.weight", b + "engram_conv.weight")
    return out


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
    if int(getattr(config, "max_summaries", 0) or 0):
        raise GGUFExportError("max_summaries is not supported in a GGUF yet (the llama.cpp fork keeps "
                              "every summary); serve this model through PyTorch.")
    state = _strip_prefix(dict(state_dict))
    buffers: dict[str, list[int]] = {}
    for key, value in state.items():
        t = torch.as_tensor(value).detach().cpu()
        if not t.is_floating_point():
            buffers[key] = [int(x) for x in t.reshape(-1).tolist()]
    floats = gguf_tensors(state, config)
    from .hnx0xv4_gguf import _engram_metadata

    engram = _engram_metadata(state, config)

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
    w.add_feed_forward_length(int(config.d_ff))
    w.add_head_count(int(config.attn_heads))
    w.add_head_count_kv(int(config.n_kv_heads))
    w.add_key_length(int(config.attn_head_dim))
    w.add_value_length(int(config.attn_head_dim))
    w.add_rope_freq_base(float(config.rope_theta))
    w.add_layer_norm_rms_eps(float(config.norm_eps))
    w.add_sliding_window(int(config.window))
    w.add_vocab_size(n_vocab)
    V = gguf.GGUFValueType
    w.add_rope_dimension_count(int(config.attn_head_dim))
    w.add_uint32(f"{arch}.format", FORMAT)
    w.add_key_value(f"{arch}.layer_kinds", list(kinds), V.ARRAY, sub_type=V.STRING)
    w.add_key_value(f"{arch}.layer_types", [LAYER_TYPES[k] for k in kinds], V.ARRAY, sub_type=V.UINT32)
    w.add_uint32(f"{arch}.n_loops", int(config.n_loops))
    w.add_float32(f"{arch}.kv_bits", float(config.kv_bits))
    w.add_uint32(f"{arch}.tidepool.chunk", int(config.tide_chunk))
    w.add_uint32(f"{arch}.keel.slots", int(config.n_slots))
    w.add_uint32(f"{arch}.keel.slot_dim", int(config.slot_dim))
    w.add_uint32(f"{arch}.loop.prelude", int(config.n_prelude))
    w.add_uint32(f"{arch}.loop.core", int(config.n_core))
    w.add_uint32(f"{arch}.loop.coda", int(config.n_coda))
    w.add_uint32(f"{arch}.loop.count", int(config.n_loops))
    w.add_uint32(f"{arch}.loop.max", int(config.max_loops))
    w.add_ssm_conv_kernel(int(config.conv_size))
    w.add_ssm_state_size(int(config.head_dim))
    w.add_ssm_group_count(int(config.n_heads))
    w.add_ssm_time_step_rank(int(config.n_heads))
    w.add_ssm_inner_size(int(config.n_heads) * int(config.head_dim))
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
        A = V.ARRAY
        w.add_key_value(f"{arch}.engram.layers", engram["layers"], A, sub_type=V.UINT32)
        w.add_key_value(f"{arch}.engram.orders", list(config.ngram_orders), A, sub_type=V.UINT32)
        w.add_uint32(f"{arch}.engram.heads", int(config.ngram_heads))
        w.add_uint32(f"{arch}.engram.head_dim", int(config.head_size()))
        w.add_key_value(f"{arch}.engram.table_sizes", engram["sizes"], A, sub_type=V.UINT32)
        w.add_key_value(f"{arch}.engram.multipliers", engram["multipliers"], A, sub_type=V.INT64)
        w.add_key_value(f"{arch}.engram.compress", engram["compress"], A, sub_type=V.INT32)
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
