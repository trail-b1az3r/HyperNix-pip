#!/usr/bin/env python3
"""Draw how HyperNix's architecture grew, from Qwen2 to 0xV4, as one scrolling HTML page.

Every architecture is built at every preset on PyTorch's ``meta`` device (no
memory, no weights) and read layer by layer, so the numbers on the page come
from the model code. Run this again when a model changes:

    python scripts/render_arch_lineage.py      # writes wiki/architecture/HyperNix-Lineage.html

The Qwen2 baseline has no presets of its own, so it is built at 0xV2's sizes
in Qwen2's shape (``ARCH_PRESETS["qwen2"]``): a bias on q/k/v, full attention
on every layer, RoPE base 1,000,000, tied embeddings.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import warnings
from pathlib import Path
from typing import Any

import torch

from hypernix.models import hnx0xv3 as v3
from hypernix.models import hnx0xv3_2 as v32
from hypernix.models import hnx0xv3_3 as v33
from hypernix.models import hnx0xv4 as v4
from hypernix.training import brewer
from hypernix.training.train import HyperNixConfig, HyperNixModel

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "wiki" / "architecture" / "HyperNix-Lineage.html"

_spec = importlib.util.spec_from_file_location("render_arch_diagrams", ROOT / "scripts" / "render_arch_diagrams.py")
assert _spec and _spec.loader
rad = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rad)
count, part = rad.count, rad.part

CONTEXT = 8192          # tokens: where every architecture's decode cache is compared
BF16 = 2

# The page's preset buttons, in size order. micro is 33m under another name.
PRESETS = ["cpu-nano", "cpu-tiny", "cpu-small", "33m", "small", "medium", "large", "xl", "gtx1080"]
DEFAULT = "small"


def stack_entry(kind: str, label: str, parts: list[dict[str, Any]], *, shared: bool = False,
                memory: bool = False, group: str = "Blocks") -> dict[str, Any]:
    return {"k": kind, "l": label, "g": group, "s": shared, "m": memory,
            "p": [[p["kind"], p["params"]] for p in parts if p["params"]], "n": sum(p["params"] for p in parts)}


def ends(embed: int, vocab: int, d: int, tied: bool, head: int) -> dict[str, Any]:
    return {"embed": embed, "head": head, "vocab": vocab, "width": d, "tied": tied}


# ---------------------------------------------------------------------------
# Qwen2 baseline and 0xV2: dense decoders
# ---------------------------------------------------------------------------

def _v2_config(name: str) -> brewer.BrewerConfig:
    return brewer._PRESET_MAP[name]()


def describe_qwen2(name: str) -> dict[str, Any]:
    b = _v2_config(name)
    cfg = HyperNixConfig(vocab_size=b.vocab_size, hidden_size=b.d_model, intermediate_size=b.d_ff,
                         num_hidden_layers=b.n_layers, num_attention_heads=b.n_heads,
                         num_key_value_heads=b.n_kv_heads, max_position_embeddings=32768,
                         rope_theta=1_000_000.0, rms_norm_eps=1e-6, tie_word_embeddings=True,
                         attention_bias=True, model_type="qwen2", rope_style="half-rotate")
    with torch.device("meta"):
        m = HyperNixModel(cfg)
    hd = b.d_model // b.n_heads
    stack, anatomy = [], None
    for i, layer in enumerate(m.layers):
        a = layer.self_attn
        bias = sum(x.bias.numel() for x in (a.q_proj, a.k_proj, a.v_proj) if x.bias is not None)
        parts = [part("Full attention", "attn", count(layer.input_layernorm, a),
                      f"{b.n_heads} query heads, {b.n_kv_heads} KV heads × {hd}; causal over every earlier token; "
                      f"RoPE base 1,000,000; q/k/v carry a bias ({bias:,} of these parameters)"),
                 part("SwiGLU feed-forward", "ffn", count(layer.post_attention_layernorm, layer.mlp),
                      f"{b.d_model}→{b.d_ff}→{b.d_model}")]
        anatomy = anatomy or parts
        stack.append(stack_entry("attn", f"Layer {i + 1}: full attention", parts))
    cache = b.n_layers * CONTEXT * 2 * b.n_kv_heads * hd * BF16
    return {"params": count(m), "active": count(m), "ends": ends(count(m.embed_tokens), b.vocab_size, b.d_model, True, 0),
            "stack": stack, "anatomy": anatomy, "cache": cache, "full": cache, "unique": b.n_layers,
            "facts": [("width", f"{b.d_model:,}"), ("layers", b.n_layers), ("heads", f"{b.n_heads} q / {b.n_kv_heads} kv"),
                      ("feed-forward", f"{b.d_ff:,}"), ("attention", "full, every layer"), ("RoPE base", "1,000,000")]}


def describe_v2(name: str) -> dict[str, Any]:
    cfg = _v2_config(name)
    with torch.device("meta"):
        m = brewer.BrewerModel(cfg)
    hd = cfg.d_model // cfg.n_heads
    stack, cache = [], 0
    kinds: dict[str, dict[str, Any]] = {}
    for i, blk in enumerate(m.blocks):
        swa = blk.attn.use_sliding_window
        attn = part("Sliding-window attention" if swa else "Full attention", "swa" if swa else "attn",
                    count(blk.norm1, blk.attn),
                    f"{cfg.n_heads} query heads, {cfg.n_kv_heads} KV heads × {hd}, "
                    + (f"over the last {cfg.sliding_window_size:,} tokens" if swa else "causal over every earlier token")
                    + f"; RoPE base {cfg.rope_theta:,.0f}; no bias")
        ffn = part("SwiGLU feed-forward", "ffn", count(blk.norm2, blk.ffn), f"{cfg.d_model}→{cfg.d_ff}→{cfg.d_model}")
        kinds.setdefault(attn["name"], attn)
        stack.append(stack_entry("swa" if swa else "attn", f"Layer {i + 1}: " + ("sliding window" if swa else "full attention"),
                                 [attn, ffn]))
        cache += (min(CONTEXT, cfg.sliding_window_size) if swa else CONTEXT) * 2 * cfg.n_kv_heads * hd * BF16
    anatomy = list(kinds.values()) + [ffn]
    full = cfg.n_layers * CONTEXT * 2 * cfg.n_kv_heads * hd * BF16
    sliding = sum(blk.attn.use_sliding_window for blk in m.blocks)
    return {"params": count(m), "active": count(m), "ends": ends(count(m.embed), cfg.vocab_size, cfg.d_model, cfg.tie_embeddings, 0),
            "stack": stack, "anatomy": anatomy, "cache": cache, "full": full, "unique": cfg.n_layers,
            "facts": [("width", f"{cfg.d_model:,}"), ("layers", f"{cfg.n_layers} ({sliding} sliding)"),
                      ("heads", f"{cfg.n_heads} q / {cfg.n_kv_heads} kv"), ("feed-forward", f"{cfg.d_ff:,}"),
                      ("context", f"{cfg.max_seq_len:,}"), ("window", f"{cfg.sliding_window_size:,}" if sliding else "off"),
                      ("RoPE base", f"{cfg.rope_theta:,.0f}")]}


# ---------------------------------------------------------------------------
# 0xV3, 0xV3-2, 0xV3-3: Tidepool + Keel, then looped, then a compact cache
# ---------------------------------------------------------------------------

def _v3_cache(cfg: Any) -> tuple[int, int]:
    """bf16 bytes at CONTEXT, as V3's ``estimates`` counts them, and a full fp16 cache."""
    sites = cfg.n_layers
    cache = (sites * cfg.cache_entries(CONTEXT) * 2 * cfg.n_kv_heads * cfg.head_dim * BF16
             + sites * cfg.n_slots * cfg.slot_dim * 4)
    return cache, sites * CONTEXT * 2 * cfg.n_kv_heads * cfg.head_dim * BF16


def _v3_facts(cfg: Any) -> list[tuple[str, Any]]:
    return [("width", f"{cfg.d_model:,}"), ("heads", f"{cfg.n_heads} q / {cfg.n_kv_heads} kv × {cfg.head_dim}"),
            ("feed-forward", f"{cfg.d_ff:,}" + (f" × {cfg.n_experts} experts, {cfg.experts_active} active" if cfg.n_experts else "")),
            ("context", f"{cfg.max_seq_len:,}"), ("window / chunk", f"{cfg.window} / {cfg.chunk}"),
            ("Keel slots", f"{cfg.n_slots} × {cfg.slot_dim}")]


def describe_v3(name: str) -> dict[str, Any]:
    cfg = v3.preset(name)
    with torch.device("meta"):
        m = v3.HyperNix0xV3Model(cfg)
    stack = []
    for i, blk in enumerate(m.blocks):
        parts = rad.v33_block_parts(cfg, None, blk)
        stack.append(stack_entry("tidepool", f"Block {i + 1}", parts))
    cache, full = _v3_cache(cfg)
    return {"params": count(m), "active": cfg.active_params(),
            "ends": ends(count(m.embed), cfg.vocab_size, cfg.d_model, cfg.tie_embeddings, 0 if cfg.tie_embeddings else count(m.lm_head)),
            "stack": stack, "anatomy": rad.v33_block_parts(cfg, None, m.blocks[0]), "cache": cache, "full": full,
            "unique": cfg.n_layers, "facts": [("layers", cfg.n_layers)] + _v3_facts(cfg)}


def _looped(cfg: Any, m: Any) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    stack = []
    for i, g in enumerate(m.prelude):
        stack.append(stack_entry("prelude", f"Prelude {i + 1}", rad.v33_block_parts(cfg, g, g.block), group="Prelude"))
    for p in range(cfg.n_loops):
        for i, g in enumerate(m.core):
            stack.append(stack_entry("core", f"Core {i + 1}, pass {p + 1} of {cfg.n_loops}",
                                     rad.v33_block_parts(cfg, g, g.block), shared=p > 0, group="Core"))
    for i, g in enumerate(m.coda):
        stack.append(stack_entry("coda", f"Coda {i + 1}", rad.v33_block_parts(cfg, g, g.block), group="Coda"))
    anatomy = rad.v33_block_parts(cfg, m.core[0], m.core[0].block)
    anatomy.append(part("Re-injection", "gate", count(m.inject_norm, m.inject_scale, m.loop_embed),
                        f"before each core pass: h ← h + α ⊙ RMSNorm(prelude output) + one of {cfg.max_loops} pass embeddings"))
    if m.tool is not None:
        tparts = rad.v33_block_parts(cfg, None, m.tool) + [part("Tool gate", "gate", count(m.tool_gate), "per token")]
        stack.append(stack_entry("tool", "Tool-calling block", tparts, group="Tool"))
        anatomy.append(part("Tool layer", "tool", count(m.tool, m.tool_gate),
                            f"one more block after the coda; skipped when no token's gate reaches {cfg.tool_threshold}"))
    return stack, anatomy


def _looped_facts(cfg: Any, tool: bool) -> list[tuple[str, Any]]:
    return ([("unique blocks", f"{cfg.n_prelude} + {cfg.n_core} + {cfg.n_coda}" + (" + tool" if tool else "")),
             ("depth run", cfg.effective_depth()), ("core passes", f"{cfg.n_loops} (up to {cfg.max_loops})")]
            + _v3_facts(cfg))


def describe_v32(name: str) -> dict[str, Any]:
    cfg = v32.preset(name)
    with torch.device("meta"):
        m = v32.HyperNix0xV32Model(cfg)
    stack, anatomy = _looped(cfg, m)
    cache, full = _v3_cache(cfg)
    return {"params": count(m), "active": cfg.active_params(),
            "ends": ends(count(m.embed), cfg.vocab_size, cfg.d_model, cfg.tie_embeddings, 0 if cfg.tie_embeddings else count(m.lm_head)),
            "stack": stack, "anatomy": anatomy, "cache": cache, "full": full, "unique": cfg.unique_blocks,
            "facts": _looped_facts(cfg, m.tool is not None)}


def describe_v33(name: str) -> dict[str, Any]:
    cfg = v33.preset(name)
    with torch.device("meta"):
        m = v33.HyperNix0xV33Model(cfg)
    stack, anatomy = _looped(cfg, m)
    cb = cfg.cache_bytes(CONTEXT)
    store = ("lossless" if not cfg.kv_bits
             else f"newest {cfg.kv_recent} exact, older keys/values at {cfg.kv_bits:g} bits")
    anatomy.append(part("Compact cache", "cache", 0, f"TurboQuant: {store}; Keel slots stay exact"))
    facts = _looped_facts(cfg, m.tool is not None)
    facts.insert(3, ("KV cache", "lossless" if not cfg.kv_bits else f"{cfg.kv_bits:g}-bit TurboQuant"))
    return {"params": count(m), "active": cfg.active_params(),
            "ends": ends(count(m.embed), cfg.vocab_size, cfg.d_model, cfg.tie_embeddings, 0 if cfg.tie_embeddings else count(m.lm_head)),
            "stack": stack, "anatomy": anatomy, "cache": cb["compact"], "full": cb["fp16_full"],
            "unique": cfg.unique_blocks, "facts": facts}


# ---------------------------------------------------------------------------
# 0xV4 and 0xV4-MoE: Gated DeltaNet-2, sliding window, Engram memory
# ---------------------------------------------------------------------------

def describe_v4(name: str, moe: bool) -> dict[str, Any]:
    cfg = v4.preset_moe(name) if moe else v4.preset(name)
    d = rad.describe_v4(name, moe)
    with torch.device("meta"):
        m = v4.HyperNix0xV4Model(cfg)
    stack, anatomy, seen = [], [], set()
    for layer in d["layers"]:
        if not layer.get("depth"):
            continue
        kind = "gdn" if layer["role"] == "gdn" else "swa"
        stack.append(stack_entry(kind, layer["label"], layer["parts"], memory=layer.get("memory", False),
                                 group=layer["group"]))
        for p in layer["parts"]:
            if p["name"] not in seen:
                seen.add(p["name"])
                anatomy.append(p)
    cache = full = 0
    for kind in cfg.layer_kinds():
        if kind == "gdn":
            cache += cfg.n_heads * cfg.head_dim * cfg.head_dim * 4
        else:
            cache += min(CONTEXT, cfg.window) * 2 * cfg.n_kv_heads * cfg.attn_head_dim * BF16
        full += CONTEXT * 2 * cfg.n_kv_heads * cfg.attn_head_dim * BF16
    kinds = cfg.layer_kinds()
    facts = [("width", f"{cfg.d_model:,}"), ("layers", f"{kinds.count('gdn')} DeltaNet-2 + {kinds.count('attn')} attention"),
             ("DeltaNet heads", f"{cfg.n_heads} × {cfg.head_dim}"),
             ("attention heads", f"{cfg.attn_heads} q / {cfg.n_kv_heads} kv × {cfg.attn_head_dim}"),
             ("context / window", f"{cfg.max_seq_len:,} / {cfg.window:,}"),
             ("memory at", ", ".join(f"layer {i + 1}" for i in cfg.engram_layers())),
             ("memory rows", f"{cfg.engram_rows():,} per table")]
    if moe:
        facts.append(("experts", f"{cfg.n_shared_experts} shared + {cfg.experts_active} of {cfg.n_experts} routed"))
    else:
        facts.append(("feed-forward", f"{cfg.d_ff:,}"))
    return {"params": count(m), "active": cfg.active_params(),
            "ends": ends(count(m.embed), cfg.vocab_size, cfg.d_model, True, 0),
            "stack": stack, "anatomy": anatomy, "cache": cache, "full": full, "unique": cfg.n_layers, "facts": facts}


# ---------------------------------------------------------------------------
# The story: one section per change
# ---------------------------------------------------------------------------

ARCHS: list[dict[str, Any]] = [
    {"id": "qwen2", "name": "Qwen2", "tag": "the starting point", "presets": list(brewer._PRESET_MAP),
     "build": describe_qwen2, "doc": None,
     "lede": "A dense decoder in Qwen2's shape, which HyperNix loads natively. Every layer runs full causal "
             "attention and then a SwiGLU feed-forward, so the cache grows by every token on every layer. "
             "It is drawn at 0xV2's sizes so the next step changes one thing at a time.",
     "changes": ["Full attention on every layer", "A bias on the q, k and v projections",
                 "RoPE base 1,000,000; input and output embeddings tied"]},
    {"id": "v2", "name": "HyperNix 0xV2", "tag": "brewer", "presets": list(brewer._PRESET_MAP),
     "build": describe_v2, "doc": "Architectures",
     "lede": "HyperNix's own decoder, trained by brewer. The layers keep their size, but every odd layer now "
             "attends only to a sliding window, which halves the full-attention cache at long contexts.",
     "changes": ["Sliding-window attention on every odd layer", "The q/k/v bias is gone",
                 "RoPE base 500,000 and a longer context"]},
    {"id": "v3", "name": "HyperNix 0xV3", "tag": "Tidepool and Keel", "presets": list(v3.PRESETS),
     "build": describe_v3, "doc": "HyperNix0xV3",
     "lede": "Each block gains a second mixer. Tidepool attention reads a short causal window plus one "
             "salience-pooled summary per earlier chunk, and the Keel state is a small set of memory slots that "
             "every token reads and each finished chunk writes. The cache stops growing with every token.",
     "changes": ["Tidepool attention: a window plus pooled chunk summaries", "Keel state: gated memory slots",
                 "Per-channel gates on both mixers; an optional mixture of experts"]},
    {"id": "v3-2", "name": "HyperNix 0xV3-2", "tag": "looped", "presets": list(v32.PRESETS),
     "build": describe_v32, "doc": "HyperNix0xV3-2",
     "lede": "The same blocks, arranged as a prelude, a core that runs several times with shared weights, "
             "and a coda. Depth grows while the parameter count shrinks, and a tool-calling block waits at the end.",
     "changes": ["A core run several passes with the same weights", "Re-injection and a pass embedding before each pass",
                 "Skip gates per block and a gated tool layer"]},
    {"id": "v3-3", "name": "HyperNix 0xV3-3", "tag": "compact cache", "presets": list(v33.PRESETS),
     "build": describe_v33, "doc": "HyperNix0xV3-3",
     "lede": "V3-2's weights, unchanged. What changes is what decoding keeps: the newest keys and values stay "
             "exact and older ones are stored by TurboQuant at about 3 bits, so the same model fits a much longer "
             "conversation in memory.",
     "changes": ["TurboQuant keys and values in the window and the summaries", "The newest tokens per layer kept exact",
                 "Quantization-aware training on a share of steps"]},
    {"id": "v4", "name": "HyperNix 0xV4", "tag": "DeltaNet and Engram", "presets": list(v4.PRESETS),
     "build": lambda n: describe_v4(n, False), "doc": "HyperNix0xV4",
     "lede": "A new backbone. Gated DeltaNet-2 layers carry a fixed-size state per head, sliding-window "
             "attention runs on every second layer, and an Engram n-gram memory sits at an early and a middle layer. "
             "Its own tokenizer, hnx47847, replaces the 32,000-token vocabulary.",
     "changes": ["Gated DeltaNet-2: a constant-size state instead of a growing cache",
                 "Sliding-window attention on every second layer",
                 "Engram n-gram memory tables that grow with the model"]},
    {"id": "v4-moe", "name": "HyperNix 0xV4-MoE", "tag": "experts", "presets": list(v4.MOE_PRESETS),
     "build": lambda n: describe_v4(n, True), "doc": "HyperNix0xV4",
     "lede": "V4 with every feed-forward a mixture of experts: always-on shared experts plus routed ones chosen "
             "per token. A quarter of the sparse budget goes to the n-gram memory, so parameters grow much faster "
             "than the work done per token.",
     "changes": ["Shared experts plus top-k routed experts in every layer", "Memory's share of the sparse budget set to a quarter",
                 "Active parameters per token far below the total"]},
]


def build() -> dict[str, Any]:
    archs = []
    for a in ARCHS:
        presets = {}
        for name in PRESETS:
            if name in a["presets"]:
                presets[name] = a["build"](name)
        archs.append({k: a[k] for k in ("id", "name", "tag", "lede", "changes", "doc")} | {"presets": presets})
    return {"context": CONTEXT, "default": DEFAULT, "order": PRESETS, "archs": archs}


TEMPLATE = Path(__file__).with_name("arch_lineage.template.html")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        data = build()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    html = TEMPLATE.read_text(encoding="utf-8").replace("__DATA__", json.dumps(data, separators=(",", ":")))
    args.out.write_text(html, encoding="utf-8")
    print(f"wrote {args.out.relative_to(ROOT) if args.out.is_relative_to(ROOT) else args.out}")


if __name__ == "__main__":
    main()
