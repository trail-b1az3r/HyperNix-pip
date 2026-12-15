#!/usr/bin/env python3
"""Draw HyperNix0xV3-3, HyperNix0xV4, V4-MoE, V4.1 and V4.1-MoE layer by layer, as HTML.

Every preset of each model is built on the ``meta`` device (no memory, no
weights) and read layer by layer: what each layer holds, its parameters, and
what it keeps while decoding. The numbers come from the model code, so the
pages stay true when it changes: run this again.

    python scripts/render_arch_diagrams.py            # writes wiki/architecture/
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch
from torch import nn

from hypernix.models import hnx0xv3_3 as v33
from hypernix.models import hnx0xv4 as v4
from hypernix.models import hnx0xv4_1 as v41

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "wiki" / "architecture"


def count(*modules: Any) -> int:
    """Parameters of modules or tensors, each counted once."""
    seen: set[int] = set()
    total = 0
    for m in modules:
        if m is None:
            continue
        params = [m] if isinstance(m, torch.Tensor) else list(m.parameters())
        for p in params:
            if id(p) not in seen:
                seen.add(id(p))
                total += p.numel()
    return total


def part(name: str, kind: str, params: int, desc: str) -> dict[str, Any]:
    return {"name": name, "kind": kind, "params": params, "desc": desc}


# ---------------------------------------------------------------------------
# HyperNix0xV3-3
# ---------------------------------------------------------------------------

def v33_block_parts(cfg: Any, gated: Any | None, block: Any) -> list[dict[str, Any]]:
    kv = cfg.n_kv_heads * (cfg.d_model // cfg.n_heads)
    parts = [
        part("Tidepool attention", "tidepool", count(block.norm1, block.tidepool, block.gate1),
             f"{cfg.n_heads} query heads, {cfg.n_kv_heads} KV heads (q {cfg.d_model}→{cfg.d_model}, "
             f"k/v {cfg.d_model}→{kv}); a causal window of {cfg.window} tokens plus one salience-pooled "
             f"summary per earlier chunk of {cfg.chunk}; RoPE"),
        part("Keel state", "keel", count(block.norm2, block.keel, block.gate2),
             f"{cfg.n_slots} memory slots × {cfg.slot_dim}: every token reads them by attention; "
             f"each finished chunk writes to them through a gate"),
    ]
    if isinstance(block.ffn, nn.Module) and hasattr(block.ffn, "experts"):
        parts.append(part("Mixture of experts", "moe", count(block.norm3, block.ffn),
                          f"{cfg.n_experts} experts, {cfg.experts_active} routed per token"))
    else:
        parts.append(part("SwiGLU feed-forward", "ffn", count(block.norm3, block.ffn),
                          f"{cfg.d_model}→{cfg.d_ff}→{cfg.d_model}"))
    if gated is not None:
        parts.append(part("Skip gate", "gate", count(gated.skip),
                          "σ(w·mean(x) + b), started on; below skip_threshold the block is not run"))
    return parts


def v33_cache(cfg: Any) -> str:
    if not cfg.kv_bits:
        store = "all exact (kv_bits = 0: lossless)"
    else:
        store = f"newest {cfg.kv_recent} exact, older ones TurboQuant at {cfg.kv_bits:g} bits ({cfg.kv_key_quant} keys)"
    return (f"Window: the last {cfg.window - 1} keys/values, {store}. Chunk summaries: one per {cfg.chunk} tokens"
            f"{'' if not cfg.max_summaries else f', at most {cfg.max_summaries} per query head'}. "
            f"Keel: {cfg.n_slots}×{cfg.slot_dim} slots, exact.")


def describe_v33(name: str) -> dict[str, Any]:
    cfg = v33.preset(name)
    with torch.device("meta"):
        m = v33.HyperNix0xV33Model(cfg)
    layers: list[dict[str, Any]] = []
    cache = v33_cache(cfg)
    layers.append({"group": "Input", "label": "Token embedding", "role": "embed", "params": count(m.embed),
                   "parts": [part("Embedding", "embed", count(m.embed),
                                  f"{cfg.vocab_size:,} tokens × {cfg.d_model}"
                                  + (", tied to the output head" if cfg.tie_embeddings else ""))]})
    depth = 0
    for i, g in enumerate(m.prelude):
        depth += 1
        layers.append({"group": "Prelude", "label": f"Prelude block {i + 1}", "role": "prelude", "depth": depth,
                       "params": count(g), "parts": v33_block_parts(cfg, g, g.block), "cache": cache})
    inject = count(m.inject_norm, m.inject_scale)
    for p in range(cfg.n_loops):
        group = f"Core, pass {p + 1} of {cfg.n_loops}"
        layers.append({"group": group, "label": "Re-inject the prelude's output", "role": "inject",
                       "params": (inject + m.loop_embed.weight.shape[1]) if p == 0 else 0,
                       "note": "h ← h + α ⊙ RMSNorm(e) + loop_embed[pass]" + ("" if p == 0 else " (same α; this pass's embedding row)"),
                       "parts": [part("Injection", "gate", inject if p == 0 else 0,
                                      "α per channel (starts at 0.1) scales the prelude's normalised output"),
                                 part("Pass embedding", "embed", m.loop_embed.weight.shape[1] if p == 0 else 0,
                                      f"one row per pass, up to {cfg.max_loops} passes")]})
        for i, g in enumerate(m.core):
            depth += 1
            layers.append({"group": group, "label": f"Core block {i + 1}", "role": "core", "depth": depth,
                           "params": count(g) if p == 0 else 0, "shared": p > 0,
                           "note": None if p == 0 else "the same weights as pass 1; its own cache",
                           "parts": v33_block_parts(cfg, g, g.block), "cache": cache})
    for i, g in enumerate(m.coda):
        depth += 1
        layers.append({"group": "Coda", "label": f"Coda block {i + 1}", "role": "coda", "depth": depth,
                       "params": count(g), "parts": v33_block_parts(cfg, g, g.block), "cache": cache})
    if m.tool is not None:
        depth += 1
        tparts = v33_block_parts(cfg, None, m.tool)
        tparts.append(part("Tool gate", "gate", count(m.tool_gate),
                           f"per token; the layer is skipped when no token reaches {cfg.tool_threshold}"))
        layers.append({"group": "Tool layer", "label": "Tool-calling block", "role": "tool", "depth": depth,
                       "params": count(m.tool, m.tool_gate), "parts": tparts, "cache": cache})
    layers.append({"group": "Output", "label": "Norm and LM head", "role": "head",
                   "params": count(m.norm_out) + (0 if cfg.tie_embeddings else count(m.lm_head)),
                   "parts": [part("RMSNorm", "norm", count(m.norm_out), f"{cfg.d_model}"),
                             part("LM head", "embed", 0 if cfg.tie_embeddings else count(m.lm_head),
                                  f"{cfg.d_model}→{cfg.vocab_size:,}" + (" (the embedding, tied)" if cfg.tie_embeddings else ""))]})
    total = count(m)
    return {"preset": name, "params": total, "active": cfg.active_params(),
            "facts": [("width", cfg.d_model), ("heads", f"{cfg.n_heads} q / {cfg.n_kv_heads} kv"),
                      ("unique blocks", f"{cfg.n_prelude} + {cfg.n_core} + {cfg.n_coda}" + (" + tool" if m.tool is not None else "")),
                      ("depth run", depth), ("passes", f"{cfg.n_loops} (up to {cfg.max_loops})"),
                      ("context", f"{cfg.max_seq_len:,}"), ("window / chunk", f"{cfg.window} / {cfg.chunk}"),
                      ("cache", "lossless" if not cfg.kv_bits else f"{cfg.kv_bits:g}-bit TurboQuant"),
                      ("precision", cfg.precision)],
            "layers": layers}


# ---------------------------------------------------------------------------
# HyperNix0xV4 and V4-MoE
# ---------------------------------------------------------------------------

def describe_v4(name: str, moe: bool) -> dict[str, Any]:
    cfg = v4.preset_moe(name) if moe else v4.preset(name)
    with torch.device("meta"):
        m = v4.HyperNix0xV4Model(cfg)
    rows = cfg.engram_rows()
    layers: list[dict[str, Any]] = []
    layers.append({"group": "Input", "label": "Token embedding", "role": "embed", "params": count(m.embed),
                   "parts": [part("Embedding", "embed", count(m.embed),
                                  f"hnx47847: {cfg.vocab_size:,} tokens × {cfg.d_model}, tied to the output head")]})
    for i, b in enumerate(m.blocks):
        parts = []
        if b.engram is not None:
            parts.append(part("Engram n-gram memory", "engram", count(b.engram),
                              f"{len(cfg.ngram_orders)} orders ({', '.join(map(str, cfg.ngram_orders))}-grams) × "
                              f"{cfg.ngram_heads} hash heads, {rows:,} rows each × {cfg.head_size()}; "
                              f"gated by the hidden state, then a causal conv; trains at {cfg.ngram_lr_scale:g}× the LR"))
        if b.kind == "gdn":
            parts.append(part("Gated DeltaNet-2", "gdn", count(b.mix_norm, b.mixer),
                              f"{cfg.n_heads} heads × {cfg.head_dim}: separate erase (key) and write (value) gates, "
                              f"per-channel decay, short conv on q/k/v; a {cfg.head_dim}×{cfg.head_dim} state per head"))
            cache = f"DeltaNet-2 state: {cfg.n_heads} × {cfg.head_dim}×{cfg.head_dim} floats, plus the conv tails. Constant per token."
        else:
            parts.append(part("Sliding-window attention", "swa", count(b.mix_norm, b.mixer),
                              f"{cfg.attn_heads} query heads, {cfg.n_kv_heads} KV heads × {cfg.attn_head_dim}, "
                              f"over the last {cfg.window:,} tokens; RoPE"))
            cache = f"The last {cfg.window:,} keys and values ({cfg.n_kv_heads} KV heads)."
        if moe:
            parts.append(part("Shared expert" + ("s" if cfg.n_shared_experts > 1 else ""), "ffn",
                              count(*b.ffn.shared), f"{cfg.n_shared_experts} always on, {cfg.d_model}→{cfg.expert_d_ff}→{cfg.d_model}"))
            parts.append(part("Routed experts", "moe", count(b.ffn_norm, b.ffn.router, *b.ffn.experts),
                              f"{cfg.n_experts} experts, {cfg.experts_active} chosen per token by softmax top-k "
                              f"({cfg.d_model}→{cfg.expert_d_ff}→{cfg.d_model} each)"))
        else:
            parts.append(part("SwiGLU feed-forward", "ffn", count(b.ffn_norm, b.ffn),
                              f"{cfg.d_model}→{cfg.d_ff}→{cfg.d_model}"))
        if b.engram is not None:
            cache += " Engram: the last few tokens and its conv tail."
        layers.append({"group": f"Cell {i // 2 + 1}" if cfg.attn_every == 2 else "Blocks",
                       "label": f"Layer {i + 1}: " + ("DeltaNet-2" if b.kind == "gdn" else "attention")
                                + (" + memory" if b.engram is not None else ""),
                       "role": b.kind, "depth": i + 1, "params": count(b), "parts": parts, "cache": cache,
                       "memory": b.engram is not None})
    layers.append({"group": "Output", "label": "Norm and LM head", "role": "head", "params": count(m.norm_out),
                   "parts": [part("RMSNorm", "norm", count(m.norm_out), f"{cfg.d_model}"),
                             part("LM head", "embed", 0, f"{cfg.d_model}→{cfg.vocab_size:,} (the embedding, tied)")]})
    kinds = cfg.layer_kinds()
    facts = [("width", cfg.d_model), ("layers", f"{kinds.count('gdn')} DeltaNet-2 + {kinds.count('attn')} attention"),
             ("memory at", ", ".join(f"layer {i + 1}" for i in cfg.engram_layers())),
             ("table rows", f"{rows:,} × {len(cfg.engram_layers()) * len(cfg.ngram_orders) * cfg.ngram_heads} tables"),
             ("context", f"{cfg.max_seq_len:,}"), ("window", f"{cfg.window:,}")]
    if moe:
        facts.append(("experts", f"{cfg.n_shared_experts} shared + {cfg.experts_active} of {cfg.n_experts} routed"))
    return {"preset": name, "params": count(m), "active": cfg.active_params(), "facts": facts, "layers": layers}


# ---------------------------------------------------------------------------
# HyperNix0xV4.1 and V4.1-MoE
# ---------------------------------------------------------------------------

def v41_block(cfg: Any, b: Any, rows: int, moe: bool) -> tuple[list[dict[str, Any]], str]:
    parts = []
    if b.engram is not None:
        parts.append(part("Engram n-gram memory", "engram", count(b.engram),
                          f"{len(cfg.ngram_orders)} orders × {cfg.ngram_heads} hash heads, {rows:,} rows each × "
                          f"{cfg.head_size()}; gated by the hidden state, then a causal conv"))
    store = ("all exact (kv_bits = 0)" if not cfg.kv_bits else
             f"newest {cfg.kv_recent} exact, older ones TurboQuant at {cfg.kv_bits:g} bits")
    if b.kind == "gdn":
        parts.append(part("Gated DeltaNet-2", "gdn", count(b.mix_norm, b.mixer),
                          f"{cfg.n_heads} heads × {cfg.head_dim}: separate erase and write gates, per-channel decay"))
        cache = f"DeltaNet-2 state: {cfg.n_heads} × {cfg.head_dim}×{cfg.head_dim} floats. Constant per token."
    elif b.kind == "swa":
        parts.append(part("Sliding-window attention", "swa", count(b.mix_norm, b.mixer),
                          f"{cfg.attn_heads} query heads, {cfg.n_kv_heads} KV heads × {cfg.attn_head_dim}, "
                          f"over the last {cfg.window:,} tokens; RoPE"))
        cache = f"The last {cfg.window - 1:,} keys and values, {store}."
    else:
        parts.append(part("Tidepool attention", "tidepool", count(b.mix_norm, b.mixer),
                          f"{cfg.attn_heads} query heads, {cfg.n_kv_heads} KV heads × {cfg.attn_head_dim}: the last "
                          f"{cfg.window:,} tokens plus one salience-pooled summary per earlier chunk of {cfg.tide_chunk}"))
        parts.append(part("Keel memory", "keel", count(b.mem_norm, b.keel, b.mem_gate),
                          f"{cfg.n_slots} slots × {cfg.slot_dim}, read by every token, written once per chunk; "
                          "added through a gate that starts at 0.1"))
        cache = (f"Window: the last {cfg.window - 1:,} keys and values, {store}. One summary per "
                 f"{cfg.tide_chunk} tokens, same storage. Keel: {cfg.n_slots}×{cfg.slot_dim} slots, exact.")
    if moe:
        parts.append(part("Shared experts", "ffn", count(*b.ffn.shared), f"{cfg.n_shared_experts} always on"))
        parts.append(part("Routed experts", "moe", count(b.ffn_norm, b.ffn.router, *b.ffn.experts),
                          f"{cfg.experts_active} of {cfg.n_experts} per token"))
    else:
        parts.append(part("SwiGLU feed-forward", "ffn", count(b.ffn_norm, b.ffn), f"{cfg.d_model}→{cfg.d_ff}→{cfg.d_model}"))
    return parts, cache


def describe_v41(name: str, moe: bool) -> dict[str, Any]:
    cfg = v41.preset_moe(name) if moe else v41.preset(name)
    with torch.device("meta"):
        m = v41.HyperNix0xV41Model(cfg)
    rows = cfg.engram_rows()
    label = {"gdn": "DeltaNet-2", "swa": "sliding-window attention", "tidepool": "Tidepool + Keel"}
    layers: list[dict[str, Any]] = [
        {"group": "Input", "label": "Token embedding", "role": "embed", "params": count(m.embed),
         "parts": [part("Embedding", "embed", count(m.embed), f"hnx47847: {cfg.vocab_size:,} tokens × {cfg.d_model}")]}]
    depth = 0

    def row(group: str, i: int, shared: bool = False) -> None:
        nonlocal depth
        depth += 1
        b = m.blocks[i]
        parts, cache = v41_block(cfg, b, rows, moe)
        layers.append({"group": group, "label": f"Layer {i + 1}: {label[b.kind]}"
                                                + (" + memory" if b.engram is not None else ""),
                       "role": b.kind, "depth": depth, "params": 0 if shared else count(b), "shared": shared,
                       "note": "the same weights as pass 1; its own cache" if shared else None,
                       "parts": parts, "cache": cache, "memory": b.engram is not None})

    P, K = cfg.n_prelude, cfg.n_core
    for i in range(P):
        row("Prelude", i)
    inject = count(m.inject_norm, m.inject_scale)
    for p in range(cfg.n_loops):
        group = f"Core, pass {p + 1} of {cfg.n_loops}"
        layers.append({"group": group, "label": "Re-inject the prelude's output", "role": "inject",
                       "params": (inject + m.loop_embed.weight.shape[1]) if p == 0 else 0,
                       "note": "h ← h + α ⊙ RMSNorm(e) + loop_embed[pass]",
                       "parts": [part("Injection", "gate", inject if p == 0 else 0, "α per channel, starts at 0.1"),
                                 part("Pass embedding", "embed", m.loop_embed.weight.shape[1] if p == 0 else 0,
                                      f"one row per pass, up to {cfg.max_loops} passes")]})
        for i in range(P, P + K):
            row(group, i, shared=p > 0)
    for i in range(P + K, cfg.n_layers):
        row("Coda", i)
    layers.append({"group": "Output", "label": "Norm and LM head", "role": "head", "params": count(m.norm_out),
                   "parts": [part("RMSNorm", "norm", count(m.norm_out), f"{cfg.d_model}"),
                             part("LM head", "embed", 0, f"{cfg.d_model}→{cfg.vocab_size:,} (the embedding, tied)")]})
    kinds = cfg.layer_kinds()
    facts = [("width", cfg.d_model),
             ("layers", f"{kinds.count('gdn')} DeltaNet-2 + {kinds.count('swa')} SWA + {kinds.count('tidepool')} Tidepool"),
             ("unique blocks", f"{P} + {K} + {cfg.n_coda}"), ("depth run", depth),
             ("passes", f"{cfg.n_loops} (up to {cfg.max_loops})"), ("context", f"{cfg.max_seq_len:,}"),
             ("window / chunk", f"{cfg.window:,} / {cfg.tide_chunk}"),
             ("cache", "lossless" if not cfg.kv_bits else f"{cfg.kv_bits:g}-bit TurboQuant")]
    if moe:
        facts.append(("experts", f"{cfg.n_shared_experts} shared + {cfg.experts_active} of {cfg.n_experts} routed"))
    return {"preset": name, "params": count(m), "active": cfg.active_params(), "facts": facts, "layers": layers}


# ---------------------------------------------------------------------------
# The page
# ---------------------------------------------------------------------------

MODELS = {
    "HyperNix0xV3-3": {
        "file": "HyperNix0xV3-3.html", "doc": "HyperNix0xV3-3",
        "lede": "V3-2's looped layers (prelude, a core run several times with shared weights, coda, a tool layer), "
                "decoded through a compact TurboQuant KV cache. Each row is one block as it runs, so the core "
                "appears once per pass.",
        "presets": list(v33.PRESETS), "default": "gtx1080", "build": lambda n: describe_v33(n),
        "legend": ["embed", "tidepool", "keel", "ffn", "moe", "gate", "tool"],
    },
    "HyperNix0xV4": {
        "file": "HyperNix0xV4.html", "doc": "HyperNix0xV4",
        "lede": "Gated DeltaNet-2 layers with sliding-window attention every second layer, and an Engram n-gram "
                "memory at an early and the middle layer, whose tables grow with the model.",
        "presets": list(v4.PRESETS), "default": "small", "build": lambda n: describe_v4(n, False),
        "legend": ["embed", "gdn", "swa", "engram", "ffn"],
    },
    "HyperNix0xV4-MoE": {
        "file": "HyperNix0xV4-MoE.html", "doc": "HyperNix0xV4",
        "lede": "V4 with every feed-forward a mixture of experts: always-on shared experts plus routed ones. "
                "A quarter of the sparse budget goes to the n-gram memory.",
        "presets": list(v4.MOE_PRESETS), "default": "small", "build": lambda n: describe_v4(n, True),
        "legend": ["embed", "gdn", "swa", "engram", "ffn", "moe"],
    },
    "HyperNix0xV4.1": {
        "file": "HyperNix0xV4.1.html", "doc": "HyperNix0xV4.1",
        "lede": "V4 with both attention types (sliding-window and Tidepool, in turn), Keel memory slots on the "
                "Tidepool layers, a looped core, and a TurboQuant KV cache. Each row is one layer as it runs, so "
                "the core appears once per pass.",
        "presets": list(v41.PRESETS), "default": "small", "build": lambda n: describe_v41(n, False),
        "legend": ["embed", "gdn", "swa", "tidepool", "keel", "engram", "ffn", "gate"],
    },
    "HyperNix0xV4.1-MoE": {
        "file": "HyperNix0xV4.1-MoE.html", "doc": "HyperNix0xV4.1",
        "lede": "V4.1 with every feed-forward a mixture of experts: always-on shared experts plus routed ones.",
        "presets": list(v41.MOE_PRESETS), "default": "small", "build": lambda n: describe_v41(n, True),
        "legend": ["embed", "gdn", "swa", "tidepool", "keel", "engram", "ffn", "moe", "gate"],
    },
}

PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>__TITLE__ layers</title>
<meta name="description" content="Every layer of __TITLE__, by preset, with parameters and cache. Generated by scripts/render_arch_diagrams.py.">
<style>
:root {
  --bg: #f7f7f5; --panel: #ffffff; --ink: #18181b; --dim: #52525b; --faint: #8a8a93; --line: #e4e4e7;
  --embed: #64748b; --tidepool: #2563eb; --keel: #7c3aed; --ffn: #d97706; --moe: #ea580c; --gate: #0d9488;
  --tool: #db2777; --gdn: #059669; --swa: #0284c7; --engram: #c026d3; --norm: #a1a1aa;
  --chip-ink: #ffffff; --prelude: #0891b2; --core: #4f46e5; --coda: #0d9488; --inject: #0d9488; --head: #64748b;
}
@media (prefers-color-scheme: dark) { :root:not([data-theme="light"]) {
  --bg: #0b0b0d; --panel: #141417; --ink: #ececef; --dim: #a1a1aa; --faint: #6b6b74; --line: #27272a;
  --embed: #94a3b8; --tidepool: #60a5fa; --keel: #a78bfa; --ffn: #fbbf24; --moe: #fb923c; --gate: #2dd4bf;
  --tool: #f472b6; --gdn: #34d399; --swa: #38bdf8; --engram: #e879f9; --norm: #71717a;
  --chip-ink: #0b0b0d; --prelude: #22d3ee; --core: #818cf8; --coda: #2dd4bf; --inject: #2dd4bf; --head: #94a3b8;
} }
:root[data-theme="dark"] {
  --bg: #0b0b0d; --panel: #141417; --ink: #ececef; --dim: #a1a1aa; --faint: #6b6b74; --line: #27272a;
  --embed: #94a3b8; --tidepool: #60a5fa; --keel: #a78bfa; --ffn: #fbbf24; --moe: #fb923c; --gate: #2dd4bf;
  --tool: #f472b6; --gdn: #34d399; --swa: #38bdf8; --engram: #e879f9; --norm: #71717a;
  --chip-ink: #0b0b0d; --prelude: #22d3ee; --core: #818cf8; --coda: #2dd4bf; --inject: #2dd4bf; --head: #94a3b8;
}
* { box-sizing: border-box; }
body { margin: 0; background: var(--bg); color: var(--ink);
  font: 15px/1.5 ui-sans-serif, system-ui, -apple-system, "Segoe UI", Roboto, sans-serif; }
main { max-width: 980px; margin: 0 auto; padding: 24px 16px 64px; }
nav { display: flex; flex-wrap: wrap; gap: 6px; margin-bottom: 20px; font-size: 13px; }
nav a { color: var(--dim); text-decoration: none; padding: 4px 10px; border: 1px solid var(--line); border-radius: 999px; }
nav a.on { color: var(--ink); border-color: var(--ink); }
h1 { font-size: 28px; line-height: 1.2; margin: 0 0 8px; letter-spacing: -0.01em; }
.lede { color: var(--dim); max-width: 70ch; margin: 0 0 18px; }
.presets { display: flex; flex-wrap: wrap; gap: 6px; margin: 0 0 16px; }
.presets button { font: inherit; font-size: 13px; padding: 5px 12px; border-radius: 8px; cursor: pointer;
  border: 1px solid var(--line); background: var(--panel); color: var(--dim); }
.presets button.on { background: var(--ink); color: var(--bg); border-color: var(--ink); }
.stats { display: grid; grid-template-columns: repeat(auto-fill, minmax(150px, 1fr)); gap: 8px; margin-bottom: 18px; }
.stat { background: var(--panel); border: 1px solid var(--line); border-radius: 10px; padding: 8px 12px; }
.stat b { display: block; font-size: 17px; font-variant-numeric: tabular-nums; }
.stat span { color: var(--faint); font-size: 12px; }
.strip { display: flex; gap: 2px; height: 34px; margin: 0 0 6px; border-radius: 8px; overflow: hidden; }
.strip div { flex: 1; min-width: 3px; cursor: pointer; position: relative; }
.strip div.shared { opacity: 0.45; }
.strip div.mem::after { content: ""; position: absolute; left: 0; right: 0; top: 0; height: 30%; background: var(--engram); }
.strip-cap { display: flex; justify-content: space-between; color: var(--faint); font-size: 12px; margin-bottom: 18px; }
.legend { display: flex; flex-wrap: wrap; gap: 6px 14px; margin: 0 0 20px; font-size: 13px; color: var(--dim); }
.legend i { display: inline-block; width: 11px; height: 11px; border-radius: 3px; margin-right: 6px; vertical-align: -1px; }
.group { margin: 0 0 10px; }
.group-head { display: flex; align-items: baseline; gap: 10px; margin: 18px 0 6px; font-size: 12px;
  text-transform: uppercase; letter-spacing: 0.06em; color: var(--faint); }
.group.loop { border: 1px dashed var(--core); border-radius: 12px; padding: 0 10px 8px; }
.group.loop .group-head { color: var(--core); }
.layer { background: var(--panel); border: 1px solid var(--line); border-left: 5px solid var(--c);
  border-radius: 10px; margin: 6px 0; }
.layer.shared { border-left-style: dashed; }
.row { display: grid; grid-template-columns: 34px 1fr auto; gap: 10px; align-items: center; padding: 9px 12px;
  cursor: pointer; }
.row .n { color: var(--faint); font-size: 12px; font-variant-numeric: tabular-nums; text-align: right; }
.row .t { font-weight: 600; }
.row .t small { font-weight: 400; color: var(--faint); margin-left: 6px; }
.row .p { color: var(--dim); font-size: 13px; font-variant-numeric: tabular-nums; white-space: nowrap; }
.bar { grid-column: 2 / 4; display: flex; height: 8px; border-radius: 4px; overflow: hidden; background: var(--line); }
.bar span { display: block; height: 100%; }
.chips { grid-column: 2 / 4; display: flex; flex-wrap: wrap; gap: 4px; }
.chip { font-size: 12px; padding: 1px 8px; border-radius: 999px; color: var(--chip-ink); background: var(--k); font-weight: 500; }
.detail { display: none; padding: 0 12px 12px 56px; font-size: 13px; color: var(--dim); }
.layer.open .detail { display: block; }
.detail table { width: 100%; border-collapse: collapse; }
.detail td { padding: 4px 8px 4px 0; border-top: 1px solid var(--line); vertical-align: top; }
.detail td:first-child { white-space: nowrap; color: var(--ink); }
.detail td:nth-child(2) { white-space: nowrap; text-align: right; font-variant-numeric: tabular-nums; }
.detail .cache { margin-top: 8px; padding: 8px 10px; border-radius: 8px; background: var(--bg); }
.dot { display: inline-block; width: 9px; height: 9px; border-radius: 50%; background: var(--k); margin-right: 6px; }
footer { margin-top: 28px; color: var(--faint); font-size: 12px; }
footer a { color: var(--dim); }
@media (max-width: 560px) {
  .row { grid-template-columns: 24px 1fr; }
  .row .p { grid-column: 2; }
  .bar, .chips { grid-column: 2; }
  .detail { padding-left: 12px; }
  .detail td:nth-child(2) { display: none; }
}
</style>
</head>
<body>
<main>
<nav>__NAV__</nav>
<h1>__TITLE__</h1>
<p class="lede">__LEDE__</p>
<div class="presets" id="presets"></div>
<div class="stats" id="stats"></div>
<div class="strip" id="strip" aria-label="Every layer in order, coloured by kind"></div>
<div class="strip-cap"><span>tokens in</span><span id="strip-n"></span><span>logits out</span></div>
<div class="legend" id="legend"></div>
<div id="layers"></div>
<footer>Generated from the model code by <code>scripts/render_arch_diagrams.py</code>: each preset is built
on PyTorch's <code>meta</code> device and read layer by layer. See the <a href="../__DOC__.md">__DOC__ page</a>.
Click a layer for its parts, their parameters and what it keeps while decoding.</footer>
</main>
<script>
const DATA = __DATA__;
const NAMES = {embed: "embedding / head", tidepool: "Tidepool attention", keel: "Keel state", ffn: "feed-forward",
  moe: "routed experts", gate: "gates", tool: "tool layer", gdn: "Gated DeltaNet-2", swa: "sliding-window attention",
  engram: "n-gram memory", norm: "norm", prelude: "prelude", core: "looped core", coda: "coda", inject: "re-injection",
  head: "output"};
const ROLE = {embed: "embed", head: "head", prelude: "prelude", core: "core", coda: "coda", inject: "inject",
  tool: "tool", gdn: "gdn", attn: "swa", swa: "swa", tidepool: "tidepool"};
const fmt = n => n >= 1e9 ? (n / 1e9).toFixed(2) + " B" : n >= 1e6 ? (n / 1e6).toFixed(2) + " M"
  : n >= 1e3 ? (n / 1e3).toFixed(1) + " K" : String(n);
const esc = s => String(s).replace(/[&<>"]/g, c => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;"}[c]));
let current = null;
try { current = localStorage.getItem("hnx-arch-preset:" + DATA.title); } catch (e) {}
if (!DATA.presets[current]) current = DATA.default;

function legend() {
  document.getElementById("legend").innerHTML = DATA.legend
    .map(k => `<span><i style="background:var(--${k})"></i>${NAMES[k]}</span>`).join("");
}
function render() {
  const d = DATA.presets[current];
  document.getElementById("presets").innerHTML = Object.keys(DATA.presets)
    .map(p => `<button class="${p === current ? "on" : ""}" data-p="${p}">${p}</button>`).join("");
  const stats = [["parameters", fmt(d.params)]];
  if (d.active !== d.params) stats.push(["used per token", fmt(d.active)]);
  for (const [k, v] of d.facts) stats.push([k, v]);
  document.getElementById("stats").innerHTML = stats
    .map(([k, v]) => `<div class="stat"><b>${esc(v)}</b><span>${esc(k)}</span></div>`).join("");
  const run = d.layers.filter(l => l.depth);
  document.getElementById("strip").innerHTML = run.map((l, i) =>
    `<div class="${l.shared ? "shared" : ""} ${l.memory ? "mem" : ""}" style="background:var(--${ROLE[l.role]})"
      title="${esc(l.label)}" data-i="${d.layers.indexOf(l)}"></div>`).join("");
  document.getElementById("strip-n").textContent = run.length + " layers run";
  const max = Math.max(...d.layers.map(l => l.parts.reduce((s, p) => s + p.params, 0)));
  let html = "", group = null;
  d.layers.forEach((l, i) => {
    if (l.group !== group) {
      if (group !== null) html += "</div>";
      group = l.group;
      const loop = group.startsWith("Core");
      html += `<div class="group ${loop ? "loop" : ""}"><div class="group-head"><span>${esc(group)}</span>`
        + (loop ? `<span>shared weights, own cache ↺</span>` : "") + `</div>`;
    }
    const sum = l.parts.reduce((s, p) => s + p.params, 0);
    const bar = l.parts.filter(p => p.params > 0).map(p =>
      `<span style="width:${(100 * p.params / max).toFixed(2)}%;background:var(--${p.kind})" title="${esc(p.name)}: ${fmt(p.params)}"></span>`).join("");
    const chips = l.parts.map(p => `<span class="chip" style="--k:var(--${p.kind})">${esc(p.name)}</span>`).join("");
    const rows = l.parts.map(p => `<tr><td><span class="dot" style="--k:var(--${p.kind})"></span>${esc(p.name)}</td>`
      + `<td>${p.params ? fmt(p.params) : "—"}</td><td>${esc(p.desc)}</td></tr>`).join("");
    html += `<div class="layer ${l.shared ? "shared" : ""}" style="--c:var(--${ROLE[l.role]})" id="L${i}">
      <div class="row" data-i="${i}"><span class="n">${l.depth || ""}</span>
        <span class="t">${esc(l.label)}${l.note ? `<small>${esc(l.note)}</small>` : ""}</span>
        <span class="p">${l.shared ? "shared" : (l.params ? fmt(l.params) : "—")}</span>
        <div class="bar">${bar}</div><div class="chips">${chips}</div></div>
      <div class="detail"><table>${rows}</table>${l.cache ? `<div class="cache"><b>Keeps while decoding:</b> ${esc(l.cache)}</div>` : ""}</div>
    </div>`;
  });
  html += "</div>";
  document.getElementById("layers").innerHTML = html;
}
document.addEventListener("click", e => {
  const b = e.target.closest("button[data-p]");
  if (b) { current = b.dataset.p; try { localStorage.setItem("hnx-arch-preset:" + DATA.title, current); } catch (x) {} render(); return; }
  const s = e.target.closest(".strip div[data-i]");
  if (s) { const el = document.getElementById("L" + s.dataset.i); el.classList.add("open"); el.scrollIntoView({behavior: "smooth", block: "center"}); return; }
  const r = e.target.closest(".row[data-i]");
  if (r) r.parentElement.classList.toggle("open");
});
legend();
render();
</script>
</body>
</html>
"""


def page(title: str, spec: dict[str, Any]) -> str:
    data = {"title": title, "default": spec["default"], "legend": spec["legend"],
            "presets": {name: spec["build"](name) for name in spec["presets"]}}
    nav = "".join(f'<a href="{s["file"]}" class="{"on" if t == title else ""}">{t}</a>' for t, s in MODELS.items())
    return (PAGE.replace("__TITLE__", title).replace("__LEDE__", spec["lede"]).replace("__NAV__", nav)
            .replace("__DOC__", spec["doc"]).replace("__DATA__", json.dumps(data, separators=(",", ":"))))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for title, spec in MODELS.items():
        path = args.out / spec["file"]
        path.write_text(page(title, spec), encoding="utf-8")
        print(f"wrote {path.relative_to(ROOT) if path.is_relative_to(ROOT) else path}")


if __name__ == "__main__":
    main()
