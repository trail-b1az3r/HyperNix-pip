"""hypernix.models.hnx0xv4_2 — HyperNix0xV4.2: V4.1 with five changes small models gain from.

New in 0.73.4.dev1, experimental. Built with ``hnx brew new --preset NAME -E v4.2``
(``-E v4.2-moe`` for the mixture of experts). Everything in
:mod:`hypernix.models.hnx0xv4_1` stays: the Gated DeltaNet-2 mixer, SWA and
Tidepool attention in turn, Keel memory, the Engram n-gram tables, looping
and the TurboQuant cache. V4.2 adds five changes, each with its own switch,
each taken from published work on small language models:

**Value residual** (``value_residual``; ResFormer, arXiv:2410.17897). Every
sliding-window attention layer after the first mixes its values with the
values of the first one, ``v = a * v + (1 - a) * v_first``, with ``a`` a
learned per-layer share that starts at one half. The paper reports the same
loss with about a tenth fewer parameters and less data.

**Gated attention** (``attn_gate``; arXiv:2505.06708). Each attention head's
output is scaled by a sigmoid gate computed from the layer input, before the
output projection. The paper reports better quality and stability and no
attention sink.

**QK-norm** (``qk_norm``). Queries and keys are RMS-normalised per head
before RoPE, as in the IMU-1 recipe (arXiv:2602.02522) and many small models.

**Canon layers** (``canon_kernel``; Physics of Language Models Part 4.1,
arXiv:2512.17351). A causal depthwise convolution over the last few tokens,
added after the norm in front of the mixer and in front of the feed-forward
block. It starts at zero, so a new model starts where V4.1 would.

**LayerNorm scaling** (``ln_scaling``; used by IMU-1). Each norm's output is
scaled by ``1 / sqrt(layer + 1)``, which keeps deep layers from adding little.

V4.2's sliding-window and Tidepool layers keep V4.1's cache, so ``new_cache()``
and ``forward(ids, cache=)`` decode exactly what the full pass computes
(``kv_bits=0``). :func:`ema_merge` averages saved checkpoints after training
(IMU-1's post-hoc EMA). The Tidepool layers are V4.1's, unchanged.

Nothing here claims V4.2 beats V4.1: each change helped in its paper, at its
scale; together, on this architecture, they are to be trained and measured.
"""
from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from .hnx0xv3 import KeelState
from .hnx0xv3_3 import CompactTidepool, TidepoolCache, keel_step
from .hnx0xv4 import CausalConv, Engram, GatedDeltaNet2, MoE, RMSNorm, SwiGLU, _rope
from .hnx0xv4_1 import MOE_PRESETS as V41_MOE_PRESETS
from .hnx0xv4_1 import PRESETS as V41_PRESETS
from .hnx0xv4_1 import HyperNix0xV41Config, HyperNix0xV41Model, TurboSWA

__all__ = ["ARCH", "ARCH_MOE", "V42_FAMILY", "HyperNix0xV42Config", "HyperNix0xV42MoEConfig",
           "HyperNix0xV42Model", "PRESETS", "MOE_PRESETS", "preset", "preset_moe", "is_v42_config",
           "config_from_dict", "ema_merge"]

ARCH = "hypernix0x-v4.2"
ARCH_MOE = "hypernix0x-v4.2-moe"
V42_FAMILY = (ARCH, ARCH_MOE)


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

@dataclass
class HyperNix0xV42Config(HyperNix0xV41Config):
    value_residual: bool = True       # SWA layers mix in the first SWA layer's values
    attn_gate: bool = True            # a sigmoid gate per attention head, before o_proj
    qk_norm: bool = True              # RMSNorm on queries and keys, per head
    canon_kernel: int = 4             # Canon layers' width in tokens; 0 turns them off
    ln_scaling: bool = True           # norm outputs scaled by 1 / sqrt(layer + 1)
    name: str = "hypernix0x-v4.2-custom"
    arch: str = field(default=ARCH)

    def __post_init__(self) -> None:
        super().__post_init__()
        self.arch = ARCH_MOE if self.n_experts else ARCH
        if self.canon_kernel < 0:
            raise ValueError("canon_kernel is 0 (off) or a width of at least 1 token")

    def backbone_params(self) -> int:
        with torch.device("meta"):
            model = HyperNix0xV42Model(replace(self, ngram_orders=[]))
        skip = {id(model.embed.weight), id(model.lm_head.weight)}
        return sum(p.numel() for p in model.parameters() if id(p) not in skip)

    def approx_params(self) -> int:
        with torch.device("meta"):
            model = HyperNix0xV42Model(self)
        return model.num_params()

    def estimates(self) -> dict[str, Any]:
        out = super().estimates()
        on = [name for name, flag in (("value residual", self.value_residual), ("gated attention", self.attn_gate),
                                      ("QK-norm", self.qk_norm), ("Canon", self.canon_kernel > 0),
                                      ("LN scaling", self.ln_scaling)) if flag]
        out["v4_2"] = ", ".join(on) or "none (V4.1's layers)"
        return out

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> HyperNix0xV42Config:
        target: type[HyperNix0xV42Config] = cls
        if cls is HyperNix0xV42Config and (str(data.get("arch", "")).lower() == ARCH_MOE or data.get("n_experts")):
            target = HyperNix0xV42MoEConfig
        return target(**{k: v for k, v in data.items() if k in target.__dataclass_fields__})

    @classmethod
    def load(cls, path: str | Path) -> HyperNix0xV42Config:
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


@dataclass
class HyperNix0xV42MoEConfig(HyperNix0xV42Config):
    n_experts: int = 8
    name: str = "hypernix0x-v4.2-moe-custom"


def is_v42_config(data: Any) -> bool:
    arch = data.get("arch") if isinstance(data, dict) else getattr(data, "arch", "")
    return str(arch or "").lower() in V42_FAMILY


def config_from_dict(data: dict[str, Any]) -> HyperNix0xV42Config:
    return HyperNix0xV42Config.from_dict(data)


# ---------------------------------------------------------------------------
# Sliding-window attention with QK-norm, a value residual and a head gate
# ---------------------------------------------------------------------------

class GatedSWA(TurboSWA):
    """V4.1's TurboQuant sliding-window attention, plus V4.2's three attention changes.

    *ctx* is the model's per-call scratch: the first SWA layer to run puts its
    values in ``ctx["v1"]`` and the later ones mix them in."""

    def __init__(self, cfg: HyperNix0xV42Config, ctx: dict[str, Any]) -> None:
        super().__init__(cfg)
        self.ctx = ctx
        hd = cfg.attn_head_dim
        self.q_norm = RMSNorm(hd, cfg.norm_eps) if cfg.qk_norm else None
        self.k_norm = RMSNorm(hd, cfg.norm_eps) if cfg.qk_norm else None
        self.gate_proj = nn.Linear(cfg.d_model, cfg.attn_heads, bias=True) if cfg.attn_gate else None
        self.v_mix = nn.Parameter(torch.zeros(())) if cfg.value_residual else None

    def forward(self, x: torch.Tensor, positions: torch.Tensor,  # type: ignore[override]
                cache: TidepoolCache | None = None) -> torch.Tensor:
        cfg: Any = self.cfg
        kq, vq = self.quantizers()
        fake = bool(self.training and self.fake_quant and kq is not None and vq is not None)
        B, T, _ = x.shape
        Hq, Hk, hd = cfg.attn_heads, cfg.n_kv_heads, cfg.attn_head_dim
        q = self.q_proj(x).view(B, T, Hq, hd)
        k = self.k_proj(x).view(B, T, Hk, hd)
        if self.q_norm is not None and self.k_norm is not None:
            q, k = self.q_norm(q), self.k_norm(k)
        q = _rope(q.transpose(1, 2), positions, cfg.rope_theta)
        k = _rope(k.transpose(1, 2), positions, cfg.rope_theta)
        v = self.v_proj(x).view(B, T, Hk, hd).transpose(1, 2)
        if self.v_mix is not None:
            first = self.ctx.get("v1")
            if first is None:
                self.ctx["v1"] = v
            else:
                a = torch.sigmoid(self.v_mix)
                v = a * v + (1 - a) * first
        K, V = (kq.fake(k), vq.fake(v)) if fake and kq and vq else (k, v)
        kpos = positions
        if cache is not None and cache.window_len():
            kp, vp = cache.window()
            if kp is None or vp is None:
                raise RuntimeError("the attention cache reports a window but holds no keys")
            start = int(positions[0])
            K, V = torch.cat([kp.to(K.dtype), K], 2), torch.cat([vp.to(V.dtype), V], 2)
            kpos = torch.cat([torch.arange(start - kp.shape[2], start, device=x.device), positions])
        rep = Hq // Hk
        mask = (kpos[None, :] <= positions[:, None]) & (kpos[None, :] > positions[:, None] - cfg.window)
        y = F.scaled_dot_product_attention(q, K.repeat_interleave(rep, dim=1), V.repeat_interleave(rep, dim=1),
                                           attn_mask=mask)
        if self.gate_proj is not None:
            y = y * torch.sigmoid(self.gate_proj(x)).transpose(1, 2).unsqueeze(-1)
        if cache is not None:
            cache.push_window(k, v, keep=max(0, cfg.window - 1), recent=cfg.kv_recent)
            cache.end = int(positions[-1]) + 1
        return self.o_proj(y.transpose(1, 2).reshape(B, T, Hq * hd))


# ---------------------------------------------------------------------------
# The block and the model
# ---------------------------------------------------------------------------

class HyperNix0xV42Block(nn.Module):
    """[Engram] → norm → [Canon] → mixer → [Keel memory] → norm → [Canon] → SwiGLU / experts."""

    def __init__(self, cfg: HyperNix0xV42Config, kind: str, engram: Engram | None, index: int,
                 ctx: dict[str, Any]) -> None:
        super().__init__()
        self.kind = kind
        self.engram = engram
        self.scale = (index + 1) ** -0.5 if cfg.ln_scaling else 1.0
        view: Any = cfg.v3_view()
        self.mix_norm = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.mixer: nn.Module
        if kind == "gdn":
            self.mixer = GatedDeltaNet2(cfg)
        elif kind == "swa":
            self.mixer = GatedSWA(cfg, ctx)
        else:
            self.mixer = CompactTidepool(view)
        self.keel: KeelState | None = None
        if kind == "tidepool":
            self.mem_norm = RMSNorm(cfg.d_model, cfg.norm_eps)
            self.keel = KeelState(view)
            self.mem_gate = nn.Parameter(torch.full((cfg.d_model,), 0.1))
        self.ffn_norm = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.ffn: nn.Module = MoE(cfg) if cfg.n_experts else SwiGLU(cfg.d_model, cfg.d_ff)
        k = cfg.canon_kernel
        self.canon_a = CausalConv(cfg.d_model, k, zero=True) if k else None
        self.canon_c = CausalConv(cfg.d_model, k, zero=True) if k else None
        self.drop = nn.Dropout(cfg.dropout)

    @staticmethod
    def _canon(conv: CausalConv | None, h: torch.Tensor, cache: dict[str, Any] | None, key: str) -> torch.Tensor:
        if conv is None:
            return h
        y, tail = conv(h, None if cache is None else cache.get(key))
        if cache is not None:
            cache[key] = tail
        return h + y

    def forward(self, x: torch.Tensor, tokens: torch.Tensor, positions: torch.Tensor, pad: int,
                cache: dict[str, Any] | None = None) -> torch.Tensor:
        if self.engram is not None:
            x = x + self.engram(x, tokens, None if cache is None else cache.setdefault("engram", {}), pad)
        h = self._canon(self.canon_a, self.mix_norm(x) * self.scale, cache, "canon_a")
        if self.kind == "gdn":
            y = self.mixer(h, None if cache is None else cache.setdefault("mixer", {}))
        else:
            y = self.mixer(h, positions, None if cache is None else cache["kv"])
        x = x + self.drop(y)
        if self.keel is not None:
            m = self.mem_norm(x) * self.scale
            mem = self.keel(m)[0] if cache is None else keel_step(self.keel, m, cache["keel"])
            x = x + self.mem_gate * self.drop(mem)
        h = self._canon(self.canon_c, self.ffn_norm(x) * self.scale, cache, "canon_c")
        return x + self.drop(self.ffn(h))


class HyperNix0xV42Model(HyperNix0xV41Model):
    """V4.1's model with V4.2's blocks: ``forward(input_ids)`` returns logits ``(B, T, V)``;
    ``new_cache()`` and ``forward(ids, cache=)`` decode, ``generate`` continues."""

    Block = HyperNix0xV42Block
    _ctx: dict[str, Any]

    def _block(self, cfg: Any, index: int, kind: str, engram: Engram | None) -> nn.Module:
        ctx = self.__dict__.setdefault("_ctx", {})
        return self.Block(cfg, kind, engram, index, ctx)

    def _init_weights(self) -> None:
        super()._init_weights()
        for block in self.blocks:
            if isinstance(block.mixer, GatedSWA) and block.mixer.gate_proj is not None:
                nn.init.zeros_(block.mixer.gate_proj.bias)

    def forward(self, input_ids: torch.Tensor, attn_mask: torch.Tensor | None = None,
                loops: int | None = None, cache: Any = None,
                inputs_embeds: torch.Tensor | None = None) -> torch.Tensor:
        self._ctx.clear()
        try:
            return super().forward(input_ids, attn_mask, loops=loops, cache=cache, inputs_embeds=inputs_embeds)
        finally:
            self._ctx.clear()


# ---------------------------------------------------------------------------
# Post-hoc checkpoint averaging
# ---------------------------------------------------------------------------

def ema_merge(state_dicts: Iterable[Mapping[str, torch.Tensor]], decay: float = 0.8) -> dict[str, torch.Tensor]:
    """An exponential moving average of saved checkpoints, oldest first.

    ``decay`` is how much of the running average each newer checkpoint keeps
    (0 returns the newest). Floating-point tensors are averaged in float32
    and cast back; others (step counters, the compression table) come from the
    newest checkpoint."""
    if not 0 <= decay < 1:
        raise ValueError("decay is between 0 (the newest checkpoint) and 1")
    avg: dict[str, torch.Tensor] = {}
    newest: Mapping[str, torch.Tensor] = {}
    for sd in state_dicts:
        newest = sd
        for name, t in sd.items():
            if not t.is_floating_point():
                continue
            t32 = t.detach().float()
            avg[name] = t32.clone() if name not in avg else decay * avg[name] + (1 - decay) * t32
    if not newest:
        raise ValueError("no checkpoints to merge")
    return {name: (avg[name].to(t.dtype) if name in avg else t.clone()) for name, t in newest.items()}


# ---------------------------------------------------------------------------
# Presets: V4.1's, with every V4.2 change on
# ---------------------------------------------------------------------------

PRESETS: dict[str, dict[str, Any]] = {name: dict(values) for name, values in V41_PRESETS.items()}
MOE_PRESETS: dict[str, dict[str, Any]] = {name: dict(values) for name, values in V41_MOE_PRESETS.items()}


def preset(name: str) -> HyperNix0xV42Config:
    key = name.lower().removeprefix("hypernix0x-v4.2-")
    if key not in PRESETS:
        raise ValueError(f"Unknown V4.2 preset {name!r}. Choose: {', '.join(PRESETS)}")
    return HyperNix0xV42Config(name=f"hypernix0x-v4.2-{key}", **PRESETS[key])


def preset_moe(name: str) -> HyperNix0xV42MoEConfig:
    key = name.lower().removeprefix("hypernix0x-v4.2-moe-")
    if key not in MOE_PRESETS:
        raise ValueError(f"Unknown V4.2-MoE preset {name!r}. Choose: {', '.join(MOE_PRESETS)}")
    return HyperNix0xV42MoEConfig(name=f"hypernix0x-v4.2-moe-{key}", **MOE_PRESETS[key])
