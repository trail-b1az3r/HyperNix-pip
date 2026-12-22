"""hypernix.models.hnx0xv5 — HyperNix0xV5: V4.2.5 with weight-shared dual-stream Retcon layers.

New in 0.73.4.dev1, experimental. Built with ``hnx brew new --preset NAME -E v5``.

V5 is :mod:`hypernix.models.hnx0xv4_2_5` (KDA+, grouped decay, MVA, prompt
anchors, loop renorm, LightMTP, the hnx-mini tokenizer, the pascalfuse kernels)
whose coda — the ``n_coda`` layers after the looped core — is made of **Retcon
layers** (J. Jones, "Millennium Vector Attention and Retcon Layers", Dec 2026,
Sec. 2.2). In a causal model every token's keys and values are frozen when it
is written; a pronoun or a number that later tokens clear up stays unclear in
the cache. A Retcon layer revises each chunk of ``retcon_chunk`` tokens once,
with one chunk of lookahead, and later tokens read the revised version.

Positions fall into chunks ``c(t) = t // C``. At the first Retcon layer a
second stream starts as a copy of the live one. Every Retcon layer runs two
passes with the **same** QKV, output and SwiGLU weights (plus stream-specific
RMSNorms and a learned bias ``e_ret``):

1. **Retcon encoder.** A query in the retcon stream reads retcon keys of
   chunks ``c(j) ≤ c(i)`` and live keys of the next chunk ``c(j) = c(i) + 1``
   (Eq. 7), giving the revised state.
2. **Live decoder.** Settled keys and values are re-projected from the revised
   state; a live query reads settled keys of chunks ``c(j) ≤ c(i) − 2`` and
   live keys causally for ``c(j) ≥ c(i) − 1`` (Eq. 8), with MVA's topic bias
   over both key sets.

Proposition 1 of the paper: the retcon state at t depends only on chunks up to
``c(t) + 1``, and the live state at t only on tokens ``≤ t``, so the model
stays exactly causal; :func:`leakage` checks it numerically. During decoding,
chunk c is settled through every Retcon layer as soon as chunk c + 1 is
complete, so generation streams with no lookahead at the output.

The paper's encoder pass is plain attention (its ``retcon_enc_flash_attn``)
and its live pass MVA attention (``retcon_mva_flash_attn``); V5 does the same,
with the forget sums ``P`` taken from the live stream, which is causal. Retcon
layers keep V4.2.5's sliding window and prompt anchors, and have no Canon
convolutions, Keel slots or n-gram tables.

In the paper, at about 8M parameters, adding Retcon to Canon-MVA lowered
validation loss from 2.8820 to 2.8708 and raised LAMBADA accuracy from 14.88%
to 18.09%, at 1.66× the training FLOPs. Nothing here claims V5 beats V4.2.5;
it is to be trained and measured.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from .hnx0xv4 import MoE, RMSNorm, SwiGLU, _rope
from .hnx0xv4_1 import V41Cache
from .hnx0xv4_2_5 import (
    PRESETS as V425_PRESETS,
)
from .hnx0xv4_2_5 import (
    FusedRMSNorm,
    FusedSwiGLU,
    HyperNix0xV425Config,
    HyperNix0xV425Model,
)

__all__ = ["ARCH", "V5_FAMILY", "HyperNix0xV5Config", "HyperNix0xV5Model", "RetconBlock", "V5Cache", "PRESETS",
           "preset", "is_v5_config", "config_from_dict", "leakage"]

ARCH = "hypernix0x-v5"
V5_FAMILY = (ARCH,)


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

@dataclass
class HyperNix0xV5Config(HyperNix0xV425Config):
    retcon_chunk: int = 4             # C: tokens revised together (the paper: 4 with Canon, 8 without)
    name: str = "hypernix0x-v5-custom"
    arch: str = field(default=ARCH)

    def __post_init__(self) -> None:
        super().__post_init__()
        self.arch = ARCH
        if self.n_experts:
            raise ValueError("V5 has no mixture-of-experts form yet")
        if self.retcon_chunk < 1:
            raise ValueError("retcon_chunk must be at least 1")
        if self.n_coda < 1:
            raise ValueError("V5's Retcon layers are its coda: n_coda must be at least 1")
        if set(self.engram_layers()) & set(range(self.n_layers - self.n_coda, self.n_layers)):
            raise ValueError("the n-gram tables cannot sit on a Retcon layer (move ngram_layers below the coda)")

    def layer_kinds(self) -> list[str]:
        kinds = super().layer_kinds()
        return kinds[: self.n_layers - self.n_coda] + ["retcon"] * self.n_coda

    def estimates(self) -> dict[str, Any]:
        out = super().estimates()
        kinds = self.layer_kinds()
        out["layers"] = (f"{kinds.count('gdn')} {self.mixer.upper()} + {kinds.count('swa')} SWA + "
                         f"{kinds.count('tidepool')} Tidepool/Keel + {self.n_coda} Retcon (C={self.retcon_chunk}); "
                         f"{self.n_prelude} + {self.n_core}x{self.n_loops} + {self.n_coda} = "
                         f"depth {self.effective_depth()}")
        return out

    def backbone_params(self) -> int:
        with torch.device("meta"):
            model = HyperNix0xV5Model(replace(self, ngram_orders=[]))
        skip = {id(model.embed.weight), id(model.lm_head.weight)}
        return sum(p.numel() for p in model.parameters() if id(p) not in skip)

    def approx_params(self) -> int:
        with torch.device("meta"):
            model = HyperNix0xV5Model(self)
        return model.num_params()

    def inference_params(self) -> int:
        with torch.device("meta"):
            model = HyperNix0xV5Model(self)
        mtp = sum(p.numel() for p in model.mtp_head.parameters()) if model.mtp_head is not None else 0
        return model.num_params() - mtp

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> HyperNix0xV5Config:
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})

    @classmethod
    def load(cls, path: str | Path) -> HyperNix0xV5Config:
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def is_v5_config(data: Any) -> bool:
    arch = data.get("arch") if isinstance(data, dict) else getattr(data, "arch", "")
    return str(arch or "").lower() in V5_FAMILY


def config_from_dict(data: dict[str, Any]) -> HyperNix0xV5Config:
    return HyperNix0xV5Config.from_dict(data)


# ---------------------------------------------------------------------------
# A key store for decoding: tensors along the sequence, with their positions
# ---------------------------------------------------------------------------

class _Keys:
    """Keys (and whatever rides with them) of one kind at one layer, in position order.

    Every tensor is ``(B, heads, N, ...)``; ``pos`` is ``(N,)``. Entries too far
    back for any later query's window are dropped, apart from prompt anchors."""

    def __init__(self) -> None:
        self.t: dict[str, torch.Tensor] = {}
        self.pos: torch.Tensor | None = None

    def add(self, pos: torch.Tensor, **tensors: torch.Tensor) -> None:
        for name, value in tensors.items():
            value = value.detach()
            self.t[name] = value if name not in self.t else torch.cat([self.t[name], value], dim=2)
        self.pos = pos if self.pos is None else torch.cat([self.pos, pos])

    def trim(self, keep_from: int, anchors: int) -> None:
        if self.pos is None:
            return
        keep = (self.pos >= keep_from) | (self.pos < anchors)
        if bool(keep.all()):
            return
        idx = keep.nonzero().squeeze(-1)
        self.pos = self.pos[idx]
        self.t = {name: value.index_select(2, idx) for name, value in self.t.items()}

    def __len__(self) -> int:
        return 0 if self.pos is None else int(self.pos.numel())


class _RetconLayerCache:
    def __init__(self) -> None:
        self.live = _Keys()       # k, v (B, Hk, ·, hd); u (B, Hq, ·, du); s (B, Hq, ·); P (B, Hq, ·, du)
        self.ret = _Keys()        # k, v: the retcon stream's own keys (encoder pass)
        self.settled = _Keys()    # k, v, u, s, P: re-projected from the revised state (live pass)
        self.P_last: torch.Tensor | None = None


class V5Cache(V41Cache):
    """V4.1's cache for the prelude and the looped core, plus the Retcon layers' key stores and
    the retcon stream's input for the chunks not settled yet."""

    def __init__(self, cfg: HyperNix0xV5Config, kinds: list[str], loops: int) -> None:
        super().__init__(cfg, kinds, loops)
        self.retcon = [_RetconLayerCache() for _ in range(cfg.n_coda)]
        self.h0: torch.Tensor | None = None       # (B, n, d): the first Retcon layer's input, unsettled tokens
        self.h0_pos: torch.Tensor | None = None
        self.settled_upto = -1                    # the last chunk settled through every Retcon layer

    def nbytes(self) -> int:
        total = super().nbytes()
        for lc in self.retcon:
            for store in (lc.live, lc.ret, lc.settled):
                total += sum(t.numel() * t.element_size() for t in store.t.values())
        return total


# ---------------------------------------------------------------------------
# The Retcon block
# ---------------------------------------------------------------------------

def _attend(q: torch.Tensor, K: torch.Tensor, V: torch.Tensor, mask: torch.Tensor, rep: int,
            mva_q: tuple[torch.Tensor, torch.Tensor] | None = None,
            mva_k: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None) -> torch.Tensor:
    """Softmax attention, plain or with MVA's bias (as extra query/key columns, Eq. 6).

    q (B, Hq, T, hd); K, V (B, Hk, N, hd); mask (T, N) bool. mva_q = (P, wake) (B, Hq, T, du);
    mva_k = (u, s, P) with u, P (B, Hq, N, du) and s (B, Hq, N). A query with no visible key
    gets zeros."""
    Kr, Vr = K.repeat_interleave(rep, dim=1), V.repeat_interleave(rep, dim=1)
    hd = q.shape[-1]
    empty = ~mask.any(-1)
    if bool(empty.any()):
        mask = mask.clone()
        mask[empty, 0] = True           # keep the softmax finite; the row is zeroed below
    if mva_q is None or mva_k is None:
        y = F.scaled_dot_product_attention(q, Kr, Vr, attn_mask=mask)
    else:
        P_q, wake = mva_q
        u_k, s_k, P_k = mva_k
        T = P_q.shape[2]
        p_ref = P_q[:, :, T // 2:T // 2 + 1]
        PQ = P_q - p_ref + wake
        bk = s_k - ((P_k - p_ref) * u_k).sum(-1)
        qa = torch.cat([q.float() * hd ** -0.5, PQ, torch.ones_like(P_q[..., :1])], -1)
        ka = torch.cat([Kr.float(), u_k, bk[..., None]], -1)
        y = F.scaled_dot_product_attention(qa, ka, Vr.float(), attn_mask=mask, scale=1.0).to(q.dtype)
    if bool(empty.any()):
        y = y.masked_fill(empty[None, None, :, None], 0.0)
    return y


class RetconBlock(nn.Module):
    """One weight-shared dual-stream Retcon layer (Retcon-First): encoder pass, then live pass."""

    def __init__(self, cfg: HyperNix0xV5Config, index: int) -> None:
        super().__init__()
        self.cfg = cfg
        d, Hq, Hk, hd, du = cfg.d_model, cfg.attn_heads, cfg.n_kv_heads, cfg.attn_head_dim, cfg.mva_topics
        self.scale = (index + 1) ** -0.5 if cfg.ln_scaling else 1.0
        self.kind = "retcon"
        self.engram = None
        self.norm = RMSNorm(d, cfg.norm_eps)        # live stream, before attention
        self.norm_ret = RMSNorm(d, cfg.norm_eps)    # retcon stream, before attention
        self.norm_set = RMSNorm(d, cfg.norm_eps)    # re-projecting the settled keys
        self.ffn_norm = RMSNorm(d, cfg.norm_eps)
        self.ffn_norm_ret = RMSNorm(d, cfg.norm_eps)
        self.e_ret = nn.Parameter(torch.zeros(d))
        self.q_proj = nn.Linear(d, Hq * hd, bias=False)
        self.k_proj = nn.Linear(d, Hk * hd, bias=False)
        self.v_proj = nn.Linear(d, Hk * hd, bias=False)
        self.o_proj = nn.Linear(Hq * hd, d, bias=False)
        self.q_norm = RMSNorm(hd, cfg.norm_eps) if cfg.qk_norm else None
        self.k_norm = RMSNorm(hd, cfg.norm_eps) if cfg.qk_norm else None
        self.gate_proj = nn.Linear(d, Hq, bias=True) if cfg.attn_gate else None
        self.du = du
        if du:
            self.mva_u = nn.Linear(d, Hq * du, bias=False)
            self.mva_f = nn.Linear(d, Hq * du, bias=True)
            self.mva_w = nn.Linear(d, Hq * du, bias=False)
            self.mva_s = nn.Linear(d, Hq, bias=False)
        self.ffn = SwiGLU(d, cfg.d_ff)
        self.drop = nn.Dropout(cfg.dropout)
        self.keel = None

    @property
    def mixer(self) -> RetconBlock:
        """V4.1's initialisation reaches the output projection as ``block.mixer.o_proj``."""
        return self

    def reset_parameters(self) -> None:
        with torch.no_grad():
            if self.du:
                self.mva_f.bias.copy_(torch.linspace(1.5, 5.0, self.du).repeat(self.cfg.attn_heads))
            if self.gate_proj is not None:
                self.gate_proj.bias.fill_(1.5 if self.du else 0.0)

    # -- pieces ----------------------------------------------------------------

    def _qkv(self, x: torch.Tensor, positions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        cfg = self.cfg
        B, T, _ = x.shape
        Hq, Hk, hd = cfg.attn_heads, cfg.n_kv_heads, cfg.attn_head_dim
        q = self.q_proj(x).view(B, T, Hq, hd)
        k = self.k_proj(x).view(B, T, Hk, hd)
        if self.q_norm is not None and self.k_norm is not None:
            q, k = self.q_norm(q), self.k_norm(k)
        q = _rope(q.transpose(1, 2), positions, cfg.rope_theta)
        k = _rope(k.transpose(1, 2), positions, cfg.rope_theta)
        return q, k, self.v_proj(x).view(B, T, Hk, hd).transpose(1, 2)

    def _topics(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """``(u, s)``: the topic and salience of keys written from *x*."""
        B, T, _ = x.shape
        Hq, du = self.cfg.attn_heads, self.du
        u = torch.softmax(self.mva_u(x).float().view(B, T, Hq, du), dim=-1).transpose(1, 2)
        return u, self.mva_s(x).float().view(B, T, Hq).transpose(1, 2)

    def _forget(self, x: torch.Tensor, P0: torch.Tensor | None) -> tuple[torch.Tensor, torch.Tensor]:
        """``(P, wake)`` of live queries, P continuing from *P0*."""
        B, T, _ = x.shape
        Hq, du = self.cfg.attn_heads, self.du
        logf = F.logsigmoid(self.mva_f(x).float()).view(B, T, Hq, du).transpose(1, 2)
        P = logf.cumsum(dim=2)
        if P0 is not None:
            P = P + P0[:, :, None]
        wake = 4 * torch.tanh(self.mva_w(x).float()).view(B, T, Hq, du).transpose(1, 2)
        return P, wake

    def _finish(self, h: torch.Tensor, y: torch.Tensor, x: torch.Tensor, ffn_norm: nn.Module) -> torch.Tensor:
        B, T, _ = h.shape
        if self.gate_proj is not None:
            y = y * torch.sigmoid(self.gate_proj(x)).transpose(1, 2).unsqueeze(-1)
        h = h + self.drop(self.o_proj(y.transpose(1, 2).reshape(B, T, -1)))
        return h + self.drop(self.ffn(ffn_norm(h) * self.scale))

    def _window(self, qpos: torch.Tensor, kpos: torch.Tensor) -> torch.Tensor:
        cfg = self.cfg
        return ((qpos[:, None] - kpos[None, :]) < cfg.window) | (kpos[None, :] < cfg.anchor_tokens)

    # -- the two passes -----------------------------------------------------------

    def forward_full(self, h_live: torch.Tensor, h_ret: torch.Tensor,
                     positions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Both passes over a whole sequence (training, or a forward with no cache)."""
        cfg = self.cfg
        C = cfg.retcon_chunk
        rep = cfg.attn_heads // cfg.n_kv_heads
        c = positions // C
        hr = h_ret + self.e_ret
        xr = self.norm_ret(hr) * self.scale
        xl = self.norm(h_live) * self.scale
        q_r, k_r, v_r = self._qkv(xr, positions)
        q_l, k_l, v_l = self._qkv(xl, positions)
        win = self._window(positions, positions)
        # Encoder (Eq. 7): retcon keys of chunks <= c(i), live keys of chunk c(i) + 1.
        enc_mask = torch.cat([(c[None, :] <= c[:, None]) & win, (c[None, :] == c[:, None] + 1) & win], 1)
        y = _attend(q_r, torch.cat([k_r, k_l], 2), torch.cat([v_r, v_l], 2), enc_mask, rep)
        hr = self._finish(hr, y, xr, self.ffn_norm_ret)
        # Live decoder (Eq. 8): settled keys of chunks <= c(i) - 2, live keys causally from c(i) - 1.
        xs = self.norm_set(hr) * self.scale
        _, k_s, v_s = self._qkv(xs, positions)
        causal = positions[None, :] <= positions[:, None]
        live_mask = torch.cat([(c[None, :] <= c[:, None] - 2) & win,
                               (c[None, :] >= c[:, None] - 1) & causal & win], 1)
        mva_q = mva_k = None
        if self.du:
            P, wake = self._forget(xl, None)
            u_s, s_s = self._topics(xs)
            u_l, s_l = self._topics(xl)
            mva_q = (P, wake)
            mva_k = (torch.cat([u_s, u_l], 2), torch.cat([s_s, s_l], 2), torch.cat([P, P], 2))
        y = _attend(q_l, torch.cat([k_s, k_l], 2), torch.cat([v_s, v_l], 2), live_mask, rep, mva_q, mva_k)
        return self._finish(h_live, y, xl, self.ffn_norm), hr

    def live_step(self, h: torch.Tensor, positions: torch.Tensor, lc: _RetconLayerCache) -> torch.Tensor:
        """The live pass for new tokens of one chunk, reading the cache; their live keys are stored."""
        cfg = self.cfg
        C = cfg.retcon_chunk
        rep = cfg.attn_heads // cfg.n_kv_heads
        xl = self.norm(h) * self.scale
        q, k, v = self._qkv(xl, positions)
        extra: dict[str, torch.Tensor] = {}
        mva_q = None
        if self.du:
            P, wake = self._forget(xl, lc.P_last)
            u, s = self._topics(xl)
            extra = {"u": u, "s": s, "P": P}
            mva_q = (P, wake)
            lc.P_last = P[:, :, -1].detach()
        lc.live.add(positions, k=k, v=v, **extra)
        c = positions // C
        parts_k, parts_v, masks, mk = [], [], [], []
        for store, rule in ((lc.settled, "settled"), (lc.live, "live")):
            if not len(store):
                continue
            if store.pos is None:
                raise RuntimeError("a Retcon key store holds keys but no positions")
            kp, kc = store.pos, store.pos // C
            win = self._window(positions, kp)
            if rule == "settled":
                m = (kc[None, :] <= c[:, None] - 2) & win
            else:
                m = (kc[None, :] >= c[:, None] - 1) & (kp[None, :] <= positions[:, None]) & win
            parts_k.append(store.t["k"])
            parts_v.append(store.t["v"])
            masks.append(m)
            if self.du:
                mk.append((store.t["u"], store.t["s"], store.t["P"]))
        mva_k = None
        if self.du:
            mva_k = (torch.cat([m[0] for m in mk], 2), torch.cat([m[1] for m in mk], 2),
                     torch.cat([m[2] for m in mk], 2))
        y = _attend(q, torch.cat(parts_k, 2), torch.cat(parts_v, 2), torch.cat(masks, 1), rep, mva_q, mva_k)
        return self._finish(h, y, xl, self.ffn_norm)

    def settle(self, h_ret: torch.Tensor, positions: torch.Tensor, lc: _RetconLayerCache) -> torch.Tensor:
        """The encoder pass for one chunk once the next is complete; stores its retcon and settled keys."""
        cfg = self.cfg
        C = cfg.retcon_chunk
        rep = cfg.attn_heads // cfg.n_kv_heads
        hr = h_ret + self.e_ret
        xr = self.norm_ret(hr) * self.scale
        q, k, v = self._qkv(xr, positions)
        lc.ret.add(positions, k=k, v=v)
        if lc.ret.pos is None or lc.live.pos is None:
            raise RuntimeError("a chunk is being settled before the next chunk's live keys exist")
        c = positions // C
        rp, lp = lc.ret.pos, lc.live.pos
        m_ret = (rp[None, :] // C <= c[:, None]) & self._window(positions, rp)
        m_live = (lp[None, :] // C == c[:, None] + 1) & self._window(positions, lp)
        y = _attend(q, torch.cat([lc.ret.t["k"], lc.live.t["k"]], 2), torch.cat([lc.ret.t["v"], lc.live.t["v"]], 2),
                    torch.cat([m_ret, m_live], 1), rep)
        hr = self._finish(hr, y, xr, self.ffn_norm_ret)
        xs = self.norm_set(hr) * self.scale
        _, k_s, v_s = self._qkv(xs, positions)
        extra: dict[str, torch.Tensor] = {}
        if self.du:
            u_s, s_s = self._topics(xs)
            idx = torch.searchsorted(lp, positions)          # the live forget sums at these positions
            extra = {"u": u_s, "s": s_s, "P": lc.live.t["P"].index_select(2, idx)}
        lc.settled.add(positions, k=k_s, v=v_s, **extra)
        return hr


# ---------------------------------------------------------------------------
# The model
# ---------------------------------------------------------------------------

class HyperNix0xV5Model(HyperNix0xV425Model):
    """V4.2.5 whose coda is Retcon layers. ``forward(input_ids)`` returns the live stream's logits."""

    def _block(self, cfg: Any, index: int, kind: str, engram: Any) -> nn.Module:
        if kind == "retcon":
            return RetconBlock(cfg, index)
        return super()._block(cfg, index, kind, engram)

    def __init__(self, cfg: HyperNix0xV5Config) -> None:
        super().__init__(cfg)
        if cfg.fused_kernels:             # V4.2.5's swap ran before; the Retcon blocks' modules too
            for module in self.modules():
                if type(module) is RMSNorm:
                    module.__class__ = FusedRMSNorm
                elif type(module) is SwiGLU:
                    module.__class__ = FusedSwiGLU

    def _init_weights(self) -> None:
        super()._init_weights()
        for block in self.blocks:
            if isinstance(block, RetconBlock):
                block.reset_parameters()

    @property
    def aux_loss(self) -> torch.Tensor:
        losses = [b.ffn.aux_loss for b in self.blocks if isinstance(getattr(b, "ffn", None), MoE)]
        return self.cfg.router_aux_weight * torch.stack(losses).mean() if losses else torch.tensor(0.0)

    def new_cache(self, loops: int | None = None) -> V5Cache:
        loops = loops or self.cfg.n_loops
        if not 1 <= loops <= self.cfg.max_loops:
            raise ValueError(f"loops must be between 1 and {self.cfg.max_loops}")
        return V5Cache(self.cfg, self.kinds, loops)  # type: ignore[arg-type]

    def _coda(self, h: torch.Tensor, positions: torch.Tensor, cache: Any, run: Any) -> torch.Tensor:
        """The Retcon stack in place of V4.2.5's coda: the live stream's output."""
        retcon = [b for b in self.blocks if isinstance(b, RetconBlock)]
        if cache is None:
            h_live, h_ret = h, h
            for block in retcon:
                h_live, h_ret = block.forward_full(h_live, h_ret, positions)
            return h_live
        return self._decode_retcon(h, positions, cache, retcon)

    def _decode_retcon(self, h: torch.Tensor, positions: torch.Tensor, cache: V5Cache,
                       retcon: list[RetconBlock]) -> torch.Tensor:
        cfg = self.cfg
        C = cfg.retcon_chunk
        cache.h0 = h.detach() if cache.h0 is None else torch.cat([cache.h0, h.detach()], 1)
        cache.h0_pos = positions if cache.h0_pos is None else torch.cat([cache.h0_pos, positions])
        outs = []
        chunk_of = positions // C
        for c in torch.unique_consecutive(chunk_of).tolist():
            sel = (chunk_of == c).nonzero().squeeze(-1)
            pos = positions[sel]
            x = h.index_select(1, sel)
            for block, lc in zip(retcon, cache.retcon, strict=True):
                x = block.live_step(x, pos, lc)
            outs.append(x)
            # Chunk c - 1 is settled as soon as chunk c is complete.
            if int(pos[-1]) % C == C - 1:
                self._settle(int(c) - 1, cache, retcon)
        return torch.cat(outs, 1)

    def _settle(self, chunk: int, cache: V5Cache, retcon: list[RetconBlock]) -> None:
        cfg = self.cfg
        C = cfg.retcon_chunk
        if chunk < 0 or chunk <= cache.settled_upto:
            return
        if cache.h0 is None or cache.h0_pos is None:
            raise RuntimeError("a chunk is being settled with no retcon-stream input buffered")
        sel = ((cache.h0_pos // C) == chunk).nonzero().squeeze(-1)
        pos = cache.h0_pos[sel]
        x = cache.h0.index_select(1, sel)
        for block, lc in zip(retcon, cache.retcon, strict=True):
            x = block.settle(x, pos, lc)
        cache.settled_upto = chunk
        keep = (cache.h0_pos // C) > chunk
        cache.h0, cache.h0_pos = cache.h0[:, keep], cache.h0_pos[keep]
        # Nothing before this can be seen again except the prompt anchors.
        keep_from = (chunk + 2) * C - cfg.window - C
        for lc in cache.retcon:
            for store in (lc.live, lc.ret, lc.settled):
                store.trim(keep_from, cfg.anchor_tokens)


# ---------------------------------------------------------------------------
# Checking Proposition 1
# ---------------------------------------------------------------------------

def leakage(model: HyperNix0xV5Model, length: int = 24, seed: int = 0) -> float:
    """The largest change at positions before t when the token at t changes, over every t: 0 for a causal model."""
    gen = torch.Generator().manual_seed(seed)
    V = model.cfg.vocab_size
    ids = torch.randint(1, V, (1, length), generator=gen)
    worst = 0.0
    with torch.no_grad():
        base = model(ids)
        for t in range(1, length):
            other = ids.clone()
            other[0, t] = (ids[0, t] % (V - 1)) + 1
            worst = max(worst, float((model(other)[0, :t] - base[0, :t]).abs().max()))
    return worst


# ---------------------------------------------------------------------------
# Presets: V4.2.5's sizes with a Retcon coda, all under 15M parameters
# ---------------------------------------------------------------------------

def _v5(base: dict[str, Any], **changes: Any) -> dict[str, Any]:
    out = dict(base)
    out.update(changes)
    return out


PRESETS: dict[str, dict[str, Any]] = {
    "mini-3m": _v5(V425_PRESETS["mini-3m"], n_layers=5, n_prelude=1, n_coda=2, ngram_layers=[0, 1]),
    "mini-8m": _v5(V425_PRESETS["mini-8m"], n_layers=7, n_prelude=1, n_coda=3, ngram_layers=[1, 2]),
    "mini-14m": _v5(V425_PRESETS["mini-14m"], n_layers=9, n_prelude=2, n_coda=3, ngram_layers=[1, 3]),
}
PRESETS["gtx1080"] = dict(PRESETS["mini-14m"], precision="fp32")


def preset(name: str) -> HyperNix0xV5Config:
    key = name.lower().removeprefix("hypernix0x-v5-")
    if key not in PRESETS:
        raise ValueError(f"Unknown V5 preset {name!r}. Choose: {', '.join(PRESETS)}")
    return HyperNix0xV5Config(name=f"hypernix0x-v5-{key}", **PRESETS[key])
