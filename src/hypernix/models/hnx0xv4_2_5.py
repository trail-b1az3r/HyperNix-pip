"""hypernix.models.hnx0xv4_2_5 — HyperNix0xV4.2.5: V4.2 for tiny models (under 15M parameters) and the GTX 1080.

New in 0.73.4.dev1, experimental. Built with ``hnx brew new --preset NAME -E v4.2.5``.
Everything in :mod:`hypernix.models.hnx0xv4_2` stays (value residuals, gated
attention, QK-norm, Canon layers, LN scaling, V4.1's Tidepool/Keel memory,
looping and TurboQuant cache, V4's Engram tables). V4.2.5 changes six things,
each with its own switch, aimed at three goals: staying on the prompt, more
quality from a tiny model, and quality that keeps rising with compute per
parameter (density).

**KDA+ instead of Gated DeltaNet-2** (``mixer``; arXiv:2611.34051). GDN-2's
erase operator ``I - k (b ⊙ k)^T`` is not normal, so the recurrent state can
grow with no new writes, and the paper saw NaN losses from it at long context.
KDA+ symmetrises it, ``u = sqrt(b) ⊙ k``, ``S ← (I - u u^T) D S + (u + r) z^T``
with ``r = sqrt(1 - d²) ⊙ (k - u)``, which provably never grows the state by
itself (``||S_T||_F ≤ sqrt(3T/2) V``). A state that stays bounded is a model
that does not wander off over a long reply. ``mixer="gdn2"`` keeps V4.2's.

**Channel-grouped decay** (``decay_group_size``; Solar Delta Attention,
arXiv:2612.08728). One decay gate per group of 16 key channels instead of one
per channel: the decay projection is 16 times smaller, and the paper's loss
stayed within 0.1% of per-channel decay.

**Millennium Vector Attention** (``mva_topics``; J. Jones, "Millennium Vector
Attention and Retcon Layers", Dec 2026). In every sliding-window layer each
key gets a soft topic ``u_j`` over ``mva_topics`` slots and a salience
``s_j``; each token a per-topic forget gate whose running sum ``P_i ≤ 0``
cools old topics; each query a wake vector ``w_i = 4 tanh(.)`` that can bring
a cooled topic back. The logit is ``q·k/sqrt(d) + s_j + (P_i - P_j)·u_j +
w_i·u_j``, computed as two extra key/query columns (Eq. 6), so no T×T bias is
built. Forget biases start spread over [1.5, 5.0] and the head gates at +1.5,
as in the paper. The paper's 8M-parameter models gained 0.017 nats and kept
their loss at 8× the training length.

**Prompt anchors** (``anchor_tokens``). The first ``anchor_tokens`` positions
stay visible to every sliding-window query after they leave the window
(the attention-sink idea of StreamingLLM; SinkTrack, arXiv:2604.10027, anchors
generation to the context the same way). With MVA's wake vectors a query can
return to the prompt's topic however long the reply has run.

**Loop renorm** (``loop_renorm``; Attention Drift, arXiv:2605.09992). The
residual stream is RMS-normalised before every pass of the looped core after
the first, so its size cannot grow pass after pass.

**Training signal** (``mtp_weight``, ``z_loss``). A LightMTP head
(arXiv:2610.06031): a two-layer GELU MLP reads the last hidden state at t and
predicts the (stop-gradient) hidden state entering the coda at
``t + mtp_offset``, with a cosine loss; it is only used in training. The
z-loss of IMU-1 (arXiv:2602.02522) keeps the logits' log-normaliser near 0.
:meth:`HyperNix0xV425Model.training_loss` runs the LM head and the loss in
chunks (:func:`hypernix.pascalfuse.linear_cross_entropy`), so the
``(tokens, vocab)`` logits never exist at once.

**Kernels.** With ``fused_kernels`` the RMSNorms, SwiGLUs, LM-head loss and
KDA+ decoding step use :mod:`hypernix.pascalfuse` where those kernels were
built and verified on the GPU, and PyTorch everywhere else (the same numbers).

Presets are sized for the **hnx-mini** tokenizer (7,498 tokens,
:mod:`hypernix.vocab`) and all stay under 15M parameters.

Not taken from the MVA paper: its weight-shared dual-stream Retcon layers
(HyperNix0xV5 adds them). Nothing here claims V4.2.5 beats V4.2: each change
helped in its paper, at its scale; together they are to be trained and measured.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from .hnx0xv3_3 import TidepoolCache
from .hnx0xv4 import Engram, GatedDeltaNet2, MoE, RMSNorm, SwiGLU, _rope
from .hnx0xv4_2 import GatedSWA, HyperNix0xV42Block, HyperNix0xV42Config, HyperNix0xV42Model

__all__ = ["ARCH", "ARCH_MOE", "V425_FAMILY", "MIXERS", "HyperNix0xV425Config", "HyperNix0xV425MoEConfig",
           "HyperNix0xV425Model", "KDAPlus", "MVASWA", "PRESETS", "MOE_PRESETS", "preset", "preset_moe",
           "is_v425_config", "config_from_dict", "kda_plus_chunked", "kda_plus_recurrent", "TRAINING_RECIPE",
           "training_recipe", "penalise_repeats"]

ARCH = "hypernix0x-v4.2.5"
ARCH_MOE = "hypernix0x-v4.2.5-moe"
V425_FAMILY = (ARCH, ARCH_MOE)
MIXERS = ("kda+", "gdn2")
HNX_MINI_SIZE = 7_498


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

@dataclass
class HyperNix0xV425Config(HyperNix0xV42Config):
    vocab_size: int = HNX_MINI_SIZE
    tokenizer: str = "hnx-mini"       # or "hnx47847"
    mixer: str = "kda+"               # the recurrent layers: KDA+ or V4.2's Gated DeltaNet-2
    decay_group_size: int = 16        # key channels per decay gate; 0: one gate per channel
    mva_topics: int = 8               # MVA topic slots per attention head; 0 turns MVA off
    anchor_tokens: int = 32           # the first tokens every SWA query can always see; 0: none
    loop_renorm: bool = True          # RMSNorm the residual before each pass of the core after the first
    mtp_weight: float = 0.1           # LightMTP's loss weight; 0 turns the head off
    mtp_offset: int = 2               # predict the hidden state this many tokens ahead
    z_loss: float = 1e-4
    ce_chunk: int = 2048              # tokens per chunk of the LM head in training_loss
    fused_kernels: bool = True        # use hypernix.pascalfuse where its kernels are built and verified
    # generate()'s defaults: a tiny model decoded greedily falls into loops ("the water cycle ... the
    # water cycle"), so V4.2.5 penalises tokens it has just written unless the caller says otherwise.
    repetition_penalty: float = 1.1   # CTRL-style: divide a recent token's positive logit by this; 1.0 turns it off
    repetition_window: int = 256      # how many of the last tokens (prompt included) the penalty looks at; 0: all
    no_repeat_ngram: int = 0          # ban an n-gram that already occurs in the text; 0 turns it off
    name: str = "hypernix0x-v4.2.5-custom"
    arch: str = field(default=ARCH)

    def __post_init__(self) -> None:
        super().__post_init__()
        self.arch = ARCH_MOE if self.n_experts else ARCH
        self.mixer = str(self.mixer).lower()
        if self.mixer not in MIXERS:
            raise ValueError(f"mixer is one of {', '.join(MIXERS)}")
        if self.mixer == "kda+" and self.erase_range > 1:
            raise ValueError("KDA+ needs erase_range <= 1 (b in (0, 1] keeps ||I - u u^T|| <= 1)")
        if self.decay_group_size < 0 or (self.decay_group_size and self.head_dim % self.decay_group_size):
            raise ValueError("decay_group_size is 0 or divides head_dim")
        if self.mva_topics < 0 or self.anchor_tokens < 0:
            raise ValueError("mva_topics and anchor_tokens are 0 (off) or more")
        if self.mtp_weight < 0 or self.mtp_offset < 1 or self.z_loss < 0 or self.ce_chunk < 1:
            raise ValueError("mtp_weight >= 0, mtp_offset >= 1, z_loss >= 0 and ce_chunk >= 1")
        if self.repetition_penalty < 1.0 or self.repetition_window < 0 or self.no_repeat_ngram < 0:
            raise ValueError("repetition_penalty >= 1.0 (1.0: off), repetition_window >= 0 and no_repeat_ngram >= 0")

    def decay_width(self) -> int:
        """Decay gates per recurrent head."""
        return self.head_dim // self.decay_group_size if self.decay_group_size else self.head_dim

    def backbone_params(self) -> int:
        with torch.device("meta"):
            model = HyperNix0xV425Model(replace(self, ngram_orders=[]))
        skip = {id(model.embed.weight), id(model.lm_head.weight)}
        return sum(p.numel() for p in model.parameters() if id(p) not in skip)

    def approx_params(self) -> int:
        with torch.device("meta"):
            model = HyperNix0xV425Model(self)
        return model.num_params()

    def inference_params(self) -> int:
        """Parameters a generating model uses (the LightMTP head is training-only)."""
        with torch.device("meta"):
            model = HyperNix0xV425Model(self)
        mtp = sum(p.numel() for p in model.mtp_head.parameters()) if model.mtp_head is not None else 0
        return model.num_params() - mtp

    def estimates(self) -> dict[str, Any]:
        out = super().estimates()
        on = [name for name, flag in ((f"{self.mixer.upper()}", True),
                                      (f"grouped decay/{self.decay_group_size}", self.decay_group_size > 0),
                                      (f"MVA x{self.mva_topics}", self.mva_topics > 0),
                                      (f"{self.anchor_tokens} anchors", self.anchor_tokens > 0),
                                      ("loop renorm", self.loop_renorm), ("LightMTP", self.mtp_weight > 0))
              if flag]
        out["v4_2_5"] = ", ".join(on)
        if self.mixer == "kda+":
            out["layers"] = str(out.get("layers", "")).replace("GDN-2", "KDA+")
        out["tokenizer"] = self.tokenizer
        return out

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> HyperNix0xV425Config:
        target: type[HyperNix0xV425Config] = cls
        if cls is HyperNix0xV425Config and (str(data.get("arch", "")).lower() == ARCH_MOE or data.get("n_experts")):
            target = HyperNix0xV425MoEConfig
        return target(**{k: v for k, v in data.items() if k in target.__dataclass_fields__})

    @classmethod
    def load(cls, path: str | Path) -> HyperNix0xV425Config:
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


@dataclass
class HyperNix0xV425MoEConfig(HyperNix0xV425Config):
    n_experts: int = 4
    name: str = "hypernix0x-v4.2.5-moe-custom"


def is_v425_config(data: Any) -> bool:
    arch = data.get("arch") if isinstance(data, dict) else getattr(data, "arch", "")
    return str(arch or "").lower() in V425_FAMILY


def config_from_dict(data: dict[str, Any]) -> HyperNix0xV425Config:
    return HyperNix0xV425Config.from_dict(data)


# ---------------------------------------------------------------------------
# KDA+: the recurrence and its chunkwise form
# ---------------------------------------------------------------------------

def _kda_terms(k: torch.Tensor, g: torch.Tensor, b: torch.Tensor, v: torch.Tensor,
               w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``(u, r, z)``: the symmetric erase key, the decay-regulated residual write key, the value."""
    u = b.sqrt() * k
    # 1 - d², with d = exp(g); clamped so sqrt's gradient stays finite where d is ~1
    r = torch.sqrt((-torch.expm1(2 * g)).clamp(min=1e-6)) * (k - u)
    return u, r, w * v


def kda_plus_recurrent(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, g: torch.Tensor, b: torch.Tensor,
                       w: torch.Tensor, state: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """Token by token (Eq. 14). q, k, g, b: (B, H, T, d_k); v, w: (B, H, T, d_v). Float32 state."""
    B, H, T, dk = k.shape
    dv = v.shape[-1]
    S = state.float() if state is not None else k.new_zeros(B, H, dk, dv, dtype=torch.float32)
    u, r, z = _kda_terms(k.float(), g.float(), b.float(), v.float(), w.float())
    d = torch.exp(g.float())
    outs = []
    for t in range(T):
        DS = d[:, :, t, :, None] * S
        a = torch.einsum("bhk,bhkv->bhv", u[:, :, t], DS)
        S = DS - u[:, :, t, :, None] * a[:, :, None] + (u[:, :, t] + r[:, :, t])[..., None] * z[:, :, t, None]
        outs.append(torch.einsum("bhkv,bhk->bhv", S, q[:, :, t].float()))
    return torch.stack(outs, dim=2), S


def kda_plus_chunked(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, g: torch.Tensor, b: torch.Tensor,
                     w: torch.Tensor, state: torch.Tensor | None = None,
                     chunk: int = 64) -> tuple[torch.Tensor, torch.Tensor]:
    """The chunkwise-parallel form (Eqs. 19–24): a unit-triangular solve inside a chunk, the state across.

    With γ the running decay inside a chunk, E = γ⊙u, Ū = u/γ, R̄ = r/γ, L = tril(EŪᵀ,-1),
    J = tril(ER̄ᵀ,-1): (I + L) Δ = (I - J) Z - E S_in gives the corrections Δ, and
    O = Q_γ S_in + tril(Q_γ Ūᵀ) Δ + tril(Q_γ R̄ᵀ) Z,  S_out = γ_C S_in + Ū_tailᵀ Δ + R̄_tailᵀ Z.
    """
    B, H, T, dk = k.shape
    dv = v.shape[-1]
    f32 = torch.float32
    u, r, z = _kda_terms(k.to(f32), g.to(f32), b.to(f32), v.to(f32), w.to(f32))
    q, g = q.to(f32), g.to(f32)
    C = min(chunk, max(1, T))
    pad = (-T) % C
    if pad:
        # Zero keys and queries, no decay: the state passes through padding untouched.
        q, u, r, g = (F.pad(x, (0, 0, 0, pad)) for x in (q, u, r, g))
        z = F.pad(z, (0, 0, 0, pad))
    N = (T + pad) // C
    q, u, r, z, g = (x.reshape(B, H, N, C, x.shape[-1]) for x in (q, u, r, z, g))
    G = g.cumsum(dim=3)
    E = torch.exp(G) * u
    Ub = torch.exp(-G) * u
    Rb = torch.exp(-G) * r
    Qg = torch.exp(G) * q
    eye = torch.eye(C, dtype=f32, device=k.device)
    L = torch.tril(E @ Ub.transpose(-1, -2), diagonal=-1)
    J = torch.tril(E @ Rb.transpose(-1, -2), diagonal=-1)
    A = torch.linalg.solve_triangular(eye + L, eye.expand_as(L), upper=False, unitriangular=True)
    W = A @ E                                                   # Δ = U - W S_in
    U = A @ (z - J @ z)
    Pu = torch.tril(Qg @ Ub.transpose(-1, -2))
    Pr = torch.tril(Qg @ Rb.transpose(-1, -2))
    G_last = G[:, :, :, -1:, :]
    U_tail = torch.exp(G_last - G) * u
    R_tail = torch.exp(G_last - G) * r
    decay = torch.exp(G_last.squeeze(3))
    S = state.to(f32) if state is not None else k.new_zeros(B, H, dk, dv, dtype=f32)
    outs = []
    for n in range(N):
        D = U[:, :, n] - W[:, :, n] @ S
        outs.append(Qg[:, :, n] @ S + Pu[:, :, n] @ D + Pr[:, :, n] @ z[:, :, n])
        S = (decay[:, :, n, :, None] * S + U_tail[:, :, n].transpose(-1, -2) @ D
             + R_tail[:, :, n].transpose(-1, -2) @ z[:, :, n])
    o = torch.stack(outs, dim=2).reshape(B, H, N * C, dv)[:, :, :T]
    return o, S


class KDAPlus(GatedDeltaNet2):
    """V4's Gated DeltaNet-2 layer with KDA+'s update and channel-grouped decay gates."""

    def __init__(self, cfg: HyperNix0xV425Config) -> None:
        super().__init__(cfg)
        H, G = cfg.n_heads, cfg.decay_width()
        if G != cfg.head_dim:
            self.decay_proj = nn.Linear(cfg.d_model, H * G, bias=False)
            dt = torch.exp(torch.empty(H * G).uniform_(math.log(1e-3), math.log(1e-1)))
            self.dt_bias = nn.Parameter(dt + torch.log(-torch.expm1(-dt)))

    def forward(self, x: torch.Tensor, cache: dict[str, Any] | None = None) -> torch.Tensor:
        cfg: Any = self.cfg
        B, T, _ = x.shape
        H, dh, G = cfg.n_heads, cfg.head_dim, cfg.decay_width()
        get = (lambda key: cache.get(key)) if cache is not None else (lambda key: None)
        q, qc = self.q_conv(self.q_proj(x), get("q_conv"))
        k, kc = self.k_conv(self.k_proj(x), get("k_conv"))
        v, vc = self.v_conv(self.v_proj(x), get("v_conv"))
        q, k, v = F.silu(q), F.silu(k), F.silu(v)

        def heads(t: torch.Tensor, width: int = dh) -> torch.Tensor:
            return t.reshape(B, T, H, width).transpose(1, 2)

        q = F.normalize(heads(q).float(), dim=-1) * dh ** -0.5
        k = F.normalize(heads(k).float(), dim=-1)
        v = heads(v).float()
        b = heads(torch.sigmoid(self.erase_proj(x)).float()) * cfg.erase_range
        w = heads(torch.sigmoid(self.write_proj(x)).float())
        f = self.decay_proj(x).float() + self.dt_bias.float()
        g = -torch.exp(self.A_log.float()).repeat_interleave(G) * F.softplus(f)
        g = heads(g.clamp(min=cfg.decay_floor), G)
        if G != dh:
            g = g.repeat_interleave(dh // G, dim=-1)
        state = get("S")
        if T == 1 and state is not None:
            from hypernix.pascalfuse import kda_step

            o, S = kda_step(*(t[:, :, 0] for t in (q, k, v, g, b, w)), state.float().contiguous())
            o = o[:, :, None]
        else:
            o, S = kda_plus_chunked(q, k, v, g, b, w, state, cfg.chunk_size)
        if cache is not None:
            cache.update(S=S, q_conv=qc, k_conv=kc, v_conv=vc)
        o = self.o_norm(o.to(x.dtype)).transpose(1, 2).reshape(B, T, H * dh)
        return self.o_proj(o * F.silu(self.gate_proj(x)))


# ---------------------------------------------------------------------------
# Sliding-window attention with MVA and prompt anchors
# ---------------------------------------------------------------------------

def _cat(a: torch.Tensor | None, b: torch.Tensor) -> torch.Tensor:
    return b if a is None else torch.cat([a, b], dim=2)


class MVASWA(GatedSWA):
    """V4.2's gated sliding-window attention plus Millennium Vector Attention and prompt anchors.

    The MVA terms ride along with the keys and values in the cache: per key its
    topic ``u``, salience ``s`` and running forget sum ``P`` (fp32), and the
    layer's ``P`` at the last token seen. Anchor keys (positions below
    ``anchor_tokens``) are kept exactly, apart from the window."""

    def __init__(self, cfg: HyperNix0xV425Config, ctx: dict[str, Any]) -> None:
        super().__init__(cfg, ctx)
        Hq, du = cfg.attn_heads, cfg.mva_topics
        self.du = du
        if du:
            d = cfg.d_model
            self.mva_u = nn.Linear(d, Hq * du, bias=False)
            self.mva_f = nn.Linear(d, Hq * du, bias=True)
            self.mva_w = nn.Linear(d, Hq * du, bias=False)
            self.mva_s = nn.Linear(d, Hq, bias=False)

    def reset_mva_bias(self) -> None:
        """Retention starts at sigmoid(1.5..5.0) over the topics (half-lives of ~3.5 to ~100 tokens)."""
        if self.du:
            with torch.no_grad():
                self.mva_f.bias.copy_(torch.linspace(1.5, 5.0, self.du).repeat(self.cfg.attn_heads))  # type: ignore[attr-defined]

    def _mva(self, x: torch.Tensor, P0: torch.Tensor | None) -> tuple[torch.Tensor, ...]:
        """``(u, s, P, wake)`` in (B, Hq, T, ·), fp32; P continues from *P0* (B, Hq, du)."""
        cfg: Any = self.cfg
        B, T, _ = x.shape
        Hq, du = cfg.attn_heads, self.du
        u = torch.softmax(self.mva_u(x).float().view(B, T, Hq, du), dim=-1).transpose(1, 2)
        logf = F.logsigmoid(self.mva_f(x).float()).view(B, T, Hq, du).transpose(1, 2)
        P = logf.cumsum(dim=2)
        if P0 is not None:
            P = P + P0[:, :, None]
        wake = 4 * torch.tanh(self.mva_w(x).float()).view(B, T, Hq, du).transpose(1, 2)
        s = self.mva_s(x).float().view(B, T, Hq).transpose(1, 2)
        return u, s, P, wake

    def forward(self, x: torch.Tensor, positions: torch.Tensor,  # type: ignore[override]
                cache: TidepoolCache | None = None) -> torch.Tensor:
        cfg: Any = self.cfg
        kq, vq = self.quantizers()
        fake = bool(self.training and self.fake_quant and kq is not None and vq is not None)
        B, T, _ = x.shape
        Hq, Hk, hd = cfg.attn_heads, cfg.n_kv_heads, cfg.attn_head_dim
        rep = Hq // Hk
        A, win = cfg.anchor_tokens, cfg.window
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
        st: dict[str, Any] = getattr(cache, "mva", None) or {} if cache is not None else {}
        mva = self._mva(x, st.get("P_last")) if self.du else None

        # The keys: anchors (outside the window), the cached window, this call's tokens.
        kpos = positions
        # Where each key came from: 0 this call, 1 the cached window, 2 the stored prompt anchors.
        Ks, Vs, kind = [K], [V], [torch.zeros_like(positions)]
        extra: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = [mva[:3]] if mva is not None else []
        if cache is not None and cache.window_len():
            kp, vp = cache.window()
            if kp is None or vp is None:
                raise RuntimeError("the attention cache reports a window but holds no keys")
            start = int(positions[0])
            n = kp.shape[2]
            Ks.insert(0, kp.to(K.dtype))
            Vs.insert(0, vp.to(V.dtype))
            kpos = torch.cat([torch.arange(start - n, start, device=x.device), kpos])
            kind.insert(0, torch.ones(n, dtype=positions.dtype, device=x.device))
            if mva is not None:
                extra.insert(0, (st["u"][:, :, -n:], st["s"][:, :, -n:], st["P"][:, :, -n:]))
        anchor = getattr(cache, "anchor", None) if cache is not None else None
        if anchor is not None:
            Ks.insert(0, anchor["k"].to(K.dtype))
            Vs.insert(0, anchor["v"].to(V.dtype))
            n = anchor["k"].shape[2]
            kpos = torch.cat([torch.arange(n, device=x.device), kpos])
            kind.insert(0, torch.full((n,), 2, dtype=positions.dtype, device=x.device))
            if mva is not None:
                extra.insert(0, (anchor["u"], anchor["s"], anchor["P"]))
        K_all, V_all = torch.cat(Ks, 2), torch.cat(Vs, 2)
        source = torch.cat(kind)[None, :]
        causal = kpos[None, :] <= positions[:, None]
        in_window = kpos[None, :] > positions[:, None] - win
        # Every key is read once: an anchor from the anchor store only once it has left the window,
        # a cached window key only inside the window, a key of this call as in the full pass.
        mask = causal & torch.where(source == 2, ~in_window,
                                    torch.where(source == 1, in_window, in_window | (kpos[None, :] < A)))
        Kr, Vr = K_all.repeat_interleave(rep, dim=1), V_all.repeat_interleave(rep, dim=1)
        if mva is None:
            y = F.scaled_dot_product_attention(q, Kr, Vr, attn_mask=mask)
        else:
            u_q, s_q, P_q, wake = mva
            u_k = torch.cat([e[0] for e in extra], 2)
            s_k = torch.cat([e[1] for e in extra], 2)
            P_k = torch.cat([e[2] for e in extra], 2)
            # Eq. 6 with a shift: (P_i - p)·u_j + w_i·u_j + s_j - (P_j - p)·u_j, p a reference
            # inside this call, so the extra columns stay small however far the text has run.
            p_ref = P_q[:, :, T // 2:T // 2 + 1]
            PQ = P_q - p_ref + wake
            bk = s_k - ((P_k - p_ref) * u_k).sum(-1)
            qa = torch.cat([q.float() * hd ** -0.5, PQ, torch.ones_like(s_q)[..., None]], -1)
            ka = torch.cat([Kr.float(), u_k, bk[..., None]], -1)
            y = F.scaled_dot_product_attention(qa, ka, Vr.float(), attn_mask=mask, scale=1.0).to(q.dtype)
        if self.gate_proj is not None:
            y = y * torch.sigmoid(self.gate_proj(x)).transpose(1, 2).unsqueeze(-1)
        if cache is not None:
            self._remember(cache, k, v, positions, mva, A)
        return self.o_proj(y.transpose(1, 2).reshape(B, T, Hq * hd))

    def _remember(self, cache: TidepoolCache, k: torch.Tensor, v: torch.Tensor, positions: torch.Tensor,
                  mva: tuple[torch.Tensor, ...] | None, A: int) -> None:
        cfg: Any = self.cfg
        start = int(positions[0])
        if A and start < A:
            take = min(A - start, k.shape[2])
            old: dict[str, Any] = getattr(cache, "anchor", None) or {}
            new = {"k": _cat(old.get("k"), k[:, :, :take].detach()), "v": _cat(old.get("v"), v[:, :, :take].detach())}
            if mva is not None:
                for name, t in zip(("u", "s", "P"), mva[:3], strict=True):
                    new[name] = _cat(old.get(name), t[:, :, :take].detach())
            cache.anchor = new  # type: ignore[attr-defined]
        cache.push_window(k, v, keep=max(0, cfg.window - 1), recent=cfg.kv_recent)
        cache.end = int(positions[-1]) + 1
        if mva is not None:
            st: dict[str, Any] = getattr(cache, "mva", None) or {}
            n = cache.window_len()
            u, s, P, _ = mva
            st = {name: _cat(st.get(name), t.detach())[:, :, -n:] if n else t[:, :, :0].detach()
                  for name, t in (("u", u), ("s", s), ("P", P))}
            st["P_last"] = P[:, :, -1].detach()
            cache.mva = st  # type: ignore[attr-defined]


# ---------------------------------------------------------------------------
# Fused modules (the same parameters, the pascalfuse ops)
# ---------------------------------------------------------------------------

class FusedRMSNorm(RMSNorm):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        from hypernix.pascalfuse import rms_norm

        return rms_norm(x, self.weight, self.eps)


class FusedSwiGLU(SwiGLU):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        from hypernix.pascalfuse import swiglu

        return self.down_proj(swiglu(self.gate_proj(x), self.up_proj(x)))


# ---------------------------------------------------------------------------
# The block and the model
# ---------------------------------------------------------------------------

class HyperNix0xV425Block(HyperNix0xV42Block):
    """V4.2's block with KDA+ as the recurrent mixer and MVA in the sliding-window layers."""

    def __init__(self, cfg: HyperNix0xV425Config, kind: str, engram: Engram | None, index: int,
                 ctx: dict[str, Any]) -> None:
        super().__init__(cfg, kind, engram, index, ctx)
        if kind == "gdn" and cfg.mixer == "kda+":
            self.mixer = KDAPlus(cfg)
        elif kind == "swa":
            self.mixer = MVASWA(cfg, ctx)


class HyperNix0xV425Model(HyperNix0xV42Model):
    """``forward(input_ids)`` returns logits ``(B, T, V)``; ``forward(input_ids, labels=)`` returns
    ``{"loss": ...}``; ``training_loss(x, y)`` is the training objective; ``new_cache()`` and
    ``forward(ids, cache=)`` decode, ``generate`` continues."""

    Block = HyperNix0xV425Block

    def __init__(self, cfg: HyperNix0xV425Config) -> None:
        super().__init__(cfg)
        d = cfg.d_model
        self.loop_norm = RMSNorm(d, cfg.norm_eps) if cfg.loop_renorm else None
        self.mtp_head: nn.Module | None = None
        if cfg.mtp_weight > 0:
            self.mtp_head = nn.Sequential(nn.Linear(d, 2 * d, bias=False), nn.GELU(), nn.Linear(2 * d, d, bias=False))
        self.last_losses: dict[str, float] = {}
        if cfg.fused_kernels:
            for module in self.modules():
                if type(module) is RMSNorm:
                    module.__class__ = FusedRMSNorm
                elif type(module) is SwiGLU:
                    module.__class__ = FusedSwiGLU

    def _init_weights(self) -> None:
        super()._init_weights()
        for block in self.blocks:
            mixer: Any = block.mixer
            if isinstance(mixer, MVASWA) and mixer.du:
                mixer.reset_mva_bias()
                if mixer.gate_proj is not None:
                    nn.init.constant_(mixer.gate_proj.bias, 1.5)

    # -- the trunk ---------------------------------------------------------------

    def _trunk(self, input_ids: torch.Tensor, loops: int | None, cache: Any,
               inputs_embeds: torch.Tensor | None) -> tuple[torch.Tensor, torch.Tensor]:
        """``(last hidden state, hidden state entering the coda)``, both before ``norm_out``."""
        cfg = self.cfg
        if cache is not None:
            if self.training:
                raise ValueError("the cache is for inference; call model.eval() first")
            if loops is not None and loops != cache.loops:
                raise ValueError(f"this cache was made for {cache.loops} loops")
            loops = cache.loops
        else:
            loops = loops or cfg.n_loops
            if input_ids.shape[1] > cfg.max_seq_len:
                input_ids = input_ids[:, -cfg.max_seq_len:]
                if inputs_embeds is not None:
                    inputs_embeds = inputs_embeds[:, -cfg.max_seq_len:]
        if not 1 <= loops <= cfg.max_loops:
            raise ValueError(f"loops must be between 1 and {cfg.max_loops}")
        on = bool(cache is None and self.training and cfg.kv_bits and cfg.kv_qat > 0
                  and float(torch.rand(())) < cfg.kv_qat)
        for block in self.blocks:
            mixer: Any = block.mixer
            if hasattr(mixer, "fake_quant"):
                mixer.fake_quant = on
        start = cache.seen if cache is not None else 0
        T = input_ids.shape[1]
        positions = torch.arange(start, start + T, device=input_ids.device)
        tokens = self.compress[input_ids]
        pad = int(self.compress[self.pad_id])

        def run(i: int, x: torch.Tensor, name: str) -> torch.Tensor:
            return self.blocks[i](x, tokens, positions, pad, None if cache is None else cache.layer(name, i))

        P, K = cfg.n_prelude, cfg.n_core
        x = self.embed(input_ids) if inputs_embeds is None else inputs_embeds
        for i in range(P):
            x = run(i, x, str(i))
        e = self.inject_norm(x) * self.inject_scale
        h = x
        for p in range(loops):
            if p and self.loop_norm is not None:
                h = self.loop_norm(h)
            h = h + e + self.loop_embed.weight[p]
            for i in range(P, P + K):
                h = run(i, h, f"{i}.{p}")
        mid = h
        h = self._coda(h, positions, cache, run)
        if cache is not None:
            cache.seen = start + T
        self.last_run = {"loops": loops}
        return h, mid

    def _coda(self, h: torch.Tensor, positions: torch.Tensor, cache: Any, run: Any) -> torch.Tensor:
        """The layers after the looped core (HyperNix0xV5 replaces them)."""
        cfg = self.cfg
        for i in range(cfg.n_layers - cfg.n_coda, cfg.n_layers):
            h = run(i, h, str(i))
        return h

    def forward(self, input_ids: torch.Tensor, attn_mask: torch.Tensor | None = None,  # type: ignore[override]
                loops: int | None = None, cache: Any = None, inputs_embeds: torch.Tensor | None = None,
                labels: torch.Tensor | None = None) -> Any:
        if labels is not None:
            return {"loss": self.training_loss(input_ids, labels, loops=loops)}
        self._ctx.clear()
        try:
            h, _ = self._trunk(input_ids, loops, cache, inputs_embeds)
        finally:
            self._ctx.clear()
        return self.lm_head(self.norm_out(h))

    def training_loss(self, input_ids: torch.Tensor, labels: torch.Tensor, loops: int | None = None) -> torch.Tensor:
        """Next-token cross-entropy (+ z-loss) through the chunked LM head, plus LightMTP and the
        router balance. *labels* is *input_ids* shifted by one (``-100`` is ignored)."""
        from hypernix.pascalfuse import linear_cross_entropy

        cfg = self.cfg
        self._ctx.clear()
        try:
            h, mid = self._trunk(input_ids, loops, None, None)
        finally:
            self._ctx.clear()
        hn = self.norm_out(h)
        T = hn.shape[1]
        if labels.shape[1] != T:
            labels = labels[:, -T:]
        ce = linear_cross_entropy(hn, self.lm_head.weight, labels, chunk=cfg.ce_chunk, z_loss=cfg.z_loss)
        loss = ce
        logs = {"ce": float(ce.detach())}
        o = cfg.mtp_offset
        if self.mtp_head is not None and T > o:
            pred = self.mtp_head(hn[:, :-o])
            target = mid[:, o:].detach()
            mtp = (1 - F.cosine_similarity(pred.float(), target.float(), dim=-1)).mean()
            loss = loss + cfg.mtp_weight * mtp
            logs["mtp"] = float(mtp.detach())
        if any(isinstance(b.ffn, MoE) for b in self.blocks):
            aux = self.aux_loss
            loss = loss + aux
            logs["router"] = float(aux.detach())
        self.last_losses = logs
        return loss

    def auxiliary_loss(self, labels: torch.Tensor) -> torch.Tensor:
        """For trainers that compute the cross-entropy themselves: the router balance only."""
        return self.aux_loss if any(isinstance(b.ffn, MoE) for b in self.blocks) else torch.zeros(())

    # -- decoding ------------------------------------------------------------------

    @torch.no_grad()
    def generate(self, input_ids: torch.Tensor, max_new_tokens: int = 64, temperature: float = 0.0,  # type: ignore[override]
                 loops: int | None = None, use_cache: bool = True, *, top_k: int = 0, top_p: float = 1.0,
                 repetition_penalty: float | None = None, repetition_window: int | None = None,
                 no_repeat_ngram: int | None = None) -> torch.Tensor:
        """Greedy or sampled continuation from the cache, with the config's repetition defaults.

        ``repetition_penalty``, ``repetition_window`` and ``no_repeat_ngram`` default to the
        config's (1.1, 256 and 0 for a new model); pass ``repetition_penalty=1.0`` for plain
        greedy decoding. ``top_k`` and ``top_p`` apply only when sampling (``temperature > 0``)."""
        cfg = self.cfg
        penalty = cfg.repetition_penalty if repetition_penalty is None else float(repetition_penalty)
        window = cfg.repetition_window if repetition_window is None else int(repetition_window)
        ngram = cfg.no_repeat_ngram if no_repeat_ngram is None else int(no_repeat_ngram)
        if penalty < 1.0 or window < 0 or ngram < 0:
            raise ValueError("repetition_penalty >= 1.0, repetition_window >= 0 and no_repeat_ngram >= 0")
        was_training = self.training
        self.eval()
        ids = input_ids
        cache = self.new_cache(loops) if use_cache else None
        logits = (self(ids, cache=cache) if cache is not None else self(ids, loops=loops))[:, -1]
        for step in range(max_new_tokens):
            logits = penalise_repeats(logits.float(), ids, penalty, window, ngram)
            nxt = _pick(logits, temperature, top_k, top_p)
            ids = torch.cat([ids, nxt], dim=1)
            if step + 1 < max_new_tokens:
                logits = (self(nxt, cache=cache) if cache is not None else self(ids, loops=loops))[:, -1]
        if cache is not None:
            self.last_cache = cache.stats()
        self.train(was_training)
        return ids


def penalise_repeats(logits: torch.Tensor, ids: torch.Tensor, penalty: float = 1.1, window: int = 256,
                     no_repeat_ngram: int = 0) -> torch.Tensor:
    """*logits* (B, V) for the next token after *ids* (B, T), with recent tokens penalised.

    The penalty is CTRL's (Keskar et al. 2019, as in Transformers' ``repetition_penalty``): a
    positive logit of a token among the last *window* tokens is divided by *penalty*, a negative
    one multiplied. ``no_repeat_ngram=n`` bans each token that would complete an n-gram already
    in *ids*. A new tensor; *logits* is left as it was."""
    out = logits.clone()
    if penalty > 1.0 and ids.shape[1]:
        recent = ids if window <= 0 else ids[:, -window:]
        picked = out.gather(1, recent)
        out.scatter_(1, recent, torch.where(picked > 0, picked / penalty, picked * penalty))
    n = no_repeat_ngram
    if n > 0 and ids.shape[1] >= n:
        rows = ids.tolist()
        for b, row in enumerate(rows):
            prefix = tuple(row[len(row) - n + 1:]) if n > 1 else ()
            banned = {row[i + n - 1] for i in range(len(row) - n + 1) if tuple(row[i:i + n - 1]) == prefix}
            if banned:
                out[b, list(banned)] = float("-inf")
    return out


def _pick(logits: torch.Tensor, temperature: float, top_k: int, top_p: float) -> torch.Tensor:
    """The next token (B, 1): argmax, or a sample with top-k / nucleus filtering."""
    if temperature <= 0:
        return logits.argmax(-1, keepdim=True)
    z = logits / temperature
    if top_k > 0 and top_k < z.shape[-1]:
        kth = z.topk(top_k, dim=-1).values[:, -1:]
        z = z.masked_fill(z < kth, float("-inf"))
    if top_p < 1.0:
        order = z.sort(dim=-1, descending=True)
        probs = torch.softmax(order.values, -1)
        drop = probs.cumsum(-1) - probs > top_p          # keep the smallest set reaching top_p (the top one always)
        z = z.scatter(1, order.indices, order.values.masked_fill(drop, float("-inf")))
    return torch.multinomial(torch.softmax(z, -1), 1)


# ---------------------------------------------------------------------------
# Presets: hnx-mini sizes, all under 15M parameters
# ---------------------------------------------------------------------------

_MINI: dict[str, Any] = dict(vocab_size=HNX_MINI_SIZE, tokenizer="hnx-mini", attn_every=2, n_kv_heads=2,
                             chunk_size=32, ngram_heads=2, ngram_ratio=0.25, kv_recent=64)

PRESETS: dict[str, dict[str, Any]] = {
    # ~3.2M: a CPU-trainable smoke-test size
    "mini-3m": dict(_MINI, d_model=160, n_layers=4, n_heads=2, attn_heads=4, d_ff=448, ngram_ratio=0.15,
                    max_seq_len=512, window=256, n_loops=2, tide_chunk=32, n_slots=8, anchor_tokens=32),
    # ~7.9M: the MVA paper's scale (d=256, 4 heads of 64)
    "mini-8m": dict(_MINI, d_model=256, n_layers=6, n_heads=4, attn_heads=4, d_ff=576, ngram_ratio=0.1,
                    max_seq_len=1024, window=512, n_loops=2, tide_chunk=32, n_slots=8, anchor_tokens=64),
    # ~14.4M: the largest that stays under 15M
    "mini-14m": dict(_MINI, d_model=320, n_layers=8, n_heads=5, attn_heads=5, n_kv_heads=1, d_ff=704,
                     ngram_ratio=0.1, max_seq_len=1024, window=512, n_loops=2, tide_chunk=32, n_slots=16,
                     anchor_tokens=64),
}
#: mini-14m for an 8 GB GTX 1080: fp32 (Pascal's fp16 math runs at 1/64), 1024 tokens.
PRESETS["gtx1080"] = dict(PRESETS["mini-14m"], precision="fp32", attn_implementation="sdpa")

#: Mixtures of experts with the same active width as the dense presets, still under 15M in all.
MOE_PRESETS: dict[str, dict[str, Any]] = {
    "mini-3m": dict(PRESETS["mini-3m"], n_experts=4, experts_active=1, expert_d_ff=224),
    "mini-8m": dict(PRESETS["mini-8m"], n_experts=4, experts_active=1, expert_d_ff=288),
}

#: A starting recipe for these sizes, from the papers this architecture uses: the MVA
#: paper's AdamW at 3e-3 for 8M models with 1% warmup, a flat phase and a 20% decay
#: (IMU-1 found 20% of 1-sqrt decay matched cosine at 70M), z-loss 1e-4, fp32 on Pascal.
#: ``seq_len`` 0 trains at the config's ``max_seq_len``: a model trained only on 512-token
#: windows has never seen the positions past 512 that a 1664-token context promises.
TRAINING_RECIPE: dict[str, Any] = {
    "optimizer": "adamw", "learning_rate": 3e-3, "min_learning_rate": 0.0, "betas": (0.9, 0.95),
    "weight_decay": 0.1, "scheduler": "wsd", "warmup_fraction": 0.01, "decay_fraction": 0.2,
    "grad_clip": 1.0, "dtype": "float32", "seq_len": 0, "batch_tokens": 32_768,
}

#: Above this many parameters the recipe's learning rate shrinks with 1 / sqrt(params), to 6e-4
#: at the least; 3e-3 is the MVA paper's rate for its 8M models, not a rate tested at 77M.
_RECIPE_FULL_LR_PARAMS = 15_000_000
_RECIPE_MIN_LR = 6e-4


def training_recipe(cfg: HyperNix0xV425Config) -> dict[str, Any]:
    """:data:`TRAINING_RECIPE` for *cfg*: ``seq_len`` filled in, the learning rate scaled by size.

    hyperNix.4.0.1-nano-core (3.5M parameters) trained at a peak of 2e-4, an order of magnitude
    under what models that small take, and ended underfit; this is what ``hnx brew train`` uses
    for V4.2.5 and V5 when no ``--lr`` is given."""
    out = dict(TRAINING_RECIPE)
    out["seq_len"] = int(out["seq_len"]) or int(cfg.max_seq_len)
    params = cfg.inference_params()
    lr = float(out["learning_rate"])
    if params > _RECIPE_FULL_LR_PARAMS:
        lr = max(_RECIPE_MIN_LR, lr * math.sqrt(_RECIPE_FULL_LR_PARAMS / params))
    out["learning_rate"] = lr
    out["params"] = params
    return out


def preset(name: str) -> HyperNix0xV425Config:
    key = name.lower().removeprefix("hypernix0x-v4.2.5-")
    if key not in PRESETS:
        raise ValueError(f"Unknown V4.2.5 preset {name!r}. Choose: {', '.join(PRESETS)}")
    return HyperNix0xV425Config(name=f"hypernix0x-v4.2.5-{key}", **PRESETS[key])


def preset_moe(name: str) -> HyperNix0xV425MoEConfig:
    key = name.lower().removeprefix("hypernix0x-v4.2.5-moe-")
    if key not in MOE_PRESETS:
        raise ValueError(f"Unknown V4.2.5-MoE preset {name!r}. Choose: {', '.join(MOE_PRESETS)}")
    return HyperNix0xV425MoEConfig(name=f"hypernix0x-v4.2.5-moe-{key}", **MOE_PRESETS[key])
