"""hypernix.models.hnx0xv4 — HyperNix0xV4 and V4-MoE: Gated DeltaNet-2, sliding-window attention, n-gram memory.

New in 0.73.2, experimental. Built with ``hnx brew new --preset NAME -E v4``
(``-E v4-moe`` for the mixture of experts); the default vocabulary is
:mod:`hypernix.vocab`'s 47,847-token ``hnx47847``.

**Token mixing: Gated DeltaNet-2** (Hatamizadeh, Choi and Kautz, *Gated
DeltaNet-2: Decoupling Erase and Write in Linear Attention*, arXiv:2605.22791).
Each head keeps a ``d_k × d_v`` state ``S`` and updates it per token as::

    S_t = (I − k_t (b_t ⊙ k_t)ᵀ) Diag(α_t) S_{t−1} + k_t (w_t ⊙ v_t)ᵀ,     o_t = S_tᵀ q_t

with a channel-wise decay ``α_t = exp(g_t)``, ``g_t = −exp(a) ⊙ softplus(W_f x_t + δ)``,
a channel-wise *erase* gate ``b_t = σ(W_b x_t)`` over the key dimension and
a separate *write* gate ``w_t = σ(W_w x_t)`` over the value dimension (Gated
DeltaNet ties both to one scalar β). q, k and v go through a short causal
convolution and SiLU, q and k are L2-normalised per head, and the output is
RMS-normalised per head and gated by ``SiLU(W_g x)``. Training runs the
paper's chunkwise form (the WY/UT solve, Eqs. 20–25); decoding the
recurrence; both are checked against each other. One departure: the
per-token log-decay is floored at ``decay_floor`` (−1 by default, so each
step keeps at least e⁻¹ of each channel) so the chunk form's ``exp(−G)``
factors stay inside float32 for a 64-token chunk.

**Sliding-window attention** every ``attn_every``-th layer (the paper's
hybrid cell is [GDN-2, MLP, SWA, MLP]: ``attn_every=2``), grouped-query, RoPE.

**N-gram memory: Engram** (DeepSeek, *Conditional Memory via Scalable
Lookup*, arXiv:2601.07372). At a few layers, the last 2 and 3 tokens
(after folding tokens that differ only in case, accents or spacing into one
id) are hashed by several heads each (multiplicative-XOR, prime-sized
tables) into embedding tables; the concatenated lookups are gated by their
agreement with the hidden state, pass a zero-initialised causal depthwise
convolution, and are added to the residual stream before the layer's mixer.
Lookups cost no FLOPs to speak of, so the tables are where the model
*scales with size*: unless ``ngram_table`` is set, the rows per table follow
the model, sized so the memory holds ``ngram_ratio`` of the backbone's
parameters (dense) or the share the Engram paper found best of the sparse
budget (about a quarter, with three quarters in experts) for V4-MoE.

**V4-MoE** replaces each MLP with ``n_shared_experts`` always-on experts and
``n_experts`` routed ones, ``experts_active`` per token (softmax top-k,
switch-style balance loss in ``aux_loss``).

``forward(input_ids)`` returns logits; ``new_cache()`` and
``forward(ids, cache=)`` decode a token (or a prompt) at a time from the
recurrent states, the attention window and the n-gram history.
"""
from __future__ import annotations

import json
import math
import unicodedata
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = ["ARCH", "ARCH_MOE", "V4_FAMILY", "HyperNix0xV4Config", "HyperNix0xV4MoEConfig", "HyperNix0xV4Model",
           "V4Cache", "PRESETS", "MOE_PRESETS", "preset", "preset_moe", "is_v4_config", "config_from_dict",
           "gdn2_recurrent", "gdn2_chunked", "compression_table", "next_prime"]

ARCH = "hypernix0x-v4"
ARCH_MOE = "hypernix0x-v4-moe"
V4_FAMILY = (ARCH, ARCH_MOE)
HNX47847_SIZE = 47_847


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

@dataclass
class HyperNix0xV4Config:
    vocab_size: int = HNX47847_SIZE
    d_model: int = 512
    n_layers: int = 8
    max_seq_len: int = 4096
    # Gated DeltaNet-2
    n_heads: int = 4
    head_dim: int = 0                 # d_k = d_v; 0: d_model // n_heads
    conv_size: int = 4
    erase_range: float = 1.0          # b_t in [0, erase_range]; 2.0 is the paper's state-tracking variant
    chunk_size: int = 64
    decay_floor: float = -1.0         # per-token log-decay floor; chunk_size * |floor| must stay <= 80
    # Sliding-window attention
    attn_every: int = 2               # every n-th layer is attention; 0: none
    attn_heads: int = 8
    n_kv_heads: int = 2
    attn_head_dim: int = 0            # 0: d_model // attn_heads
    window: int = 2048
    rope_theta: float = 10_000.0
    # Feed-forward
    d_ff: int = 0                     # 0: 8/3 d_model, to a multiple of 64
    # Engram n-gram memory
    ngram_orders: list[int] = field(default_factory=lambda: [2, 3])
    ngram_heads: int = 4              # hash heads per order
    ngram_dim: int = 0                # width per order (split over its heads); 0: d_model // 2
    ngram_table: int = 0              # rows per head; 0: scale with the model (ngram_ratio)
    ngram_ratio: float = 0.3          # dense: memory parameters as a fraction of the backbone's
    ngram_layers: list[int] | None = None   # None: an early and a middle layer
    ngram_conv: int = 4
    ngram_seed: int = 0
    ngram_lr_scale: float = 5.0       # the tables train at this times the base learning rate, no weight decay
    ngram_compress: bool = True       # fold case/accent/space variants of a token into one id (needs the tokenizer)
    # Mixture of experts (V4-MoE)
    n_experts: int = 0
    experts_active: int = 2
    n_shared_experts: int = 1
    expert_d_ff: int = 0              # 0: d_ff // 2
    router_aux_weight: float = 0.01
    moe_memory_share: float = 0.25    # MoE: memory's share of (experts not active + memory), Engram's ~20-25%
    # Rest
    norm_eps: float = 1e-6
    dropout: float = 0.0
    tie_embeddings: bool = True
    precision: str = "bf16"
    #: "sdpa" (PyTorch) or "flash_legacy": the sliding-window layers through
    #: hypernix.flashlegacy's kernels (Pascal GPUs; ``hnx flash build``). The
    #: same numbers either way; FlashLegacy is used only where a kernel was
    #: verified on this GPU for the head width and dtype, and SDPA elsewhere.
    attn_implementation: str = "sdpa"
    name: str = "hypernix0x-v4-custom"
    arch: str = field(default=ARCH)

    def __post_init__(self) -> None:
        self.arch = ARCH_MOE if self.n_experts else ARCH
        if self.d_model % self.n_heads:
            raise ValueError("d_model must be a multiple of n_heads")
        if not self.head_dim:
            self.head_dim = self.d_model // self.n_heads
        if not self.attn_head_dim:
            self.attn_head_dim = self.d_model // self.attn_heads
        if self.attn_heads % self.n_kv_heads:
            raise ValueError("attn_heads must be a multiple of n_kv_heads")
        if not self.d_ff:
            self.d_ff = int(64 * math.ceil(8 * self.d_model / 3 / 64))
        if not self.expert_d_ff:
            self.expert_d_ff = max(64, self.d_ff // 2)
        if not self.ngram_dim:
            self.ngram_dim = self.d_model // 2
        self.ngram_orders = sorted({int(n) for n in self.ngram_orders})
        if any(n < 2 for n in self.ngram_orders):
            raise ValueError("n-gram orders start at 2 (the token itself is the embedding)")
        if self.ngram_orders and self.ngram_dim % self.ngram_heads:
            raise ValueError("ngram_dim must be a multiple of ngram_heads")
        if self.decay_floor >= 0 or self.chunk_size * -self.decay_floor > 80:
            raise ValueError("decay_floor must be negative with chunk_size * |decay_floor| <= 80 (float32 range)")
        if not 0 < self.erase_range <= 2:
            raise ValueError("erase_range is in (0, 2]")
        if self.n_experts and not 1 <= self.experts_active <= self.n_experts:
            raise ValueError("experts_active must be between 1 and n_experts")
        if self.ngram_layers is not None:
            self.ngram_layers = sorted({int(i) for i in self.ngram_layers})
            if any(not 0 <= i < self.n_layers for i in self.ngram_layers):
                raise ValueError("ngram_layers must be layer indices")

    # -- layout ------------------------------------------------------------------

    def layer_kinds(self) -> list[str]:
        """``"gdn"`` or ``"attn"`` for each layer, bottom up."""
        k = self.attn_every
        return ["attn" if k and (i + 1) % k == 0 else "gdn" for i in range(self.n_layers)]

    def engram_layers(self) -> list[int]:
        if not self.ngram_orders:
            return []
        if self.ngram_layers is not None:
            return list(self.ngram_layers)
        # Engram puts its memory at layers 2 and 15 of 30: early, and the middle.
        early = 1 if self.n_layers >= 4 else 0
        middle = self.n_layers // 2
        return sorted({early, middle})

    def head_size(self) -> int:
        return self.ngram_dim // self.ngram_heads

    def engram_rows(self) -> int:
        """Rows per hash table: ``ngram_table``, or scaled with the model."""
        if not self.ngram_orders:
            return 0
        if self.ngram_table:
            return int(self.ngram_table)
        tables = len(self.engram_layers()) * len(self.ngram_orders) * self.ngram_heads
        backbone = replace(self, ngram_orders=[], ngram_table=0)
        if self.n_experts:
            inactive = (self.n_experts - self.experts_active) * 3 * self.d_model * self.expert_d_ff * self.n_layers
            budget = inactive * self.moe_memory_share / (1 - self.moe_memory_share)
        else:
            budget = self.ngram_ratio * backbone.backbone_params()
        return max(1009, int(budget / max(1, tables * self.head_size())))

    def backbone_params(self) -> int:
        """Parameters without the embedding, the head and the n-gram tables."""
        with torch.device("meta"):
            model = HyperNix0xV4Model(replace(self, ngram_orders=[]))
        skip = {id(model.embed.weight), id(model.lm_head.weight)}
        return sum(p.numel() for p in model.parameters() if id(p) not in skip)

    def approx_params(self) -> int:
        with torch.device("meta"):
            model = HyperNix0xV4Model(self)
        return model.num_params()

    def active_params(self) -> int:
        """Per token: inactive experts and all but the looked-up table rows left out."""
        total = self.approx_params()
        if self.n_experts:
            total -= (self.n_experts - self.experts_active) * 3 * self.d_model * self.expert_d_ff * self.n_layers
        rows = self.engram_rows()
        tables = len(self.engram_layers()) * len(self.ngram_orders) * self.ngram_heads
        return total - tables * max(0, rows - 1) * self.head_size()

    def estimates(self) -> dict[str, Any]:
        kinds = self.layer_kinds()
        return {"arch": self.arch, "params": self.approx_params(), "active_params": self.active_params(),
                "layers": f"{kinds.count('gdn')} GDN-2 + {kinds.count('attn')} SWA",
                "ngram_tables": len(self.engram_layers()) * len(self.ngram_orders) * self.ngram_heads,
                "ngram_rows_per_table": self.engram_rows(), "ngram_layers": self.engram_layers(),
                "state_floats_per_layer": self.n_heads * self.head_dim * self.head_dim}

    # -- io ----------------------------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> HyperNix0xV4Config:
        target: type[HyperNix0xV4Config] = cls
        if cls is HyperNix0xV4Config and (str(data.get("arch", "")).lower() == ARCH_MOE or data.get("n_experts")):
            target = HyperNix0xV4MoEConfig
        return target(**{k: v for k, v in data.items() if k in target.__dataclass_fields__})

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> HyperNix0xV4Config:
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


@dataclass
class HyperNix0xV4MoEConfig(HyperNix0xV4Config):
    n_experts: int = 8
    name: str = "hypernix0x-v4-moe-custom"


def is_v4_config(data: Any) -> bool:
    arch = data.get("arch") if isinstance(data, dict) else getattr(data, "arch", "")
    return str(arch or "").lower() in V4_FAMILY


def config_from_dict(data: dict[str, Any]) -> HyperNix0xV4Config:
    return HyperNix0xV4Config.from_dict(data)


# ---------------------------------------------------------------------------
# Gated DeltaNet-2: the recurrence and its chunkwise form
# ---------------------------------------------------------------------------

def gdn2_recurrent(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, g: torch.Tensor, b: torch.Tensor,
                   w: torch.Tensor, state: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """Token by token (Eq. 10). q, k, g, b: (B, H, T, d_k); v, w: (B, H, T, d_v). Float32 state."""
    B, H, T, dk = k.shape
    dv = v.shape[-1]
    S = state.float() if state is not None else k.new_zeros(B, H, dk, dv, dtype=torch.float32)
    outs = []
    for t in range(T):
        S = torch.exp(g[:, :, t].float())[..., None] * S                       # Diag(α) S
        erase = (b[:, :, t] * k[:, :, t]).float()
        r = torch.einsum("bhkv,bhk->bhv", S, erase)                           # S̄ᵀ (b ⊙ k)
        S = S + k[:, :, t].float()[..., None] * ((w[:, :, t] * v[:, :, t]).float() - r)[..., None, :]
        outs.append(torch.einsum("bhkv,bhk->bhv", S, q[:, :, t].float()))
    return torch.stack(outs, dim=2), S


def gdn2_chunked(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, g: torch.Tensor, b: torch.Tensor,
                 w: torch.Tensor, state: torch.Tensor | None = None,
                 chunk: int = 64) -> tuple[torch.Tensor, torch.Tensor]:
    """The chunkwise-parallel form (Eqs. 20–25): within a chunk a unit-triangular solve, across chunks the state."""
    B, H, T, dk = k.shape
    dv = v.shape[-1]
    C = min(chunk, max(1, T))
    pad = (-T) % C
    if pad:
        # Padding: zero keys, queries and gates, no decay; the state passes through untouched.
        q, k, b, g = (F.pad(x, (0, 0, 0, pad)) for x in (q, k, b, g))
        v, w = (F.pad(x, (0, 0, 0, pad)) for x in (v, w))
    N = (T + pad) // C
    f32 = torch.float32
    q, k, v, g, b, w = (x.to(f32).reshape(B, H, N, C, x.shape[-1]) for x in (q, k, v, g, b, w))
    G = g.cumsum(dim=3)                                                   # (B,H,N,C,dk), ≤ 0
    E_bar = torch.exp(G) * b * k                                          # γ_r ⊙ b_r ⊙ k_r
    K_bar = torch.exp(-G) * k                                             # γ_r⁻¹ ⊙ k_r
    Q_g = torch.exp(G) * q
    Z = w * v
    eye = torch.eye(C, dtype=f32, device=k.device)
    T_mat = torch.tril(E_bar @ K_bar.transpose(-1, -2), diagonal=-1)
    A = torch.linalg.solve_triangular(eye + T_mat, eye.expand_as(T_mat), upper=False, unitriangular=True)
    Y = A @ E_bar                                                         # (B,H,N,C,dk)
    U = A @ Z                                                             # (B,H,N,C,dv)
    A_qk = torch.tril(Q_g @ K_bar.transpose(-1, -2))
    G_last = G[:, :, :, -1:, :]                                           # (B,H,N,1,dk)
    K_tail = torch.exp(G_last - G) * k
    decay = torch.exp(G_last.squeeze(3))                                  # (B,H,N,dk)
    S = state.to(f32) if state is not None else k.new_zeros(B, H, dk, dv, dtype=f32)
    outs = []
    for n in range(N):
        R = U[:, :, n] - Y[:, :, n] @ S
        outs.append(Q_g[:, :, n] @ S + A_qk[:, :, n] @ R)
        S = decay[:, :, n, :, None] * S + K_tail[:, :, n].transpose(-1, -2) @ R
    o = torch.stack(outs, dim=2).reshape(B, H, N * C, dv)[:, :, :T]
    return o, S


# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------

class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        x = x.float()
        return (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)).to(dtype) * self.weight


class CausalConv(nn.Module):
    """Depthwise causal 1-D convolution over (B, T, C); ``prev`` carries the last inputs between calls."""

    def __init__(self, channels: int, size: int, dilation: int = 1, zero: bool = False) -> None:
        super().__init__()
        self.size, self.dilation = size, dilation
        self.conv = nn.Conv1d(channels, channels, size, groups=channels, dilation=dilation, bias=False)
        if zero:
            nn.init.zeros_(self.conv.weight)

    @property
    def span(self) -> int:
        return (self.size - 1) * self.dilation

    def forward(self, x: torch.Tensor, prev: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        T = x.shape[1]
        head = prev if prev is not None else x.new_zeros(x.shape[0], self.span, x.shape[2])
        full = torch.cat([head.to(x.dtype), x], dim=1)
        y = self.conv(full.transpose(1, 2)).transpose(1, 2)
        return y[:, -T:], full[:, -self.span:] if self.span else full[:, :0]


def _rope(x: torch.Tensor, positions: torch.Tensor, theta: float) -> torch.Tensor:
    """Rotary embedding on adjacent pairs; x: (B, H, T, D)."""
    D = x.shape[-1]
    inv = 1.0 / (theta ** (torch.arange(0, D, 2, device=x.device, dtype=torch.float32) / D))
    ang = positions.float()[:, None] * inv[None, :]                       # (T, D/2)
    cos, sin = ang.cos()[None, None], ang.sin()[None, None]
    x1, x2 = x.float()[..., 0::2], x.float()[..., 1::2]
    out = torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1).flatten(-2)
    return out.to(x.dtype)


class GatedDeltaNet2(nn.Module):
    def __init__(self, cfg: HyperNix0xV4Config) -> None:
        super().__init__()
        self.cfg = cfg
        d, H, dh = cfg.d_model, cfg.n_heads, cfg.head_dim
        self.q_proj = nn.Linear(d, H * dh, bias=False)
        self.k_proj = nn.Linear(d, H * dh, bias=False)
        self.v_proj = nn.Linear(d, H * dh, bias=False)
        self.erase_proj = nn.Linear(d, H * dh, bias=False)       # b_t (key side)
        self.write_proj = nn.Linear(d, H * dh, bias=False)       # w_t (value side)
        self.decay_proj = nn.Linear(d, H * dh, bias=False)       # g_t
        self.gate_proj = nn.Linear(d, H * dh, bias=False)        # output gate
        self.o_proj = nn.Linear(H * dh, d, bias=False)
        self.q_conv = CausalConv(H * dh, cfg.conv_size)
        self.k_conv = CausalConv(H * dh, cfg.conv_size)
        self.v_conv = CausalConv(H * dh, cfg.conv_size)
        # a per head, δ per key channel: decay rates from slow to fast across heads (Mamba-2 style).
        self.A_log = nn.Parameter(torch.log(torch.linspace(1.0, 16.0, H)))
        dt = torch.exp(torch.empty(H * dh).uniform_(math.log(1e-3), math.log(1e-1)))
        self.dt_bias = nn.Parameter(dt + torch.log(-torch.expm1(-dt)))   # inverse softplus
        self.o_norm = RMSNorm(dh, cfg.norm_eps)

    def forward(self, x: torch.Tensor, cache: dict[str, Any] | None = None) -> torch.Tensor:
        cfg = self.cfg
        B, T, _ = x.shape
        H, dh = cfg.n_heads, cfg.head_dim
        get = (lambda key: cache.get(key)) if cache is not None else (lambda key: None)
        q, qc = self.q_conv(self.q_proj(x), get("q_conv"))
        k, kc = self.k_conv(self.k_proj(x), get("k_conv"))
        v, vc = self.v_conv(self.v_proj(x), get("v_conv"))
        q, k, v = F.silu(q), F.silu(k), F.silu(v)

        def heads(t: torch.Tensor) -> torch.Tensor:
            return t.view(B, T, H, dh).transpose(1, 2)

        q = F.normalize(heads(q).float(), dim=-1) * dh ** -0.5
        k = F.normalize(heads(k).float(), dim=-1)
        v = heads(v).float()
        b = heads(torch.sigmoid(self.erase_proj(x)).float()) * cfg.erase_range
        w = heads(torch.sigmoid(self.write_proj(x)).float())
        f = self.decay_proj(x).float() + self.dt_bias.float()
        g = -torch.exp(self.A_log.float()).repeat_interleave(dh) * F.softplus(f)
        g = heads(g.clamp(min=cfg.decay_floor))
        state = get("S")
        if T == 1 and state is not None:
            o, S = gdn2_recurrent(q, k, v, g, b, w, state)
        else:
            o, S = gdn2_chunked(q, k, v, g, b, w, state, cfg.chunk_size)
        if cache is not None:
            cache.update(S=S, q_conv=qc, k_conv=kc, v_conv=vc)
        o = self.o_norm(o.to(x.dtype)).transpose(1, 2).reshape(B, T, H * dh)
        return self.o_proj(o * F.silu(self.gate_proj(x)))


#: Where FlashLegacy's kernels run (the tests add "cpu", for its emulator).
_FLASH_LEGACY_DEVICES: tuple[str, ...] = ("cuda",)


def _flash_legacy_window(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, window: int) -> torch.Tensor | None:
    """Sliding-window attention through FlashLegacy, or None when no verified kernel fits.

    q ``[B, Hq, T, hd]``, k and v ``[B, Hk, T, hd]``; returns ``[B, Hq, T, hd]``. The
    batch is packed as B documents of T tokens. A head width FlashLegacy has no
    kernel for (40, say) is zero-padded to the next one it has, with the softmax
    scale kept at 1/sqrt(hd): the padding adds nothing to any score, so the
    answer is exactly the unpadded one.
    """
    if q.device.type not in _FLASH_LEGACY_DEVICES or q.dtype not in (torch.float32, torch.float16):
        return None
    try:
        from hypernix.flashlegacy import abi, kernels
        from hypernix.flashlegacy import attention as fl_attention
    except Exception:  # noqa: BLE001 - FlashLegacy missing: PyTorch's path
        return None
    hd = q.shape[-1]
    dim = next((d for d in abi.HEAD_DIMS if d >= hd), None)
    if dim is None or kernels.available(abi.fwd_kernel(dim, q.dtype), q.device) is None:
        return None
    B, Hq, T, _ = q.shape
    Hk = k.shape[1]

    def pack(x: torch.Tensor, heads: int) -> torch.Tensor:
        x = x.transpose(1, 2).reshape(B * T, heads, hd)
        return torch.nn.functional.pad(x, (0, dim - hd)) if dim != hd else x

    cu = torch.arange(0, (B + 1) * T, T, dtype=torch.int32, device=q.device)
    out = fl_attention(pack(q, Hq), pack(k, Hk), pack(v, Hk), cu, causal=True,
                       scale=1.0 / math.sqrt(hd), window=window, backend="kernels")
    return out[..., :hd].reshape(B, T, Hq, hd).transpose(1, 2)


class SlidingWindowAttention(nn.Module):
    def __init__(self, cfg: HyperNix0xV4Config) -> None:
        super().__init__()
        self.cfg = cfg
        d, Hq, Hk, hd = cfg.d_model, cfg.attn_heads, cfg.n_kv_heads, cfg.attn_head_dim
        self.q_proj = nn.Linear(d, Hq * hd, bias=False)
        self.k_proj = nn.Linear(d, Hk * hd, bias=False)
        self.v_proj = nn.Linear(d, Hk * hd, bias=False)
        self.o_proj = nn.Linear(Hq * hd, d, bias=False)

    def forward(self, x: torch.Tensor, positions: torch.Tensor, cache: dict[str, Any] | None = None) -> torch.Tensor:
        cfg = self.cfg
        B, T, _ = x.shape
        Hq, Hk, hd = cfg.attn_heads, cfg.n_kv_heads, cfg.attn_head_dim
        q = _rope(self.q_proj(x).view(B, T, Hq, hd).transpose(1, 2), positions, cfg.rope_theta)
        k = _rope(self.k_proj(x).view(B, T, Hk, hd).transpose(1, 2), positions, cfg.rope_theta)
        v = self.v_proj(x).view(B, T, Hk, hd).transpose(1, 2)
        past = 0
        if cache is not None and cache.get("k") is not None:
            past = cache["k"].shape[2]
            k = torch.cat([cache["k"], k], dim=2)
            v = torch.cat([cache["v"], v], dim=2)
        if cache is not None:
            keep = max(0, cfg.window - 1)
            cache["k"], cache["v"] = k[:, :, -keep:] if keep else k[:, :, :0], v[:, :, -keep:] if keep else v[:, :, :0]
        if cache is None and cfg.attn_implementation == "flash_legacy":
            y = _flash_legacy_window(q, k, v, cfg.window)
            if y is not None:
                return self.o_proj(y.transpose(1, 2).reshape(B, T, Hq * hd))
        rep = Hq // Hk
        k, v = k.repeat_interleave(rep, dim=1), v.repeat_interleave(rep, dim=1)
        S = k.shape[2]
        qi = torch.arange(T, device=x.device)[:, None] + past
        kj = torch.arange(S, device=x.device)[None, :]
        mask = (kj <= qi) & (kj > qi - cfg.window)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        return self.o_proj(y.transpose(1, 2).reshape(B, T, Hq * hd))


class SwiGLU(nn.Module):
    def __init__(self, d: int, ff: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(d, ff, bias=False)
        self.up_proj = nn.Linear(d, ff, bias=False)
        self.down_proj = nn.Linear(ff, d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class MoE(nn.Module):
    """Shared experts plus routed ones, softmax top-k; ``aux_loss`` balances the routed experts."""

    def __init__(self, cfg: HyperNix0xV4Config) -> None:
        super().__init__()
        self.cfg = cfg
        self.router = nn.Linear(cfg.d_model, cfg.n_experts, bias=False)
        self.experts = nn.ModuleList(SwiGLU(cfg.d_model, cfg.expert_d_ff) for _ in range(cfg.n_experts))
        self.shared = nn.ModuleList(SwiGLU(cfg.d_model, cfg.expert_d_ff) for _ in range(cfg.n_shared_experts))
        self.aux_loss = torch.zeros(())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        cfg = self.cfg
        shape = x.shape
        flat = x.reshape(-1, shape[-1])
        probs = torch.softmax(self.router(flat).float(), dim=-1)
        top_p, top_i = probs.topk(cfg.experts_active, dim=-1)
        top_p = (top_p / top_p.sum(-1, keepdim=True)).to(x.dtype)
        out = torch.zeros_like(flat)
        for e, expert in enumerate(self.experts):
            hit = (top_i == e)
            rows = hit.any(-1).nonzero().squeeze(-1)
            if rows.numel():
                weight = (top_p * hit.to(top_p.dtype)).sum(-1)[rows, None]
                out.index_add_(0, rows, expert(flat[rows]) * weight)
        for expert in self.shared:
            out = out + expert(flat)
        load = F.one_hot(top_i, cfg.n_experts).float().sum(1).mean(0) / cfg.experts_active
        self.aux_loss = cfg.n_experts * (load * probs.mean(0)).sum()
        return out.view(shape)


# ---------------------------------------------------------------------------
# Engram: hashed n-gram memory
# ---------------------------------------------------------------------------

def next_prime(n: int, taken: set[int] | None = None) -> int:
    """The smallest prime above *n* not in *taken*."""
    def prime(m: int) -> bool:
        if m < 2:
            return False
        if m % 2 == 0:
            return m == 2
        r = int(math.isqrt(m))
        return all(m % f for f in range(3, r + 1, 2))
    m = n + 1
    while not prime(m) or (taken is not None and m in taken):
        m += 1
    return m


def _normalise(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    text = "".join(c for c in unicodedata.normalize("NFD", text) if unicodedata.category(c) != "Mn")
    text = " ".join(text.lower().split())
    return text


def compression_table(tokenizer: Any, vocab_size: int) -> torch.Tensor:
    """Engram's tokenizer compression: token id -> the id of its normalised form (case, accents, spacing).

    *tokenizer* is a ``tokenizers.Tokenizer`` or anything with ``decode(ids)``.
    Ids past the tokenizer's vocabulary map to themselves.
    """
    keys: dict[str, int] = {}
    table = torch.arange(vocab_size, dtype=torch.long)
    for tid in range(vocab_size):
        try:
            text = tokenizer.decode([tid], skip_special_tokens=False)
        except TypeError:
            text = tokenizer.decode([tid])
        except Exception:  # noqa: BLE001 - an id the tokenizer does not have
            continue
        if not text:
            continue
        key = text if "�" in text else (_normalise(text) or "<space>")
        table[tid] = keys.setdefault(key, tid)
    return table


class Engram(nn.Module):
    """Hashed 2..N-gram lookups, gated by the hidden state and convolved, added to the residual stream."""

    sizes: torch.Tensor
    offsets: torch.Tensor
    multipliers: torch.Tensor

    def __init__(self, cfg: HyperNix0xV4Config, layer: int, rows: int, taken: set[int]) -> None:
        super().__init__()
        self.cfg = cfg
        self.orders = list(cfg.ngram_orders)
        heads, dh = cfg.ngram_heads, cfg.head_size()
        sizes = []
        prev = rows - 1
        for _ in self.orders:
            for _ in range(heads):
                prev = next_prime(prev, taken)
                taken.add(prev)
                sizes.append(prev)
        self.register_buffer("sizes", torch.tensor(sizes, dtype=torch.long), persistent=True)
        self.register_buffer("offsets", torch.tensor([0, *sizes[:-1]], dtype=torch.long).cumsum(0), persistent=True)
        self.table = nn.Embedding(sum(sizes), dh)
        # Odd multipliers, fixed per layer, small enough that token * multiplier stays inside int64.
        bound = (2 ** 63 - 1) // max(2, cfg.vocab_size)
        gen = torch.Generator().manual_seed(cfg.ngram_seed + 10007 * layer)
        mult = torch.randint(0, max(2, bound // 2), (max(self.orders),), generator=gen, dtype=torch.long) * 2 + 1
        self.register_buffer("multipliers", mult, persistent=True)
        width = len(self.orders) * heads * dh
        d = cfg.d_model
        self.key_proj = nn.Linear(width, d, bias=False)
        self.value_proj = nn.Linear(width, d, bias=False)
        self.h_norm = RMSNorm(d, cfg.norm_eps)
        self.k_norm = RMSNorm(d, cfg.norm_eps)
        self.v_norm = RMSNorm(d, cfg.norm_eps)
        self.conv = CausalConv(d, cfg.ngram_conv, dilation=max(self.orders), zero=True)

    def ids(self, tokens: torch.Tensor, history: torch.Tensor | None, pad: int) -> torch.Tensor:
        """(B, T) compressed tokens -> (B, T, orders * heads) row ids into the table."""
        B, T = tokens.shape
        n_max = max(self.orders)
        head = history if history is not None else tokens.new_full((B, n_max - 1), pad)
        full = torch.cat([head, tokens], dim=1)
        rows = []
        for n in self.orders:
            mix = full[:, n_max - 1:] * self.multipliers[0]
            for j in range(1, n):
                mix = torch.bitwise_xor(mix, full[:, n_max - 1 - j: n_max - 1 - j + T] * self.multipliers[j])
            rows.append(mix)
        heads = self.cfg.ngram_heads
        ids = []
        for i, mix in enumerate(rows):
            for h in range(heads):
                slot = i * heads + h
                ids.append(torch.remainder(mix, self.sizes[slot]) + self.offsets[slot])
        return torch.stack(ids, dim=-1)

    def forward(self, h: torch.Tensor, tokens: torch.Tensor, cache: dict[str, Any] | None, pad: int) -> torch.Tensor:
        get = (lambda key: cache.get(key)) if cache is not None else (lambda key: None)
        idx = self.ids(tokens, get("history"), pad)
        e = self.table(idx).flatten(-2).to(h.dtype)                          # (B, T, width)
        key, value = self.key_proj(e), self.value_proj(e)
        score = (self.h_norm(h).float() * self.k_norm(key).float()).sum(-1) / math.sqrt(h.shape[-1])
        score = score.abs().clamp_min(1e-6).sqrt() * score.sign()           # Engram's signed square root
        gated = torch.sigmoid(score)[..., None].to(h.dtype) * value
        conv, conv_state = self.conv(self.v_norm(gated), get("conv"))
        if cache is not None:
            n_max = max(self.orders)
            prev = get("history")
            full = tokens if prev is None else torch.cat([prev, tokens], dim=1)
            if full.shape[1] < n_max - 1:
                full = torch.cat([full.new_full((full.shape[0], n_max - 1 - full.shape[1]), pad), full], dim=1)
            cache.update(history=full[:, -(n_max - 1):], conv=conv_state)
        return F.silu(conv) + gated


# ---------------------------------------------------------------------------
# The model
# ---------------------------------------------------------------------------

class HyperNix0xV4Block(nn.Module):
    def __init__(self, cfg: HyperNix0xV4Config, kind: str, engram: Engram | None) -> None:
        super().__init__()
        self.kind = kind
        self.engram = engram
        self.mix_norm = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.mixer: nn.Module = GatedDeltaNet2(cfg) if kind == "gdn" else SlidingWindowAttention(cfg)
        self.ffn_norm = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.ffn: nn.Module = MoE(cfg) if cfg.n_experts else SwiGLU(cfg.d_model, cfg.d_ff)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor, tokens: torch.Tensor, positions: torch.Tensor, pad: int,
                cache: dict[str, Any] | None = None) -> torch.Tensor:
        if self.engram is not None:
            x = x + self.engram(x, tokens, None if cache is None else cache.setdefault("engram", {}), pad)
        sub = None if cache is None else cache.setdefault("mixer", {})
        y = self.mixer(self.mix_norm(x), sub) if self.kind == "gdn" else self.mixer(self.mix_norm(x), positions, sub)
        x = x + self.drop(y)
        return x + self.drop(self.ffn(self.ffn_norm(x)))


class V4Cache:
    """Everything a V4 model needs to continue a batch of sequences: per layer, the
    Gated DeltaNet-2 state and convolution tails, the attention window, and the
    n-gram history and convolution tail. ``seen`` counts the tokens read."""

    def __init__(self, n_layers: int) -> None:
        self.layers: list[dict[str, Any]] = [{} for _ in range(n_layers)]
        self.seen = 0
        self.loops = 1

    def nbytes(self) -> int:
        def size(obj: Any) -> int:
            if isinstance(obj, torch.Tensor):
                return obj.numel() * obj.element_size()
            if isinstance(obj, dict):
                return sum(size(v) for v in obj.values())
            return 0
        return sum(size(layer) for layer in self.layers)


class HyperNix0xV4Model(nn.Module):
    """``forward(input_ids)`` returns logits ``(B, T, V)``, like the V3 family."""

    compress: torch.Tensor

    def __init__(self, cfg: HyperNix0xV4Config) -> None:
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab_size, cfg.d_model)
        rows = cfg.engram_rows()
        taken: set[int] = set()
        engram_at = set(cfg.engram_layers())
        self.blocks = nn.ModuleList(
            HyperNix0xV4Block(cfg, kind, Engram(cfg, i, rows, taken) if i in engram_at else None)
            for i, kind in enumerate(cfg.layer_kinds()))
        self.norm_out = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        # Engram's token compression (identity until set_compression is given the tokenizer).
        self.register_buffer("compress", torch.arange(cfg.vocab_size, dtype=torch.long), persistent=True)
        self.pad_id = 0
        self._init_weights()
        self.tie_weights()

    # -- setup ---------------------------------------------------------------

    def _init_weights(self) -> None:
        std = 0.02
        scale = (2 * self.cfg.n_layers) ** -0.5
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, 0.0, std)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, 0.0, std)
        for block in self.blocks:
            b: Any = block
            nn.init.normal_(b.mixer.o_proj.weight, 0.0, std * scale)
            ffns = [*b.ffn.experts, *b.ffn.shared] if isinstance(b.ffn, MoE) else [b.ffn]
            for ffn in ffns:
                nn.init.normal_(ffn.down_proj.weight, 0.0, std * scale)
            if b.engram is not None:
                nn.init.zeros_(b.engram.conv.conv.weight)

    def tie_weights(self) -> None:
        if self.cfg.tie_embeddings:
            self.lm_head.weight = self.embed.weight

    def set_compression(self, tokenizer: Any) -> None:
        """Fold case/accent/spacing variants of tokens into one n-gram id (Engram's compression)."""
        if self.cfg.ngram_compress:
            self.compress.copy_(compression_table(tokenizer, self.cfg.vocab_size).to(self.compress.device))

    def param_groups(self, lr: float, weight_decay: float = 0.1) -> list[dict[str, Any]]:
        """Optimizer groups: the n-gram tables at ``ngram_lr_scale`` × *lr* with no weight decay,
        norms and gate biases without decay, the rest as given."""
        tables, plain, decayed = [], [], []
        seen: set[int] = set()
        for name, p in self.named_parameters():
            if id(p) in seen or not p.requires_grad:
                continue
            seen.add(id(p))
            if name.endswith("engram.table.weight"):
                tables.append(p)
            elif p.ndim < 2 or name.endswith(("A_log", "dt_bias")):
                plain.append(p)
            else:
                decayed.append(p)
        groups = [{"params": decayed, "lr": lr, "weight_decay": weight_decay},
                  {"params": plain, "lr": lr, "weight_decay": 0.0}]
        if tables:
            groups.append({"params": tables, "lr": lr * self.cfg.ngram_lr_scale, "weight_decay": 0.0})
        return groups

    # -- forward ---------------------------------------------------------------

    @property
    def aux_loss(self) -> torch.Tensor:
        losses = [b.ffn.aux_loss for b in self.blocks if isinstance(b.ffn, MoE)]
        return self.cfg.router_aux_weight * torch.stack(losses).mean() if losses else torch.tensor(0.0)

    def new_cache(self, loops: int | None = None) -> V4Cache:
        return V4Cache(len(self.blocks))

    def forward(self, input_ids: torch.Tensor, attn_mask: torch.Tensor | None = None,
                loops: int | None = None, cache: V4Cache | None = None,
                inputs_embeds: torch.Tensor | None = None) -> torch.Tensor:
        """*inputs_embeds* (``(B, T, d_model)``) replaces the token embeddings, as
        hnx0xv4ximage does to splice image tokens in; *input_ids* still feeds the
        Engram memory (``pad_id`` where there is no token)."""
        if cache is None and input_ids.shape[1] > self.cfg.max_seq_len:
            input_ids = input_ids[:, -self.cfg.max_seq_len:]
            if inputs_embeds is not None:
                inputs_embeds = inputs_embeds[:, -self.cfg.max_seq_len:]
        start = cache.seen if cache is not None else 0
        T = input_ids.shape[1]
        positions = torch.arange(start, start + T, device=input_ids.device)
        tokens = self.compress[input_ids]
        pad = int(self.compress[self.pad_id])
        x = self.embed(input_ids) if inputs_embeds is None else inputs_embeds
        for i, block in enumerate(self.blocks):
            x = block(x, tokens, positions, pad, None if cache is None else cache.layers[i])
        if cache is not None:
            cache.seen += T
        return self.lm_head(self.norm_out(x))

    def num_params(self, trainable_only: bool = False) -> int:
        params = (p for p in self.parameters() if p.requires_grad) if trainable_only else self.parameters()
        seen, total = set(), 0
        for p in params:
            if id(p) not in seen:
                seen.add(id(p))
                total += p.numel()
        return total

    @torch.no_grad()
    def generate(self, input_ids: torch.Tensor, max_new_tokens: int = 64, temperature: float = 0.0,
                 loops: int | None = None, use_cache: bool = True) -> torch.Tensor:
        """Greedy or sampled continuation, decoding one token at a time from the cache."""
        was_training = self.training
        self.eval()
        ids = input_ids
        cache = self.new_cache() if use_cache else None
        logits = self(ids, cache=cache)[:, -1]
        for _ in range(max_new_tokens):
            nxt = (logits.argmax(-1, keepdim=True) if temperature <= 0
                   else torch.multinomial(torch.softmax(logits / temperature, -1), 1))
            ids = torch.cat([ids, nxt], dim=1)
            logits = (self(nxt, cache=cache) if cache is not None else self(ids))[:, -1]
        self.train(was_training)
        return ids


# ---------------------------------------------------------------------------
# Presets: the n-gram memory grows with the model
# ---------------------------------------------------------------------------

PRESETS: dict[str, dict[str, Any]] = {
    "cpu-nano": dict(d_model=128, n_layers=4, n_heads=2, attn_heads=4, n_kv_heads=2, max_seq_len=512,
                     window=256, ngram_heads=2, chunk_size=32),
    "cpu-tiny": dict(d_model=256, n_layers=6, n_heads=4, attn_heads=4, n_kv_heads=2, max_seq_len=1024,
                     window=512, ngram_heads=4),
    "small": dict(d_model=768, n_layers=12, n_heads=6, attn_heads=12, n_kv_heads=4, max_seq_len=4096,
                  window=1024, ngram_heads=4),
    "medium": dict(d_model=1024, n_layers=24, n_heads=8, attn_heads=16, n_kv_heads=4, max_seq_len=4096,
                   window=2048, ngram_heads=8),
    "large": dict(d_model=2048, n_layers=24, n_heads=16, attn_heads=16, n_kv_heads=4, max_seq_len=8192,
                  window=2048, ngram_heads=8),
}
PRESETS["gtx1080"] = dict(PRESETS["small"], max_seq_len=2048, window=1024)

MOE_PRESETS: dict[str, dict[str, Any]] = {
    "cpu-nano": dict(PRESETS["cpu-nano"], n_experts=4, experts_active=2),
    "cpu-tiny": dict(PRESETS["cpu-tiny"], n_experts=8, experts_active=2),
    "small": dict(PRESETS["small"], n_experts=16, experts_active=2),
    "medium": dict(PRESETS["medium"], n_experts=32, experts_active=4),
    "large": dict(PRESETS["large"], n_experts=64, experts_active=6),
}
MOE_PRESETS["gtx1080"] = dict(MOE_PRESETS["small"], max_seq_len=2048, window=1024)


def preset(name: str) -> HyperNix0xV4Config:
    key = name.lower().removeprefix("hypernix0x-v4-")
    if key not in PRESETS:
        raise ValueError(f"Unknown V4 preset {name!r}. Choose: {', '.join(PRESETS)}")
    return HyperNix0xV4Config(name=f"hypernix0x-v4-{key}", **PRESETS[key])


def preset_moe(name: str) -> HyperNix0xV4MoEConfig:
    key = name.lower().removeprefix("hypernix0x-v4-moe-")
    if key not in MOE_PRESETS:
        raise ValueError(f"Unknown V4-MoE preset {name!r}. Choose: {', '.join(MOE_PRESETS)}")
    return HyperNix0xV4MoEConfig(name=f"hypernix0x-v4-moe-{key}", **MOE_PRESETS[key])
