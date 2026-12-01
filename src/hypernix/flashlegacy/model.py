"""hypernix.flashlegacy.model — the paper's decoder, sized for a GTX 1080.

"Outrageously Fast Training on Volta" trains a 143.7M-parameter decoder: 31
layers, width 512, 8 heads of 64, SwiGLU, a depthwise 3-tap Canon
convolution on q, k and v, rotary embeddings that restart at every
document, a tied 32,768-entry embedding, packed documents that attention
never crosses, and the residual stream kept in fp32. This is that decoder on
:mod:`hypernix.flashlegacy`'s operations, with what a GTX 1080 changes:

* **every matmul in fp32.** Pascal's fp16 arithmetic runs at 1/64 of fp32, so
  there is no mixed-precision speedup to take; fp16 is used only for what
  the attention kernel stores (``attn_dtype``), which halves its memory
  traffic while it still computes in fp32;
* **no bf16 and no overflow trap.** The paper's fp16 residual stream
  overflowed (65,617 > 65,504) and NaN'd its runs; here the residual stream
  is fp32 and the only fp16 values are q, k and v, which RMSNorm and the
  projections keep small;
* **8 GB**, not 32: see :data:`PRESETS` and ``hnx flash train``.

Not included: the paper's 15M-parameter n-gram lookup table and the Muon
optimizer. Any HyperNix optimizer can train it (``--optimizer``).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from hypernix.system.torch_compat import RMSNorm

from . import ops

__all__ = ["DecoderConfig", "PRESETS", "PaperDecoder"]


@dataclass(frozen=True)
class DecoderConfig:
    vocab: int = 32768
    width: int = 512
    layers: int = 31
    heads: int = 8
    kv_heads: int = 8
    mlp_hidden: int = 1664
    rope_base: float = 10000.0
    canon: bool = True
    canon_residual: bool = True
    tie_embedding: bool = True
    #: What q, k and v are stored in for attention: "float16" halves the
    #: kernel's memory traffic on a GPU; arithmetic is fp32 either way.
    attn_dtype: str = "float16"

    @property
    def head_dim(self) -> int:
        return self.width // self.heads

    def as_dict(self) -> dict:
        return asdict(self)


#: ``paper`` is the paper's model without its n-gram table: 128.7M
#: parameters. ``gtx1080`` is the same model; on 8 GB it trains at a smaller
#: micro-batch (``hnx flash train`` picks it, and says what it measured).
#: ``tiny`` is for tests and CPUs.
PRESETS: dict[str, DecoderConfig] = {
    "paper": DecoderConfig(),
    "gtx1080": DecoderConfig(),
    "small": DecoderConfig(vocab=32768, width=384, layers=12, heads=6, kv_heads=6, mlp_hidden=1024),
    "tiny": DecoderConfig(vocab=259, width=64, layers=2, heads=2, kv_heads=2, mlp_hidden=128,
                          attn_dtype="float32"),
}


class _Block(nn.Module):
    def __init__(self, cfg: DecoderConfig) -> None:
        super().__init__()
        self.cfg = cfg
        hd = cfg.head_dim
        self.attn_norm = RMSNorm(cfg.width)
        self.qkv = nn.Linear(cfg.width, (cfg.heads + 2 * cfg.kv_heads) * hd, bias=False)
        # Canon's taps, per channel of q, k and v; zero taps make it the identity
        # when canon_residual is on, so a fresh block starts as plain attention.
        self.canon = nn.Parameter(torch.zeros(3, cfg.heads * hd, 3)) if cfg.canon else None
        self.out = nn.Linear(cfg.heads * hd, cfg.width, bias=False)
        self.mlp_norm = RMSNorm(cfg.width)
        self.gate_up = nn.Linear(cfg.width, 2 * cfg.mlp_hidden, bias=False)
        self.down = nn.Linear(cfg.mlp_hidden, cfg.width, bias=False)

    def forward(self, x: torch.Tensor, cu_seqlens: torch.Tensor) -> torch.Tensor:
        cfg = self.cfg
        hd, h, hk = cfg.head_dim, cfg.heads, cfg.kv_heads
        total = x.shape[0]
        qkv = self.qkv(self.attn_norm(x))
        q, k, v = qkv.split([h * hd, hk * hd, hk * hd], dim=-1)
        attn_dtype = getattr(torch, cfg.attn_dtype) if x.is_cuda else torch.float32
        if hk == h:
            fused = torch.stack([q, k, v], 1).view(total, 3, h, hd).to(attn_dtype)
            weight = self.canon if self.canon is not None else torch.zeros(3, h * hd, 3, device=x.device)
            q, k, v = ops.canon_rope(fused, weight, cu_seqlens, rope_base=cfg.rope_base,
                                     residual=cfg.canon_residual or self.canon is None)
        else:
            # Grouped heads: q and k/v differ in width, so rotate without Canon's fusion.
            q = q.view(total, h, hd)
            k = k.view(total, hk, hd)
            v = v.view(total, hk, hd)
            q, k = _rope(q, cu_seqlens, cfg.rope_base), _rope(k, cu_seqlens, cfg.rope_base)
            q, k, v = q.to(attn_dtype), k.to(attn_dtype), v.to(attn_dtype)
        a = ops.attention(q, k, v, cu_seqlens)
        x = x + self.out(a.reshape(total, h * hd).float())
        gate, up = self.gate_up(self.mlp_norm(x)).chunk(2, dim=-1)
        return x + self.down(F.silu(gate) * up)


def _rope(t: torch.Tensor, cu_seqlens: torch.Tensor, base: float) -> torch.Tensor:
    from .reference import doc_starts

    total, _, dim = t.shape
    half = dim // 2
    pos = (torch.arange(total, device=t.device) - doc_starts(cu_seqlens, total).to(t.device)).float()
    inv = base ** (-(torch.arange(half, device=t.device, dtype=torch.float32) * 2 / dim))
    ang = pos[:, None] * inv[None]
    cos, sin = ang.cos()[:, None], ang.sin()[:, None]
    a, b = t[..., :half].float(), t[..., half:].float()
    return torch.cat([a * cos - b * sin, b * cos + a * sin], -1).to(t.dtype)


class PaperDecoder(nn.Module):
    """Decoder over packed documents: ``forward(tokens [T], cu_seqlens)``
    returns the final hidden states ``[T, width]`` in fp32; :meth:`loss`
    the next-token loss through the chunked head."""

    def __init__(self, cfg: DecoderConfig) -> None:
        super().__init__()
        if cfg.width % cfg.heads or cfg.heads % cfg.kv_heads:
            raise ValueError("width must divide into heads, and heads into kv_heads")
        if cfg.head_dim not in (32, 64, 128):
            raise ValueError(f"head_dim must be 32, 64 or 128 for the kernels, not {cfg.head_dim}")
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab, cfg.width)
        self.blocks = nn.ModuleList(_Block(cfg) for _ in range(cfg.layers))
        self.norm = RMSNorm(cfg.width)
        self.head = None if cfg.tie_embedding else nn.Linear(cfg.width, cfg.vocab, bias=False)
        self.apply(self._init)

    @staticmethod
    def _init(m: nn.Module) -> None:
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, std=0.02)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, std=0.02)

    @property
    def head_weight(self) -> torch.Tensor:
        return self.embed.weight if self.head is None else self.head.weight

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward(self, tokens: torch.Tensor, cu_seqlens: torch.Tensor) -> torch.Tensor:
        x = self.embed(tokens).float()                 # the residual stream stays fp32
        for block in self.blocks:
            x = block(x, cu_seqlens)
        return self.norm(x)

    def loss(self, tokens: torch.Tensor, cu_seqlens: torch.Tensor, *,
             chunk_rows: int | None = None) -> torch.Tensor:
        """Next-token cross-entropy inside each document: the last token of a
        document predicts nothing."""
        hidden = self(tokens, cu_seqlens)
        labels = torch.empty_like(tokens)
        labels[:-1] = tokens[1:]
        ends = cu_seqlens[1:].long() - 1
        labels[ends[ends >= 0]] = -100
        return ops.lm_head_loss(hidden, self.head_weight, labels, chunk_rows=chunk_rows)
