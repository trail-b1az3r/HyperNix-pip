"""HyperNix Brewer — train custom models from scratch with no base architecture.

The ``hyperNix0x-v2`` preset family is a fully custom PyTorch transformer
architecture inspired by LFM2.5, GPT-NeoX, Gemma4, and Qwen3.5 (text-only).
It uses RMSNorm, RoPE embeddings, Grouped Query Attention (GQA), SwiGLU FFNs,
and optional sliding-window attention.

Quick-start::

    from hypernix.brewer import Brewer, hypernix0x_v2_small

    cfg = hypernix0x_v2_small()
    brewer = Brewer(cfg, name="my-model")
    model = brewer.build()
    brewer.train(data_path="corpus.txt", steps=1000)
    brewer.save()                                    # ./brewer_models/my-model
    brewer.export(out_path="my-model.gguf", fmt="gguf")  # runs in llama.cpp

CLI::

    python -m hypernix brew new  --preset small --name my-model --save-dir ./models
    python -m hypernix brew list
    python -m hypernix brew train --name my-model --data corpus.txt --steps 2000
    python -m hypernix brew export --name my-model --format gguf --out my-model.gguf
    python -m hypernix brew gguf ~/.hypernix/models/HyperNix.3-mini --outtype q8_0
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW

# ---------------------------------------------------------------------------
# Module-level registry
# ---------------------------------------------------------------------------

#: Maps registered model name → (BrewerConfig, Path | None) tuples.
BREWER_REGISTRY: dict[str, dict] = {}


# ---------------------------------------------------------------------------
# BrewerConfig
# ---------------------------------------------------------------------------

@dataclass
class BrewerConfig:
    """All hyperparameters for a ``hyperNix0x-v2`` style model.

    Args:
        vocab_size:         Vocabulary size (default 32 000).
        n_layers:           Number of transformer blocks (9 – 36).
        n_heads:            Number of query attention heads.
        n_kv_heads:         Number of key/value heads for GQA.  Must divide
                            ``n_heads`` evenly.  Set equal to ``n_heads`` to
                            disable GQA (standard MHA).
        d_model:            Hidden / embedding dimension.
        d_ff:               Inner dimension of the SwiGLU FFN.  If 0, defaults
                            to ``int(d_model * 8 / 3)`` rounded to the nearest
                            multiple of 256.
        max_seq_len:        Maximum sequence length / context window.
        rope_theta:         RoPE base frequency (default 500 000.0, à la Llama3).
        norm_eps:           Epsilon for RMSNorm (default 1e-5).
        dropout:            Dropout probability applied in attention and FFN.
        tie_embeddings:     Share input-embedding weights with the output LM head.
        use_sliding_window: Enable sliding-window attention on odd-numbered layers.
        sliding_window_size:Local window size when sliding-window attention is on.
        attention_type:     ``"gqa"`` (default) or ``"mha"`` (forces n_kv_heads =
                            n_heads).
        name:               Human-readable label stored in checkpoints.
    """

    vocab_size: int = 32_000
    n_layers: int = 9
    n_heads: int = 32
    n_kv_heads: int = 8
    d_model: int = 1024
    d_ff: int = 0           # computed lazily (see __post_init__)
    max_seq_len: int = 20_482
    rope_theta: float = 500_000.0
    norm_eps: float = 1e-5
    dropout: float = 0.0
    tie_embeddings: bool = True
    use_sliding_window: bool = True
    sliding_window_size: int = 4096
    attention_type: str = "gqa"   # "gqa" | "mha"
    # "sdpa" (default), "eager", "flash_attn_legacy" or "fused": see
    # hypernix.runtime.attention_backend. Unavailable falls back to SDPA.
    attn_implementation: str = "sdpa"
    name: str = "hypernix0x-v2-custom"

    def __post_init__(self) -> None:
        if self.attention_type == "mha":
            self.n_kv_heads = self.n_heads
        if self.n_heads % self.n_kv_heads != 0:
            raise ValueError(
                f"n_heads ({self.n_heads}) must be divisible by "
                f"n_kv_heads ({self.n_kv_heads})"
            )
        if self.d_ff == 0:
            raw = int(self.d_model * 8 / 3)
            self.d_ff = (raw + 255) & ~255   # round up to multiple of 256

    # ------------------------------------------------------------------
    # Serialisation helpers
    # ------------------------------------------------------------------

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> BrewerConfig:
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> BrewerConfig:
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    def approx_params(self) -> int:
        """Rough parameter count estimate (millions would be /1e6)."""
        head_dim = self.d_model // self.n_heads
        embed = self.vocab_size * self.d_model
        attn = self.d_model * (
            self.n_heads * head_dim          # Q
            + self.n_kv_heads * head_dim     # K
            + self.n_kv_heads * head_dim     # V
            + self.n_heads * head_dim        # O
        )
        ffn = 3 * self.d_model * self.d_ff  # gate + up + down
        norms = 4 * self.d_model            # 2 norms per block + final
        per_block = attn + ffn + norms
        total = embed + self.n_layers * per_block
        if not self.tie_embeddings:
            total += self.vocab_size * self.d_model
        return total


# ---------------------------------------------------------------------------
# RMSNorm
# ---------------------------------------------------------------------------

class BrewerRMSNorm(nn.Module):
    """Root-mean-square layer normalisation (no bias, no mean subtraction)."""

    def __init__(self, dim: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = x.pow(2).mean(-1, keepdim=True).add(self.eps).rsqrt()
        return x * rms * self.weight


# ---------------------------------------------------------------------------
# RoPE helpers
# ---------------------------------------------------------------------------

def _build_rope_cache(
    seq_len: int,
    head_dim: int,
    theta: float,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Precompute cosine / sine tables for RoPE up to *seq_len* positions."""
    half = head_dim // 2
    inv_freq = 1.0 / (
        theta ** (torch.arange(0, half, device=device, dtype=torch.float32) / half)
    )
    positions = torch.arange(seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(positions, inv_freq)          # (seq_len, half)
    emb = torch.cat([freqs, freqs], dim=-1)           # (seq_len, head_dim)
    return emb.cos().to(dtype), emb.sin().to(dtype)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat([-x2, x1], dim=-1)


def _apply_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    # q/k shape: (B, n_heads, T, head_dim)
    # cos/sin shape: (T, head_dim)
    cos = cos.unsqueeze(0).unsqueeze(0)   # (1, 1, T, head_dim)
    sin = sin.unsqueeze(0).unsqueeze(0)
    q_rot = q * cos + _rotate_half(q) * sin
    k_rot = k * cos + _rotate_half(k) * sin
    return q_rot, k_rot


# ---------------------------------------------------------------------------
# BrewerEmbedding
# ---------------------------------------------------------------------------

class BrewerEmbedding(nn.Module):
    """Token embedding layer.  RoPE is applied inside :class:`BrewerAttention`."""

    def __init__(self, cfg: BrewerConfig) -> None:
        super().__init__()
        self.embed = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.dropout = nn.Dropout(cfg.dropout)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.embed(token_ids))


# ---------------------------------------------------------------------------
# BrewerAttention
# ---------------------------------------------------------------------------

class BrewerAttention(nn.Module):
    """Multi-head / Grouped Query Attention with RoPE and optional sliding window.

    When ``use_sliding_window=True`` and this layer index is odd, local
    attention is applied using a causal sliding-window mask of size
    ``sliding_window_size``.
    """

    def __init__(self, cfg: BrewerConfig, layer_idx: int = 0) -> None:
        super().__init__()
        self.n_heads = cfg.n_heads
        self.n_kv_heads = cfg.n_kv_heads
        self.head_dim = cfg.d_model // cfg.n_heads
        self.scale = self.head_dim ** -0.5
        self.n_rep = self.n_heads // self.n_kv_heads   # GQA repetition factor
        self.use_sliding_window = cfg.use_sliding_window and (layer_idx % 2 == 1)
        self.sliding_window_size = cfg.sliding_window_size
        self.dropout_p = cfg.dropout

        self.q_proj = nn.Linear(cfg.d_model, self.n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(cfg.d_model, self.n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(cfg.d_model, self.n_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.n_heads * self.head_dim, cfg.d_model, bias=False)

        self.rope_theta = cfg.rope_theta
        self._rope_cache: dict[tuple, tuple] = {}
        from ..runtime.attention_backend import resolve_implementation

        # Resolved once: a missing package warns at construction, not per step.
        self.attn_implementation = resolve_implementation(getattr(cfg, "attn_implementation", "sdpa"))

    # ------------------------------------------------------------------

    def _get_rope(
        self,
        seq_len: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        key = (seq_len, device, dtype)
        if key not in self._rope_cache:
            self._rope_cache[key] = _build_rope_cache(
                seq_len, self.head_dim, self.rope_theta, device, dtype
            )
        return self._rope_cache[key]

    def _sliding_mask(
        self, T: int, device: torch.device, dtype: torch.dtype
    ) -> torch.Tensor:
        """Return an additive causal sliding-window mask of shape (T, T).

        ``dist[i][j] = i - j`` is how far key *j* lies in the past of query
        *i*: positive is the past, zero is the token itself, negative is
        the future. A causal local window keeps ``0 <= dist <= win - 1``
        and masks everything else.

        This used to read ``(dist >= 0) | (dist < -(win - 1))``, which
        masks out the past and the token itself and *keeps* the strictly
        future positions inside the window -- an anti-causal band. On its
        own that is only half the story; see :meth:`forward` for what the
        two masks did together.
        """
        win = self.sliding_window_size
        idx = torch.arange(T, device=device)
        dist = idx.unsqueeze(1) - idx.unsqueeze(0)   # (T, T); + is the past
        mask = (dist < 0) | (dist > win - 1)         # True = mask out
        return mask.to(dtype) * torch.finfo(dtype).min

    def forward(
        self,
        x: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        B, T, _ = x.shape

        # Project
        q = self.q_proj(x)                                # (B, T, n_heads*hd)
        k = self.k_proj(x)                                # (B, T, n_kv_heads*hd)
        v = self.v_proj(x)

        # Reshape → (B, n_heads, T, head_dim)
        q = q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)

        # Apply RoPE
        cos, sin = self._get_rope(T, x.device, q.dtype)
        q, k = _apply_rope(q, k, cos, sin)

        impl = self.attn_implementation
        if impl in ("flash_attn_legacy", "fused") and not self.use_sliding_window and attn_mask is None:
            # Flash and fused kernels take the smaller K/V head count as it
            # is. Sliding-window layers stay on the masked SDPA path below:
            # the backend's fallback, should a kernel fail mid-run, has no
            # window, and must not silently widen the layer's view.
            from ..runtime.attention_backend import attention_forward

            attn_out = attention_forward(
                q, k, v, causal=True, implementation=impl,
                dropout_p=self.dropout_p if self.training else 0.0,
            )
            attn_out = attn_out.transpose(1, 2).contiguous().view(B, T, -1)
            return self.o_proj(attn_out)

        # GQA: expand KV heads to match Q heads
        if self.n_rep > 1:
            k = k.repeat_interleave(self.n_rep, dim=1)
            v = v.repeat_interleave(self.n_rep, dim=1)

        # A plain causal layer needs no mask tensor at all: is_causal lets
        # SDPA take its fused path instead of materialising a B*H*T*T
        # score matrix to add a mask to. is_causal and attn_mask are
        # mutually exclusive, so this is only the no-window, no-padding
        # case -- which is every even layer.
        if not self.use_sliding_window and attn_mask is None:
            attn_out = F.scaled_dot_product_attention(
                q, k, v,
                is_causal=True,
                dropout_p=self.dropout_p if self.training else 0.0,
            )
        else:
            causal_mask = torch.full(
                (T, T), torch.finfo(q.dtype).min, device=x.device, dtype=q.dtype
            )
            causal_mask = causal_mask.triu(diagonal=1)  # upper-triangular = -inf

            if self.use_sliding_window:
                sw_mask = self._sliding_mask(T, x.device, q.dtype)
                # Mask if EITHER is masked. These are *additive* masks --
                # 0 allows, finfo.min forbids -- so "either" is the
                # elementwise **minimum**. torch.maximum keeps the less
                # masked of the two, which is "allow if either allows",
                # and it let every query on an odd layer attend to its own
                # future: with the default window of 4096 and any sequence
                # no longer than that, the layer was fully bidirectional.
                # The model trains to a good loss and generates nothing.
                #
                # The two halves of this bug are coupled: minimum against
                # the old anti-causal window mask masks every position of
                # every row, and fixing that mask while keeping maximum
                # makes the window a silent no-op equal to plain causal.
                causal_mask = torch.minimum(causal_mask, sw_mask)

            if attn_mask is not None:
                causal_mask = causal_mask + attn_mask

            attn_out = F.scaled_dot_product_attention(
                q, k, v,
                attn_mask=causal_mask,
                dropout_p=self.dropout_p if self.training else 0.0,
            )

        # Merge heads → (B, T, d_model)
        attn_out = attn_out.transpose(1, 2).contiguous().view(B, T, -1)
        return self.o_proj(attn_out)


# ---------------------------------------------------------------------------
# BrewerFFN — SwiGLU
# ---------------------------------------------------------------------------

class BrewerFFN(nn.Module):
    """SwiGLU feed-forward network.

    Computes ``gate * silu(x) → down``, where the gate and up projections are
    separate linear layers (no bias), matching the Llama / Gemma / Qwen style.
    """

    def __init__(self, cfg: BrewerConfig) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.up_proj   = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.down_proj = nn.Linear(cfg.d_ff, cfg.d_model, bias=False)
        self.dropout   = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate = F.silu(self.gate_proj(x))
        up   = self.up_proj(x)
        return self.down_proj(self.dropout(gate * up))


# ---------------------------------------------------------------------------
# BrewerBlock
# ---------------------------------------------------------------------------

class BrewerBlock(nn.Module):
    """Single Pre-Norm transformer block: RMSNorm → Attention → RMSNorm → FFN."""

    def __init__(self, cfg: BrewerConfig, layer_idx: int) -> None:
        super().__init__()
        self.norm1   = BrewerRMSNorm(cfg.d_model, cfg.norm_eps)
        self.attn    = BrewerAttention(cfg, layer_idx)
        self.norm2   = BrewerRMSNorm(cfg.d_model, cfg.norm_eps)
        self.ffn     = BrewerFFN(cfg)
        self.drop    = nn.Dropout(cfg.dropout)

    def forward(
        self,
        x: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # Attention residual
        x = x + self.drop(self.attn(self.norm1(x), attn_mask))
        # FFN residual
        x = x + self.drop(self.ffn(self.norm2(x)))
        return x


# ---------------------------------------------------------------------------
# BrewerModel
# ---------------------------------------------------------------------------

class BrewerModel(nn.Module):
    """Full decoder-only transformer stack for the ``hyperNix0x-v2`` family.

    This is the raw PyTorch model.  Use :class:`Brewer` for the high-level API.
    """

    def __init__(self, cfg: BrewerConfig) -> None:
        super().__init__()
        self.cfg        = cfg
        self.embed      = BrewerEmbedding(cfg)
        self.blocks     = nn.ModuleList(
            [BrewerBlock(cfg, i) for i in range(cfg.n_layers)]
        )
        self.norm_out   = BrewerRMSNorm(cfg.d_model, cfg.norm_eps)
        self.lm_head    = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)

        # Weight tying
        if cfg.tie_embeddings:
            self.lm_head.weight = self.embed.embed.weight

        self._init_weights()

    # ------------------------------------------------------------------

    def _init_weights(self) -> None:
        """Scaled initialisation following the GPT-NeoX / LLaMA approach."""
        std = 0.02
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=std)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=std)

        # Scale residual projections by 1/sqrt(2*n_layers) (GPT-NeoX style)
        scale = (2 * self.cfg.n_layers) ** -0.5
        for block in self.blocks:
            nn.init.normal_(block.attn.o_proj.weight, mean=0.0, std=std * scale)
            nn.init.normal_(block.ffn.down_proj.weight, mean=0.0, std=std * scale)

    # ------------------------------------------------------------------

    def forward(
        self,
        input_ids: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Forward pass.

        Args:
            input_ids:  LongTensor of shape (B, T).
            attn_mask:  Optional additive float mask of shape (T, T) or
                        (B, 1, T, T).

        Returns:
            Logits tensor of shape (B, T, vocab_size).
        """
        x = self.embed(input_ids)
        for block in self.blocks:
            x = block(x, attn_mask)
        x = self.norm_out(x)
        return self.lm_head(x)

    def num_params(self, trainable_only: bool = False) -> int:
        params = (p for p in self.parameters() if p.requires_grad) if trainable_only else self.parameters()
        return sum(p.numel() for p in params)


# ---------------------------------------------------------------------------
# Preset factory functions
# ---------------------------------------------------------------------------

def hypernix0x_v2_33m() -> BrewerConfig:
    """``hyperNix0x-v2-33m`` — 6 layers, ~33.6429M params (33,642,900 parameters), ctx=4096.

    Designed for lightweight edge devices, fast inference, and image text-to-text models.
    """
    return BrewerConfig(
        name="hypernix0x-v2-33m",
        vocab_size=32_000,
        n_layers=6,
        n_heads=16,
        n_kv_heads=4,
        d_model=512,
        d_ff=1444,            # tuned for 33.6429M total parameters
        max_seq_len=4096,
        rope_theta=100_000.0,
        norm_eps=1e-5,
        dropout=0.0,
        tie_embeddings=True,
        use_sliding_window=True,
        sliding_window_size=1024,
        attention_type="gqa",
    )


def hypernix0x_v2_micro() -> BrewerConfig:
    """Alias for ``hypernix0x-v2-33m`` (33.6429M parameters)."""
    return hypernix0x_v2_33m()


def hypernix0x_v2_small() -> BrewerConfig:
    """``hyperNix0x-v2-small`` — 9 layers, ~458 M params, ctx=20 482.

    Inspired by LFM2.5 / GPT-NeoX / Gemma4 / Qwen3.5 design choices.
    """
    return BrewerConfig(
        name="hypernix0x-v2-small",
        vocab_size=32_000,
        n_layers=9,
        n_heads=32,
        n_kv_heads=8,
        d_model=1024,
        d_ff=0,            # auto: ~2816
        max_seq_len=20_482,
        rope_theta=500_000.0,
        norm_eps=1e-5,
        dropout=0.0,
        tie_embeddings=True,
        use_sliding_window=True,
        sliding_window_size=4096,
        attention_type="gqa",
    )


def hypernix0x_v2_medium() -> BrewerConfig:
    """``hyperNix0x-v2-medium`` — 18 layers, ~918 M params, ctx=40 964."""
    return BrewerConfig(
        name="hypernix0x-v2-medium",
        vocab_size=32_000,
        n_layers=18,
        n_heads=32,
        n_kv_heads=8,
        d_model=1280,
        d_ff=0,            # auto: ~3328
        max_seq_len=40_964,
        rope_theta=500_000.0,
        norm_eps=1e-5,
        dropout=0.0,
        tie_embeddings=True,
        use_sliding_window=True,
        sliding_window_size=8192,
        attention_type="gqa",
    )


def hypernix0x_v2_large() -> BrewerConfig:
    """``hyperNix0x-v2-large`` — 36 layers, ~3.5 B params, ctx=103 724."""
    return BrewerConfig(
        name="hypernix0x-v2-large",
        vocab_size=32_000,
        n_layers=36,
        n_heads=32,
        n_kv_heads=8,
        d_model=2048,
        d_ff=0,            # auto: ~5376
        max_seq_len=103_724,
        rope_theta=500_000.0,
        norm_eps=1e-5,
        dropout=0.0,
        tie_embeddings=True,
        use_sliding_window=True,
        sliding_window_size=16_384,
        attention_type="gqa",
    )


# ---------------------------------------------------------------------------
# CPU-oriented presets — noticeably smaller than hypernix0x-v2-33m (the
# smallest of the presets above, itself pitched at "lightweight edge
# devices" rather than CPU specifically). Plain MHA (no GQA) and no
# sliding window on all three: at these sizes and context lengths neither
# buys real speed, just extra code paths — simplicity was prioritized over
# squeezing out marginal throughput a CPU won't meaningfully benefit from
# anyway. Parameter counts below are measured (BrewerModel(cfg).num_params()),
# not estimated, matching how hypernix0x_v2_33m documents its own count.
# ---------------------------------------------------------------------------

def hypernix0x_v2_cpu_nano() -> BrewerConfig:
    """``hyperNix0x-v2-cpu-nano`` — 4 layers, ~2.0737M params (2,073,728 parameters), ctx=512.

    Smallest preset in the family. Sized for CPU-only training and
    inference — smoke tests, quick architecture prototyping, low-power
    devices — not production output quality.
    """
    return BrewerConfig(
        name="hypernix0x-v2-cpu-nano",
        vocab_size=8_000,
        n_layers=4,
        n_heads=4,
        n_kv_heads=4,
        d_model=128,
        d_ff=0,            # auto: 512
        max_seq_len=512,
        rope_theta=10_000.0,
        norm_eps=1e-5,
        dropout=0.0,
        tie_embeddings=True,
        use_sliding_window=False,
        attention_type="mha",
    )


def hypernix0x_v2_cpu_tiny() -> BrewerConfig:
    """``hyperNix0x-v2-cpu-tiny`` — 6 layers, ~9.2111M params (9,211,136 parameters), ctx=1024.

    A step up from cpu-nano — still comfortably trainable on CPU, with
    more capacity and context than a pure smoke test needs.
    """
    return BrewerConfig(
        name="hypernix0x-v2-cpu-tiny",
        vocab_size=16_000,
        n_layers=6,
        n_heads=8,
        n_kv_heads=8,
        d_model=256,
        d_ff=0,            # auto: 768
        max_seq_len=1024,
        rope_theta=10_000.0,
        norm_eps=1e-5,
        dropout=0.0,
        tie_embeddings=True,
        use_sliding_window=False,
        attention_type="mha",
    )


def hypernix0x_v2_cpu_small() -> BrewerConfig:
    """``hyperNix0x-v2-cpu-small`` — 8 layers, ~26.4503M params (26,450,304 parameters), ctx=2048.

    The largest CPU-oriented preset — still noticeably smaller than
    ``hypernix0x-v2-33m``/``micro`` (the smallest GPU-oriented preset above)
    so CPU training stays practical, while having enough capacity for more
    than a smoke test.
    """
    return BrewerConfig(
        name="hypernix0x-v2-cpu-small",
        vocab_size=32_000,
        n_layers=8,
        n_heads=8,
        n_kv_heads=8,
        d_model=384,
        d_ff=0,            # auto: 1024
        max_seq_len=2048,
        rope_theta=10_000.0,
        norm_eps=1e-5,
        dropout=0.0,
        tie_embeddings=True,
        use_sliding_window=False,
        attention_type="mha",
    )


def custom_arch(**kwargs) -> BrewerConfig:
    """Create a fully user-defined :class:`BrewerConfig` by keyword argument.

    Any field of :class:`BrewerConfig` can be overridden.  Unspecified fields
    take their default values.

    Example::

        cfg = custom_arch(n_layers=12, d_model=512, max_seq_len=8192)
    """
    return BrewerConfig(**kwargs)


# ---------------------------------------------------------------------------
# Training utilities
# ---------------------------------------------------------------------------

class _SimpleTextDataset:
    """Character-level text dataset backed by a single UTF-8 file.

    Chunks the file into non-overlapping windows of ``seq_len`` tokens.
    All characters are mapped to a compact integer vocabulary.

    *vocab* is the vocabulary of a model being trained further: its ids are
    kept, and characters it has never seen are appended after them. Sorting
    afresh would renumber every character the model already learned.
    """

    def __init__(self, path: str | Path, seq_len: int, vocab: list[str] | None = None) -> None:
        text = Path(path).read_text(encoding="utf-8", errors="replace")
        chars = list(vocab or [])
        known = set(chars)
        chars += sorted(set(text) - known)
        self.chars = chars
        self.vocab_size = len(chars)
        self.stoi: dict[str, int] = {c: i for i, c in enumerate(chars)}
        self.itos: dict[int, str] = {i: c for c, i in self.stoi.items()}
        data = torch.tensor([self.stoi[c] for c in text], dtype=torch.long)
        # Trim to full chunks
        n_chunks = (len(data) - 1) // seq_len
        if n_chunks < 1:
            raise ValueError(
                f"Data file too short for seq_len={seq_len}. "
                f"Need at least {seq_len + 1} characters, got {len(data)}."
            )
        self.data = data[: n_chunks * seq_len + 1]
        self.seq_len = seq_len
        self.n_chunks = n_chunks

    def __len__(self) -> int:
        return self.n_chunks

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        start = idx * self.seq_len
        x = self.data[start : start + self.seq_len]
        y = self.data[start + 1 : start + self.seq_len + 1]
        return x, y

    def random_batch(
        self, batch_size: int, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor]:
        indices = torch.randint(0, len(self), (batch_size,))
        xs, ys = zip(*[self[i] for i in indices.tolist()], strict=True)
        return torch.stack(xs).to(device), torch.stack(ys).to(device)


class _TokenTextDataset(_SimpleTextDataset):
    """Token-level text dataset: a model's own ``tokenizer.json`` (BPE or any
    other ``tokenizers`` model) over a UTF-8 file, for training a model that
    was trained on those tokens (a Hub model, say) further.

    Each non-empty line is a piece of text; pieces are joined with the
    tokenizer's end-of-text token when it has one, so the model learns where
    one ends, as it would have in pretraining.
    """

    def __init__(self, path: str | Path, seq_len: int, tokenizer: str | Path) -> None:
        from hypernix.system.deps import require_tokenizers

        require_tokenizers()
        from tokenizers import Tokenizer

        tok = Tokenizer.from_file(str(tokenizer))
        eos = next((tok.token_to_id(t) for t in ("<|endoftext|>", "</s>", "<eos>", "<|end_of_text|>")
                    if tok.token_to_id(t) is not None), None)
        text = Path(path).read_text(encoding="utf-8", errors="replace")
        pieces = [p for p in text.split("\n\n") if p.strip()] or [text]
        ids: list[int] = []
        for i in range(0, len(pieces), 1024):
            for enc in tok.encode_batch(pieces[i:i + 1024], add_special_tokens=False):
                ids.extend(enc.ids)
                if eos is not None:
                    ids.append(eos)
        self.chars = []                       # no character vocabulary: the tokenizer is the vocabulary
        self.vocab_size = (max(ids) + 1) if ids else 0
        self.tokenizer = str(tokenizer)
        data = torch.tensor(ids, dtype=torch.long)
        n_chunks = (len(data) - 1) // seq_len
        if n_chunks < 1:
            raise ValueError(f"Data file too short for seq_len={seq_len}: it is {len(data)} tokens, "
                             f"and needs at least {seq_len + 1}.")
        self.data = data[: n_chunks * seq_len + 1]
        self.seq_len = seq_len
        self.n_chunks = n_chunks


def model_tokenizer(folder: str | Path) -> Path | None:
    """The ``tokenizer.json`` a model folder carries (beside its weights, or in ``tokenizer/``)."""
    for candidate in (Path(folder) / "tokenizer.json", Path(folder) / "tokenizer" / "tokenizer.json"):
        if candidate.is_file():
            return candidate
    return None


def _recipe(config: object) -> dict | None:
    """V4.2.5's (and V5's) training recipe for *config*; ``None`` for every other architecture."""
    if not _is_v425(config):
        return None
    from ..models.hnx0xv4_2_5 import training_recipe

    return training_recipe(config)  # type: ignore[arg-type]


def _wsd_lambda(steps: int, recipe: dict) -> Callable[[int], float]:
    """Warmup-stable-decay: linear warm-up, flat, then a 1 - sqrt(t) decay to 0 over the last part."""
    warmup = max(1, round(steps * float(recipe.get("warmup_fraction", 0.01))))
    decay = float(recipe.get("decay_fraction", 0.2))
    floor = float(recipe.get("min_learning_rate", 0.0)) / max(float(recipe["learning_rate"]), 1e-12)

    def factor(step: int) -> float:
        if step < warmup:
            return step / warmup
        progress = step / max(1, steps)
        start = 1.0 - decay
        if decay <= 0 or progress < start:
            return 1.0
        return max(floor, 1.0 - math.sqrt(min(1.0, (progress - start) / decay)))

    return factor


def train_model(
    model: BrewerModel,
    config: BrewerConfig,
    data_path: str | Path,
    steps: int,
    lr: float | None = None,
    batch_size: int = 4,
    device: str = "auto",
    checkpoint_dir: str | Path | None = None,
    log_callback: Callable[[int, float], None] | None = None,
    char_vocab: list[str] | None = None,
    tokenizer: str | Path | None = None,
) -> list[str]:
    """Train *model* in-place on a plain-text corpus.

    This is a minimal but fully functional training loop suitable for
    character-level experiments.  For production workloads you should
    use a proper tokeniser and data pipeline.

    Args:
        model:          A :class:`BrewerModel` (already initialised).
        config:         The :class:`BrewerConfig` used to build *model*.
        data_path:      Path to a UTF-8 text file used as the training corpus.
        steps:          Total number of gradient update steps.
        lr:             AdamW peak learning rate. ``None``: V4.2.5 and V5 use their
                        :func:`~hypernix.models.hnx0xv4_2_5.training_recipe` (3e-3 under
                        15M parameters, warmup-stable-decay, their full context); every
                        other architecture 3e-4 with warmup and cosine, as before.
        batch_size:     Sequences per micro-batch.
        device:         ``"auto"`` selects CUDA → MPS → CPU automatically.
        checkpoint_dir: Directory to save ``step_*.pt`` checkpoints every 500
                        steps.  Created if it doesn't exist.  Skipped if None.
        log_callback:   Optional ``(step, loss) → None`` callable invoked at
                        every logging step (every 100 steps).
        char_vocab:     The character vocabulary of a model being trained
                        further, so its ids stay the same.
        tokenizer:      A ``tokenizer.json``: train on its tokens instead of
                        characters (fine-tuning a model trained on them).

    Returns:
        The character vocabulary, id order. Keep it: without it the model's
        output ids cannot be turned back into text, anywhere. ``Brewer``
        saves it as ``char_vocab.json``, and it goes into every checkpoint.
        Empty when training on a *tokenizer*'s tokens.
    """
    # ---- Device selection -------------------------------------------------
    if device == "auto":
        if torch.cuda.is_available():
            _device = torch.device("cuda")
        elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            _device = torch.device("mps")
        else:
            _device = torch.device("cpu")
    else:
        _device = torch.device(device)

    model = model.to(_device)
    model.train()

    # ---- Recipe -----------------------------------------------------------
    recipe = _recipe(config)
    if lr is None:
        lr = float(recipe["learning_rate"]) if recipe else 3e-4

    # ---- Dataset ----------------------------------------------------------
    # V4.2.5 trains at its full context, so every position it is used at has been trained;
    # the others keep the 512-token cap (RAM).
    seq_len = int(recipe["seq_len"]) if recipe else min(config.max_seq_len, 512)
    dataset: _SimpleTextDataset
    if tokenizer is not None:
        if char_vocab:
            raise ValueError("a model trained on characters (char_vocab) cannot be trained on a tokenizer's tokens")
        dataset = _TokenTextDataset(data_path, seq_len, tokenizer)
        if dataset.vocab_size > config.vocab_size:
            raise ValueError(
                f"{tokenizer} gives token ids up to {dataset.vocab_size - 1}, past this model's "
                f"vocab_size={config.vocab_size}: it is not this model's tokenizer."
            )
    else:
        dataset = _SimpleTextDataset(data_path, seq_len, vocab=char_vocab)

    # More characters than embeddings is not a warning: the first id past
    # the table is an IndexError on CPU and a device-side assert on CUDA,
    # a long way into a run. Refused here, before anything is spent.
    if dataset.vocab_size > config.vocab_size:
        raise ValueError(
            f"The data has {dataset.vocab_size} distinct characters but the model "
            f"has vocab_size={config.vocab_size}. Use a larger vocab_size."
        )

    # ---- Optimizer --------------------------------------------------------
    groups = model.param_groups(lr) if callable(getattr(model, "param_groups", None)) else model.parameters()
    optimizer = AdamW(
        groups,
        lr=lr,
        betas=(0.9, 0.95),
        weight_decay=0.1,
        eps=1e-8,
    )

    # Linear warm-up over the first 10% of steps, then cosine decay; V4.2.5's recipe:
    # 1% warm-up, flat, then 1 - sqrt(t) over the last 20%.
    _lr_lambda = _wsd_lambda(steps, recipe) if recipe and recipe.get("scheduler") == "wsd" else None
    warmup_steps = max(1, steps // 10)

    def _cosine(step: int) -> float:
        if step < warmup_steps:
            return step / warmup_steps
        progress = (step - warmup_steps) / max(1, steps - warmup_steps)
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress))

    if _lr_lambda is None:
        _lr_lambda = _cosine

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda)

    # ---- Checkpoint dir ---------------------------------------------------
    ckpt_dir: Path | None = None
    if checkpoint_dir is not None:
        ckpt_dir = Path(checkpoint_dir)
        ckpt_dir.mkdir(parents=True, exist_ok=True)

    # ---- Training loop ----------------------------------------------------
    print(
        f"[brewer] Training '{config.name}' — "
        f"{model.num_params():,} params on {_device} "
        f"for {steps} steps (seq_len={seq_len}, batch={batch_size}, lr={lr:.1e}"
        + (", V4.2.5 recipe" if recipe else "")
        + (f", {len(dataset.data):,} tokens of its tokenizer" if tokenizer is not None else "") + ").",
        flush=True,
    )
    t0 = time.perf_counter()
    running_loss = 0.0

    for step in range(1, steps + 1):
        x, y = dataset.random_batch(batch_size, _device)

        optimizer.zero_grad(set_to_none=True)
        objective = getattr(model, "training_loss", None)
        if callable(objective):
            # V4.2.5: its own objective (chunked LM head, z-loss, LightMTP, router balance).
            loss = objective(x, y)
        else:
            logits = model(x)                 # (B, T, vocab_size)
            loss = F.cross_entropy(
                logits.view(-1, config.vocab_size),
                y.view(-1),
            )
            auxiliary = getattr(model, "auxiliary_loss", None)
            if callable(auxiliary):
                # V3-2: early exits, skip gates, the tool gate (and its experts).
                loss = loss + auxiliary(y)
            else:
                aux = getattr(model, "aux_loss", None)  # V3 mixture of experts: keep the experts balanced
                if isinstance(aux, torch.Tensor) and aux.requires_grad:
                    loss = loss + 0.01 * aux
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

        running_loss += loss.item()

        if step % 100 == 0:
            avg_loss = running_loss / 100
            running_loss = 0.0
            elapsed = time.perf_counter() - t0
            lr_now = scheduler.get_last_lr()[0]
            print(
                f"[brewer] step {step:>6}/{steps}  "
                f"loss={avg_loss:.4f}  lr={lr_now:.2e}  "
                f"elapsed={elapsed:.1f}s",
                flush=True,
            )
            if log_callback is not None:
                log_callback(step, avg_loss)

        if ckpt_dir is not None and step % 500 == 0:
            ckpt_path = ckpt_dir / f"step_{step:07d}.pt"
            torch.save(
                {
                    "step": step,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scheduler_state_dict": scheduler.state_dict(),
                    "config": config.to_dict(),
                    "char_vocab": dataset.chars,
                    "loss": avg_loss if step % 100 == 0 else None,
                },
                ckpt_path,
            )
            print(f"[brewer] checkpoint saved → {ckpt_path}", flush=True)

    total_time = time.perf_counter() - t0
    print(f"[brewer] Training complete in {total_time:.1f}s.", flush=True)
    return dataset.chars


# ---------------------------------------------------------------------------
# Export helpers
# ---------------------------------------------------------------------------

def _export_pt(
    model: BrewerModel, config: BrewerConfig, out_path: Path,
    char_vocab: list[str] | None = None,
) -> None:
    """Save model as a standard PyTorch state-dict bundle."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    bundle = {
        "config": config.to_dict(),
        "model_state_dict": model.state_dict(),
        "arch": _arch_name(config),
        "version": 3 if _is_v3(config) else 2,
    }
    if char_vocab:
        bundle["char_vocab"] = list(char_vocab)
    torch.save(bundle, out_path)
    print(f"[brewer] Exported PyTorch model → {out_path}")


def _export_hnxg(model: BrewerModel, config: BrewerConfig, out_path: Path) -> None:
    """The old ``HNXG`` flat binary: F32 tensors behind a JSON header.

    This is what ``fmt="gguf"`` used to write. It is not GGUF -- no
    llama.cpp opens it -- and it is kept, as ``fmt="hnxg"``, only for
    anything that already parses it. ``fmt="gguf"`` now writes a real
    GGUF; see :mod:`hypernix.models.brewer_gguf`.
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    import struct

    header = json.dumps(
        {"arch": "hypernix0x-v2", "config": config.to_dict(), "version": 2},
        separators=(",", ":"),
    ).encode("utf-8")

    state = model.state_dict()
    tensor_index: list[dict] = []
    blobs: list[bytes] = []
    offset = 0

    for name, tensor in state.items():
        data = tensor.cpu().float().numpy().tobytes()
        tensor_index.append(
            {
                "name": name,
                "shape": list(tensor.shape),
                "dtype": "F32",
                "offset": offset,
                "size": len(data),
            }
        )
        blobs.append(data)
        offset += len(data)

    index_bytes = json.dumps(tensor_index, separators=(",", ":")).encode("utf-8")

    with open(out_path, "wb") as f:
        # Magic + version
        f.write(b"HNXG")                              # HyperNiX GGuf
        f.write(struct.pack("<I", 2))                  # format version
        # Header length + content
        f.write(struct.pack("<I", len(header)))
        f.write(header)
        # Index length + content
        f.write(struct.pack("<I", len(index_bytes)))
        f.write(index_bytes)
        # Tensor data
        for blob in blobs:
            f.write(blob)

    print(f"[brewer] Exported GGUF-style model → {out_path} ({out_path.stat().st_size:,} bytes)")


# ---------------------------------------------------------------------------
# Architecture dispatch: V2 by default, V3 (--arch) or V4 (-E) when asked
# ---------------------------------------------------------------------------

def _is_v3(config: object) -> bool:
    """V3, V3-2, V3-3 (``--arch``), V4, V4.1 and the MoEs (``-E``): the native models, not hyperNix0x-v2."""
    from ..models.hnx0xv3_2 import is_native_family

    return is_native_family(config)


def _is_v4(config: object) -> bool:
    return str(getattr(config, "arch", "")) in ("hypernix0x-v4", "hypernix0x-v4-moe")


def _is_v41(config: object) -> bool:
    return str(getattr(config, "arch", "")) in ("hypernix0x-v4.1", "hypernix0x-v4.1-moe")


def _is_v42(config: object) -> bool:
    return str(getattr(config, "arch", "")) in ("hypernix0x-v4.2", "hypernix0x-v4.2-moe")


def _is_v425(config: object) -> bool:
    return str(getattr(config, "arch", "")) in ("hypernix0x-v4.2.5", "hypernix0x-v4.2.5-moe", "hypernix0x-v5")


def _model_for(config: object) -> nn.Module:
    """The model class a config describes: V2's :class:`BrewerModel`, or
    :class:`~hypernix.models.hnx0xv3.HyperNix0xV3Model` for a V3 config."""
    if _is_v3(config):
        from ..models.hnx0xv3_2 import model_for

        return model_for(config)  # type: ignore[arg-type]
    return BrewerModel(config)  # type: ignore[arg-type]


def load_config(path: str | Path) -> object:
    """A ``config.json`` as the config class its ``arch`` names."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    from ..models.hnx0xv3_2 import config_from_dict, is_native_family

    return config_from_dict(data) if is_native_family(data) else BrewerConfig.from_dict(data)


def _arch_name(config: object) -> str:
    return str(getattr(config, "arch", "")) if _is_v3(config) else "hypernix0x-v2"


# ---------------------------------------------------------------------------
# Brewer — high-level API
# ---------------------------------------------------------------------------

class Brewer:
    """High-level API for building, training, and exporting ``hyperNix0x-v2`` models.

    Example::

        from hypernix.brewer import Brewer, hypernix0x_v2_small

        brewer = Brewer(hypernix0x_v2_small(), name="my-small")
        model  = brewer.build()
        brewer.train(data_path="wiki.txt", steps=5000)
        brewer.export("my-small.gguf", fmt="gguf")
    """

    def __init__(
        self,
        config: BrewerConfig,
        name: str | None = None,
        save_dir: str | Path | None = None,
    ) -> None:
        self.config = config
        self.name = name or config.name
        self.save_dir = Path(save_dir) if save_dir else Path.cwd() / "brewer_models" / self.name
        self._model: BrewerModel | None = None
        #: The character vocabulary ``train`` learned, in id order.
        self.char_vocab: list[str] | None = None
        self._register()

    # ------------------------------------------------------------------

    def _register(self) -> None:
        BREWER_REGISTRY[self.name] = {
            "config": self.config.to_dict(),
            "save_dir": str(self.save_dir),
            "built": False,
            "trained": False,
        }
        # Optionally insert a stub entry into download.KNOWN_MODELS
        try:
            from hypernix.models.download import KNOWN_MODELS, ModelInfo  # type: ignore
            key = self.name.lower()
            if key not in KNOWN_MODELS:
                KNOWN_MODELS[key] = ModelInfo(
                    repo_id=f"local/brewer/{self.name}",
                    arch=_arch_name(self.config),
                    notes=f"Locally brewed model '{self.name}'.",
                    family="brewer",
                )
        except Exception:  # noqa: BLE001
            pass

    # ------------------------------------------------------------------

    def build(self, device: str = "cpu") -> BrewerModel:
        """Instantiate and return the :class:`BrewerModel`.

        The model is also stored as ``self.model`` for subsequent calls to
        :meth:`train` and :meth:`export`.
        """
        self._model = _model_for(self.config)  # type: ignore[assignment]
        setter = getattr(self._model, "set_compression", None)
        tok_file = model_tokenizer(self.save_dir) if callable(setter) else None
        if tok_file is not None:
            from hypernix.system.deps import require_tokenizers

            require_tokenizers()
            from tokenizers import Tokenizer

            setter(Tokenizer.from_file(str(tok_file)))  # type: ignore[misc]   # V4's n-gram ids
        self._model = self._model.to(torch.device(device))
        BREWER_REGISTRY[self.name]["built"] = True
        params = self._model.num_params()
        print(
            f"[brewer] Built '{self.name}' ({_arch_name(self.config)}) — "
            f"{params:,} params ({params / 1e6:.1f} M)  "
            f"n_layers={self.config.n_layers}  "
            f"d_model={self.config.d_model}  "
            f"ctx={self.config.max_seq_len:,}",
            flush=True,
        )
        return self._model

    @property
    def model(self) -> BrewerModel:
        if self._model is None:
            raise RuntimeError("Model not built yet — call .build() first.")
        return self._model

    # ------------------------------------------------------------------

    def train(
        self,
        data_path: str | Path,
        steps: int = 1000,
        lr: float | None = None,
        batch_size: int = 4,
        device: str = "auto",
        log_callback: Callable[[int, float], None] | None = None,
    ) -> None:
        """Train the model on a text corpus.  Builds if not yet built."""
        if self._model is None:
            self.build()
        # A folder with its own tokenizer.json (a Hub model's BPE, say) is
        # trained on that tokenizer's tokens: renumbering them as characters
        # would teach it the wrong ids. Only a character model has char_vocab.
        tokenizer = None if self.char_vocab else model_tokenizer(self.save_dir)
        vocab = train_model(
            model=self.model,
            config=self.config,
            char_vocab=self.char_vocab,
            tokenizer=tokenizer,
            data_path=data_path,
            steps=steps,
            lr=lr,
            batch_size=batch_size,
            device=device,
            checkpoint_dir=self.save_dir / "checkpoints",
            log_callback=log_callback,
        )
        if tokenizer is None:
            self.char_vocab = vocab
        BREWER_REGISTRY[self.name]["trained"] = True

    # ------------------------------------------------------------------

    def export(
        self,
        out_path: str | Path | None = None,
        fmt: str = "pt",
        *,
        outtype: str = "f16",
        tokenizer: str | Path | None = None,
        context: str | int = "auto",
        arch: str = "llama",
    ) -> Path:
        """Export the model to a file.

        Args:
            out_path:  Destination file.  Defaults to ``<save_dir>/<name>.<ext>``.
            fmt:       ``"pt"`` (PyTorch state-dict), ``"gguf"`` (a real GGUF
                       llama.cpp runs, as the ``llama`` architecture) or
                       ``"hnxg"`` (the old flat binary ``gguf`` used to mean).
            outtype:   GGUF tensor type: ``f32``, ``f16``, ``bf16`` or ``q8_0``.
            tokenizer: A ``tokenizer.json`` (or its folder) for the GGUF.
                       Without one, the character vocabulary ``train``
                       learned is used.
            context:   GGUF context: ``"auto"`` (capped at the sliding
                       window, where llama.cpp is exact), ``"full"`` or a
                       number of tokens.

        Returns:
            The resolved output path.
        """
        fmt_lower = fmt.lower()
        if out_path is None:
            ext = {"gguf": f"{outtype.lower()}.gguf", "hnxg": "hnxg"}.get(fmt_lower, "pt")
            out_path = self.save_dir / f"{self.name}.{ext}"
        out = Path(out_path)

        if fmt_lower in ("hnxg", "gguf") and _is_v42(self.config):
            raise ValueError("HyperNix0xV4.2 has no GGUF or HNXG form yet; export --format pt.")
        if fmt_lower in ("hnxg", "gguf") and _is_v425(self.config):
            raise ValueError("HyperNix0xV4.2.5 and V5 have no GGUF or HNXG form yet; export --format pt.")
        if fmt_lower == "hnxg" and _is_v41(self.config):
            raise ValueError("HyperNix0xV4.1 has no HNXG form; export --format gguf (hnx0xv4-1, which "
                             "Strife runs) or pt.")
        if fmt_lower == "gguf" and _is_v41(self.config):
            from ..models.hnx0xv4_1_gguf import export_v41_gguf

            report = export_v41_gguf(self.model.state_dict(), self.config, out, tokenizer=tokenizer,
                                     folder=self.save_dir if tokenizer is None else None,
                                     outtype=outtype, name=self.name)
            print(f"[brewer] {report.path}: hnx0xv4-1 for Strife (hnx strife serve, through PyTorch) and "
                  "the llama.cpp fork (native/ggml-hnx/build.sh); stock llama.cpp cannot load it")
            return out
        if fmt_lower == "hnxg" and _is_v4(self.config):
            raise ValueError("HyperNix0xV4 has no HNXG form; export --format gguf (hnx0xv4, which "
                             "Strife and the llama.cpp fork run) or pt.")
        if fmt_lower == "gguf" and _is_v4(self.config):
            from ..models.hnx0xv4_gguf import export_v4_gguf

            report = export_v4_gguf(self.model.state_dict(), self.config, out, tokenizer=tokenizer,
                                    folder=self.save_dir if tokenizer is None else None,
                                    outtype=outtype, name=self.name)
            print(f"[brewer] {report.path}: hnx0xv4 for Strife (hnx strife serve) and the llama.cpp "
                  "fork (native/ggml-hnx/build.sh); stock llama.cpp cannot load it")
            return out
        if fmt_lower == "hnxg" and _is_v3(self.config):
            raise ValueError("HyperNix0xV3 has no HNXG form; export --format gguf (for the "
                             "llama.cpp fork that native/ggml-hnx/build.sh makes) or pt.")
        if fmt_lower == "gguf" and _is_v3(self.config):
            from ..models.hnx0xv3_gguf import export_v3_gguf, gguf_arch

            report = export_v3_gguf(self.model.state_dict(), self.config, out,
                                    char_vocab=self.char_vocab or None, tokenizer=tokenizer,
                                    folder=self.save_dir if tokenizer is None else None,
                                    outtype=outtype)
            print(f"[brewer] {report.path}: {gguf_arch(self.config)} for the llama.cpp fork "
                  f"(native/ggml-hnx/build.sh); stock llama.cpp cannot load it")
            return out
        if fmt_lower == "gguf":
            from ..models.brewer_gguf import export_gguf

            report = export_gguf(
                self.save_dir if self.save_dir.is_dir() else None, out,
                state_dict=self.model.state_dict(), config=self.config,
                char_vocab=self.char_vocab, tokenizer=tokenizer,
                outtype=outtype, context=context, name=self.name, arch=arch,
            )
            print(f"[brewer] Exported GGUF → {report.summary()}")
            for note in report.notes:
                print(f"[brewer]   note: {note}")
        elif fmt_lower == "hnxg":
            _export_hnxg(self.model, self.config, out)
        elif fmt_lower in ("pt", "pytorch"):
            _export_pt(self.model, self.config, out, self.char_vocab)
        else:
            raise ValueError(f"Unknown export format: {fmt!r}. Choose 'pt', 'gguf' or 'hnxg'.")
        return out

    # ------------------------------------------------------------------

    def save(self, directory: str | Path | None = None) -> Path:
        """Write the model folder every HyperNix loader reads.

        ``config.json``, ``model.safetensors`` (a tied head saved once, as
        on the Hub) and, for a character-level model, ``char_vocab.json``.
        The same layout HyperNix.3-mini ships in, so the runner, NeoOven,
        ``brew gguf`` and the catalogue all find it.
        """
        from safetensors.torch import save_file

        from ..models.brewer_gguf import CHAR_VOCAB_FILE, write_char_vocab

        folder = Path(directory) if directory else self.save_dir
        folder.mkdir(parents=True, exist_ok=True)
        self.config.save(folder / "config.json")
        state = {
            k: v.detach().to("cpu").contiguous()
            for k, v in self.model.state_dict().items()
            if not (self.config.tie_embeddings and k == "lm_head.weight")
        }
        save_file(state, str(folder / "model.safetensors"))
        if self.char_vocab:
            write_char_vocab(folder / CHAR_VOCAB_FILE, self.char_vocab)
        print(f"[brewer] Saved → {folder}")
        return folder

    @classmethod
    def from_dir(cls, directory: str | Path, name: str | None = None) -> Brewer:
        """A :class:`Brewer` from a model folder, weights and vocabulary included.

        A folder with only a ``config.json`` (what ``brew new`` writes) comes
        back built and untrained.
        """
        from ..models.brewer_gguf import CHAR_VOCAB_FILE, read_char_vocab

        folder = Path(directory)
        cfg = load_config(folder / "config.json")
        brewer = cls(cfg, name=name or cfg.name, save_dir=folder)  # type: ignore[arg-type]
        brewer.build()
        weights = folder / "model.safetensors"
        if weights.is_file():
            from safetensors.torch import load_file

            state = load_file(str(weights), device="cpu")
            missing, unexpected = brewer.model.load_state_dict(state, strict=False)
            bad = [k for k in missing if not (k == "lm_head.weight" and cfg.tie_embeddings)]
            if unexpected or bad:
                raise ValueError(f"{weights} does not match config.json: missing {bad[:5]}, "
                                 f"unexpected {unexpected[:5]}")
            BREWER_REGISTRY[brewer.name]["trained"] = True
        if (folder / CHAR_VOCAB_FILE).is_file():
            brewer.char_vocab = read_char_vocab(folder / CHAR_VOCAB_FILE)
        return brewer

    # ------------------------------------------------------------------

    def save_config(self) -> Path:
        """Persist the :class:`BrewerConfig` to ``<save_dir>/config.json``."""
        self.save_dir.mkdir(parents=True, exist_ok=True)
        cfg_path = self.save_dir / "config.json"
        self.config.save(cfg_path)
        print(f"[brewer] Config saved → {cfg_path}")
        return cfg_path

    # ------------------------------------------------------------------

    @classmethod
    def from_checkpoint(cls, ckpt_path: str | Path, name: str | None = None) -> Brewer:
        """Restore a :class:`Brewer` (with built model) from a ``.pt`` checkpoint."""
        from ..security.safeload import load_checkpoint
        ckpt = load_checkpoint(ckpt_path)
        from ..models.hnx0xv3_2 import config_from_dict
        from ..models.hnx0xv3_2 import is_native_family as is_v3_family

        cfg = (config_from_dict(ckpt["config"]) if is_v3_family(ckpt["config"])
               else BrewerConfig.from_dict(ckpt["config"]))
        brewer = cls(cfg, name=name or cfg.name)  # type: ignore[arg-type]
        brewer.build()
        brewer.model.load_state_dict(ckpt["model_state_dict"])
        if ckpt.get("char_vocab"):
            brewer.char_vocab = list(ckpt["char_vocab"])
        print(f"[brewer] Loaded checkpoint from {ckpt_path}")
        return brewer

    # ------------------------------------------------------------------

    def __repr__(self) -> str:
        built = self._model is not None
        trained = BREWER_REGISTRY.get(self.name, {}).get("trained", False)
        return (
            f"Brewer(name={self.name!r}, "
            f"preset={self.config.name!r}, "
            f"built={built}, trained={trained})"
        )


# ---------------------------------------------------------------------------
# CLI helpers
# ---------------------------------------------------------------------------

_PRESET_MAP: dict[str, Callable[[], BrewerConfig]] = {
    "cpu-nano":  hypernix0x_v2_cpu_nano,
    "cpu-tiny":  hypernix0x_v2_cpu_tiny,
    "cpu-small": hypernix0x_v2_cpu_small,
    "33m":    hypernix0x_v2_33m,
    "micro":  hypernix0x_v2_micro,
    "small":  hypernix0x_v2_small,
    "medium": hypernix0x_v2_medium,
    "large":  hypernix0x_v2_large,
}


def _models_root() -> Path:
    return Path.cwd() / "brewer_models"


def _model_dir(args: argparse.Namespace) -> Path:
    """The folder a ``brew`` command acts on.

    ``--dir`` if given, else the folder registered in this process, else
    ``./brewer_models/<name>``. The registry alone was all there was, and
    it lives in one process: ``brew new`` then ``brew train`` in the next
    command found nothing, and ``brew export`` built a fresh, random model
    and exported that.
    """
    if getattr(args, "dir", None):
        return Path(args.dir)
    name = getattr(args, "name", None)
    if not name:
        print("[brewer] Name a model with --name or give its folder with --dir.", file=sys.stderr)
        sys.exit(2)
    registered = BREWER_REGISTRY.get(name, {}).get("save_dir")
    return Path(registered) if registered else _models_root() / name


def _open(args: argparse.Namespace) -> Brewer:
    folder = _model_dir(args)
    if not (folder / "config.json").is_file():
        print(f"[brewer] No model at {folder} (no config.json). "
              f"Create one with: brew new --preset small --name <name>", file=sys.stderr)
        sys.exit(1)
    return Brewer.from_dir(folder, name=getattr(args, "name", None))


def _new_v4(args: argparse.Namespace, *, moe: bool, v41: bool = False, v42: bool = False,
            v425: bool = False, v5: bool = False) -> None:
    """brew new -E v4 / v4-moe / v4.1 / v4.1-moe / v4.2 / v4.2-moe / v4.2.5 / v4.2.5-moe: the model, with its
    tokenizer beside it (hnx47847; hnx-mini for V4.2.5)."""
    from ..models import hnx0xv4, hnx0xv4_1, hnx0xv4_2, hnx0xv4_2_5, hnx0xv5

    module: Any = (hnx0xv5 if v5 else hnx0xv4_2_5 if v425 else hnx0xv4_2 if v42 else hnx0xv4_1 if v41
                   else hnx0xv4)
    if v5 and moe:
        print("[brewer] HyperNix0xV5 has no mixture-of-experts form yet.", file=sys.stderr)
        sys.exit(1)
    presets = module.MOE_PRESETS if moe else module.PRESETS
    label = ("HyperNix0xV5" if v5 else "HyperNix0xV4.2.5" if v425 else "HyperNix0xV4.2" if v42
             else "HyperNix0xV4.1" if v41 else "HyperNix0xV4") + ("-MoE" if moe else "")
    if args.preset.lower() not in presets:
        print(f"[brewer] Unknown {label} preset {args.preset!r}. Available: {', '.join(presets)}", file=sys.stderr)
        sys.exit(1)
    cfg = (module.preset_moe if moe else module.preset)(args.preset)
    if args.name:
        cfg.name = args.name
    save_dir = Path(args.save_dir) / cfg.name if args.save_dir else None
    brewer = Brewer(cfg, name=cfg.name, save_dir=save_dir)  # type: ignore[arg-type]
    brewer.save_dir.mkdir(parents=True, exist_ok=True)
    tokenizer_name = str(getattr(cfg, "tokenizer", "hnx47847"))
    try:
        from ..vocab import tokenizer_path, write_tokenizer_files

        if tokenizer_path(tokenizer_name).is_file():
            write_tokenizer_files(brewer.save_dir, tokenizer_name)
    except ImportError:          # transformers missing: the plain tokenizer.json still trains
        from ..vocab import tokenizer_path

        shutil.copy(tokenizer_path(tokenizer_name), brewer.save_dir / "tokenizer.json")
    brewer.build()
    brewer.save()
    e = cfg.estimates()
    print(f"[brewer] {label} (experimental) '{cfg.name}' created at {brewer.save_dir}")
    print(f"[brewer]   {e['layers']}; {e['params'] / 1e6:.1f} M params, {e['active_params'] / 1e6:.1f} M per token")
    print(f"[brewer]   n-gram memory: {e['ngram_tables']} tables x {e['ngram_rows_per_table']:,} rows "
          f"at layers {e['ngram_layers']}; tokenizer {tokenizer_name} ({cfg.vocab_size:,} tokens)")


def _cmd_new(args: argparse.Namespace) -> None:
    # --arch v3 | v3-2 | v3-3 (stable since 0.73.3.dev4) and -E (V4, V4.1, and
    # the V3 family as before) choose the same builders; --arch v2 is the default.
    arch = getattr(args, "arch", None)
    experimental = getattr(args, "experimental", None)
    if arch and arch != "v2":
        if experimental and experimental != arch:
            print(f"[brewer] --arch {arch} and -E {experimental} disagree; pass one.", file=sys.stderr)
            sys.exit(2)
        experimental = arch
    if experimental:
        if experimental in ("v5", "5"):
            return _new_v4(args, moe=False, v5=True)
        if experimental in ("v4.2.5", "v425", "4.2.5", "v4.2.5-moe", "v425-moe", "4.2.5-moe"):
            return _new_v4(args, moe="moe" in experimental, v425=True)
        if experimental in ("v4.2", "v42", "4.2", "v4.2-moe", "v42-moe", "4.2-moe"):
            return _new_v4(args, moe="moe" in experimental, v42=True)
        if experimental in ("v4.1", "v41", "4.1", "v4.1-moe", "v41-moe", "4.1-moe"):
            return _new_v4(args, moe="moe" in experimental, v41=True)
        if experimental in ("v4", "4", "v4-moe", "v4moe", "4-moe"):
            return _new_v4(args, moe="moe" in experimental)
        if experimental in ("v3-3", "v33", "3-3", "3"):
            from ..models.hnx0xv3_3 import PRESETS, preset
            label = "HyperNix0xV3-3"
        elif experimental in ("v3-2", "v32", "3-2", "2"):
            from ..models.hnx0xv3_2 import PRESETS, preset  # type: ignore[assignment]
            label = "HyperNix0xV3-2"
        else:
            from ..models.hnx0xv3 import PRESETS, preset  # type: ignore[assignment]
            label = "HyperNix0xV3"

        if args.preset.lower() not in PRESETS:
            print(f"[brewer] Unknown {label} preset {args.preset!r}. Available: {', '.join(PRESETS)}",
                  file=sys.stderr)
            sys.exit(1)
        v3 = preset(args.preset)
        if args.name:
            v3.name = args.name
        save_dir = Path(args.save_dir) / v3.name if args.save_dir else None
        brewer = Brewer(v3, name=v3.name, save_dir=save_dir)  # type: ignore[arg-type]
        brewer.build()
        brewer.save_config()
        e = v3.estimates()
        print(f"[brewer] {label} '{v3.name}' created at {brewer.save_dir}")
        if label in ("HyperNix0xV3-2", "HyperNix0xV3-3"):
            v32: Any = v3
            print(f"[brewer]   {v32.unique_blocks} blocks at depth {v32.effective_depth()}: "
                  f"prelude {v32.n_prelude}, core {v32.n_core} x {v32.n_loops} passes, "
                  f"coda {v32.n_coda}{', tool layer' if v32.tool_layer else ''}")
        if label == "HyperNix0xV3-3":
            v33: Any = v3
            print(f"[brewer]   compact KV cache: {v33.kv_bits:g}-bit TurboQuant "
                  f"({v33.kv_key_quant} keys), newest {v33.kv_recent} tokens exact")
        print(f"[brewer]   window {v3.window}, chunk {v3.chunk}, {v3.n_slots} state slots; "
              f"cache {e['cache_saving']}x smaller than full attention at {v3.max_seq_len:,} tokens; "
              f"~{e['inference_vram_bytes'] / 2**30:.1f} GiB to run")
        return
    preset_fn = _PRESET_MAP.get(args.preset.lower())
    if preset_fn is None and args.preset.lower() == "xl":
        print("[brewer] The xl preset is HyperNix0xV3 only: brew new --preset xl -E", file=sys.stderr)
        sys.exit(1)
    if preset_fn is None:
        print(
            f"[brewer] Unknown preset {args.preset!r}. "
            f"Available: {', '.join(_PRESET_MAP)}",
            file=sys.stderr,
        )
        sys.exit(1)
    cfg = preset_fn()
    if args.name:
        cfg.name = args.name
    save_dir = Path(args.save_dir) / cfg.name if args.save_dir else None
    brewer = Brewer(cfg, name=cfg.name, save_dir=save_dir)
    brewer.build()
    brewer.save_config()
    print(f"[brewer] Model '{cfg.name}' created at {brewer.save_dir}")


def _cmd_list(_args: argparse.Namespace) -> None:
    rows: dict[str, tuple[Path, dict]] = {}
    root = _models_root()
    if root.is_dir():
        for cfg_path in sorted(root.glob("*/config.json")):
            try:
                rows[cfg_path.parent.name] = (cfg_path.parent, json.loads(cfg_path.read_text(encoding="utf-8")))
            except (OSError, ValueError):
                continue
    for name, info in BREWER_REGISTRY.items():
        rows.setdefault(name, (Path(info.get("save_dir", "")), info.get("config", {})))
    if not rows:
        print(f"[brewer] No models in {root}. Create one with: brew new --preset small --name <name>")
        return
    print(f"[brewer] Models ({len(rows)}):")
    for name, (folder, cfg_info) in rows.items():
        trained = (folder / "model.safetensors").is_file()
        ggufs = sorted(p.name for p in folder.glob("*.gguf")) if folder.is_dir() else []
        print(
            f"  • {name!r:30s}  "
            f"{cfg_info.get('arch', 'hypernix0x-v2')}  "
            f"layers={cfg_info.get('n_layers', '?')}  "
            f"d_model={cfg_info.get('d_model', '?')}  "
            f"trained={trained}"
            + (f"  gguf={', '.join(ggufs)}" if ggufs else "")
        )


def _cmd_train(args: argparse.Namespace) -> None:
    brewer = _open(args)
    try:
        brewer.train(
            data_path=args.data,
            steps=int(args.steps),
            lr=None if args.lr is None else float(args.lr),
            batch_size=int(args.batch_size),
            device=args.device,
        )
    except ValueError as exc:
        print(f"[brewer] {exc}", file=sys.stderr)
        sys.exit(1)
    # Saved every time: training that ends without writing its weights is
    # training that has to be done again.
    brewer.save()


def _cmd_export(args: argparse.Namespace) -> None:
    brewer = _open(args)
    if not (brewer.save_dir / "model.safetensors").is_file():
        print(f"[brewer] {brewer.save_dir} has no trained weights; exporting would "
              f"write a random model. Train it first: brew train --name {brewer.name} "
              f"--data <text file>", file=sys.stderr)
        sys.exit(1)
    out = brewer.export(out_path=args.out, fmt=args.format, outtype=args.outtype,
                        tokenizer=args.tokenizer, context=_context(args.context),
                        arch=args.arch)
    print(f"[brewer] Exported → {out}")


def _context(value: str) -> str | int:
    return int(value) if str(value).isdigit() else value


def _cmd_gguf(args: argparse.Namespace) -> None:
    """Any Brewer model -- a folder such as HyperNix.3-mini, or a ``.pt`` -- to GGUF."""
    from ..models.brewer_gguf import GGUFExportError, export_gguf

    try:
        report = export_gguf(args.source, args.out, tokenizer=args.tokenizer,
                             outtype=args.outtype, context=_context(args.context),
                             pad_ffn_to=int(args.pad_ffn), arch=args.arch)
    except (GGUFExportError, FileNotFoundError) as exc:
        print(f"[brewer] {exc}", file=sys.stderr)
        sys.exit(1)
    print(f"[brewer] {report.summary()}")
    for note in report.notes:
        print(f"[brewer]   note: {note}")
    print(f"[brewer] Run it: llama-cli -m {report.path}   (or put it in ~/.hypernix/models)")


def _add_gguf_options(p: argparse.ArgumentParser) -> None:
    p.add_argument("--outtype", default="f16", choices=["f32", "f16", "bf16", "q8_0"],
                   help="GGUF tensor type (norms are always f32).")
    p.add_argument("--tokenizer", default=None,
                   help="tokenizer.json (or its folder) to embed; default: the model's own.")
    p.add_argument("--context", default="auto",
                   help="auto (capped at the sliding window, exact) | full | a token count.")
    p.add_argument("--arch", default="llama", choices=["llama", "hnx0xv2"],
                   help="llama (stock llama.cpp, LM Studio) | hnx0xv2 (the HyperNix llama.cpp "
                        "fork: the window per layer, exact at the full trained context). "
                        "V3 and V3-2 always write their own.")


def cli_main(argv: list[str] | None = None) -> None:
    """Entry point for the ``brew`` sub-command family.

    Can be wired into the main HyperNix CLI or invoked standalone::

        python -m hypernix.brewer brew new --preset small --name my-model
    """
    parser = argparse.ArgumentParser(
        prog="brew",
        description="HyperNix Brewer — build and train custom models from scratch.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # ---- brew new ---------------------------------------------------------
    p_new = sub.add_parser("new", help="Scaffold a new model from a preset.")
    p_new.add_argument(
        "--preset", required=True,
        choices=sorted({*_PRESET_MAP, "xl", "gtx1080", "mini-3m", "mini-8m", "mini-14m"}),
        help="Size preset: cpu-nano | cpu-tiny | cpu-small | 33m | micro | small | medium | large "
             "(xl: V3 only, with --arch v3; mini-3m | mini-8m | mini-14m | gtx1080: -E v4.2.5 or -E v5, "
             "all under 15M parameters on the hnx-mini tokenizer)",
    )
    p_new.add_argument("--name", default=None, help="Model name (overrides preset name).")
    p_new.add_argument("--arch", default=None, choices=["v2", "v3", "v3-2", "v3-3"],
                       help="Architecture: v2 (hyperNix0x-v2, the default), v3 (HyperNix0xV3: Tidepool "
                            "attention + Keel state), v3-2 (looped blocks, layer skipping, a tool-calling "
                            "layer) or v3-3 (V3-2 with a compact TurboQuant KV cache). The V3 family is "
                            "stable since 0.73.3.dev4. Presets: cpu-nano, cpu-tiny, cpu-small, 33m, micro, "
                            "small, medium, large, xl; v3-2/v3-3 also gtx1080.")
    p_new.add_argument("-E", "--experimental", nargs="?", const="v3", default=None,
                       choices=["v3", "v3-2", "v32", "v3-3", "v33", "v4", "v4-moe", "v4.1", "v4.1-moe",
                                "v4.2", "v4.2-moe", "v4.2.5", "v4.2.5-moe", "v5"],
                       help="An experimental architecture: v4, v4-moe, v4.1, v4.1-moe, v4.2, v4.2-moe, v4.2.5 "
                            "(tiny models on hnx-mini), v4.2.5-moe, v5 (V4.2.5 with Retcon layers). (`-E`, `-E v3-2` "
                            "and `-E v3-3` still build the V3 family, now the same as --arch.)")
    p_new.add_argument("--save-dir", default=None, help="Root directory to save model files.")

    # ---- brew list --------------------------------------------------------
    sub.add_parser("list", help="List the models in ./brewer_models.")

    # ---- brew train -------------------------------------------------------
    p_train = sub.add_parser("train", help="Train a model and save it to its folder.")
    p_train.add_argument("--name", default=None, help="Model name (./brewer_models/<name>).")
    p_train.add_argument("--dir", default=None, help="The model's folder, instead of --name.")
    p_train.add_argument("--data", required=True, help="Path to training text file.")
    p_train.add_argument("--steps", default=1000, type=int, help="Training steps.")
    p_train.add_argument("--lr", default=None, type=float,
                         help="Peak learning rate (default: V4.2.5/V5 use their recipe, 3e-3 under 15M "
                              "parameters; other architectures 3e-4).")
    p_train.add_argument("--batch-size", default=4, type=int, help="Batch size.")
    p_train.add_argument("--device", default="auto", help="Device: auto | cpu | cuda | mps.")

    # ---- brew export ------------------------------------------------------
    p_export = sub.add_parser("export", help="Export a trained model.")
    p_export.add_argument("--name", default=None, help="Model name (./brewer_models/<name>).")
    p_export.add_argument("--dir", default=None, help="The model's folder, instead of --name.")
    p_export.add_argument(
        "--format", default="gguf", choices=["gguf", "pt", "hnxg"],
        help="gguf (runs in llama.cpp) | pt | hnxg (the old non-GGUF binary).",
    )
    p_export.add_argument("--out", default=None, help="Output file path.")
    _add_gguf_options(p_export)

    # ---- brew gguf --------------------------------------------------------
    p_gguf = sub.add_parser(
        "gguf", help="Convert any Brewer model folder or .pt checkpoint to a GGUF llama.cpp runs.")
    p_gguf.add_argument("source", help="Model folder (config.json + weights) or .pt checkpoint.")
    p_gguf.add_argument("-o", "--out", default=None,
                        help="Output file (default: <folder>/<name>.<outtype>.gguf).")
    p_gguf.add_argument("--pad-ffn", default=256, type=int,
                        help="Zero-pad the FFN to a multiple of this, so every tensor can be "
                             "k-quantised (exact; 0 turns it off).")
    _add_gguf_options(p_gguf)

    ns = parser.parse_args(argv)

    dispatch = {
        "new":    _cmd_new,
        "list":   _cmd_list,
        "train":  _cmd_train,
        "export": _cmd_export,
        "gguf":   _cmd_gguf,
    }
    dispatch[ns.command](ns)


# ---------------------------------------------------------------------------
# Module-level __all__
# ---------------------------------------------------------------------------

__all__ = [
    # Config
    "BrewerConfig",
    # Model components
    "BrewerRMSNorm",
    "BrewerEmbedding",
    "BrewerAttention",
    "BrewerFFN",
    "BrewerBlock",
    "BrewerModel",
    # High-level API
    "Brewer",
    # Preset factories
    "hypernix0x_v2_33m",
    "hypernix0x_v2_micro",
    "hypernix0x_v2_small",
    "hypernix0x_v2_medium",
    "hypernix0x_v2_large",
    "custom_arch",
    # Training
    "train_model",
    # Registry
    "BREWER_REGISTRY",
    # CLI
    "cli_main",
]


if __name__ == "__main__":
    cli_main()
