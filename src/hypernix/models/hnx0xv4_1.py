"""hypernix.models.hnx0xv4_1 — HyperNix0xV4.1: V4 with memory, looping and both attention types.

New in 0.73.3.dev1, experimental. Built with ``hnx brew new --preset NAME -E v4.1``
(``-E v4.1-moe`` for the mixture of experts). It keeps everything
:mod:`hypernix.models.hnx0xv4` has — Gated DeltaNet-2 as the main token
mixer, attention every ``attn_every``-th layer, the Engram n-gram memory,
SwiGLU or experts, the hnx47847 tokenizer — and brings back three things
from the V3 family:

**Both attention types.** V4's attention layers were all sliding-window
attention (SWA). In V4.1 the attention layers take their type from
``attn_types``, in turn (``["swa", "tidepool"]`` by default: SWA, then
Tidepool, then SWA, ...):

* ``swa``: V4's grouped-query attention over the last ``window`` tokens.
* ``tidepool``: V3's Tidepool attention (:mod:`hypernix.models.hnx0xv3`):
  the same local window plus one salience-pooled summary for every earlier
  chunk of ``tide_chunk`` tokens, in one softmax, so distant text stays
  reachable.

**Memory, and the TurboQuant cache.** Every Tidepool layer also gets V3's
Keel state back: ``n_slots`` memory slots that every token reads and that a
gated write updates once per chunk, added through a gate that starts at 0.1.
Decoding keeps the attention windows and Tidepool's chunk summaries in the
TurboQuant cache of :mod:`hypernix.models.turbokv` (as V3-3 does): the
newest ``kv_recent`` keys and values exactly, older ones at ``kv_bits``.
``kv_bits=0`` keeps the cache lossless. With ``kv_qat`` a training step sees
quantized keys and values, so the model learns to read them.

**Looping back.** As in V3-2, the layers are a prelude, a core and a coda;
the core runs ``n_loops`` times with shared weights. Each pass adds the
prelude's output back (``RMSNorm(e)`` scaled per channel, starting at 0.1)
and an embedding of the pass number. ``model(ids, loops=n)`` runs 1 to
``max_loops`` passes. Every pass keeps its own cache, because a shared
layer sees different inputs on each pass.

Nothing here claims V4.1 beats V4: it is an architecture to train and
measure. ``forward(input_ids)`` returns logits; ``new_cache()`` and
``forward(ids, cache=)`` decode a token (or a prompt) at a time.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from .hnx0xv3 import KeelState
from .hnx0xv3_3 import CompactTidepool, KeelCache, TidepoolCache, keel_step
from .hnx0xv4 import (
    MOE_PRESETS as V4_MOE_PRESETS,
)
from .hnx0xv4 import (
    PRESETS as V4_PRESETS,
)
from .hnx0xv4 import (
    Engram,
    GatedDeltaNet2,
    HyperNix0xV4Config,
    HyperNix0xV4Model,
    MoE,
    RMSNorm,
    SlidingWindowAttention,
    SwiGLU,
    _rope,
)
from .turbokv import KVQuantizer

__all__ = ["ARCH", "ARCH_MOE", "V41_FAMILY", "ATTN_TYPES", "HyperNix0xV41Config", "HyperNix0xV41MoEConfig",
           "HyperNix0xV41Model", "V41Cache", "PRESETS", "MOE_PRESETS", "preset", "preset_moe",
           "is_v41_config", "config_from_dict"]

ARCH = "hypernix0x-v4.1"
ARCH_MOE = "hypernix0x-v4.1-moe"
V41_FAMILY = (ARCH, ARCH_MOE)
ATTN_TYPES = ("swa", "tidepool")


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

@dataclass
class HyperNix0xV41Config(HyperNix0xV4Config):
    # The two attention types, in turn over the attention layers
    attn_types: list[str] = field(default_factory=lambda: ["swa", "tidepool"])
    tide_chunk: int = 64              # Tidepool's summary chunk (and Keel's write interval)
    max_summaries: int = 0            # 0: keep every summary
    # Keel memory on the Tidepool layers
    n_slots: int = 16
    slot_dim: int = 0                 # 0: d_model // 2
    # Looping: prelude, a core run n_loops times, coda
    n_prelude: int = -1               # -1: n_layers // 4
    n_coda: int = -1                  # -1: n_layers // 4
    n_loops: int = 2
    max_loops: int = 0                # 0: 2 * n_loops
    # The TurboQuant cache
    kv_bits: float = 3.0              # 0: lossless
    kv_key_quant: str = "mse"         # "mse" or "prod"
    kv_recent: int = 32
    kv_qat: float = 0.25
    kv_seed: int = 0
    name: str = "hypernix0x-v4.1-custom"
    arch: str = field(default=ARCH)

    def __post_init__(self) -> None:
        super().__post_init__()
        self.arch = ARCH_MOE if self.n_experts else ARCH
        self.attn_types = [str(t).lower() for t in self.attn_types]
        if not self.attn_types or any(t not in ATTN_TYPES for t in self.attn_types):
            raise ValueError(f"attn_types is a non-empty list of {', '.join(ATTN_TYPES)}")
        if not self.slot_dim:
            self.slot_dim = self.d_model // 2
        if self.n_prelude < 0:
            self.n_prelude = self.n_layers // 4
        if self.n_coda < 0:
            self.n_coda = self.n_layers // 4
        if self.n_prelude + self.n_coda >= self.n_layers:
            raise ValueError("n_prelude + n_coda must leave at least one core layer")
        if self.n_loops < 1:
            raise ValueError("n_loops must be at least 1")
        if self.max_loops == 0:
            self.max_loops = 2 * self.n_loops
        if self.max_loops < self.n_loops:
            raise ValueError("max_loops must be at least n_loops")
        if self.tide_chunk < 1 or self.n_slots < 1:
            raise ValueError("tide_chunk and n_slots must be at least 1")
        if self.kv_bits and not 1 <= self.kv_bits <= 8:
            raise ValueError("kv_bits is 0 (lossless) or between 1 and 8")
        if self.kv_key_quant not in ("prod", "mse"):
            raise ValueError("kv_key_quant is 'prod' or 'mse'")
        if self.kv_recent < 0 or not 0 <= self.kv_qat <= 1:
            raise ValueError("kv_recent must be at least 0 and kv_qat a probability")

    # -- layout ------------------------------------------------------------------

    def layer_kinds(self) -> list[str]:
        """``"gdn"``, ``"swa"`` or ``"tidepool"`` for each layer, bottom up."""
        out, j = [], 0
        for kind in super().layer_kinds():
            if kind == "attn":
                kind = self.attn_types[j % len(self.attn_types)]
                j += 1
            out.append(kind)
        return out

    @property
    def n_core(self) -> int:
        return self.n_layers - self.n_prelude - self.n_coda

    def effective_depth(self, loops: int | None = None) -> int:
        return self.n_prelude + self.n_core * (loops or self.n_loops) + self.n_coda

    def quantizers(self) -> tuple[KVQuantizer | None, KVQuantizer | None]:
        if not self.kv_bits:
            return None, None
        return (KVQuantizer(self.attn_head_dim, self.kv_bits, self.kv_key_quant, self.kv_seed),
                KVQuantizer(self.attn_head_dim, self.kv_bits, "mse", self.kv_seed + 1))

    def v3_view(self) -> _V3View:
        """The settings V3's Tidepool and Keel read, in their names."""
        return _V3View(self)

    # -- sizes ---------------------------------------------------------------------

    def backbone_params(self) -> int:
        with torch.device("meta"):
            model = HyperNix0xV41Model(replace(self, ngram_orders=[]))
        skip = {id(model.embed.weight), id(model.lm_head.weight)}
        return sum(p.numel() for p in model.parameters() if id(p) not in skip)

    def approx_params(self) -> int:
        with torch.device("meta"):
            model = HyperNix0xV41Model(self)
        return model.num_params()

    def estimates(self) -> dict[str, Any]:
        out = super().estimates()
        kinds = self.layer_kinds()
        out["layers"] = (f"{kinds.count('gdn')} GDN-2 + {kinds.count('swa')} SWA + "
                         f"{kinds.count('tidepool')} Tidepool/Keel; {self.n_prelude} + "
                         f"{self.n_core}x{self.n_loops} + {self.n_coda} = depth {self.effective_depth()}")
        out["kv_bits"] = self.kv_bits
        return out

    # -- io ----------------------------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> HyperNix0xV41Config:
        target: type[HyperNix0xV41Config] = cls
        if cls is HyperNix0xV41Config and (str(data.get("arch", "")).lower() == ARCH_MOE or data.get("n_experts")):
            target = HyperNix0xV41MoEConfig
        return target(**{k: v for k, v in data.items() if k in target.__dataclass_fields__})

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> HyperNix0xV41Config:
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


@dataclass
class HyperNix0xV41MoEConfig(HyperNix0xV41Config):
    n_experts: int = 8
    name: str = "hypernix0x-v4.1-moe-custom"


class _V3View:
    """A V4.1 config, as the V3 family's Tidepool and Keel read it: their
    ``n_heads``/``head_dim`` are V4's attention heads, their ``chunk`` is
    ``tide_chunk``."""

    def __init__(self, cfg: HyperNix0xV41Config) -> None:
        self._cfg = cfg
        self.d_model = cfg.d_model
        self.n_heads = cfg.attn_heads
        self.n_kv_heads = cfg.n_kv_heads
        self.head_dim = cfg.attn_head_dim
        self.window = cfg.window
        self.chunk = cfg.tide_chunk
        self.max_summaries = cfg.max_summaries
        self.rope_theta = cfg.rope_theta
        self.dropout = cfg.dropout
        self.n_slots = cfg.n_slots
        self.slot_dim = cfg.slot_dim
        self.norm_eps = cfg.norm_eps
        self.kv_recent = cfg.kv_recent

    def quantizers(self) -> tuple[KVQuantizer | None, KVQuantizer | None]:
        return self._cfg.quantizers()


def is_v41_config(data: Any) -> bool:
    arch = data.get("arch") if isinstance(data, dict) else getattr(data, "arch", "")
    return str(arch or "").lower() in V41_FAMILY


def config_from_dict(data: dict[str, Any]) -> HyperNix0xV41Config:
    return HyperNix0xV41Config.from_dict(data)


# ---------------------------------------------------------------------------
# Sliding-window attention through the TurboQuant cache
# ---------------------------------------------------------------------------

class TurboSWA(SlidingWindowAttention):
    """V4's sliding-window attention whose window is kept in a TurboQuant
    :class:`~hypernix.models.hnx0xv3_3.TidepoolCache` (only its window part)."""

    def __init__(self, cfg: HyperNix0xV41Config) -> None:
        super().__init__(cfg)
        self.fake_quant = False
        self._quantizers: tuple[KVQuantizer | None, KVQuantizer | None] | None = None

    def quantizers(self) -> tuple[KVQuantizer | None, KVQuantizer | None]:
        if self._quantizers is None:
            self._quantizers = self.cfg.quantizers()  # type: ignore[attr-defined]
        return self._quantizers

    def forward(self, x: torch.Tensor, positions: torch.Tensor,  # type: ignore[override]
                cache: TidepoolCache | None = None) -> torch.Tensor:
        cfg: Any = self.cfg
        kq, vq = self.quantizers()
        fake = bool(self.training and self.fake_quant and kq is not None and vq is not None)
        if cache is None and not fake:
            return super().forward(x, positions, None)
        B, T, _ = x.shape
        Hq, Hk, hd = cfg.attn_heads, cfg.n_kv_heads, cfg.attn_head_dim
        q = _rope(self.q_proj(x).view(B, T, Hq, hd).transpose(1, 2), positions, cfg.rope_theta)
        k = _rope(self.k_proj(x).view(B, T, Hk, hd).transpose(1, 2), positions, cfg.rope_theta)
        v = self.v_proj(x).view(B, T, Hk, hd).transpose(1, 2)
        K, V = (kq.fake(k), vq.fake(v)) if fake and kq and vq else (k, v)
        kpos = positions
        if cache is not None and cache.window_len():
            kp, vp = cache.window()
            assert kp is not None and vp is not None
            start = int(positions[0])
            K, V = torch.cat([kp.to(K.dtype), K], 2), torch.cat([vp.to(V.dtype), V], 2)
            kpos = torch.cat([torch.arange(start - kp.shape[2], start, device=x.device), positions])
        rep = Hq // Hk
        mask = (kpos[None, :] <= positions[:, None]) & (kpos[None, :] > positions[:, None] - cfg.window)
        y = F.scaled_dot_product_attention(q, K.repeat_interleave(rep, dim=1), V.repeat_interleave(rep, dim=1),
                                           attn_mask=mask)
        if cache is not None:
            cache.push_window(k, v, keep=max(0, cfg.window - 1), recent=cfg.kv_recent)
            cache.end = int(positions[-1]) + 1
        return self.o_proj(y.transpose(1, 2).reshape(B, T, Hq * hd))


# ---------------------------------------------------------------------------
# The block and the model
# ---------------------------------------------------------------------------

class HyperNix0xV41Block(nn.Module):
    """[Engram] → mixer (GDN-2, SWA or Tidepool) → [Keel memory] → SwiGLU / experts."""

    def __init__(self, cfg: HyperNix0xV41Config, kind: str, engram: Engram | None) -> None:
        super().__init__()
        self.kind = kind
        self.engram = engram
        view: Any = cfg.v3_view()
        self.mix_norm = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.mixer: nn.Module
        if kind == "gdn":
            self.mixer = GatedDeltaNet2(cfg)
        elif kind == "swa":
            self.mixer = TurboSWA(cfg)
        else:
            self.mixer = CompactTidepool(view)
        self.keel: KeelState | None = None
        if kind == "tidepool":
            self.mem_norm = RMSNorm(cfg.d_model, cfg.norm_eps)
            self.keel = KeelState(view)
            self.mem_gate = nn.Parameter(torch.full((cfg.d_model,), 0.1))
        self.ffn_norm = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.ffn: nn.Module = MoE(cfg) if cfg.n_experts else SwiGLU(cfg.d_model, cfg.d_ff)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor, tokens: torch.Tensor, positions: torch.Tensor, pad: int,
                cache: dict[str, Any] | None = None) -> torch.Tensor:
        if self.engram is not None:
            x = x + self.engram(x, tokens, None if cache is None else cache.setdefault("engram", {}), pad)
        h = self.mix_norm(x)
        if self.kind == "gdn":
            y = self.mixer(h, None if cache is None else cache.setdefault("mixer", {}))
        else:
            y = self.mixer(h, positions, None if cache is None else cache["kv"])
        x = x + self.drop(y)
        if self.keel is not None:
            m = self.mem_norm(x)
            mem = self.keel(m)[0] if cache is None else keel_step(self.keel, m, cache["keel"])
            x = x + self.mem_gate * self.drop(mem)
        return x + self.drop(self.ffn(self.ffn_norm(x)))


class V41Cache:
    """Everything a V4.1 model needs to continue a batch of sequences: per
    layer and per pass of the core, the DeltaNet-2 state, the TurboQuant
    attention window and Tidepool summaries, the Keel slots, and the n-gram
    history. ``seen`` counts the tokens read; ``loops`` is fixed at creation."""

    def __init__(self, cfg: HyperNix0xV41Config, kinds: list[str], loops: int) -> None:
        self.cfg = cfg
        self.kinds = kinds
        self.loops = loops
        self.seen = 0
        self.kq, self.vq = cfg.quantizers()
        self.layers: dict[str, dict[str, Any]] = {}

    def layer(self, name: str, index: int) -> dict[str, Any]:
        lc = self.layers.get(name)
        if lc is None:
            lc = {}
            if self.kinds[index] != "gdn":
                lc["kv"] = TidepoolCache(self.kq, self.vq)
            if self.kinds[index] == "tidepool":
                lc["keel"] = KeelCache()
            self.layers[name] = lc
        return lc

    def nbytes(self) -> int:
        def size(obj: Any) -> int:
            if isinstance(obj, torch.Tensor):
                return obj.numel() * obj.element_size()
            if isinstance(obj, (TidepoolCache, KeelCache)):
                return obj.nbytes()
            if isinstance(obj, dict):
                return sum(size(v) for v in obj.values())
            return 0
        return sum(size(lc) for lc in self.layers.values())

    def stats(self) -> dict[str, Any]:
        """Attention cache bytes held, against an fp16 KV cache of every token at every attention layer pass."""
        cfg = self.cfg
        attn = sum(1 for name in self.layers if self.kinds[int(name.split(".")[0])] != "gdn")
        full = attn * self.seen * 2 * cfg.n_kv_heads * cfg.attn_head_dim * 2
        held = sum(lc["kv"].nbytes() for lc in self.layers.values() if "kv" in lc)
        return {"tokens": self.seen, "layers": len(self.layers), "bytes": held, "full_kv_bytes": full,
                "compression": round(full / held, 2) if held else 0.0, "kv_bits": cfg.kv_bits,
                "loops": self.loops}


class HyperNix0xV41Model(nn.Module):
    """``forward(input_ids)`` returns logits ``(B, T, V)``, like V4 and the V3 family."""

    compress: torch.Tensor
    #: The block each layer is built from (V4.2 builds its own).
    Block: Any = HyperNix0xV41Block

    def __init__(self, cfg: HyperNix0xV41Config) -> None:
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model
        self.kinds = cfg.layer_kinds()
        self.embed = nn.Embedding(cfg.vocab_size, d)
        rows = cfg.engram_rows()
        taken: set[int] = set()
        engram_at = set(cfg.engram_layers())
        self.blocks = nn.ModuleList(
            self._block(cfg, i, kind, Engram(cfg, i, rows, taken) if i in engram_at else None)
            for i, kind in enumerate(self.kinds))
        self.inject_norm = RMSNorm(d, cfg.norm_eps)
        self.inject_scale = nn.Parameter(torch.full((d,), 0.1))
        self.loop_embed = nn.Embedding(cfg.max_loops, d)
        self.norm_out = RMSNorm(d, cfg.norm_eps)
        self.lm_head = nn.Linear(d, cfg.vocab_size, bias=False)
        self.register_buffer("compress", torch.arange(cfg.vocab_size, dtype=torch.long), persistent=True)
        self.pad_id = 0
        self.last_run: dict[str, Any] = {}
        self.last_cache: dict[str, Any] = {}
        self._init_weights()
        self.tie_weights()

    # -- setup ---------------------------------------------------------------

    def _block(self, cfg: HyperNix0xV41Config, index: int, kind: str, engram: Engram | None) -> nn.Module:
        return self.Block(cfg, kind, engram)

    def _init_weights(self) -> None:
        std = 0.02
        scale = (2 * self.cfg.effective_depth()) ** -0.5
        for module in self.modules():
            if isinstance(module, (nn.Linear, nn.Embedding)):
                nn.init.normal_(module.weight, 0.0, std)
        nn.init.zeros_(self.loop_embed.weight)
        for block in self.blocks:
            b: Any = block
            nn.init.normal_(b.mixer.o_proj.weight, 0.0, std * scale)
            ffns = [*b.ffn.experts, *b.ffn.shared] if isinstance(b.ffn, MoE) else [b.ffn]
            for ffn in ffns:
                nn.init.normal_(ffn.down_proj.weight, 0.0, std * scale)
            if b.engram is not None:
                nn.init.zeros_(b.engram.conv.conv.weight)
            if b.keel is not None:
                nn.init.normal_(b.keel.read_o.weight, 0.0, std * scale)
                nn.init.zeros_(b.keel.persist.bias)
                nn.init.constant_(b.keel.gate.bias, 2.0)

    def tie_weights(self) -> None:
        if self.cfg.tie_embeddings:
            self.lm_head.weight = self.embed.weight

    # V4's, unchanged: the n-gram compression, optimizer groups, parameter count.
    set_compression = HyperNix0xV4Model.set_compression
    param_groups = HyperNix0xV4Model.param_groups
    num_params = HyperNix0xV4Model.num_params

    @property
    def aux_loss(self) -> torch.Tensor:
        losses = [b.ffn.aux_loss for b in self.blocks if isinstance(b.ffn, MoE)]  # type: ignore[union-attr]
        return self.cfg.router_aux_weight * torch.stack(losses).mean() if losses else torch.tensor(0.0)

    # -- forward ---------------------------------------------------------------

    def new_cache(self, loops: int | None = None) -> V41Cache:
        loops = loops or self.cfg.n_loops
        if not 1 <= loops <= self.cfg.max_loops:
            raise ValueError(f"loops must be between 1 and {self.cfg.max_loops}")
        return V41Cache(self.cfg, self.kinds, loops)

    def forward(self, input_ids: torch.Tensor, attn_mask: torch.Tensor | None = None,
                loops: int | None = None, cache: V41Cache | None = None,
                inputs_embeds: torch.Tensor | None = None) -> torch.Tensor:
        """*inputs_embeds* replaces the token embeddings, as in V4's ``forward``."""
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
            h = h + e + self.loop_embed.weight[p]
            for i in range(P, P + K):
                h = run(i, h, f"{i}.{p}")
        for i in range(P + K, cfg.n_layers):
            h = run(i, h, str(i))
        if cache is not None:
            cache.seen = start + T
        self.last_run = {"loops": loops}
        return self.lm_head(self.norm_out(h))

    @torch.no_grad()
    def generate(self, input_ids: torch.Tensor, max_new_tokens: int = 64, temperature: float = 0.0,
                 loops: int | None = None, use_cache: bool = True) -> torch.Tensor:
        """Greedy or sampled continuation, decoding one token at a time from the cache."""
        was_training = self.training
        self.eval()
        ids = input_ids
        cache = self.new_cache(loops) if use_cache else None
        logits = (self(ids, cache=cache) if cache is not None else self(ids, loops=loops))[:, -1]
        for step in range(max_new_tokens):
            nxt = (logits.argmax(-1, keepdim=True) if temperature <= 0
                   else torch.multinomial(torch.softmax(logits / temperature, -1), 1))
            ids = torch.cat([ids, nxt], dim=1)
            if step + 1 < max_new_tokens:
                logits = (self(nxt, cache=cache) if cache is not None else self(ids, loops=loops))[:, -1]
        if cache is not None:
            self.last_cache = cache.stats()
        self.train(was_training)
        return ids


# ---------------------------------------------------------------------------
# Presets: V4's sizes, with Tidepool's chunk and Keel's slots by size
# ---------------------------------------------------------------------------

def _v41(base: dict[str, Any]) -> dict[str, Any]:
    out = dict(base)
    small = out["d_model"] <= 256
    out.update(tide_chunk=32 if small else 64, n_slots=8 if small else 16)
    return out


PRESETS: dict[str, dict[str, Any]] = {name: _v41(values) for name, values in V4_PRESETS.items()}
MOE_PRESETS: dict[str, dict[str, Any]] = {name: _v41(values) for name, values in V4_MOE_PRESETS.items()}


def preset(name: str) -> HyperNix0xV41Config:
    key = name.lower().removeprefix("hypernix0x-v4.1-")
    if key not in PRESETS:
        raise ValueError(f"Unknown V4.1 preset {name!r}. Choose: {', '.join(PRESETS)}")
    return HyperNix0xV41Config(name=f"hypernix0x-v4.1-{key}", **PRESETS[key])


def preset_moe(name: str) -> HyperNix0xV41MoEConfig:
    key = name.lower().removeprefix("hypernix0x-v4.1-moe-")
    if key not in MOE_PRESETS:
        raise ValueError(f"Unknown V4.1-MoE preset {name!r}. Choose: {', '.join(MOE_PRESETS)}")
    return HyperNix0xV41MoEConfig(name=f"hypernix0x-v4.1-moe-{key}", **MOE_PRESETS[key])
