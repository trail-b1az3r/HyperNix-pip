"""hypernix.models.hnx0xv3_3 — HyperNix0xV3-3 (0.73.2; stable since 0.73.3.dev3).

HyperNix0xV3-2 (:mod:`hypernix.models.hnx0xv3_2`: looped blocks, layer
skipping, the tool layer) with a **compact KV cache**, so it decodes one
token at a time instead of recomputing the whole sequence for each new one,
and keeps that cache several times smaller than fp16.
``hnx brew new --preset small --arch v3-3`` builds one. The weights are
V3-2's, name for name: a V3-2 checkpoint loads into V3-3 and back.

What the cache keeps
--------------------
For every block *and every pass of the looped core* (a shared block's
keys differ from pass to pass):

* **Tidepool's window**: the last ``window − 1`` keys (RoPE-rotated) and
  values. The newest ``kv_recent`` are kept exactly (SKVQ's full-precision
  recent window); older ones are stored with TurboQuant
  (:mod:`hypernix.models.turbokv`): a fixed random rotation, then each
  coordinate rounded to a Lloyd-Max codebook for the rotated coordinates'
  known law, and one fp16 norm per vector (``TurboQuant_mse``). Keys can
  instead use ``TurboQuant_prod`` (``kv_key_quant="prod"``: one bit of the
  budget goes to a QJL sign sketch of the residual, which makes every
  attention score unbiased). Measured on a small model with sharp
  attention, 3-bit ``mse`` keys gave a lower KL to the lossless logits
  (0.0013) than 3-bit ``prod`` keys (0.0036): the sketch's variance costs
  the softmax more than its bias does, so ``mse`` is the default.
  Fractional ``kv_bits`` (2.5, 3.5) give each KV head's outlier channels
  one bit more, as the TurboQuant paper does.
* **Tidepool's chunk summaries**: one key/value per completed chunk, stored
  the same way, plus its salience (fp32). With ``max_summaries`` set, a
  summary is dropped *for good* once no query head in its group ranks it
  in its top ``max_summaries``: summaries never change and new ones only
  add competition, so a dropped one could never be chosen again (salience
  eviction, as H2O's heavy hitters, but exact).
* **The chunk in progress**: its unrotated keys/values (at most ``chunk``
  of them), from which its summary is pooled exactly when it completes.
* **Keel's slots** and the chunk in progress's write keys/values: the state
  is ``n_slots × slot_dim`` whatever the length.
* the running sums behind the per-token skip gates.

So a layer's cache is ``O(window + T/chunk)`` entries, at ~3 bits instead
of 16, where a conventional decoder keeps ``T`` entries at 16:
:meth:`CompactCache.stats` reports both.

Exactness
---------
With ``kv_bits = 0`` the cache is lossless, and decoding through it gives
the same logits as V3-2's full forward pass (to float rounding); one
exception, by design: with ``max_summaries`` binding, a token decoded
through the cache keeps the summaries chosen when *it* was decoded, where
a full recompute re-chooses them for every earlier token too (which is
not causal). Blocks are always run when decoding through the cache, even
where a skip gate is 0, so later tokens find their keys; their update is
still zeroed exactly as in the full pass.

Training: cache-aware
---------------------
Each training step, with probability ``kv_qat``, every Tidepool layer sees
its window keys/values and chunk summaries passed through the quantizer
(straight-through: quantized forward, identity backward), so the model
learns to read keys and values the way the cache will hand them to it.

Nothing here claims V3-3 is better than V3-2 at modelling: it is the same
architecture, made cheaper to serve. The llama.cpp fork serves V3-3
checkpoints as ``hnx0xv3-3``: V3-2's graph with exact (uncompressed) KV.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import torch
import torch.nn.functional as F

from .hnx0xv3 import TidepoolAttention, _rope
from .hnx0xv3_2 import PRESETS as V32_PRESETS
from .hnx0xv3_2 import HyperNix0xV32Config, HyperNix0xV32Model
from .turbokv import KVQuantizer, PackedStore

__all__ = ["ARCH", "HyperNix0xV33Config", "HyperNix0xV33Model", "CompactCache", "CompactTidepool",
           "PRESETS", "preset", "is_v33_config"]

ARCH = "hypernix0x-v3-3"


@dataclass
class HyperNix0xV33Config(HyperNix0xV32Config):
    # The compact cache
    kv_bits: float = 3.0              # 0: keep the cache in full precision (lossless)
    kv_key_quant: str = "mse"         # keys: "mse" or "prod" (unbiased scores, more variance)
    kv_recent: int = 32               # newest tokens per layer kept exactly
    kv_qat: float = 0.25              # chance a training step sees quantized keys/values
    kv_seed: int = 0
    name: str = "hypernix0x-v3-3-custom"
    arch: str = field(default=ARCH)

    def __post_init__(self) -> None:
        super().__post_init__()
        self.arch = ARCH
        if self.kv_bits and not 1 <= self.kv_bits <= 8:
            raise ValueError("kv_bits is 0 (lossless) or between 1 and 8")
        if self.kv_key_quant not in ("prod", "mse"):
            raise ValueError("kv_key_quant is 'prod' or 'mse'")
        if self.kv_recent < 0 or not 0 <= self.kv_qat <= 1:
            raise ValueError("kv_recent must be at least 0 and kv_qat a probability")

    def quantizers(self) -> tuple[KVQuantizer | None, KVQuantizer | None]:
        if not self.kv_bits:
            return None, None
        return (KVQuantizer(self.head_dim, self.kv_bits, self.kv_key_quant, self.kv_seed),
                KVQuantizer(self.head_dim, self.kv_bits, "mse", self.kv_seed + 1))

    def approx_params(self) -> int:
        with torch.device("meta"):
            model = HyperNix0xV33Model(self)
        return model.num_params()

    def cache_bytes(self, context: int | None = None) -> dict[str, int]:
        """Bytes one sequence's cache needs at *context* tokens: this cache
        and an fp16 cache of every token (a conventional decoder)."""
        t = context or self.max_seq_len
        kq, vq = self.quantizers()
        fp16 = 2 * self.head_dim
        kb = sum(p.bytes_per_vector() for p in (kq.hi, kq.lo) if p) if kq else fp16
        vb = sum(p.bytes_per_vector() for p in (vq.hi, vq.lo) if p) if vq else fp16
        window = min(t, self.window - 1)
        exact = min(window, self.kv_recent) if kq else window
        summaries = t // self.chunk
        if self.max_summaries:
            summaries = min(summaries, self.max_summaries * (self.n_heads // self.n_kv_heads))
        per_head = (exact * 2 * fp16 + (window - exact) * (kb + vb) + summaries * (kb + vb + 4)
                    + min(t, self.chunk) * 2 * fp16)
        keel = (self.n_slots * self.slot_dim + 3 * self.chunk * self.slot_dim) * 4
        sites = self.effective_depth()
        return {"compact": sites * (self.n_kv_heads * per_head + keel),
                "fp16_full": sites * t * 2 * self.n_kv_heads * fp16}

    def estimates(self) -> dict[str, Any]:
        out = super().estimates()
        cb = self.cache_bytes()
        out["cache_bytes_per_sequence"] = cb["compact"]
        out["full_attention_kv_bytes"] = cb["fp16_full"]
        out["cache_saving"] = round(cb["fp16_full"] / max(1, cb["compact"]), 1)
        out["kv_bits"] = self.kv_bits
        return out


def is_v33_config(data: dict[str, Any]) -> bool:
    return str(data.get("arch") or "").lower() == ARCH


# ---------------------------------------------------------------------------
# Per-layer cache state
# ---------------------------------------------------------------------------

def _cat(a: torch.Tensor | None, b: torch.Tensor, dim: int = 2) -> torch.Tensor:
    return b if a is None else torch.cat([a, b], dim=dim)


class TidepoolCache:
    """One Tidepool layer's window, chunk in progress and summaries."""

    def __init__(self, kq: KVQuantizer | None, vq: KVQuantizer | None) -> None:
        self.quantized = kq is not None
        self.k_old, self.v_old = PackedStore(kq), PackedStore(vq)    # aged out of the exact window
        self.k_new: torch.Tensor | None = None                          # (B, KV, n, D), exact
        self.v_new: torch.Tensor | None = None
        self.end = 0                                                    # tokens seen
        self.buf_k: torch.Tensor | None = None                          # chunk in progress, unrotated
        self.buf_v: torch.Tensor | None = None
        self.next_chunk = 0
        self.sum_k, self.sum_v = PackedStore(kq), PackedStore(vq)
        self.sum_lse: torch.Tensor | None = None                        # (B, KV, n) fp32
        self.sum_chunk: torch.Tensor | None = None                      # (B, KV, n) chunk index
        self.sum_alive: torch.Tensor | None = None                      # (B, KV, n) bool

    def window_len(self) -> int:
        return len(self.k_old) + (0 if self.k_new is None else self.k_new.shape[2])

    def window(self) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        ks = [t for t in (self.k_old.read(), self.k_new) if t is not None]
        vs = [t for t in (self.v_old.read(), self.v_new) if t is not None]
        return (torch.cat(ks, 2), torch.cat(vs, 2)) if ks else (None, None)

    def push_window(self, k: torch.Tensor, v: torch.Tensor, keep: int, recent: int) -> None:
        self.k_new, self.v_new = _cat(self.k_new, k.detach()), _cat(self.v_new, v.detach())
        drop = max(0, self.window_len() - keep)
        old = len(self.k_old)
        if drop and old:
            n = min(drop, old)
            rest = torch.arange(n, old, device=k.device)
            self.k_old.keep(rest)
            self.v_old.keep(rest)
            drop -= n
        assert self.k_new is not None and self.v_new is not None
        if drop:
            self.k_new, self.v_new = self.k_new[:, :, drop:], self.v_new[:, :, drop:]
        aged = self.k_new.shape[2] - recent
        if self.quantized and aged > 0:
            self.k_old.append(self.k_new[:, :, :aged])
            self.v_old.append(self.v_new[:, :, :aged])
            self.k_new, self.v_new = self.k_new[:, :, aged:], self.v_new[:, :, aged:]

    def summaries(self) -> tuple[torch.Tensor, ...] | None:
        if self.sum_lse is None:
            return None
        k, v = self.sum_k.read(), self.sum_v.read()
        assert k is not None and v is not None and self.sum_chunk is not None and self.sum_alive is not None
        return k, v, self.sum_lse, self.sum_chunk, self.sum_alive

    def push_summaries(self, k: torch.Tensor, v: torch.Tensor, lse: torch.Tensor,
                       chunk: torch.Tensor) -> None:
        if k.shape[2] == 0:
            return
        self.sum_k.append(k)
        self.sum_v.append(v)
        self.sum_lse = _cat(self.sum_lse, lse.detach().float())
        self.sum_chunk = _cat(self.sum_chunk, chunk)
        self.sum_alive = _cat(self.sum_alive, torch.ones_like(chunk, dtype=torch.bool))

    def evict(self, keep: torch.Tensor) -> None:
        """Keep summaries where ``keep`` ``(B, KV, n)`` is true; the rest go for good."""
        assert self.sum_alive is not None and self.sum_chunk is not None and self.sum_lse is not None
        keep = keep & self.sum_alive
        width = int(keep.sum(-1).max())
        if width == keep.shape[-1]:
            self.sum_alive = keep
            return
        order = torch.sort((~keep).to(torch.int8), dim=-1, stable=True).indices[..., :width]
        self.sum_k.keep(order)
        self.sum_v.keep(order)
        self.sum_lse = self.sum_lse.gather(-1, order)
        self.sum_chunk = self.sum_chunk.gather(-1, order)
        self.sum_alive = keep.gather(-1, order)

    def nbytes(self) -> int:
        total = self.k_old.nbytes() + self.v_old.nbytes() + self.sum_k.nbytes() + self.sum_v.nbytes()
        for t in (self.k_new, self.v_new, self.buf_k, self.buf_v, self.sum_lse):
            if t is not None:
                total += t.numel() * t.element_size()
        return total


class KeelCache:
    """Keel's slots and the chunk in progress's writes."""

    def __init__(self) -> None:
        self.state: torch.Tensor | None = None
        self.wk: torch.Tensor | None = None
        self.wv: torch.Tensor | None = None
        self.logp: torch.Tensor | None = None
        self.end = 0

    def nbytes(self) -> int:
        return sum(t.numel() * t.element_size() for t in (self.state, self.wk, self.wv, self.logp)
                   if t is not None)


@dataclass
class _LayerCache:
    tide: TidepoolCache
    keel: KeelCache


class CompactCache:
    """Everything a V3-3 model needs to continue a batch of sequences.

    Make one with :meth:`HyperNix0xV33Model.new_cache` and pass it to every
    ``forward(..., cache=)`` call for those sequences, in order.
    """

    def __init__(self, cfg: HyperNix0xV33Config, loops: int) -> None:
        self.cfg = cfg
        self.loops = loops
        self.seen = 0
        self.kq, self.vq = cfg.quantizers()
        self.layers: dict[str, _LayerCache] = {}
        self.gate_sums: dict[str, torch.Tensor] = {}

    def layer(self, name: str) -> _LayerCache:
        if name not in self.layers:
            self.layers[name] = _LayerCache(TidepoolCache(self.kq, self.vq), KeelCache())
        return self.layers[name]

    def nbytes(self) -> int:
        return (sum(lc.tide.nbytes() + lc.keel.nbytes() for lc in self.layers.values())
                + sum(t.numel() * t.element_size() for t in self.gate_sums.values()))

    def stats(self) -> dict[str, Any]:
        """Bytes held, against a cache of every token (in the model's dtype) at the same depth."""
        cfg = self.cfg
        first = next((lc.tide.k_new for lc in self.layers.values() if lc.tide.k_new is not None), None)
        batch = 1 if first is None else first.shape[0]
        width = 2 if first is None else first.element_size()     # the model's own dtype
        full = len(self.layers) * self.seen * batch * 2 * cfg.n_kv_heads * cfg.head_dim * width
        held = self.nbytes()
        return {"tokens": self.seen, "layers": len(self.layers), "bytes": held,
                "full_kv_bytes": full, "compression": round(full / held, 2) if held else 0.0,
                "kv_bits": cfg.kv_bits}


# ---------------------------------------------------------------------------
# Tidepool and Keel, a few tokens at a time
# ---------------------------------------------------------------------------

class CompactTidepool(TidepoolAttention):
    """Tidepool attention that can continue from a :class:`TidepoolCache`.

    Same parameters as :class:`TidepoolAttention`; without a cache (and
    outside cache-aware training) it computes exactly what that does.
    """

    def __init__(self, cfg: HyperNix0xV33Config) -> None:
        super().__init__(cfg)
        self.fake_quant = False
        self._quantizers: tuple[KVQuantizer | None, KVQuantizer | None] | None = None

    def quantizers(self) -> tuple[KVQuantizer | None, KVQuantizer | None]:
        if self._quantizers is None:
            self._quantizers = self.cfg.quantizers()  # type: ignore[attr-defined]
        return self._quantizers

    def forward(self, x: torch.Tensor, positions: torch.Tensor | None = None,
                cache: TidepoolCache | None = None) -> torch.Tensor:
        cfg: Any = self.cfg
        B, T, _ = x.shape
        H, KV, D = cfg.n_heads, cfg.n_kv_heads, cfg.head_dim
        group, W, C = H // KV, cfg.window, cfg.chunk
        start = cache.end if cache is not None else 0
        pos = positions if positions is not None else torch.arange(start, start + T, device=x.device)
        q = self.q_proj(x).view(B, T, H, D).transpose(1, 2)
        k = self.k_proj(x).view(B, T, KV, D).transpose(1, 2)
        v = self.v_proj(x).view(B, T, KV, D).transpose(1, 2)
        q_rot, k_rot = _rope(q, pos, cfg.rope_theta), _rope(k, pos, cfg.rope_theta)
        kq, vq = self.quantizers()
        fake = self.training and self.fake_quant and kq is not None and vq is not None
        k_loc = kq.fake(k_rot) if fake and kq else k_rot
        v_loc = vq.fake(v) if fake and vq else v
        scale = 1.0 / math.sqrt(D)

        # The exact band: cached window, then this call's tokens.
        kpos = pos
        K, V = k_loc, v_loc
        if cache is not None and cache.window_len():
            kp, vp = cache.window()
            assert kp is not None and vp is not None
            n_past = kp.shape[2]
            K, V = torch.cat([kp.to(k_loc.dtype), k_loc], 2), torch.cat([vp.to(v_loc.dtype), v_loc], 2)
            kpos = torch.cat([torch.arange(start - n_past, start, device=x.device), pos])
        local = torch.einsum("bhtd,bhsd->bhts", q_rot, K.repeat_interleave(group, dim=1)) * scale
        local_mask = (kpos[None, :] <= pos[:, None]) & (kpos[None, :] > pos[:, None] - W)
        local = local.masked_fill(~local_mask, float("-inf"))
        v_rep = V.repeat_interleave(group, dim=1)

        # Summaries: stored ones, then chunks this call completes.
        buf_k = _cat(cache.buf_k, k) if cache is not None else k
        buf_v = _cat(cache.buf_v, v) if cache is not None else v
        first = cache.next_chunk if cache is not None else 0
        n_new = buf_k.shape[2] // C
        ks_new, vs_new, lse_new = self.summaries(buf_k[:, :, : n_new * C], buf_v[:, :, : n_new * C])
        if fake and kq and vq and n_new:
            ks_new, vs_new = kq.fake(ks_new), vq.fake(vs_new)
        ch_new = torch.arange(first, first + n_new, device=x.device).expand(B, KV, n_new)
        stored = cache.summaries() if cache is not None else None
        if stored is not None:
            ks_old, vs_old, lse_old, ch_old, alive_old = stored
            KS = torch.cat([ks_old.to(ks_new.dtype), ks_new], 2)
            VS = torch.cat([vs_old.to(vs_new.dtype), vs_new], 2)
            LSE = torch.cat([lse_old.to(lse_new.dtype), lse_new], 2)
            CH = torch.cat([ch_old, ch_new], 2)
            ALIVE = torch.cat([alive_old, torch.ones_like(ch_new, dtype=torch.bool)], 2)
        else:
            KS, VS, LSE, CH = ks_new, vs_new, lse_new, ch_new
            ALIVE = torch.ones_like(ch_new, dtype=torch.bool)
        n = KS.shape[2]
        keep_h: torch.Tensor | None = None
        if n:
            alive_h = ALIVE.repeat_interleave(group, dim=1)
            bias = LSE.repeat_interleave(group, dim=1) * self.gamma.view(1, H, 1).to(LSE.dtype)
            bias = bias.masked_fill(~alive_h, float("-inf"))
            far = torch.einsum("bhtd,bhnd->bhtn", q, KS.repeat_interleave(group, dim=1)) * scale
            far = far + bias[:, :, None, :]
            chunk_end = (CH.repeat_interleave(group, dim=1) + 1) * C - 1
            visible = (chunk_end[:, :, None, :] <= (pos[None, None, :, None] - W)) & alive_h[:, :, None, :]
            if cfg.max_summaries and first + n_new > cfg.max_summaries:
                top = bias.topk(min(cfg.max_summaries, n), dim=-1).indices
                keep_h = torch.zeros(B, H, n, dtype=torch.bool, device=x.device).scatter_(-1, top, True)
                keep_h = keep_h & alive_h
                visible = visible & keep_h[:, :, None, :]
            far = far.masked_fill(~visible, float("-inf"))
            scores = torch.cat([local, far], dim=-1)
            weights = self.drop(torch.softmax(scores.float(), -1).to(x.dtype))
            out = (torch.einsum("bhts,bhsd->bhtd", weights[..., : V.shape[2]], v_rep)
                   + torch.einsum("bhtn,bhnd->bhtd", weights[..., V.shape[2]:],
                                  VS.repeat_interleave(group, dim=1)))
        else:
            weights = self.drop(torch.softmax(local.float(), -1).to(x.dtype))
            out = torch.einsum("bhts,bhsd->bhtd", weights, v_rep)

        if cache is not None:
            cache.push_window(k_rot, v, keep=W - 1, recent=cfg.kv_recent)
            cache.buf_k, cache.buf_v = buf_k[:, :, n_new * C:].detach(), buf_v[:, :, n_new * C:].detach()
            cache.next_chunk = first + n_new
            cache.push_summaries(ks_new, vs_new, lse_new, ch_new)
            if keep_h is not None:
                cache.evict(keep_h.view(B, KV, group, n).any(2))
            cache.end = start + T
        return self.o_proj(out.transpose(1, 2).reshape(B, T, H * D))


def keel_step(keel: Any, x: torch.Tensor, kc: KeelCache) -> torch.Tensor:
    """Keel over *x*, continuing from *kc*: the same chunks, reads and writes
    as :meth:`KeelState.forward` over the whole sequence."""
    cfg = keel.cfg
    B, T, _ = x.shape
    ds, C = cfg.slot_dim, cfg.chunk
    s = kc.state if kc.state is not None else keel.init_slots.to(x.dtype).expand(B, -1, -1)
    scale = 1.0 / math.sqrt(ds)
    q_all = keel.read_q(x)
    wk_all, wv_all = keel.write_k(x), keel.write_v(x)
    logp_all = F.logsigmoid(keel.persist(x)).squeeze(-1)
    outs = []
    t, pos = 0, kc.end
    while t < T:
        n = min(C - pos % C, T - t)
        att = torch.softmax((q_all[:, t:t + n] @ keel.read_k(s).transpose(1, 2)) * scale, -1)
        outs.append(att @ keel.read_v(s))
        kc.wk = _cat(kc.wk, wk_all[:, t:t + n].detach(), 1)
        kc.wv = _cat(kc.wv, wv_all[:, t:t + n].detach(), 1)
        kc.logp = _cat(kc.logp, logp_all[:, t:t + n].detach(), 1)
        t, pos = t + n, pos + n
        if pos % C == 0:
            assert kc.wk is not None and kc.wv is not None and kc.logp is not None
            wl = (keel.write_q(s) @ kc.wk.transpose(1, 2)) * scale + kc.logp[:, None, :]
            write = torch.softmax(wl, -1) @ kc.wv
            z = torch.sigmoid(keel.gate(torch.cat([s, write], -1)))
            s = keel.norm(z * s + (1 - z) * write)
            kc.wk = kc.wv = kc.logp = None
    kc.state, kc.end = s.detach(), pos
    return keel.read_o(torch.cat(outs, dim=1))


def _block_step(block: Any, x: torch.Tensor, positions: torch.Tensor, lc: _LayerCache) -> torch.Tensor:
    x = x + block.gate1 * block.tidepool(block.norm1(x), positions, lc.tide)
    x = x + block.gate2 * keel_step(block.keel, block.norm2(x), lc.keel)
    return x + block.ffn(block.norm3(x))


# ---------------------------------------------------------------------------
# The model
# ---------------------------------------------------------------------------

class HyperNix0xV33Model(HyperNix0xV32Model):
    """V3-2 with a compact cache. ``forward(input_ids)`` returns logits ``(B, T, V)``;
    ``forward(input_ids, cache=c)`` continues the sequences in ``c``."""

    def __init__(self, cfg: HyperNix0xV33Config) -> None:
        super().__init__(cfg)
        for block in self._blocks():
            b: Any = block
            b.tidepool = CompactTidepool(cfg)
        self.last_cache: dict[str, Any] = {}
        self._init_weights()

    def new_cache(self, loops: int | None = None) -> CompactCache:
        loops = loops or self.cfg.n_loops
        if not 1 <= loops <= self.cfg.max_loops:
            raise ValueError(f"loops must be between 1 and {self.cfg.max_loops}")
        return CompactCache(self.cfg, loops)  # type: ignore[arg-type]

    def forward(self, input_ids: torch.Tensor, attn_mask: torch.Tensor | None = None,
                loops: int | None = None, cache: CompactCache | None = None) -> torch.Tensor:
        if cache is not None:
            if self.training:
                raise ValueError("the compact cache is for inference; call model.eval() first")
            if loops is not None and loops != cache.loops:
                raise ValueError(f"this cache was made for {cache.loops} loops")
            return self._forward_cached(input_ids, cache)
        cfg: Any = self.cfg
        on = bool(self.training and cfg.kv_bits and cfg.kv_qat > 0 and float(torch.rand(())) < cfg.kv_qat)
        for block in self._blocks():
            b: Any = block
            b.tidepool.fake_quant = on
        return super().forward(input_ids, attn_mask, loops)

    @torch.no_grad()
    def _forward_cached(self, input_ids: torch.Tensor, cache: CompactCache) -> torch.Tensor:
        cfg: Any = self.cfg
        T = input_ids.shape[1]
        start = cache.seen
        positions = torch.arange(start, start + T, device=input_ids.device)
        count = torch.arange(start + 1, start + T + 1, device=input_ids.device)[None, :, None]
        self.last_run = {"loops": cache.loops, "skipped_blocks": 0, "tool_layer": False}

        def run(name: str, gated: Any, x: torch.Tensor) -> torch.Tensor:
            total = cache.gate_sums.get(name)
            running = x.cumsum(1) if total is None else total + x.cumsum(1)
            cache.gate_sums[name] = running[:, -1:]
            g = torch.sigmoid(gated.skip(running / count.to(x.dtype)))
            if cfg.skip_threshold > 0:
                g = g * (g >= cfg.skip_threshold).to(g.dtype)
                if not bool(g.any()):
                    self.last_run["skipped_blocks"] += 1     # run anyway: later tokens need its cache
            y = _block_step(gated.block, x, positions, cache.layer(name))
            return x + g * (y - x)

        x = self.embed(input_ids)
        for i, gated in enumerate(self.prelude):
            x = run(f"prelude.{i}", gated, x)
        e = self.inject_norm(x) * self.inject_scale
        h = x
        exiting = cfg.loop_exit_threshold > 0
        running: torch.Tensor | None = None
        for i in range(cache.loops):
            begin = h
            hp = h + e + self.loop_embed.weight[i]
            before = hp
            for j, gated in enumerate(self.core):
                hp = run(f"core.{i}.{j}", gated, hp)
            h = hp if running is None else begin + running * (hp - begin)
            if exiting and i < cache.loops - 1:
                change = (hp - before).norm(dim=-1, keepdim=True) / hp.norm(dim=-1, keepdim=True).clamp_min(1e-6)
                go = (change >= cfg.loop_exit_threshold).to(h.dtype)
                running = go if running is None else running * go
        for i, gated in enumerate(self.coda):
            h = run(f"coda.{i}", gated, h)
        if self.tool is not None and self.tool_gate is not None:
            t = torch.sigmoid(self.tool_gate(h))
            self.last_run["tool_probability"] = float(t[:, -1].max())
            t = t * (t >= cfg.tool_threshold).to(t.dtype)
            y = _block_step(self.tool, h, positions, cache.layer("tool"))
            h = h + t * (y - h)
            self.last_run["tool_layer"] = bool(t.any())
        cache.seen = start + T
        return self.lm_head(self.norm_out(h))

    @torch.no_grad()
    def generate(self, input_ids: torch.Tensor, max_new_tokens: int = 64,
                 temperature: float = 0.0, loops: int | None = None,
                 use_cache: bool = True) -> torch.Tensor:
        """Continue *input_ids*; through the compact cache unless ``use_cache=False``."""
        if not use_cache:
            return super().generate(input_ids, max_new_tokens, temperature, loops)
        was_training = self.training
        self.eval()
        cache = self.new_cache(loops)
        ids = input_ids
        logits = self(ids, cache=cache)[:, -1]
        for step in range(max_new_tokens):
            if temperature <= 0:
                nxt = logits.argmax(-1, keepdim=True)
            else:
                nxt = torch.multinomial(torch.softmax(logits / temperature, -1), 1)
            ids = torch.cat([ids, nxt], dim=1)
            if step + 1 < max_new_tokens:
                logits = self(nxt, cache=cache)[:, -1]
        self.last_cache = cache.stats()
        self.train(was_training)
        return ids


# ---------------------------------------------------------------------------
# Presets: V3-2's, with the cache at 3 bits.
# ---------------------------------------------------------------------------

PRESETS: dict[str, dict[str, Any]] = {name: dict(values) for name, values in V32_PRESETS.items()}


def preset(name: str) -> HyperNix0xV33Config:
    key = name.lower().removeprefix("hypernix0x-v3-3-")
    if key not in PRESETS:
        raise ValueError(f"Unknown V3-3 preset {name!r}. Choose: {', '.join(PRESETS)}")
    return HyperNix0xV33Config(name=f"hypernix0x-v3-3-{key}", **PRESETS[key])
