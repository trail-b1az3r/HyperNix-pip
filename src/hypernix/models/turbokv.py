"""hypernix.models.turbokv — TurboQuant vector quantization for compact KV caches (0.73.2).

The quantizer HyperNix0xV3-3's cache stores keys and values with
(:mod:`hypernix.models.hnx0xv3_3`). It follows TurboQuant (Zandieh et al.,
arXiv 2504.19874; Google Research, "TurboQuant: redefining AI efficiency
with extreme compression", 2026) and QJL (arXiv 2406.03482):

``TurboQuant_mse`` (values)
    Store ``‖x‖`` (fp16) and quantize the unit vector ``u = x/‖x‖``: rotate
    it with a fixed random orthogonal ``Π`` (QR of a Gaussian, signs fixed so
    it is Haar), after which every coordinate follows the same known law,
    ``f(t) ∝ (1 − t²)^((d−3)/2)`` on ``[−1, 1]`` (≈ N(0, 1/d)). Each coordinate
    is rounded to the nearest centroid of a ``b``-bit Lloyd-Max codebook
    computed once for that law, so no per-block scale or zero-point is
    stored. Dequantize: ``x̃ = ‖x‖ · Πᵀ c[idx]``.

``TurboQuant_prod`` (keys)
    ``b − 1`` bits of ``TurboQuant_mse``, then one bit per coordinate of QJL
    on the residual ``r = u − ũ``: ``sign(S r)`` with ``S`` an i.i.d. N(0, 1)
    ``d × d`` matrix, and ``γ = ‖r‖`` (fp16). Dequantize:
    ``x̃ = ‖x‖ · (ũ + √(π/2)/d · γ · Sᵀ sign(S r))``, which makes every inner
    product ``⟨q, x̃⟩`` an *unbiased* estimate of ``⟨q, x⟩``: attention
    scores are not systematically shrunk, as an MSE quantizer's are.

Fractional bit widths split the channels as the paper's 2.5-bit setting
does (32 channels at 3 bits and 96 at 2, for ``d = 128``): the
highest-magnitude channels of each KV head, chosen from the first vectors
a store sees, get ``⌈b⌉`` bits, the rest ``⌊b⌋``, each with its own
quantizer.

Codes are bit-packed (``b`` bit planes of ``⌈d/8⌉`` bytes), so a 3-bit
prod-quantized 64-dimensional key costs 16 + 8 bytes of codes and signs
plus 4 bytes of norms: 28 bytes instead of 128 in fp16.

Rotations, projections and codebooks are deterministic functions of
``(dim, bits, seed)``: nothing here is a weight, and a cache can be rebuilt
on another machine from the config alone.
"""
from __future__ import annotations

import functools
import math
from dataclasses import dataclass, field

import torch

__all__ = ["codebook", "TurboQuant", "KVQuantizer", "PackedStore", "pack_bits", "unpack_bits"]

_TINY = 1e-12


# ---------------------------------------------------------------------------
# Codebooks: Lloyd-Max on the coordinate law of a random unit vector
# ---------------------------------------------------------------------------

@functools.cache
def _lloyd_max(dim: int, bits: int) -> tuple[float, ...]:
    """The ``2**bits`` optimal scalar centroids for one coordinate of a
    uniformly random unit vector in ``R^dim`` (ascending)."""
    if bits == 0:
        return (0.0,)
    k = 2 ** bits
    # The density is negligible beyond ~12 standard deviations (1/√d).
    span = min(1.0, 12.0 / math.sqrt(dim))
    x = torch.linspace(-span, span, 200_003, dtype=torch.float64)[1:-1]
    if dim >= 3:
        logw = 0.5 * (dim - 3) * torch.log1p(-x * x)
    else:  # dim 2: arcsine law; dim 1: ±1, which any symmetric grid approximates
        logw = -0.5 * torch.log1p(-x * x) if dim == 2 else torch.zeros_like(x)
    w = torch.exp(logw - logw.max())
    cdf = torch.cumsum(w, 0)
    cdf = cdf / cdf[-1]
    c = x[torch.searchsorted(cdf, (torch.arange(k, dtype=torch.float64) + 0.5) / k).clamp_max(x.numel() - 1)]
    for _ in range(300):
        bounds = (c[1:] + c[:-1]) / 2
        cell = torch.searchsorted(bounds, x)
        mass = torch.bincount(cell, weights=w, minlength=k)
        moment = torch.bincount(cell, weights=w * x, minlength=k)
        new = torch.where(mass > 0, moment / mass.clamp_min(_TINY), c)
        new = (new - new.flip(0)) / 2          # the law is symmetric; keep the codebook so
        if torch.allclose(new, c, rtol=0, atol=1e-12):
            c = new
            break
        c = new
    return tuple(float(v) for v in c)


def codebook(dim: int, bits: int) -> torch.Tensor:
    """Lloyd-Max centroids (float32, ascending) for ``bits`` bits in ``dim`` dimensions."""
    return torch.tensor(_lloyd_max(int(dim), int(bits)), dtype=torch.float32)


@functools.cache
def _haar(dim: int, seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    q, r = torch.linalg.qr(torch.randn(dim, dim, generator=g, dtype=torch.float64))
    q = q * torch.sign(torch.diagonal(r)).where(torch.diagonal(r) != 0, torch.ones(dim, dtype=torch.float64))
    return q.to(torch.float32)


@functools.cache
def _gaussian(dim: int, seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.randn(dim, dim, generator=g, dtype=torch.float32)


# ---------------------------------------------------------------------------
# Bit packing
# ---------------------------------------------------------------------------

_PLACES = 2 ** torch.arange(8, dtype=torch.int32)


def pack_bits(codes: torch.Tensor, bits: int) -> torch.Tensor:
    """Pack integer codes ``(..., n)`` in ``[0, 2**bits)`` into ``(..., bits·⌈n/8⌉)`` uint8."""
    n = codes.shape[-1]
    if bits == 0:
        return codes.new_zeros(*codes.shape[:-1], 0, dtype=torch.uint8)
    c = torch.nn.functional.pad(codes.to(torch.int32), (0, (-n) % 8))
    c = c.reshape(*c.shape[:-1], -1, 8)
    places = _PLACES.to(c.device)
    planes = [(((c >> i) & 1) * places).sum(-1).to(torch.uint8) for i in range(bits)]
    return torch.cat(planes, dim=-1)


def unpack_bits(packed: torch.Tensor, bits: int, n: int) -> torch.Tensor:
    """Inverse of :func:`pack_bits`: int64 codes ``(..., n)``."""
    if bits == 0:
        return torch.zeros(*packed.shape[:-1], n, dtype=torch.long, device=packed.device)
    per = packed.shape[-1] // bits
    shifts = torch.arange(8, device=packed.device, dtype=torch.int32)
    out = torch.zeros(*packed.shape[:-1], per * 8, dtype=torch.long, device=packed.device)
    for i in range(bits):
        plane = packed[..., i * per:(i + 1) * per].to(torch.int32)
        out |= (((plane[..., None] >> shifts) & 1).reshape(*plane.shape[:-1], per * 8).long() << i)
    return out[..., :n]


# ---------------------------------------------------------------------------
# TurboQuant
# ---------------------------------------------------------------------------

class TurboQuant:
    """``TurboQuant_mse`` (``kind="mse"``) or ``TurboQuant_prod`` (``kind="prod"``)
    for ``dim``-dimensional vectors at ``bits`` bits per coordinate."""

    def __init__(self, dim: int, bits: int, kind: str = "mse", seed: int = 0) -> None:
        if kind not in ("mse", "prod"):
            raise ValueError("kind is 'mse' or 'prod'")
        if bits < 1 or bits > 8:
            raise ValueError("bits must be between 1 and 8")
        self.dim, self.bits, self.kind, self.seed = int(dim), int(bits), kind, int(seed)
        self.mse_bits = self.bits - 1 if kind == "prod" else self.bits
        self.centroids = codebook(self.dim, self.mse_bits)
        self.bounds = (self.centroids[1:] + self.centroids[:-1]) / 2
        self.rotation = _haar(self.dim, 2 * self.seed + 1)
        self.projection = _gaussian(self.dim, 2 * self.seed + 2) if kind == "prod" else None

    def bytes_per_vector(self) -> int:
        n8 = (self.dim + 7) // 8
        return self.mse_bits * n8 + 2 + ((n8 + 2) if self.kind == "prod" else 0)

    def quantize(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        dev = x.device
        x = x.float()
        rot = self.rotation.to(dev)
        norm = x.norm(dim=-1)
        u = x / norm.clamp_min(_TINY)[..., None]
        idx = torch.bucketize(u @ rot.T, self.bounds.to(dev))
        out = {"codes": pack_bits(idx, self.mse_bits),
               "norm": norm.clamp_max(65_000.0).to(torch.float16)}
        if self.kind == "prod":
            assert self.projection is not None
            r = u - self.centroids.to(dev)[idx] @ rot
            out["signs"] = pack_bits((r @ self.projection.to(dev).T >= 0).long(), 1)
            out["gamma"] = r.norm(dim=-1).to(torch.float16)
        return out

    def dequantize(self, q: dict[str, torch.Tensor]) -> torch.Tensor:
        dev = q["norm"].device
        idx = unpack_bits(q["codes"], self.mse_bits, self.dim)
        u = self.centroids.to(dev)[idx] @ self.rotation.to(dev)
        if self.kind == "prod":
            assert self.projection is not None
            signs = unpack_bits(q["signs"], 1, self.dim).float() * 2 - 1
            scale = math.sqrt(math.pi / 2) / self.dim
            u = u + scale * q["gamma"].float()[..., None] * (signs @ self.projection.to(dev))
        return u * q["norm"].float()[..., None]

    def roundtrip(self, x: torch.Tensor) -> torch.Tensor:
        return self.dequantize(self.quantize(x)).to(x.dtype)


# ---------------------------------------------------------------------------
# Fractional bit widths: outlier channels at ⌈b⌉ bits, the rest at ⌊b⌋
# ---------------------------------------------------------------------------

class KVQuantizer:
    """Quantizes ``(B, KV, N, D)`` keys or values at a (possibly fractional) bit width."""

    def __init__(self, dim: int, bits: float, kind: str = "mse", seed: int = 0) -> None:
        lo, hi = math.floor(bits), math.ceil(bits)
        if lo < 1:
            raise ValueError("kv bits must be at least 1")
        self.dim, self.bits, self.kind = dim, float(bits), kind
        self.n_hi = round((bits - lo) * dim) if hi > lo else 0
        self.n_hi = min(self.n_hi, dim - 1) if self.n_hi else 0
        self.hi = TurboQuant(self.n_hi, hi, kind, seed) if self.n_hi else None
        self.lo = TurboQuant(dim - self.n_hi, lo, kind, seed + 7919)

    @property
    def effective_bits(self) -> float:
        hi_bits = self.hi.bits * self.n_hi if self.hi else 0
        return (hi_bits + self.lo.bits * (self.dim - self.n_hi)) / self.dim

    def channels(self, x: torch.Tensor) -> torch.Tensor | None:
        """Channel order per KV head, outliers (largest mean |x|) first: ``(KV, D)``."""
        if not self.n_hi:
            return None
        return x.detach().float().abs().mean(dim=(0, 2)).argsort(dim=-1, descending=True)

    def _split(self, x: torch.Tensor, order: torch.Tensor | None) -> tuple[torch.Tensor, ...]:
        if order is None:
            return (x,)
        idx = order[None, :, None, :].expand(*x.shape[:-1], self.dim)
        xp = x.gather(-1, idx)
        return xp[..., : self.n_hi], xp[..., self.n_hi:]

    def quantize(self, x: torch.Tensor, order: torch.Tensor | None) -> list[dict[str, torch.Tensor]]:
        parts = self._split(x, order)
        if order is None:
            return [self.lo.quantize(parts[0])]
        assert self.hi is not None
        return [self.hi.quantize(parts[0]), self.lo.quantize(parts[1])]

    def dequantize(self, q: list[dict[str, torch.Tensor]], order: torch.Tensor | None) -> torch.Tensor:
        if order is None:
            return self.lo.dequantize(q[0])
        assert self.hi is not None
        xp = torch.cat([self.hi.dequantize(q[0]), self.lo.dequantize(q[1])], dim=-1)
        idx = order[None, :, None, :].expand(*xp.shape[:-1], self.dim)
        return torch.empty_like(xp).scatter_(-1, idx, xp)

    def roundtrip(self, x: torch.Tensor) -> torch.Tensor:
        """Quantize and dequantize (channels chosen from ``x`` itself)."""
        order = self.channels(x)
        return self.dequantize(self.quantize(x, order), order).to(x.dtype)

    def fake(self, x: torch.Tensor) -> torch.Tensor:
        """Straight-through: the quantized value forward, the identity backward."""
        return x + (self.roundtrip(x.detach()) - x).detach()


# ---------------------------------------------------------------------------
# A growable store of ``(B, KV, N, D)`` vectors, quantized or raw
# ---------------------------------------------------------------------------

def _cat(a: torch.Tensor | None, b: torch.Tensor) -> torch.Tensor:
    return b if a is None else torch.cat([a, b], dim=2)


@dataclass
class PackedStore:
    """Entries along dim 2. With ``quantizer`` None the vectors are kept as given."""

    quantizer: KVQuantizer | None = None
    order: torch.Tensor | None = None
    raw: torch.Tensor | None = None
    parts: list[dict[str, torch.Tensor]] = field(default_factory=list)
    _dtype: torch.dtype = torch.float32

    def __len__(self) -> int:
        if self.quantizer is None:
            return 0 if self.raw is None else self.raw.shape[2]
        return 0 if not self.parts else self.parts[0]["norm"].shape[2]

    def append(self, x: torch.Tensor) -> None:
        if x.shape[2] == 0:
            return
        self._dtype = x.dtype
        if self.quantizer is None:
            self.raw = _cat(self.raw, x.detach())
            return
        if self.order is None and not self.parts:
            self.order = self.quantizer.channels(x)
        new = self.quantizer.quantize(x.detach(), self.order)
        self.parts = new if not self.parts else [
            {k: torch.cat([old[k], part[k]], dim=2) for k in part} for old, part in zip(self.parts, new, strict=True)]

    def read(self) -> torch.Tensor | None:
        if self.quantizer is None:
            return self.raw
        if not self.parts:
            return None
        return self.quantizer.dequantize(self.parts, self.order).to(self._dtype)

    def keep(self, index: torch.Tensor) -> None:
        """Keep entries ``index`` (``(N',)`` shared, or ``(B, KV, N')`` per head)."""
        def take(t: torch.Tensor) -> torch.Tensor:
            if index.dim() == 1:
                return t.index_select(2, index)
            shape = (*index.shape, *t.shape[3:])
            idx = index.reshape(*index.shape, *([1] * (t.dim() - 3))).expand(shape)
            return t.gather(2, idx)
        if self.quantizer is None:
            if self.raw is not None:
                self.raw = take(self.raw)
        else:
            self.parts = [{k: take(v) for k, v in part.items()} for part in self.parts]

    def nbytes(self) -> int:
        if self.quantizer is None:
            return 0 if self.raw is None else self.raw.numel() * self.raw.element_size()
        return sum(v.numel() * v.element_size() for part in self.parts for v in part.values())
