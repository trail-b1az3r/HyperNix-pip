"""hnx0xv4ximage's image encoders: Qwen3.8, Qwen4 and LFM3, downloaded and extracted.

hyperNix0xv4ximage reads images with the vision tower of a released
vision-language model. Three are supported, each taken from one
Hugging Face repo:

========  =============================  ==========================================
name      repo                           tower
========  =============================  ==========================================
qwen3.8   ``Qwen/Qwen3.8-27B``           27-layer ViT, 1152 wide, merger to 5120
qwen4     ``Qwen/Qwen4-35B-A3B``         the same ViT shape, merger to 2048
lfm3      ``LiquidAI/LFM3-VL-2B``        14 layers of gated conv and attention,
                                         1024 wide, projector to 2048
========  =============================  ==========================================

:func:`download` fetches only the encoder from that repo: it reads each
safetensors file's header and then just the byte ranges of the vision
tensors, so a 27B or 35B checkpoint costs under a gigabyte, not the whole
model. It writes a folder you can load with :func:`load`::

    encoder.json          what the encoder is and where it came from
    encoder.safetensors   the tower and its merger (projector), nothing else
    preprocessor_config.json, LICENSE   copied from the repo

``extract(folder, name)`` does the same from a model already on disk
(``hf download`` or a snapshot). The towers here are plain PyTorch
re-implementations of each model's vision encoder, so neither
``transformers`` nor the repos' own code is needed to run them; each repo's
licence still applies to the weights (Apache-2.0 for the Qwen models, the
LFM licence for LFM3).
"""
from __future__ import annotations

import io
import json
import math
import os
import shutil
import struct
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = [
    "ENCODERS",
    "ENCODER_FILE",
    "ENCODER_WEIGHTS",
    "EncoderError",
    "EncoderSource",
    "ImageEncoder",
    "Lfm3VisionTower",
    "QwenVisionTower",
    "download",
    "extract",
    "load",
    "preprocess",
    "smart_resize",
]

ENCODER_FILE = "encoder.json"
ENCODER_WEIGHTS = "encoder.safetensors"
ENCODER_TYPE = "hnx0xv4ximage-encoder"


class EncoderError(ValueError):
    """An encoder name, folder, repo or file hnx0xv4ximage cannot use, and why."""


@dataclass(frozen=True)
class EncoderSource:
    name: str
    family: str          # "qwen" or "lfm3": which tower class reads the weights
    repo: str
    markers: tuple[str, ...]  # a tensor whose name contains one of these is part of the encoder
    about: str


ENCODERS: dict[str, EncoderSource] = {
    "qwen3.8": EncoderSource("qwen3.8", "qwen", "Qwen/Qwen3.8-27B", ("visual.",),
                             "Qwen3.8's vision tower (27 layers, 1152 wide), merger to 5120"),
    "qwen4": EncoderSource("qwen4", "qwen", "Qwen/Qwen4-35B-A3B", ("visual.",),
                           "Qwen4's vision tower (27 layers, 1152 wide), merger to 2048"),
    "lfm3": EncoderSource("lfm3", "lfm3", "LiquidAI/LFM3-VL-2B", ("vision_tower.", "multi_modal_projector."),
                          "LFM3-VL's vision encoder (14 conv/attention layers, 1024 wide), projector to 2048"),
}
_ALIASES = {"qwen3_8": "qwen3.8", "qwen38": "qwen3.8", "qwen-3.8": "qwen3.8", "qwen3.8-vl": "qwen3.8",
            "lfm-3": "lfm3", "lfm3-vl": "lfm3", "qwen-4": "qwen4"}


def source(name: str) -> EncoderSource:
    key = _ALIASES.get(name.lower(), name.lower())
    if key not in ENCODERS:
        raise EncoderError(f"no encoder {name!r}; hnx0xv4ximage has {', '.join(ENCODERS)}")
    return ENCODERS[key]


# ---------------------------------------------------------------------------
# Shared pieces
# ---------------------------------------------------------------------------

class _RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        x = x.float()
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return self.weight * x.to(dtype)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    a, b = x.chunk(2, dim=-1)
    return torch.cat((-b, a), dim=-1)


def _rope(q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """(N, heads, d) q and k rotated by (N, d) cos and sin, in float32."""
    cos, sin = cos[:, None].float(), sin[:, None].float()
    qf, kf = q.float(), k.float()
    return ((qf * cos + _rotate_half(qf) * sin).to(q.dtype), (kf * cos + _rotate_half(kf) * sin).to(k.dtype))


def block_positions(gh: int, gw: int, merge: int, device: Any = None) -> torch.Tensor:
    """(gh * gw, 2) row and column of every patch, in merge-block order (the order the patches come in)."""
    h = torch.arange(gh, device=device)[:, None].expand(gh, gw)
    w = torch.arange(gw, device=device)[None, :].expand(gh, gw)

    def order(t: torch.Tensor) -> torch.Tensor:
        return t.reshape(gh // merge, merge, gw // merge, merge).permute(0, 2, 1, 3).reshape(-1)

    return torch.stack([order(h), order(w)], dim=-1)


def _attend(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Bidirectional attention over one image: (N, heads, d) in, (N, heads * d) out."""
    if k.shape[1] != q.shape[1]:
        rep = q.shape[1] // k.shape[1]
        k, v = k.repeat_interleave(rep, dim=1), v.repeat_interleave(rep, dim=1)
    out = F.scaled_dot_product_attention(q.transpose(0, 1)[None], k.transpose(0, 1)[None], v.transpose(0, 1)[None])
    return out[0].transpose(0, 1).reshape(q.shape[0], -1)


# ---------------------------------------------------------------------------
# Qwen3.8 / Qwen4: the Qwen3-VL-style vision transformer
# ---------------------------------------------------------------------------

class _QwenBlock(nn.Module):
    def __init__(self, hidden: int, inter: int, heads: int) -> None:
        super().__init__()
        self.heads = heads
        self.norm1 = nn.LayerNorm(hidden, eps=1e-6)
        self.norm2 = nn.LayerNorm(hidden, eps=1e-6)
        self.attn = nn.Module()
        self.attn.qkv = nn.Linear(hidden, hidden * 3, bias=True)
        self.attn.proj = nn.Linear(hidden, hidden, bias=True)
        self.mlp = nn.Module()
        self.mlp.linear_fc1 = nn.Linear(hidden, inter, bias=True)
        self.mlp.linear_fc2 = nn.Linear(inter, hidden, bias=True)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        N = x.shape[0]
        qkv = self.attn.qkv(self.norm1(x)).reshape(N, 3, self.heads, -1).permute(1, 0, 2, 3)
        q, k = _rope(qkv[0], qkv[1], cos, sin)
        x = x + self.attn.proj(_attend(q, k, qkv[2]))
        return x + self.mlp.linear_fc2(F.gelu(self.mlp.linear_fc1(self.norm2(x)), approximate="tanh"))


class QwenVisionTower(nn.Module):
    """Qwen3.8's and Qwen4's vision encoder: patch embedding, an interpolated learned
    position table, 2D rotary attention blocks and a 2x2 patch merger.

    Its parameter names are the checkpoint's own, after ``model.visual.``.
    """

    def __init__(self, vc: dict[str, Any]) -> None:
        super().__init__()
        self.hidden = int(vc["hidden_size"])
        self.heads = int(vc["num_heads"])
        self.patch = int(vc.get("patch_size", 16))
        self.temporal = int(vc.get("temporal_patch_size", 2))
        self.merge = int(vc.get("spatial_merge_size", 2))
        self.in_channels = int(vc.get("in_channels", 3))
        self.out_size = int(vc["out_hidden_size"])
        npos = int(vc.get("num_position_embeddings", 2304))
        self.side = int(math.isqrt(npos))
        self.patch_embed = nn.Module()
        self.patch_embed.proj = nn.Conv3d(self.in_channels, self.hidden, (self.temporal, self.patch, self.patch),
                                          stride=(self.temporal, self.patch, self.patch), bias=True)
        self.pos_embed = nn.Embedding(npos, self.hidden)
        self.blocks = nn.ModuleList(_QwenBlock(self.hidden, int(vc["intermediate_size"]), self.heads)
                                    for _ in range(int(vc["depth"])))
        merged = self.hidden * self.merge ** 2
        self.merger = nn.Module()
        self.merger.norm = nn.LayerNorm(self.hidden, eps=1e-6)
        self.merger.linear_fc1 = nn.Linear(merged, merged, bias=True)
        self.merger.linear_fc2 = nn.Linear(merged, self.out_size, bias=True)
        head_dim = self.hidden // self.heads
        rot = head_dim // 2
        self.register_buffer("inv_freq", 1.0 / (10000.0 ** (torch.arange(0, rot, 2, dtype=torch.float) / rot)),
                             persistent=False)

    def _positions(self, gh: int, gw: int) -> torch.Tensor:
        """The learned table bilinearly resized to gh x gw, in merge-block order."""
        dev = self.pos_embed.weight.device
        hs = torch.linspace(0, self.side - 1, gh, device=dev)
        ws = torch.linspace(0, self.side - 1, gw, device=dev)
        h0, w0 = hs.floor().long(), ws.floor().long()
        h1, w1 = (h0 + 1).clamp(max=self.side - 1), (w0 + 1).clamp(max=self.side - 1)
        dh, dw = (hs - h0)[:, None], (ws - w0)[None, :]
        table = self.pos_embed.weight

        def at(hi: torch.Tensor, wi: torch.Tensor) -> torch.Tensor:
            return table[(hi[:, None] * self.side + wi[None, :]).reshape(-1)].reshape(gh, gw, -1)

        pos = (at(h0, w0) * ((1 - dh) * (1 - dw))[..., None] + at(h0, w1) * ((1 - dh) * dw)[..., None]
               + at(h1, w0) * (dh * (1 - dw))[..., None] + at(h1, w1) * (dh * dw)[..., None])
        m = self.merge
        return pos.reshape(gh // m, m, gw // m, m, -1).permute(0, 2, 1, 3, 4).reshape(gh * gw, -1)

    def forward(self, patches: torch.Tensor, grid: tuple[int, int]) -> torch.Tensor:
        """(gh * gw, C * T * p * p) patches of one image -> (gh * gw / merge^2, out_size)."""
        gh, gw = grid
        dtype = self.patch_embed.proj.weight.dtype
        x = self.patch_embed.proj(patches.to(dtype).view(-1, self.in_channels, self.temporal, self.patch, self.patch))
        x = x.view(-1, self.hidden) + self._positions(gh, gw).to(dtype)
        pos = block_positions(gh, gw, self.merge, x.device)
        freqs = torch.cat([pos[:, :1].float() * self.inv_freq, pos[:, 1:].float() * self.inv_freq], dim=-1)
        emb = torch.cat([freqs, freqs], dim=-1)
        cos, sin = emb.cos(), emb.sin()
        for block in self.blocks:
            x = block(x, cos, sin)
        x = self.merger.norm(x).view(-1, self.hidden * self.merge ** 2)
        return self.merger.linear_fc2(F.gelu(self.merger.linear_fc1(x)))


# ---------------------------------------------------------------------------
# LFM3: gated depthwise convolutions and attention, then the projector
# ---------------------------------------------------------------------------

class _Lfm3Layer(nn.Module):
    def __init__(self, vc: dict[str, Any], kind: str) -> None:
        super().__init__()
        h, eps = int(vc["hidden_size"]), float(vc.get("norm_eps", 1e-5))
        self.kind = kind
        self.merge = int(vc.get("spatial_merge_size", 2))
        if kind == "full_attention":
            heads, kv = int(vc["num_attention_heads"]), int(vc.get("num_key_value_heads", vc["num_attention_heads"]))
            hd = h // heads
            self.heads, self.kv_heads, self.head_dim = heads, kv, hd
            self.self_attn = nn.Module()
            self.self_attn.q_proj = nn.Linear(h, heads * hd, bias=False)
            self.self_attn.k_proj = nn.Linear(h, kv * hd, bias=False)
            self.self_attn.v_proj = nn.Linear(h, kv * hd, bias=False)
            self.self_attn.out_proj = nn.Linear(heads * hd, h, bias=False)
            self.self_attn.q_layernorm = _RMSNorm(hd, eps)
            self.self_attn.k_layernorm = _RMSNorm(hd, eps)
        else:
            k = int(vc.get("conv_kernel_size", 3))
            self.conv = nn.Module()
            self.conv.in_proj = nn.Linear(h, 3 * h, bias=False)
            self.conv.spatial_conv = nn.Conv2d(h, h, kernel_size=k, padding=k // 2, groups=h, bias=False)
            self.conv.out_proj = nn.Linear(h, h, bias=False)
        self.feed_forward = nn.Module()
        inter = int(vc["intermediate_size"])
        self.feed_forward.w1 = nn.Linear(h, inter, bias=False)
        self.feed_forward.w3 = nn.Linear(h, inter, bias=False)
        self.feed_forward.w2 = nn.Linear(inter, h, bias=False)
        self.operator_norm = _RMSNorm(h, eps)
        self.ffn_norm = _RMSNorm(h, eps)

    def _attention(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        a, N = self.self_attn, x.shape[0]
        q = a.q_layernorm(a.q_proj(x).view(N, self.heads, self.head_dim))
        k = a.k_layernorm(a.k_proj(x).view(N, self.kv_heads, self.head_dim))
        v = a.v_proj(x).view(N, self.kv_heads, self.head_dim)
        q, k = _rope(q, k, cos, sin)
        return a.out_proj(_attend(q, k, v))

    def _conv(self, x: torch.Tensor, grid: tuple[int, int]) -> torch.Tensor:
        gh, gw, m = grid[0], grid[1], self.merge
        b, c, v = self.conv.in_proj(x).chunk(3, dim=-1)
        g = (b * v).view(gh // m, gw // m, m, m, -1).permute(4, 0, 2, 1, 3).reshape(1, -1, gh, gw)
        g = self.conv.spatial_conv(g)
        g = g.view(-1, gh // m, m, gw // m, m).permute(1, 3, 2, 4, 0).reshape(gh * gw, -1)
        return self.conv.out_proj(c * g)

    def forward(self, x: torch.Tensor, grid: tuple[int, int], cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        y = self.operator_norm(x)
        x = x + (self._attention(y, cos, sin) if self.kind == "full_attention" else self._conv(y, grid))
        f = self.feed_forward
        y = self.ffn_norm(x)
        return x + f.w2(F.silu(f.w1(y)) * f.w3(y))


class Lfm3VisionTower(nn.Module):
    """LFM3-VL's vision encoder and multimodal projector.

    Parameter names are the checkpoint's, from ``vision_tower.`` and
    ``multi_modal_projector.`` on.
    """

    def __init__(self, vc: dict[str, Any], proj: dict[str, Any]) -> None:
        super().__init__()
        self.hidden = int(vc["hidden_size"])
        self.heads = int(vc["num_attention_heads"])
        self.patch = int(vc.get("patch_size", 16))
        self.temporal = int(vc.get("temporal_patch_size", 2))
        self.merge = int(vc.get("spatial_merge_size", 2))
        self.in_channels = int(vc.get("in_channels", 3))
        kinds = list(vc.get("layer_types") or ["full_attention"] * int(vc["num_hidden_layers"]))
        eps = float(vc.get("norm_eps", 1e-5))
        self.vision_tower = nn.Module()
        self.vision_tower.patchifier = nn.Linear(self.in_channels * self.temporal * self.patch ** 2, self.hidden,
                                                 bias=False)
        self.vision_tower.embedding_norm = _RMSNorm(self.hidden, eps)
        self.vision_tower.layers = nn.ModuleList(_Lfm3Layer(vc, kind) for kind in kinds)
        factor = int(proj.get("downsample_factor", self.merge))
        if factor != self.merge:
            raise EncoderError(f"LFM3 projector downsample {factor} differs from the merge size {self.merge}")
        bias = bool(proj.get("projector_bias", True))
        self.out_size = int(proj["text_hidden_size"])
        p = self.multi_modal_projector = nn.Module()
        p.layer_norm = nn.LayerNorm(self.hidden, eps=float(proj.get("projector_layer_norm_eps", 1e-6)))
        p.linear_1 = nn.Linear(self.hidden * factor ** 2, int(proj["projector_hidden_size"]), bias=bias)
        p.linear_2 = nn.Linear(int(proj["projector_hidden_size"]), self.out_size, bias=bias)
        self.act = str(proj.get("projector_hidden_act", "gelu"))
        spatial = self.hidden // self.heads // 2
        theta = float((vc.get("rope_parameters") or {}).get("rope_theta", 1e6))
        self.register_buffer("inv_freq", 1.0 / (theta ** (torch.arange(0, spatial, 2, dtype=torch.float) / spatial)),
                             persistent=False)

    def forward(self, patches: torch.Tensor, grid: tuple[int, int]) -> torch.Tensor:
        gh, gw = grid
        vt = self.vision_tower
        x = vt.embedding_norm(vt.patchifier(patches.to(vt.patchifier.weight.dtype)))
        pos = block_positions(gh, gw, self.merge, x.device).float()
        hw = torch.cat([pos[:, :1] * self.inv_freq, pos[:, 1:] * self.inv_freq], dim=-1)
        emb = torch.cat([hw, hw], dim=-1)
        cos, sin = emb.cos(), emb.sin()
        for layer in vt.layers:
            x = layer(x, grid, cos, sin)
        p = self.multi_modal_projector
        y = p.linear_1(p.layer_norm(x).reshape(-1, p.linear_1.in_features))
        y = F.gelu(y, approximate="tanh") if self.act in ("gelu_pytorch_tanh", "gelu_new") else F.gelu(y)
        return p.linear_2(y)


# ---------------------------------------------------------------------------
# Images in, patches out
# ---------------------------------------------------------------------------

def smart_resize(height: int, width: int, factor: int, min_pixels: int, max_pixels: int) -> tuple[int, int]:
    """Qwen-VL's resize rule: both sides a multiple of *factor*, the area between the bounds, the aspect kept."""
    if min(height, width) <= 0:
        raise EncoderError("the image has no pixels")
    h = max(factor, round(height / factor) * factor)
    w = max(factor, round(width / factor) * factor)
    if h * w > max_pixels:
        beta = math.sqrt(height * width / max_pixels)
        h = max(factor, math.floor(height / beta / factor) * factor)
        w = max(factor, math.floor(width / beta / factor) * factor)
    elif h * w < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h = math.ceil(height * beta / factor) * factor
        w = math.ceil(width * beta / factor) * factor
    return h, w


def _open(image: Any) -> Any:
    from PIL import Image

    if isinstance(image, Image.Image):
        return image.convert("RGB")
    if isinstance(image, (bytes, bytearray)):
        return Image.open(io.BytesIO(image)).convert("RGB")
    path = Path(image)
    if not path.is_file():
        raise EncoderError(f"no image at {path}")
    with Image.open(path) as im:
        return im.convert("RGB")


def preprocess(image: Any, spec: dict[str, Any], *, max_tokens: int = 256,
               min_tokens: int = 16) -> tuple[torch.Tensor, tuple[int, int]]:
    """One image (a path, bytes or PIL image) -> ``(patches, (gh, gw))`` for :class:`ImageEncoder`.

    The image is resized so it gives between *min_tokens* and *max_tokens*
    image tokens (each token is one merge x merge block of patches), scaled to
    the encoder's mean and std, repeated over the temporal patch, and cut into
    patches in merge-block order, as the models' own processors do.
    """
    import numpy as np
    from PIL import Image

    p, m, t = int(spec["patch_size"]), int(spec["merge_size"]), int(spec["temporal_patch_size"])
    factor = p * m
    im = _open(image)
    h, w = smart_resize(im.height, im.width, factor, min_tokens * factor * factor, max_tokens * factor * factor)
    im = im.resize((w, h), Image.Resampling.BICUBIC)
    arr = torch.from_numpy(np.asarray(im, dtype=np.float32).copy()) / 255.0          # (H, W, C)
    mean = torch.tensor(spec.get("image_mean", (0.5, 0.5, 0.5)), dtype=torch.float32)
    std = torch.tensor(spec.get("image_std", (0.5, 0.5, 0.5)), dtype=torch.float32)
    arr = ((arr - mean) / std).permute(2, 0, 1)                                         # (C, H, W)
    C = arr.shape[0]
    gh, gw = h // p, w // p
    frames = arr[None].expand(t, C, h, w)                                               # (T, C, H, W)
    x = frames.reshape(t, C, gh // m, m, p, gw // m, m, p).permute(2, 5, 3, 6, 1, 0, 4, 7)
    return x.reshape(gh * gw, C * t * p * p).contiguous(), (gh, gw)


# ---------------------------------------------------------------------------
# The encoder: a tower read from an extracted folder
# ---------------------------------------------------------------------------

class ImageEncoder(nn.Module):
    """An extracted encoder: ``encoder(image)`` -> ``(tokens, out_size)`` image features."""

    def __init__(self, meta: dict[str, Any]) -> None:
        super().__init__()
        self.meta = meta
        family = meta.get("family")
        if family == "qwen":
            self.tower: nn.Module = QwenVisionTower(meta["vision_config"])
        elif family == "lfm3":
            self.tower = Lfm3VisionTower(meta["vision_config"], meta["projector"])
        else:
            raise EncoderError(f"unknown encoder family {family!r}")
        self.out_size = int(self.tower.out_size)  # type: ignore[arg-type]

    @property
    def name(self) -> str:
        return str(self.meta.get("encoder", "?"))

    @property
    def spec(self) -> dict[str, Any]:
        return self.meta["image"]

    def tokens_for(self, grid: tuple[int, int]) -> int:
        m = int(self.spec["merge_size"])
        return (grid[0] // m) * (grid[1] // m)

    def encode(self, patches: torch.Tensor, grid: tuple[int, int]) -> torch.Tensor:
        dev = next(self.parameters()).device
        return self.tower(patches.to(dev), grid)  # type: ignore[operator]

    def forward(self, image: Any, *, max_tokens: int = 256) -> torch.Tensor:
        patches, grid = preprocess(image, self.spec, max_tokens=max_tokens)
        return self.encode(patches, grid)

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def save(self, folder: str | Path) -> Path:
        from safetensors.torch import save_file

        out = Path(folder)
        out.mkdir(parents=True, exist_ok=True)
        (out / ENCODER_FILE).write_text(json.dumps(self.meta, indent=2), encoding="utf-8")
        save_file({k: v.detach().contiguous().cpu() for k, v in self.tower.state_dict().items()},
                  str(out / ENCODER_WEIGHTS), metadata={"format": "pt", "encoder": self.name})
        return out


def read_meta(folder: str | Path) -> dict[str, Any]:
    path = Path(folder) / ENCODER_FILE
    if not path.is_file():
        raise EncoderError(f"{folder} is not an extracted encoder (no {ENCODER_FILE}); "
                           "`hnx image4 get-encoder NAME -o DIR` makes one")
    meta = json.loads(path.read_text(encoding="utf-8"))
    if meta.get("model_type") != ENCODER_TYPE:
        raise EncoderError(f"{path} is not an hnx0xv4ximage encoder")
    return meta


def load(folder: str | Path, *, device: str = "cpu", dtype: torch.dtype | None = torch.float32) -> ImageEncoder:
    """An extracted encoder folder as an :class:`ImageEncoder` (float32 unless *dtype* says otherwise)."""
    from safetensors.torch import load_file

    folder = Path(folder)
    meta = read_meta(folder)
    encoder = ImageEncoder(meta)
    weights = folder / ENCODER_WEIGHTS
    if weights.is_file():
        state = load_file(str(weights), device="cpu")
        missing, unexpected = encoder.tower.load_state_dict(state, strict=False)
        if missing or unexpected:
            raise EncoderError(f"{weights} does not match {ENCODER_FILE}: missing {list(missing)[:5]}, "
                               f"unexpected {list(unexpected)[:5]}")
    if dtype is not None:
        encoder = encoder.to(dtype)
    return encoder.to(device).eval()


# ---------------------------------------------------------------------------
# Download and extract
# ---------------------------------------------------------------------------

_DTYPES = {"F32": 4, "F16": 2, "BF16": 2, "F64": 8, "I64": 8, "I32": 4, "I16": 2, "I8": 1, "U8": 1, "BOOL": 1}


class _Files:
    """Where the files of a model come from: a Hugging Face repo (read by byte range) or a local folder."""

    def __init__(self, repo: str | None = None, folder: str | Path | None = None, *, revision: str | None = None,
                 token: str | None = None) -> None:
        self.repo, self.revision = repo, revision
        self.folder = Path(folder) if folder is not None else None
        self._fs: Any = None
        if repo is not None:
            from huggingface_hub import HfFileSystem

            self._fs = HfFileSystem(token=token or os.environ.get("HF_TOKEN") or None)

    def _path(self, name: str) -> str:
        if self.revision:
            from urllib.parse import quote

            return f"{self.repo}@{quote(self.revision, safe='')}/{name}"
        return f"{self.repo}/{name}"

    def exists(self, name: str) -> bool:
        if self.folder is not None:
            return (self.folder / name).is_file()
        try:
            return bool(self._fs.isfile(self._path(name)))
        except Exception:  # noqa: BLE001 - a missing file, said by returning False
            return False

    def open(self, name: str) -> BinaryIO:
        if self.folder is not None:
            return (self.folder / name).open("rb")
        return self._fs.open(self._path(name), "rb")

    def read_text(self, name: str) -> str:
        with self.open(name) as fh:
            return fh.read().decode("utf-8")


def _header(fh: BinaryIO) -> tuple[dict[str, Any], int]:
    raw = fh.read(8)
    if len(raw) != 8:
        raise EncoderError("not a safetensors file: shorter than its header length")
    (n,) = struct.unpack("<Q", raw)
    if n > 100 * 1024 * 1024:
        raise EncoderError("not a safetensors file: a header over 100 MB")
    return json.loads(fh.read(n).decode("utf-8")), 8 + n


def _canonical(key: str, markers: Sequence[str]) -> str | None:
    """The encoder's own name for a checkpoint tensor, or None when it is not part of the encoder."""
    for marker in markers:
        at = key.find(marker)
        if at >= 0 and (at == 0 or key[at - 1] == "."):
            # Qwen: everything after "visual."; LFM3: keep "vision_tower."/"multi_modal_projector.".
            return key[at + len(marker):] if marker == "visual." else key[at:]
    return None


def _ranges(entries: list[tuple[int, int]], gap: int = 1 << 20) -> list[tuple[int, int]]:
    """Byte ranges merged when they are within *gap* of each other, so one read covers neighbours."""
    merged: list[list[int]] = []
    for start, end in sorted(entries):
        if merged and start - merged[-1][1] <= gap:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return [(a, b) for a, b in merged]


def _write_safetensors(path: Path, tensors: list[tuple[str, str, list[int], Callable[[], bytes]]],
                       metadata: dict[str, str]) -> int:
    """Write (name, dtype, shape, read_bytes) entries as one safetensors file, one tensor at a time."""
    header: dict[str, Any] = {"__metadata__": metadata}
    offset = 0
    for name, dtype, shape, _ in tensors:
        size = math.prod(shape) * _DTYPES[dtype] if shape else _DTYPES[dtype]
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [offset, offset + size]}
        offset += size
    blob = json.dumps(header, separators=(",", ":")).encode("utf-8")
    blob += b" " * (-len(blob) % 8)
    tmp = path.with_suffix(path.suffix + ".part")
    with tmp.open("wb") as out:
        out.write(struct.pack("<Q", len(blob)))
        out.write(blob)
        for name, _, _, read in tensors:
            data = read()
            if len(data) != header[name]["data_offsets"][1] - header[name]["data_offsets"][0]:
                raise EncoderError(f"{name}: read {len(data)} bytes, expected "
                                   f"{header[name]['data_offsets'][1] - header[name]['data_offsets'][0]}")
            out.write(data)
    tmp.replace(path)
    return offset


def _shards(files: _Files) -> dict[str, list[str]] | None:
    """Shard file -> tensor names, from the index; None for a single model.safetensors."""
    if files.exists("model.safetensors.index.json"):
        index = json.loads(files.read_text("model.safetensors.index.json"))
        shards: dict[str, list[str]] = {}
        for key, shard in (index.get("weight_map") or {}).items():
            shards.setdefault(shard, []).append(key)
        return shards
    if files.exists("model.safetensors"):
        return None
    raise EncoderError("no model.safetensors or model.safetensors.index.json there")


def _meta_for(src: EncoderSource, config: dict[str, Any], pre: dict[str, Any]) -> dict[str, Any]:
    vc = dict(config.get("vision_config") or {})
    if not vc:
        raise EncoderError(f"{src.repo}'s config.json has no vision_config: it is not a vision model")
    image = {
        "patch_size": int(vc.get("patch_size", pre.get("patch_size", 16))),
        "merge_size": int(vc.get("spatial_merge_size", pre.get("merge_size", 2))),
        "temporal_patch_size": int(vc.get("temporal_patch_size", pre.get("temporal_patch_size", 2))),
        "image_mean": list(pre.get("image_mean", (0.5, 0.5, 0.5))),
        "image_std": list(pre.get("image_std", (0.5, 0.5, 0.5))),
    }
    meta: dict[str, Any] = {"model_type": ENCODER_TYPE, "encoder": src.name, "family": src.family,
                            "source_repo": src.repo, "vision_config": vc, "image": image}
    if src.family == "lfm3":
        text = config.get("text_config") or {}
        meta["projector"] = {
            "downsample_factor": int(config.get("downsample_factor", image["merge_size"])),
            "projector_hidden_size": int(config["projector_hidden_size"]),
            "projector_bias": bool(config.get("projector_bias", True)),
            "projector_hidden_act": str(config.get("projector_hidden_act", "gelu")),
            "projector_layer_norm_eps": float(config.get("projector_layer_norm_eps", 1e-6)),
            "text_hidden_size": int(text["hidden_size"]),
        }
        meta["out_size"] = meta["projector"]["text_hidden_size"]
    else:
        meta["out_size"] = int(vc["out_hidden_size"])
    return meta


def _preprocessor(files: _Files) -> dict[str, Any]:
    if files.exists("preprocessor_config.json"):
        return json.loads(files.read_text("preprocessor_config.json"))
    if files.exists("processor_config.json"):
        return dict(json.loads(files.read_text("processor_config.json")).get("image_processor") or {})
    return {}


def _extract(files: _Files, src: EncoderSource, output: str | Path, *, revision: str | None,
             progress: Callable[[str], None] | None) -> Path:
    say = progress or (lambda _msg: None)
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    config = json.loads(files.read_text("config.json"))
    pre = _preprocessor(files)
    meta = _meta_for(src, config, pre)
    shards = _shards(files)
    names = ["model.safetensors"] if shards is None else sorted(
        shard for shard, keys in shards.items() if any(_canonical(k, src.markers) for k in keys))
    if not names:
        raise EncoderError(f"{src.repo} has no {' or '.join(src.markers)} tensors: no vision encoder in it")
    entries: list[tuple[str, str, list[int], Callable[[], bytes]]] = []
    handles: list[BinaryIO] = []
    total = 0
    try:
        for shard in names:
            fh = files.open(shard)
            handles.append(fh)
            header, base = _header(fh)
            wanted = []
            for key, info in header.items():
                if key == "__metadata__":
                    continue
                name = _canonical(key, src.markers)
                if name is not None:
                    start, end = info["data_offsets"]
                    wanted.append((name, info["dtype"], list(info["shape"]), base + start, base + end))
            if not wanted:
                continue
            spans = _ranges([(a, b) for *_, a, b in wanted])
            cache: dict[tuple[int, int], bytes] = {}

            def read(a: int, b: int, fh: BinaryIO = fh, spans: list[tuple[int, int]] = spans,
                     cache: dict[tuple[int, int], bytes] = cache) -> bytes:
                for span in spans:
                    if span[0] <= a and b <= span[1]:
                        if span not in cache:
                            cache.clear()       # spans are read in order: keep one in memory at a time
                            fh.seek(span[0])
                            cache[span] = fh.read(span[1] - span[0])
                        return cache[span][a - span[0]: b - span[0]]
                raise AssertionError("byte range outside every span")

            for name, dtype, shape, a, b in sorted(wanted, key=lambda w: w[3]):
                if dtype not in _DTYPES:
                    raise EncoderError(f"{shard}: {name} is {dtype}, which hnx0xv4ximage does not read "
                                       "(an FP8 repo: use the BF16 one)")
                entries.append((name, dtype, shape, lambda a=a, b=b, read=read: read(a, b)))
                total += b - a
            say(f"{shard}: {len(wanted)} encoder tensors, {total / 1e6:.0f} MB so far")
        if not entries:
            raise EncoderError(f"{src.repo} has no {' or '.join(src.markers)} tensors: no vision encoder in it")
        meta["revision"] = revision or "main"
        meta["tensors"] = len(entries)
        _write_safetensors(out / ENCODER_WEIGHTS, entries, {"format": "pt", "encoder": src.name,
                                                            "source_repo": src.repo})
    finally:
        for fh in handles:
            fh.close()
    (out / ENCODER_FILE).write_text(json.dumps(meta, indent=2), encoding="utf-8")
    for extra in ("preprocessor_config.json", "LICENSE"):
        if files.exists(extra):
            with files.open(extra) as fh, (out / extra).open("wb") as dst:
                shutil.copyfileobj(fh, dst)
    load(out)  # the weights must fit the tower; a mismatch is an error now, not at fuse time
    say(f"wrote {out} ({total / 1e6:.0f} MB, {len(entries)} tensors)")
    return out


def download(name: str, output: str | Path, *, repo: str | None = None, revision: str | None = None,
             token: str | None = None, progress: Callable[[str], None] | None = None) -> Path:
    """Fetch encoder *name* (``qwen3.8``, ``qwen4`` or ``lfm3``) from Hugging Face into *output*.

    Only the encoder's bytes are downloaded. *repo* picks another repo of the
    same family (another Qwen3.8 or Qwen4 size, an FP16 copy, a mirror);
    *revision* pins a branch, tag or commit; *token* (or ``HF_TOKEN``) is for
    gated repos.
    """
    src = source(name)
    if repo:
        src = EncoderSource(src.name, src.family, repo, src.markers, src.about)
    return _extract(_Files(src.repo, revision=revision, token=token), src, output, revision=revision,
                    progress=progress)


def extract(folder: str | Path, name: str, output: str | Path, *,
            progress: Callable[[str], None] | None = None) -> Path:
    """Extract encoder *name* from a model folder already on disk (config.json and its safetensors)."""
    src = source(name)
    folder = Path(folder)
    if not (folder / "config.json").is_file():
        raise EncoderError(f"{folder} has no config.json")
    return _extract(_Files(folder=folder), src, output, revision="local", progress=progress)


def describe() -> Iterable[dict[str, str]]:
    for src in ENCODERS.values():
        yield {"name": src.name, "repo": src.repo, "about": src.about}
