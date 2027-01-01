"""hypernix.models.hypervox — hyperVox: a 1.175M-parameter text-to-speech family.

New in 0.73.4.dev3, experimental. Architecture only: the weights are not
trained yet and nothing here claims a quality level.

hyperVox turns text into a 22.05 kHz waveform with one small, fully
non-autoregressive model. It is meant to train end to end on one GTX 1080
(8 GB, Pascal: fp32, no tensor cores) on the open female-voice speech sets in
:data:`DATASETS`.

The inference path, text → waveform, is 1,175,000 parameters (±0.5%) in the
``1m`` preset::

    characters ─► TextEncoder ─► DurationPredictor ─► length regulator
                     (FFT blocks)                          │
                                                           ▼
    waveform ◄─ iSTFT ◄─ Vocoder (ConvNeXt) ◄─ log-mel ◄─ MelDecoder (FFT blocks)

* **Text.** Characters, not phonemes, so no espeak (GPL) or other G2P
  dependency: :class:`HyperVoxTokenizer` normalises Unicode, lower-cases and
  spells out integers.
* **Acoustic model.** A FastSpeech-style encoder and decoder of feed-forward
  Transformer blocks (self-attention and a convolutional FFN), with a
  convolutional duration predictor between them.
* **Vocoder.** A Vocos-style generator. ConvNeXt blocks predict STFT
  magnitude and phase at the mel frame rate, and an inverse STFT makes the
  waveform. It does no upsampling, so it is far cheaper than a
  HiFi-GAN-style generator of the same size.
* **Alignment** is learned, with no external aligner. A training-only
  :class:`Aligner` scores every (mel frame, character) pair, the forward-sum
  (CTC) loss trains it, and monotonic alignment search (:func:`maximum_path`)
  turns it into the hard durations that train the duration predictor
  (RAD-TTS / One-TTS-Alignment style).

Training-only parts that are **not** part of the 1.175M: the :class:`Aligner`
(it lives in the model, so a checkpoint resumes, but synthesis never runs it)
and the GAN :class:`Discriminator` for the vocoder (a separate module).
:meth:`HyperVoxModel.param_report` lists them all.

Loss functions are here too (:func:`acoustic_losses`, :func:`vocoder_losses`,
:func:`discriminator_loss`), so a training loop only has to batch data and
step optimisers.
"""
from __future__ import annotations

import json
import math
import re
import unicodedata
from dataclasses import asdict, dataclass, field, fields, replace
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..audio.features import MelConfig, mel_filterbank

__all__ = [
    "ARCH",
    "DATASETS",
    "PRESETS",
    "TARGET_PARAMS",
    "PRESET_TARGETS",
    "HyperVoxConfig",
    "HyperVoxTokenizer",
    "HyperVoxModel",
    "MelSpectrogram",
    "TextEncoder",
    "DurationPredictor",
    "MelDecoder",
    "Vocoder",
    "Aligner",
    "Discriminator",
    "maximum_path",
    "pitch_track",
    "VarianceAdaptor",
    "beta_binomial_prior",
    "prior_batch",
    "acoustic_losses",
    "vocoder_losses",
    "discriminator_loss",
    "preset",
    "merge_voices",
    "swap_vocoder",
]

ARCH = "hypervox"
TARGET_PARAMS = 1_175_000

#: Open, non-gated female-voice TTS sets on the Hugging Face Hub, with the
#: licence on each dataset card as of 2026-12-30. Check the card again before
#: training. Multi-speaker sets must be filtered to their female speakers
#: (LibriTTS-R ships ``speakers.tsv``/``SPEAKERS.txt`` with a gender column).
#: CC BY 4.0 needs attribution in the model card.
DATASETS: tuple[dict[str, str], ...] = (
    {"repo": "keithito/lj_speech", "license": "Unlicense (public domain)", "rate": "22050",
     "note": "one female speaker, about 24 h; the natural first stage"},
    {"repo": "mythicinfinity/libritts_r", "license": "CC BY 4.0", "rate": "24000",
     "note": "multi-speaker; keep speakers marked F"},
    {"repo": "MikhailT/hifi-tts", "license": "CC BY 4.0", "rate": "44100",
     "note": "multi-speaker; keep the female speakers"},
)


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

@dataclass
class HyperVoxConfig:
    # audio
    sample_rate: int = 22050
    n_fft: int = 1024
    hop_length: int = 256
    win_length: int = 1024
    n_mels: int = 80
    f_min: float = 0.0
    f_max: float = 8000.0
    # text
    vocab_size: int = 0                 # 0: taken from HyperVoxTokenizer
    n_speakers: int = 1                 # >1 adds a speaker embedding (several female voices)
    # acoustic model
    d_model: int = 96
    n_heads: int = 2
    ffn_hidden: int = 192
    ffn_kernel: int = 3
    n_enc_layers: int = 3
    n_dec_layers: int = 3
    # looped: the encoder's and the decoder's blocks run ``loops`` times with the same weights, each
    # pass told which it is by a learned loop embedding; more depth for no more parameters
    loops: int = 1
    dur_hidden: int = 96
    dur_kernel: int = 3
    # pitch + energy (FastPitch / FastSpeech 2 style): per-character predictors whose values are fed
    # back into the encoder output, so the decoder is told the intonation instead of guessing it.
    # Off by default so configs saved before 0.73.4.dev3 load unchanged; both presets turn it on.
    variance: bool = False
    var_hidden: int = 64
    var_kernel: int = 3
    f0_min: float = 65.0
    f0_max: float = 800.0
    dropout: float = 0.1
    # vocoder
    voc_dim: int = 128
    voc_hidden: int = 296
    voc_layers: int = 3
    voc_kernel: int = 7
    # training-only aligner
    align_dim: int = 80
    align_temperature: float = 0.0005
    name: str = "hypervox-custom"
    arch: str = field(default=ARCH)

    def __post_init__(self) -> None:
        self.arch = ARCH
        if not self.vocab_size:
            self.vocab_size = len(HyperVoxTokenizer.SYMBOLS)
        if self.d_model % self.n_heads:
            raise ValueError("d_model must be divisible by n_heads")
        if self.n_fft < self.win_length:
            raise ValueError("n_fft must be at least win_length")
        if self.n_speakers < 1:
            raise ValueError("n_speakers must be at least 1")
        for name in ("n_enc_layers", "n_dec_layers", "voc_layers", "loops"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be at least 1")

    def mel_config(self) -> MelConfig:
        return MelConfig(sample_rate=self.sample_rate, frame_length=self.win_length, hop_length=self.hop_length,
                         n_fft=self.n_fft, n_mels=self.n_mels, f_min=self.f_min, f_max=self.f_max)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> HyperVoxConfig:
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in known})

    def approx_params(self) -> int:
        with torch.device("meta"):
            return HyperVoxModel(self).num_params()


PRESETS: dict[str, dict[str, Any]] = {
    # 1.175M inference parameters (1,175,453), with pitch and energy; fp32 on a GTX 1080.
    "1m": dict(variance=True, var_hidden=80, voc_hidden=280, ffn_hidden=160),
    # hyperVox-mini: 562,869 inference parameters (target 563.5K), with pitch and energy.
    "mini": dict(d_model=64, ffn_hidden=128, n_enc_layers=2, n_dec_layers=3, dur_hidden=64,
                 variance=True, var_hidden=48, voc_dim=80, voc_hidden=240, voc_layers=3),
    # hyperVox-plus: 4.125 x mini's 563.5K plus 137.5K = 2,461,938 (2,463,077 here), looped: 2 encoder and
    # 3 decoder blocks each run twice with shared weights (effective depth 4 + 6).
    "plus": dict(d_model=128, n_heads=4, ffn_hidden=384, n_enc_layers=2, n_dec_layers=3, loops=2, dur_hidden=128,
                 variance=True, var_hidden=128, voc_dim=176, voc_hidden=512, voc_layers=3),
}
#: Inference-parameter target of each preset.
PRESET_TARGETS: dict[str, int] = {"1m": 1_175_000, "mini": 563_500, "plus": round(4.125 * 563_500 + 137_500)}


def preset(name: str, **changes: Any) -> HyperVoxConfig:
    key = name.lower()
    if key not in PRESETS:
        raise ValueError(f"Unknown hyperVox preset {name!r}. Choose: {', '.join(PRESETS)}")
    return HyperVoxConfig(**{"name": f"hypervox-{key}", **PRESETS[key], **changes})


# ---------------------------------------------------------------------------
# Text front end
# ---------------------------------------------------------------------------

_ONES = ("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen "
         "sixteen seventeen eighteen nineteen").split()
_TENS = "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()


def _number_words(n: int) -> str:
    if n < 20:
        return _ONES[n]
    if n < 100:
        return _TENS[n // 10] + ("" if n % 10 == 0 else " " + _ONES[n % 10])
    if n < 1000:
        rest = n % 100
        return _ONES[n // 100] + " hundred" + ("" if rest == 0 else " " + _number_words(rest))
    for size, word in ((10 ** 9, "billion"), (10 ** 6, "million"), (1000, "thousand")):
        if n >= size:
            rest = n % size
            return _number_words(n // size) + " " + word + ("" if rest == 0 else " " + _number_words(rest))
    raise AssertionError("unreachable")


class HyperVoxTokenizer:
    """Character tokenizer: id 0 is padding, id 1 unknown."""

    SYMBOLS: tuple[str, ...] = ("<pad>", "<unk>") + tuple(" abcdefghijklmnopqrstuvwxyz'.,!?;:-\"()")
    _index = {s: i for i, s in enumerate(SYMBOLS)}

    @staticmethod
    def normalize(text: str) -> str:
        text = unicodedata.normalize("NFKD", text)
        text = "".join(c for c in text if not unicodedata.combining(c))
        text = text.replace("\u2019", "'").replace("\u2018", "'").replace("\u201c", '"').replace("\u201d", '"')
        text = text.replace("&", " and ").replace("%", " percent")
        text = re.sub(r"(?<=\d),(?=\d{3}\b)", "", text)
        text = re.sub(r"\d{1,12}", lambda m: " " + _number_words(int(m.group())) + " ", text)
        text = text.lower().replace("\u2014", ", ").replace("\u2013", "-")
        text = "".join(c if c in HyperVoxTokenizer._index else " " for c in text)
        text = re.sub(r"\s+([.,!?;:])", r"\1", text)
        return re.sub(r"\s+", " ", text).strip()

    def encode(self, text: str) -> list[int]:
        return [self._index.get(c, 1) for c in self.normalize(text)]

    def decode(self, ids: list[int]) -> str:
        return "".join(self.SYMBOLS[i] for i in ids if i > 1)

    def __len__(self) -> int:
        return len(self.SYMBOLS)


# ---------------------------------------------------------------------------
# Features
# ---------------------------------------------------------------------------

class MelSpectrogram(nn.Module):
    """Log-mel frames on the GPU, with the same HTK filterbank as :mod:`hypernix.audio.features`.

    One definition serves the targets, the vocoder input and the vocoder's mel
    loss, so all three see the same spectrum.
    """

    fb: torch.Tensor
    window: torch.Tensor

    def __init__(self, cfg: HyperVoxConfig) -> None:
        super().__init__()
        self.n_fft, self.hop, self.win = cfg.n_fft, cfg.hop_length, cfg.win_length
        self.register_buffer("fb", torch.tensor(mel_filterbank(cfg.mel_config()), dtype=torch.float32),
                             persistent=False)
        self.register_buffer("window", torch.hann_window(cfg.win_length), persistent=False)

    def forward(self, wav: torch.Tensor) -> torch.Tensor:
        """``(B, T)`` samples → ``(B, n_mels, T // hop + 1)`` natural-log mel."""
        spec = torch.stft(wav.float(), self.n_fft, self.hop, self.win, self.window, center=True,
                          return_complex=True).abs()
        return torch.log(torch.clamp(self.fb @ spec, min=1e-5))


# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------

def _mask(lengths: torch.Tensor, max_len: int | None = None) -> torch.Tensor:
    """True at real positions: ``(B, T)``."""
    max_len = int(lengths.max()) if max_len is None else max_len
    return torch.arange(max_len, device=lengths.device)[None, :] < lengths[:, None]


def _sinusoid(length: int, dim: int, device: torch.device) -> torch.Tensor:
    pos = torch.arange(length, device=device, dtype=torch.float32)[:, None]
    div = torch.exp(torch.arange(0, dim, 2, device=device, dtype=torch.float32) * (-math.log(10000.0) / dim))
    pe = torch.zeros(length, dim, device=device)
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div)[:, : dim // 2]
    return pe


class SelfAttention(nn.Module):
    """Multi-head self-attention with a key padding mask. Written out, so torch 1.13 runs it."""

    def __init__(self, d: int, heads: int, dropout: float) -> None:
        super().__init__()
        self.heads = heads
        self.qkv = nn.Linear(d, 3 * d)
        self.out = nn.Linear(d, d)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        q, k, v = self.qkv(x).view(B, T, 3, self.heads, D // self.heads).permute(2, 0, 3, 1, 4)
        scores = (q @ k.transpose(-1, -2)) / math.sqrt(D // self.heads)
        scores = scores.masked_fill(~mask[:, None, None, :], torch.finfo(scores.dtype).min)
        y = self.drop(scores.softmax(-1)) @ v
        return self.out(y.transpose(1, 2).reshape(B, T, D))


class FFTBlock(nn.Module):
    """FastSpeech feed-forward Transformer block, pre-norm: attention, then a conv FFN."""

    def __init__(self, d: int, heads: int, hidden: int, kernel: int, dropout: float) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d)
        self.attn = SelfAttention(d, heads, dropout)
        self.norm2 = nn.LayerNorm(d)
        self.conv1 = nn.Conv1d(d, hidden, kernel, padding=kernel // 2)
        self.conv2 = nn.Conv1d(hidden, d, 1)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        m = mask[..., None].to(x.dtype)
        x = x + self.drop(self.attn(self.norm1(x), mask))
        h = (self.norm2(x) * m).transpose(1, 2)
        h = self.conv2(self.drop(F.gelu(self.conv1(h)))).transpose(1, 2)
        return (x + self.drop(h)) * m


class _Loops(nn.Module):
    """Runs a stack of blocks ``cfg.loops`` times with shared weights (``loops=1``: once, no parameters)."""

    def __init__(self, cfg: HyperVoxConfig) -> None:
        super().__init__()
        self.n = cfg.loops
        self.embed = nn.Parameter(torch.randn(cfg.loops, cfg.d_model) * 0.02) if cfg.loops > 1 else None

    def forward(self, blocks: nn.ModuleList, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        m = mask[..., None].to(x.dtype)
        for i in range(self.n):
            if self.embed is not None:
                x = (x + self.embed[i]) * m
            for block in blocks:
                x = block(x, mask)
        return x


class TextEncoder(nn.Module):
    def __init__(self, cfg: HyperVoxConfig) -> None:
        super().__init__()
        self.embed = nn.Embedding(cfg.vocab_size, cfg.d_model, padding_idx=0)
        self.blocks = nn.ModuleList(FFTBlock(cfg.d_model, cfg.n_heads, cfg.ffn_hidden, cfg.ffn_kernel, cfg.dropout)
                                    for _ in range(cfg.n_enc_layers))
        self.loops = _Loops(cfg)
        self.norm = nn.LayerNorm(cfg.d_model)
        self.scale = math.sqrt(cfg.d_model)

    def forward(self, tokens: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns (encoded ``(B, T, D)``, raw embeddings ``(B, T, D)`` for the aligner)."""
        emb = self.embed(tokens)
        x = emb * self.scale + _sinusoid(tokens.shape[1], emb.shape[-1], tokens.device)
        x = self.loops(self.blocks, x, mask)
        return self.norm(x) * mask[..., None], emb


class DurationPredictor(nn.Module):
    """Two conv layers → ``log(1 + frames)`` per character."""

    def __init__(self, cfg: HyperVoxConfig) -> None:
        super().__init__()
        k, h = cfg.dur_kernel, cfg.dur_hidden
        self.conv1 = nn.Conv1d(cfg.d_model, h, k, padding=k // 2)
        self.norm1 = nn.LayerNorm(h)
        self.conv2 = nn.Conv1d(h, h, k, padding=k // 2)
        self.norm2 = nn.LayerNorm(h)
        self.proj = nn.Linear(h, 1)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        m = mask[..., None].to(x.dtype)
        h = self.drop(self.norm1(F.relu(self.conv1((x * m).transpose(1, 2)).transpose(1, 2))))
        h = self.drop(self.norm2(F.relu(self.conv2((h * m).transpose(1, 2)).transpose(1, 2))))
        return self.proj(h).squeeze(-1) * mask


#: log-F0 and frame-energy normalisation: centred near a female voice (220 Hz) and a mid-loud frame.
_LF0_MEAN, _LF0_STD = 5.4, 0.3
_EN_MEAN, _EN_STD = -5.0, 2.0


@torch.no_grad()
def pitch_track(wav: torch.Tensor, cfg: HyperVoxConfig, threshold: float = 0.25) -> torch.Tensor:
    """F0 in Hz per mel frame, 0 where unvoiced: ``(B, T)`` samples → ``(B, T // hop + 1)``.

    YIN (de Cheveigné & Kawahara, 2002) on the GPU: the cumulative-mean-normalised difference
    function from an FFT autocorrelation, the *first* lag under ``threshold`` (which avoids
    octave-down errors), refined to its local minimum. Frames line up with :class:`MelSpectrogram`.
    """
    w, hop, sr = cfg.win_length, cfg.hop_length, cfg.sample_rate
    x = F.pad(wav.float()[:, None, :], (w // 2, w // 2), mode="reflect")[:, 0]
    frames = x.unfold(-1, w, hop)                                    # B, T, W
    frames = frames - frames.mean(-1, keepdim=True)
    spec = torch.fft.rfft(frames, n=2 * w)
    r = torch.fft.irfft(spec.real ** 2 + spec.imag ** 2, n=2 * w)[..., : w // 2 + 1]
    d = (2 * (r[..., :1] - r)).clamp_min(0)                          # difference function
    tau = torch.arange(d.shape[-1], device=d.device, dtype=d.dtype)
    cmnd = d * tau / d.cumsum(-1).clamp_min(1e-8)
    cmnd[..., 0] = 1.0
    lo, hi = max(2, int(sr / cfg.f0_max)), min(d.shape[-1] - 1, int(sr / cfg.f0_min))
    band = cmnd[..., lo: hi + 1]
    below = band < threshold
    first = below.float().argmax(-1)                                 # first dip under the threshold
    lags = torch.arange(band.shape[-1], device=d.device)
    window = (lags >= first[..., None]) & (lags <= (first[..., None] * 1.5 + 2))
    best = torch.where(window, band, torch.full_like(band, 9.0)).argmin(-1) + lo
    voiced = below.any(-1) & (frames.pow(2).mean(-1) > 1e-6)
    return torch.where(voiced, sr / best.float(), torch.zeros_like(best, dtype=torch.float32))


def _token_average(hard: torch.Tensor, frames: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """Mean of ``frames`` ``(B, T_mel)`` over each character's frames where ``valid``; 0 where none."""
    w = valid.to(frames.dtype)
    total = (hard * (frames * w)[..., None]).sum(1)
    count = (hard * w[..., None]).sum(1)
    return torch.where(count > 0, total / count.clamp_min(1e-8), torch.zeros_like(total))


class VariancePredictor(nn.Module):
    """Two conv layers → one value per character (pitch or energy, normalised)."""

    def __init__(self, cfg: HyperVoxConfig) -> None:
        super().__init__()
        k, h = cfg.var_kernel, cfg.var_hidden
        self.conv1 = nn.Conv1d(cfg.d_model, h, k, padding=k // 2)
        self.norm1 = nn.LayerNorm(h)
        self.conv2 = nn.Conv1d(h, h, k, padding=k // 2)
        self.norm2 = nn.LayerNorm(h)
        self.proj = nn.Linear(h, 1)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        m = mask[..., None].to(x.dtype)
        h = self.drop(self.norm1(F.relu(self.conv1((x * m).transpose(1, 2)).transpose(1, 2))))
        h = self.drop(self.norm2(F.relu(self.conv2((h * m).transpose(1, 2)).transpose(1, 2))))
        return self.proj(h).squeeze(-1) * mask


class VarianceAdaptor(nn.Module):
    """Pitch and energy per character: predicted from the encoder, embedded and added back to it."""

    def __init__(self, cfg: HyperVoxConfig) -> None:
        super().__init__()
        self.pitch = VariancePredictor(cfg)
        self.energy = VariancePredictor(cfg)
        self.pitch_embed = nn.Conv1d(1, cfg.d_model, 3, padding=1)
        self.energy_embed = nn.Conv1d(1, cfg.d_model, 3, padding=1)

    def forward(self, enc: torch.Tensor, mask: torch.Tensor, pitch: torch.Tensor | None = None,
                energy: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns (encoder output with pitch and energy added, predicted pitch, predicted energy).

        Training passes the measured per-character values (teacher forcing); synthesis leaves them
        ``None`` and the predictions are used.
        """
        p_pred, e_pred = self.pitch(enc, mask), self.energy(enc, mask)
        p = p_pred if pitch is None else pitch
        e = e_pred if energy is None else energy
        add = self.pitch_embed(p[:, None, :]) + self.energy_embed(e[:, None, :])
        return (enc + add.transpose(1, 2)) * mask[..., None], p_pred, e_pred


class MelDecoder(nn.Module):
    def __init__(self, cfg: HyperVoxConfig) -> None:
        super().__init__()
        self.blocks = nn.ModuleList(FFTBlock(cfg.d_model, cfg.n_heads, cfg.ffn_hidden, cfg.ffn_kernel, cfg.dropout)
                                    for _ in range(cfg.n_dec_layers))
        self.loops = _Loops(cfg)
        self.norm = nn.LayerNorm(cfg.d_model)
        self.proj = nn.Linear(cfg.d_model, cfg.n_mels)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """``(B, T_mel, D)`` → ``(B, n_mels, T_mel)`` log-mel."""
        x = x + _sinusoid(x.shape[1], x.shape[-1], x.device)
        x = self.loops(self.blocks, x, mask)
        return (self.proj(self.norm(x)) * mask[..., None]).transpose(1, 2)


class _ConvNeXt(nn.Module):
    def __init__(self, dim: int, hidden: int, kernel: int, scale: float) -> None:
        super().__init__()
        self.dw = nn.Conv1d(dim, dim, kernel, padding=kernel // 2, groups=dim)
        self.norm = nn.LayerNorm(dim)
        self.pw1 = nn.Linear(dim, hidden)
        self.pw2 = nn.Linear(hidden, dim)
        self.gamma = nn.Parameter(torch.full((dim,), scale))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(self.dw(x).transpose(1, 2))
        h = self.gamma * self.pw2(F.gelu(self.pw1(h)))
        return x + h.transpose(1, 2)


class Vocoder(nn.Module):
    """Vocos-style: ConvNeXt at frame rate predicts STFT magnitude and phase, then an inverse STFT."""

    window: torch.Tensor

    def __init__(self, cfg: HyperVoxConfig) -> None:
        super().__init__()
        self.n_fft, self.hop, self.win = cfg.n_fft, cfg.hop_length, cfg.win_length
        self.inp = nn.Conv1d(cfg.n_mels, cfg.voc_dim, cfg.voc_kernel, padding=cfg.voc_kernel // 2)
        self.norm_in = nn.LayerNorm(cfg.voc_dim)
        self.blocks = nn.ModuleList(_ConvNeXt(cfg.voc_dim, cfg.voc_hidden, cfg.voc_kernel, 1.0 / cfg.voc_layers)
                                    for _ in range(cfg.voc_layers))
        self.norm_out = nn.LayerNorm(cfg.voc_dim)
        self.head = nn.Linear(cfg.voc_dim, cfg.n_fft + 2)
        self.register_buffer("window", torch.hann_window(cfg.win_length), persistent=False)

    def forward(self, mel: torch.Tensor) -> torch.Tensor:
        """``(B, n_mels, T)`` → ``(B, (T - 1) * hop)`` waveform in [-1, 1]-ish."""
        x = self.norm_in(self.inp(mel).transpose(1, 2)).transpose(1, 2)
        for block in self.blocks:
            x = block(x)
        mag, phase = self.head(self.norm_out(x.transpose(1, 2))).transpose(1, 2).chunk(2, dim=1)
        mag = torch.exp(mag).clamp(max=100.0)
        spec = torch.complex(mag * torch.cos(phase), mag * torch.sin(phase))
        return torch.istft(spec, self.n_fft, self.hop, self.win, self.window, center=True)


# ---------------------------------------------------------------------------
# Alignment (training only)
# ---------------------------------------------------------------------------

class Aligner(nn.Module):
    """Scores (mel frame, character) pairs: ``-temperature · ‖q − k‖²`` (RAD-TTS)."""

    def __init__(self, cfg: HyperVoxConfig) -> None:
        super().__init__()
        a = cfg.align_dim
        self.temperature = cfg.align_temperature
        self.key = nn.Sequential(nn.Conv1d(cfg.d_model, 2 * cfg.d_model, 3, padding=1), nn.ReLU(),
                                 nn.Conv1d(2 * cfg.d_model, a, 1))
        self.query = nn.Sequential(nn.Conv1d(cfg.n_mels, 2 * cfg.n_mels, 3, padding=1), nn.ReLU(),
                                   nn.Conv1d(2 * cfg.n_mels, cfg.n_mels, 1), nn.ReLU(),
                                   nn.Conv1d(cfg.n_mels, a, 1))

    def forward(self, text_emb: torch.Tensor, mel: torch.Tensor, text_mask: torch.Tensor,
                prior: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns (soft attention, log scores), each ``(B, T_mel, T_text)``."""
        k = self.key(text_emb.transpose(1, 2))           # B, a, T_text
        q = self.query(mel)                               # B, a, T_mel
        # ‖q‖² + ‖k‖² − 2qk: never materialises the (B, a, T_mel, T_text) difference tensor
        dist = (q.pow(2).sum(1)[:, :, None] + k.pow(2).sum(1)[:, None, :]
                - 2 * q.transpose(1, 2) @ k).clamp_min(0)
        logits = -self.temperature * dist
        if prior is not None:
            logits = F.log_softmax(logits, dim=-1) + torch.log(prior + 1e-8)
        logits = logits.masked_fill(~text_mask[:, None, :], -1e4)
        return logits.softmax(-1), logits


def beta_binomial_prior(text_len: int, mel_len: int, scale: float = 1.0) -> torch.Tensor:
    """``(mel_len, text_len)`` near-diagonal prior that speeds up early alignment learning."""
    k = torch.arange(text_len, dtype=torch.float64)[None, :]
    i = torch.arange(1, mel_len + 1, dtype=torch.float64)[:, None]
    n = float(text_len - 1)
    a, b = scale * i, scale * (mel_len + 1 - i)
    lg = torch.lgamma
    log_p = (math.lgamma(n + 1) - lg(k + 1) - lg(n - k + 1) + lg(k + a) + lg(n - k + b) - lg(n + a + b)
             - lg(a) - lg(b) + lg(a + b))
    return log_p.exp().float()


def prior_batch(text_lens: torch.Tensor, mel_lens: torch.Tensor, max_mel: int, max_text: int) -> torch.Tensor:
    """Padded ``(B, max_mel, max_text)`` stack of :func:`beta_binomial_prior`, zero outside each sample."""
    out = torch.zeros(len(text_lens), max_mel, max_text)
    for b, (tl, ml) in enumerate(zip(text_lens.tolist(), mel_lens.tolist(), strict=True)):
        out[b, :ml, :tl] = beta_binomial_prior(int(tl), int(ml))
    return out


@torch.no_grad()
def maximum_path(log_p: torch.Tensor, text_lens: torch.Tensor, mel_lens: torch.Tensor) -> torch.Tensor:
    """Monotonic alignment search (Glow-TTS): the best monotonic path, one character per frame.

    ``log_p`` is ``(B, T_mel, T_text)``; returns a 0/1 tensor of the same shape and device
    in which every real frame has exactly one character and every real
    character at least one frame (when ``mel_len >= text_len``).

    The search is a sequential sweep over frames with tiny per-frame work, so it
    runs in NumPy on the CPU for the whole batch at once: on a GTX 1080 the same
    sweep as GPU kernels spent most of a training step on launch overhead
    (0.47 s against 0.034 s in NumPy for 16 eight-second clips; a whole acoustic and
    vocoder step went from 1.10 s to 0.20 s).
    """
    B, Tm, Tt = log_p.shape
    lp = log_p.detach().float().cpu().numpy()
    tl = text_lens.detach().cpu().numpy().astype(np.int64)[:, None, None]
    ml = mel_lens.detach().cpu().numpy().astype(np.int64)[:, None, None]
    xs = np.arange(Tt)[None, None, :]
    ys = np.arange(Tm)[None, :, None]
    # frame y can only hold characters max(0, tl + y - ml) .. y
    valid = (xs <= ys) & (xs >= tl + ys - ml) & (xs < tl) & (ys < ml)
    neg = np.float32(-np.inf)
    value = np.full((B, Tm, Tt), neg, dtype=np.float32)
    value[:, 0] = np.where(valid[:, 0] & (xs[:, 0] == 0), lp[:, 0], neg)
    edge = np.full((B, 1), neg, dtype=np.float32)
    for y in range(1, Tm):
        prev = value[:, y - 1]
        best = np.maximum(prev, np.concatenate([edge, prev[:, :-1]], axis=1))
        value[:, y] = np.where(valid[:, y], lp[:, y] + best, neg)
    path = np.zeros((B, Tm, Tt), dtype=np.float32)
    rows = np.arange(B)
    lens = ml[:, 0, 0]
    x = np.maximum(tl[:, 0, 0] - 1, 0)
    for y in range(Tm - 1, -1, -1):
        active = y < lens
        path[rows[active], y, x[active]] = 1
        if y > 0:
            stay = value[rows, y - 1, x]
            move = value[rows, y - 1, np.maximum(x - 1, 0)]
            x = x - (active & (x > 0) & ((x == y) | (stay < move)))
    return torch.from_numpy(path).to(device=log_p.device, dtype=log_p.dtype)


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

def _regulate(x: torch.Tensor, durations: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Repeat each character's vector ``durations`` times: ``(B, T_mel, D)`` and frame lengths."""
    lens = durations.sum(1).long()
    T = max(int(lens.max()), 1)
    out = x.new_zeros(x.shape[0], T, x.shape[-1])
    for b in range(x.shape[0]):
        rep = torch.repeat_interleave(x[b], durations[b].long(), dim=0)
        out[b, : rep.shape[0]] = rep
    return out, lens


class HyperVoxModel(nn.Module):
    """hyperVox text-to-speech. :meth:`synthesize` runs text → waveform; :meth:`forward` is the training pass."""

    INFERENCE_PARTS = ("encoder", "speaker", "duration", "variance", "decoder", "vocoder")

    def __init__(self, cfg: HyperVoxConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.encoder = TextEncoder(cfg)
        self.speaker = nn.Embedding(cfg.n_speakers, cfg.d_model) if cfg.n_speakers > 1 else None
        self.duration = DurationPredictor(cfg)
        self.variance = VarianceAdaptor(cfg) if cfg.variance else None
        self.decoder = MelDecoder(cfg)
        self.vocoder = Vocoder(cfg)
        self.aligner = Aligner(cfg)
        if self.speaker is not None:
            nn.init.normal_(self.speaker.weight, std=0.02)

    # -- parameter accounting ------------------------------------------------

    def num_params(self, inference: bool = True) -> int:
        parts = self.INFERENCE_PARTS if inference else (*self.INFERENCE_PARTS, "aligner")
        return sum(p.numel() for name in parts if getattr(self, name) is not None
                   for p in getattr(self, name).parameters())

    def param_report(self) -> dict[str, int]:
        out = {name: sum(p.numel() for p in getattr(self, name).parameters())
               for name in (*self.INFERENCE_PARTS, "aligner") if getattr(self, name) is not None}
        out["inference_total"] = self.num_params(True)
        out["training_total"] = self.num_params(False)
        return out

    # -- passes ----------------------------------------------------------------

    def _encode(self, tokens: torch.Tensor, text_lens: torch.Tensor,
                speakers: torch.Tensor | None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mask = _mask(text_lens, tokens.shape[1])
        enc, emb = self.encoder(tokens, mask)
        if self.speaker is not None:
            spk = self.speaker(speakers if speakers is not None else tokens.new_zeros(tokens.shape[0]))
            enc = (enc + spk[:, None, :]) * mask[..., None]
        return enc, emb, mask

    def forward(self, tokens: torch.Tensor, text_lens: torch.Tensor, mel: torch.Tensor, mel_lens: torch.Tensor,
                speakers: torch.Tensor | None = None, prior: torch.Tensor | None = None,
                f0: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        """Training pass on ground-truth mels ``(B, n_mels, T_mel)``. Durations come from the aligner.

        With ``variance`` on, ``f0`` is the frame pitch from :func:`pitch_track` (0 = unvoiced); the
        per-character pitch and energy targets are averaged over each character's aligned frames.
        """
        enc, emb, text_mask = self._encode(tokens, text_lens, speakers)
        soft, logits = self.aligner(emb, mel, text_mask, prior)
        mel_mask = _mask(mel_lens, mel.shape[-1])
        soft = soft * mel_mask[..., None]
        hard = maximum_path(torch.log(soft.clamp_min(1e-8)), text_lens, mel_lens).to(soft.dtype)
        durations = hard.sum(1)                                        # B, T_text
        log_dur_pred = self.duration(enc, text_mask)
        extra: dict[str, torch.Tensor] = {}
        if self.variance is not None:
            if f0 is None:
                raise ValueError("this hyperVox config has pitch and energy: pass f0=pitch_track(audio, cfg)")
            f0 = f0[:, : mel.shape[-1]]
            voiced = (f0 > 0) & mel_mask
            lf0 = torch.where(f0 > 0, (torch.log(f0.clamp_min(1.0)) - _LF0_MEAN) / _LF0_STD, torch.zeros_like(f0))
            pitch_tgt = _token_average(hard, lf0, voiced) * text_mask
            energy_tgt = _token_average(hard, (mel.mean(1) - _EN_MEAN) / _EN_STD, mel_mask) * text_mask
            enc, p_pred, e_pred = self.variance(enc, text_mask, pitch_tgt, energy_tgt)
            extra = {"pitch_pred": p_pred, "pitch_tgt": pitch_tgt, "energy_pred": e_pred, "energy_tgt": energy_tgt}
        frames = hard @ enc                                            # B, T_mel, D
        mel_pred = self.decoder(frames, mel_mask)
        return {"mel_pred": mel_pred, "log_dur_pred": log_dur_pred, "durations": durations,
                "attn_soft": soft, "attn_hard": hard, "attn_logits": logits,
                "text_mask": text_mask, "mel_mask": mel_mask, **extra}

    @torch.no_grad()
    def synthesize(self, tokens: torch.Tensor, text_lens: torch.Tensor | None = None,
                   speakers: torch.Tensor | None = None, length_scale: float = 1.0,
                   pitch_shift: float = 0.0, pitch_range: float = 1.0
                   ) -> tuple[torch.Tensor, torch.Tensor]:
        """Text ids ``(B, T)`` → (waveform ``(B, samples)``, mel ``(B, n_mels, T_mel)``).

        With pitch and energy, ``pitch_shift`` moves the voice by that many semitones and
        ``pitch_range`` widens (> 1) or flattens (< 1) its intonation.
        """
        if text_lens is None:
            text_lens = (tokens != 0).sum(1).clamp_min(1)
        enc, _, text_mask = self._encode(tokens, text_lens, speakers)
        dur = torch.clamp(torch.round((torch.exp(self.duration(enc, text_mask)) - 1) * length_scale), min=0)
        if self.variance is not None:
            p = self.variance.pitch(enc, text_mask)
            p = (p * pitch_range + pitch_shift * math.log(2) / 12 / _LF0_STD) * text_mask
            enc, _, _ = self.variance(enc, text_mask, pitch=p)
        dur = dur * text_mask
        # at least 2 frames: the vocoder's inverse STFT makes (frames - 1) * hop samples, so 1 frame
        # would make none (an untrained model can predict 0 frames for every character)
        dur[:, 0] = dur[:, 0] + (2 - dur.sum(1)).clamp_min(0)
        frames, mel_lens = _regulate(enc, dur)
        mel = self.decoder(frames, _mask(mel_lens, frames.shape[1]))
        return self.vocoder(mel), mel

    # -- checkpoints -----------------------------------------------------------

    def save_pretrained(self, directory: str | Path) -> Path:
        from safetensors.torch import save_file
        out = Path(directory)
        out.mkdir(parents=True, exist_ok=True)
        (out / "config.json").write_text(json.dumps(self.cfg.to_dict(), indent=2), encoding="utf-8")
        save_file({k: v.contiguous() for k, v in self.state_dict().items()}, str(out / "model.safetensors"))
        return out

    @classmethod
    def from_pretrained(cls, directory: str | Path, device: str | torch.device = "cpu") -> HyperVoxModel:
        from safetensors.torch import load_file
        path = Path(directory)
        cfg = HyperVoxConfig.from_dict(json.loads((path / "config.json").read_text(encoding="utf-8")))
        model = cls(cfg)
        model.load_state_dict(load_file(str(path / "model.safetensors"), device=str(device)))
        return model.to(device)


@torch.no_grad()
def merge_voices(model: HyperVoxModel, weights: list[float] | None = None) -> HyperVoxModel:
    """A one-voice copy of a multi-speaker model: its voices blended into a single voice.

    The speaker vector is added straight after the encoder's final LayerNorm, so a weighted mean
    of the speaker embeddings folds exactly into that LayerNorm's bias. The copy has
    ``n_speakers=1`` and no speaker embedding, and speaks exactly as the original would with the
    blended speaker vector. ``weights`` (one per voice, default equal) set the blend.
    """
    if model.speaker is None:
        raise ValueError("this model has one voice already")
    table = model.speaker.weight
    w = torch.ones(table.shape[0]) if weights is None else torch.tensor(weights, dtype=torch.float32)
    if w.shape != (table.shape[0],) or bool((w < 0).any()) or float(w.sum()) <= 0:
        raise ValueError(f"need {table.shape[0]} non-negative weights that are not all zero")
    blend = (w.to(table) / w.sum()) @ table
    merged = HyperVoxModel(replace(model.cfg, n_speakers=1, name=model.cfg.name + "-merged"))
    state = {k: v for k, v in model.state_dict().items() if not k.startswith("speaker.")}
    merged.load_state_dict(state)
    merged.encoder.norm.bias.add_(blend)
    return merged.to(table.device).train(model.training)


_VOCODER_FIELDS = ("voc_dim", "voc_hidden", "voc_layers", "voc_kernel")
_MEL_FIELDS = ("sample_rate", "n_fft", "hop_length", "win_length", "n_mels", "f_min", "f_max")


@torch.no_grad()
def swap_vocoder(model: HyperVoxModel, donor: HyperVoxModel) -> HyperVoxModel:
    """A copy of ``model`` that uses ``donor``'s vocoder (for example mini with 1m's larger vocoder).

    The vocoder only sees mel spectrograms, so any two hyperVox models with the same mel settings
    can share one. The copy keeps ``model``'s text side and takes the donor's vocoder size and weights.
    """
    bad = [k for k in _MEL_FIELDS if getattr(model.cfg, k) != getattr(donor.cfg, k)]
    if bad:
        raise ValueError(f"the models' mel settings differ ({', '.join(bad)}); their vocoders are not interchangeable")
    cfg = replace(model.cfg, **{k: getattr(donor.cfg, k) for k in _VOCODER_FIELDS},
                  name=model.cfg.name + "+vocoder-" + donor.cfg.name)
    out = HyperVoxModel(cfg)
    state = {k: v for k, v in model.state_dict().items() if not k.startswith("vocoder.")}
    state.update({k: v for k, v in donor.state_dict().items() if k.startswith("vocoder.")})
    out.load_state_dict(state)
    return out.to(next(model.parameters()).device).train(model.training)


# ---------------------------------------------------------------------------
# Vocoder discriminator (training only, not part of the 1.175M)
# ---------------------------------------------------------------------------

def _wn(module: nn.Module) -> nn.Module:
    param = getattr(nn.utils, "parametrizations", None)
    if param is not None and hasattr(param, "weight_norm"):
        return param.weight_norm(module)
    return nn.utils.weight_norm(module)          # torch < 2.1

class _PeriodDisc(nn.Module):
    def __init__(self, period: int, ch: int) -> None:
        super().__init__()
        self.period = period
        chans = [1, ch, ch * 2, ch * 4, ch * 4]
        self.convs = nn.ModuleList(
            _wn(nn.Conv2d(chans[i], chans[i + 1], (5, 1), (3 if i < 3 else 1, 1), (2, 0)))
            for i in range(4))
        self.out = _wn(nn.Conv2d(chans[-1], 1, (3, 1), 1, (1, 0)))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        B, T = x.shape
        if T % self.period:
            x = F.pad(x, (0, self.period - T % self.period), mode="reflect")
        x = x.view(B, 1, -1, self.period)
        fmaps = []
        for conv in self.convs:
            x = F.leaky_relu(conv(x), 0.1)
            fmaps.append(x)
        x = self.out(x)
        fmaps.append(x)
        return x.flatten(1), fmaps


class _SpecDisc(nn.Module):
    window: torch.Tensor

    def __init__(self, n_fft: int, ch: int) -> None:
        super().__init__()
        self.n_fft, self.hop = n_fft, n_fft // 4
        self.register_buffer("window", torch.hann_window(n_fft), persistent=False)
        self.convs = nn.ModuleList([
            _wn(nn.Conv2d(1, ch, (3, 9), padding=(1, 4))),
            *(_wn(nn.Conv2d(ch, ch, (3, 9), (1, 2), (1, 4))) for _ in range(3)),
            _wn(nn.Conv2d(ch, ch, 3, padding=1)),
        ])
        self.out = _wn(nn.Conv2d(ch, 1, 3, padding=1))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        spec = torch.stft(x, self.n_fft, self.hop, self.n_fft, self.window, return_complex=True).abs()
        h = spec.transpose(1, 2)[:, None]                    # B, 1, T, F
        fmaps = []
        for conv in self.convs:
            h = F.leaky_relu(conv(h), 0.1)
            fmaps.append(h)
        h = self.out(h)
        fmaps.append(h)
        return h.flatten(1), fmaps


class Discriminator(nn.Module):
    """Multi-period + multi-resolution-spectrogram discriminator, kept small for an 8 GB card."""

    def __init__(self, periods: tuple[int, ...] = (2, 3, 5, 7, 11), resolutions: tuple[int, ...] = (512, 1024, 2048),
                 channels: int = 16) -> None:
        super().__init__()
        self.discs = nn.ModuleList([*(_PeriodDisc(p, channels) for p in periods),
                                    *(_SpecDisc(n, channels) for n in resolutions)])

    def forward(self, wav: torch.Tensor) -> tuple[list[torch.Tensor], list[list[torch.Tensor]]]:
        logits, fmaps = [], []
        for d in self.discs:
            out, fm = d(wav)
            logits.append(out)
            fmaps.append(fm)
        return logits, fmaps


# ---------------------------------------------------------------------------
# Losses
# ---------------------------------------------------------------------------

def _forward_sum_loss(logits: torch.Tensor, text_lens: torch.Tensor, mel_lens: torch.Tensor,
                      blank_logprob: float = -1.0) -> torch.Tensor:
    """CTC over the aligner scores: every monotonic path that visits each character counts."""
    padded = F.pad(logits, (1, 0), value=blank_logprob)              # blank is class 0
    total = logits.new_zeros(())
    for b in range(logits.shape[0]):
        tl, ml = int(text_lens[b]), int(mel_lens[b])
        lp = F.log_softmax(padded[b, :ml, : tl + 1], dim=-1)[:, None, :]  # T_mel, 1, C
        target = torch.arange(1, tl + 1, device=logits.device)[None]
        total = total + F.ctc_loss(lp, target, torch.tensor([ml]), torch.tensor([tl]), zero_infinity=True)
    return total / logits.shape[0]


def acoustic_losses(out: dict[str, torch.Tensor], mel: torch.Tensor, text_lens: torch.Tensor,
                    mel_lens: torch.Tensor, bin_weight: float = 0.0) -> dict[str, torch.Tensor]:
    """Mel L1, log-duration MSE, forward-sum alignment and (after warm-up, ``bin_weight > 0``) binarisation."""
    mm = out["mel_mask"][:, None, :].to(mel.dtype)
    tm = out["text_mask"].to(mel.dtype)
    mel_l1 = ((out["mel_pred"] - mel).abs() * mm).sum() / (mm.sum() * mel.shape[1])
    dur = ((out["log_dur_pred"] - torch.log1p(out["durations"])) ** 2 * tm).sum() / tm.sum()
    align = _forward_sum_loss(out["attn_logits"], text_lens, mel_lens)
    hard = out["attn_hard"]
    binl = -(torch.log(out["attn_soft"].clamp_min(1e-8)) * hard).sum() / hard.sum().clamp_min(1)
    total = mel_l1 + dur + align + bin_weight * binl
    losses = {"mel": mel_l1, "duration": dur, "align": align, "bin": binl}
    if "pitch_pred" in out:
        losses["pitch"] = ((out["pitch_pred"] - out["pitch_tgt"]) ** 2 * tm).sum() / tm.sum()
        losses["energy"] = ((out["energy_pred"] - out["energy_tgt"]) ** 2 * tm).sum() / tm.sum()
        total = total + 0.1 * (losses["pitch"] + losses["energy"])
    return {"loss": total, **losses}


def _stft_mag(x: torch.Tensor, n_fft: int) -> torch.Tensor:
    window = torch.hann_window(n_fft, device=x.device)
    return torch.stft(x, n_fft, n_fft // 4, n_fft, window, return_complex=True).abs().clamp_min(1e-7)


def vocoder_losses(fake: torch.Tensor, real: torch.Tensor, mel_fn: MelSpectrogram,
                   disc: Discriminator | None = None, mel_weight: float = 45.0) -> dict[str, torch.Tensor]:
    """Generator side: mel L1 + multi-resolution STFT, plus LSGAN and feature matching when ``disc`` is given."""
    n = min(fake.shape[-1], real.shape[-1])
    fake, real = fake[..., :n], real[..., :n]
    mel = F.l1_loss(mel_fn(fake), mel_fn(real))
    stft = fake.new_zeros(())
    for n_fft in (512, 1024, 2048):
        f, r = _stft_mag(fake, n_fft), _stft_mag(real, n_fft)
        stft = stft + torch.norm(r - f, p="fro") / torch.norm(r, p="fro") + F.l1_loss(torch.log(f), torch.log(r))
    total = mel_weight * mel + stft
    out = {"mel": mel, "stft": stft}
    if disc is not None:
        fake_logits, fake_maps = disc(fake)
        with torch.no_grad():
            _, real_maps = disc(real)
        adv = torch.stack([torch.mean((1 - lg) ** 2) for lg in fake_logits]).sum()
        fm = torch.stack([F.l1_loss(f, r) for fms, rms in zip(fake_maps, real_maps, strict=True)
                          for f, r in zip(fms, rms, strict=True)]).sum()
        out.update(adv=adv, fm=fm)
        total = total + adv + 2.0 * fm
    out["loss"] = total
    return out


def discriminator_loss(disc: Discriminator, fake: torch.Tensor, real: torch.Tensor) -> torch.Tensor:
    n = min(fake.shape[-1], real.shape[-1])
    fake_logits, _ = disc(fake[..., :n].detach())
    real_logits, _ = disc(real[..., :n])
    return torch.stack([torch.mean((1 - r) ** 2) + torch.mean(f ** 2)
                        for r, f in zip(real_logits, fake_logits, strict=True)]).sum()
