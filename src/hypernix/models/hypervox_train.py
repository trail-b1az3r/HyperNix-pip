"""hypernix.models.hypervox_train — prepare data for and train a hyperVox model.

New in 0.73.4.dev3, experimental. Two commands::

    python -m hypernix.models.hypervox_train prepare --out data/ljspeech
    python -m hypernix.models.hypervox_train train --data data/ljspeech --out runs/hypervox-mini \\
        --preset mini --device cuda

``prepare`` downloads LJSpeech (public domain, one female speaker) from the
Hugging Face Hub's Parquet export and writes the audio once, as one int16
memory-mapped file plus an ``index.jsonl``, so training reads clips without
decoding anything. The last ``--val`` clips are held out.

``train`` trains the acoustic model and the vocoder in the same loop, from
the same batches:

* **Acoustic model** (encoder, aligner, duration predictor, decoder) on whole
  utterances: mel L1, duration, forward-sum alignment and, from
  ``--bin-start``, the binarisation loss.
* **Vocoder** on random ``--segment``-sample crops of the real audio (as Vocos
  does: the mel is computed from the crop): mel L1 and multi-resolution STFT,
  then from ``--disc-start`` the GAN losses against :class:`~hypernix.models.hypervox.Discriminator`.

Everything runs in fp32, which is what a GTX 1080 runs fast. Checkpoints
(``ckpt.pt``: model, discriminator, optimisers, schedulers, step, RNG) are
written atomically every ``--save-every`` steps and on Ctrl-C, and training
resumes from them on its own. ``metrics.jsonl`` gets one line per
``--log-every`` steps; ``samples/`` gets a synthesised sentence and a vocoder
resynthesis every ``--sample-every`` steps; ``model/`` is always the latest
weights in :meth:`~hypernix.models.hypervox.HyperVoxModel.save_pretrained` form.
"""
from __future__ import annotations

import argparse
import io
import json
import math
import os
import random
import signal
import sys
import threading
import time
import wave
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from . import hypervox as hv

__all__ = ["ClipStore", "HubPublisher", "SOURCES", "TrainConfig", "prepare", "prepare_ljspeech", "train", "main"]

LJSPEECH_REPO = "keithito/lj_speech"
LJSPEECH_SHARDS = 8
#: The Hub's Parquet export of LJSpeech (refs/convert/parquet), pinned to a commit so every
#: download gets the same bytes. Override with ``prepare_ljspeech(revision=...)``.
LJSPEECH_REVISION = "e4450fcb46f8e8decabfb1f7311406e36f3b6596"
TINYVOCA_REPO = "n4ze3m/tiny-voca"
TINYVOCA_REVISION = "a01a924e5bf67ff395591fc7e14b3c7779b5adf0"   # refs/convert/parquet
TINYVOCA_FEMALE = "F2"
SAMPLE_TEXT = "The quick brown fox jumps over the lazy dog, and then it rests."


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def _decode_wav(data: bytes) -> tuple[np.ndarray, int]:
    with wave.open(io.BytesIO(data)) as w:
        if w.getsampwidth() != 2:
            raise ValueError("only 16-bit PCM WAV is supported")
        pcm = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2")
        if w.getnchannels() > 1:
            pcm = pcm.reshape(-1, w.getnchannels()).mean(1).astype(np.int16)
        return pcm, w.getframerate()


def _resample(pcm: np.ndarray, src: int, dst: int) -> np.ndarray:
    """int16 → int16 at ``dst`` Hz: polyphase (scipy) when it is installed, else linear interpolation."""
    if src == dst:
        return pcm
    x = pcm.astype(np.float32)
    try:
        from math import gcd

        from scipy.signal import resample_poly
        g = gcd(src, dst)
        y = resample_poly(x, dst // g, src // g)
    except ImportError:
        n = int(round(len(x) * dst / src))
        y = np.interp(np.arange(n) * (src / dst), np.arange(len(x)), x)
    return np.clip(np.round(y), -32768, 32767).astype(np.int16)


def write_store(out: str | Path, clips: Any, val: int = 100, rate: int = 22050) -> Path:
    """Write clips as ``audio.i16`` + ``index.jsonl`` + ``meta.json``.

    Each clip is ``(id, text, int16 samples, sample rate)`` or the same with a fifth item, the speaker
    name. Clips at another rate are resampled to ``rate``. The last ``val`` clips *of each speaker* are
    held out, so validation covers every voice.
    """
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    speakers: list[str] = []
    offset = 0
    with open(out / "audio.i16.tmp", "wb") as f:
        for clip in clips:
            cid, text, pcm, sr = clip[:4]
            name = clip[4] if len(clip) > 4 else "default"
            if name not in speakers:
                speakers.append(name)
            pcm = np.ascontiguousarray(_resample(np.asarray(pcm, dtype=np.int16), int(sr), rate), dtype="<i2")
            f.write(pcm.tobytes())
            rows.append({"id": cid, "text": text, "offset": offset, "length": int(pcm.shape[0]),
                         "speaker": speakers.index(name)})
            offset += int(pcm.shape[0])
    os.replace(out / "audio.i16.tmp", out / "audio.i16")
    held: set[int] = set()
    for spk in range(len(speakers)):
        mine = [i for i, r in enumerate(rows) if r["speaker"] == spk]
        held.update(mine[max(0, len(mine) - val):])
    with open(out / "index.jsonl", "w", encoding="utf-8") as f:
        for i, row in enumerate(rows):
            f.write(json.dumps({**row, "split": "val" if i in held else "train"}) + "\n")
    (out / "meta.json").write_text(json.dumps({"sample_rate": rate, "clips": len(rows), "samples": offset,
                                               "speakers": speakers}), encoding="utf-8")
    return out


def _parquet():
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise SystemExit("hyperVox data preparation needs pyarrow: pip install 'hypernix[tts]'") from exc
    return pq


def ljspeech_clips(shards: int = LJSPEECH_SHARDS, cache_dir: str | None = None, revision: str = LJSPEECH_REVISION):
    """LJSpeech (public domain, one female speaker), as clips for :func:`write_store`."""
    pq = _parquet()
    from huggingface_hub import hf_hub_download
    for shard in range(shards):
        path = hf_hub_download(LJSPEECH_REPO, f"main/train/{shard:04d}.parquet", repo_type="dataset",
                               revision=revision, cache_dir=cache_dir)
        table = pq.ParquetFile(path)
        for g in range(table.num_row_groups):
            for row in table.read_row_group(g, columns=["id", "audio", "normalized_text"]).to_pylist():
                pcm, sr = _decode_wav(row["audio"]["bytes"])
                yield row["id"], row["normalized_text"], pcm, sr, "ljspeech"
        print(f"  ljspeech shard {shard + 1}/{shards} done", file=sys.stderr)


def tinyvoca_clips(voice: str = TINYVOCA_FEMALE, max_wer: float = 0.1, cache_dir: str | None = None,
                   revision: str = TINYVOCA_REVISION):
    """tiny-voca's female voice (CC BY 4.0, synthetic), skipping clips whose ASR check was off."""
    pq = _parquet()
    import soundfile as sf
    from huggingface_hub import HfApi, hf_hub_download
    files = sorted(f for f in HfApi().list_repo_files(TINYVOCA_REPO, repo_type="dataset", revision=revision)
                   if f.endswith(".parquet"))
    kept = dropped = 0
    for n, name in enumerate(files):
        path = hf_hub_download(TINYVOCA_REPO, name, repo_type="dataset", revision=revision, cache_dir=cache_dir)
        table = pq.ParquetFile(path)
        cols = ["id", "voice_id", "text", "normalized_wer", "audio"]
        for g in range(table.num_row_groups):
            for row in table.read_row_group(g, columns=cols).to_pylist():
                if row["voice_id"] != voice:
                    continue
                if row["normalized_wer"] is not None and row["normalized_wer"] > max_wer:
                    dropped += 1
                    continue
                data, sr = sf.read(io.BytesIO(row["audio"]["bytes"]), dtype="int16", always_2d=True)
                kept += 1
                yield row["id"], row["text"], data.mean(1).astype(np.int16), sr, f"tiny-voca-{voice}"
        if (n + 1) % 40 == 0 or n + 1 == len(files):
            print(f"  tiny-voca file {n + 1}/{len(files)}: {kept} kept, {dropped} dropped (ASR)", file=sys.stderr)


GENSHIN_REPO = "simon3000/genshin-voice"
GENSHIN_REVISION = "a0982b9d17f494715a0dc4eb83d82e12423563e0"     # game version 7.2.0
#: The English (US) speaker archives used, all merged into ONE voice: the model learns a blend and has
#: no switch for any single character or actor. Lumine is the playable "Heroine"; "Ei" is Raiden
#: Shogun's other self, voiced by the same actress. Credits: :data:`GENSHIN_CREDITS`.
GENSHIN_ARCHIVES = (
    "English(US)/501-plus/Heroine.zip",
    "English(US)/501-plus/Amber.zip",
    "English(US)/501-plus/Jean.zip",
    "English(US)/501-plus/Raiden_Shogun.zip",
    "English(US)/11-500/Ei.zip",
)
GENSHIN_CREDITS = (
    "Voice lines from Genshin Impact, Copyright © COGNOSPHERE (HoYoverse). All rights reserved. "
    "English voices: Lumine, Sarah Miller-Crews; Amber, Kelly Baskin; Jean, Stephanie Southerland; "
    "Raiden Shogun / Ei, Anne Yatco (per the published English cast; some lines may be by other performers). "
    "Collected in the simon3000/genshin-voice dataset (unpacked from the game by simon300000 and w4123)."
)


def _clean_line(text: str) -> str | None:
    """A game transcription fit for TTS, or ``None``: markup stripped; placeholders and fragments skipped."""
    import re
    if "<color" in (text or ""):             # a coloured speaker label inside a multi-speaker line
        return None
    text = re.sub(r"<[^>]*>", "", text or "").replace("\\n", " ").strip()
    if "{" in text or "#" in text:          # {NICKNAME}, {M#he}{F#she}: not read out as written
        return None
    if len(re.findall(r"[A-Za-z]{2,}", text)) < 2:
        return None
    return text


def genshin_clips(archives: tuple[str, ...] = GENSHIN_ARCHIVES, cache_dir: str | None = None,
                  revision: str = GENSHIN_REVISION, min_seconds: float = 0.8):
    """Genshin Impact English lines of the chosen characters, as ONE speaker (``genshin-en-female``)."""
    import zipfile

    from huggingface_hub import hf_hub_download
    for n, name in enumerate(archives):
        path = hf_hub_download(GENSHIN_REPO, f"speaker-archives/{name}", repo_type="dataset",
                               revision=revision, cache_dir=cache_dir)
        kept = skipped = 0
        with zipfile.ZipFile(path) as z:
            for meta_name in sorted(m for m in z.namelist() if m.endswith(".json")):
                meta = json.loads(z.read(meta_name))
                text = _clean_line(meta.get("transcription", ""))
                wav_name = meta_name[:-5] + ".wav"
                if text is None or meta.get("language") != "English(US)" or wav_name not in z.namelist():
                    skipped += 1
                    continue
                pcm, sr = _decode_wav(z.read(wav_name))
                if len(pcm) < min_seconds * sr:
                    skipped += 1
                    continue
                kept += 1
                yield f"genshin-{wav_name[:-4]}", text, pcm, sr, "genshin-en-female"
        print(f"  genshin {n + 1}/{len(archives)} {name}: {kept} kept, {skipped} skipped", file=sys.stderr)


LIBRIVOX_REPO = "RPGForgeAI/librivox-character-voices"
LIBRIVOX_REVISION = "ef2ee86e4fb6884c62fcd26aa11908a174304bc5"
ANISPEECH_REPO = "ShoukanLabs/AniSpeech"
ANISPEECH_REVISION = "a920e2242afeea39557fc7185997e850adb634eb"
ANISPEECH_SHARDS = 38
LIBRIVOX_CREDITS = (
    "LibriVox Character Voices (RPGForgeAI): its LibriVox drama clips are CC0, cut from LibriVox full-cast "
    "readings, with thanks to the LibriVox volunteers (the dataset names each clip's book and reader). Its "
    "LibriTTS-R clips (Koizumi et al., 2023) and VCTK clips (Yamagishi, Veaux and MacDonald, University of "
    "Edinburgh, 2019) are CC BY 4.0. Only the female voices are used, blended into one voice and not to "
    "impersonate any reader."
)
ANISPEECH_CREDITS = (
    "AniSpeech (ShoukanLabs), released under the MIT licence according to its dataset card. Its clips are English "
    "anime voice acting, and the rights in that audio belong to its owners. Only part of it is used: voices "
    "whose median pitch is 185 Hz or more, as a stand-in for female voices, since it has no gender labels."
)


def librivox_clips(cache_dir: str | None = None, revision: str = LIBRIVOX_REVISION, max_seconds: float = 30.0):
    """librivox-character-voices' female clips (CC0 / CC BY 4.0), as ONE voice (``librivox-characters-female``)."""
    from huggingface_hub import hf_hub_download, snapshot_download
    meta = hf_hub_download(LIBRIVOX_REPO, "metadata.jsonl", repo_type="dataset", revision=revision,
                           cache_dir=cache_dir)
    with open(meta, encoding="utf-8") as f:
        rows = [r for r in map(json.loads, f) if r.get("gender") == "female" and r.get("transcript")
                and float(r.get("duration_s") or 0) <= max_seconds]
    root = Path(snapshot_download(LIBRIVOX_REPO, repo_type="dataset", revision=revision, cache_dir=cache_dir,
                                  allow_patterns=[r["file_name"] for r in rows], max_workers=8))
    for r in rows:
        pcm, sr = _decode_wav((root / r["file_name"]).read_bytes())
        yield f"librivox-{r['id']}", r["transcript"], pcm, sr, "librivox-characters-female"
    print(f"  librivox-character-voices: {len(rows)} female clips", file=sys.stderr)


def _median_pitch(pcm: np.ndarray, sr: int) -> float:
    """Median F0 of the voiced frames of one clip, 0 if it is barely voiced."""
    wav = torch.from_numpy(_resample(pcm, sr, 22050).astype(np.float32) / 32768.0)[None]
    f0 = hv.pitch_track(wav, hv.HyperVoxConfig())[0]
    voiced = f0[f0 > 0]
    return float(voiced.median()) if voiced.numel() >= max(5, f0.numel() // 10) else 0.0


def anispeech_clips(shards: int = 8, min_f0: float = 185.0, min_clips: int = 5, cache_dir: str | None = None,
                    revision: str = ANISPEECH_REVISION):
    """Part of AniSpeech (the first ``shards`` of its 38 Parquet files), female voices only, as ONE voice.

    AniSpeech has no gender labels, so a voice counts as female when the median of its clips'
    median pitch is at least ``min_f0`` Hz, over at least ``min_clips`` clips. It is a stand-in:
    it misses low female voices and lets high male ones in.
    """
    pq = _parquet()
    from huggingface_hub import hf_hub_download
    paths = [hf_hub_download(ANISPEECH_REPO, f"data/ENGLISH-{i:05d}-of-{ANISPEECH_SHARDS:05d}.parquet",
                             repo_type="dataset", revision=revision, cache_dir=cache_dir) for i in range(shards)]

    def rows():
        for path in paths:
            table = pq.ParquetFile(path)
            for g in range(table.num_row_groups):
                yield from table.read_row_group(g, columns=["audio", "caption", "voice"]).to_pylist()

    pitches: dict[str, list[float]] = {}
    for row in rows():                                          # pass 1: each voice's pitch
        pcm, sr = _decode_wav(row["audio"]["bytes"])
        f0 = _median_pitch(pcm, sr)
        if f0 > 0:
            pitches.setdefault(str(row["voice"]), []).append(f0)
    keep = {v for v, fs in pitches.items() if len(fs) >= min_clips and float(np.median(fs)) >= min_f0}
    print(f"  anispeech: {len(keep)} of {len(pitches)} voices kept (median pitch >= {min_f0:g} Hz)",
          file=sys.stderr)
    kept = 0
    for i, row in enumerate(rows()):                            # pass 2: their clips
        if str(row["voice"]) in keep and (row.get("caption") or "").strip():
            pcm, sr = _decode_wav(row["audio"]["bytes"])
            kept += 1
            yield f"anispeech-{i}", row["caption"], pcm, sr, "anispeech-female"
    print(f"  anispeech: {kept} clips kept", file=sys.stderr)


#: Female-voice sources ``prepare --datasets`` can combine.
SOURCES: dict[str, Callable[..., Iterator[tuple[Any, ...]]]] = {"ljspeech": ljspeech_clips,
                                                              "tiny-voca": tinyvoca_clips,
                                                              "genshin": genshin_clips,
                                                              "librivox-characters": librivox_clips,
                                                              "anispeech": anispeech_clips}


def prepare(out: str | Path, datasets: list[str] | tuple[str, ...] = ("ljspeech",), val: int = 100,
            cache_dir: str | None = None) -> Path:
    """Download the named :data:`SOURCES` and write them as one :class:`ClipStore`, one speaker each."""
    unknown = [d for d in datasets if d not in SOURCES]
    if unknown:
        raise SystemExit(f"unknown dataset(s) {unknown}; choose from {', '.join(SOURCES)}")

    def clips():
        for name in datasets:
            yield from SOURCES[name](cache_dir=cache_dir)

    return write_store(out, clips(), val=val)


def prepare_ljspeech(out: str | Path, shards: int = LJSPEECH_SHARDS, val: int = 100,
                     cache_dir: str | None = None, revision: str = LJSPEECH_REVISION) -> Path:
    """Download LJSpeech's Parquet export and write it as a :class:`ClipStore`."""
    return write_store(out, ljspeech_clips(shards, cache_dir, revision), val=val)


class ClipStore:
    """Clips from :func:`write_store`, read straight from a memory map."""

    def __init__(self, root: str | Path, split: str = "train") -> None:
        self.root = Path(root)
        meta = json.loads((self.root / "meta.json").read_text(encoding="utf-8"))
        self.sample_rate = int(meta["sample_rate"])
        self.speakers: list[str] = list(meta.get("speakers") or ["default"])
        self.audio = np.memmap(self.root / "audio.i16", dtype="<i2", mode="r")
        with open(self.root / "index.jsonl", encoding="utf-8") as f:
            self.rows = [r for r in map(json.loads, f) if r["split"] == split]
        self.tok = hv.HyperVoxTokenizer()
        self.tokens = [self.tok.encode(r["text"]) for r in self.rows]
        self.speaker_ids = [int(r.get("speaker", 0)) for r in self.rows]

    def __len__(self) -> int:
        return len(self.rows)

    def wav(self, i: int) -> np.ndarray:
        r = self.rows[i]
        return np.asarray(self.audio[r["offset"]: r["offset"] + r["length"]], dtype=np.float32) / 32768.0

    def batches(self, batch_size: int, rng: random.Random, max_seconds: float = 12.0):
        """Endless length-bucketed batches of indices: similar lengths together, order shuffled."""
        limit = int(max_seconds * self.sample_rate)
        usable = [i for i, r in enumerate(self.rows) if r["length"] <= limit and len(self.tokens[i]) > 0]
        while True:
            order = usable[:]
            rng.shuffle(order)
            pool = batch_size * 32
            batches = []
            for start in range(0, len(order), pool):
                chunk = sorted(order[start: start + pool], key=lambda i: self.rows[i]["length"])
                batches += [chunk[j: j + batch_size] for j in range(0, len(chunk), batch_size)]
            rng.shuffle(batches)
            yield from (b for b in batches if len(b) == batch_size)


def collate(store: ClipStore, idx: list[int], cfg: hv.HyperVoxConfig, segment: int,
            rng: random.Random) -> dict[str, torch.Tensor]:
    toks = [store.tokens[i] for i in idx]
    wavs = [store.wav(i) for i in idx]
    text_lens = torch.tensor([len(t) for t in toks])
    tokens = torch.zeros(len(idx), int(text_lens.max()), dtype=torch.long)
    for b, t in enumerate(toks):
        tokens[b, : len(t)] = torch.tensor(t)
    wav_lens = torch.tensor([len(w) for w in wavs])
    audio = torch.zeros(len(idx), int(wav_lens.max()))
    crops = torch.zeros(len(idx), segment)
    for b, w in enumerate(wavs):
        audio[b, : len(w)] = torch.from_numpy(w)
        start = rng.randrange(0, max(1, len(w) - segment))
        piece = torch.from_numpy(w[start: start + segment])
        crops[b, : piece.shape[0]] = piece
    mel_lens = wav_lens // cfg.hop_length + 1
    speakers = torch.tensor([store.speaker_ids[i] for i in idx])
    return {"tokens": tokens, "text_lens": text_lens, "audio": audio, "mel_lens": mel_lens, "crops": crops,
            "speakers": speakers}


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

@dataclass
class TrainConfig:
    data: str
    out: str
    preset: str = "mini"
    device: str = "auto"
    steps: int = 200_000
    batch_size: int = 16
    segment: int = 8192
    max_seconds: float = 12.0
    lr: float = 1e-3
    voc_lr: float = 5e-4
    warmup: int = 2000
    bin_start: int = 5000
    disc_start: int = 0             # the GAN from the first step, as HiFi-GAN and Vocos train
    disc_every: int = 1             # GAN losses and the discriminator update on every k-th step only
    grad_clip: float = 1.0
    log_every: int = 50
    save_every: int = 1000
    sample_every: int = 5000
    val_batches: int = 4
    threads: int = 0
    seed: int = 1234
    hub_repo: str = ""            # e.g. "you/hypervox-mini": upload every checkpoint, with samples, to this repo
    merge_weights: str = ""       # at the end of a multi-voice run, blend weights per voice ("1,1,2"); "" = equal
    init_from: str = ""           # a finished run to continue from as a new phase (its model-merged/ if any)


def _schedule(warmup: int, total: int, floor: float = 0.1):
    def f(step: int) -> float:
        if step < warmup:
            return (step + 1) / warmup
        t = min(1.0, (step - warmup) / max(1, total - warmup))
        return floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * t))
    return f


def _write_wav(path: Path, wav: torch.Tensor, rate: int) -> None:
    pcm = (wav.detach().cpu().clamp(-1, 1).numpy() * 32767).astype("<i2")
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm.tobytes())


class _Trainer:
    def __init__(self, tc: TrainConfig) -> None:
        self.tc = tc
        if tc.threads:
            torch.set_num_threads(tc.threads)
        dev = tc.device
        if dev == "auto":
            dev = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(dev)
        self.out = Path(tc.out)
        self.out.mkdir(parents=True, exist_ok=True)
        self.train_set = ClipStore(tc.data, "train")
        self.val_set = ClipStore(tc.data, "val")
        if self.device.type == "cuda" and torch.cuda.get_device_capability(self.device) < (7, 5):
            # cuDNN 9.x refuses GPUs below compute capability 7.5 (Pascal: GTX 10xx); PyTorch's own
            # CUDA kernels still run there.
            torch.backends.cudnn.enabled = False
            print("cuDNN off: this GPU is below compute capability 7.5", file=sys.stderr)
        n_spk = len(self.train_set.speakers)
        self.cfg = hv.preset(tc.preset, **({"n_speakers": n_spk} if n_spk > 1 else {}))
        if self.train_set.sample_rate != self.cfg.sample_rate:
            raise SystemExit(f"data is {self.train_set.sample_rate} Hz; hyperVox expects {self.cfg.sample_rate} Hz")
        torch.manual_seed(tc.seed)
        self.rng = random.Random(tc.seed)  # nosec B311 - seeded for reproducibility (shuffles, splits, jitter); nothing secret
        self.model = hv.HyperVoxModel(self.cfg).to(self.device)
        self.disc = hv.Discriminator().to(self.device)
        self.mel_fn = hv.MelSpectrogram(self.cfg).to(self.device)
        acoustic = [p for n, p in self.model.named_parameters() if not n.startswith("vocoder.")]
        self.opt_a = torch.optim.AdamW(acoustic, lr=tc.lr, betas=(0.9, 0.98), weight_decay=1e-6)
        self.opt_v = torch.optim.AdamW(self.model.vocoder.parameters(), lr=tc.voc_lr, betas=(0.8, 0.99))
        self.opt_d = torch.optim.AdamW(self.disc.parameters(), lr=tc.voc_lr, betas=(0.8, 0.99))
        sched = _schedule(tc.warmup, tc.steps)
        self.scheds = [torch.optim.lr_scheduler.LambdaLR(o, sched) for o in (self.opt_a, self.opt_v, self.opt_d)]
        self.step = 0
        self.step_offset = 0              # steps of the runs this one continues (--init-from), for numbering
        self.sources: list[str] = list(self.train_set.speakers)
        self.batches = None
        self.last_log: dict[str, Any] = {}
        if tc.init_from and not (self.out / "ckpt.pt").exists():
            self._init_from(Path(tc.init_from))
        self._resume()
        self.hub = (HubPublisher(tc.hub_repo, self.out, tc.preset, self.model.num_params(), self.step_offset + tc.steps,
                                 speakers=self.train_set.speakers, sources=self.sources) if tc.hub_repo else None)

    @property
    def shown_step(self) -> int:
        """The step counted over every phase, for sample names, versions and the card."""
        return self.step_offset + self.step

    def _init_from(self, run: Path) -> None:
        """Start a new phase from a finished run: its weights (merged if it merged) and discriminator."""
        src = run / "model-merged" if (run / "model-merged" / "config.json").exists() else run / "model"
        prev = hv.HyperVoxModel.from_pretrained(src, device=self.device)
        mine, theirs = self.cfg.to_dict(), prev.cfg.to_dict()
        for key in ("name",):
            mine.pop(key)
            theirs.pop(key)
        if mine != theirs:
            diff = sorted(k for k in mine if mine[k] != theirs.get(k))
            raise SystemExit(f"{src} has a different model config ({', '.join(diff)}); with several voices there, "
                             "let that run finish so it merges them, or prepare this data as one voice")
        self.model.load_state_dict(prev.state_dict())
        if (run / "ckpt.pt").exists():
            state = torch.load(run / "ckpt.pt", map_location=self.device, weights_only=True)
            self.disc.load_state_dict(state["disc"])
            self.step_offset = int(state.get("step_offset", 0)) + int(state["step"])
            self.sources = [*state.get("sources", []), *(s for s in self.sources if s not in state.get("sources", []))]
        if (run / "versions.json").exists():
            (self.out / "versions.json").write_bytes((run / "versions.json").read_bytes())
        print(f"phase starts from {src} (step {self.step_offset})", file=sys.stderr, flush=True)

    # -- checkpoints -----------------------------------------------------------

    def _state(self) -> dict[str, Any]:
        return {"step": self.step, "model": self.model.state_dict(), "disc": self.disc.state_dict(),
                "opt_a": self.opt_a.state_dict(), "opt_v": self.opt_v.state_dict(),
                "opt_d": self.opt_d.state_dict(), "scheds": [s.state_dict() for s in self.scheds],
                "config": self.cfg.to_dict(), "train": vars(self.tc), "rng_py": self.rng.getstate(),
                "rng_torch": torch.get_rng_state(), "step_offset": self.step_offset, "sources": self.sources}

    def save(self) -> None:
        tmp = self.out / "ckpt.pt.tmp"
        torch.save(self._state(), tmp)
        os.replace(tmp, self.out / "ckpt.pt")
        self.model.save_pretrained(self.out / "model")

    def _resume(self) -> None:
        path = self.out / "ckpt.pt"
        if not path.exists():
            return
        # tensors, numbers, strings and the RNG state tuples only: no pickled objects to run
        state = torch.load(path, map_location=self.device, weights_only=True)
        if state["config"] != self.cfg.to_dict():
            raise SystemExit(f"{path} is a different model config; use another --out")
        self.model.load_state_dict(state["model"])
        self.disc.load_state_dict(state["disc"])
        for name in ("opt_a", "opt_v", "opt_d"):
            getattr(self, name).load_state_dict(state[name])
        for s, sd in zip(self.scheds, state["scheds"], strict=True):
            s.load_state_dict(sd)
        # a scheduler restores the base rates it was built with, so a changed --lr / --voc-lr would
        # be ignored on resume; set the new peaks (the schedule's shape and position are kept)
        saved = state.get("train", {})
        for sched, key in ((self.scheds[0], "lr"), (self.scheds[1], "voc_lr"), (self.scheds[2], "voc_lr")):
            new = float(getattr(self.tc, key))
            if key in saved and abs(float(saved[key]) - new) > 1e-12:
                sched.base_lrs = [new for _ in sched.base_lrs]
                factor = sched.lr_lambdas[0](sched.last_epoch)
                for group in sched.optimizer.param_groups:
                    group["lr"] = new * factor
        if any(k in saved and abs(float(saved[k]) - float(getattr(self.tc, k))) > 1e-12 for k in ("lr", "voc_lr")):
            print(f"learning rates changed on resume: lr {saved.get('lr')} -> {self.tc.lr}, "
                  f"voc_lr {saved.get('voc_lr')} -> {self.tc.voc_lr}", file=sys.stderr)
        self.step = int(state["step"])
        self.step_offset = int(state.get("step_offset", 0))
        self.sources = list(state.get("sources", self.sources))
        self.rng.setstate(state["rng_py"])
        # map_location moves every tensor, the CPU RNG state included, onto the training device
        torch.set_rng_state(state["rng_torch"].to("cpu", torch.uint8))
        print(f"resumed from step {self.step}", file=sys.stderr)

    # -- one step --------------------------------------------------------------

    def _to(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        return {k: v.to(self.device, non_blocking=True) for k, v in batch.items()}

    def _acoustic(self, b: dict[str, torch.Tensor], train: bool) -> dict[str, torch.Tensor]:
        with torch.no_grad():
            mel = self.mel_fn(b["audio"])
            mel_lens = b["mel_lens"].clamp(max=mel.shape[-1])
            prior = hv.prior_batch(b["text_lens"].cpu(), mel_lens.cpu(), mel.shape[-1],
                                   b["tokens"].shape[1]).to(self.device)
            f0 = hv.pitch_track(b["audio"], self.cfg) if self.cfg.variance else None
        out = self.model(b["tokens"], b["text_lens"], mel, mel_lens, speakers=b["speakers"], prior=prior, f0=f0)
        bin_w = 1.0 if (not train or self.step >= self.tc.bin_start) else 0.0
        return hv.acoustic_losses(out, mel, b["text_lens"], mel_lens, bin_weight=bin_w)

    def train_step(self, b: dict[str, torch.Tensor]) -> dict[str, float]:
        self.model.train()
        log: dict[str, float] = {}
        la = self._acoustic(b, True)
        self.opt_a.zero_grad(set_to_none=True)
        la["loss"].backward()
        nn.utils.clip_grad_norm_([p for g in self.opt_a.param_groups for p in g["params"]], self.tc.grad_clip)
        self.opt_a.step()
        log.update({f"a_{k}": float(v.detach()) for k, v in la.items()})

        # the discriminator is most of a step's cost on a GPU without cuDNN (its 2-D convolutions fall
        # back to PyTorch's own kernels); --disc-every k runs it, and the adversarial and
        # feature-matching losses, on every k-th step, while mel and STFT losses run on all of them
        gan = (self.step >= self.tc.disc_start
               and (self.step - self.tc.disc_start) % max(1, self.tc.disc_every) == 0)
        real = b["crops"]
        fake = self.model.vocoder(self.mel_fn(real))
        if gan:
            ld = hv.discriminator_loss(self.disc, fake, real)
            self.opt_d.zero_grad(set_to_none=True)
            ld.backward()
            nn.utils.clip_grad_norm_(self.disc.parameters(), self.tc.grad_clip * 10)
            self.opt_d.step()
            log["d_loss"] = float(ld.detach())
        lv = hv.vocoder_losses(fake, real, self.mel_fn, self.disc if gan else None)
        self.opt_v.zero_grad(set_to_none=True)
        lv["loss"].backward()
        nn.utils.clip_grad_norm_(self.model.vocoder.parameters(), self.tc.grad_clip * 10)
        self.opt_v.step()
        log.update({f"v_{k}": float(v.detach()) for k, v in lv.items()})
        self.scheds[0].step()
        self.scheds[1].step()
        if gan:                               # the discriminator's schedule starts at disc_start
            self.scheds[2].step()
        return log

    @torch.no_grad()
    def validate(self) -> dict[str, float]:
        self.model.eval()
        rng = random.Random(0)  # nosec B311 - seeded for reproducibility (shuffles, splits, jitter); nothing secret
        gen = self.val_set.batches(min(self.tc.batch_size, max(1, len(self.val_set))), rng, self.tc.max_seconds)
        totals: dict[str, float] = {}
        n = 0
        for _ in range(self.tc.val_batches):
            try:
                idx = next(gen)
            except StopIteration:
                break
            b = self._to(collate(self.val_set, idx, self.cfg, self.tc.segment, rng))
            la = self._acoustic(b, False)
            lv = hv.vocoder_losses(self.model.vocoder(self.mel_fn(b["crops"])), b["crops"], self.mel_fn)
            for k, v in {**{f"val_a_{k}": v for k, v in la.items()}, "val_v_mel": lv["mel"]}.items():
                totals[k] = totals.get(k, 0.0) + float(v)
            n += 1
        return {k: v / max(1, n) for k, v in totals.items()}

    @torch.no_grad()
    def sample(self) -> None:
        self.model.eval()
        tok = hv.HyperVoxTokenizer()
        ids = torch.tensor([tok.encode(SAMPLE_TEXT)], device=self.device)
        for spk in range(self.cfg.n_speakers):        # one TTS sample per voice: _tts.wav, _tts_s1.wav, ...
            wav, _ = self.model.synthesize(ids, speakers=torch.tensor([spk], device=self.device))
            name = f"step{self.shown_step:07d}_tts{'' if spk == 0 else f'_s{spk}'}.wav"
            _write_wav(self.out / "samples" / name, wav[0], self.cfg.sample_rate)
        if len(self.val_set):
            real = torch.from_numpy(self.val_set.wav(0)).to(self.device)[None]
            _write_wav(self.out / "samples" / f"step{self.shown_step:07d}_vocoder.wav",
                       self.model.vocoder(self.mel_fn(real))[0], self.cfg.sample_rate)

    # -- loop ------------------------------------------------------------------

    def run(self) -> None:
        tc = self.tc
        stop = {"now": False}

        def _sigint(*_: Any) -> None:
            stop["now"] = True
            print("\nstopping after this step; saving a checkpoint", file=sys.stderr)

        old = signal.signal(signal.SIGINT, _sigint)
        report = self.model.param_report()
        print(f"hyperVox-{tc.preset}: {report['inference_total']:,} inference parameters; "
              f"{len(self.train_set)} train / {len(self.val_set)} val clips; device {self.device}", file=sys.stderr)
        batches = self.train_set.batches(tc.batch_size, self.rng, tc.max_seconds)
        metrics = open(self.out / "metrics.jsonl", "a", encoding="utf-8")
        t0, seen = time.time(), 0
        try:
            while self.step < tc.steps and not stop["now"]:
                b = self._to(collate(self.train_set, next(batches), self.cfg, tc.segment, self.rng))
                log = self.train_step(b)
                self.step += 1
                seen += int(b["audio"].shape[0])
                if self.step % tc.log_every == 0 or self.step == 1:
                    dt = time.time() - t0
                    log.update(step=self.step, global_step=self.shown_step, lr=float(self.scheds[0].get_last_lr()[0]), sec_per_step=dt / max(1, seen) *
                               tc.batch_size)
                    if self.step % tc.save_every == 0:
                        log.update(self.validate())
                    metrics.write(json.dumps(log) + "\n")
                    metrics.flush()
                    print(f"step {self.step:>7}  mel {log['a_mel']:.3f}  dur {log['a_duration']:.3f}  "
                          f"align {log['a_align']:.3f}  "
                          + (f"pitch {log['a_pitch']:.3f}  " if "a_pitch" in log else "")
                          + f"voc {log['v_mel']:.3f}  "
                          f"{log['sec_per_step']:.2f}s/step", file=sys.stderr, flush=True)
                    t0, seen = time.time(), 0
                    self.last_log = log
                saving = self.step % tc.save_every == 0
                if self.step % tc.sample_every == 0 or (saving and self.hub is not None):
                    self.sample()                # with --hub-repo every version gets its own samples
                if saving:
                    self.checkpoint()
        finally:
            signal.signal(signal.SIGINT, old)
            metrics.close()
            if self.step:
                if self.hub is not None and self.step % tc.save_every:
                    self.sample()
                if self.step >= tc.steps and self.cfg.n_speakers > 1:
                    self.merge()                 # the run is done: blend its voices into one
                self.checkpoint()
                print(f"saved step {self.step} to {self.out}", file=sys.stderr)
                if self.hub is not None:
                    self.hub.wait()

    @torch.no_grad()
    def merge(self) -> Path:
        """Blend the trained voices into one: ``model-merged/`` and ``samples/merged_tts.wav``."""
        weights = [float(x) for x in self.tc.merge_weights.split(",")] if self.tc.merge_weights else None
        merged = hv.merge_voices(self.model, weights).eval()
        path = merged.save_pretrained(self.out / "model-merged")
        ids = torch.tensor([hv.HyperVoxTokenizer().encode(SAMPLE_TEXT)], device=self.device)
        wav, _ = merged.synthesize(ids)
        _write_wav(self.out / "samples" / "merged_tts.wav", wav[0], self.cfg.sample_rate)
        blend = ", ".join(f"{n} {w:g}" for n, w in zip(self.train_set.speakers, weights or
                                                        [1.0] * self.cfg.n_speakers, strict=True))
        (self.out / "model-merged" / "MERGED.txt").write_text(
            f"Voices blended at step {self.shown_step}: {blend} (relative weights).\n", encoding="utf-8")
        print(f"merged {self.cfg.n_speakers} voices into one: {path} ({merged.num_params():,} parameters)",
              file=sys.stderr, flush=True)
        return path

    def checkpoint(self) -> None:
        self.save()
        if self.hub is not None:
            self.hub.publish(self.shown_step, self.last_log)


_CARD_HEAD = """---
tags: [text-to-speech, hypervox, hypernix]
datasets: [keithito/lj_speech, n4ze3m/tiny-voca, simon3000/genshin-voice]
language: [en]
---

# hyperVox-{preset} (training in progress)

Checkpoints of a hyperVox-{preset} run: a {params:,}-parameter character-to-waveform TTS model from
[HyperNix](https://github.com/trail-b1az3r/HyperNix-pip) (`hypernix.models.hypervox`, preset `{preset}`),
trained on open female-voice data: {data}.

**This is an unfinished run.** Its quality has not been measured.

Latest: step **{step:,}** of {total:,}.

## Versions

Every checkpoint is uploaded with samples synthesised at that step, newest first. *TTS* reads
"{text}" from text alone, once per voice. *Vocoder* rebuilds a held-out recording from its mel spectrogram, which tests
the vocoder on its own. Each upload is also a commit, so any version can be loaded with `revision=`.

| Step | Mel L1 (train / val) | Duration | Alignment | Pitch | Vocoder mel | TTS sample | Vocoder sample |
| --- | --- | --- | --- | --- | --- | --- | --- |
"""

_CARD_TAIL = """{credits}
## Files

- `ckpt.pt`: the full training state. Put it in `RUN/` and run
  `python -m hypernix.models.hypervox_train train --data DATA --out RUN --preset {preset}` to resume.
- `model/`: weights only, for `hypervox.HyperVoxModel.from_pretrained(...)`.
- `metrics.jsonl`: the training log. `versions.json`: the table above as data. `samples/`: the audio.
"""


_DATA_NOTES = {
    "ljspeech": "[LJSpeech](https://huggingface.co/datasets/keithito/lj_speech) (public domain)",
    "tiny-voca-F2": "[tiny-voca](https://huggingface.co/datasets/n4ze3m/tiny-voca) voice F2 (CC BY 4.0, n4ze3m; "
                    "synthetic, from LibriTTS-R text)",
    "default": "LJSpeech (public domain)",
    "librivox-characters-female": "[librivox-character-voices](https://huggingface.co/datasets/RPGForgeAI/"
                                  "librivox-character-voices) female voices (CC0 / CC BY 4.0, see Credits)",
    "anispeech-female": "part of [AniSpeech](https://huggingface.co/datasets/ShoukanLabs/AniSpeech), "
                        "higher-pitched voices (MIT per its card; anime audio, see Credits)",
    "genshin-en-female": "[genshin-voice](https://huggingface.co/datasets/simon3000/genshin-voice) English lines of "
                         "Lumine, Amber, Jean and Raiden Shogun, merged into one voice (**all rights reserved**, "
                         "see Credits)",
}


class HubPublisher:
    """Uploads a run directory to a Hub repo after every checkpoint, one version per checkpoint.

    Uploads run on a background thread so training never waits for the network. A checkpoint that
    arrives while the previous upload is still going is recorded in ``versions.json`` and goes up
    with the next upload.
    """

    PATTERNS = ["ckpt.pt", "model/*", "model-merged/*", "metrics.jsonl", "versions.json", "samples/*", "README.md"]

    def __init__(self, repo: str, out: Path, preset: str, params: int, total: int, api: Any = None,
                 speakers: list[str] | None = None, sources: list[str] | None = None) -> None:
        self.speakers = speakers or ["default"]
        self.sources = sources or self.speakers     # every data source the model has learned from, for credits
        if api is None:
            from huggingface_hub import HfApi
            api = HfApi()
        self.repo, self.out, self.preset, self.params, self.total, self.api = repo, out, preset, params, total, api
        self.thread: threading.Thread | None = None
        self.errors: list[str] = []
        self.pending: int | None = None    # a version recorded while an upload was running
        path = out / "versions.json"
        self.versions: list[dict[str, Any]] = json.loads(path.read_text(encoding="utf-8")) if path.exists() else []

    def _tts_cell(self, v: dict[str, Any]) -> str:
        names = [v["tts"], *v.get("tts_more", [])]
        if len(names) == 1:
            return self._audio(names[0])
        return "<br>".join(f"{self.speakers[i] if i < len(self.speakers) else i}: {self._audio(n)}"
                           for i, n in enumerate(names))

    def _audio(self, name: str) -> str:
        if not (self.out / "samples" / name).exists():
            return "-"
        return f'<audio controls src="https://huggingface.co/{self.repo}/resolve/main/samples/{name}"></audio>'

    def card(self) -> str:
        latest = self.versions[-1]["step"] if self.versions else 0
        data = ", ".join(_DATA_NOTES.get(sp, sp) for sp in self.sources)
        out = _CARD_HEAD.format(preset=self.preset, params=self.params, step=latest, total=self.total,
                                text=SAMPLE_TEXT, data=data)

        def f(v: dict[str, Any], key: str) -> str:
            return f"{v[key]:.3f}" if isinstance(v.get(key), (int, float)) else "-"

        for v in reversed(self.versions):
            out += (f"| {v['step']:,} | {f(v, 'a_mel')} / {f(v, 'val_a_mel')} | {f(v, 'a_duration')} | "
                    f"{f(v, 'a_align')} | {f(v, 'a_pitch')} | {f(v, 'v_mel')} | {self._tts_cell(v)} | {self._audio(v['vocoder'])} |\n")
        if (self.out / "model-merged" / "config.json").exists():
            note = (self.out / "model-merged" / "MERGED.txt")
            out += ("\n## Merged voice\n\nTraining is done, and its voices are blended into one: `model-merged/` "
                    "(load it with `HyperVoxModel.from_pretrained`). It has a single voice and no speaker switch. "
                    + (note.read_text(encoding="utf-8").strip() if note.exists() else "") + "\n\n"
                    + self._audio("merged_tts.wav") + "\n")
        parts = []
        if "genshin-en-female" in self.sources:
            parts.append(GENSHIN_CREDITS + " This part of the training data is not openly licensed: its rights "
                         "belong to COGNOSPHERE. This repository is private.")
        if "librivox-characters-female" in self.sources:
            parts.append(LIBRIVOX_CREDITS)
        if "anispeech-female" in self.sources:
            parts.append(ANISPEECH_CREDITS)
        credits = ("\n## Credits\n\n" + "\n\n".join(parts) + "\n") if parts else ""
        return out + _CARD_TAIL.format(preset=self.preset, credits=credits)

    def publish(self, step: int, log: dict[str, Any]) -> None:
        keys = ("a_mel", "a_duration", "a_align", "a_pitch", "a_energy", "v_mel", "val_a_mel", "val_v_mel")
        entry = {"step": step, "time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                 **{k: float(log[k]) for k in keys if k in log},
                 "tts": f"step{step:07d}_tts.wav", "vocoder": f"step{step:07d}_vocoder.wav",
                 "tts_more": [f"step{step:07d}_tts_s{k}.wav" for k in range(1, len(self.speakers))]}
        self.versions = [v for v in self.versions if v["step"] != step] + [entry]
        (self.out / "versions.json").write_text(json.dumps(self.versions, indent=1), encoding="utf-8")
        (self.out / "README.md").write_text(self.card(), encoding="utf-8")
        if self.thread is not None and self.thread.is_alive():
            self.pending = step          # the next upload (or wait()) carries this version
            return
        self.pending = None
        self.thread = threading.Thread(target=self._upload, args=(step,), daemon=True)
        self.thread.start()

    def _upload(self, step: int) -> None:
        try:
            self.api.upload_folder(repo_id=self.repo, folder_path=str(self.out), allow_patterns=self.PATTERNS,
                                   commit_message=f"hyperVox-{self.preset} step {step}")
            print(f"uploaded step {step} to {self.repo}", file=sys.stderr, flush=True)
        except Exception as exc:  # noqa: BLE001 - a failed upload must not stop training
            self.errors.append(f"step {step}: {type(exc).__name__}: {exc}")
            print(f"upload of step {step} failed ({type(exc).__name__}); the next checkpoint retries",
                  file=sys.stderr, flush=True)

    def wait(self) -> None:
        """Finish uploading, including a version recorded while the last upload was running."""
        if self.thread is not None:
            self.thread.join()
        if self.pending is not None:
            step, self.pending = self.pending, None
            self._upload(step)


def train(tc: TrainConfig) -> Path:
    trainer = _Trainer(tc)
    trainer.run()
    return trainer.out


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m hypernix.models.hypervox_train", description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare", help="download female-voice datasets and write them for training")
    p.add_argument("--out", required=True)
    p.add_argument("--datasets", default="ljspeech", help=f"comma-separated, from: {', '.join(SOURCES)}")
    p.add_argument("--val", type=int, default=100, help="clips held out for validation, per speaker")
    mg = sub.add_parser("merge", help="blend a saved multi-voice model's voices into one")
    mg.add_argument("--model", required=True, help="a save_pretrained folder, e.g. RUN/model")
    mg.add_argument("--out", required=True)
    mg.add_argument("--weights", default="", help='one per voice, e.g. "1,1,2"; default equal')
    sv = sub.add_parser("swap-vocoder", help="give a saved model another saved model's vocoder")
    sv.add_argument("--model", required=True, help="the model to keep, e.g. RUN/model-merged")
    sv.add_argument("--vocoder-from", required=True, help="the model whose vocoder to use")
    sv.add_argument("--out", required=True)
    t = sub.add_parser("train", help="train (resumes from OUT/ckpt.pt when it exists)")
    defaults = TrainConfig(data="", out="")
    t.add_argument("--data", required=True)
    t.add_argument("--out", required=True)
    for f, v in vars(defaults).items():
        if f in ("data", "out"):
            continue
        t.add_argument("--" + f.replace("_", "-"), type=type(v), default=v)
    args = ap.parse_args(argv)
    if args.cmd == "prepare":
        out = prepare(args.out, [d.strip() for d in args.datasets.split(",") if d.strip()], val=args.val)
        print(json.loads((out / "meta.json").read_text(encoding="utf-8")))
        return 0
    if args.cmd == "swap-vocoder":
        swapped = hv.swap_vocoder(hv.HyperVoxModel.from_pretrained(args.model),
                                  hv.HyperVoxModel.from_pretrained(args.vocoder_from))
        print(swapped.save_pretrained(args.out), f"{swapped.num_params():,} parameters")
        return 0
    if args.cmd == "merge":
        weights = [float(x) for x in args.weights.split(",")] if args.weights else None
        merged = hv.merge_voices(hv.HyperVoxModel.from_pretrained(args.model), weights)
        print(merged.save_pretrained(args.out), f"{merged.num_params():,} parameters")
        return 0
    known = set(vars(defaults))
    train(TrainConfig(**{k: v for k, v in vars(args).items() if k in known}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
