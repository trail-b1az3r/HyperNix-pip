"""hypernix.models.hypervox_flow — hyperVox v2: a Phonon / Pocket TTS style flow-matching TTS.

New in 0.73.4.dev3, experimental. It replaces the FastSpeech-style hyperVox (:mod:`hypernix.models.hypervox`)
with the architecture of Gradium's Phonon (``gradium/phonon-31m-en``, Apache 2.0), which builds on Kyutai's
Pocket TTS:

* A causal transformer reads the text (SentencePiece, Phonon's Apache-2.0 tokenizer) and then the audio, one
  80 ms frame at a time (12.5 Hz), as continuous 32-dimensional codec latents.
* A flow head (an MLP with adaptive layer norm) turns each position's hidden state into the next latent, trained
  with Lagrangian self-distillation (LSD) so that it samples in one step; an end-of-speech head says when to stop.
* A neural codec turns the latents into 24 kHz audio. Gradium publishes only its codec's decoder, so this model
  uses Kyutai's Pocket TTS codec (``eustlb/pocket-tts-audio-tokenizer``, a conversion of Kyutai's CC BY 4.0 codec),
  whose encoder makes the training targets and whose decoder speaks them. The two codecs' latent spaces differ
  (decoding Kyutai latents with Gradium's decoder gives 2.45 mel L1 against 0.65 with Kyutai's own), so the
  released Phonon weights cannot be fine-tuned on new audio: this model is trained from scratch.

The network itself is ``transformers``' ``GradiumPhononTTSForConditionalGeneration`` (Transformers 5.21 or later),
whose training loss is Kyutai's LSD recipe: built from a config here, never from Gradium's weights.

:func:`prepare` encodes :class:`~hypernix.models.hypervox_train.ClipStore` audio into a :class:`LatentStore` once;
:func:`train` trains one model on it, one voice, and can upload every checkpoint to a Hub repo with a sample.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import signal
import sys
import threading
import time
import unicodedata
import wave
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

import numpy as np
import torch

__all__ = ["PRESETS", "PHONON_REPO", "CODEC_REPO", "build_config", "new_model", "normalize_text", "LatentStore",
           "prepare", "FlowTrainConfig", "train", "main"]

PHONON_REPO = "gradium/phonon-31m-en"                               # Apache 2.0: tokenizer and architecture
PHONON_REVISION = "a924866d9e6e2ad91fc3c797d3ef28587f021026"
CODEC_REPO = "eustlb/pocket-tts-audio-tokenizer"                    # Kyutai's Pocket TTS codec (CC BY 4.0)
CODEC_REVISION = "cb8ae9c090fd05162f86d9d9b1cd1c359a2b240f"
SAMPLE_RATE = 24000
FRAME_RATE = 12.5
FRAME_SAMPLES = 1920
LATENT_DIM = 32
SAMPLE_TEXT = "The quick brown fox jumps over the lazy dog, and then it rests."

# Vocabulary positions of the special tokens (phonon-31m-en's tokenizer), not credentials.
_TOKEN_IDS = {"audio_bos_token_id": 4, "audio_prompt_token_id": 5, "audio_latent_token_id": 6, "pad_token_id": 3, "bos_token_id": None, "eos_token_id": None}  # nosec B105 - token ids, not credentials  # noqa: E501
# phonon-31m-en's config.json (Apache 2.0), the parts that define the network; presets override the sizes.
_BASE: dict[str, Any] = {
    "vocab_size": 4001, "hidden_size": 512, "intermediate_size": 2048, "num_hidden_layers": 6,
    "num_attention_heads": 8, "num_key_value_heads": 8, "head_dim": 64, "hidden_act": "gelu",
    "latent_dim": 32, "audio_prompt_dim": 512, "frame_rate": FRAME_RATE, "max_position_embeddings": 8192,
    "layer_norm_eps": 1e-05, "rope_parameters": {"rope_theta": 10000.0, "rope_type": "default"},
    "attention_bias": False, "attention_dropout": 0.0, "initializer_range": 0.02,
    **_TOKEN_IDS, "num_speakers": 1, "num_speakers_embedding_dim": 16,
    "num_speakers_vocab_size": 32, "duration_delta": 0.0, "duration_delta_embedding_dim": 128,
    "duration_delta_max_period": 10000.0, "duration_delta_scale": 1000.0, "use_cache": True,
    "flow_head_config": {"condition_dim": 512, "flow_type": "lsd", "frequency_embedding_size": 256,
                         "hidden_act": "silu", "hidden_size": 512, "latent_dim": 32, "layer_norm_eps": 1e-06,
                         "max_period": 10000.0, "num_hidden_layers": 6, "rms_norm_eps": 1e-05},
}

#: (d_model, FFN, layers, heads, flow hidden, flow layers). ``31m`` is phonon-31m-en's own size; ``7m`` and
#: ``40m`` are scaled by us (phonon-6.8m and -40m are gated, their configs unread).
PRESETS: dict[str, tuple[int, int, int, int, int, int]] = {
    "7m": (224, 896, 6, 4, 256, 6),      # 7,115,969 parameters
    "31m": (512, 2048, 6, 8, 512, 6),    # 30,786,113
    "40m": (512, 2048, 8, 8, 576, 6),    # 39,522,113
}


def _hide_broken_torchvision() -> None:
    """A torchvision built for another CUDA than PyTorch raises on import, and transformers imports it whenever it is
    installed; TTS needs none of it, so such a torchvision is reported to transformers as missing."""
    if "transformers.image_utils" in sys.modules:
        return
    try:
        import torchvision  # noqa: F401
    except Exception:  # noqa: BLE001 - any failure means it is unusable here
        for name in [n for n in sys.modules if n == "torchvision" or n.startswith("torchvision.")]:
            del sys.modules[name]
        import transformers.utils as tu
        import transformers.utils.import_utils as iu

        def _no() -> bool:
            return False

        iu.is_torchvision_available = tu.is_torchvision_available = _no
        print("torchvision fails to import here; transformers will run without it", file=sys.stderr)


def _transformers():
    _hide_broken_torchvision()
    try:
        from transformers import GradiumPhononTTSConfig, GradiumPhononTTSForConditionalGeneration
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise SystemExit("hyperVox v2 needs transformers 5.21 or later: pip install -U 'transformers>=5.21'") from exc
    return GradiumPhononTTSConfig, GradiumPhononTTSForConditionalGeneration


def build_config(preset: str = "31m", **changes: Any):
    """A ``GradiumPhononTTSConfig`` of the given size (no download)."""
    if preset not in PRESETS:
        raise ValueError(f"unknown preset {preset!r}; choose from {', '.join(PRESETS)}")
    config_cls, _ = _transformers()
    d, ff, layers, heads, fh, fl = PRESETS[preset]
    cfg: dict[str, Any] = {**_BASE, "hidden_size": d, "intermediate_size": ff, "num_hidden_layers": layers,
           "num_attention_heads": heads, "num_key_value_heads": heads, "head_dim": d // heads}
    flow_cfg: dict[str, Any] = {**_BASE["flow_head_config"], "hidden_size": fh, "num_hidden_layers": fl,
                                "condition_dim": d}
    flow = changes.pop("flow_head_config", {})
    cfg.update(changes)
    flow_cfg.update(flow)
    cfg["flow_head_config"] = flow_cfg
    return config_cls(**cfg)


def new_model(preset: str = "31m", **changes: Any):
    _, model_cls = _transformers()
    return model_cls(build_config(preset, **changes))


def num_params(model) -> int:
    """Parameters that synthesis uses (the training-only loss weighting left out)."""
    return sum(p.numel() for n, p in model.named_parameters() if not n.startswith("loss_weighting"))


# ---------------------------------------------------------------------------
# Text
# ---------------------------------------------------------------------------

def normalize_text(text: str) -> str:
    """NFKC, numbers spelled out, quotes straightened, whitespace collapsed; case and punctuation kept."""
    from .hypervox import _number_words
    text = unicodedata.normalize("NFKC", text or "")
    text = text.replace("\u2019", "'").replace("\u2018", "'").replace("\u201c", '"').replace("\u201d", '"')
    text = re.sub(r"(?<=\d),(?=\d{3}\b)", "", text)
    text = re.sub(r"\d{1,12}", lambda m: " " + _number_words(int(m.group())) + " ", text)
    text = re.sub(r"\s+([.,!?;:])", r"\1", text)
    return re.sub(r"\s+", " ", text).strip()


def load_tokenizer(revision: str = PHONON_REVISION):
    _hide_broken_torchvision()
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(PHONON_REPO, revision=revision)


def text_ids(tokenizer, text: str) -> list[int]:
    return list(tokenizer(normalize_text(text), add_special_tokens=False)["input_ids"])


# ---------------------------------------------------------------------------
# Codec
# ---------------------------------------------------------------------------

def load_codec(device: str | torch.device = "cpu", revision: str = CODEC_REVISION):
    _hide_broken_torchvision()
    from transformers import PocketTTSAudioTokenizerModel
    return PocketTTSAudioTokenizerModel.from_pretrained(CODEC_REPO, revision=revision).to(device).eval()


@torch.no_grad()
def encode(codec, wavs: list[np.ndarray]) -> list[np.ndarray]:
    """24 kHz float waveforms -> ``(frames, 32)`` latents each (batched, right-padded to whole frames)."""
    device = next(codec.parameters()).device
    frames = [max(1, math.ceil(len(w) / FRAME_SAMPLES)) for w in wavs]
    batch = torch.zeros(len(wavs), 1, max(frames) * FRAME_SAMPLES, device=device)
    for i, w in enumerate(wavs):
        batch[i, 0, : len(w)] = torch.from_numpy(w).to(device)
    lat = codec.encode(batch).latents
    return [lat[i, :n].float().cpu().numpy() for i, n in enumerate(frames)]


@torch.no_grad()
def decode(codec, latents: torch.Tensor) -> torch.Tensor:
    """``(B, frames, 32)`` latents -> ``(B, samples)`` 24 kHz audio."""
    device = next(codec.parameters()).device
    return codec.decode(latents.to(device)).audio_values[:, 0]


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

class LatentStore:
    """Prepared training data: ``latents.f16`` (all frames, 32 values each) and ``index.jsonl``."""

    def __init__(self, root: str | Path, split: str = "train") -> None:
        self.root = Path(root)
        self.meta = json.loads((self.root / "meta.json").read_text(encoding="utf-8"))
        self.latents = np.memmap(self.root / "latents.f16", dtype=np.float16, mode="r").reshape(-1, LATENT_DIM)
        with open(self.root / "index.jsonl", encoding="utf-8") as f:
            self.rows = [r for r in map(json.loads, f) if r["split"] == split]

    def __len__(self) -> int:
        return len(self.rows)

    def clip(self, i: int) -> np.ndarray:
        r = self.rows[i]
        return np.asarray(self.latents[r["offset"]: r["offset"] + r["frames"]], dtype=np.float32)

    def batches(self, max_frames: int, rng: random.Random, max_clip_frames: int = 375):
        """Endless batches of similar-length clips, each batch holding at most ``max_frames`` frames in all."""
        usable = [i for i, r in enumerate(self.rows) if 1 <= r["frames"] <= max_clip_frames and r["ids"]]
        while True:
            order = usable[:]
            rng.shuffle(order)
            batches, pool = [], 4096
            for start in range(0, len(order), pool):
                chunk = sorted(order[start: start + pool], key=lambda i: self.rows[i]["frames"])
                cur: list[int] = []
                for i in chunk:
                    longest = max([self.rows[j]["frames"] for j in cur] + [self.rows[i]["frames"]])
                    if cur and longest * (len(cur) + 1) > max_frames:
                        batches.append(cur)
                        cur = []
                    cur.append(i)
                if cur:
                    batches.append(cur)
            rng.shuffle(batches)
            yield from batches


def prepare(stores: list[str], out: str | Path, device: str = "auto", max_seconds: float = 30.0, val: int = 50,
            codec=None, tokenizer=None, batch_seconds: float = 240.0) -> Path:
    """Encode ClipStores (any rate; resampled to 24 kHz) into one :class:`LatentStore`, as ONE voice."""
    from .hypervox_train import ClipStore, _resample
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device.startswith("cuda") and torch.cuda.get_device_capability() < (7, 5):
        torch.backends.cudnn.enabled = False               # cuDNN 9 refuses Pascal (GTX 10xx)
    codec = codec or load_codec(device)
    tokenizer = tokenizer or load_tokenizer()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rows, offset, sources = [], 0, []
    with open(out / "latents.f16.tmp", "wb") as f:
        for root in stores:
            clips = ClipStore(root, "train").rows + ClipStore(root, "val").rows
            store = ClipStore(root, "train")
            audio, rate = store.audio, store.sample_rate
            names = store.speakers
            todo = [r for r in clips if r["length"] <= max_seconds * rate]
            todo.sort(key=lambda r: r["length"])
            i = 0
            while i < len(todo):
                group: list[dict[str, Any]] = []
                total = 0
                while i < len(todo) and (not group or total + todo[i]["length"] <= batch_seconds * rate):
                    group.append(todo[i])
                    total += todo[i]["length"]
                    i += 1
                wavs = [_resample(np.asarray(audio[r["offset"]: r["offset"] + r["length"]], dtype=np.int16),
                                  rate, SAMPLE_RATE).astype(np.float32) / 32768.0 for r in group]
                for r, lat in zip(group, encode(codec, wavs), strict=True):
                    f.write(lat.astype(np.float16).tobytes())
                    src = names[int(r.get("speaker", 0))] if names else "default"
                    rows.append({"id": r["id"], "text": r["text"], "ids": text_ids(tokenizer, r["text"]),
                                 "offset": offset, "frames": int(lat.shape[0]), "source": src})
                    offset += int(lat.shape[0])
                print(f"  {root}: {i}/{len(todo)} clips encoded", file=sys.stderr, flush=True)
            sources += [s for s in names if s not in sources]
    os.replace(out / "latents.f16.tmp", out / "latents.f16")
    held: set[int] = set()
    for src in {r["source"] for r in rows}:
        mine = [i for i, r in enumerate(rows) if r["source"] == src]
        held.update(mine[:: max(1, len(mine) // val)][:val])       # spread over lengths, val per source
    with open(out / "index.jsonl", "w", encoding="utf-8") as f:
        for i, r in enumerate(rows):
            f.write(json.dumps({**r, "split": "val" if i in held else "train"}) + "\n")
    (out / "meta.json").write_text(json.dumps({"clips": len(rows), "frames": offset, "sources": sources,
                                               "frame_rate": FRAME_RATE, "sample_rate": SAMPLE_RATE,
                                               "codec": f"{CODEC_REPO}@{CODEC_REVISION}",
                                               "tokenizer": f"{PHONON_REPO}@{PHONON_REVISION}"}), encoding="utf-8")
    return out


def collate(store: LatentStore, idx: list[int], config) -> dict[str, torch.Tensor]:
    """Rows of ``text <|audio_bos|> <|audio_latent|> x frames``, right-padded, with their target latents."""
    bos, lat, pad = config.audio_bos_token_id, config.audio_latent_token_id, config.pad_token_id
    seqs = [store.rows[i]["ids"] + [bos] + [lat] * store.rows[i]["frames"] for i in idx]
    frames = [store.rows[i]["frames"] for i in idx]
    L, F = max(map(len, seqs)), max(frames)
    input_ids = torch.full((len(idx), L), pad, dtype=torch.long)
    attention_mask = torch.zeros(len(idx), L, dtype=torch.long)
    labels = torch.zeros(len(idx), F, LATENT_DIM)
    labels_mask = torch.zeros(len(idx), F, dtype=torch.long)
    for b, (s, i) in enumerate(zip(seqs, idx, strict=True)):
        input_ids[b, : len(s)] = torch.tensor(s)
        attention_mask[b, : len(s)] = 1
        labels[b, : frames[b]] = torch.from_numpy(store.clip(i))
        labels_mask[b, : frames[b]] = 1
    return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels, "labels_mask": labels_mask}


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

@dataclass
class FlowTrainConfig:
    data: str
    out: str
    preset: str = "31m"
    device: str = "auto"
    steps: int = 150_000
    max_frames: int = 2000           # frames per batch (2000 = 160 s of audio)
    max_seconds: float = 30.0
    lr: float = 3e-4
    warmup: int = 2000
    grad_clip: float = 1.0
    log_every: int = 50
    save_every: int = 1000
    val_batches: int = 4
    hub_repo: str = ""
    name: str = "hyperVox v2"        # the model's name on its Hub card and in upload commits
    seed: int = 1234
    threads: int = 0


def _schedule(warmup: int, total: int, floor: float = 0.05):
    def f(step: int) -> float:
        if step < warmup:
            return (step + 1) / warmup
        t = min(1.0, (step - warmup) / max(1, total - warmup))
        return floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * t))
    return f


def _write_wav(path: Path, wav: torch.Tensor) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm = (wav.detach().float().cpu().clamp(-1, 1).numpy() * 32767).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SAMPLE_RATE)
        w.writeframes(pcm.tobytes())


class FlowPublisher:
    """Every checkpoint to a Hub repo as a version with its sample; the card lists them, newest first."""

    PATTERNS = ["ckpt.pt", "model/*", "metrics.jsonl", "versions.json", "samples/*", "README.md"]

    def __init__(self, repo: str, out: Path, preset: str, params: int, total: int, sources: list[str],
                 api: Any = None, name: str = "hyperVox v2") -> None:
        self.name = name
        if api is None:
            from huggingface_hub import HfApi
            api = HfApi()
        self.repo, self.out, self.preset, self.params, self.total, self.sources, self.api = (
            repo, out, preset, params, total, sources, api)
        self.thread: threading.Thread | None = None
        self.pending: int | None = None
        path = out / "versions.json"
        self.versions: list[dict[str, Any]] = json.loads(path.read_text(encoding="utf-8")) if path.exists() else []

    def card(self) -> str:
        from .hypervox_train import (
            _DATA_NOTES,
            ANISPEECH_CREDITS,
            GENSHIN_CREDITS,
            LIBRIVOX_CREDITS,
        )
        latest = self.versions[-1]["step"] if self.versions else 0
        data = ", ".join(_DATA_NOTES.get(s, s) for s in self.sources)
        out = (f"---\ntags: [text-to-speech, hypervox, hypernix, flow-matching]\nlanguage: [en]\n---\n\n"
               f"# {self.name} ({self.preset}, training in progress)\n\n"
               f"{self.name} is a {self.params:,}-parameter flow-matching TTS model (hyperVox v2) with the architecture of "
               f"[Phonon](https://huggingface.co/gradium/phonon-31m-en) (Apache 2.0), which builds on Kyutai's "
               f"Pocket TTS, trained from scratch in [HyperNix](https://github.com/trail-b1az3r/HyperNix-pip) "
               f"(`hypernix.models.hypervox_flow`) on one blended female voice from: {data}.\n\n"
               f"**This is an unfinished run.** Its quality has not been measured.\n\n"
               f"Latest: step **{latest:,}** of {self.total:,}.\n\n## Versions\n\n"
               f"Each checkpoint is uploaded with a sample of \"{SAMPLE_TEXT}\", newest first.\n\n"
               "| Step | Loss (train / val) | Sample |\n| --- | --- | --- |\n")
        for v in reversed(self.versions):
            tl = f"{v['loss']:.3f}" if "loss" in v else "-"
            vl = f"{v['val_loss']:.3f}" if "val_loss" in v else "-"
            audio = (f'<audio controls src="https://huggingface.co/{self.repo}/resolve/main/samples/{v["sample"]}">'
                     "</audio>" if (self.out / "samples" / v["sample"]).exists() else "-")
            out += f"| {v['step']:,} | {tl} / {vl} | {audio} |\n"
        parts = ["Architecture: Gradium Phonon (Apache 2.0), building on Kyutai's Pocket TTS; the network is "
                 "`transformers`' `GradiumPhononTTSForConditionalGeneration`. Tokenizer: phonon-31m-en's (Apache 2.0). "
                 "Codec: Kyutai's Pocket TTS audio tokenizer (CC BY 4.0), via `eustlb/pocket-tts-audio-tokenizer`."]
        if "genshin-en-female" in self.sources:
            parts.append(GENSHIN_CREDITS + " This part of the training data is not openly licensed: its rights belong "
                         "to COGNOSPHERE. This repository is private.")
        if "librivox-characters-female" in self.sources:
            parts.append(LIBRIVOX_CREDITS)
        if "anispeech-female" in self.sources:
            parts.append(ANISPEECH_CREDITS)
        out += "\n## Credits\n\n" + "\n\n".join(parts) + "\n"
        out += ("\n## Files\n\n- `ckpt.pt`: the full training state (resume with "
                "`python -m hypernix.models.hypervox_flow train --data DATA --out RUN`).\n"
                "- `model/`: the weights, for `GradiumPhononTTSForConditionalGeneration.from_pretrained`; decode "
                "its latents with `eustlb/pocket-tts-audio-tokenizer`.\n")
        return out

    def publish(self, step: int, log: dict[str, Any]) -> None:
        entry: dict[str, Any] = {"step": step, "time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                                 "sample": f"step{step:07d}.wav"}
        entry.update({k: float(log[k]) for k in ("loss", "val_loss") if k in log})
        self.versions = [v for v in self.versions if v["step"] != step] + [entry]
        (self.out / "versions.json").write_text(json.dumps(self.versions, indent=1), encoding="utf-8")
        (self.out / "README.md").write_text(self.card(), encoding="utf-8")
        if self.thread is not None and self.thread.is_alive():
            self.pending = step
            return
        self.pending = None
        self.thread = threading.Thread(target=self._upload, args=(step,), daemon=True)
        self.thread.start()

    def _upload(self, step: int) -> None:
        try:
            self.api.upload_folder(repo_id=self.repo, folder_path=str(self.out), allow_patterns=self.PATTERNS,
                                   commit_message=f"{self.name} {self.preset} step {step}")
            print(f"uploaded step {step} to {self.repo}", file=sys.stderr, flush=True)
        except Exception as exc:  # noqa: BLE001 - a failed upload must not stop training
            print(f"upload of step {step} failed ({type(exc).__name__}); the next checkpoint retries",
                  file=sys.stderr, flush=True)

    def wait(self) -> None:
        if self.thread is not None:
            self.thread.join()
        if self.pending is not None:
            step, self.pending = self.pending, None
            self._upload(step)


class _Trainer:
    def __init__(self, tc: FlowTrainConfig, codec=None, tokenizer=None, api=None) -> None:
        self.tc = tc
        if tc.threads:
            torch.set_num_threads(tc.threads)
        dev = tc.device if tc.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
        self.device = torch.device(dev)
        if self.device.type == "cuda" and torch.cuda.get_device_capability(self.device) < (7, 5):
            torch.backends.cudnn.enabled = False            # cuDNN 9 refuses Pascal; PyTorch's own kernels run
            print("cuDNN off: this GPU is below compute capability 7.5", file=sys.stderr)
        self.out = Path(tc.out)
        self.out.mkdir(parents=True, exist_ok=True)
        self.train_set, self.val_set = LatentStore(tc.data, "train"), LatentStore(tc.data, "val")
        torch.manual_seed(tc.seed)
        self.rng = random.Random(tc.seed)  # nosec B311 - seeded for reproducibility (shuffles, splits, jitter); nothing secret
        self.model = new_model(tc.preset).to(self.device)
        self.config = self.model.config
        self.opt = torch.optim.AdamW(self.model.parameters(), lr=tc.lr, betas=(0.9, 0.95), weight_decay=0.01)
        self.sched = torch.optim.lr_scheduler.LambdaLR(self.opt, _schedule(tc.warmup, tc.steps))
        self.step = 0
        self.last_log: dict[str, Any] = {}
        self._codec, self._tokenizer = codec, tokenizer
        self._resume()
        sources = self.train_set.meta.get("sources", [])
        self.hub = (FlowPublisher(tc.hub_repo, self.out, tc.preset, num_params(self.model), tc.steps, sources,
                                  api=api, name=tc.name) if tc.hub_repo else None)

    @property
    def codec(self):
        if self._codec is None:
            self._codec = load_codec(self.device)
        return self._codec

    @property
    def tokenizer(self):
        if self._tokenizer is None:
            self._tokenizer = load_tokenizer()
        return self._tokenizer

    def save(self) -> None:
        state = {"step": self.step, "model": self.model.state_dict(), "opt": self.opt.state_dict(),
                 "sched": self.sched.state_dict(), "preset": self.tc.preset, "train": vars(self.tc),
                 "rng_py": self.rng.getstate(), "rng_torch": torch.get_rng_state()}
        tmp = self.out / "ckpt.pt.tmp"
        torch.save(state, tmp)
        os.replace(tmp, self.out / "ckpt.pt")
        self.model.save_pretrained(self.out / "model")

    def _resume(self) -> None:
        path = self.out / "ckpt.pt"
        if not path.exists():
            return
        state = torch.load(path, map_location=self.device, weights_only=True)
        if state["preset"] != self.tc.preset:
            raise SystemExit(f"{path} is preset {state['preset']!r}, not {self.tc.preset!r}; use another --out")
        self.model.load_state_dict(state["model"])
        self.opt.load_state_dict(state["opt"])
        self.sched.load_state_dict(state["sched"])
        self.step = int(state["step"])
        self.rng.setstate(state["rng_py"])
        torch.set_rng_state(state["rng_torch"].to("cpu", torch.uint8))
        print(f"resumed from step {self.step}", file=sys.stderr)

    def _batch(self, store: LatentStore, idx: list[int]) -> dict[str, torch.Tensor]:
        return {k: v.to(self.device) for k, v in collate(store, idx, self.config).items()}

    def train_step(self, b: dict[str, torch.Tensor]) -> float:
        self.model.train()
        loss = self.model(**b).loss
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.tc.grad_clip)
        self.opt.step()
        self.sched.step()
        return float(loss.detach())

    @torch.no_grad()
    def validate(self) -> float:
        self.model.eval()
        gen = self.val_set.batches(self.tc.max_frames, random.Random(0),  # nosec B311 - fixed-seed batch order
                                   int(self.tc.max_seconds * FRAME_RATE))
        losses = []
        for _ in range(self.tc.val_batches):
            try:
                losses.append(float(self.model(**self._batch(self.val_set, next(gen))).loss))
            except StopIteration:
                break
        return sum(losses) / max(1, len(losses))

    @torch.no_grad()
    def sample(self) -> None:
        self.model.eval()
        ids = text_ids(self.tokenizer, SAMPLE_TEXT) + [self.config.audio_bos_token_id]
        x = torch.tensor([ids], device=self.device)
        out = self.model.generate(input_ids=x, attention_mask=torch.ones_like(x), do_sample=True, temperature=0.3,
                                  max_new_tokens=int(12 * FRAME_RATE), return_dict_in_generate=True)
        wav = decode(self.codec, out.audio_latents)
        _write_wav(self.out / "samples" / f"step{self.step:07d}.wav", wav[0])

    def checkpoint(self) -> None:
        self.sample()
        self.save()
        if self.hub is not None:
            self.hub.publish(self.step, self.last_log)

    def run(self) -> None:
        tc = self.tc
        stop = {"now": False}

        def _sigint(*_: Any) -> None:
            stop["now"] = True
            print("\nstopping after this step; saving a checkpoint", file=sys.stderr)

        old = signal.signal(signal.SIGINT, _sigint)
        print(f"hyperVox v2 {tc.preset}: {num_params(self.model):,} parameters; {len(self.train_set)} train / "
              f"{len(self.val_set)} val clips; device {self.device}", file=sys.stderr, flush=True)
        batches = self.train_set.batches(tc.max_frames, self.rng, int(tc.max_seconds * FRAME_RATE))
        metrics = open(self.out / "metrics.jsonl", "a", encoding="utf-8")
        t0 = time.time()
        try:
            while self.step < tc.steps and not stop["now"]:
                b = self._batch(self.train_set, next(batches))
                loss = self.train_step(b)
                self.step += 1
                if self.step % tc.log_every == 0 or self.step == 1:
                    log = {"step": self.step, "loss": loss, "lr": float(self.sched.get_last_lr()[0]),
                           "sec_per_step": (time.time() - t0) / (1 if self.step == 1 else tc.log_every),
                           "frames": int(b["labels_mask"].sum())}
                    if self.step % tc.save_every == 0:
                        log["val_loss"] = self.validate()
                    metrics.write(json.dumps(log) + "\n")
                    metrics.flush()
                    print(f"step {self.step:>7}  loss {loss:.4f}" + (f"  val {log['val_loss']:.4f}" if "val_loss" in log
                          else "") + f"  {log['sec_per_step']:.2f}s/step", file=sys.stderr, flush=True)
                    self.last_log = log
                    t0 = time.time()
                if self.step % tc.save_every == 0:
                    self.checkpoint()
        finally:
            signal.signal(signal.SIGINT, old)
            metrics.close()
            if self.step:
                if self.step % tc.save_every:                  # a save step already checkpointed
                    self.checkpoint()
                print(f"saved step {self.step} to {self.out}", file=sys.stderr)
                if self.hub is not None:
                    self.hub.wait()


def train(tc: FlowTrainConfig, **inject: Any) -> Path:
    t = _Trainer(tc, **inject)
    t.run()
    return t.out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m hypernix.models.hypervox_flow", description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare", help="encode ClipStores (from hypervox_train prepare) into codec latents")
    p.add_argument("--stores", required=True, help="comma-separated ClipStore folders")
    p.add_argument("--out", required=True)
    p.add_argument("--device", default="auto")
    p.add_argument("--max-seconds", type=float, default=30.0)
    p.add_argument("--val", type=int, default=50, help="clips held out per source")
    t = sub.add_parser("train", help="train one model (resumes from OUT/ckpt.pt when it exists)")
    for f in fields(FlowTrainConfig):
        default = getattr(FlowTrainConfig("", ""), f.name)
        t.add_argument("--" + f.name.replace("_", "-"), type=type(default) if f.name not in ("data", "out") else str,
                       default=None if f.name in ("data", "out") else default, required=f.name in ("data", "out"))
    args = ap.parse_args(argv)
    if args.cmd == "prepare":
        out = prepare([s for s in args.stores.split(",") if s], args.out, device=args.device,
                      max_seconds=args.max_seconds, val=args.val)
        print(json.loads((out / "meta.json").read_text(encoding="utf-8")))
        return 0
    train(FlowTrainConfig(**{f.name: getattr(args, f.name) for f in fields(FlowTrainConfig)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
