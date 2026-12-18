"""hyperNix0xv4ximage — images into HyperNix0xV4 and V4.1 models.

A V4.x model (``-E v4``, ``v4-moe``, ``v4.1``, ``v4.1-moe``) gets eyes from
a released vision encoder: Qwen3.8's, Qwen4's or LFM3's
(:mod:`hypernix.models.hnx0xv4ximage_encoders`). Three parts:

* **The encoder**, downloaded and extracted on its own
  (``hnx image4 get-encoder qwen4 -o ./qwen4-eye``): the vision tower and
  its own merger/projector, so each image becomes one token per 2x2 block of
  16-pixel patches, in that model's embedding width (5120 for Qwen3.8, 2048
  for Qwen4 and LFM3). Frozen unless you train it.
* **The adapter**, new and small: RMSNorm, then a two-layer GELU MLP from the
  encoder's width to the V4.x model's ``d_model``. This is what a first
  training run teaches.
* **The V4.x text model**, unchanged. Each ``<image>`` in the prompt is
  replaced by the image's tokens at the embedding level
  (``forward(..., inputs_embeds=)``); the Engram n-gram memory sees the
  model's pad id at those positions.

::

    from hypernix.models import hnx0xv4ximage as v4x
    from hypernix.models import hnx0xv4ximage_encoders as enc

    enc.download("qwen4", "./qwen4-eye")
    model = v4x.fuse("./qwen4-eye", "./my-v4.1")
    v4x.train(model, "captions.jsonl", stage="adapter", steps=2000)
    model.save("./my-v4.1-eye")
    print(model.generate("photo.jpg", "Describe the image."))

A JSONL row is ``{"image": PATH, "text": CAPTION}`` or ``{"image",
"prompt", "response"}``; ``"image"`` may be a list, and a relative path is
read from beside the file. Prompts use the hnx47847 ChatML turns when the
tokenizer has them.
"""
from __future__ import annotations

import json
import math
import random
import shutil
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import hnx0xv4ximage_encoders as encoders
from .hnx0xv4 import RMSNorm
from .hnx0xv4ximage_encoders import ENCODERS, EncoderError, ImageEncoder

__all__ = [
    "ARCH",
    "ENCODERS",
    "FUSED_ARCH",
    "IMAGE_TOKEN",
    "STAGES",
    "V4X_FAMILY",
    "Adapter",
    "ImageV4Error",
    "ImageV4Model",
    "TrainReport",
    "fuse",
    "load",
    "load_text",
    "read_jsonl",
    "train",
]

ARCH = "hnx0xv4ximage"
FUSED_ARCH = "hnx0xv4ximage-fused"
IMAGE_TOKEN = "<image>"
STAGES = ("adapter", "text", "encoder", "all")
V4X_FAMILY = ("hypernix0x-v4", "hypernix0x-v4-moe", "hypernix0x-v4.1", "hypernix0x-v4.1-moe")
ADAPTER_FILE = "adapter.safetensors"


class ImageV4Error(EncoderError):
    """A model, file or request hyperNix0xv4ximage cannot use, and why."""


# ---------------------------------------------------------------------------
# The V4.x text model and its tokenizer
# ---------------------------------------------------------------------------

class _Text:
    def __init__(self, model: nn.Module, tokenizer: Any, folder: Path) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.folder = folder
        vocab = tokenizer.get_vocab() if hasattr(tokenizer, "get_vocab") else {}
        self.chat = "<|im_start|>" in vocab and "<|im_end|>" in vocab
        self.stops = {vocab[t] for t in ("<|im_end|>", "<|endoftext|>") if t in vocab}

    @property
    def arch(self) -> str:
        return str(self.model.cfg.arch)  # type: ignore[union-attr]

    @property
    def d_model(self) -> int:
        return int(self.model.cfg.d_model)  # type: ignore[union-attr]

    def encode(self, text: str) -> list[int]:
        return list(self.tokenizer.encode(text, add_special_tokens=False).ids) if text else []

    def decode(self, ids: Sequence[int]) -> str:
        return str(self.tokenizer.decode(list(ids), skip_special_tokens=True))


def load_text(folder: str | Path, *, device: str = "cpu") -> _Text:
    """A brewed HyperNix0xV4 / V4.1 folder (config.json, model.safetensors, tokenizer.json)."""
    folder = Path(folder)
    cfg_path = folder / "config.json"
    if not cfg_path.is_file():
        raise ImageV4Error(f"{folder} has no config.json: give a V4.x folder made by `hnx brew new -E v4` or `-E v4.1`")
    arch = str(json.loads(cfg_path.read_text(encoding="utf-8")).get("arch", "")).lower()
    if arch not in V4X_FAMILY:
        raise ImageV4Error(f"{folder} is {arch or 'not a HyperNix model'}; hnx0xv4ximage is for "
                           f"{', '.join(V4X_FAMILY)} (hnx0xv2image covers hyperNix0x-v2, LFM2.5 and Qwen3.5)")
    from ..training.brewer import Brewer

    brewer = Brewer.from_dir(folder)
    tok_path = folder / "tokenizer.json"
    if not tok_path.is_file():
        raise ImageV4Error(f"{folder} has no tokenizer.json (V4.x models use hnx47847)")
    from tokenizers import Tokenizer

    tokenizer: Any = Tokenizer.from_file(str(tok_path))
    if not hasattr(tokenizer, "encode"):        # tokenizers 1.x encodes with a compiled tokenizer
        tokenizer = tokenizer.compile()
    return _Text(brewer.model.to(device), tokenizer, folder)


# ---------------------------------------------------------------------------
# The adapter: encoder width -> d_model
# ---------------------------------------------------------------------------

class Adapter(nn.Module):
    def __init__(self, in_size: int, d_model: int, hidden: int = 0) -> None:
        super().__init__()
        hidden = hidden or max(d_model, min(in_size, 4 * d_model))
        self.in_size, self.d_model, self.hidden = in_size, d_model, hidden
        self.norm = RMSNorm(in_size, 1e-6)
        self.fc1 = nn.Linear(in_size, hidden)
        self.fc2 = nn.Linear(hidden, d_model)
        nn.init.normal_(self.fc1.weight, 0.0, in_size ** -0.5)
        nn.init.zeros_(self.fc1.bias)
        nn.init.normal_(self.fc2.weight, 0.0, 0.02 * hidden ** -0.5 * 8)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.gelu(self.fc1(self.norm(x.float()))))

    def config(self) -> dict[str, int]:
        return {"in_size": self.in_size, "d_model": self.d_model, "hidden": self.hidden}


# ---------------------------------------------------------------------------
# The fused model
# ---------------------------------------------------------------------------

@dataclass
class _Row:
    prompt: str
    answer: str
    images: list[Any]


class ImageV4Model(nn.Module):
    """An encoder, an adapter and a V4.x model: ``generate(image, prompt)``, ``loss(rows)``, ``save``."""

    def __init__(self, encoder: ImageEncoder, text: _Text, adapter: Adapter | None = None, *,
                 max_image_tokens: int = 256, encoder_folder: Path | None = None) -> None:
        super().__init__()
        self.encoder = encoder
        self.text_model = text.model
        self.text = text
        self.adapter = adapter or Adapter(encoder.out_size, text.d_model)
        if self.adapter.in_size != encoder.out_size or self.adapter.d_model != text.d_model:
            raise ImageV4Error(f"the adapter maps {self.adapter.in_size} -> {self.adapter.d_model}, but the "
                               f"encoder gives {encoder.out_size} and the model takes {text.d_model}")
        self.max_image_tokens = max_image_tokens
        self.encoder_folder = encoder_folder
        self.adapter.to(next(text.model.parameters()).device)

    @property
    def device(self) -> torch.device:
        return next(self.text_model.parameters()).device

    # -- sequences ---------------------------------------------------------------

    def image_embeds(self, image: Any) -> torch.Tensor:
        """One image -> (tokens, d_model) embeddings in the text model's dtype."""
        feats = self.encoder(image, max_tokens=self.max_image_tokens)
        dtype = self.text_model.embed.weight.dtype  # type: ignore[union-attr]
        return self.adapter(feats.to(self.device)).to(dtype)

    def _turn(self, prompt: str, images: int) -> tuple[list[str], str]:
        """The prompt's text pieces around each image, with the chat turn markers around them."""
        if IMAGE_TOKEN not in prompt and images:
            prompt = IMAGE_TOKEN * images + "\n" + prompt
        if prompt.count(IMAGE_TOKEN) != images:
            raise ImageV4Error(f"the prompt has {prompt.count(IMAGE_TOKEN)} {IMAGE_TOKEN} for {images} images")
        pieces = prompt.split(IMAGE_TOKEN)
        if self.text.chat:
            pieces[0] = "<|im_start|>user\n" + pieces[0]
            pieces[-1] = pieces[-1] + "<|im_end|>\n<|im_start|>assistant\n"
            return pieces, "<|im_end|>"
        return pieces, ""

    def sequence(self, row: _Row) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """``(ids, embeds, labels)`` for one row: labels are -100 except on the answer."""
        pieces, end = self._turn(row.prompt, len(row.images))
        embed = self.text_model.embed  # type: ignore[union-attr]
        pad = int(getattr(self.text_model, "pad_id", 0))
        ids: list[int] = []
        parts: list[torch.Tensor] = []
        labels: list[int] = []
        dev = self.device
        for i, piece in enumerate(pieces):
            tok = self.text.encode(piece)
            if tok:
                t = torch.tensor(tok, device=dev)
                ids += tok
                parts.append(embed(t))
                labels += [-100] * len(tok)
            if i < len(row.images):
                img = self.image_embeds(row.images[i])
                ids += [pad] * img.shape[0]
                parts.append(img)
                labels += [-100] * img.shape[0]
        answer = self.text.encode(row.answer + end) if row.answer else []
        if answer:
            t = torch.tensor(answer, device=dev)
            ids += answer
            parts.append(embed(t))
            labels += answer
        return (torch.tensor([ids], device=dev), torch.cat(parts)[None],
                torch.tensor([labels], device=dev))

    def loss(self, rows: Sequence[dict[str, Any]], *, base: Path | None = None) -> torch.Tensor:
        """Mean next-token loss on the answers of *rows*."""
        losses = []
        for raw in rows:
            ids, emb, labels = self.sequence(_row(raw, base))
            logits = self.text_model(ids, inputs_embeds=emb)
            if isinstance(logits, tuple):
                logits = logits[0]
            losses.append(F.cross_entropy(logits[0, :-1].float(), labels[0, 1:], ignore_index=-100))
        out = torch.stack(losses).mean()
        aux = getattr(self.text_model, "aux_loss", None)
        if self.text_model.training and isinstance(aux, torch.Tensor) and aux.requires_grad:
            out = out + aux.to(out.device)
        return out

    @torch.no_grad()
    def generate(self, image: Any | Sequence[Any], prompt: str = "Describe the image.", *,
                 max_new_tokens: int = 128, temperature: float = 0.0, top_p: float = 1.0,
                 loops: int | None = None) -> str:
        """Answer *prompt* about *image* (a path, bytes, PIL image, or a list of them)."""
        images = list(image) if isinstance(image, (list, tuple)) else [image]
        was = self.training
        self.eval()
        try:
            ids, emb, _ = self.sequence(_Row(prompt, "", images))
            model: Any = self.text_model
            cache = model.new_cache(loops) if hasattr(model, "new_cache") else None
            kwargs = {"cache": cache} if cache is not None else {"loops": loops}
            logits = model(ids, inputs_embeds=emb, **kwargs)[:, -1]
            out: list[int] = []
            for _ in range(max_new_tokens):
                nxt = _sample(logits[0].float(), temperature, top_p)
                if nxt in self.text.stops:
                    break
                out.append(nxt)
                step = torch.tensor([[nxt]], device=self.device)
                if cache is not None:
                    logits = model(step, cache=cache)[:, -1]
                else:
                    ids = torch.cat([ids, step], dim=1)
                    emb = torch.cat([emb, model.embed(step)], dim=1)
                    logits = model(ids, inputs_embeds=emb, loops=loops)[:, -1]
            return self.text.decode(out)
        finally:
            self.train(was)

    # -- saving ------------------------------------------------------------------

    def save(self, folder: str | Path, *, text: bool = True, encoder: bool = True) -> Path:
        """Write the fused model. ``text=False`` (``encoder=False``) refers to the V4.x folder (the
        encoder folder) it came from instead of copying it, for an untouched part."""
        from safetensors.torch import save_file

        out = Path(folder)
        out.mkdir(parents=True, exist_ok=True)
        save_file({k: v.detach().contiguous().cpu() for k, v in self.adapter.state_dict().items()},
                  str(out / ADAPTER_FILE), metadata={"format": "pt"})
        config: dict[str, Any] = {
            "model_type": FUSED_ARCH, "arch": ARCH, "encoder_name": self.encoder.name,
            "text_arch": self.text.arch, "adapter": self.adapter.config(),
            "max_image_tokens": self.max_image_tokens,
        }
        if encoder or self.encoder_folder is None:
            self.encoder.save(out / "encoder")
            config["encoder"] = "encoder"
        else:
            config["encoder"] = _ref(self.encoder_folder, out)
        if text:
            dst = out / "text"
            dst.mkdir(exist_ok=True)
            from safetensors.torch import save_file as _save

            state = {k: v.detach().contiguous().cpu() for k, v in self.text_model.state_dict().items()}
            if getattr(self.text_model.cfg, "tie_embeddings", False):  # type: ignore[union-attr]
                state.pop("lm_head.weight", None)
            _save(state, str(dst / "model.safetensors"), metadata={"format": "pt"})
            for name in ("config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
                         "chat_template.jinja"):
                src = self.text.folder / name
                if src.is_file() and src.resolve() != (dst / name).resolve():
                    shutil.copy(src, dst / name)
            config["text"] = "text"
        else:
            config["text"] = _ref(self.text.folder, out)
        (out / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
        return out


def _ref(folder: Path, out: Path) -> str:
    """*folder* as written in a fused config: relative when it is inside *out*, else absolute."""
    try:
        return str(folder.resolve().relative_to(out.resolve()))
    except ValueError:
        return str(folder.resolve())


def _sample(logits: torch.Tensor, temperature: float, top_p: float) -> int:
    if temperature <= 0:
        return int(logits.argmax())
    probs = torch.softmax(logits / temperature, -1)
    if top_p < 1.0:
        sorted_p, order = probs.sort(descending=True)
        keep = sorted_p.cumsum(-1) - sorted_p < top_p
        probs = torch.zeros_like(probs).scatter(0, order[keep], sorted_p[keep])
    return int(torch.multinomial(probs / probs.sum(), 1))


def _row(raw: dict[str, Any], base: Path | None) -> _Row:
    images = raw.get("image", raw.get("images"))
    if images is None:
        raise ImageV4Error(f"a row has no image: {sorted(raw)}")
    images = list(images) if isinstance(images, (list, tuple)) else [images]
    resolved = []
    for im in images:
        if isinstance(im, str) and base is not None and not Path(im).is_absolute():
            im = str(base / im)
        resolved.append(im)
    if "response" in raw:
        return _Row(str(raw.get("prompt", "Describe the image.")), str(raw["response"]), resolved)
    if "text" in raw:
        return _Row(str(raw.get("prompt", "Describe the image.")), str(raw["text"]), resolved)
    raise ImageV4Error("a row needs 'text' or 'response'")


# ---------------------------------------------------------------------------
# Making and loading
# ---------------------------------------------------------------------------

def fuse(encoder: ImageEncoder | str | Path, text: str | Path, *, device: str = "cpu",
         max_image_tokens: int = 256, adapter_hidden: int = 0) -> ImageV4Model:
    """An extracted encoder (a folder, or a loaded one) fused with a V4.x folder, with a new adapter."""
    folder = None
    if not isinstance(encoder, ImageEncoder):
        folder = Path(encoder)
        if not (folder / encoders.ENCODER_FILE).is_file() and str(encoder).lower() in ENCODERS:
            raise ImageV4Error(f"{encoder!r} is an encoder name; download it first: "
                               f"`hnx image4 get-encoder {encoder} -o DIR`")
        encoder = encoders.load(folder, device=device)
    t = load_text(text, device=device)
    adapter = Adapter(encoder.out_size, t.d_model, adapter_hidden)
    return ImageV4Model(encoder, t, adapter, max_image_tokens=max_image_tokens, encoder_folder=folder)


def load(folder: str | Path, *, device: str = "cpu") -> ImageV4Model:
    """A folder written by :meth:`ImageV4Model.save`."""
    from safetensors.torch import load_file

    folder = Path(folder)
    path = folder / "config.json"
    if not path.is_file():
        raise ImageV4Error(f"{folder} has no config.json")
    config = json.loads(path.read_text(encoding="utf-8"))
    if config.get("model_type") != FUSED_ARCH:
        raise ImageV4Error(f"{folder} is not a fused hnx0xv4ximage model")

    def where(value: str) -> Path:
        p = Path(value)
        return p if p.is_absolute() else folder / p

    enc_folder = where(config["encoder"])
    encoder = encoders.load(enc_folder, device=device)
    text = load_text(where(config["text"]), device=device)
    a = config["adapter"]
    adapter = Adapter(int(a["in_size"]), int(a["d_model"]), int(a["hidden"]))
    adapter.load_state_dict(load_file(str(folder / ADAPTER_FILE), device="cpu"))
    return ImageV4Model(encoder, text, adapter, max_image_tokens=int(config.get("max_image_tokens", 256)),
                        encoder_folder=enc_folder)


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows = []
    for n, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError as exc:
            raise ImageV4Error(f"{path}:{n}: not JSON ({exc.msg})") from exc
    if not rows:
        raise ImageV4Error(f"{path} has no rows")
    return rows


@dataclass
class TrainReport:
    stage: str
    steps: int
    losses: list[float] = field(default_factory=list)

    @property
    def first(self) -> float:
        return self.losses[0] if self.losses else math.nan

    @property
    def last(self) -> float:
        return self.losses[-1] if self.losses else math.nan

    def to_dict(self) -> dict[str, Any]:
        return {"stage": self.stage, "steps": self.steps, "first_loss": self.first, "last_loss": self.last}


def _stage_params(model: ImageV4Model, stage: str) -> list[nn.Parameter]:
    if stage not in STAGES:
        raise ImageV4Error(f"stage must be one of {', '.join(STAGES)}")
    parts = {"adapter": [model.adapter], "text": [model.adapter, model.text_model],
             "encoder": [model.adapter, model.encoder], "all": [model.adapter, model.text_model, model.encoder]}[stage]
    for p in model.parameters():
        p.requires_grad_(False)
    params: list[nn.Parameter] = []
    for part in parts:
        for p in part.parameters():
            p.requires_grad_(True)
            params.append(p)
    return params


def train(model: ImageV4Model, data: str | Path | Sequence[dict[str, Any]], *, stage: str = "adapter",
          steps: int = 200, lr: float | None = None, batch_size: int = 4, seed: int = 0,
          log_every: int = 0, log: Any = print) -> TrainReport:
    """Train one part with the rest frozen. ``adapter`` (the default) leaves the encoder and the
    V4.x model exactly as they were; ``text``, ``encoder`` and ``all`` train the adapter too."""
    base = None
    if isinstance(data, (str, Path)):
        base = Path(data).parent
        rows = read_jsonl(data)
    else:
        rows = list(data)
    if not rows:
        raise ImageV4Error("no training rows")
    params = _stage_params(model, stage)
    lr = lr if lr is not None else (1e-3 if stage == "adapter" else 2e-5)
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    rng = random.Random(seed)
    report = TrainReport(stage, steps)
    model.train()
    model.encoder.train(stage in ("encoder", "all"))
    for step in range(1, steps + 1):
        batch = [rows[rng.randrange(len(rows))] for _ in range(batch_size)]
        loss = model.loss(batch, base=base)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        report.losses.append(float(loss.detach()))
        if log_every and step % log_every == 0:
            log(f"[image4] step {step}/{steps} loss {report.losses[-1]:.4f}")
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return report
