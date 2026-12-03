"""hypernix.benchie.hnx — HyperNix's own models, found, fetched and run in this process.

Benchie used to reach a native model (HyperNix0xV2, V3, V3-2, V3-3) only
through a server: convert it to GGUF by hand, start the llama.cpp fork on
it, point ``--url`` at that. :func:`resolve` takes what a person would
type instead and returns a model folder:

* a folder: ``./my-v33`` (``config.json`` and ``model.safetensors``, what
  ``hnx brew`` saves);
* a model ``hnx brew`` made here: ``my-v33`` (looked for in
  ``./brewer_models`` and ``$HNX_BREWER_MODELS``);
* a Hugging Face repo: ``owner/name``, ``hf:owner/name``,
  ``owner/name@revision`` or its ``https://huggingface.co/...`` link —
  downloaded once (weights, config and tokenizer only) into
  ``~/.cache/hypernix/benchie/models``.

:class:`HyperNixRunner` loads that folder (through NeoOven, so a V3-3 model
decodes through its compact cache) and exposes what the benchmarks need:
chat replies for Benchie's own scorers, and token log-probabilities and
plain continuations for lm-eval (:mod:`hypernix.benchie.lmeval`).
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

__all__ = ["resolve", "HyperNixRunner", "CharTokenizer", "models_dir", "MODEL_FILES"]

#: What a download fetches: never other checkpoints, optimizer state or GGUFs.
MODEL_FILES = ("config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json",
               "special_tokens_map.json", "char_vocab.json", "generation_config.json", "tokenizer/*")

_REPO = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,95}/[A-Za-z0-9][A-Za-z0-9_.-]{0,95}")
_HUB_LINK = re.compile(r"^https://(?:www\.)?huggingface\.co/([^/]+/[^/@?#]+)(?:/tree/([^/?#]+))?/?$")


def models_dir() -> Path:
    from .data import cache_dir

    return cache_dir() / "models"


def _is_model_dir(path: Path) -> bool:
    from ..hyperlink.brewed import is_brewed_dir

    return is_brewed_dir(path)


def _hub_parts(source: str) -> tuple[str, str | None] | None:
    text = source.strip()
    if text.startswith("hf:"):
        text = text[3:]
    if m := _HUB_LINK.match(text):
        return m[1], m[2]
    repo, _, revision = text.partition("@")
    if _REPO.fullmatch(repo):
        return repo, revision or None
    return None


def resolve(source: str, *, download: bool = True, refresh: bool = False) -> Path:
    """The model folder *source* names, downloading it when it is a Hub repo."""
    if not source or not source.strip():
        raise ValueError("name a HyperNix model: a folder, a brewed model's name, or owner/name on the Hub")
    path = Path(source).expanduser()
    if path.exists():
        if _is_model_dir(path):
            return path.resolve()
        raise ValueError(f"{path} is not a HyperNix model folder (config.json and model.safetensors)")
    roots = [Path.cwd() / "brewer_models"]
    if os.environ.get("HNX_BREWER_MODELS"):
        roots.insert(0, Path(os.environ["HNX_BREWER_MODELS"]).expanduser())
    for root in roots:
        if _is_model_dir(root / source):
            return (root / source).resolve()
    hub = _hub_parts(source)
    if hub is None:
        raise ValueError(f"{source!r} is not a model folder, a brewed model here, or a Hugging Face repo id")
    repo, revision = hub
    dest = models_dir() / (repo.replace("/", "--") + (f"@{revision}" if revision else ""))
    if _is_model_dir(dest) and not refresh:
        return dest
    if not download:
        raise ValueError(f"{repo} is not downloaded yet ({dest})")
    from huggingface_hub import snapshot_download

    from .data import hf_token

    dest.mkdir(parents=True, exist_ok=True)
    try:
        snapshot_download(repo_id=repo, revision=revision, local_dir=str(dest),
                          allow_patterns=list(MODEL_FILES), token=hf_token())
    except Exception as exc:  # noqa: BLE001 - the Hub's errors are many and all mean "not fetched"
        raise ValueError(f"could not download {repo}: {type(exc).__name__}: {exc}") from exc
    if not _is_model_dir(dest):
        raise ValueError(f"{repo} is not a HyperNix model (no config.json and model.safetensors in it)")
    return dest


class CharTokenizer:
    """The vocabulary of a character-level model ``hnx brew train`` made
    (``char_vocab.json``). A character it never saw becomes a space when
    it knows one, and is dropped otherwise."""

    def __init__(self, chars: list[str]) -> None:
        self.chars = list(chars)
        self.index = {c: i for i, c in enumerate(self.chars)}
        self.fallback = self.index.get(" ")
        self.eos_token_id = None

    def encode(self, text: str) -> list[int]:
        out = []
        for ch in text:
            i = self.index.get(ch, self.fallback)
            if i is not None:
                out.append(i)
        return out

    def decode(self, ids: list[int]) -> str:
        return "".join(self.chars[i] for i in ids if 0 <= i < len(self.chars))


class HyperNixRunner:
    """A native HyperNix model, loaded in this process."""

    def __init__(self, source: str, *, device: str | None = None, dtype: str = "float32",
                 loops: int | None = None, max_length: int | None = None) -> None:
        import torch

        from ..models.brewer_gguf import CHAR_VOCAB_FILE, read_char_vocab
        from ..models.neo_oven import preheat_brewed

        self.folder = resolve(source)
        self.oven = preheat_brewed(self.folder, device=device, dtype=dtype)
        if self.oven.tokenizer is None and (self.folder / CHAR_VOCAB_FILE).is_file():
            self.oven.tokenizer = CharTokenizer(read_char_vocab(self.folder / CHAR_VOCAB_FILE))
            self.oven.tokenizer_kind = "char"
        if self.oven.tokenizer is None:
            raise ValueError(f"{self.folder} has no tokenizer.json or char_vocab.json: nothing to read text with")
        self.inner = getattr(self.oven.model, "inner", self.oven.model)
        self.config = getattr(self.inner, "cfg", None)
        self.loops = loops
        self.max_length = int(max_length or self.oven._max_context())
        self.device = self.oven.device
        self.torch = torch
        try:
            data = json.loads((self.folder / "config.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            data = {}
        self.arch = str(data.get("arch") or "hypernix0x-v2")
        self.name = str(data.get("name") or self.folder.name)

    # -- tokens -------------------------------------------------------------------------

    def encode(self, text: str) -> list[int]:
        return list(self.oven._encode(text))

    def decode(self, ids: list[int]) -> str:
        return self.oven._decode(list(ids))

    @property
    def eot_id(self) -> int:
        eos = self.oven._eos_ids()
        if eos:
            return int(eos[0])
        newline = self.encode("\n")
        return int(newline[0]) if newline else 0

    def describe(self) -> dict[str, Any]:
        return {"backend": "hypernix", "model": self.name, "arch": self.arch, "path": str(self.folder),
                "device": str(self.device), "loops": self.loops, "max_length": self.max_length}

    # -- scoring ------------------------------------------------------------------------

    def _logits(self, ids: list[int]) -> Any:
        torch = self.torch
        x = torch.tensor([ids], dtype=torch.long, device=self.device)
        if self.loops is not None and "loops" in _parameters(self.inner.forward):
            return self.inner(x, loops=self.loops)[0]
        return self.oven.model(x)["logits"][0]

    def loglikelihood(self, context: list[int], continuation: list[int]) -> tuple[float, bool]:
        """``log P(continuation | context)`` and whether greedy decoding would produce it."""
        if not continuation:
            return 0.0, True
        torch = self.torch
        whole = (context + continuation)[-(self.max_length + 1):]
        n = min(len(continuation), len(whole) - 1)
        with torch.no_grad():
            logits = self._logits(whole[:-1]).float()
        logprobs = torch.log_softmax(logits[-n:], dim=-1)
        target = torch.tensor(whole[-n:], device=logprobs.device)
        picked = logprobs.gather(-1, target[:, None]).squeeze(-1)
        return float(picked.sum()), bool(torch.equal(logprobs.argmax(-1), target))

    def rolling_loglikelihood(self, tokens: list[int]) -> float:
        """Log-likelihood of a whole text, in windows of the model's length (lm-eval's perplexity tasks)."""
        if not tokens:
            return 0.0
        total, window = 0.0, max(1, self.max_length)
        history = [self.eot_id, *tokens]
        for start in range(0, len(tokens), window):
            piece = tokens[start:start + window]
            # As much of what came before as still fits beside the piece (at least the token before it).
            context = history[: start + 1][-(window + 1 - len(piece)):]
            total += self.loglikelihood(context, piece)[0]
        return total

    # -- generating ---------------------------------------------------------------------

    def generate(self, context: list[int], *, max_tokens: int = 256, stop: list[str] | tuple[str, ...] = (),
                 temperature: float = 0.0) -> str:
        """A plain continuation of *context*, cut at the first of *stop*."""
        ids = context[-self.max_length:] or [self.eot_id]
        text = self.decode(self._continue(ids, max_tokens, temperature))
        cut = min((text.find(s) for s in stop if s and s in text), default=-1)
        return text[:cut] if cut >= 0 else text

    def chat(self, messages: list[dict[str, str]], *, max_tokens: int = 512, temperature: float = 0.0) -> str:
        ids = self.oven._format_chat(messages) or [self.eot_id]
        return self.decode(self._continue(ids[-self.max_length:], max_tokens, temperature))

    def _continue(self, ids: list[int], max_tokens: int, temperature: float) -> list[int]:
        torch = self.torch
        torch.manual_seed(0)
        if self.loops is None:
            # NeoOven's loop: a V3-3 model decodes through its compact cache.
            return self.oven._run(ids, max_new_tokens=max_tokens, temperature=temperature,
                                  top_k=0, top_p=1.0, eos_ids=self.oven._eos_ids())
        from ..models.generate import _sample_next

        eos, out = set(self.oven._eos_ids()), []
        with torch.no_grad():
            for _ in range(max_tokens):
                logits = self._logits((ids + out)[-self.max_length:])[-1].float()
                token = int(_sample_next(logits, temperature=temperature, top_k=0, top_p=1.0))
                if token in eos:
                    break
                out.append(token)
        return out


def _parameters(fn: Any) -> set[str]:
    import inspect

    try:
        return set(inspect.signature(fn).parameters)
    except (TypeError, ValueError):
        return set()
