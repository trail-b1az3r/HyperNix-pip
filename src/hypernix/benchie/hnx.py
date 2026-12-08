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
  ``~/.hypernix/benchie/data/models``;
* just a name from the HyperNix collection on the Hub
  (``hyperNix.4-nano``; :data:`COLLECTION`, or ``$BENCHIE_HNX_COLLECTION``),
  which ``benchie models`` lists.

:class:`HyperNixRunner` loads that folder (through NeoOven, so a V3-3 model
decodes through its compact cache) and exposes what the benchmarks need:
chat replies for Benchie's own scorers, and token log-probabilities and
plain continuations for lm-eval (:mod:`hypernix.benchie.lmeval`).
"""
from __future__ import annotations

import json
import os
import re
import shutil
from pathlib import Path
from typing import Any

__all__ = ["resolve", "hub_repo", "NotNative", "HyperNixRunner", "models_dir", "MODEL_FILES", "COLLECTION",
           "collection_models"]

#: The HyperNix models on the Hub (huggingface.co/collections/ray0rf1re/hyper-nix-v0x).
COLLECTION = "ray0rf1re/hyper-nix-v0x-69c0a5e89e9ee14d336fa6ae"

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


class NotNative(ValueError):
    """A Hub repo that is a model, but not one of HyperNix's own (a Qwen2, a Llama, ...)."""

    def __init__(self, repo: str, revision: str | None, kind: str) -> None:
        super().__init__(f"{repo} is {kind}, not a HyperNix model; lm-eval runs it as a transformers model")
        self.repo, self.revision, self.kind = repo, revision, kind


def hub_repo(source: str) -> tuple[str, str | None] | None:
    """The Hub repo (and revision) *source* names: an id, a link, or a name from the collection."""
    hub = _hub_parts(source)
    if hub is None and source.strip() and "/" not in source:
        named = [m["repo"] for m in collection_models(describe=False)
                 if m["repo"].split("/")[1].lower() == source.strip().lower()]
        hub = (named[0], None) if named else None
    return hub


def _remote_config(repo: str, revision: str | None) -> dict[str, Any] | None:
    from huggingface_hub import hf_hub_download

    from .data import hf_token

    try:
        path = hf_hub_download(repo, "config.json", revision=revision, token=hf_token())
    except Exception:  # noqa: BLE001 - absent (weights-only upload), gated, offline: decided after download
        return None
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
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
    hub = hub_repo(source) if download else _hub_parts(source)
    if hub is None:
        raise ValueError(f"{source!r} is not a model folder, a brewed model here, a Hugging Face repo id, "
                         "or a model in the HyperNix collection (benchie models lists them)")
    repo, revision = hub
    dest = models_dir() / (repo.replace("/", "--") + (f"@{revision}" if revision else ""))
    if _is_model_dir(dest) and not refresh:
        if not (dest / "config.json").is_file() and download:
            _config_from_checkpoint(repo, revision, dest)
        return dest
    if not download:
        raise ValueError(f"{repo} is not downloaded yet ({dest})")
    kind = _kind(_remote_config(repo, revision))
    if kind.startswith("not native"):  # found out from config.json, before fetching any weights
        raise NotNative(repo, revision, kind)
    from huggingface_hub import snapshot_download

    from .data import hf_token

    fresh = not dest.exists()
    dest.mkdir(parents=True, exist_ok=True)
    try:
        try:
            snapshot_download(repo_id=repo, revision=revision, local_dir=str(dest),
                              allow_patterns=list(MODEL_FILES), token=hf_token())
        except Exception as exc:  # noqa: BLE001 - the Hub's errors are many and all mean "not fetched"
            raise ValueError(f"could not download {repo}: {type(exc).__name__}: {exc}") from exc
        if not (dest / "config.json").is_file():
            _config_from_checkpoint(repo, revision, dest)
        if not _is_model_dir(dest):
            raise ValueError(f"{repo} is not a HyperNix model (no config.json and model.safetensors in it)")
    except BaseException:
        # A refused or failed download leaves nothing behind (a refused repo's weights can be large).
        if fresh:
            shutil.rmtree(dest, ignore_errors=True)
        raise
    return dest


def _config_from_checkpoint(repo: str, revision: str | None, dest: Path) -> None:
    """Weights uploaded straight from a training run, with no config.json: the run's
    ``model.pt`` carries the config. Fetch it, write ``config.json``, and drop the
    checkpoint (it is the weights again, plus optimizer state). Loaded tensors-only
    (:func:`hypernix.security.safeload.load_checkpoint`), so nothing in it runs."""
    from huggingface_hub import hf_hub_download

    from ..security.safeload import UntrustedCheckpoint, load_checkpoint
    from .data import hf_token

    try:
        path = Path(hf_hub_download(repo, "model.pt", revision=revision, token=hf_token(), local_dir=str(dest)))
    except Exception:  # noqa: BLE001 - no checkpoint either: the loader will say what is missing
        return
    try:
        checkpoint = load_checkpoint(path)
        config = checkpoint.get("config") if isinstance(checkpoint, dict) else None
        if isinstance(config, dict):
            (dest / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    except UntrustedCheckpoint as exc:
        raise ValueError(
            f"{repo} has no config.json. Its model.pt carries the config, but holds Python objects, and "
            "loading it would run code from the file. Upload the training run's config.json beside the "
            "weights, or, if you trust the repo, set HYPERNIX_TRUST_PICKLE=1 and run this again."
        ) from exc
    finally:
        path.unlink(missing_ok=True)


def _kind(config: dict[str, Any] | None) -> str:
    """What a model's config.json says it is, for the listing."""
    if config is None:
        return "no config.json"
    if config.get("arch"):
        return str(config["arch"])
    if {"d_model", "n_layers", "n_heads", "vocab_size"} <= set(config):
        return "hypernix0x-v2"
    return f"not native ({config.get('model_type') or 'unknown'})"


def collection_models(slug: str | None = None, *, describe: bool = True) -> list[dict[str, Any]]:
    """The models in the HyperNix collection: repo, what each is, and whether it is downloaded."""
    from huggingface_hub import HfApi

    from .data import hf_token

    slug = slug or os.environ.get("BENCHIE_HNX_COLLECTION") or COLLECTION
    token = hf_token()
    api = HfApi(token=token)
    try:
        items = api.get_collection(slug).items
    except Exception as exc:  # noqa: BLE001 - offline, renamed, private
        raise ValueError(f"could not read the collection {slug}: {type(exc).__name__}: {exc}") from exc
    out = []
    for item in items:
        if item.item_type != "model":
            continue
        entry: dict[str, Any] = {"repo": item.item_id,
                                 "downloaded": _is_model_dir(models_dir() / item.item_id.replace("/", "--"))}
        if describe:
            config = _remote_config(item.item_id, None)
            entry["kind"] = _kind(config)
            entry["native"] = entry["kind"].startswith("hypernix0x-")
            if config is None:
                entry.update(_without_config(api, item.item_id))
            else:
                entry["name"] = config.get("name")
            entry["runs"] = "benchie" if entry["native"] else (
                "lm-eval (transformers)" if entry["kind"].startswith("not native") else entry.get("runs", "no"))
        out.append(entry)
    return out


def _without_config(api: Any, repo: str) -> dict[str, Any]:
    """A repo with no readable config.json: gated, empty, or Brewer weights uploaded alone."""
    try:
        files = set(api.list_repo_files(repo))
    except Exception as exc:  # noqa: BLE001
        gated = "gated" in type(exc).__name__.lower() or "401" in str(exc) or "403" in str(exc)
        return {"kind": "gated: accept its terms and set HF_TOKEN" if gated else "unreadable", "runs": "no"}
    if "config.json" in files:  # listed, but not readable: the repo is gated
        return {"kind": "gated: accept its terms and set HF_TOKEN", "runs": "after access"}
    if "model.safetensors" in files:
        # Brewer's own uploads sometimes carry no config.json; the loader reads the weights' names.
        return {"kind": "weights only (no config.json)", "runs": "benchie, if they are Brewer's"}
    if not files - {".gitattributes", "README.md"}:
        return {"kind": "empty", "runs": "no"}
    return {"kind": "no config.json", "runs": "no"}


class HyperNixRunner:
    """A native HyperNix model, loaded in this process."""

    def __init__(self, source: str, *, device: str | None = None, dtype: str = "float32",
                 loops: int | None = None, max_length: int | None = None) -> None:
        import torch

        from ..models.neo_oven import preheat_brewed

        self.folder = resolve(source)
        # NeoOven reads tokenizer.json, or a character model's char_vocab.json.
        self.oven = preheat_brewed(self.folder, device=device, dtype=dtype)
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
    def eos_ids(self) -> tuple[int, ...]:
        """The end-of-text tokens generation stops at."""
        eos = tuple(self.oven._eos_ids())
        if eos:
            return eos
        # A tokenizer.json with no tokenizer_config.json names no EOS; its vocabulary still has one.
        lookup = getattr(self.oven.tokenizer, "convert_tokens_to_ids", None)
        if callable(lookup):
            unk = getattr(self.oven.tokenizer, "unk_token_id", None)
            for token in ("<|endoftext|>", "</s>", "<eos>", "<|end_of_text|>"):
                tid = lookup(token)
                if isinstance(tid, int) and tid != unk:
                    return (tid,)
        return ()

    @property
    def eot_id(self) -> int:
        """The token before an empty context: the EOS, or a newline for a vocabulary without one."""
        if self.eos_ids:
            return self.eos_ids[0]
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
        # Room for what it generates, as lm-eval's own models leave: the prompt loses its oldest tokens.
        ids = context[-max(1, self.max_length - max_tokens):] or [self.eot_id]
        out = self._continue(ids, max_tokens, temperature)
        stops = [s for s in stop if s]
        if stops:
            # A stop can be a special token (<|im_end|>), which decoding drops: look for it in the
            # text with special tokens kept, end there, then cut the plain text (as lm-eval does).
            for n in range(1, len(out) + 1):
                if any(s in self._raw_decode(out[:n]) for s in stops):
                    out = out[:n]
                    break
        text = self.decode(out)
        cut = min((text.find(s) for s in stops if s in text), default=-1)
        return text[:cut] if cut >= 0 else text

    def _raw_decode(self, ids: list[int]) -> str:
        if self.oven.tokenizer_kind == "hf":
            return self.oven.tokenizer.decode(list(ids), skip_special_tokens=False)
        return self.decode(ids)

    def chat(self, messages: list[dict[str, str]], *, max_tokens: int = 512, temperature: float = 0.0) -> str:
        ids = self.oven._format_chat(messages) or [self.eot_id]
        return self.decode(self._continue(ids[-self.max_length:], max_tokens, temperature))

    def _continue(self, ids: list[int], max_tokens: int, temperature: float) -> list[int]:
        torch = self.torch
        torch.manual_seed(0)
        if self.loops is None:
            # NeoOven's loop: a V3-3 model decodes through its compact cache.
            return self.oven._run(ids, max_new_tokens=max_tokens, temperature=temperature,
                                  top_k=0, top_p=1.0, eos_ids=self.eos_ids)
        from ..models.generate import _sample_next

        eos, out = set(self.eos_ids), list[int]()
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
