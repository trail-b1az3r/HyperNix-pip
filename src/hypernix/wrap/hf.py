"""hypernix.wrap.hf — HyperNix0xV3, V3-2, V3-3 and the V4 family to V5 as a Transformers model.

:class:`HyperNixForCausalLM` is a ``PreTrainedModel`` whose only module is the
native HyperNix model (``self.model``): the forward pass is HyperNix's own,
so its logits are exactly what :mod:`hypernix.models.hnx0xv3` computes. What
the wrapper adds is the Transformers surface: ``CausalLMOutputWithPast``,
``labels`` → loss, attention masks, ``generate()``, ``save_pretrained`` and
the ``Auto*`` classes (model type ``hypernix_native``).

Two things differ from a stock Transformers decoder, both because of what
the architectures are rather than the wrapper:

* **The cache is the native model's own** (:class:`HyperNixCache`), not a
  per-token KV cache: V3-3 and the V4 family (V4, V4.1, V4.2, V4.2.5, their
  MoE forms, and V5) decode through theirs, at their configured ``kv_bits``; V3 and V3-2
  decode through a lossless V3-3 view of their own weights. With a lossless
  cache ``generate()`` gives exactly the uncached result. Beam search and contexts
  past ``max_seq_len`` fall back to rerunning the sequence.
* **Padding is removed, not masked**: a row with masked-out tokens is run on
  its real tokens alone (Tidepool pools whole chunks into summaries, so a
  pad token inside a chunk would leak into them). Logits at padded positions
  are zero. Left- and right-padded batches both give each row the logits it
  would get on its own.

Loading a native folder reads ``config.json`` and ``model.safetensors`` only,
never a pickle.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
import transformers
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    GenerationMixin,
    PretrainedConfig,
    PreTrainedModel,
    PreTrainedTokenizerFast,
)
from transformers.cache_utils import Cache
from transformers.modeling_outputs import CausalLMOutputWithPast

from ..models.hnx0xv3_2 import config_from_dict, model_for
from ..models.hnx0xv3_2 import is_native_family as is_v3_family

__all__ = ["MODEL_TYPE", "HyperNixHFConfig", "HyperNixForCausalLM", "register", "load_model",
           "load_tokenizer", "from_pretrained", "export", "native_folder", "default_chat_template",
           "stop_token_ids"]

logger = logging.getLogger(__name__)

MODEL_TYPE = "hypernix_native"
END_OF_TEXT = ("<|endoftext|>", "</s>", "<eos>", "<|end_of_text|>")
#: A model with no chat template of its own is prompted the way NeoOven (and so
#: Benchie's native runner) prompts it: ``role: content`` lines, then ``assistant: `` (the cookbook's plain format).
PLAIN_CHAT_TEMPLATE = ("{% for message in messages %}{{ message['role'] }}: {{ message['content'] }}\n"
                       "{% endfor %}{% if add_generation_prompt %}assistant: {% endif %}")
#: A tokenizer with ChatML's turn markers but no template of its own belongs to a
#: model trained on ChatML (hypernix401's chat tunes, HyperNix0xV3 and later), so it
#: is prompted in ChatML: the plain format above is text that model never saw.
CHATML_CHAT_TEMPLATE = ("{% for message in messages %}<|im_start|>{{ message['role'] }}\n"
                        "{{ message['content'] }}<|im_end|>\n{% endfor %}"
                        "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}")
CHATML_MARKERS = ("<|im_start|>", "<|im_end|>")
_V5 = int(transformers.__version__.split(".")[0]) >= 5


def default_chat_template(vocab: dict[str, int]) -> str:
    """ChatML when *vocab* has both of ChatML's turn markers, else the plain ``role: content`` format."""
    return CHATML_CHAT_TEMPLATE if all(t in vocab for t in CHATML_MARKERS) else PLAIN_CHAT_TEMPLATE


def stop_token_ids(tokenizer: PreTrainedTokenizerFast) -> int | list[int] | None:
    """Where generation stops: EOS, and ``<|im_end|>`` too when the tokenizer has it.

    A ChatML model ends every reply with ``<|im_end|>``; stopping only at
    ``<|endoftext|>`` let it write the next turn into this one.
    """
    eos = tokenizer.eos_token_id
    end = tokenizer.get_vocab().get("<|im_end|>")
    if end is None or end == eos:
        return eos
    return [end] if eos is None else [end, eos]

#: The architectures with a looped core, which ``loops=`` re-runs.
LOOPED_ARCHS = ("hypernix0x-v3-2", "hypernix0x-v3-3", "hypernix0x-v4.1", "hypernix0x-v4.1-moe",
                "hypernix0x-v4.2", "hypernix0x-v4.2-moe", "hypernix0x-v4.2.5", "hypernix0x-v4.2.5-moe",
                "hypernix0x-v5")
LOOPS_ERROR = "loops is for the looped models (HyperNix0xV3-2, V3-3, V4.1, V4.2, V4.2.5 and V5)"

#: Written beside an exported model, so ``trust_remote_code=True`` finds the classes.
REMOTE_CODE = '''"""HyperNix's Transformers wrapper: this folder needs `pip install hypernix`."""
from hypernix.wrap.hf import HyperNixForCausalLM, HyperNixHFConfig  # noqa: F401
'''


class HyperNixHFConfig(PretrainedConfig):
    """A HyperNix ``config.json`` (``native``) with the fields Transformers reads.

    ``native`` is the whole HyperNix config, and the model is built from it;
    the standard fields (``vocab_size``, ``hidden_size``,
    ``max_position_embeddings``...) mirror it for tools that read those.
    """

    model_type = MODEL_TYPE

    def __init__(self, native: dict[str, Any] | None = None, **kwargs: Any) -> None:
        native = dict(native or {})
        self.native = native
        if native:
            kwargs.setdefault("vocab_size", native.get("vocab_size"))
            kwargs.setdefault("hidden_size", native.get("d_model"))
            # V4's n_heads are DeltaNet heads; its attention heads are attn_heads.
            kwargs.setdefault("num_attention_heads", native.get("attn_heads") or native.get("n_heads"))
            kwargs.setdefault("num_key_value_heads", native.get("n_kv_heads"))
            kwargs.setdefault("num_hidden_layers", native.get("n_layers"))
            kwargs.setdefault("max_position_embeddings", native.get("max_seq_len"))
            kwargs.setdefault("tie_word_embeddings", bool(native.get("tie_embeddings", True)))
        kwargs.setdefault("use_cache", False)
        super().__init__(**kwargs)

    @property
    def arch(self) -> str:
        return str(self.native.get("arch") or "")


class HyperNixCache(Cache):
    """``generate()``'s cache: V3-3 compact caches, and the model that reads them.

    V3-3 decodes one token at a time through its compact cache (Tidepool's
    window and summaries, Keel's slots, the gates' running sums). V3 and
    V3-2 get it too: the wrapper reads their weights, without copying them,
    as a V3-3 with a lossless cache (``kv_bits=0``; :mod:`hypernix.models.v3convert`),
    so cached decoding computes what a full pass computes.

    An unpadded batch shares one cache. A padded batch (lm-eval's, or any
    batch of prompts of different lengths) gets one cache per row, fed only
    that row's real tokens, so padding never reaches Tidepool's summaries.
    The cache cannot follow beams being reordered or a row running past
    ``max_seq_len``; there it marks itself spent, and ``generate()`` goes on
    without one, rerunning the sequence each step.
    """

    is_compileable = False
    is_croppable = False

    def __init__(self, reader: Any, compact: Any = None, rows: list[Any] | None = None) -> None:
        super().__init__(layers=[])
        self.reader = reader
        self.compact = compact            # one cache for the whole (unpadded) batch
        self.rows = rows                  # or one per row
        self.columns = 0                  # how many input_ids columns the caches have read
        self.valid = True

    def get_seq_length(self, layer_idx: int | None = 0) -> int:
        return self.columns

    def tokens(self, row: int = 0) -> int:
        """Real tokens the cache holds for *row*."""
        return int((self.rows[row] if self.rows is not None else self.compact).seen)

    def read(self, input_ids: torch.Tensor, mask: torch.Tensor | None, loops: int | None) -> torch.Tensor:
        """Logits for the columns *input_ids*, which follow those already read."""
        if self.compact is None and self.rows is None:
            if mask is None or bool(mask.bool().all()):
                self.compact = self.reader.new_cache(loops)
            else:
                self.rows = [self.reader.new_cache(loops) for _ in range(input_ids.shape[0])]
        self.columns += input_ids.shape[1]
        if self.compact is not None:
            return self.reader(input_ids, cache=self.compact)
        assert self.rows is not None and mask is not None
        out: torch.Tensor | None = None
        for row, compact in enumerate(self.rows):
            keep = mask[row].bool()
            if not bool(keep.any()):
                continue
            logits = self.reader(input_ids[row, keep][None], cache=compact)[0]
            if out is None:
                out = logits.new_zeros(*input_ids.shape, logits.shape[-1])
            out[row, keep] = logits
        if out is None:
            raise ValueError("every token is masked out")
        return out

    def reorder_cache(self, beam_idx: torch.LongTensor) -> None:
        if not torch.equal(beam_idx.cpu(), torch.arange(len(beam_idx))):
            self.valid = False

    def crop(self, max_length: int) -> None:
        self.valid = False


class HyperNixForCausalLM(PreTrainedModel, GenerationMixin):
    """A native HyperNix0xV3 / V3-2 / V3-3 / V4 / V4.1 / V4.2 / V4.2.5 / V5 model behind ``PreTrainedModel``."""

    config_class = HyperNixHFConfig
    base_model_prefix = "hypernix"
    main_input_name = "input_ids"
    supports_gradient_checkpointing = False
    _supports_cache_class = False
    _is_stateful = False
    _no_split_modules = ["HyperNix0xV3Block", "HyperNix0xV32Block", "HyperNix0xV33Block", "HyperNix0xV4Block",
                         "HyperNix0xV41Block", "HyperNix0xV42Block", "HyperNix0xV425Block", "RetconBlock"]
    # The head shares the embedding when the native config says so.
    _tied_weights_keys = {"model.lm_head.weight": "model.embed.weight"} if _V5 else ["model.lm_head.weight"]

    def __init__(self, config: HyperNixHFConfig) -> None:
        super().__init__(config)
        if not is_v3_family(config.native):
            raise ValueError(f"not a native HyperNix config (V3 or V4 family; arch {config.arch!r})")
        self.native_config = config_from_dict(config.native)
        self.model: Any = model_for(self.native_config)
        self.post_init()
        if getattr(self, "generation_config", None) is not None:
            self.generation_config.use_cache = True

    # The native modules initialise themselves; Transformers only has to leave them be.
    def _init_weights(self, module: torch.nn.Module) -> None:
        return None

    @classmethod
    def _supports_default_dynamic_cache(cls) -> bool:
        return False

    def get_input_embeddings(self) -> torch.nn.Module:
        return self.model.embed

    def set_input_embeddings(self, value: torch.nn.Module) -> None:
        self.model.embed = value

    def get_output_embeddings(self) -> torch.nn.Module:
        return self.model.lm_head

    def set_output_embeddings(self, value: torch.nn.Module) -> None:
        self.model.lm_head = value

    @property
    def loops_supported(self) -> bool:
        return self.config.arch in LOOPED_ARCHS

    def _logits(self, input_ids: torch.Tensor, loops: int | None) -> torch.Tensor:
        if loops is None:
            return self.model(input_ids)
        if not self.loops_supported:
            # Refuse rather than drop it: a V3 or V4 model has no looped core to re-run.
            raise ValueError(f"{LOOPS_ERROR}; this model is {self.config.arch!r}")
        return self.model(input_ids, loops=int(loops))

    def _cache_reader(self) -> Any:
        """A V3-3 view of this model's weights for cached decoding (the model itself for V3-3 and V4.x)."""
        if callable(getattr(self.model, "new_cache", None)):
            return self.model          # V3-3, V4, V4.1 and V4.2 decode through their own caches
        from ..models.hnx0xv3_3 import HyperNix0xV33Model
        from ..models.v3convert import convert

        # Every tensor is shared, not copied (V3's open skip gates and zero
        # injection are a few small new ones); built per generate() call, so it
        # always reads the current weights.
        converted = convert(self.native_config, self.model.state_dict(), "3.3", kv={"kv_bits": 0.0})
        with torch.device("meta"):
            reader = HyperNix0xV33Model(converted.config)  # type: ignore[arg-type]
        missing, unexpected = reader.load_state_dict(converted.state, strict=False, assign=True)
        if unexpected or [k for k in missing if k != "lm_head.weight"]:
            raise RuntimeError(f"cache reader does not fit: missing {missing[:3]}, unexpected {unexpected[:3]}")
        reader.tie_weights()
        if "lm_head.weight" in missing and not converted.config.tie_embeddings:
            raise RuntimeError("cache reader has no output head")
        return reader.eval()

    def _masked_logits(self, input_ids: torch.Tensor, mask: torch.Tensor, loops: int | None) -> torch.Tensor:
        """Each row on its unmasked tokens alone, scattered back into place."""
        out = None
        for row in range(input_ids.shape[0]):
            keep = mask[row].bool()
            if not bool(keep.any()):
                continue
            logits = self._logits(input_ids[row, keep][None], loops)[0]
            if out is None:
                out = logits.new_zeros(*input_ids.shape, logits.shape[-1])
            where = keep.nonzero().squeeze(-1)[-logits.shape[0]:]
            out[row, where] = logits
        if out is None:
            raise ValueError("every token is masked out")
        return out

    def forward(self, input_ids: torch.LongTensor | None = None, attention_mask: torch.Tensor | None = None,
                labels: torch.LongTensor | None = None, loops: int | None = None,
                past_key_values: HyperNixCache | None = None, use_cache: bool | None = None,
                return_dict: bool | None = None, **kwargs: Any) -> CausalLMOutputWithPast | tuple:
        if input_ids is None:
            raise ValueError("HyperNixForCausalLM takes input_ids (no inputs_embeds)")
        limit = int(self.native_config.max_seq_len)
        if labels is not None and input_ids.shape[1] > limit:
            raise ValueError(f"{input_ids.shape[1]} tokens is longer than this model's {limit}")
        if loops is not None and not self.loops_supported:
            raise ValueError(f"{LOOPS_ERROR}; this model is {self.config.arch!r}")
        unpadded = attention_mask is None or bool(attention_mask.bool().all())
        cache = past_key_values if isinstance(past_key_values, HyperNixCache) and past_key_values.valid else None
        longest = int(attention_mask.sum(-1).max()) if attention_mask is not None else input_ids.shape[1]
        if cache is not None:
            # Only the columns the cache has not read (prepare_inputs_for_generation), and their mask.
            mask = attention_mask[:, -input_ids.shape[1]:] if attention_mask is not None else None
            logits = cache.read(input_ids, mask, loops)
        elif use_cache and not self.training and labels is None and longest <= limit:
            cache = HyperNixCache(self._cache_reader())
            logits = cache.read(input_ids, attention_mask, loops)
        elif not unpadded:
            assert attention_mask is not None
            logits = self._masked_logits(input_ids, attention_mask, loops)
        else:
            # Past max_seq_len the native model reads the last max_seq_len tokens,
            # so these are the logits of those positions (enough for generate()).
            logits = self._logits(input_ids, loops)
        loss = None
        if labels is not None:
            shift = logits[:, :-1].float()
            loss = F.cross_entropy(shift.reshape(-1, shift.shape[-1]), labels[:, 1:].reshape(-1),
                                   ignore_index=-100)
            aux = getattr(self.model, "aux_loss", None)
            if self.training and isinstance(aux, torch.Tensor) and aux.requires_grad:
                loss = loss + aux
        if return_dict is False:
            return (loss, logits) if loss is not None else (logits,)
        return CausalLMOutputWithPast(loss=loss, logits=logits, past_key_values=cache)

    def prepare_inputs_for_generation(self, input_ids: torch.Tensor, past_key_values: Any = None,
                                      attention_mask: torch.Tensor | None = None, loops: int | None = None,
                                      use_cache: bool | None = None, **kwargs: Any) -> dict[str, Any]:
        limit = int(self.native_config.max_seq_len)
        cache = past_key_values if isinstance(past_key_values, HyperNixCache) else None
        longest = int(attention_mask.sum(-1).max()) if attention_mask is not None else input_ids.shape[1]
        if cache is not None and cache.valid and longest > limit:
            cache.valid = False          # past the context: the native model slides its window instead
        inputs: dict[str, Any]
        if cache is not None and cache.valid and input_ids.shape[1] > cache.get_seq_length():
            inputs = {"input_ids": input_ids[:, cache.get_seq_length():], "past_key_values": cache,
                      "attention_mask": attention_mask}
        else:
            # No cache (or a spent one): every step sees the whole sequence, or its last max_seq_len tokens.
            if input_ids.shape[1] > limit:
                input_ids = input_ids[:, -limit:]
                attention_mask = attention_mask[:, -limit:] if attention_mask is not None else None
            inputs = {"input_ids": input_ids, "attention_mask": attention_mask,
                      "use_cache": bool(use_cache) and cache is None}
        if loops is not None:
            inputs["loops"] = loops
        return inputs

    def load_native_state(self, state: dict[str, torch.Tensor]) -> None:
        """Load a native ``model.safetensors`` state dict (HyperNix's tensor names)."""
        missing, unexpected = self.model.load_state_dict(state, strict=False)
        tied = bool(self.native_config.tie_embeddings)
        missing = [k for k in missing if not (tied and k == "lm_head.weight")]
        if missing or unexpected:
            raise ValueError(f"weights do not match the config: missing {missing[:5]}, unexpected {unexpected[:5]}")
        if tied:
            self.model.tie_weights()


def register() -> None:
    """Make ``AutoConfig`` / ``AutoModelForCausalLM`` know ``hypernix_native``."""
    AutoConfig.register(MODEL_TYPE, HyperNixHFConfig, exist_ok=True)
    AutoModelForCausalLM.register(HyperNixHFConfig, HyperNixForCausalLM, exist_ok=True)


register()


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def native_folder(source: str | Path) -> Path:
    """A local folder for *source*: a path, a brewed model's name or a Hub repo (downloaded)."""
    from ..benchie.hnx import resolve

    return resolve(str(source))


def _read_config(folder: Path) -> dict[str, Any]:
    try:
        data = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"{folder} has no readable config.json") from exc
    if not isinstance(data, dict):
        raise ValueError(f"{folder}/config.json is not an object")
    return data


def _tokenizer_dir(folder: Path) -> Path | None:
    for candidate in (folder, folder / "tokenizer"):
        if (candidate / "tokenizer.json").is_file():
            return candidate
    return None


def load_tokenizer(source: str | Path) -> PreTrainedTokenizerFast:
    """The model's ``tokenizer.json`` as a Transformers fast tokenizer.

    A folder with no ``tokenizer_config.json`` names no end-of-text token;
    the first of ``<|endoftext|>``, ``</s>``, ``<eos>``, ``<|end_of_text|>``
    in its vocabulary is used, and doubles as the pad token.
    """
    folder = Path(source) if Path(source).is_dir() else native_folder(source)
    where = _tokenizer_dir(folder)
    if where is None:
        raise ValueError(f"{folder} has no tokenizer.json (a character model's char_vocab.json is not supported)")
    if (where / "tokenizer_config.json").is_file():
        tokenizer = PreTrainedTokenizerFast.from_pretrained(str(where))
    else:
        tokenizer = PreTrainedTokenizerFast(tokenizer_file=str(where / "tokenizer.json"))
    if tokenizer.eos_token is None:
        vocab = tokenizer.get_vocab()
        eos = next((t for t in END_OF_TEXT if t in vocab), None)
        if eos is not None:
            tokenizer.eos_token = eos
    if tokenizer.pad_token is None and tokenizer.eos_token is not None:
        tokenizer.pad_token = tokenizer.eos_token
    if not getattr(tokenizer, "chat_template", None):
        tokenizer.chat_template = default_chat_template(tokenizer.get_vocab())
    try:
        limit = int(_read_config(folder).get("max_seq_len") or 0)
    except ValueError:
        limit = 0
    if limit and (not tokenizer.model_max_length or tokenizer.model_max_length > limit):
        tokenizer.model_max_length = limit
    return tokenizer


def _dtype(dtype: str | torch.dtype | None) -> torch.dtype | None:
    if dtype is None or isinstance(dtype, torch.dtype):
        return dtype
    names = {"float32": torch.float32, "fp32": torch.float32, "float16": torch.float16, "fp16": torch.float16,
             "bfloat16": torch.bfloat16, "bf16": torch.bfloat16}
    if str(dtype) not in names:
        raise ValueError(f"unknown dtype {dtype!r} (float32, float16 or bfloat16)")
    return names[str(dtype)]


def load_model(source: str | Path, *, device: str | None = None, dtype: str | torch.dtype | None = None,
               tokenizer: PreTrainedTokenizerFast | None = None) -> HyperNixForCausalLM:
    """A :class:`HyperNixForCausalLM` from a native folder, name or Hub repo, or an exported one."""
    folder = Path(source) if Path(source).is_dir() else native_folder(source)
    data = _read_config(folder)
    if data.get("model_type") == MODEL_TYPE:  # written by export()
        model = HyperNixForCausalLM.from_pretrained(str(folder))
        if getattr(model, "generation_config", None) is not None:
            model.generation_config.use_cache = True   # exports before the cache saved False
    else:
        if not is_v3_family(data):
            raise ValueError(
                f"{folder} is a {data.get('arch') or 'HyperNix0xV2 / Brewer'} model; the wrapper takes "
                "HyperNix0xV3, V3-2, V3-3, V4, V4.1, V4.2, V4.2.5 (and their MoE forms) and V5. (A HyperNix0xV2 checkpoint has Ministral's layout: "
                "convert it to MinistralForCausalLM and load it with Transformers directly.)")
        weights = folder / "model.safetensors"
        if not weights.is_file():
            raise ValueError(f"{folder} has no model.safetensors")
        tokenizer = tokenizer if tokenizer is not None else (load_tokenizer(folder) if _tokenizer_dir(folder) else None)
        extra: dict[str, Any] = {"architectures": ["HyperNixForCausalLM"]}
        if tokenizer is not None and tokenizer.eos_token_id is not None:
            extra.update(eos_token_id=tokenizer.eos_token_id, pad_token_id=tokenizer.pad_token_id)
        model = HyperNixForCausalLM(HyperNixHFConfig(native=data, **extra))
        from safetensors.torch import load_file

        model.load_native_state(load_file(str(weights), device="cpu"))
        if getattr(model, "generation_config", None) is not None and tokenizer is not None:
            model.generation_config.eos_token_id = stop_token_ids(tokenizer)
            model.generation_config.pad_token_id = tokenizer.pad_token_id
    torch_dtype = _dtype(dtype)
    if torch_dtype is not None:
        model = model.to(torch_dtype)
    if device:
        model = model.to(device)
    return model.eval()


def from_pretrained(source: str | Path, *, device: str | None = None,
                    dtype: str | torch.dtype | None = None,
                    torch_dtype: str | torch.dtype | None = None) -> tuple[HyperNixForCausalLM, PreTrainedTokenizerFast]:
    """``(model, tokenizer)`` for a native HyperNix model (V3 or V4 family): a folder, a brewed model's name or a Hub repo.

    ``torch_dtype`` is accepted as the Transformers spelling of ``dtype``.
    """
    if dtype is not None and torch_dtype is not None:
        raise ValueError("pass dtype or torch_dtype, not both")
    dtype = dtype if dtype is not None else torch_dtype
    folder = Path(source) if Path(source).is_dir() else native_folder(source)
    tokenizer = load_tokenizer(folder)
    return load_model(folder, device=device, dtype=dtype, tokenizer=tokenizer), tokenizer


# ---------------------------------------------------------------------------
# Export
# ---------------------------------------------------------------------------

def export(source: str | Path, out_dir: str | Path, *, push_to: str | None = None,
           private: bool = False) -> Path:
    """Write *source* as a Transformers folder; optionally upload it to the Hub repo *push_to*.

    The folder loads with ``AutoModelForCausalLM.from_pretrained(out_dir,
    trust_remote_code=True)`` (or without it once :mod:`hypernix.wrap.hf` is
    imported) on any machine with HyperNix installed.
    """
    model, tokenizer = from_pretrained(source)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    model.config.auto_map = {"AutoConfig": "modeling_hypernix.HyperNixHFConfig",
                             "AutoModelForCausalLM": "modeling_hypernix.HyperNixForCausalLM"}
    model.save_pretrained(str(out))
    tokenizer.save_pretrained(str(out))
    (out / "modeling_hypernix.py").write_text(REMOTE_CODE, encoding="utf-8")
    if push_to:
        from huggingface_hub import HfApi

        api = HfApi()
        api.create_repo(push_to, private=private, exist_ok=True)
        api.upload_folder(folder_path=str(out), repo_id=push_to,
                          commit_message="HyperNix model in Transformers format (hypernix.wrap)")
    return out
