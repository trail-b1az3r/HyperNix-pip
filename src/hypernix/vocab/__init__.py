"""hypernix.vocab — HyperNix's own tokenizers.

``hnx47847`` is the tokenizer of HyperNix0xV4: a byte-level BPE of exactly
47,847 tokens (the 47,847 ids 0..47846), trained on English web text, code
and a slice of other languages. Byte-level, so every string encodes (no
unknown token); digits are split one by one, so numbers tokenize the same
way wherever they appear; and the special tokens chat, tool calling,
reasoning and fill-in-the-middle need have fixed, low ids::

    from hypernix.vocab import load_hnx47847
    tok = load_hnx47847()                  # a tokenizers.Tokenizer
    tok.encode("Hello, world!").ids

``hnx-mini`` is the tokenizer of the small models (HyperNix0xV4.2.5 and V5,
under 15M parameters): hnx47847's first 7,498 tokens — the same special
tokens, bytes and first 7,210 merges, so every hnx-mini id means the same
token in hnx47847. At d_model 256 its embedding is 1.9M parameters where
hnx47847's is 12.2M, which leaves a 15M model room for layers::

    from hypernix.vocab import load_tokenizer
    tok = load_tokenizer("hnx-mini")

``hypernix.vocab.train`` rebuilds them (``python -m hypernix.vocab.train``,
``--mini`` for hnx-mini).
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

__all__ = ["HNX47847", "HNX47847_SIZE", "HNX_MINI", "HNX_MINI_SIZE", "TOKENIZERS", "SPECIAL_TOKENS",
           "CHAT_TEMPLATE", "hnx47847_path", "load_hnx47847", "tokenizer_path", "load_tokenizer", "load_hnx_mini",
           "hf_tokenizer", "write_tokenizer_files"]

HNX47847 = "hnx47847"
HNX47847_SIZE = 47_847
HNX_MINI = "hnx-mini"
HNX_MINI_SIZE = 7_498
#: Every shipped tokenizer, by name, with its size.
TOKENIZERS = {HNX47847: HNX47847_SIZE, HNX_MINI: HNX_MINI_SIZE}

#: Ids 0..len-1, in this order, in every build of the tokenizer.
SPECIAL_TOKENS = (
    "<|endoftext|>", "<|im_start|>", "<|im_end|>", "<|pad|>",
    "<tool_call>", "</tool_call>", "<tool_response>", "</tool_response>",
    "<think>", "</think>",
    "<|fim_prefix|>", "<|fim_middle|>", "<|fim_suffix|>",
    "<|system|>", "<|user|>", "<|assistant|>",
    *(f"<|reserved_{i}|>" for i in range(16)),
)

#: ChatML, the format the special tokens are for.
CHAT_TEMPLATE = (
    "{% for message in messages %}<|im_start|>{{ message['role'] }}\n{{ message['content'] }}<|im_end|>\n"
    "{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
)


def hnx47847_path() -> Path:
    """The shipped ``tokenizer.json``."""
    return Path(__file__).with_name(HNX47847) / "tokenizer.json"


def load_hnx47847() -> Any:
    """The hnx47847 tokenizer as a ``tokenizers.Tokenizer``."""
    from hypernix.system.deps import require_tokenizers

    require_tokenizers()
    from tokenizers import Tokenizer

    path = hnx47847_path()
    if not path.is_file():
        raise FileNotFoundError(f"{path} is missing; rebuild it with python -m hypernix.vocab.train")
    return Tokenizer.from_file(str(path))


def tokenizer_path(name: str = HNX47847) -> Path:
    """The shipped ``tokenizer.json`` of *name* (``hnx47847`` or ``hnx-mini``)."""
    if name not in TOKENIZERS:
        raise ValueError(f"unknown tokenizer {name!r}; choose {', '.join(TOKENIZERS)}")
    return Path(__file__).with_name(name) / "tokenizer.json"


def load_tokenizer(name: str = HNX47847) -> Any:
    """A shipped tokenizer as a ``tokenizers.Tokenizer``."""
    from hypernix.system.deps import require_tokenizers

    require_tokenizers()
    from tokenizers import Tokenizer

    path = tokenizer_path(name)
    if not path.is_file():
        hint = " --mini" if name == HNX_MINI else ""
        raise FileNotFoundError(f"{path} is missing; rebuild it with python -m hypernix.vocab.train{hint}")
    return Tokenizer.from_file(str(path))


def load_hnx_mini() -> Any:
    """The hnx-mini tokenizer (7,498 tokens) as a ``tokenizers.Tokenizer``."""
    return load_tokenizer(HNX_MINI)


def hf_tokenizer(name: str = HNX47847) -> Any:
    """A shipped tokenizer as a Transformers ``PreTrainedTokenizerFast`` (EOS/pad and the ChatML template set)."""
    from transformers import PreTrainedTokenizerFast

    return PreTrainedTokenizerFast(
        tokenizer_file=str(tokenizer_path(name)), eos_token="<|endoftext|>", pad_token="<|pad|>",
        bos_token=None, unk_token=None, chat_template=CHAT_TEMPLATE,
        additional_special_tokens=[t for t in SPECIAL_TOKENS if t not in ("<|endoftext|>", "<|pad|>")])


def write_tokenizer_files(folder: str | Path, name: str = HNX47847) -> None:
    """Put a shipped tokenizer (``tokenizer.json`` and ``tokenizer_config.json``) into a model folder."""
    hf_tokenizer(name).save_pretrained(str(folder))
