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

``hypernix.vocab.train`` rebuilds it (``python -m hypernix.vocab.train``).
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

__all__ = ["HNX47847", "HNX47847_SIZE", "SPECIAL_TOKENS", "CHAT_TEMPLATE", "hnx47847_path", "load_hnx47847",
           "hf_tokenizer", "write_tokenizer_files"]

HNX47847 = "hnx47847"
HNX47847_SIZE = 47_847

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
    from tokenizers import Tokenizer

    path = hnx47847_path()
    if not path.is_file():
        raise FileNotFoundError(f"{path} is missing; rebuild it with python -m hypernix.vocab.train")
    return Tokenizer.from_file(str(path))


def hf_tokenizer() -> Any:
    """hnx47847 as a Transformers ``PreTrainedTokenizerFast`` (EOS/pad and the ChatML template set)."""
    from transformers import PreTrainedTokenizerFast

    return PreTrainedTokenizerFast(
        tokenizer_file=str(hnx47847_path()), eos_token="<|endoftext|>", pad_token="<|pad|>",
        bos_token=None, unk_token=None, chat_template=CHAT_TEMPLATE,
        additional_special_tokens=[t for t in SPECIAL_TOKENS if t not in ("<|endoftext|>", "<|pad|>")])


def write_tokenizer_files(folder: str | Path) -> None:
    """Put hnx47847 (``tokenizer.json`` and ``tokenizer_config.json``) into a model folder."""
    hf_tokenizer().save_pretrained(str(folder))
