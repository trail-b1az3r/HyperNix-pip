"""Build the hnx47847 tokenizer.

    python -m hypernix.vocab.train [--out DIR] [--web-docs 120000] [--code-docs 40000] [--other-docs 20000]

Streams a public corpus from the Hugging Face Hub (nothing is stored but the
text it reads): FineWeb-Edu for English, The Stack's small permissive split
for code, and Wikipedia in a handful of other languages. Then trains a
byte-level BPE to exactly :data:`hypernix.vocab.HNX47847_SIZE` tokens with
:data:`hypernix.vocab.SPECIAL_TOKENS` first.

``train_on(texts)`` does the training on any iterable of strings (the tests
use it on a tiny corpus with a small vocabulary).
"""
from __future__ import annotations

import argparse
import itertools
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

from . import HNX47847, HNX47847_SIZE, SPECIAL_TOKENS

#: GPT-4-style pre-split, except that digits go one at a time (\p{N} alone).
SPLIT = (r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}"
         r"| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+")

#: (dataset, config, split, text field, documents) by default.
SOURCES = {
    "web": ("HuggingFaceFW/fineweb-edu", "sample-10BT", "train", "text", 120_000),
    "code": ("bigcode/the-stack-smol", None, "train", "content", 40_000),
    "other": ("wikimedia/wikipedia", None, "train", "text", 20_000),
}
#: The Stack's small split is ordered by language: sample each.
CODE_LANGUAGES = ("python", "javascript", "typescript", "c", "c++", "rust", "go", "java", "c-sharp", "shell",
                  "markdown", "html", "css", "sql", "php", "ruby", "lua",
                  "cmake", "dockerfile", "makefile")
OTHER_LANGUAGES = ("20231101.de", "20231101.fr", "20231101.es", "20231101.ja", "20231101.zh", "20231101.ru",
                   "20231101.pt", "20231101.it")


def build(vocab_size: int = HNX47847_SIZE) -> tuple[Any, Any]:
    """An untrained tokenizer and its trainer."""
    from tokenizers import Regex, Tokenizer, decoders, models, normalizers, pre_tokenizers, trainers

    tok = Tokenizer(models.BPE(byte_fallback=False))
    tok.normalizer = normalizers.NFC()
    tok.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Split(Regex(SPLIT), behavior="isolated"),
        pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
    ])
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size, min_frequency=2, special_tokens=list(SPECIAL_TOKENS),
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False)
    return tok, trainer


def train_on(texts: Iterable[str], vocab_size: int = HNX47847_SIZE) -> Any:
    tok, trainer = build(vocab_size)
    tok.train_from_iterator(texts, trainer=trainer)
    return tok


def _stream(name: str, config: str | None, split: str, field: str, limit: int,
            data_dir: str | None = None) -> Iterator[str]:
    from datasets import load_dataset

    data = load_dataset(name, config, split=split, streaming=True, data_dir=data_dir)
    for row in itertools.islice(data, limit):
        text = row.get(field)
        if isinstance(text, str) and text.strip():
            yield text[:20_000]


def corpus(web: int, code: int, other: int) -> Iterator[str]:
    name, config, split, field, _ = SOURCES["web"]
    yield from _stream(name, config, split, field, web)
    name, config, split, field, _ = SOURCES["code"]
    each = max(1, code // len(CODE_LANGUAGES))
    for language in CODE_LANGUAGES:
        try:
            yield from _stream(name, config, split, field, each, data_dir=f"data/{language}")
        except Exception as exc:  # noqa: BLE001 - a language the split lacks: skip it, say so
            print(f"[vocab] skipped code language {language}: {type(exc).__name__}")
    name, _, split, field, _ = SOURCES["other"]
    per = max(1, other // len(OTHER_LANGUAGES))
    for language in OTHER_LANGUAGES:
        yield from _stream(name, language, split, field, per)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", default=str(Path(__file__).with_name(HNX47847)))
    parser.add_argument("--web-docs", type=int, default=SOURCES["web"][4])
    parser.add_argument("--code-docs", type=int, default=SOURCES["code"][4])
    parser.add_argument("--other-docs", type=int, default=SOURCES["other"][4])
    args = parser.parse_args(argv)
    tok = train_on(corpus(args.web_docs, args.code_docs, args.other_docs))
    size = tok.get_vocab_size()
    if size != HNX47847_SIZE:
        raise SystemExit(f"trained {size} tokens, not {HNX47847_SIZE}: give it more text")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tok.save(str(out / "tokenizer.json"))
    print(f"✓ {out / 'tokenizer.json'}: {size} tokens")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
