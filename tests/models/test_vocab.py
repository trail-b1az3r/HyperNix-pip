"""hypernix.vocab: the hnx47847 tokenizer."""
from __future__ import annotations

import pytest

pytest.importorskip("tokenizers")

from hypernix import vocab  # noqa: E402
from hypernix.vocab import train  # noqa: E402


def test_hnx47847_has_exactly_47847_tokens_and_fixed_special_ids():
    tok = vocab.load_hnx47847()
    assert tok.get_vocab_size() == vocab.HNX47847_SIZE == 47847
    for i, special in enumerate(vocab.SPECIAL_TOKENS):
        assert tok.token_to_id(special) == i


@pytest.mark.parametrize("text", ["Hello, world!", "def f(x):\n    return x ** 2\n", "Größe: 3.14159",
                                  "日本語のテキスト", "emoji 🦀 and tabs\t\tend", "<|im_start|>user\nhi<|im_end|>"])
def test_every_string_round_trips(text):
    tok = vocab.load_hnx47847()
    assert tok.decode(tok.encode(text).ids, skip_special_tokens=False) == text


def test_digits_are_one_token_each_and_specials_are_atomic():
    tok = vocab.load_hnx47847()
    assert tok.encode("2026").tokens == ["2", "0", "2", "6"]
    assert tok.encode("<|im_end|>").ids == [2]


def test_transformers_view_and_chat_template(tmp_path):
    pytest.importorskip("transformers")
    hf = vocab.hf_tokenizer()
    assert hf.eos_token_id == 0 and hf.pad_token_id == 3 and len(hf) == 47847
    text = hf.apply_chat_template([{"role": "user", "content": "hi"}], tokenize=False, add_generation_prompt=True)
    assert text == "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n"
    vocab.write_tokenizer_files(tmp_path)
    assert (tmp_path / "tokenizer.json").is_file() and (tmp_path / "tokenizer_config.json").is_file()


def test_the_trainer_hits_its_vocabulary_size_exactly():
    import random

    rng = random.Random(0)
    words = ["".join(rng.choice("abcdefghijklmnopqrstuvwxyz") for _ in range(rng.randint(2, 9))) for _ in range(800)]
    corpus = [" ".join(rng.choice(words) for _ in range(40)) for _ in range(300)]
    tok = train.train_on(corpus, vocab_size=400)
    assert tok.get_vocab_size() == 400 and tok.token_to_id("<|endoftext|>") == 0
