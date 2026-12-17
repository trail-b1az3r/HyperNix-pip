"""A chat reply ends at any turn marker, not only at the tokenizer's EOS.

A ChatML model can end its turn by running straight into the next
``<|im_start|>`` (or ``<|endoftext|>``) instead of closing with
``<|im_end|>``. NeoOven.chat stopped only at ``eos_token_id``, so it wrote
the next turn into this reply, and decoding with special tokens skipped hid
the markers: hyped-pro showed a toy HyperNix0xV3-2 model answering
``"user\\nuser\\nhi"``. The model here is scripted, so the test checks where
generation stops, not what an untrained model happens to sample.
"""
from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("tokenizers")
transformers = pytest.importorskip("transformers")

from hypernix.models.neo_oven import NeoOven  # noqa: E402

SPECIALS = ["<|endoftext|>", "<|im_start|>", "<|im_end|>"]
TEMPLATE = ("{% for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n{% endfor %}"
            "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}")


def chatml_tokenizer():
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

    tok = Tokenizer(models.BPE(unk_token=None))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    tok.train_from_iterator(["hello user assistant 0 1"] * 10, trainers.BpeTrainer(
        vocab_size=300, special_tokens=SPECIALS, initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    return transformers.PreTrainedTokenizerFast(
        tokenizer_object=tok, eos_token="<|im_end|>", pad_token="<|endoftext|>", chat_template=TEMPLATE)


class Scripted(torch.nn.Module):
    """Emits *script* one token per step, whatever the context."""

    def __init__(self, script: list[int], vocab: int) -> None:
        super().__init__()
        self.script, self.vocab, self.step = script, vocab, 0
        self.dummy = torch.nn.Parameter(torch.zeros(1))
        self.config = type("Config", (), {"max_position_embeddings": 256})()

    def forward(self, input_ids, **_):
        tok = self.script[min(self.step, len(self.script) - 1)]
        self.step += 1
        logits = torch.full((input_ids.size(0), input_ids.size(1), self.vocab), -1e9)
        logits[..., tok] = 0.0
        return {"logits": logits}


def oven_saying(tmp_path, pieces: list[str]) -> NeoOven:
    tok = chatml_tokenizer()
    script = []
    for piece in pieces:
        script += tok.convert_tokens_to_ids([piece]) if piece in SPECIALS else tok.encode(piece)
    return NeoOven(model=Scripted(script, len(tok)), tokenizer=tok, tokenizer_kind="hf",
                   device=torch.device("cpu"), dtype=torch.float32, model_dir=tmp_path, repo_id="test")


@pytest.mark.parametrize("marker", ["<|im_start|>", "<|endoftext|>", "<|im_end|>"])
def test_chat_reply_stops_at_any_turn_marker(tmp_path, marker):
    oven = oven_saying(tmp_path, ["10", marker, "user\nhi", "<|im_end|>"])
    reply = oven.chat([{"role": "user", "content": "hello"}], max_new_tokens=20, temperature=0.0)
    assert reply == "10"


def test_chat_stop_ids_cover_the_markers_the_tokenizer_has(tmp_path):
    oven = oven_saying(tmp_path, ["1"])
    vocab = oven.tokenizer.get_vocab()
    assert {vocab[t] for t in SPECIALS} <= set(oven._chat_stop_ids())
    assert set(oven._eos_ids()) <= set(oven._chat_stop_ids())
