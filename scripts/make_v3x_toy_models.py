#!/usr/bin/env python3
"""Build toy HyperNix0xV3, V3-2 and V3-3 chat models that only answer with 0s and 1s.

    python scripts/make_v3x_toy_models.py OUT_DIR [--steps 300]

Each model is a native folder (config.json, model.safetensors, tokenizer.json)
that hyped-pro, Benchie, ``hnx wrap`` and the converters load like any
HyperNix model. They are a few thousand parameters, train in seconds on a CPU,
and are trained on ChatML conversations whose every assistant reply is a
string of 0s and 1s, so a working loader + chat template + generate path
gives a reply of only "0" and "1". Anything else in the reply is a bug.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hypernix.models.hnx0xv3 import HyperNix0xV3Config  # noqa: E402
from hypernix.models.hnx0xv3_2 import HyperNix0xV32Config, model_for  # noqa: E402
from hypernix.models.hnx0xv3_3 import HyperNix0xV33Config  # noqa: E402

SPECIALS = ["<|endoftext|>", "<|im_start|>", "<|im_end|>"]
TEMPLATE = ("{% for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n{% endfor %}"
            "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}")
SMALL = dict(vocab_size=0, d_model=32, n_layers=2, n_heads=2, n_kv_heads=1, head_dim=16, d_ff=64,
             max_seq_len=128, window=32, chunk=16, n_slots=4, slot_dim=16)
USER_LINES = ["hi", "hello", "what is 2+2?", "tell me a story", "who are you?", "count to five",
              "say something", "what's the weather?", "help", "write a poem"]
SYSTEM_LINES = ["be brief", "You are a helpful assistant.", "answer in binary", "You are HyperNix."]


def tokenizer(path: Path):
    """A byte-level BPE with the ChatML specials, trained on the toy corpus."""
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

    tok = Tokenizer(models.BPE(unk_token=None))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    corpus = USER_LINES + SYSTEM_LINES + ["user", "assistant", "system", "0", "1", "01", "10", "0101", "1100"]
    tok.train_from_iterator(corpus * 20, trainers.BpeTrainer(
        vocab_size=320, special_tokens=SPECIALS, initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    tok.save(str(path))
    return tok


def conversation(rng: random.Random) -> str:
    turns = []
    if rng.random() < 0.5:
        turns.append(f"<|im_start|>system\n{rng.choice(SYSTEM_LINES)}<|im_end|>\n")
    for _ in range(rng.randint(1, 3)):
        reply = "".join(rng.choice("01") for _ in range(rng.randint(1, 12)))
        turns.append(f"<|im_start|>user\n{rng.choice(USER_LINES)}<|im_end|>\n"
                     f"<|im_start|>assistant\n{reply}<|im_end|>\n")
    return "".join(turns) + "<|endoftext|>"


def build(cls, name: str, out: Path, steps: int, seed: int) -> Path:
    folder = out / name
    folder.mkdir(parents=True, exist_ok=True)
    tok = tokenizer(folder / "tokenizer.json")
    (folder / "tokenizer_config.json").write_text(json.dumps({  # nosec B105 - special-token names, not passwords
        "bos_token": None, "eos_token": "<|im_end|>", "pad_token": "<|endoftext|>",  # nosec B105
        "chat_template": TEMPLATE, "model_max_length": SMALL["max_seq_len"]}, indent=2))
    cfg = cls(**{**SMALL, "vocab_size": tok.get_vocab_size()}, name=name, precision="fp32")
    torch.manual_seed(seed)
    model = model_for(cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    rng = random.Random(seed)  # nosec B311 - seeded toy training data; nothing secret
    model.train()
    for _ in range(steps):
        ids = []
        while len(ids) < 8 * (SMALL["max_seq_len"] + 1):
            ids += tok.encode(conversation(rng)).ids
        x = torch.tensor(ids[: 8 * (SMALL["max_seq_len"] + 1)]).view(8, -1)
        loss = F.cross_entropy(model(x[:, :-1]).flatten(0, 1), x[:, 1:].flatten())
        opt.zero_grad()
        loss.backward()
        opt.step()
    model.eval()
    cfg.save(folder / "config.json")
    from safetensors.torch import save_model

    save_model(model, str(folder / "model.safetensors"))
    print(f"{name}: {sum(p.numel() for p in model.parameters()):,} params, final loss {loss.item():.3f} -> {folder}")
    return folder


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("out", type=Path)
    ap.add_argument("--steps", type=int, default=300)
    args = ap.parse_args()
    for cls, name in ((HyperNix0xV3Config, "toy01-v3"), (HyperNix0xV32Config, "toy01-v3-2"),
                      (HyperNix0xV33Config, "toy01-v3-3")):
        build(cls, name, args.out, args.steps, seed=7)


if __name__ == "__main__":
    main()
