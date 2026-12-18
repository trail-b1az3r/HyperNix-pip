"""`brew` for the V3 family: V3-3 dispatch, fine-tuning BPE folders, resume keeps weights.

* A V3-3 config (``arch`` ``hypernix0x-v3-3``) was sent to the V2
  ``BrewerModel`` because ``_is_v3`` only knew V3 and V3-2, so ``build``
  failed with ``no attribute 'use_sliding_window'``.
* A folder that carries its own ``tokenizer.json`` (a BPE model from the
  Hub) was trained character-level, renumbering its token ids. It is now
  trained on its own tokenizer's tokens (fine-tuning).
* Resuming from a saved folder must restore the weights and the
  character vocabulary exactly, or the next run is not a continuation.
"""
from __future__ import annotations

from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from hypernix.models.hnx0xv3 import HyperNix0xV3Config  # noqa: E402
from hypernix.models.hnx0xv3_2 import HyperNix0xV32Model, HyperNix0xV33Config  # noqa: E402
from hypernix.training.brewer import Brewer, cli_main  # noqa: E402

_TINY = dict(vocab_size=64, d_model=32, n_layers=4, n_heads=4, n_kv_heads=2,
             max_seq_len=64, window=16, chunk=8, n_slots=4, slot_dim=16,
             n_prelude=1, n_core=2, n_loops=2, n_coda=1)


def _corpus(tmp_path: Path) -> Path:
    path = tmp_path / "corpus.txt"
    path.write_text("the quick brown fox jumps over the lazy dog.\n" * 20, encoding="utf-8")
    return path


def test_v33_config_builds_as_a_v3_family_model(tmp_path):
    cfg = HyperNix0xV33Config(name="v33-tiny", **_TINY)
    brewer = Brewer(cfg, name="v33-tiny", save_dir=tmp_path / "v33-tiny")
    model = brewer.build()
    assert isinstance(model, HyperNix0xV32Model)


def _bpe_tokenizer(path: Path, vocab_size: int = 64) -> None:
    from tokenizers import Tokenizer, models, pre_tokenizers, trainers

    tok = Tokenizer(models.BPE(unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    trainer = trainers.BpeTrainer(vocab_size=vocab_size, special_tokens=["<|endoftext|>", "<unk>"])
    tok.train_from_iterator(["the quick brown fox jumps over the lazy dog."] * 50, trainer)
    tok.save(str(path))


def test_a_folder_with_its_own_tokenizer_is_fine_tuned_on_its_tokens(tmp_path, capsys):
    pytest.importorskip("tokenizers")      # an optional dependency; CI's base install has none
    from tokenizers import Tokenizer

    from hypernix.training.brewer import _TokenTextDataset

    folder = tmp_path / "bpe-model"
    v3_only = {k: v for k, v in _TINY.items() if k not in ("n_prelude", "n_core", "n_loops", "n_coda")}
    brewer = Brewer(HyperNix0xV3Config(name="bpe-model", **v3_only), name="bpe-model", save_dir=folder)
    brewer.build()
    brewer.save()
    _bpe_tokenizer(folder / "tokenizer.json")
    corpus = tmp_path / "corpus.txt"
    corpus.write_text("\n\n".join(["the quick brown fox jumps over the lazy dog."] * 40), encoding="utf-8")

    # The data is the tokenizer's ids, pieces joined by its end-of-text token: not characters.
    data = _TokenTextDataset(corpus, 16, folder / "tokenizer.json")
    tok = Tokenizer.from_file(str(folder / "tokenizer.json"))
    piece = tok.encode("the quick brown fox jumps over the lazy dog.", add_special_tokens=False).ids
    assert data.data[: len(piece) + 1].tolist() == piece + [tok.token_to_id("<|endoftext|>")]

    reloaded = Brewer.from_dir(folder)
    weights_before = (folder / "model.safetensors").read_bytes()
    reloaded.train(data_path=corpus, steps=3, batch_size=2, device="cpu")
    reloaded.save()
    assert reloaded.char_vocab is None and not (folder / "char_vocab.json").exists()
    assert (folder / "model.safetensors").read_bytes() != weights_before
    assert "tokens of its tokenizer" in capsys.readouterr().out

    # The CLI does the same.
    cli_main(["train", "--dir", str(folder), "--data", str(corpus), "--steps", "2", "--batch-size", "1",
              "--device", "cpu"])
    assert not (folder / "char_vocab.json").exists()


def test_a_tokenizer_bigger_than_the_model_is_refused(tmp_path):
    pytest.importorskip("tokenizers")
    folder = tmp_path / "small-vocab"
    v3_only = {k: v for k, v in _TINY.items() if k not in ("n_prelude", "n_core", "n_loops", "n_coda")}
    v3_only["vocab_size"] = 8
    brewer = Brewer(HyperNix0xV3Config(name="small-vocab", **v3_only), name="small-vocab", save_dir=folder)
    brewer.build()
    brewer.save()
    _bpe_tokenizer(folder / "tokenizer.json")
    corpus = tmp_path / "corpus.txt"
    corpus.write_text("the quick brown fox jumps over the lazy dog. " * 40, encoding="utf-8")
    with pytest.raises(ValueError, match="not this model's tokenizer"):
        Brewer.from_dir(folder).train(data_path=corpus, steps=1, batch_size=1, device="cpu")


def test_resume_from_saved_folder_restores_weights_and_vocab(tmp_path):
    cfg = HyperNix0xV33Config(name="resume-tiny", **_TINY)
    folder = tmp_path / "resume-tiny"
    first = Brewer(cfg, name="resume-tiny", save_dir=folder)
    first.build()
    first.train(data_path=_corpus(tmp_path), steps=3, batch_size=1, device="cpu")
    first.save()

    resumed = Brewer.from_dir(folder)
    assert resumed.char_vocab == first.char_vocab
    before = {k: v.clone() for k, v in first.model.state_dict().items()}
    for k, v in resumed.model.state_dict().items():
        assert torch.equal(v, before[k]), k


def test_brew_new_experimental_v33_writes_a_v33_config(tmp_path, capsys):
    import json

    cli_main(["new", "--preset", "cpu-nano", "-E", "v3-3", "--name", "v33-cli",
              "--save-dir", str(tmp_path)])
    data = json.loads((tmp_path / "v33-cli" / "config.json").read_text(encoding="utf-8"))
    assert data["arch"] == "hypernix0x-v3-3"
    assert "HyperNix0xV3-3" in capsys.readouterr().out


@pytest.mark.parametrize("arch,expected", [("v3", "hypernix0x-v3"), ("v3-2", "hypernix0x-v3-2"),
                                           ("v3-3", "hypernix0x-v3-3")])
def test_brew_new_arch_builds_the_stable_v3_family(tmp_path, capsys, arch, expected):
    """--arch (0.73.3.dev4): the V3 family is no longer behind -E, nor called experimental."""
    import json

    cli_main(["new", "--preset", "cpu-nano", "--arch", arch, "--name", f"m-{arch}", "--save-dir", str(tmp_path)])
    data = json.loads((tmp_path / f"m-{arch}" / "config.json").read_text(encoding="utf-8"))
    assert data["arch"] == expected
    assert "experimental" not in capsys.readouterr().out


def test_brew_new_arch_and_a_different_e_are_refused(tmp_path):
    with pytest.raises(SystemExit) as exc:
        cli_main(["new", "--preset", "cpu-nano", "--arch", "v3", "-E", "v4", "--save-dir", str(tmp_path)])
    assert exc.value.code == 2
