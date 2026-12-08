"""`brew` for the V3 family: V3-3 dispatch, BPE folders refused, resume keeps weights.

* A V3-3 config (``arch`` ``hypernix0x-v3-3``) was sent to the V2
  ``BrewerModel`` because ``_is_v3`` only knew V3 and V3-2, so ``build``
  failed with ``no attribute 'use_sliding_window'``.
* Brew trains character-level. Training a folder that carries its own
  ``tokenizer.json`` (a BPE model) renumbered its token ids to characters
  and trained the wrong ones without any error. It is refused now.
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


def test_brew_refuses_to_train_a_folder_with_its_own_tokenizer(tmp_path, capsys):
    folder = tmp_path / "bpe-model"
    v3_only = {k: v for k, v in _TINY.items() if k not in ("n_prelude", "n_core", "n_loops", "n_coda")}
    brewer = Brewer(HyperNix0xV3Config(name="bpe-model", **v3_only),
                    name="bpe-model", save_dir=folder)
    brewer.build()
    brewer.save()
    (folder / "tokenizer.json").write_text("{}", encoding="utf-8")
    weights_before = (folder / "model.safetensors").read_bytes()

    reloaded = Brewer.from_dir(folder)
    with pytest.raises(ValueError, match="own tokenizer"):
        reloaded.train(data_path=_corpus(tmp_path), steps=2, batch_size=1, device="cpu")
    assert (folder / "model.safetensors").read_bytes() == weights_before

    # The CLI reports the same refusal as a clean exit, not a traceback.
    with pytest.raises(SystemExit) as exc:
        cli_main(["train", "--dir", str(folder), "--data", str(_corpus(tmp_path)),
                  "--steps", "2", "--batch-size", "1", "--device", "cpu"])
    assert exc.value.code == 1
    assert "own tokenizer" in capsys.readouterr().err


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
