from __future__ import annotations

import json

import pytest
import torch

from hypernix.full.train import (
    FullTrainConfig,
    _BatchStream,
    _iter_text_files,
    _iter_token_blocks,
    _shuffle_stream,
)


class TinyTokenizer:
    eos_token_id = 99

    def encode(self, text, add_special_tokens=False):
        return [ord(char) % 50 for char in text]


def test_full_train_config_rejects_invalid_values(tmp_path):
    cfg = FullTrainConfig(tmp_path, tmp_path / "data.txt", tmp_path / "out",
                          gradient_accumulation_steps=0)
    with pytest.raises(ValueError, match="gradient_accumulation_steps"):
        cfg.validate()


def test_streams_text_and_jsonl_records(tmp_path):
    (tmp_path / "a.txt").write_text("alpha\nbeta\n", encoding="utf-8")
    (tmp_path / "b.jsonl").write_text(
        json.dumps({"text": "gamma"}) + "\n" +
        json.dumps({"text": "delta"}) + "\n", encoding="utf-8"
    )
    assert list(_iter_text_files(tmp_path, "text")) == ["alpha", "beta", "gamma", "delta"]


def test_token_blocks_are_fixed_width_and_incremental(tmp_path):
    corpus = tmp_path / "corpus.txt"
    corpus.write_text("abcdefghijklmno", encoding="utf-8")
    blocks = list(_iter_token_blocks(corpus, TinyTokenizer(), context_length=4))
    assert blocks
    assert all(block.dtype == torch.long and tuple(block.shape) == (5,) for block in blocks)


def test_bounded_shuffle_preserves_every_record():
    source = iter(torch.tensor([i]) for i in range(100))
    shuffled = list(_shuffle_stream(source, size=7, seed=13))
    assert sorted(int(item.item()) for item in shuffled) == list(range(100))
    again = list(_shuffle_stream(iter(torch.tensor([i]) for i in range(100)), 7, 13))
    assert [int(x.item()) for x in shuffled] == [int(x.item()) for x in again]



def test_batch_stream_can_recreate_checkpoint_position(tmp_path):
    corpus = tmp_path / "corpus.txt"
    corpus.write_text("abcdefghijklmnopqrstuvwxyz" * 3, encoding="utf-8")
    cfg = FullTrainConfig(tmp_path, corpus, tmp_path / "out",
                          batch_size=1, context_length=3, shuffle_buffer=3)
    first_stream = _BatchStream(corpus, TinyTokenizer(), cfg, shuffle=True, seed=17)
    first_stream.next_batch(torch.device("cpu"))
    expected = first_stream.next_batch(torch.device("cpu"))

    resumed = _BatchStream(corpus, TinyTokenizer(), cfg, shuffle=True, seed=17)
    resumed.seek(1)
    actual = resumed.next_batch(torch.device("cpu"))
    assert torch.equal(actual, expected)


def test_early_stopping_requires_validation_data(tmp_path):
    cfg = FullTrainConfig(tmp_path, tmp_path / "data.txt", tmp_path / "out",
                          early_stopping_patience=2)
    with pytest.raises(ValueError, match="validation_path"):
        cfg.validate()



def test_full_train_config_rejects_non_finite_hyperparameters(tmp_path):
    cfg = FullTrainConfig(tmp_path, tmp_path / "data.txt", tmp_path / "out",
                          learning_rate=float("nan"))
    with pytest.raises(ValueError, match="finite"):
        cfg.validate()


def test_wsd_schedule_is_flat_then_decays_as_one_minus_sqrt(tmp_path):
    from hypernix.full.train import _make_scheduler

    cfg = FullTrainConfig(tmp_path, tmp_path / "data.txt", tmp_path / "out", steps=110, warmup_steps=10,
                          learning_rate=1.0, min_learning_rate=0.0, scheduler="wsd", decay_fraction=0.2)
    cfg.validate()
    opt = torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=1.0)
    sched = _make_scheduler(opt, cfg)
    lrs = []
    for _ in range(110):
        lrs.append(opt.param_groups[0]["lr"])
        opt.step()
        sched.step()
    assert lrs[0] == pytest.approx(0.1) and lrs[9] == pytest.approx(1.0)      # warmup
    assert all(lr == pytest.approx(1.0) for lr in lrs[10:90])                 # stable for 80%
    assert lrs[95] == pytest.approx(1 - (5 / 20) ** 0.5)                     # 1 - sqrt(t) decay
    with pytest.raises(ValueError, match="decay_fraction"):
        FullTrainConfig(tmp_path, tmp_path / "d", tmp_path / "o", scheduler="wsd", decay_fraction=0).validate()


def test_a_jsonl_file_with_no_text_column_stops_the_run_loudly(tmp_path):
    """english_quotes keeps its text under "quote"; read as "text" it once fed a run 0 tokens, silently."""
    (tmp_path / "a.jsonl").write_text(json.dumps({"text": "kept"}) + "\n")
    (tmp_path / "b.jsonl").write_text("".join(json.dumps({"quote": f"q{i}", "author": "x"}) + "\n" for i in range(3)))
    with pytest.raises(ValueError, match=r"b\.jsonl.*'text'.*\['quote', 'author'\]"):
        list(_iter_text_files(tmp_path, "text"))
    assert list(_iter_text_files(tmp_path / "b.jsonl", "quote")) == ["q0", "q1", "q2"]


def test_a_csv_file_with_no_text_column_stops_the_run_loudly(tmp_path):
    (tmp_path / "c.csv").write_text("quote,author\nhello,x\n")
    with pytest.raises(ValueError, match=r"c\.csv.*\['quote', 'author'\]"):
        list(_iter_text_files(tmp_path, "text"))


def test_some_empty_records_are_still_fine(tmp_path):
    (tmp_path / "d.jsonl").write_text(json.dumps({"text": ""}) + "\n" + json.dumps({"text": "ok"}) + "\n")
    assert list(_iter_text_files(tmp_path, "text")) == ["ok"]
