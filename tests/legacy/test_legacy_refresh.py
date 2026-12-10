from __future__ import annotations

import json

import pytest

from hypernix.data.blender import CountertopBlender, HighPowerBlender
from hypernix.data.lunchbox import Lunchbox
from hypernix.data.mediocre_fridge import LABEL_GOOD, JudgeExample, synthesize_judge_corpus
from hypernix.data.pans import Wok
from hypernix.evaluation.new_fridge import parse_training_log


def test_wok_uses_bounded_buffer_and_is_reproducible():
    source = (f"line {i}" for i in range(40))
    first = list(Wok(source, seed=5, shuffle_buffer_size=4))
    second = list(Wok((f"line {i}" for i in range(40)), seed=5, shuffle_buffer_size=4))
    assert sorted(first) == sorted(second)
    assert first == second


def test_wok_rejects_invalid_augmentation_and_buffer():
    with pytest.raises(ValueError):
        Wok([], reverse_ratio=1.5)
    with pytest.raises(ValueError):
        Wok([], shuffle_buffer_size=0)


def test_high_power_blender_streams_and_validates_buffer():
    blender = HighPowerBlender([iter(["a", "b"]), iter(["c", "d"])],
                               seed=2, buffer_size=2)
    assert sorted(list(blender)) == ["a", "b", "c", "d"]
    with pytest.raises(ValueError):
        HighPowerBlender([], buffer_size=0)


def test_countertop_blender_rejects_invalid_weights():
    with pytest.raises(ValueError, match="weights"):
        list(CountertopBlender([["a"], ["b"]], weights=[1.0, -1.0]))


def test_training_log_parser_reads_console_and_jsonl():
    text = (
        "[hypernix.train] step 2/10  loss=1.2500  ppl=3.49\n"
        '{"step": 3, "train_loss": 0.875, "learning_rate": 0.0001}\n'
        '{"step": 4, "train_loss": NaN}\n'
    )
    assert parse_training_log(text) == [(2, 1.25), (3, 0.875)]


def test_judge_examples_and_corpus_validate_labels_and_ratio(tmp_path):
    with pytest.raises(ValueError, match="GOOD or BAD"):
        JudgeExample("question", "answer", "MAYBE")
    with pytest.raises(ValueError, match="good_ratio"):
        synthesize_judge_corpus(4, tmp_path / "bad.txt", good_ratio=1.1)
    output = synthesize_judge_corpus(5, tmp_path / "good.txt", seed=4)
    assert len(output.read_text(encoding="utf-8").splitlines()) == 5



def test_lunchbox_streams_fixed_schema_jsonl(tmp_path):
    output = tmp_path / "streamed.jsonl"
    records = ({"prompt": f"q{i}", "score": score}
               for i, score in enumerate((1, 2.5, None)))
    written = Lunchbox.pack_jsonl_stream(
        records, output, required_columns=("prompt", "score", "reference")
    )
    rows = [json.loads(line) for line in written.read_text(encoding="utf-8").splitlines()]
    assert rows == [
        {"prompt": "q0", "score": 1, "reference": None},
        {"prompt": "q1", "score": 2.5, "reference": None},
        {"prompt": "q2", "score": None, "reference": None},
    ]


def test_lunchbox_stream_rejects_schema_drift_atomically(tmp_path):
    output = tmp_path / "bad.jsonl"
    records = iter(({"score": 1}, {"score": "bad"}))
    with pytest.raises(ValueError, match="mixed types"):
        Lunchbox.pack_jsonl_stream(records, output, required_columns=("score",))
    assert not output.exists()
    assert not output.with_name("bad.jsonl.tmp").exists()
