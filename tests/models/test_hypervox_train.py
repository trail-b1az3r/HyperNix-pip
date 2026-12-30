"""hyperVox trainer: the clip store, a few real training steps, checkpoints and resume."""
from __future__ import annotations

import json
import random
import wave

import pytest

torch = pytest.importorskip("torch")
np = pytest.importorskip("numpy")

from hypernix.models import hypervox as hv  # noqa: E402
from hypernix.models import hypervox_train as ht  # noqa: E402


def _store(tmp_path, n=6, val=2):
    rng = np.random.default_rng(0)
    clips = []
    for i in range(n):
        length = int(22050 * (0.4 + 0.1 * i))
        t = np.arange(length) / 22050
        pcm = (0.3 * np.sin(2 * np.pi * (180 + 20 * i) * t) + 0.02 * rng.standard_normal(length)) * 32767
        clips.append((f"c{i}", f"clip number {i}.", pcm.astype(np.int16), 22050))
    return ht.write_store(tmp_path / "data", clips, val=val)


def test_store_round_trips_audio_and_splits(tmp_path):
    root = _store(tmp_path)
    train, val = ht.ClipStore(root, "train"), ht.ClipStore(root, "val")
    assert (len(train), len(val)) == (4, 2)
    assert train.tokens[0] == hv.HyperVoxTokenizer().encode("clip number zero.")
    assert train.wav(1).dtype == np.float32 and len(train.wav(1)) == int(22050 * 0.5)
    batch = next(train.batches(2, random.Random(0)))
    assert len(batch) == 2
    b = ht.collate(train, batch, hv.preset("mini"), 4096, random.Random(0))
    assert b["crops"].shape == (2, 4096) and b["mel_lens"].tolist() == [n // 256 + 1 for n in
                                                                       (len(train.wav(i)) for i in batch)]


def test_mixed_rates_are_refused(tmp_path):
    clips = [("a", "a", np.zeros(100, np.int16), 22050), ("b", "b", np.zeros(100, np.int16), 16000)]
    with pytest.raises(ValueError):
        ht.write_store(tmp_path / "d", clips)


def test_training_steps_checkpoint_and_resume(tmp_path):
    root = _store(tmp_path)
    out = tmp_path / "run"
    tc = ht.TrainConfig(data=str(root), out=str(out), preset="mini", device="cpu", steps=3, batch_size=2,
                        segment=4096, log_every=1, save_every=2, sample_every=2, bin_start=1, disc_start=2,
                        warmup=2, val_batches=1, threads=1)
    ht.train(tc)
    lines = [json.loads(x) for x in (out / "metrics.jsonl").read_text().splitlines()]
    assert [x["step"] for x in lines] == [1, 2, 3]
    assert "d_loss" not in lines[0] and "d_loss" in lines[2]          # the discriminator starts at disc_start
    assert "val_a_mel" in lines[1]
    assert all(np.isfinite(v) for x in lines for v in x.values())
    with wave.open(str(out / "samples" / "step0000002_tts.wav")) as w:
        assert w.getframerate() == 22050 and w.getnframes() > 0
    assert (out / "samples" / "step0000002_vocoder.wav").exists()
    model = hv.HyperVoxModel.from_pretrained(out / "model")
    assert model.cfg == hv.preset("mini")

    before = torch.load(out / "ckpt.pt", weights_only=False)
    assert before["step"] == 3
    ht.train(ht.TrainConfig(**{**vars(tc), "steps": 4}))
    after = torch.load(out / "ckpt.pt", weights_only=False)
    assert after["step"] == 4 and after["opt_a"]["state"]               # resumed, not restarted
    lines = [json.loads(x) for x in (out / "metrics.jsonl").read_text().splitlines()]
    assert lines[-1]["step"] == 4


def test_cli_parses_every_train_option(tmp_path, monkeypatch):
    seen = {}
    monkeypatch.setattr(ht, "train", lambda tc: seen.setdefault("tc", tc))
    assert ht.main(["train", "--data", "d", "--out", "o", "--preset", "mini", "--batch-size", "8",
                    "--disc-start", "7", "--lr", "0.002"]) == 0
    tc = seen["tc"]
    assert (tc.batch_size, tc.disc_start, tc.lr, tc.preset) == (8, 7, 0.002, "mini")
