"""hyperVox v2: the Phonon / Pocket TTS architecture, data preparation and training (no downloads)."""
from __future__ import annotations

import json
import wave

import pytest

torch = pytest.importorskip("torch")
np = pytest.importorskip("numpy")
transformers = pytest.importorskip("transformers")
pytest.importorskip("transformers.models.gradium_phonon_tts")

from hypernix.models import hypervox_flow as hf  # noqa: E402
from hypernix.models import hypervox_train as ht  # noqa: E402


class FakeCodec(torch.nn.Module):
    """Latents = per-frame mean and spread of the audio, tiled to 32 dims; decode = silence of the right length."""

    def __init__(self):
        super().__init__()
        self.w = torch.nn.Parameter(torch.zeros(1))

    def encode(self, wav):
        frames = wav.reshape(wav.shape[0], -1, hf.FRAME_SAMPLES)
        feats = torch.stack([frames.mean(-1), frames.std(-1)], -1).repeat(1, 1, hf.LATENT_DIM // 2)
        return type("Enc", (), {"latents": feats})()

    def decode(self, latents):
        return type("Dec", (), {"audio_values": torch.zeros(latents.shape[0], 1, latents.shape[1] * hf.FRAME_SAMPLES)})()


class FakeTokenizer:
    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [7 + (ord(c) % 3990) for c in text]}


def _clipstore(path, speaker="ljspeech", n=8):
    rng = np.random.default_rng(0)
    clips = [(f"{speaker}{i}", f"Clip number {i}.", (rng.standard_normal(22050 // 2 + 3000 * i) * 3000).astype(np.int16),
              22050, speaker) for i in range(n)]
    return ht.write_store(path, clips, val=1)


def test_presets_match_the_phonon_sizes():
    counts = {}
    for name, expected in (("7m", 7_115_969), ("31m", 30_786_113), ("40m", 39_522_113)):
        with torch.device("meta"):
            counts[name] = hf.num_params(hf.new_model(name))
        assert counts[name] == expected, (name, counts[name])
    cfg = hf.build_config("31m")
    assert (cfg.hidden_size, cfg.num_hidden_layers, cfg.intermediate_size, cfg.flow_head_config.num_hidden_layers) == \
        (512, 6, 2048, 6)                                          # phonon-31m-en's own architecture
    with pytest.raises(ValueError):
        hf.build_config("99m")


def test_normalize_text_spells_numbers_and_keeps_case():
    assert hf.normalize_text("Hello,  World — it's 1,205!") == "Hello, World — it's one thousand two hundred five!"


def test_prepare_encodes_every_store_as_one_voice(tmp_path):
    a = _clipstore(tmp_path / "a", "ljspeech")
    b = _clipstore(tmp_path / "b", "librivox-characters-female", n=5)
    out = hf.prepare([str(a), str(b)], tmp_path / "lat", device="cpu", val=1, codec=FakeCodec(),
                     tokenizer=FakeTokenizer())
    meta = json.loads((out / "meta.json").read_text())
    assert meta["clips"] == 13 and meta["sources"] == ["ljspeech", "librivox-characters-female"]
    train, val = hf.LatentStore(out, "train"), hf.LatentStore(out, "val")
    assert len(train) + len(val) == 13 and {r["source"] for r in val.rows} == {"ljspeech", "librivox-characters-female"}
    r = train.rows[0]
    secs = next(x["length"] for x in ht.ClipStore(a).rows + ht.ClipStore(a, "val").rows if x["id"] == r["id"]) / 22050
    assert r["frames"] == max(1, int(np.ceil(secs * 24000 / hf.FRAME_SAMPLES)))    # 24 kHz, 80 ms frames
    assert train.clip(0).shape == (r["frames"], hf.LATENT_DIM)
    batch = hf.collate(train, [0, 1], hf.build_config("7m"))
    ids = batch["input_ids"][0]
    n_text = len(train.rows[0]["ids"])
    assert int(ids[n_text]) == 4 and (ids[n_text + 1: n_text + 1 + train.rows[0]["frames"]] == 6).all()
    assert batch["labels_mask"].sum() == train.rows[0]["frames"] + train.rows[1]["frames"]


def test_batches_respect_the_frame_budget(tmp_path):
    out = hf.prepare([str(_clipstore(tmp_path / "a", n=12))], tmp_path / "lat", device="cpu", val=1,
                     codec=FakeCodec(), tokenizer=FakeTokenizer())
    store = hf.LatentStore(out)
    import random
    gen = store.batches(40, random.Random(0))
    for _ in range(10):
        idx = next(gen)
        longest = max(store.rows[i]["frames"] for i in idx)
        assert longest * len(idx) <= 40 or len(idx) == 1


def test_a_short_run_trains_checkpoints_samples_resumes_and_publishes(tmp_path):
    out = hf.prepare([str(_clipstore(tmp_path / "a", n=6))], tmp_path / "lat", device="cpu", val=1,
                     codec=FakeCodec(), tokenizer=FakeTokenizer())
    uploads = []

    class Api:
        def upload_folder(self, **kw):
            uploads.append(kw["commit_message"])

    inject = dict(codec=FakeCodec(), tokenizer=FakeTokenizer(), api=Api())
    tc = hf.FlowTrainConfig(data=str(out), out=str(tmp_path / "run"), preset="7m", device="cpu", steps=2,
                            max_frames=60, log_every=1, save_every=2, warmup=1, val_batches=1, threads=1, hub_repo="me/hv2",
                            name="Tessa")
    hf.train(tc, **inject)
    run = tmp_path / "run"
    lines = [json.loads(x) for x in (run / "metrics.jsonl").read_text().splitlines()]
    assert [x["step"] for x in lines] == [1, 2] and "val_loss" in lines[1]
    assert all(np.isfinite(x["loss"]) for x in lines)
    with wave.open(str(run / "samples" / "step0000002.wav")) as w:
        assert w.getframerate() == 24000
    assert (run / "model" / "config.json").exists() and uploads[-1] == "Tessa 7m step 2"
    card = (run / "README.md").read_text()
    assert card.splitlines()[5] == "# Tessa (7m, training in progress)"
    assert "Phonon" in card and "Pocket TTS" in card and "CC BY 4.0" in card and "| 2 |" in card
    hf.train(hf.FlowTrainConfig(**{**vars(tc), "steps": 3}), **inject)      # resumes, not restarts
    assert torch.load(run / "ckpt.pt", weights_only=True)["step"] == 3
    with pytest.raises(SystemExit, match="preset"):
        hf._Trainer(hf.FlowTrainConfig(**{**vars(tc), "preset": "31m"}), **inject)


def test_a_broken_torchvision_is_hidden_from_transformers(monkeypatch):
    import builtins
    import sys

    import transformers.utils as tu
    import transformers.utils.import_utils as iu

    real_import = builtins.__import__

    def fake_import(name, *a, **kw):
        if name == "torchvision":
            raise RuntimeError("PyTorch and torchvision were compiled with different CUDA major versions")
        return real_import(name, *a, **kw)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    monkeypatch.setattr(iu, "is_torchvision_available", iu.is_torchvision_available)
    monkeypatch.setattr(tu, "is_torchvision_available", tu.is_torchvision_available)
    monkeypatch.delitem(sys.modules, "transformers.image_utils", raising=False)
    monkeypatch.delitem(sys.modules, "torchvision", raising=False)
    hf._hide_broken_torchvision()
    assert iu.is_torchvision_available() is False and tu.is_torchvision_available() is False
