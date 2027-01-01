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


def test_speakers_are_labelled_resampled_and_held_out_each(tmp_path):
    t = np.arange(24000) / 24000
    tone = (0.3 * np.sin(2 * np.pi * 220 * t) * 32767).astype(np.int16)
    clips = [(f"a{i}", "one.", np.zeros(22050, np.int16), 22050, "ljspeech") for i in range(4)]
    clips += [(f"b{i}", "two.", tone, 24000, "tiny-voca-F2") for i in range(3)]
    root = ht.write_store(tmp_path / "d", clips, val=1)
    meta = json.loads((root / "meta.json").read_text())
    assert meta["speakers"] == ["ljspeech", "tiny-voca-F2"] and meta["sample_rate"] == 22050
    train, val = ht.ClipStore(root, "train"), ht.ClipStore(root, "val")
    assert sorted(val.speaker_ids) == [0, 1]                   # one held out per voice
    assert train.speaker_ids.count(1) == 2
    b_wav = train.wav(train.speaker_ids.index(1))
    assert len(b_wav) == 22050                                 # 1 s at 24 kHz is 22050 samples here
    spectrum = np.abs(np.fft.rfft(b_wav))
    assert abs(np.argmax(spectrum) * 22050 / len(b_wav) - 220) < 2   # the tone survived resampling


def test_two_voices_train_with_a_speaker_embedding_and_sample_each(tmp_path):
    rng = np.random.default_rng(1)
    clips = [(f"c{i}", f"clip {i}.", (rng.standard_normal(9000) * 3000).astype(np.int16), 22050,
              "ljspeech" if i % 2 else "tiny-voca-F2") for i in range(8)]
    root = ht.write_store(tmp_path / "d", clips, val=1)
    out = tmp_path / "run"
    ht.train(ht.TrainConfig(data=str(root), out=str(out), preset="mini", device="cpu", steps=2, batch_size=2,
                            segment=4096, log_every=1, save_every=2, sample_every=2, warmup=1, val_batches=1,
                            threads=1, disc_start=100))
    model = hv.HyperVoxModel.from_pretrained(out / "model")
    assert model.cfg.n_speakers == 2 and model.speaker is not None
    assert (out / "samples" / "step0000002_tts.wav").exists() and (out / "samples" / "step0000002_tts_s1.wav").exists()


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


class _FakeHub:
    def __init__(self):
        self.uploads = []

    def upload_folder(self, repo_id, folder_path, allow_patterns, commit_message):
        from pathlib import Path
        root = Path(folder_path)
        files = sorted(p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()   # "/" on Windows too
                       and any(p.match(pat) or p.relative_to(root).as_posix() == pat for pat in allow_patterns))
        self.uploads.append({"repo": repo_id, "message": commit_message, "files": files,
                             "card": (root / "README.md").read_text()})


def test_every_checkpoint_is_a_version_with_its_own_samples(tmp_path, monkeypatch):
    root = _store(tmp_path)
    out = tmp_path / "run"
    fake = _FakeHub()
    real_init = ht.HubPublisher.__init__
    monkeypatch.setattr(ht.HubPublisher, "__init__",
                        lambda self, *a, **k: real_init(self, *a, **{**k, "api": fake}))
    tc = ht.TrainConfig(data=str(root), out=str(out), preset="mini", device="cpu", steps=4, batch_size=2,
                        segment=4096, log_every=1, save_every=2, sample_every=1000, bin_start=1, disc_start=100,
                        warmup=2, val_batches=1, threads=1, hub_repo="me/hv")
    ht.train(tc)
    versions = json.loads((out / "versions.json").read_text())
    assert [v["step"] for v in versions] == [2, 4]
    for v in versions:                                   # samples exist for every version, not only sample_every
        assert (out / "samples" / v["tts"]).exists() and (out / "samples" / v["vocoder"]).exists()
        assert "val_a_mel" in v and "a_mel" in v
    last = fake.uploads[-1]
    assert last["repo"] == "me/hv" and "step 4" in last["message"]
    assert {"ckpt.pt", "README.md", "versions.json", "metrics.jsonl", "samples/step0000004_tts.wav"} <= set(last["files"])
    card = last["card"]
    assert card.index("| 4 |") < card.index("| 2 |")            # newest first
    assert card.count("<audio controls") == 4
    assert "https://huggingface.co/me/hv/resolve/main/samples/step0000002_vocoder.wav" in card


def test_a_version_recorded_during_an_upload_goes_up_on_wait(tmp_path):
    import threading
    gate = threading.Event()

    class Slow(_FakeHub):
        def upload_folder(self, **kw):
            gate.wait(5)
            super().upload_folder(**kw)

    (tmp_path / "samples").mkdir()
    slow = Slow()
    pub = ht.HubPublisher("me/hv", tmp_path, "mini", 563785, 10, api=slow)
    pub.publish(1, {"a_mel": 1.0})
    pub.publish(2, {"a_mel": 0.9})                      # first upload still running
    gate.set()
    pub.wait()
    assert [u["message"] for u in slow.uploads] == ["hyperVox-mini step 1", "hyperVox-mini step 2"]
    assert "| 2 |" in slow.uploads[-1]["card"] and "| 1 |" in slow.uploads[-1]["card"]


def test_genshin_lines_are_cleaned_and_merged_into_one_voice(tmp_path, monkeypatch):
    import io as _io
    import zipfile

    assert ht._clean_line("<color=#37FFFF>Hello there,</color> traveler.") is None   # '#' inside markup
    assert ht._clean_line("<i>Hello there,</i> traveler.") == "Hello there, traveler."
    assert ht._clean_line("{NICKNAME}, look!") is None
    assert ht._clean_line("...") is None and ht._clean_line("Hah!") is None

    def wav(seconds):
        buf = _io.BytesIO()
        with wave.open(buf, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(48000)
            w.writeframes((np.ones(int(48000 * seconds)) * 1000).astype("<i2").tobytes())
        return buf.getvalue()

    def archive(path, lines):
        with zipfile.ZipFile(path, "w") as z:
            for i, (text, secs) in enumerate(lines):
                z.writestr(f"{i:04x}.json", json.dumps({"transcription": text, "language": "English(US)"}))
                z.writestr(f"{i:04x}.wav", wav(secs))

    archive(tmp_path / "a.zip", [("Let us go to Mondstadt.", 1.2), ("Hm.", 1.0), ("Too short a line.", 0.3)])
    archive(tmp_path / "b.zip", [("The Shogun is eternal.", 1.5)])
    import huggingface_hub
    monkeypatch.setattr(huggingface_hub, "hf_hub_download",
                        lambda repo, name, **kw: str(tmp_path / name.rsplit("/", 1)[-1]))
    clips = list(ht.genshin_clips(archives=("x/a.zip", "x/b.zip")))
    assert [c[1] for c in clips] == ["Let us go to Mondstadt.", "The Shogun is eternal."]
    assert {c[4] for c in clips} == {"genshin-en-female"} and clips[0][3] == 48000
    root = ht.write_store(tmp_path / "d", clips, val=0)
    meta = json.loads((root / "meta.json").read_text())
    assert meta["speakers"] == ["genshin-en-female"] and meta["sample_rate"] == 22050
    assert ht.ClipStore(root).rows[0]["length"] == round(1.2 * 22050)


def test_the_card_credits_genshin_when_it_is_in_the_data(tmp_path):
    (tmp_path / "samples").mkdir()
    pub = ht.HubPublisher("me/hv", tmp_path, "mini", 1, 10, api=_FakeHub(),
                          speakers=["ljspeech", "tiny-voca-F2", "genshin-en-female"])
    pub.publish(1, {})
    pub.wait()
    card = (tmp_path / "README.md").read_text()
    assert "## Credits" in card and "COGNOSPHERE" in card and "Anne Yatco" in card and "all rights reserved" in card
    plain = ht.HubPublisher("me/hv", tmp_path, "mini", 1, 10, api=_FakeHub(), speakers=["ljspeech"]).card()
    assert "## Credits" not in plain


def test_resume_takes_the_rng_state_back_to_the_cpu(tmp_path, monkeypatch):
    """On a GPU, torch.load(map_location=cuda) puts the saved CPU RNG state on the GPU; resume must not choke."""
    root = _store(tmp_path)
    out = tmp_path / "run"
    tc = ht.TrainConfig(data=str(root), out=str(out), preset="mini", device="cpu", steps=1, batch_size=2,
                        segment=4096, log_every=1, save_every=1, sample_every=100, warmup=1, val_batches=1,
                        threads=1)
    ht.train(tc)
    real_load = torch.load

    def load_moving_tensors(*a, **k):          # stand-in for a device map: every tensor comes back as a copy
        state = real_load(*a, **k)
        state["rng_torch"] = state["rng_torch"].to(torch.int64)
        return state

    monkeypatch.setattr(torch, "load", load_moving_tensors)
    ht.train(ht.TrainConfig(**{**vars(tc), "steps": 2}))
    assert real_load(out / "ckpt.pt", weights_only=False)["step"] == 2


def test_disc_every_runs_the_gan_on_every_kth_step_only(tmp_path):
    root = _store(tmp_path)
    out = tmp_path / "run"
    ht.train(ht.TrainConfig(data=str(root), out=str(out), preset="mini", device="cpu", steps=5, batch_size=2,
                            segment=4096, log_every=1, save_every=100, sample_every=100, warmup=1, val_batches=1,
                            threads=1, disc_start=1, disc_every=2))
    lines = [json.loads(x) for x in (out / "metrics.jsonl").read_text().splitlines()]
    # the step counter is 0-based inside train_step: logged step n ran with step n - 1
    assert [("d_loss" in x, "v_adv" in x) for x in lines] == [(False, False), (True, True), (False, False),
                                                             (True, True), (False, False)]
    assert all("v_mel" in x and "v_stft" in x for x in lines)        # the reconstruction losses run every step


def test_a_finished_multi_voice_run_merges_its_voices(tmp_path, monkeypatch):
    rng = np.random.default_rng(2)
    clips = [(f"c{i}", f"clip {i}.", (rng.standard_normal(9000) * 3000).astype(np.int16), 22050,
              ("ljspeech", "tiny-voca-F2", "genshin-en-female")[i % 3]) for i in range(9)]
    root = ht.write_store(tmp_path / "d", clips, val=1)
    out = tmp_path / "run"
    fake = _FakeHub()
    real_init = ht.HubPublisher.__init__
    monkeypatch.setattr(ht.HubPublisher, "__init__", lambda self, *a, **k: real_init(self, *a, **{**k, "api": fake}))
    tc = ht.TrainConfig(data=str(root), out=str(out), preset="mini", device="cpu", steps=2, batch_size=2,
                        segment=4096, log_every=1, save_every=1, sample_every=100, warmup=1, val_batches=1,
                        threads=1, hub_repo="me/hv", merge_weights="1,1,2")
    ht.train(tc)
    merged = hv.HyperVoxModel.from_pretrained(out / "model-merged")
    assert merged.cfg.n_speakers == 1 and merged.speaker is None
    assert merged.num_params() == hv.preset("mini").approx_params()       # back to the preset's size
    assert (out / "samples" / "merged_tts.wav").exists()
    assert "genshin-en-female 2" in (out / "model-merged" / "MERGED.txt").read_text()
    last = fake.uploads[-1]
    assert "model-merged/model.safetensors" in last["files"] and "## Merged voice" in last["card"]
    # the CLI merges a saved model the same way
    assert ht.main(["merge", "--model", str(out / "model"), "--out", str(tmp_path / "m2")]) == 0
    assert hv.HyperVoxModel.from_pretrained(tmp_path / "m2").speaker is None


def test_an_interrupted_run_does_not_merge(tmp_path):
    rng = np.random.default_rng(3)
    clips = [(f"c{i}", f"clip {i}.", (rng.standard_normal(9000) * 3000).astype(np.int16), 22050,
              ("a", "b")[i % 2]) for i in range(6)]
    root = ht.write_store(tmp_path / "d", clips, val=1)
    out = tmp_path / "run"
    trainer = ht._Trainer(ht.TrainConfig(data=str(root), out=str(out), preset="mini", device="cpu", steps=50,
                                         batch_size=2, segment=4096, log_every=1, save_every=100,
                                         sample_every=100, warmup=1, val_batches=1, threads=1))
    real = trainer.train_step
    calls = {"n": 0}

    def stop_after_two(b):
        calls["n"] += 1
        if calls["n"] == 2:
            import signal as _signal
            _signal.raise_signal(_signal.SIGINT)
        return real(b)

    trainer.train_step = stop_after_two
    trainer.run()
    assert trainer.step == 2 and not (out / "model-merged").exists()


def _voice_clips(prefix, speaker, n=6, f0=220.0, seconds=0.5, rate=22050):
    t = np.arange(int(rate * seconds)) / rate
    tone = (0.3 * np.sin(2 * np.pi * f0 * t) + 0.15 * np.sin(4 * np.pi * f0 * t)) * 32767
    return [(f"{prefix}{i}", f"{prefix} clip {i}.", tone.astype(np.int16), rate, speaker) for i in range(n)]


def test_a_phase_continues_a_finished_merged_run(tmp_path, monkeypatch):
    base = ht.write_store(tmp_path / "base", _voice_clips("a", "ljspeech") + _voice_clips("b", "genshin-en-female"),
                          val=1)
    fake = _FakeHub()
    real_init = ht.HubPublisher.__init__
    monkeypatch.setattr(ht.HubPublisher, "__init__", lambda self, *a, **k: real_init(self, *a, **{**k, "api": fake}))
    common = dict(preset="mini", device="cpu", batch_size=2, segment=4096, log_every=1, sample_every=100,
                  warmup=1, val_batches=1, threads=1, hub_repo="me/hv")
    ht.train(ht.TrainConfig(data=str(base), out=str(tmp_path / "run1"), steps=2, save_every=2, **common))
    assert (tmp_path / "run1" / "model-merged").exists()

    phase = ht.write_store(tmp_path / "phase", _voice_clips("c", "librivox-characters-female"), val=1)
    ht.train(ht.TrainConfig(data=str(phase), out=str(tmp_path / "run2"), steps=2, save_every=1,
                            init_from=str(tmp_path / "run1"), **common))
    versions = json.loads((tmp_path / "run2" / "versions.json").read_text())
    assert [v["step"] for v in versions] == [2, 3, 4]                     # history carried on, numbering continues
    assert (tmp_path / "run2" / "samples" / "step0000004_tts.wav").exists()
    state = torch.load(tmp_path / "run2" / "ckpt.pt", weights_only=True)
    assert state["step"] == 2 and state["step_offset"] == 2
    assert state["sources"] == ["ljspeech", "genshin-en-female", "librivox-characters-female"]
    card = fake.uploads[-1]["card"]
    assert "COGNOSPHERE" in card and "LibriVox volunteers" in card and "librivox-character-voices" in card
    assert "step **4**" in card and "of 4" in card
    # it really started from the merged weights, not from scratch
    merged = hv.HyperVoxModel.from_pretrained(tmp_path / "run1" / "model-merged")
    fresh = hv.HyperVoxModel(hv.preset("mini"))
    phase_model = hv.HyperVoxModel.from_pretrained(tmp_path / "run2" / "model")
    w = "encoder.embed.weight"
    assert (phase_model.state_dict()[w] - merged.state_dict()[w]).abs().mean() < \
        (phase_model.state_dict()[w] - fresh.state_dict()[w]).abs().mean()
    # resuming the phase keeps its numbering
    ht.train(ht.TrainConfig(data=str(phase), out=str(tmp_path / "run2"), steps=3, save_every=1,
                            init_from=str(tmp_path / "run1"), **common))
    assert [v["step"] for v in json.loads((tmp_path / "run2" / "versions.json").read_text())][-1] == 5


def test_a_phase_refuses_a_run_with_several_unmerged_voices(tmp_path):
    base = ht.write_store(tmp_path / "base", _voice_clips("a", "x") + _voice_clips("b", "y"), val=1)
    common = dict(preset="mini", device="cpu", batch_size=2, segment=4096, log_every=1, sample_every=100,
                  warmup=1, val_batches=1, threads=1)
    trainer = ht._Trainer(ht.TrainConfig(data=str(base), out=str(tmp_path / "run1"), steps=5, **common))
    trainer.save()                                   # a 2-voice run that has not finished, so has no model-merged/
    phase = ht.write_store(tmp_path / "phase", _voice_clips("c", "z"), val=1)
    with pytest.raises(SystemExit, match="n_speakers"):
        ht._Trainer(ht.TrainConfig(data=str(phase), out=str(tmp_path / "run2"), steps=2,
                                   init_from=str(tmp_path / "run1"), **common))


def test_librivox_keeps_female_clips_up_to_30_seconds(tmp_path, monkeypatch):
    import huggingface_hub
    rows = [
        {"file_name": "data/a.wav", "id": "a", "gender": "female", "transcript": "Good morning, sir.", "duration_s": 1.0},
        {"file_name": "data/b.wav", "id": "b", "gender": "male", "transcript": "Hello.", "duration_s": 1.0},
        {"file_name": "data/c.wav", "id": "c", "gender": "female", "transcript": "Far too long.", "duration_s": 31.0},
    ]
    (tmp_path / "data").mkdir()
    (tmp_path / "metadata.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    for r in rows:
        with wave.open(str(tmp_path / r["file_name"]), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(24000)
            w.writeframes(np.zeros(24000, "<i2").tobytes())
    seen = {}
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", lambda repo, name, **kw: str(tmp_path / name))

    def snap(repo, **kw):
        seen["patterns"] = kw["allow_patterns"]
        return str(tmp_path)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", snap)
    clips = list(ht.librivox_clips())
    assert [c[1] for c in clips] == ["Good morning, sir."] and clips[0][4] == "librivox-characters-female"
    assert seen["patterns"] == ["data/a.wav"]                       # only the female clip is downloaded


def test_anispeech_keeps_voices_by_pitch(tmp_path, monkeypatch):
    pa = pytest.importorskip("pyarrow")
    import io as _io

    import huggingface_hub
    import pyarrow.parquet as pq

    def wav_bytes(f0):
        t = np.arange(16000) / 16000
        pcm = ((0.3 * np.sin(2 * np.pi * f0 * t) + 0.15 * np.sin(4 * np.pi * f0 * t)) * 32767).astype("<i2")
        buf = _io.BytesIO()
        with wave.open(buf, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(16000)
            w.writeframes(pcm.tobytes())
        return buf.getvalue()

    rows = ([{"audio": {"bytes": wav_bytes(260), "path": None}, "caption": f"high {i}.", "voice": "7"} for i in range(5)]
            + [{"audio": {"bytes": wav_bytes(120), "path": None}, "caption": f"low {i}.", "voice": "3"} for i in range(5)]
            + [{"audio": {"bytes": wav_bytes(250), "path": None}, "caption": "few.", "voice": "9"}])
    (tmp_path / "data").mkdir()
    pq.write_table(pa.Table.from_pylist(rows), tmp_path / "data" / "ENGLISH-00000-of-00038.parquet")
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", lambda repo, name, **kw: str(tmp_path / name))
    clips = list(ht.anispeech_clips(shards=1))
    assert [c[1] for c in clips] == [f"high {i}." for i in range(5)]    # low voice and the 1-clip voice dropped
    assert {c[4] for c in clips} == {"anispeech-female"}


def test_a_new_learning_rate_takes_effect_on_resume(tmp_path):
    root = _store(tmp_path)
    out = tmp_path / "run"
    common = dict(data=str(root), out=str(out), preset="mini", device="cpu", batch_size=2, segment=4096,
                  log_every=1, save_every=100, sample_every=100, warmup=1, val_batches=1, threads=1)
    ht.train(ht.TrainConfig(steps=2, lr=1e-3, voc_lr=5e-4, **common))
    trainer = ht._Trainer(ht.TrainConfig(steps=10, lr=3e-4, voc_lr=1.5e-4, **common))
    assert trainer.step == 2
    assert trainer.scheds[0].base_lrs == [3e-4] and trainer.scheds[1].base_lrs == [1.5e-4]
    factor = trainer.scheds[0].lr_lambdas[0](trainer.scheds[0].last_epoch)
    assert abs(trainer.opt_a.param_groups[0]["lr"] - 3e-4 * factor) < 1e-12
    trainer.run()                                                   # and training goes on with it
    lr_logged = [json.loads(x)["lr"] for x in (out / "metrics.jsonl").read_text().splitlines()][-1]
    assert lr_logged <= 3e-4 + 1e-12
    same = ht._Trainer(ht.TrainConfig(steps=10, lr=3e-4, voc_lr=1.5e-4, **common))   # unchanged: left alone
    assert same.scheds[0].base_lrs == [3e-4]


def test_swap_vocoder_cli(tmp_path):
    mini = hv.HyperVoxModel(hv.preset("mini"))
    big = hv.HyperVoxModel(hv.preset("1m"))
    mini.save_pretrained(tmp_path / "mini")
    big.save_pretrained(tmp_path / "big")
    assert ht.main(["swap-vocoder", "--model", str(tmp_path / "mini"), "--vocoder-from", str(tmp_path / "big"),
                    "--out", str(tmp_path / "both")]) == 0
    both = hv.HyperVoxModel.from_pretrained(tmp_path / "both")
    assert both.param_report()["vocoder"] == big.param_report()["vocoder"] == 425162
    assert both.num_params() == mini.num_params() - mini.param_report()["vocoder"] + 425162
