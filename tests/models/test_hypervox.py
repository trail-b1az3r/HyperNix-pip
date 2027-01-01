"""hyperVox: a 1.175M-parameter character-to-waveform TTS model (architecture only)."""
from __future__ import annotations

import itertools

import pytest

torch = pytest.importorskip("torch")

from hypernix.models import hypervox as hv  # noqa: E402

TINY = dict(d_model=32, n_heads=2, ffn_hidden=48, n_enc_layers=1, n_dec_layers=1, dur_hidden=16,
            voc_dim=32, voc_hidden=48, voc_layers=1, align_dim=16, n_fft=256, win_length=256,
            hop_length=64, n_mels=20, sample_rate=8000, f_max=4000.0, dropout=0.0, name="t")


def _batch(cfg, texts=("hello world.", "hi")):
    tok = hv.HyperVoxTokenizer()
    ids = [tok.encode(t) for t in texts]
    lens = torch.tensor([len(i) for i in ids])
    tokens = torch.zeros(len(ids), int(lens.max()), dtype=torch.long)
    for b, i in enumerate(ids):
        tokens[b, : len(i)] = torch.tensor(i)
    mel_fn = hv.MelSpectrogram(cfg)
    wav = torch.randn(len(ids), 64 * 40) * 0.1
    mel = mel_fn(wav)
    mel_lens = torch.tensor([mel.shape[-1], 2 * int(lens[1]) + 3])
    return tokens, lens, mel, mel_lens, wav, mel_fn


def test_the_1m_preset_is_1_175m_parameters():
    cfg = hv.preset("1m")
    n = cfg.approx_params()
    assert abs(n - hv.TARGET_PARAMS) / hv.TARGET_PARAMS < 0.005, n
    with torch.device("meta"):
        model = hv.HyperVoxModel(cfg)
    report = model.param_report()
    assert report["inference_total"] == n
    assert report["training_total"] == n + report["aligner"]   # the aligner is training-only


def test_config_round_trips_and_checks():
    cfg = hv.HyperVoxConfig(**TINY)
    assert cfg.arch == hv.ARCH and cfg.vocab_size == len(hv.HyperVoxTokenizer.SYMBOLS)
    assert hv.HyperVoxConfig.from_dict(cfg.to_dict()) == cfg
    for bad in (dict(d_model=33), dict(n_speakers=0), dict(voc_layers=0), dict(n_fft=128)):
        with pytest.raises(ValueError):
            hv.HyperVoxConfig(**{**TINY, **bad})
    with pytest.raises(ValueError):
        hv.preset("nope")


def test_tokenizer_normalises_and_spells_numbers():
    tok = hv.HyperVoxTokenizer()
    assert tok.normalize("  Café  costs 1,205 — ok ") == "cafe costs one thousand two hundred five, ok"
    assert tok.normalize("2024") == "two thousand twenty four"
    ids = tok.encode("Hello there!")
    assert 0 not in ids and 1 not in ids and tok.decode(ids) == "hello there!"


def _all_paths(tl, ml):
    """Every monotonic alignment: a non-decreasing char index per frame, from 0 to tl-1 in steps of 0/1."""
    for steps in itertools.product((0, 1), repeat=ml - 1):
        if sum(steps) == tl - 1:
            yield [0, *itertools.accumulate(steps)]


@pytest.mark.parametrize("tl,ml", [(1, 4), (3, 3), (3, 7), (4, 9)])
def test_maximum_path_is_the_best_monotonic_path(tl, ml):
    torch.manual_seed(tl * 10 + ml)
    log_p = torch.randn(1, ml, tl)
    path = hv.maximum_path(log_p, torch.tensor([tl]), torch.tensor([ml]))[0]
    assert torch.all(path.sum(1) == 1)                    # one character per frame
    assert torch.all(path.sum(0) >= 1)                    # every character spoken
    chars = path.argmax(1)
    assert torch.all(chars[1:] - chars[:-1] >= 0)
    best = max(sum(float(log_p[0, y, x]) for y, x in enumerate(p)) for p in _all_paths(tl, ml))
    assert float((log_p[0] * path).sum()) == pytest.approx(best)


def test_training_pass_and_losses_backpropagate():
    cfg = hv.HyperVoxConfig(**TINY)
    torch.manual_seed(0)
    model = hv.HyperVoxModel(cfg)
    tokens, lens, mel, mel_lens, _, _ = _batch(cfg)
    prior = torch.zeros(2, mel.shape[-1], tokens.shape[1])
    for b in range(2):
        prior[b, : mel_lens[b], : lens[b]] = hv.beta_binomial_prior(int(lens[b]), int(mel_lens[b]))
    out = model(tokens, lens, mel, mel_lens, prior=prior)
    for b in range(2):                                    # durations tile the real frames exactly
        dur = out["durations"][b, : lens[b]]
        assert int(dur.sum()) == int(mel_lens[b]) and int(dur.min()) >= 1
        assert float(out["durations"][b, lens[b]:].sum()) == 0
    losses = hv.acoustic_losses(out, mel, lens, mel_lens, bin_weight=1.0)
    assert all(torch.isfinite(v) for v in losses.values())
    losses["loss"].backward()
    for part in ("encoder", "duration", "decoder", "aligner"):
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in getattr(model, part).parameters()), part


def test_vocoder_and_discriminator_losses():
    cfg = hv.HyperVoxConfig(**TINY)
    model = hv.HyperVoxModel(cfg)
    _, _, mel, _, wav, mel_fn = _batch(cfg)
    fake = model.vocoder(mel)
    assert fake.shape == (2, (mel.shape[-1] - 1) * cfg.hop_length)
    disc = hv.Discriminator(resolutions=(128, 256), channels=4)
    gen = hv.vocoder_losses(fake, wav, mel_fn, disc)
    assert {"mel", "stft", "adv", "fm", "loss"} <= set(gen)
    gen["loss"].backward()
    assert any(p.grad is not None for p in model.vocoder.parameters())
    d = hv.discriminator_loss(disc, fake, wav)
    d.backward()
    assert torch.isfinite(d)


def test_synthesis_and_checkpoint_round_trip(tmp_path):
    cfg = hv.HyperVoxConfig(**TINY, n_speakers=3)
    torch.manual_seed(1)
    model = hv.HyperVoxModel(cfg).eval()
    tokens, lens, *_ = _batch(cfg)
    wav, mel = model.synthesize(tokens, lens, speakers=torch.tensor([0, 2]))
    assert wav.dim() == 2 and wav.shape[0] == 2 and mel.shape[1] == cfg.n_mels and torch.isfinite(wav).all()
    again = hv.HyperVoxModel.from_pretrained(model.save_pretrained(tmp_path / "ckpt")).eval()
    assert again.cfg == cfg
    assert torch.allclose(again.synthesize(tokens, lens, speakers=torch.tensor([0, 2]))[0], wav)


def test_every_preset_is_on_its_parameter_target():
    for name, target in hv.PRESET_TARGETS.items():
        cfg = hv.preset(name)
        assert cfg.variance, name                                   # both presets have pitch and energy
        n = cfg.approx_params()
        assert abs(n - target) / target < 0.005, (name, n)


def test_configs_saved_before_pitch_and_energy_load_unchanged():
    old = {k: v for k, v in hv.HyperVoxConfig(**TINY).to_dict().items()
           if k not in ("variance", "var_hidden", "var_kernel", "f0_min", "f0_max")}
    cfg = hv.HyperVoxConfig.from_dict(old)
    assert cfg.variance is False and hv.HyperVoxModel(cfg).variance is None


@pytest.mark.parametrize("parts,f0", [((1.0,), 220.0), ((1.0, 0.8, 0.6), 200.0), ((0.3, 1.0, 0.7), 180.0),
                                      ((1.0, 0.5), 310.0)])
def test_pitch_track_finds_the_fundamental(parts, f0):
    import math
    cfg = hv.HyperVoxConfig()
    t = torch.arange(22050) / 22050
    wav = sum(a * torch.sin(2 * math.pi * f0 * (k + 1) * t) for k, a in enumerate(parts))
    track = hv.pitch_track(wav[None], cfg)[0]
    assert track.shape[0] == hv.MelSpectrogram(cfg)(wav[None]).shape[-1]
    mid = track[5:-5]
    assert (mid > 0).all() and abs(float(mid.median()) - f0) / f0 < 0.02     # no octave errors


def test_pitch_track_calls_noise_and_silence_unvoiced():
    cfg = hv.HyperVoxConfig()
    torch.manual_seed(0)
    assert float((hv.pitch_track(torch.randn(1, 22050) * 0.3, cfg) > 0).float().mean()) < 0.05
    assert float(hv.pitch_track(torch.zeros(1, 22050), cfg).abs().sum()) == 0.0


def test_pitch_and_energy_are_learned_and_steer_synthesis():
    import math
    cfg = hv.HyperVoxConfig(**{**TINY, "variance": True, "var_hidden": 16, "sample_rate": 8000,
                                "f0_min": 65.0, "f0_max": 600.0})
    torch.manual_seed(0)
    model = hv.HyperVoxModel(cfg)
    assert isinstance(model.variance, hv.VarianceAdaptor) and model.param_report()["variance"] > 0
    tokens, lens, mel, mel_lens, wav, _ = _batch(cfg)
    t = torch.arange(wav.shape[-1]) / cfg.sample_rate
    wav = torch.sin(2 * math.pi * 200 * t).expand(2, -1).clone()
    mel = hv.MelSpectrogram(cfg)(wav)
    mel_lens = torch.tensor([mel.shape[-1], mel.shape[-1] - 5])
    with pytest.raises(ValueError):
        model(tokens, lens, mel, mel_lens)                          # f0 is required with variance on
    f0 = hv.pitch_track(wav, cfg)
    out = model(tokens, lens, mel, mel_lens, f0=f0)
    tgt = out["pitch_tgt"][0, : lens[0]]
    expected = (math.log(200) - hv._LF0_MEAN) / hv._LF0_STD
    voiced = tgt != 0                       # characters aligned only to the padded edge frames read unvoiced
    assert int(voiced.sum()) >= len(tgt) // 2
    assert torch.allclose(tgt[voiced], torch.full_like(tgt[voiced], expected), atol=0.1)   # voiced ones at 200 Hz
    assert float(out["pitch_tgt"][1, lens[1]:].abs().sum()) == 0            # padding stays empty
    losses = hv.acoustic_losses(out, mel, lens, mel_lens)
    assert {"pitch", "energy"} <= set(losses)
    losses["loss"].backward()
    assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in model.variance.parameters())
    model.eval()
    a, _ = model.synthesize(tokens, lens)
    b, _ = model.synthesize(tokens, lens, pitch_shift=4.0)
    c, _ = model.synthesize(tokens, lens, pitch_range=0.0)
    assert a.shape == b.shape and not torch.allclose(a, b) and not torch.allclose(a, c)


def test_merge_voices_blends_the_speakers_exactly():
    cfg = hv.HyperVoxConfig(**{**TINY, "n_speakers": 3})
    torch.manual_seed(3)
    model = hv.HyperVoxModel(cfg).eval()
    with torch.no_grad():
        model.speaker.weight.normal_(0, 0.5)
    tokens, lens, *_ = _batch(cfg)
    for weights in (None, [1.0, 0.0, 3.0]):
        merged = hv.merge_voices(model, weights)
        assert merged.cfg.n_speakers == 1 and merged.speaker is None
        assert merged.num_params() == model.num_params() - 3 * cfg.d_model
        w = torch.tensor(weights or [1.0, 1.0, 1.0])
        reference = hv.HyperVoxModel(cfg).eval()
        reference.load_state_dict(model.state_dict())
        with torch.no_grad():
            reference.speaker.weight[:] = (w / w.sum()) @ model.speaker.weight
        expect, _ = reference.synthesize(tokens, lens, speakers=torch.zeros(2, dtype=torch.long))
        got, _ = merged.synthesize(tokens, lens)
        assert torch.allclose(got, expect, atol=1e-5)
    with pytest.raises(ValueError):
        hv.merge_voices(model, [1.0, 1.0])
    with pytest.raises(ValueError):
        hv.merge_voices(hv.merge_voices(model))                      # one voice already


def test_swap_vocoder_gives_a_model_another_models_vocoder():
    torch.manual_seed(5)
    small = hv.HyperVoxModel(hv.HyperVoxConfig(**TINY)).eval()
    big = hv.HyperVoxModel(hv.HyperVoxConfig(**{**TINY, "voc_dim": 48, "voc_hidden": 64, "voc_layers": 2})).eval()
    both = hv.swap_vocoder(small, big).eval()
    assert both.cfg.voc_dim == 48 and both.cfg.d_model == small.cfg.d_model
    assert both.param_report()["vocoder"] == big.param_report()["vocoder"]
    assert both.param_report()["encoder"] == small.param_report()["encoder"]
    tokens, lens, *_ = _batch(small.cfg)
    _, mel = small.synthesize(tokens, lens)                    # the text side is unchanged...
    wav, mel2 = both.synthesize(tokens, lens)
    assert torch.allclose(mel, mel2, atol=1e-6)
    assert torch.allclose(wav, big.vocoder(mel2), atol=1e-5)    # ...and the sound comes from the donor vocoder
    other = hv.HyperVoxModel(hv.HyperVoxConfig(**{**TINY, "n_mels": 24}))
    with pytest.raises(ValueError, match="n_mels"):
        hv.swap_vocoder(small, other)


def test_looped_blocks_share_their_weights_and_run_each_loop():
    cfg1 = hv.HyperVoxConfig(**TINY)
    cfg2 = hv.HyperVoxConfig(**{**TINY, "loops": 3})
    one, three = hv.HyperVoxModel(cfg1), hv.HyperVoxModel(cfg2)
    extra = three.num_params() - one.num_params()
    assert extra == 2 * 3 * cfg2.d_model                      # only the loop embeddings of encoder and decoder
    assert one.encoder.loops.embed is None and three.encoder.loops.embed.shape == (3, cfg2.d_model)
    calls = []
    hook = three.decoder.blocks[0].register_forward_hook(lambda *a: calls.append(1))
    tokens, lens, *_ = _batch(cfg2)
    three.eval().synthesize(tokens, lens)
    hook.remove()
    assert len(calls) == 3                                    # the same block ran once per loop
    with pytest.raises(ValueError):
        hv.HyperVoxConfig(**{**TINY, "loops": 0})
    again = hv.HyperVoxConfig.from_dict({k: v for k, v in cfg1.to_dict().items() if k != "loops"})
    assert again.loops == 1                                   # configs saved before load unchanged


def test_synthesis_makes_audio_even_when_every_duration_is_zero():
    model = hv.HyperVoxModel(hv.HyperVoxConfig(**TINY)).eval()
    with torch.no_grad():
        model.duration.proj.weight.zero_()
        model.duration.proj.bias.fill_(-5.0)                 # exp(-5) - 1 rounds to 0 frames everywhere
    tokens, lens, *_ = _batch(model.cfg)
    wav, mel = model.synthesize(tokens, lens)
    assert mel.shape[-1] == 2 and wav.shape[-1] == model.cfg.hop_length
