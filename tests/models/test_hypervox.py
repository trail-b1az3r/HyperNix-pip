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
    assert tok.normalize("  Café  costs 1,205 — ok ") == "cafe costs one thousand two hundred five , ok"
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
