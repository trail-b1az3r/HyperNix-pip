"""hypernix.training.simmer: slower, on less GPU, and no out-of-memory error.

Out-of-memory is simulated: a loss function that raises the error PyTorch
raises when given more rows than "fit". What is checked is what matters on a
real card: the step is re-run split, the gradient is the batch's own, the
split is kept, and a step that cannot fit says why.
"""
from __future__ import annotations

import time

import pytest
import torch

from hypernix.training import simmer
from hypernix.training.simmer import Simmer, SimmerConfig, SimmerOOM


def _model():
    torch.manual_seed(0)
    return torch.nn.Sequential(torch.nn.Linear(6, 16), torch.nn.Tanh(), torch.nn.Linear(16, 3))


def _data(n=12):
    g = torch.Generator().manual_seed(1)
    return torch.randn(n, 6, generator=g), torch.randint(0, 3, (n,), generator=g)


def _loss(model, fits=None):
    def fn(x, y):
        if fits is not None and x.shape[0] > fits:
            raise torch.cuda.OutOfMemoryError("CUDA out of memory. Tried to allocate 2.00 GiB")
        return torch.nn.functional.cross_entropy(model(x), y)
    return fn


def _grads(model):
    return [p.grad.clone() for p in model.parameters()]


class TestParsing:
    @pytest.mark.parametrize("text, want", [("50%", 0.5), ("0.25", 0.25), ("75", 0.75),
                                            (0.6, 0.6), ("100%", None), (None, None), ("", None)])
    def test_gpu_use(self, text, want):
        assert simmer.parse_gpu_use(text) == want

    @pytest.mark.parametrize("text", ["0", "150%", "2%", "-1"])
    def test_gpu_use_refuses_nonsense(self, text):
        with pytest.raises(ValueError):
            simmer.parse_gpu_use(text)

    def test_vram_sizes_and_shares(self):
        gib = 1024**3
        assert simmer.parse_vram_limit("6GiB", 8 * gib) == 6 * gib
        assert simmer.parse_vram_limit("6144MiB", None) == 6 * gib
        assert simmer.parse_vram_limit("6G", None) == 6 * gib
        assert simmer.parse_vram_limit("50%", 8 * gib) == 4 * gib
        assert simmer.parse_vram_limit(0.25, 8 * gib) == 2 * gib
        assert simmer.parse_vram_limit(None, 8 * gib) is None
        with pytest.raises(ValueError):
            simmer.parse_vram_limit("50%", None)
        with pytest.raises(ValueError):
            simmer.parse_vram_limit("6 bananas", gib)

    def test_what_counts_as_out_of_memory(self):
        assert simmer.is_oom(torch.cuda.OutOfMemoryError("x"))
        assert simmer.is_oom(RuntimeError("DefaultCPUAllocator: can't allocate memory"))
        assert simmer.is_oom(MemoryError())
        assert not simmer.is_oom(RuntimeError("shape mismatch"))


class TestSplitting:
    def test_no_split_is_the_plain_step(self):
        x, y = _data()
        a, b = _model(), _model()
        pot = Simmer(SimmerConfig(vram_limit=1 << 30), "cpu")
        got = pot.step((x, y), _loss(a), lambda: a.zero_grad(set_to_none=True))
        ref = _loss(b)(x, y)
        ref.backward()
        assert got == pytest.approx(float(ref.detach()), rel=1e-6)
        for g1, g2 in zip(_grads(a), _grads(b), strict=True):
            torch.testing.assert_close(g1, g2)

    def test_an_oom_is_rerun_split_with_the_same_gradient(self):
        x, y = _data(12)
        a, b = _model(), _model()
        pot = Simmer(SimmerConfig(vram_limit=1 << 30), "cpu")
        got = pot.step((x, y), _loss(a, fits=3), lambda: a.zero_grad(set_to_none=True))
        ref = _loss(b)(x, y)
        ref.backward()
        assert pot.splits == 4 and pot.stats.ooms == 2
        assert got == pytest.approx(float(ref.detach()), rel=1e-5)
        for g1, g2 in zip(_grads(a), _grads(b), strict=True):
            torch.testing.assert_close(g1, g2, rtol=1e-5, atol=1e-6)

    def test_uneven_pieces_are_weighted_by_rows(self):
        x, y = _data(10)               # 10 rows in 4 pieces: 2/3/2/3
        a, b = _model(), _model()
        pot = Simmer(SimmerConfig(vram_limit=1 << 30, start_splits=4), "cpu")
        pot.step((x, y), _loss(a), lambda: a.zero_grad(set_to_none=True))
        _loss(b)(x, y).backward()
        for g1, g2 in zip(_grads(a), _grads(b), strict=True):
            torch.testing.assert_close(g1, g2, rtol=1e-5, atol=1e-6)

    def test_the_split_that_worked_is_kept(self):
        x, y = _data(8)
        m = _model()
        pot = Simmer(SimmerConfig(vram_limit=1 << 30), "cpu")
        calls = []

        def counted(xx, yy):
            calls.append(xx.shape[0])
            return _loss(m, fits=2)(xx, yy)

        pot.step((x, y), counted, lambda: m.zero_grad(set_to_none=True))
        pot.pace()
        calls.clear()
        pot.step((x, y), counted, lambda: m.zero_grad(set_to_none=True))
        assert calls == [2, 2, 2, 2]

    def test_one_row_that_does_not_fit_says_what_to_do(self):
        x, y = _data(4)
        m = _model()
        pot = Simmer(SimmerConfig(vram_limit=1 << 30), "cpu")
        with pytest.raises(SimmerOOM, match="checkpointing"):
            pot.step((x, y), _loss(m, fits=0), lambda: m.zero_grad(set_to_none=True))

    def test_other_errors_are_not_swallowed(self):
        x, y = _data(4)
        pot = Simmer(SimmerConfig(vram_limit=1 << 30), "cpu")

        def broken(xx, yy):
            raise ValueError("a bug")

        with pytest.raises(ValueError, match="a bug"):
            pot.step((x, y), broken, lambda: None)
        assert pot.stats.ooms == 0


class TestPacing:
    def test_half_use_waits_as_long_as_it_works(self, monkeypatch):
        slept = []
        monkeypatch.setattr(simmer.time, "sleep", slept.append)
        pot = Simmer(SimmerConfig(gpu_use=0.5), "cpu")
        start = time.perf_counter() - 0.2          # a step that took 0.2 s
        waited = pot.pace(started=start)
        assert waited == pytest.approx(0.2, rel=0.2)
        assert slept and slept[0] == waited
        assert "GPU busy" in pot.summary()

    def test_full_use_never_waits(self, monkeypatch):
        monkeypatch.setattr(simmer.time, "sleep", lambda s: pytest.fail("slept"))
        pot = Simmer(SimmerConfig(vram_limit=1 << 30), "cpu")
        assert pot.pace(started=time.perf_counter() - 0.1) == 0.0


def test_from_env(monkeypatch):
    monkeypatch.delenv("HNX_GPU_USE", raising=False)
    monkeypatch.delenv("HNX_VRAM_LIMIT", raising=False)
    assert simmer.from_env(device="cpu") is None
    monkeypatch.setenv("HNX_GPU_USE", "40%")
    pot = simmer.from_env(device="cpu")
    assert pot is not None and pot.config.gpu_use == pytest.approx(0.4)
    monkeypatch.setenv("HNX_VRAM_LIMIT", "2GiB")
    assert simmer.from_env(device="cpu").config.vram_limit == 2 * 1024**3


def test_the_flash_trainer_takes_the_dials(tmp_path):
    from hypernix.flashlegacy import model, train

    data = tmp_path / "d.txt"
    data.write_text("hello world. " * 200)
    cfg = model.PRESETS["tiny"]
    from dataclasses import replace
    cfg = replace(cfg, vocab=train.ByteTokenizer.vocab_size)
    out = train.train(cfg, str(data), steps=2, context=32, micro_batch=1, device="cpu",
                      log=lambda *_: None, gpu_use="90%", vram_limit="1GiB")
    assert out["simmer"].startswith("simmer: 2 steps")


def test_hypernix_train_runs_under_simmer(tmp_path, monkeypatch, capsys):
    pytest.importorskip("transformers")
    from hypernix import HyperNixConfig, init_from_scratch
    from hypernix.training.train import train

    cfg = HyperNixConfig(vocab_size=256, hidden_size=8, intermediate_size=16, num_hidden_layers=1,
                         num_attention_heads=2, num_key_value_heads=1, max_position_embeddings=64)
    snap = tmp_path / "snap"
    init_from_scratch(str(snap), cfg, tokenizer_source=None, seed=0)
    data = tmp_path / "d.txt"
    data.write_text("the quick brown fox jumps over the lazy dog. " * 100)
    if not (snap / "tokenizer.json").exists() and not (snap / "tokenizer.model").exists():
        # A small byte-level tokenizer trained here, so nothing is downloaded.
        tokenizers = pytest.importorskip("tokenizers")
        tok = tokenizers.Tokenizer(tokenizers.models.BPE())
        tok.pre_tokenizer = tokenizers.pre_tokenizers.ByteLevel()
        tok.train([str(data)], tokenizers.trainers.BpeTrainer(vocab_size=200, show_progress=False))
        tok.save(str(snap / "tokenizer.json"))
    real = simmer.Simmer._run
    seen = []

    def oom_once(self, tensors, n, splits, loss_fn, zero_grad):
        seen.append(splits)
        if splits == 1:
            raise torch.cuda.OutOfMemoryError("CUDA out of memory")
        return real(self, tensors, n, splits, loss_fn, zero_grad)

    monkeypatch.setattr(simmer.Simmer, "_run", oom_once)
    train(snap, data, tmp_path / "out", steps=3, batch_size=4, context_length=16, device="cpu",
          log_every=1, save_every=0, gpu_use="95%", vram_limit="1GiB")
    out = capsys.readouterr().out
    assert seen[:2] == [1, 2] and "simmer: 3 steps" in out and "1 out-of-memory" in out
