"""`hnx brew train` on V4.2.5 and V5 uses their recipe (3e-3 warmup-stable-decay at full context);
every other architecture keeps 3e-4, warmup and cosine at up to 512 tokens.

hyperNix.4.0.1-nano-core, 3.5M parameters, trained at a peak of 2e-4 and ended underfit."""
from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from hypernix.models import hnx0xv4_2_5 as v425  # noqa: E402
from hypernix.training import brewer  # noqa: E402


def test_v425_gets_its_recipe_and_v2_gets_none():
    rec = brewer._recipe(v425.preset("mini-3m"))
    assert rec is not None and rec["learning_rate"] == 3e-3 and rec["seq_len"] == 512
    assert brewer._recipe(brewer.hypernix0x_v2_cpu_nano()) is None


def test_wsd_warms_up_stays_flat_then_decays_to_zero():
    f = brewer._wsd_lambda(1000, {"learning_rate": 3e-3, "warmup_fraction": 0.01, "decay_fraction": 0.2})
    assert f(0) == 0 and f(5) == pytest.approx(0.5) and f(10) == 1.0
    assert f(500) == 1.0 and f(800) == 1.0
    assert 0 < f(900) < 1 and f(1000) == pytest.approx(0.0)
    assert all(f(s) >= f(s + 1) for s in range(10, 1000))


def test_brew_train_on_v425_uses_the_recipe_rate(tmp_path, capsys):
    data = tmp_path / "data.txt"
    data.write_text("the tide comes in and the tide goes out. " * 400)
    cfg = v425.HyperNix0xV425Config(vocab_size=97, d_model=32, n_layers=4, n_heads=2, attn_heads=2, n_kv_heads=1,
                                    max_seq_len=64, window=16, chunk_size=8, ngram_heads=2, ngram_table=101,
                                    tide_chunk=8, n_slots=4, kv_bits=0, anchor_tokens=4, mva_topics=2,
                                    decay_group_size=8, mtp_weight=0.0, fused_kernels=False, name="t")
    torch.manual_seed(0)
    model = v425.HyperNix0xV425Model(cfg)
    brewer.train_model(model, cfg, data, steps=2, batch_size=2, device="cpu")
    out = capsys.readouterr().out
    assert "seq_len=64" in out and "lr=3.0e-03" in out and "V4.2.5 recipe" in out
