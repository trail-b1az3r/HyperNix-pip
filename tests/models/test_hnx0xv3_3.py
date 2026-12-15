"""HyperNix0xV3-3: V3-2 with a compact TurboQuant KV cache."""
from __future__ import annotations

import json

import pytest

torch = pytest.importorskip("torch")

from hypernix.models import brewer_adapter  # noqa: E402
from hypernix.models.hnx0xv3_2 import (  # noqa: E402
    HyperNix0xV32Config,
    HyperNix0xV32Model,
    is_v3_family,
)
from hypernix.models.hnx0xv3_3 import (  # noqa: E402
    PRESETS,
    HyperNix0xV33Config,
    HyperNix0xV33Model,
    is_v33_config,
    preset,
)
from hypernix.models.hnx0xv3_gguf import gguf_arch  # noqa: E402
from hypernix.training import brewer  # noqa: E402

_BASE = dict(vocab_size=97, d_model=64, n_heads=4, n_kv_heads=2, max_seq_len=512, window=12, chunk=4,
             n_slots=4, slot_dim=32, n_prelude=1, n_core=2, n_loops=2, n_coda=1, rope_theta=10_000.0,
             name="t")


def _model(**over) -> HyperNix0xV33Model:
    torch.manual_seed(0)
    return HyperNix0xV33Model(HyperNix0xV33Config(**{**_BASE, **over})).eval()


def _ids(n: int = 50, batch: int = 2) -> torch.Tensor:
    return torch.randint(0, 97, (batch, n), generator=torch.Generator().manual_seed(1))


def test_same_weights_as_v3_2_and_same_full_pass():
    m = _model(kv_bits=0)
    ref = HyperNix0xV32Model(HyperNix0xV32Config(**_BASE)).eval()
    ref.load_state_dict(m.state_dict())             # name for name
    ids = _ids()
    with torch.no_grad():
        assert torch.equal(m(ids), ref(ids))


@pytest.mark.parametrize("extra", [{}, {"loop_exit_threshold": 0.3}, {"skip_threshold": 0.97},
                                   {"tool_threshold": 0.05}, {"max_summaries": 0, "window": 5, "chunk": 3}])
def test_lossless_cache_decodes_exactly(extra):
    m = _model(kv_bits=0, **extra)
    ids = _ids()
    with torch.no_grad():
        full = m(ids)
        c = m.new_cache()
        one_by_one = torch.cat([m(ids[:, i:i + 1], cache=c) for i in range(ids.shape[1])], 1)
        c2 = m.new_cache()
        pieces = torch.cat([m(ids[:, :17], cache=c2), m(ids[:, 17:30], cache=c2), m(ids[:, 30:], cache=c2)], 1)
    assert torch.allclose(one_by_one, full, atol=1e-5)
    assert torch.allclose(pieces, full, atol=1e-5)
    assert c.seen == ids.shape[1]


def test_summary_eviction_is_permanent_and_bounded():
    m = _model(kv_bits=0, max_summaries=2)
    ids = _ids(80)
    with torch.no_grad():
        full = m(ids)
        c = m.new_cache()
        prefill = m(ids, cache=c)
    assert torch.allclose(prefill, full, atol=1e-6)
    group = 2
    for lc in c.layers.values():
        stored = lc.tide.sum_lse
        assert stored is not None and stored.shape[-1] <= 2 * group    # never the 20 chunks seen


def test_quantized_cache_is_close_and_small():
    m = _model(kv_bits=3, kv_recent=2)
    exact = _model(kv_bits=0)
    exact.load_state_dict(m.state_dict())
    ids = _ids(120, batch=1)
    with torch.no_grad():
        full = exact(ids)
        c = m.new_cache()
        steps = torch.cat([m(ids[:, :60], cache=c)] + [m(ids[:, i:i + 1], cache=c) for i in range(60, 120)], 1)
    p, q = full.log_softmax(-1), steps.log_softmax(-1)
    assert (p.exp() * (p - q)).sum(-1).mean() < 0.01
    stats = c.stats()
    assert stats["tokens"] == 120 and stats["compression"] > 2
    # The window and the summaries are what is kept, never all 120 tokens.
    tide = c.layers["prelude.0"].tide
    assert tide.window_len() == 11 and len(tide.k_old) == 9


def test_cache_aware_training_quantizes_and_still_learns():
    m = _model(kv_qat=1.0)
    m.train()
    ids = _ids(24)
    out = m(ids)
    assert all(b.tidepool.fake_quant for b in m._blocks())
    loss = torch.nn.functional.cross_entropy(out[:, :-1].reshape(-1, 97), ids[:, 1:].reshape(-1))
    (loss + m.auxiliary_loss(ids[:, 1:].new_zeros(ids.shape))).backward()
    assert m.prelude[0].block.tidepool.k_proj.weight.grad is not None
    m2 = _model(kv_qat=0.0)
    m2.train()
    m2(ids)
    assert not any(b.tidepool.fake_quant for b in m2._blocks())
    with pytest.raises(ValueError, match="inference"):
        m(ids, cache=m.new_cache())


def test_generate_uses_the_cache():
    m = _model(kv_bits=0)
    ids = _ids(10)
    cached = m.generate(ids, max_new_tokens=12)
    plain = m.generate(ids, max_new_tokens=12, use_cache=False)
    assert torch.equal(cached, plain)
    assert m.last_cache["tokens"] == 10 + 11


def test_config_validation_and_presets():
    with pytest.raises(ValueError):
        HyperNix0xV33Config(**{**_BASE, "kv_bits": 0.5})
    with pytest.raises(ValueError):
        HyperNix0xV33Config(**{**_BASE, "kv_key_quant": "nope"})
    assert set(PRESETS) >= {"cpu-nano", "small", "gtx1080", "xl"}
    small = preset("small")
    assert small.arch == "hypernix0x-v3-3" and is_v33_config(small.to_dict()) and is_v3_family(small)
    e = small.estimates()
    assert e["cache_saving"] > 20 and e["kv_bits"] == 3.0
    assert gguf_arch(small) == "hnx0xv3-3"


def test_brew_new_E_v3_3_roundtrip_and_adapter(tmp_path, capsys):
    brewer.cli_main(["new", "--preset", "cpu-nano", "-E", "v3-3", "--name", "v33", "--save-dir", str(tmp_path)])
    assert "compact KV cache" in capsys.readouterr().out
    data = json.loads((tmp_path / "v33" / "config.json").read_text())
    assert is_v33_config(data)
    assert isinstance(brewer.load_config(tmp_path / "v33" / "config.json"), HyperNix0xV33Config)
    torch.manual_seed(0)
    b = brewer.Brewer(HyperNix0xV33Config(**{**_BASE, "vocab_size": 64}), save_dir=tmp_path / "m")
    b.build()
    folder = b.save()
    adapted, cfg = brewer_adapter.load(folder)
    assert adapted.arch == "hyperNix0x-v3-3" and is_v33_config(cfg.to_dict())


def test_neo_oven_decodes_through_the_cache():
    from hypernix.models.neo_oven import NeoOven

    m = _model(kv_bits=0)
    calls: list[int] = []
    real = m._forward_cached

    def spy(input_ids, cache):
        calls.append(int(input_ids.shape[1]))
        return real(input_ids, cache)

    m._forward_cached = spy  # type: ignore[method-assign]
    oven = NeoOven.__new__(NeoOven)
    oven.model = brewer_adapter.wrap(m)
    step = oven._next_logits()
    ids = _ids(9, batch=1)
    first = step(ids)
    second = step(torch.cat([ids, first.argmax(-1, keepdim=True)], 1))
    assert calls == [9, 1] and second.shape == (1, 97)


# Imported the way callers of ``hnx0xv3_2`` import them.
from hypernix.models.hnx0xv3_2 import HyperNix0xV32Config as _V32Config  # noqa: E402
from hypernix.models.hnx0xv3_2 import HyperNix0xV32Model as _V32Model  # noqa: E402
from hypernix.models.hnx0xv3_2 import HyperNix0xV33Config as _V33Config  # noqa: E402
from hypernix.models.hnx0xv3_2 import config_from_dict, model_for  # noqa: E402


def _base():
    return dict(vocab_size=64, d_model=32, n_layers=4, n_heads=4, n_kv_heads=2,
                max_seq_len=96, window=16, chunk=8, n_slots=4, slot_dim=16,
                n_prelude=1, n_core=2, n_loops=2, n_coda=1, name="tiny")


def test_v33_config_roundtrip_and_cache_validation():
    cfg = _V33Config(**_base(), kv_bits=2.5, kv_key_quant="mse",
                              kv_recent=24, kv_qat=0.1, kv_seed=7)
    assert cfg.arch == "hypernix0x-v3-3"
    assert is_v3_family(cfg)
    restored = config_from_dict(cfg.to_dict())
    assert isinstance(restored, HyperNix0xV33Config)
    assert restored.to_dict() == cfg.to_dict()
    with pytest.raises(ValueError, match="kv_bits"):
        _V33Config(**_base(), kv_bits=9)
    with pytest.raises(ValueError, match="kv_key_quant"):
        _V33Config(**_base(), kv_key_quant="unknown")


def test_v33_uses_v32_weight_layout_and_forward():
    torch.manual_seed(0)
    cfg = _V33Config(**_base())
    model = model_for(cfg).eval()
    baseline_cfg = _V32Config(**_base())
    baseline = _V32Model(baseline_cfg).eval()
    baseline.load_state_dict(model.state_dict(), strict=True)
    ids = torch.randint(0, 64, (1, 24))
    with torch.no_grad():
        assert torch.allclose(model(ids), baseline(ids), atol=1e-6)
