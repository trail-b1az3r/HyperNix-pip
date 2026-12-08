"""V3-3 keeps V3-2 weights while carrying TurboQuant cache settings."""
from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from hypernix.models.hnx0xv3_2 import (
    HyperNix0xV32Config,
    HyperNix0xV33Config,
    HyperNix0xV32Model,
    config_from_dict,
    is_v3_family,
    model_for,
)


def _base():
    return dict(vocab_size=64, d_model=32, n_layers=4, n_heads=4, n_kv_heads=2,
                max_seq_len=96, window=16, chunk=8, n_slots=4, slot_dim=16,
                n_prelude=1, n_core=2, n_loops=2, n_coda=1, name="tiny")


def test_v33_config_roundtrip_and_cache_validation():
    cfg = HyperNix0xV33Config(**_base(), kv_bits=2.5, kv_key_quant="mse",
                              kv_recent=24, kv_qat=0.1, kv_seed=7)
    assert cfg.arch == "hypernix0x-v3-3"
    assert is_v3_family(cfg)
    restored = config_from_dict(cfg.to_dict())
    assert isinstance(restored, HyperNix0xV33Config)
    assert restored.to_dict() == cfg.to_dict()
    with pytest.raises(ValueError, match="kv_bits"):
        HyperNix0xV33Config(**_base(), kv_bits=9)
    with pytest.raises(ValueError, match="kv_key_quant"):
        HyperNix0xV33Config(**_base(), kv_key_quant="unknown")


def test_v33_uses_v32_weight_layout_and_forward():
    torch.manual_seed(0)
    cfg = HyperNix0xV33Config(**_base())
    model = model_for(cfg).eval()
    baseline_cfg = HyperNix0xV32Config(**_base())
    baseline = HyperNix0xV32Model(baseline_cfg).eval()
    baseline.load_state_dict(model.state_dict(), strict=True)
    ids = torch.randint(0, 64, (1, 24))
    with torch.no_grad():
        assert torch.allclose(model(ids), baseline(ids), atol=1e-6)
