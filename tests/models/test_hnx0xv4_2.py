"""HyperNix0xV4.2: V4.1 plus value residuals, gated attention, QK-norm, Canon layers and LN scaling."""
from __future__ import annotations

import dataclasses

import pytest

torch = pytest.importorskip("torch")

from hypernix.models import hnx0xv4_2 as v42  # noqa: E402

TINY = dict(vocab_size=97, d_model=32, n_layers=6, n_heads=2, attn_heads=4, n_kv_heads=2, max_seq_len=256,
            window=12, chunk_size=8, ngram_heads=2, ngram_table=101, tide_chunk=4, n_slots=4,
            kv_bits=0, attn_types=["swa"], name="t")


def _model(seed: int = 0, **kw):
    torch.manual_seed(seed)
    model = v42.HyperNix0xV42Model(v42.HyperNix0xV42Config(**{**TINY, **kw}))
    with torch.no_grad():                                   # wake the zero-initialised parts up
        for name, p in model.named_parameters():
            if "canon" in name or "engram.conv" in name or "v_mix" in name or "loop_embed" in name:
                p.normal_(0, 0.2)
    return model.eval()


def test_every_change_is_on_by_default_and_each_has_a_switch():
    cfg = v42.HyperNix0xV42Config(**TINY)
    assert cfg.arch == v42.ARCH
    assert (cfg.value_residual, cfg.attn_gate, cfg.qk_norm, cfg.canon_kernel, cfg.ln_scaling) == (True, True, True, 4, True)
    swa = next(b.mixer for b in _model().blocks if b.kind == "swa")
    assert swa.gate_proj is not None and swa.q_norm is not None and swa.v_mix is not None
    off = _model(value_residual=False, attn_gate=False, qk_norm=False, canon_kernel=0, ln_scaling=False)
    swa = next(b.mixer for b in off.blocks if b.kind == "swa")
    assert swa.gate_proj is None and swa.q_norm is None and swa.v_mix is None
    assert all(b.canon_a is None and b.scale == 1.0 for b in off.blocks)
    with pytest.raises(ValueError):
        v42.HyperNix0xV42Config(**{**TINY, "canon_kernel": -1})


def test_a_new_model_starts_with_canon_at_zero_and_its_gates_open_halfway():
    torch.manual_seed(0)
    model = v42.HyperNix0xV42Model(v42.HyperNix0xV42Config(**TINY))
    for block in model.blocks:
        assert torch.count_nonzero(block.canon_a.conv.weight) == 0
        if block.kind == "swa":
            assert torch.count_nonzero(block.mixer.gate_proj.bias) == 0


def test_the_value_residual_changes_the_later_attention_layers():
    model = _model()
    ids = torch.randint(1, 97, (1, 20))
    with torch.no_grad():
        before = model(ids)
        for block in model.blocks:
            if block.kind == "swa" and block.mixer.v_mix is not None:
                block.mixer.v_mix.fill_(30.0)           # a -> 1: no mixing
        assert not torch.allclose(before, model(ids))
    assert model._ctx == {}                             # the per-call scratch is cleared


@pytest.mark.parametrize("attn_types", [["swa"], ["swa", "tidepool"]])
@pytest.mark.parametrize("loops", [1, 2])
def test_a_lossless_cache_decodes_exactly_what_the_full_pass_computes(attn_types, loops):
    model = _model(attn_types=attn_types)
    ids = torch.randint(1, 97, (2, 33))
    with torch.no_grad():
        full = model(ids, loops=loops)
        cache = model.new_cache(loops)
        parts = [model(ids[:, :13], cache=cache)] + [model(ids[:, i:i + 1], cache=cache) for i in range(13, 33)]
    assert torch.allclose(torch.cat(parts, 1), full, atol=1e-4)


def test_it_trains_with_moe_and_quantization_aware_steps():
    model = _model(kv_bits=3.0, kv_qat=1.0, n_experts=4, n_shared_experts=1).train()
    assert model.cfg.arch == v42.ARCH_MOE
    ids = torch.randint(1, 97, (2, 24))
    loss = torch.nn.functional.cross_entropy(model(ids)[:, :-1].reshape(-1, 97), ids[:, 1:].reshape(-1))
    (loss + model.aux_loss).backward()
    for name, p in model.named_parameters():
        if any(k in name for k in ("gate_proj", "q_norm", "canon_a", "canon_c")):
            assert p.grad is not None, name


def test_config_round_trip_and_registry():
    from hypernix.models.hnx0xv3_2 import config_from_dict, is_native_family, model_for

    cfg = v42.preset("cpu-nano")
    data = cfg.to_dict()
    again = config_from_dict(data)
    assert isinstance(again, v42.HyperNix0xV42Config) and again == cfg and is_native_family(data)
    assert isinstance(model_for(dataclasses.replace(again, d_model=64, n_layers=4)), v42.HyperNix0xV42Model)
    moe = v42.preset_moe("cpu-nano")
    assert isinstance(config_from_dict(moe.to_dict()), v42.HyperNix0xV42MoEConfig)
    assert set(v42.PRESETS) >= {"cpu-nano", "small"}
    assert "Canon" in cfg.estimates()["v4_2"]


def test_the_extra_parameters_are_small():
    on = v42.HyperNix0xV42Config(**TINY)
    off = dataclasses.replace(on, value_residual=False, attn_gate=False, qk_norm=False, canon_kernel=0)
    assert 0 < on.approx_params() - off.approx_params() < 0.05 * off.approx_params()


def test_generate_runs_from_the_cache():
    model = _model()
    out = model.generate(torch.tensor([[1, 2, 3]]), max_new_tokens=5)
    assert out.shape == (1, 8)
    assert torch.equal(out, model.generate(torch.tensor([[1, 2, 3]]), max_new_tokens=5, use_cache=False))


def test_ema_merge_averages_floats_and_keeps_the_rest_from_the_newest():
    a = {"w": torch.zeros(2), "n": torch.tensor([1])}
    b = {"w": torch.ones(2), "n": torch.tensor([2])}
    out = v42.ema_merge([a, b], decay=0.75)
    assert torch.allclose(out["w"], torch.full((2,), 0.25)) and out["n"].item() == 2
    assert torch.equal(v42.ema_merge([a, b], decay=0.0)["w"], b["w"])
    with pytest.raises(ValueError):
        v42.ema_merge([], 0.5)
    with pytest.raises(ValueError):
        v42.ema_merge([a], 1.0)
