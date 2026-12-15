"""HyperNix0xV4.1: V4 plus both attention types, Keel memory, looping and the TurboQuant cache."""
from __future__ import annotations

import dataclasses

import pytest

torch = pytest.importorskip("torch")

from hypernix.models import hnx0xv4_1 as v41  # noqa: E402

TINY = dict(vocab_size=97, d_model=32, n_layers=6, n_heads=2, attn_heads=4, n_kv_heads=2, max_seq_len=256,
            window=12, chunk_size=8, ngram_heads=2, ngram_table=101, tide_chunk=4, n_slots=4,
            kv_bits=0, name="t")


def _model(seed: int = 0, **kw):
    torch.manual_seed(seed)
    cfg = v41.HyperNix0xV41Config(**{**TINY, **kw})
    model = v41.HyperNix0xV41Model(cfg)
    with torch.no_grad():                                   # wake the zero-initialised parts up
        model.loop_embed.weight.normal_(0, 0.1)
        for name, p in model.named_parameters():
            if "engram.conv" in name:
                p.normal_(0, 0.2)
    return model.eval()


def test_the_attention_layers_take_both_types_in_turn():
    cfg = v41.HyperNix0xV41Config(**TINY)
    assert cfg.layer_kinds() == ["gdn", "swa", "gdn", "tidepool", "gdn", "swa"]
    assert v41.HyperNix0xV41Config(**{**TINY, "attn_types": ["tidepool"]}).layer_kinds().count("tidepool") == 3
    with pytest.raises(ValueError):
        v41.HyperNix0xV41Config(**{**TINY, "attn_types": ["flash"]})


def test_the_loop_layout_and_depth():
    cfg = v41.HyperNix0xV41Config(**TINY)
    assert (cfg.n_prelude, cfg.n_core, cfg.n_coda, cfg.n_loops, cfg.max_loops) == (1, 4, 1, 2, 4)
    assert cfg.effective_depth() == 10 and cfg.effective_depth(3) == 14
    with pytest.raises(ValueError):
        v41.HyperNix0xV41Config(**{**TINY, "n_prelude": 3, "n_coda": 3})


def test_keel_memory_sits_on_the_tidepool_layers_only():
    model = _model()
    for block in model.blocks:
        assert (block.keel is not None) == (block.kind == "tidepool")


@pytest.mark.parametrize("loops", [1, 2, 3])
def test_a_lossless_cache_decodes_exactly_what_the_full_pass_computes(loops):
    model = _model()
    ids = torch.randint(1, 97, (2, 41))
    with torch.no_grad():
        full = model(ids, loops=loops)
        cache = model.new_cache(loops)
        parts = [model(ids[:, :17], cache=cache)] + [model(ids[:, i:i + 1], cache=cache) for i in range(17, 41)]
    assert torch.allclose(torch.cat(parts, 1), full, atol=1e-4)
    assert cache.seen == 41


def test_the_turboquant_cache_stays_close_and_holds_fewer_bytes():
    exact = _model()
    lossy = _model(kv_bits=3.0, kv_recent=2)
    lossy.load_state_dict(exact.state_dict())
    ids = torch.randint(1, 97, (1, 60))
    with torch.no_grad():
        full = exact(ids)
        cache = lossy.new_cache()
        got = torch.cat([lossy(ids[:, :20], cache=cache)] + [lossy(ids[:, i:i + 1], cache=cache)
                                                          for i in range(20, 60)], 1)
    assert (got - full).abs().max() < 0.1 * full.abs().max()
    stats = cache.stats()
    assert stats["kv_bits"] == 3.0 and stats["bytes"] < stats["full_kv_bytes"]


def test_looping_changes_the_answer_and_loops_are_bounded():
    model = _model()
    ids = torch.randint(1, 97, (1, 9))
    with torch.no_grad():
        assert not torch.allclose(model(ids, loops=1), model(ids, loops=2))
    with pytest.raises(ValueError):
        model(ids, loops=5)
    with pytest.raises(ValueError):
        model(ids, cache=model.new_cache(2), loops=3)


def test_it_trains_with_quantization_aware_steps_and_moe():
    model = _model(kv_bits=3.0, kv_qat=1.0, n_experts=4, n_shared_experts=1).train()
    assert model.cfg.arch == v41.ARCH_MOE
    ids = torch.randint(1, 97, (2, 24))
    loss = torch.nn.functional.cross_entropy(model(ids)[:, :-1].reshape(-1, 97), ids[:, 1:].reshape(-1))
    (loss + model.aux_loss).backward()
    assert all(p.grad is not None for n, p in model.named_parameters() if "mem_gate" in n or "inject" in n)
    with pytest.raises(ValueError):
        model(ids, cache=model.new_cache())                     # the cache is for inference


def test_config_round_trip_and_registry():
    from hypernix.models.hnx0xv3_2 import config_from_dict, is_native_family, model_for

    cfg = v41.preset("cpu-nano")
    data = cfg.to_dict()
    again = config_from_dict(data)
    assert isinstance(again, v41.HyperNix0xV41Config) and again == cfg and is_native_family(data)
    assert isinstance(model_for(dataclasses.replace(again, d_model=64, n_layers=4)), v41.HyperNix0xV41Model)
    moe = v41.preset_moe("cpu-nano")
    assert config_from_dict(moe.to_dict()).arch == v41.ARCH_MOE
    assert set(v41.PRESETS) >= {"cpu-nano", "small"}


def test_generate_runs_from_the_cache():
    model = _model()
    out = model.generate(torch.tensor([[1, 2, 3]]), max_new_tokens=5)
    assert out.shape == (1, 8)
    assert torch.equal(out, model.generate(torch.tensor([[1, 2, 3]]), max_new_tokens=5, use_cache=False))
