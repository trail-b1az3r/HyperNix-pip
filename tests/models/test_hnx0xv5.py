"""HyperNix0xV5: V4.2.5 whose coda is weight-shared dual-stream Retcon layers."""
from __future__ import annotations

import dataclasses

import pytest

torch = pytest.importorskip("torch")

from hypernix.models import hnx0xv5 as v5  # noqa: E402
from hypernix.models.hnx0xv3_2 import config_from_dict, model_for  # noqa: E402

TINY = dict(vocab_size=97, d_model=32, n_layers=6, n_heads=2, attn_heads=4, n_kv_heads=2, max_seq_len=256,
            window=8, anchor_tokens=3, chunk_size=8, ngram_heads=2, ngram_table=101, tide_chunk=4, n_slots=4,
            kv_bits=0, n_prelude=1, n_coda=2, ngram_layers=[0, 1], retcon_chunk=3, decay_group_size=8,
            mva_topics=4, name="t")


def _model(seed: int = 0, **kw):
    torch.manual_seed(seed)
    model = v5.HyperNix0xV5Model(v5.HyperNix0xV5Config(**{**TINY, **kw}))
    with torch.no_grad():                                   # wake the zero-initialised parts up
        for name, p in model.named_parameters():
            if any(part in name for part in ("canon", "engram.conv", "v_mix", "loop_embed", "e_ret")):
                p.normal_(0, 0.2)
    return model.eval()


def test_the_coda_is_retcon_layers():
    model = _model()
    kinds = model.cfg.layer_kinds()
    assert kinds[-2:] == ["retcon", "retcon"] and "retcon" not in kinds[:-2]
    assert sum(isinstance(b, v5.RetconBlock) for b in model.blocks) == 2
    retcon = model.blocks[-1]
    assert torch.all(retcon.mva_f.bias.view(4, 4)[0] == torch.linspace(1.5, 5.0, 4))
    assert torch.all(retcon.gate_proj.bias == 1.5)


def test_config_checks_and_round_trips():
    cfg = v5.HyperNix0xV5Config(**TINY)
    assert cfg.arch == v5.ARCH
    again = config_from_dict(dataclasses.asdict(cfg))
    assert isinstance(again, v5.HyperNix0xV5Config) and again == cfg
    assert isinstance(model_for(cfg), v5.HyperNix0xV5Model)
    for bad in (dict(n_coda=0), dict(retcon_chunk=0), dict(n_experts=4), dict(ngram_layers=[5])):
        with pytest.raises(ValueError):
            v5.HyperNix0xV5Config(**{**TINY, **bad})


@pytest.mark.parametrize("kw", [dict(), dict(retcon_chunk=1), dict(retcon_chunk=5), dict(mva_topics=0),
                                dict(anchor_tokens=0), dict(n_coda=3, n_layers=7)])
def test_no_token_ever_sees_a_later_one(kw):
    """Proposition 1: the live stream at t depends only on tokens <= t, whatever the lookahead inside."""
    assert v5.leakage(_model(**kw), length=22) < 1e-5


def test_the_retcon_stream_does_change_the_output():
    model = _model()
    ids = torch.randint(1, 97, (1, 20))
    with torch.no_grad():
        before = model(ids)
        for block in model.blocks:
            if isinstance(block, v5.RetconBlock):
                block.norm_set.weight.mul_(3.0)         # the settled keys come from the revised stream
        assert not torch.allclose(before[0, 6:], model(ids)[0, 6:])
        torch.testing.assert_close(before[0, :6], model(ids)[0, :6])   # chunks 0-1 read nothing settled


@pytest.mark.parametrize("split", [[31], [1] * 31, [5, 1, 1, 7, 17], [12, 19], [3, 3, 25]])
def test_the_cache_decodes_what_the_full_pass_computes(split):
    model = _model()
    ids = torch.randint(1, 97, (2, 31))
    with torch.no_grad():
        full = model(ids)
        cache, parts, at = model.new_cache(), [], 0
        for n in split:
            parts.append(model(ids[:, at:at + n], cache=cache))
            at += n
    torch.testing.assert_close(torch.cat(parts, 1), full, rtol=1e-5, atol=1e-5)


def test_a_long_decode_trims_its_stores():
    model = _model()
    ids = torch.randint(1, 97, (1, 60))
    with torch.no_grad():
        cache = model.new_cache()
        model(ids[:, :1], cache=cache)
        for t in range(1, 60):
            model(ids[:, t:t + 1], cache=cache)
    cfg = model.cfg
    bound = cfg.window + 3 * cfg.retcon_chunk + cfg.anchor_tokens
    assert all(len(store) <= bound for lc in cache.retcon for store in (lc.live, lc.ret, lc.settled))


def test_training_and_generation():
    model = _model().train()
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    ids = torch.randint(1, 97, (4, 25))
    first = None
    for _ in range(12):
        opt.zero_grad()
        loss = model.training_loss(ids[:, :-1], ids[:, 1:])
        loss.backward()
        assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
        opt.step()
        first = first if first is not None else float(loss.detach())
    assert float(loss.detach()) < first
    out = model.generate(ids[:1, :4], max_new_tokens=9)
    assert out.shape == (1, 13)


def test_every_preset_stays_under_15m_parameters():
    for name in v5.PRESETS:
        cfg = v5.preset(name)
        assert cfg.approx_params() < 15_000_000, name
        assert cfg.layer_kinds().count("retcon") == cfg.n_coda >= 2
