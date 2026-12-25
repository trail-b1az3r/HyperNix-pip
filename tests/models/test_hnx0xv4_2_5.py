"""HyperNix0xV4.2.5: V4.2 with KDA+, grouped decay, MVA, prompt anchors, loop renorm and LightMTP."""
from __future__ import annotations

import dataclasses
import math

import pytest

torch = pytest.importorskip("torch")
F = torch.nn.functional

from hypernix.models import hnx0xv4_2_5 as v425  # noqa: E402
from hypernix.models.hnx0xv3_2 import config_from_dict, is_native_family, model_for  # noqa: E402

TINY = dict(vocab_size=97, d_model=32, n_layers=6, n_heads=2, attn_heads=4, n_kv_heads=2, max_seq_len=256,
            window=8, chunk_size=8, ngram_heads=2, ngram_table=101, tide_chunk=4, n_slots=4, kv_bits=0,
            anchor_tokens=4, mva_topics=4, decay_group_size=8, name="t")


def _model(seed: int = 0, **kw):
    torch.manual_seed(seed)
    model = v425.HyperNix0xV425Model(v425.HyperNix0xV425Config(**{**TINY, **kw}))
    with torch.no_grad():                                   # wake the zero-initialised parts up
        for name, p in model.named_parameters():
            if "canon" in name or "engram.conv" in name or "v_mix" in name or "loop_embed" in name:
                p.normal_(0, 0.2)
    return model.eval()


# -- KDA+ --------------------------------------------------------------------------


def _kda_inputs(B=2, H=2, T=19, dk=8, dv=6, seed=0, dtype=torch.float64):
    g = torch.Generator().manual_seed(seed)
    q = torch.randn(B, H, T, dk, generator=g, dtype=dtype) * dk ** -0.5
    k = F.normalize(torch.randn(B, H, T, dk, generator=g, dtype=dtype), dim=-1)
    v = torch.randn(B, H, T, dv, generator=g, dtype=dtype)
    gate = -F.softplus(torch.randn(B, H, T, dk, generator=g, dtype=dtype)) - 1e-3
    b = torch.sigmoid(torch.randn(B, H, T, dk, generator=g, dtype=dtype))
    w = torch.sigmoid(torch.randn(B, H, T, dv, generator=g, dtype=dtype))
    return q, k, v, gate, b, w


@pytest.mark.parametrize("chunk", [1, 4, 8, 64])
def test_kda_plus_chunked_equals_the_recurrence(chunk):
    q, k, v, g, b, w = _kda_inputs()
    S0 = torch.randn(2, 2, 8, 6, dtype=torch.float64)
    o1, s1 = v425.kda_plus_recurrent(q, k, v, g, b, w, S0)
    o2, s2 = v425.kda_plus_chunked(q, k, v, g, b, w, S0, chunk=chunk)
    torch.testing.assert_close(o2.double(), o1.double(), rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(s2.double(), s1.double(), rtol=1e-4, atol=1e-5)


def test_kda_plus_never_grows_the_state_without_writes():
    """Prop. 4.1: with no write (w = 0) the state's Frobenius norm does not increase, token by token."""
    q, k, v, g, b, _ = _kda_inputs(T=40)
    S = torch.randn(2, 2, 8, 6, dtype=torch.float64) * 5
    prev = S.norm()
    for t in range(40):
        _, S = v425.kda_plus_recurrent(*(x[:, :, t:t + 1] for x in (q, k, v, g, b)),
                                       torch.zeros_like(v[:, :, t:t + 1]), S)
        assert S.norm() <= prev + 1e-9
        prev = S.norm()


def test_kda_plus_state_stays_within_the_sqrt_t_bound():
    """Prop. 4.2: from S0 = 0 with ||v|| <= V, ||S_T|| <= sqrt(3T/2) V (here w <= 1)."""
    q, k, v, g, b, w = _kda_inputs(T=200, dk=16, dv=16)
    v = F.normalize(v, dim=-1)
    _, S = v425.kda_plus_recurrent(q, k, v, g, b, w)
    assert float(S.norm(dim=(-2, -1)).max()) <= math.sqrt(3 * 200 / 2) + 1e-6


def test_grouped_decay_has_one_gate_per_group():
    model = _model()
    kda = next(b.mixer for b in model.blocks if b.kind == "gdn")
    assert isinstance(kda, v425.KDAPlus)
    assert kda.decay_proj.out_features == 2 * (16 // 8)     # n_heads * head_dim / decay_group_size
    full = _model(decay_group_size=0)
    kda = next(b.mixer for b in full.blocks if b.kind == "gdn")
    assert kda.decay_proj.out_features == 2 * 16
    gdn = _model(mixer="gdn2")
    assert not any(isinstance(b.mixer, v425.KDAPlus) for b in gdn.blocks)


# -- config --------------------------------------------------------------------------


def test_config_checks_and_round_trips():
    cfg = v425.HyperNix0xV425Config(**TINY)
    assert cfg.arch == v425.ARCH and cfg.tokenizer == "hnx-mini"
    again = config_from_dict(dataclasses.asdict(cfg))
    assert isinstance(again, v425.HyperNix0xV425Config) and again == cfg
    assert is_native_family(dataclasses.asdict(cfg))
    assert isinstance(model_for(cfg), v425.HyperNix0xV425Model)
    for bad in (dict(mixer="lstm"), dict(erase_range=2.0), dict(decay_group_size=5), dict(mtp_offset=0),
                dict(anchor_tokens=-1)):
        with pytest.raises(ValueError):
            v425.HyperNix0xV425Config(**{**TINY, **bad})
    moe = v425.HyperNix0xV425Config(**{**TINY, "n_experts": 4})
    assert moe.arch == v425.ARCH_MOE


def test_every_preset_stays_under_15m_parameters():
    for name in v425.PRESETS:
        cfg = v425.preset(name)
        assert cfg.vocab_size == 7498
        assert cfg.approx_params() < 15_000_000, name
    for name in v425.MOE_PRESETS:
        assert v425.preset_moe(name).approx_params() < 15_000_000, name
    assert v425.preset("gtx1080").precision == "fp32"
    with pytest.raises(ValueError):
        v425.preset("huge")


# -- MVA and anchors -------------------------------------------------------------------


def test_mva_starts_with_staggered_retention_and_open_gates():
    model = _model()
    swa = next(b.mixer for b in model.blocks if b.kind == "swa")
    assert isinstance(swa, v425.MVASWA)
    bias = swa.mva_f.bias.view(4, 4)
    torch.testing.assert_close(bias[0], torch.linspace(1.5, 5.0, 4))
    assert torch.all(swa.gate_proj.bias == 1.5)


def test_mva_with_no_forgetting_wake_or_salience_is_plain_attention():
    """FoX/MVA reduce to softmax attention when every gate retains fully and the extra terms are 0."""
    model = _model()
    plain = _model(mva_topics=0)
    plain.load_state_dict(model.state_dict(), strict=False)
    with torch.no_grad():
        for block in model.blocks:
            m = block.mixer
            if isinstance(m, v425.MVASWA):
                m.mva_f.weight.zero_()
                m.mva_f.bias.fill_(60.0)               # log sigmoid(60) ~ 0: no forgetting
                m.mva_w.weight.zero_()
                m.mva_s.weight.zero_()
        for a, b in zip(model.blocks, plain.blocks, strict=True):
            if isinstance(a.mixer, v425.MVASWA):
                b.mixer.gate_proj.bias.copy_(a.mixer.gate_proj.bias)
        ids = torch.randint(1, 97, (2, 21))
        torch.testing.assert_close(model(ids), plain(ids), rtol=1e-4, atol=1e-5)


def test_anchors_let_late_queries_see_the_prompt():
    """With anchors the output after the window depends on the first tokens; without, it cannot
    through the attention layers (checked with a model whose only mixers are SWA)."""
    kw = dict(attn_every=1, attn_types=["swa"], ngram_orders=[], n_loops=1, canon_kernel=0, n_prelude=0, n_coda=0)
    with_anchor = _model(**kw)
    no_anchor = _model(**kw, anchor_tokens=0)
    no_anchor.load_state_dict(with_anchor.state_dict())
    ids = torch.randint(1, 97, (1, 40))
    other = ids.clone()
    other[0, :2] = (ids[0, :2] + 1) % 96 + 1             # change only tokens inside the anchor span
    with torch.no_grad():
        # Each SWA layer reaches window - 1 tokens back; 6 stacked layers reach 6 * 7 = 42 > 40,
        # so look at a model of one layer for the "cannot" half.
        one = _model(**{**kw, "n_layers": 1}, anchor_tokens=0)
        one_a = _model(**{**kw, "n_layers": 1})
        one_a.load_state_dict(one.state_dict())
        assert torch.allclose(one(ids)[0, -1], one(other)[0, -1])
        assert not torch.allclose(one_a(ids)[0, -1], one_a(other)[0, -1])
        assert not torch.allclose(with_anchor(ids)[0, -1], with_anchor(other)[0, -1])


# -- decoding ------------------------------------------------------------------------------


@pytest.mark.parametrize("kw", [dict(), dict(mixer="gdn2"), dict(mva_topics=0), dict(anchor_tokens=0),
                                dict(attn_types=["swa"]), dict(n_loops=3), dict(n_experts=4)])
def test_the_cache_decodes_what_the_full_pass_computes(kw):
    model = _model(**kw)
    ids = torch.randint(1, 97, (2, 33))
    with torch.no_grad():
        full = model(ids)
        cache = model.new_cache()
        parts = [model(ids[:, :13], cache=cache)]
        parts.append(model(ids[:, 13:15], cache=cache))
        parts += [model(ids[:, t:t + 1], cache=cache) for t in range(15, 33)]
    torch.testing.assert_close(torch.cat(parts, 1), full, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("split", [[5, 28], [3, 1, 29], [9, 24], [1] * 33])
def test_a_prompt_anchor_leaving_the_window_mid_call_is_read_once(split):
    """A cached window key below anchor_tokens that leaves the window during a long call was once read
    twice (from the window and from the anchor store)."""
    model = _model(anchor_tokens=3, n_prelude=1, n_coda=2)
    ids = torch.randint(1, 97, (2, 33))
    with torch.no_grad():
        full = model(ids)
        cache, parts, at = model.new_cache(), [], 0
        for n in split:
            parts.append(model(ids[:, at:at + n], cache=cache))
            at += n
    torch.testing.assert_close(torch.cat(parts, 1), full, rtol=1e-5, atol=1e-5)


def test_generate_runs_and_extends():
    model = _model()
    ids = torch.randint(1, 97, (1, 6))
    out = model.generate(ids, max_new_tokens=12)
    assert out.shape == (1, 18) and torch.equal(out[:, :6], ids)


# -- training ------------------------------------------------------------------------------


def test_training_loss_is_cross_entropy_plus_z_loss_plus_mtp():
    model = _model(mtp_weight=0.0, z_loss=0.0).train()
    ids = torch.randint(1, 97, (2, 17))
    loss = model.training_loss(ids[:, :-1], ids[:, 1:])
    ref = F.cross_entropy(model(ids[:, :-1]).reshape(-1, 97), ids[:, 1:].reshape(-1))
    torch.testing.assert_close(loss, ref, rtol=1e-4, atol=1e-5)
    full = _model(mtp_weight=0.1, z_loss=1e-4).train()
    full.training_loss(ids[:, :-1], ids[:, 1:])
    assert set(full.last_losses) == {"ce", "mtp"}
    assert full(ids[:, :-1], labels=ids[:, 1:])["loss"].requires_grad


def test_a_few_steps_lower_the_loss_and_every_gradient_is_finite():
    model = _model().train()
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    torch.manual_seed(1)
    ids = torch.randint(1, 97, (4, 33))
    first = None
    for _ in range(15):
        opt.zero_grad()
        loss = model.training_loss(ids[:, :-1], ids[:, 1:])
        loss.backward()
        assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
        opt.step()
        first = first if first is not None else float(loss.detach())
    assert float(loss) < first


def test_the_mtp_head_is_training_only():
    cfg = v425.HyperNix0xV425Config(**TINY)
    assert cfg.inference_params() < cfg.approx_params()
    assert v425.HyperNix0xV425Config(**{**TINY, "mtp_weight": 0}).inference_params() == \
        v425.HyperNix0xV425Config(**{**TINY, "mtp_weight": 0}).approx_params()


def test_fused_modules_keep_the_same_parameters_and_numbers():
    fused, plain = _model(), _model(fused_kernels=False)
    assert fused.state_dict().keys() == plain.state_dict().keys()
    plain.load_state_dict(fused.state_dict())
    ids = torch.randint(1, 97, (1, 15))
    with torch.no_grad():
        torch.testing.assert_close(fused(ids), plain(ids))


# -- decoding defaults that keep a tiny model off loops (the hyperNix.4.0.1-nano lesson) ------


def test_new_configs_penalise_repeats_and_old_config_dicts_still_load():
    cfg = v425.HyperNix0xV425Config(**TINY)
    assert (cfg.repetition_penalty, cfg.repetition_window, cfg.no_repeat_ngram) == (1.1, 256, 0)
    old = {k: v for k, v in dataclasses.asdict(cfg).items()
           if k not in ("repetition_penalty", "repetition_window", "no_repeat_ngram")}
    back = v425.HyperNix0xV425Config.from_dict(old)
    assert back.repetition_penalty == 1.1
    with pytest.raises(ValueError):
        v425.HyperNix0xV425Config(**{**TINY, "repetition_penalty": 0.9})
    with pytest.raises(ValueError):
        v425.HyperNix0xV425Config(**{**TINY, "no_repeat_ngram": -1})


def test_penalise_repeats_divides_positive_and_multiplies_negative_logits():
    logits = torch.tensor([[2.0, -2.0, 1.0, 3.0]])
    ids = torch.tensor([[0, 1, 1]])
    out = v425.penalise_repeats(logits, ids, penalty=2.0, window=256)
    torch.testing.assert_close(out, torch.tensor([[1.0, -4.0, 1.0, 3.0]]))
    assert torch.equal(logits, torch.tensor([[2.0, -2.0, 1.0, 3.0]]))     # the input is left alone
    # the window only looks back that far
    out = v425.penalise_repeats(logits, ids, penalty=2.0, window=1)
    torch.testing.assert_close(out, torch.tensor([[2.0, -4.0, 1.0, 3.0]]))
    # 1.0 is off
    assert torch.equal(v425.penalise_repeats(logits, ids, penalty=1.0), logits)


def test_no_repeat_ngram_bans_the_token_that_would_repeat_an_ngram():
    logits = torch.zeros(1, 6)
    ids = torch.tensor([[3, 4, 5, 3, 4]])                   # "3 4" was followed by 5 before
    out = v425.penalise_repeats(logits, ids, penalty=1.0, no_repeat_ngram=3)
    assert out[0, 5] == float("-inf") and torch.isfinite(out[0, :5]).all()


def test_generate_uses_the_config_penalty_and_one_turns_it_off():
    model = _model()
    ids = torch.randint(1, 97, (1, 6))
    plain = model.generate(ids, max_new_tokens=16, repetition_penalty=1.0)
    ref = ids
    with torch.no_grad():                                   # plain greedy: argmax of the full pass each step
        for _ in range(16):
            ref = torch.cat([ref, model(ref)[:, -1].argmax(-1, keepdim=True)], 1)
    assert torch.equal(plain, ref)
    # with the default penalty every step picks the argmax of the penalised logits
    out = model.generate(ids, max_new_tokens=16)
    seq = ids
    with torch.no_grad():
        for _ in range(16):
            logits = v425.penalise_repeats(model(seq)[:, -1].float(), seq, 1.1, 256, 0)
            seq = torch.cat([seq, logits.argmax(-1, keepdim=True)], 1)
    assert torch.equal(out, seq)
    # cached and uncached decoding agree with the penalty on too
    assert torch.equal(out, model.generate(ids, max_new_tokens=16, use_cache=False))


def test_no_repeat_ngram_one_never_writes_a_token_twice():
    model = _model()
    ids = torch.randint(1, 97, (1, 4))
    out = model.generate(ids, max_new_tokens=24, repetition_penalty=1.0, no_repeat_ngram=1)
    new = out[0, 4:].tolist()
    assert len(set(new)) == len(new) and not set(new) & set(ids[0].tolist())


def test_sampling_with_top_k_one_is_greedy():
    model = _model()
    ids = torch.randint(1, 97, (1, 5))
    torch.manual_seed(0)
    sampled = model.generate(ids, max_new_tokens=8, temperature=1.0, top_k=1)
    assert torch.equal(sampled, model.generate(ids, max_new_tokens=8))
    torch.manual_seed(0)
    nucleus = model.generate(ids, max_new_tokens=8, temperature=1.0, top_p=1e-6)
    assert torch.equal(nucleus, sampled)


# -- the training recipe -------------------------------------------------------------------


def test_training_recipe_trains_at_full_context_and_scales_the_rate_down_for_big_models():
    small = v425.training_recipe(v425.preset("mini-3m"))
    assert small["seq_len"] == v425.preset("mini-3m").max_seq_len
    assert small["learning_rate"] == 3e-3 and small["scheduler"] == "wsd"
    big = v425.HyperNix0xV425Config(**{**v425.PRESETS["mini-14m"], "d_model": 640, "n_layers": 12,
                                       "n_heads": 8, "attn_heads": 8, "n_kv_heads": 2, "d_ff": 1536,
                                       "max_seq_len": 1664})
    rec = v425.training_recipe(big)
    assert rec["params"] > 15_000_000 and v425._RECIPE_MIN_LR <= rec["learning_rate"] < 3e-3
    assert rec["seq_len"] == 1664
    assert v425.TRAINING_RECIPE["learning_rate"] == 3e-3          # the module's recipe is not changed
