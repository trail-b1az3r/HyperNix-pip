"""HyperNix0xV4 / V4-MoE: Gated DeltaNet-2, sliding-window attention, Engram n-gram memory."""
from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from hypernix.models import hnx0xv4 as v4  # noqa: E402

TINY = dict(vocab_size=97, d_model=32, n_layers=4, n_heads=2, attn_heads=4, n_kv_heads=2, max_seq_len=256,
            window=12, chunk_size=8, ngram_heads=2, ngram_table=101, name="t")


def _gates(B=2, H=2, T=37, dk=8, dv=6, seed=0):
    gen = torch.Generator().manual_seed(seed)
    q = torch.nn.functional.normalize(torch.randn(B, H, T, dk, generator=gen), dim=-1)
    k = torch.nn.functional.normalize(torch.randn(B, H, T, dk, generator=gen), dim=-1)
    v = torch.randn(B, H, T, dv, generator=gen)
    g = -torch.rand(B, H, T, dk, generator=gen)                    # log-decay in [-1, 0]
    b = torch.rand(B, H, T, dk, generator=gen) * 2                  # erase in [0, 2]
    w = torch.rand(B, H, T, dv, generator=gen)
    return q, k, v, g, b, w


@pytest.mark.parametrize("chunk", [1, 5, 8, 64])
def test_chunked_gdn2_equals_the_recurrence(chunk):
    q, k, v, g, b, w = _gates()
    S0 = torch.randn(2, 2, 8, 6)
    o_ref, S_ref = v4.gdn2_recurrent(q, k, v, g, b, w, S0)
    o, S = v4.gdn2_chunked(q, k, v, g, b, w, S0, chunk)
    assert torch.allclose(o, o_ref, atol=1e-4) and torch.allclose(S, S_ref, atol=1e-4)


def test_gdn2_reduces_to_gated_deltanet_when_the_gates_are_tied():
    """b = w = β·1 and a scalar α: Gated DeltaNet's S = α(I − β k kᵀ)S + β k vᵀ."""
    q, k, v, _, _, _ = _gates(B=1, H=1, T=9, dk=4, dv=4)
    beta = torch.rand(1, 1, 9, 1)
    alpha = torch.rand(1, 1, 9, 1) * 0.5 + 0.5
    o, _ = v4.gdn2_recurrent(q, k, v, torch.log(alpha).expand(-1, -1, -1, 4), beta.expand(-1, -1, -1, 4),
                             beta.expand(-1, -1, -1, 4))
    S = torch.zeros(4, 4)
    for t in range(9):
        kt, vt, a, bt = k[0, 0, t], v[0, 0, t], alpha[0, 0, t, 0], beta[0, 0, t, 0]
        S = a * (torch.eye(4) - bt * torch.outer(kt, kt)) @ S + bt * torch.outer(kt, vt)
        assert torch.allclose(o[0, 0, t], S.T @ q[0, 0, t], atol=1e-5)


def test_gradients_flow_through_the_chunk_form():
    q, k, v, g, b, w = (x.requires_grad_() for x in _gates(T=20))
    o, _ = v4.gdn2_chunked(q, k, v, g, b, w, chunk=8)
    o.square().sum().backward()
    assert all(x.grad is not None and torch.isfinite(x.grad).all() for x in (q, k, v, g, b, w))


def _model(**over):
    torch.manual_seed(0)
    cfg = v4.HyperNix0xV4Config.from_dict({**TINY, **over})
    return v4.HyperNix0xV4Model(cfg).eval()


def _ids(T=40, B=2):
    return torch.randint(0, 97, (B, T), generator=torch.Generator().manual_seed(1))


def test_layout_and_scaled_memory():
    cfg = v4.HyperNix0xV4Config(**{**TINY, "ngram_table": 0})
    assert cfg.layer_kinds() == ["gdn", "attn", "gdn", "attn"] and cfg.engram_layers() == [1, 2]
    small, big = v4.preset("cpu-nano"), v4.preset("cpu-tiny")
    assert big.engram_rows() > small.engram_rows() > 1000             # the memory grows with the model
    memory = small.approx_params() - v4.HyperNix0xV4Config(**{**v4.PRESETS["cpu-nano"], "ngram_orders": []}).approx_params()
    assert 0.2 < memory / small.backbone_params() < 0.45               # ~ngram_ratio of the backbone
    moe = v4.preset_moe("cpu-tiny")
    assert moe.arch == "hypernix0x-v4-moe" and moe.active_params() < moe.approx_params()
    assert v4.HyperNix0xV4Config.from_dict(moe.to_dict()).to_dict() == moe.to_dict()


@pytest.mark.parametrize("over", [{}, {"n_experts": 4, "experts_active": 2}, {"attn_every": 0},
                                  {"ngram_orders": []}, {"ngram_orders": [2, 3, 4]}])
def test_cached_decoding_equals_the_full_pass(over):
    model = _model(**over)
    ids = _ids(30)
    with torch.no_grad():
        full = model(ids)
        cache = model.new_cache()
        parts = [model(ids[:, :17], cache=cache)] + [model(ids[:, t:t + 1], cache=cache) for t in range(17, 30)]
    assert cache.seen == 30
    assert torch.allclose(torch.cat(parts, dim=1), full, atol=1e-4)


def test_engram_hashing_is_causal_and_uses_the_compression():
    model = _model()
    engram = model.blocks[1].engram
    tokens = _ids(20)
    ids = engram.ids(tokens, None, 0)
    assert ids.shape == (2, 20, 2 * 2)
    assert (ids < engram.table.num_embeddings).all() and (ids >= 0).all()
    changed = tokens.clone()
    changed[:, 15] = (changed[:, 15] + 1) % 97
    after = engram.ids(changed, None, 0)
    assert torch.equal(ids[:, :15], after[:, :15])                   # the past never sees the future
    assert not torch.equal(ids[:, 15:18], after[:, 15:18])           # orders 2 and 3 reach 2 tokens on

    class Tok:
        def decode(self, ids, skip_special_tokens=False):
            return {0: "Hello", 1: "hello", 2: " HÉLLO", 3: "x"}.get(ids[0], f"t{ids[0]}")

    table = v4.compression_table(Tok(), 6)
    assert table[:4].tolist() == [0, 0, 0, 3]


def test_engram_starts_as_identity_on_its_gated_values_and_tables_train_faster():
    model = _model()
    groups = model.param_groups(1e-3)
    tables = [g for g in groups if g["lr"] == 1e-3 * 5.0]
    assert tables and tables[0]["weight_decay"] == 0.0
    assert all(p.shape[0] == model.blocks[1].engram.table.num_embeddings for p in tables[0]["params"][:1])
    assert torch.count_nonzero(model.blocks[1].engram.conv.conv.weight) == 0


def test_training_step_and_moe_aux_loss():
    model = _model(n_experts=4, experts_active=2).train()
    ids = _ids(24)
    logits = model(ids)
    loss = torch.nn.functional.cross_entropy(logits[:, :-1].reshape(-1, 97), ids[:, 1:].reshape(-1)) + model.aux_loss
    loss.backward()
    assert model.aux_loss.item() > 0
    assert model.blocks[1].engram.table.weight.grad is not None
    assert model.blocks[0].mixer.A_log.grad is not None


def test_generate_through_the_cache_is_greedy_decoding():
    model = _model()
    ids = _ids(10, B=1)
    assert torch.equal(model.generate(ids, max_new_tokens=8), model.generate(ids, max_new_tokens=8, use_cache=False))


@pytest.mark.parametrize("variant", ["v4", "v4-moe"])
def test_brew_new_train_reload_and_wrap(tmp_path, variant, capsys):
    pytest.importorskip("transformers")
    import json

    from hypernix.training.brewer import cli_main
    from hypernix.wrap import from_pretrained

    cli_main(["new", "--preset", "cpu-nano", "-E", variant, "--name", "m", "--save-dir", str(tmp_path)])
    folder = tmp_path / "m"
    config = json.loads((folder / "config.json").read_text())
    assert config["arch"] == ("hypernix0x-v4-moe" if variant == "v4-moe" else "hypernix0x-v4")
    assert config["vocab_size"] == 47847 and (folder / "tokenizer.json").is_file()
    corpus = tmp_path / "c.txt"
    corpus.write_text("\n\n".join(["The tide pool is full of small creatures that live between the rocks."] * 120))
    cli_main(["train", "--dir", str(folder), "--data", str(corpus), "--steps", "2", "--batch-size", "1",
              "--device", "cpu"])
    assert "tokens of its tokenizer" in capsys.readouterr().out
    model, tok = from_pretrained(folder)
    assert int((model.model.compress != torch.arange(47847)).sum()) > 1000     # Engram's compression is saved
    enc = tok("The tide", return_tensors="pt")
    cached = model.generate(**enc, max_new_tokens=6, min_new_tokens=6, do_sample=False)
    full = model.generate(**enc, max_new_tokens=6, min_new_tokens=6, do_sample=False, use_cache=False)
    assert torch.equal(cached, full)


def test_v4_has_no_gguf_form_yet(tmp_path):
    from hypernix.training.brewer import Brewer

    brewer = Brewer(v4.HyperNix0xV4Config(**TINY), name="t", save_dir=tmp_path / "t")
    brewer.build()
    with pytest.raises(ValueError, match="no GGUF form"):
        brewer.export(tmp_path / "t.gguf", fmt="gguf")
