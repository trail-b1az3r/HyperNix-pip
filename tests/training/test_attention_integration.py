"""The native models route through the attention backend correctly."""
from __future__ import annotations

import types

import pytest

torch = pytest.importorskip("torch")

from hypernix.runtime import attention_backend as ab  # noqa: E402
from hypernix.training.brewer import BrewerConfig, BrewerModel  # noqa: E402
from hypernix.training.packing import pack_sequences  # noqa: E402
from hypernix.training.train import HyperNixConfig, HyperNixModel  # noqa: E402


def _tiny_config(**overrides):
    fields = dict(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=32,
        tie_word_embeddings=True,
    )
    fields.update(overrides)
    return HyperNixConfig(**fields)


@pytest.fixture(autouse=True)
def _fresh_probe(monkeypatch):
    monkeypatch.setattr(ab, "_PROBE", None)
    monkeypatch.setattr(ab, "_WARNED", set())


def test_native_model_runs_mha_gqa_and_mqa():
    for kv_heads in (4, 2, 1):
        model = HyperNixModel(_tiny_config(num_key_value_heads=kv_heads))
        model.eval()
        ids = torch.randint(0, 64, (2, 7))
        with torch.no_grad():
            out = model(ids, labels=ids)
        assert out["logits"].shape == (2, 7, 64)
        assert torch.isfinite(out["loss"])


def test_packed_logits_match_per_document_forward():
    torch.manual_seed(0)
    model = HyperNixModel(_tiny_config())
    model.eval()

    docs = [torch.randint(0, 64, (5,)), torch.randint(0, 64, (3,)), torch.randint(0, 64, (4,))]
    packed = pack_sequences(docs)

    with torch.no_grad():
        packed_logits = model(
            packed.input_ids,
            cu_seqlens=packed.cu_seqlens,
            max_seqlen=packed.max_seqlen,
            position_ids=packed.position_ids,
        )["logits"]

    start = 0
    for doc in docs:
        with torch.no_grad():
            standalone = model(doc.unsqueeze(0))["logits"]
        end = start + doc.numel()
        assert torch.allclose(
            packed_logits[:, start:end], standalone, atol=2e-5
        ), "packed attention changed a document's own logits"
        start = end


def test_packed_loss_ignores_document_boundaries():
    torch.manual_seed(0)
    model = HyperNixModel(_tiny_config())
    model.eval()
    docs = [torch.randint(0, 64, (4,)), torch.randint(0, 64, (5,))]
    packed = pack_sequences(docs)

    with torch.no_grad():
        packed_out = model(
            packed.input_ids,
            labels=packed.labels,
            cu_seqlens=packed.cu_seqlens,
            max_seqlen=packed.max_seqlen,
            position_ids=packed.position_ids,
            shift_labels=False,
        )
    expected = torch.nn.functional.cross_entropy(
        packed_out["logits"].view(-1, 64), packed.labels.view(-1),
        ignore_index=-100,
    )
    assert torch.allclose(packed_out["loss"], expected, atol=1e-6)


def test_flash_backend_is_used_without_expanding_kv_heads():
    seen = []

    def flash_attn_func(q, k, v, **kwargs):
        seen.append((q.shape[2], k.shape[2]))
        return q

    ab._PROBE = (types.SimpleNamespace(__name__="fake", flash_attn_func=flash_attn_func), "fake")
    model = HyperNixModel(_tiny_config(num_key_value_heads=1, attn_implementation="flash_attn_legacy"))
    model.eval()
    ids = torch.randint(0, 64, (1, 6))
    with torch.no_grad():
        model(ids)
    assert seen, "the flash path was not reached"
    assert all(q_heads == 4 and kv_heads == 1 for q_heads, kv_heads in seen)


def test_missing_flash_package_degrades_to_sdpa():
    ab._PROBE = (None, "not installed")
    with pytest.warns(RuntimeWarning):
        model = HyperNixModel(_tiny_config(attn_implementation="flash_attn_legacy"))
    model.eval()
    with torch.no_grad():
        out = model(torch.randint(0, 64, (1, 5)))
    assert torch.isfinite(out["logits"]).all()


def test_fused_implementation_runs_through_the_model_on_cpu():
    model = HyperNixModel(_tiny_config(attn_implementation="fused"))
    model.eval()
    with torch.no_grad():
        out = model(torch.randint(0, 64, (2, 6)), labels=torch.randint(0, 64, (2, 6)))
    assert out["logits"].shape == (2, 6, 64)
    assert torch.isfinite(out["loss"])


def test_brewer_mha_gqa_and_flash_path():
    cfg = BrewerConfig(
        vocab_size=64, n_layers=2, n_heads=4, n_kv_heads=2,
        d_model=32, d_ff=64, max_seq_len=32,
    )
    model = BrewerModel(cfg)
    model.eval()
    with torch.no_grad():
        assert model(torch.randint(0, 64, (2, 6))).shape == (2, 6, 64)

    seen = []

    def flash_attn_func(q, k, v, **kwargs):
        seen.append((q.shape[2], k.shape[2]))
        return q

    ab._PROBE = (types.SimpleNamespace(__name__="fake", flash_attn_func=flash_attn_func), "fake")
    flash_cfg = BrewerConfig(
        vocab_size=64, n_layers=2, n_heads=4, n_kv_heads=1,
        d_model=32, d_ff=64, max_seq_len=32,
        use_sliding_window=False,
        attn_implementation="flash_attn_legacy",
    )
    flash_model = BrewerModel(flash_cfg)
    flash_model.eval()
    with torch.no_grad():
        flash_model(torch.randint(0, 64, (1, 6)))
    assert seen and all(kv == 1 for _, kv in seen)
