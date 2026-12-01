"""Attention backend selection, fallback and packed-varlen correctness."""
from __future__ import annotations

import types

import pytest

torch = pytest.importorskip("torch")

from hypernix.runtime import attention_backend as ab  # noqa: E402


@pytest.fixture(autouse=True)
def _fresh_probe(monkeypatch):
    """Every test starts with an unprobed backend and its own warnings."""
    monkeypatch.setattr(ab, "_PROBE", None)
    monkeypatch.setattr(ab, "_WARNED", set())


def _fake_module(**functions):
    module = types.SimpleNamespace(**functions)
    module.__name__ = "flash_attn_legacy_fake"
    return module


def _sdpa_reference(q, k, v, causal=True, scale=None):
    kwargs = {"is_causal": causal}
    if scale is not None:
        kwargs["scale"] = scale
    return torch.nn.functional.scaled_dot_product_attention(q, k, v, **kwargs)


def test_aliases_resolve_to_canonical_names():
    assert ab.resolve_implementation("sdpa") == "sdpa"
    assert ab.resolve_implementation("math") == "eager"
    assert ab.resolve_implementation(None) == "sdpa"
    assert ab.resolve_implementation("fused") == "fused"
    assert ab.resolve_implementation("auto") == "fused"
    with pytest.raises(ValueError):
        ab.resolve_implementation("not-a-backend")


def test_fused_keeps_gqa_heads_unexpanded():
    assert ab.uses_flash_attention("fused")
    assert not ab.uses_flash_attention("sdpa")
    ab._PROBE = (_fake_module(flash_attn_func=lambda q, k, v, **kw: q), "fake")
    assert ab.uses_flash_attention("flash_attn_legacy")


def test_fused_falls_back_to_sdpa_on_cpu_and_matches():
    torch.manual_seed(0)
    q = torch.randn(1, 2, 5, 4)
    out = ab.attention_forward(q, q, q, implementation="fused")
    ref = _sdpa_reference(q, q, q)
    assert torch.allclose(out, ref, atol=1e-6)


def test_missing_legacy_package_falls_back_with_one_warning(monkeypatch):
    monkeypatch.setattr(ab, "_PROBE", (None, "not installed"))
    with pytest.warns(RuntimeWarning):
        assert ab.resolve_implementation("flash_attn_legacy") == "sdpa"
    # Second call is silent, not a warning per forward pass.
    assert ab.resolve_implementation("flash_attn_legacy") == "sdpa"


def test_strict_resolution_refuses_missing_package(monkeypatch):
    monkeypatch.setattr(ab, "_PROBE", (None, "not installed"))
    with pytest.raises(RuntimeError):
        ab.resolve_implementation("flash_attn_legacy", strict=True)


def test_sdpa_matches_reference_and_preserves_layout():
    torch.manual_seed(0)
    q = torch.randn(2, 4, 7, 8)
    k = torch.randn(2, 4, 7, 8)
    v = torch.randn(2, 4, 7, 8)
    out = ab.attention_forward(q, k, v, implementation="sdpa")
    assert out.shape == q.shape
    assert torch.allclose(out, _sdpa_reference(q, k, v), atol=1e-5)


def test_eager_path_is_also_correct():
    torch.manual_seed(0)
    q = torch.randn(1, 2, 5, 4)
    k = torch.randn(1, 2, 5, 4)
    v = torch.randn(1, 2, 5, 4)
    out = ab.attention_forward(q, k, v, implementation="eager")
    assert out.shape == q.shape
    assert torch.allclose(out, _sdpa_reference(q, k, v), atol=1e-5)


def test_flash_path_keeps_gqa_and_mqa_heads_unexpanded():
    seen = {}

    def flash_attn_func(q, k, v, **kwargs):
        seen["shapes"] = (q.shape, k.shape, v.shape)
        return q

    fake = _fake_module(flash_attn_func=flash_attn_func)
    ab._PROBE = (fake, "fake")

    q = torch.randn(2, 6, 5, 4)
    for kv_heads in (6, 2, 1):  # MHA, GQA, MQA
        k = torch.randn(2, kv_heads, 5, 4)
        v = torch.randn(2, kv_heads, 5, 4)
        out = ab.attention_forward(q, k, v, implementation="flash_attn_legacy")
        assert out.shape == q.shape
        assert seen["shapes"][1][2] == kv_heads
        assert seen["shapes"][2][2] == kv_heads


def test_flash_varlen_uses_thd_layout_and_cu_seqlens():
    captured = {}

    def flash_attn_varlen_func(q, k, v, cu_q, cu_k, max_q, max_k, **kwargs):
        captured.update(
            q=q.shape, k=k.shape, cu_q=cu_q, cu_k=cu_k,
            max_q=max_q, max_k=max_k, causal=kwargs.get("causal"),
        )
        return q

    fake = _fake_module(flash_attn_varlen_func=flash_attn_varlen_func)
    ab._PROBE = (fake, "fake")

    q = torch.randn(1, 4, 6, 3)   # packed: 3 docs of 1/2/3 tokens, 4 heads
    k = torch.randn(1, 2, 6, 3)
    v = torch.randn(1, 2, 6, 3)
    cu = torch.tensor([0, 1, 3, 6], dtype=torch.int32)
    out = ab.attention_forward(
        q, k, v, implementation="flash_attn_legacy",
        cu_seqlens_q=cu, max_seqlen_q=3,
    )
    assert out.shape == q.shape
    assert captured["q"] == (6, 4, 3)
    assert captured["k"] == (6, 2, 3)
    assert captured["max_q"] == 3
    assert captured["causal"] is True


def test_runtime_kernel_failure_disables_flash_for_the_process():
    calls = {"n": 0}

    def broken(*args, **kwargs):
        calls["n"] += 1
        raise RuntimeError("no kernel image")

    ab._PROBE = (_fake_module(flash_attn_func=broken), "fake")
    q = torch.randn(1, 2, 3, 4)
    with pytest.warns(RuntimeWarning):
        out = ab.attention_forward(q, q, q, implementation="flash_attn_legacy")
    assert out.shape == q.shape
    assert calls["n"] == 1
    # The next call goes straight to SDPA.
    ab.attention_forward(q, q, q, implementation="flash_attn_legacy")
    assert calls["n"] == 1


def test_varlen_sdpa_does_not_let_documents_attend_across_boundaries():
    torch.manual_seed(0)
    cu = torch.tensor([0, 3, 7], dtype=torch.int32)
    total = 7
    q = torch.randn(1, 1, total, 4)
    k = torch.randn(1, 1, total, 4)
    v = torch.randn(1, 1, total, 4)

    packed = ab.attention_forward(
        q, k, v, implementation="sdpa", cu_seqlens_q=cu, cu_seqlens_k=cu,
    )

    # Build the same two documents one at a time and compare.
    pieces = []
    for start, end in ((0, 3), (3, 7)):
        part = _sdpa_reference(
            q[:, :, start:end], k[:, :, start:end], v[:, :, start:end], causal=True,
        )
        pieces.append(part)
    reference = torch.cat(pieces, dim=2)
    assert torch.allclose(packed, reference, atol=1e-5)


def test_set_attn_implementation_updates_native_blocks():
    class Block(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.attn_implementation = "sdpa"

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.blocks = torch.nn.ModuleList([Block(), Block()])
            self.config = types.SimpleNamespace(attn_implementation="sdpa")

    model = Model()
    assert ab.set_attn_implementation(model, "eager") == "eager"
    assert model.config.attn_implementation == "eager"
    assert all(b.attn_implementation == "eager" for b in model.blocks)
