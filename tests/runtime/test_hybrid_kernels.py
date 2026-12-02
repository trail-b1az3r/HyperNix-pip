"""Qwen3.5 hybrid kernels and the P100 linear patch."""
from __future__ import annotations

import types

import pytest

torch = pytest.importorskip("torch")

from hypernix.runtime import attention_backend as ab  # noqa: E402
from hypernix.runtime import hybrid_kernels as hk  # noqa: E402


@pytest.fixture(autouse=True)
def _no_legacy(monkeypatch):
    monkeypatch.setattr(ab, "_PROBE", (None, "not installed"))
    monkeypatch.setattr(hk, "_WARNED", set())


def test_causal_conv1d_only_looks_left():
    torch.manual_seed(0)
    x = torch.randn(1, 2, 6)
    weight = torch.randn(2, 1, 3)
    out = hk.causal_conv1d(x, weight, activation=None)

    assert out.shape == x.shape
    # Position 0 can only see itself; later positions see the kernel.
    assert torch.allclose(out[0, :, 0], (x[0, :, 0] * weight[:, 0, 2]))
    manual = (
        x[0, :, 1] * weight[:, 0, 2]
        + x[0, :, 0] * weight[:, 0, 1]
    )
    assert torch.allclose(out[0, :, 1], manual, atol=1e-6)
    # A future token cannot influence an earlier output.
    changed = x.clone()
    changed[0, :, 5] += 100.0
    out2 = hk.causal_conv1d(changed, weight, activation=None)
    assert torch.allclose(out[..., :5], out2[..., :5], atol=1e-6)


def test_causal_conv1d_silu_and_bias():
    x = torch.randn(1, 3, 5)
    weight = torch.randn(3, 1, 2)
    bias = torch.randn(3)
    out = hk.causal_conv1d(x, weight, bias, activation="silu")
    raw = hk.causal_conv1d(x, weight, bias, activation=None)
    assert torch.allclose(out, torch.nn.functional.silu(raw), atol=1e-6)


def test_causal_conv1d_legacy_path_is_preferred_and_shape_checked():
    calls = {}

    def causal_conv1d_fn(x, w, b, activation=None):
        calls["hit"] = True
        return x

    ab._PROBE = (
        types.SimpleNamespace(
            __name__="fake", flash_attn_func=lambda *a, **k: a[0],
            causal_conv1d_fn=causal_conv1d_fn,
        ),
        "fake",
    )
    x = torch.randn(1, 4, 5)
    out = hk.causal_conv1d(x, torch.randn(4, 1, 2))
    assert calls.get("hit") is True
    assert out is x


def test_gated_delta_rule_matches_hand_recurrence():
    torch.manual_seed(0)
    B, T, H, K, V = 1, 3, 1, 2, 2
    q = torch.randn(B, T, H, K)
    k = torch.randn(B, T, H, K)
    v = torch.randn(B, T, H, V)
    g = torch.log(torch.rand(B, T, H) * 0.5 + 0.5)
    beta = torch.rand(B, T, H)

    out = hk.gated_delta_rule(q, k, v, g, beta)

    # Hand-run the same recurrence.
    state = torch.zeros(B, H, K, V)
    expected = []
    for t in range(T):
        correction = torch.einsum("bhk,bhkv->bhv", k[:, t], state)
        delta = (v[:, t] - correction) * beta[:, t, :, None]
        state = (
            state * g[:, t, :, None, None].exp()
            + k[:, t].unsqueeze(-1) * delta.unsqueeze(-2)
        )
        expected.append(
            torch.einsum("bhk,bhkv->bhv", q[:, t] * (K ** -0.5), state)
        )
    expected = torch.stack(expected, dim=1)
    assert torch.allclose(out, expected, atol=1e-5)


def test_gated_delta_rule_initial_state_and_final_state():
    B, T, H, K, V = 2, 2, 2, 3, 2
    q, k, v = (torch.randn(B, T, H, d) for d in (K, K, V))
    g = torch.zeros(B, T, H)
    beta = torch.ones(B, T, H)
    state0 = torch.randn(B, H, K, V)

    out, final = hk.gated_delta_rule(
        q, k, v, g, beta, initial_state=state0, output_final_state=True,
    )
    assert out.shape == (B, T, H, V)
    assert final.shape == state0.shape
    assert not torch.allclose(final, state0)


def test_gated_delta_rule_rejects_mismatched_shapes():
    with pytest.raises(ValueError):
        hk.gated_delta_rule(
            torch.randn(1, 2, 1, 3), torch.randn(1, 2, 1, 4),
            torch.randn(1, 2, 1, 3), torch.zeros(1, 2, 1),
            torch.ones(1, 2, 1),
        )


def test_gated_delta_rule_legacy_path_falls_back_when_it_raises():
    def broken(*args, **kwargs):
        raise RuntimeError("sm mismatch")

    ab._PROBE = (
        types.SimpleNamespace(
            __name__="fake", flash_attn_func=lambda *a, **k: a[0],
            chunk_gated_delta_rule=broken,
        ),
        "fake",
    )
    q = torch.randn(1, 2, 1, 2)
    with pytest.warns(RuntimeWarning):
        out = hk.gated_delta_rule(q, q, q, torch.zeros(1, 2, 1), torch.ones(1, 2, 1))
    assert out.shape == q.shape


def test_patch_linear_disabled_is_plain_linear():
    x = torch.randn(2, 3)
    w = torch.randn(4, 3)
    b = torch.randn(4)
    assert torch.allclose(
        hk.patch_linear(x, w, b), torch.nn.functional.linear(x, w, b)
    )


def test_patch_linear_enabled_outside_sm60_warns_and_still_works():
    x = torch.randn(2, 3)
    w = torch.randn(4, 3)
    with pytest.warns(RuntimeWarning):
        out = hk.patch_linear(x, w, enabled=True)
    assert torch.allclose(out, torch.nn.functional.linear(x, w), atol=1e-6)


def test_patch_linear_sm60_promotes_to_fp32(monkeypatch):
    monkeypatch.setattr(
        hk, "_device_capability", lambda device: (6, 0)
    )
    x = torch.randn(2, 3, dtype=torch.float16)
    w = torch.randn(4, 3, dtype=torch.float16)
    out = hk.patch_linear(x, w, enabled=True)
    assert out.dtype == torch.float16
    assert torch.allclose(
        out.float(), torch.nn.functional.linear(x.float(), w.float()), atol=2e-2
    )
