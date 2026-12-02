"""Fused attention dispatcher and the Triton kernel."""
from __future__ import annotations

import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from hypernix.runtime import fused_attention as fa  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(autouse=True)
def _fresh(monkeypatch):
    monkeypatch.setattr(fa, "_WARNED", set())
    monkeypatch.setattr(fa, "_NATIVE", {"tried": False, "module": None, "reason": "not tried"})


def test_auto_selects_triton_on_sm80_half_precision():
    pytest.importorskip("triton")
    backend = fa.select_backend(
        device="cuda", dtype=torch.float16, capability=(8, 6),
    )
    assert backend.name == "triton"
    assert backend.fused


def test_auto_keeps_sdpa_on_volta_and_fp32():
    assert fa.select_backend(device="cuda", dtype=torch.float16, capability=(7, 5)).name == "sdpa"
    assert fa.select_backend(device="cuda", dtype=torch.float32, capability=(8, 6)).name == "sdpa"


def test_auto_selects_native_on_pascal_when_the_mirror_loads(monkeypatch):
    monkeypatch.setattr(fa, "_load_native", lambda: (object(), "loaded"))
    backend = fa.select_backend(device="cuda", dtype=torch.float16, capability=(6, 1))
    assert backend.name == "native"


def test_pascal_falls_back_when_the_native_build_fails(monkeypatch):
    monkeypatch.setattr(fa, "_load_native", lambda: (None, "native build failed: no nvcc"))
    backend = fa.select_backend(device="cuda", dtype=torch.float16, capability=(6, 1))
    assert backend.name == "sdpa"
    assert "no nvcc" in backend.reason


def test_explicit_triton_request_degrades_with_a_reason():
    backend = fa.select_backend(
        device="cuda", dtype=torch.float16, capability=(7, 0), implementation="triton",
    )
    assert backend.name == "sdpa"
    assert "triton requested" in backend.reason


def test_the_triton_kernel_without_triton_says_so(monkeypatch):
    monkeypatch.setattr(fa, "_HAS_TRITON", False)
    q = torch.zeros(1, 2, 4, 8)
    with pytest.raises(RuntimeError, match="triton package"):
        fa._triton_attention(q, q[:, :1], q[:, :1], causal=True, scale=0.35)


def test_unknown_fused_implementation_raises():
    with pytest.raises(ValueError):
        fa.select_backend(implementation="magic")


def test_cpu_call_is_sdpa_and_matches():
    torch.manual_seed(0)
    q = torch.randn(1, 2, 5, 4)
    k = torch.randn(1, 2, 5, 4)
    v = torch.randn(1, 2, 5, 4)
    out = fa.fused_attention(q, k, v)
    ref = torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)
    assert torch.allclose(out, ref, atol=1e-6)


def test_packed_input_uses_the_varlen_fallback():
    torch.manual_seed(0)
    q = torch.randn(1, 1, 4, 4)
    cu = torch.tensor([0, 2, 4], dtype=torch.int32)
    out = fa.fused_attention(q, q, q, cu_seqlens_q=cu, max_seqlen_q=2)
    assert out.shape == q.shape


def test_backend_status_reports_the_native_source():
    status = fa.backend_status()
    assert status["native_source"].endswith("attention_sm61.cu")
    assert Path(status["native_source"]).is_file()


_INTERPRETER_SCRIPT = textwrap.dedent(
    """
    import torch
    import torch.nn.functional as F
    from hypernix.runtime.fused_attention import _triton_attention

    torch.manual_seed(0)
    B, H, HKV, T, D = 1, 2, 1, 8, 16
    for causal in (True, False):
        q = torch.randn(B, H, T, D, dtype=torch.float32)
        k = torch.randn(B, HKV, T, D, dtype=torch.float32)
        v = torch.randn(B, HKV, T, D, dtype=torch.float32)
        out = _triton_attention(q, k, v, causal=causal, scale=D ** -0.5)
        ke = k.repeat_interleave(H // HKV, 1)
        ve = v.repeat_interleave(H // HKV, 1)
        ref = F.scaled_dot_product_attention(q, ke, ve, is_causal=causal)
        assert torch.allclose(out, ref, atol=1e-4), (causal, (out - ref).abs().max())

    # Backward is SDPA; the grad must match the reference too.
    q = torch.randn(B, H, T, D, requires_grad=True)
    k = torch.randn(B, HKV, T, D, requires_grad=True)
    v = torch.randn(B, HKV, T, D, requires_grad=True)
    go = torch.randn(B, H, T, D)
    out = _triton_attention(q, k, v, causal=True, scale=D ** -0.5)
    out.backward(go)

    q2 = q.detach().clone().requires_grad_(True)
    k2 = k.detach().repeat_interleave(H // HKV, 1).requires_grad_(True)
    v2 = v.detach().repeat_interleave(H // HKV, 1).requires_grad_(True)
    ref = F.scaled_dot_product_attention(q2, k2, v2, is_causal=True)
    ref.backward(go)
    gk = k2.grad.reshape(B, HKV, H // HKV, T, D).sum(2)
    gv = v2.grad.reshape(B, HKV, H // HKV, T, D).sum(2)
    assert torch.allclose(q.grad, q2.grad, atol=1e-4)
    assert torch.allclose(k.grad, gk, atol=1e-4)
    assert torch.allclose(v.grad, gv, atol=1e-4)
    print("ok")
    """
)


def test_triton_kernel_matches_sdpa_under_the_interpreter():
    pytest.importorskip("triton")
    env = dict(os.environ)
    env["TRITON_INTERPRET"] = "1"
    env["PYTHONPATH"] = str(ROOT / "src") + os.pathsep + env.get("PYTHONPATH", "")
    result = subprocess.run(
        [sys.executable, "-c", _INTERPRETER_SCRIPT],
        env=env, capture_output=True, text=True, timeout=300,
    )
    assert result.returncode == 0, result.stderr
    assert "ok" in result.stdout
