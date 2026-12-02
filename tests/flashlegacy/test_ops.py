"""hypernix.flashlegacy's ops: reference path, kernel path (emulated), chunked head."""
from __future__ import annotations

import pytest
import torch
from _fl_emu import emu_fixture  # noqa: F401 - the `emu` fixture
from _fl_helpers import packed

from hypernix import flashlegacy
from hypernix.flashlegacy import abi, kernels, ops, reference


def _rel(a, b):
    return float((a.double() - b.double()).norm() / b.double().norm().clamp_min(1e-30))


# -- the reference path (what a CPU, or an unbuilt GPU, runs) ---------------------------------


def test_reference_attention_matches_the_explicit_softmax():
    q, k, v, cu = packed([7, 30, 1], 4, 2, 32, seed=1)
    out = flashlegacy.attention(q, k, v, cu)
    ref, _ = reference.attention_lse(q.double(), k.double(), v.double(), cu)
    assert _rel(out, ref) < 1e-6


def test_reference_attention_trains():
    q, k, v, cu = packed([9, 20], 2, 2, 64, seed=2)
    q.requires_grad_()
    flashlegacy.attention(q, k, v, cu).square().sum().backward()
    assert q.grad is not None and torch.isfinite(q.grad).all()


def test_int8_reference_is_close_to_exact_and_refuses_training():
    q, k, v, cu = packed([40, 25], 2, 2, 64, seed=3)
    with torch.no_grad():
        approx = flashlegacy.attention(q, k, v, cu, int8=True)
    exact = flashlegacy.attention(q, k, v, cu)
    assert _rel(approx, exact.detach()) < 0.05
    with pytest.raises(ValueError, match="forward only"):
        flashlegacy.attention(q.requires_grad_(), k, v, cu, int8=True)


def test_the_hadamard_rotation_is_orthonormal_and_keeps_dot_products():
    h = reference.hadamard(64)
    assert torch.allclose(h @ h.t(), torch.eye(64), atol=1e-6)
    x, y = torch.randn(5, 64), torch.randn(5, 64)
    assert torch.allclose((x @ h) @ (y @ h).t(), x @ y.t(), atol=1e-4)
    with pytest.raises(ValueError, match="power of two"):
        reference.hadamard(48)


def test_rotation_helps_int8_when_a_channel_is_an_outlier():
    q, k, v, cu = packed([64], 1, 1, 64, seed=4)
    q[..., 3] *= 40.0                            # one huge channel
    k[..., 3] *= 40.0
    exact, _ = reference.attention_lse(q, k, v, cu)
    plain, _ = reference.attention_int8(q, k, v, cu, rotate=False)
    rotated, _ = reference.attention_int8(q, k, v, cu, rotate=True)
    assert _rel(rotated, exact) < _rel(plain, exact)


def test_inputs_the_kernels_do_not_take_are_refused():
    q, k, v, cu = packed([8], 2, 2, 48, seed=5)
    with pytest.raises(ValueError, match="head_dim"):
        flashlegacy.attention(q, k, v, cu)
    q, k, v, cu = packed([8], 3, 2, 64, seed=5)
    with pytest.raises(ValueError, match="multiple"):
        flashlegacy.attention(q, k, v, cu)
    q, k, v, cu = packed([8], 2, 2, 64, seed=5)
    with pytest.raises(ValueError, match="int32"):
        flashlegacy.attention(q, k, v, cu.long())
    with pytest.raises(ValueError, match="backend"):
        flashlegacy.attention(q, k, v, cu, backend="fast")


def test_requiring_kernels_without_any_says_why():
    q, k, v, cu = packed([8], 2, 2, 64, seed=6)
    with pytest.raises(RuntimeError, match="no verified"):
        flashlegacy.attention(q, k, v, cu, backend="kernels")


def test_canon_rope_reference_basics():
    lengths = [3, 5]
    total, heads, dim = sum(lengths), 2, 8
    cu = torch.tensor([0, 3, 8], dtype=torch.int32)
    qkv = torch.randn(total, 3, heads, dim)
    zero = torch.zeros(3, heads * dim, 3)
    q, k, v = flashlegacy.canon_rope(qkv, zero, cu, rope=False)
    assert torch.equal(v, qkv[:, 2]) and torch.equal(q, qkv[:, 0])   # residual only
    # Position 0 of every document is not rotated.
    q, _, _ = flashlegacy.canon_rope(qkv, zero, cu)
    assert torch.allclose(q[0], qkv[0, 0]) and torch.allclose(q[3], qkv[3, 0])
    # A tap never reaches into the previous document.
    w = torch.zeros(3, heads * dim, 3)
    w[:, :, 1] = 1.0
    _, _, v = flashlegacy.canon_rope(qkv, w, cu, residual=False, rope=False)
    assert torch.equal(v[3], torch.zeros_like(v[3]))
    assert torch.allclose(v[4], qkv[3, 2])


# -- the kernel path, through the emulator ------------------------------------------------------


@pytest.fixture
def emulated(emu, monkeypatch):
    """Make the ops see the emulated kernels as verified for CPU tensors."""
    monkeypatch.setattr(kernels, "available", lambda name, device: emu)
    return emu


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_kernel_attention_with_autograd(emulated, dtype):
    q, k, v, cu = packed([33, 12, 1], 4, 2, 64, dtype=dtype, seed=7)
    q, k, v = (t.requires_grad_() for t in (q, k, v))
    out = flashlegacy.attention(q, k, v, cu)
    g = torch.randn(out.shape, generator=torch.Generator().manual_seed(8)).to(dtype)
    out.backward(g)

    qr, kr, vr = (t.detach().double().requires_grad_() for t in (q, k, v))
    ref = reference.attention(qr, kr, vr, cu)
    ref.backward(g.double())
    tol = 1e-5 if dtype == torch.float32 else 5e-3
    assert _rel(out.detach(), ref.detach()) < tol
    for got, want in ((q.grad, qr.grad), (k.grad, kr.grad), (v.grad, vr.grad)):
        assert got.dtype == dtype and _rel(got, want) < tol


def test_kernel_int8_attention(emulated):
    q, k, v, cu = packed([50, 7], 2, 2, 64, seed=9)
    with torch.no_grad():
        got = flashlegacy.attention(q, k, v, cu, int8=True)
    want, _ = reference.attention_int8(q, k, v, cu)
    assert _rel(got, want) < 1e-5


def test_kernel_canon_rope_with_autograd(emulated):
    lengths = [4, 11]
    total, heads, dim = sum(lengths), 2, 32
    cu = torch.tensor([0, 4, 15], dtype=torch.int32)
    g = torch.Generator().manual_seed(10)
    qkv = torch.randn(total, 3, heads, dim, generator=g).requires_grad_()
    w = (torch.randn(3, heads * dim, 3, generator=g) * 0.3).requires_grad_()
    outs = flashlegacy.canon_rope(qkv, w, cu)
    sum(o.square().sum() for o in outs).backward()
    qkv2, w2 = qkv.detach().clone().requires_grad_(), w.detach().clone().requires_grad_()
    refs = reference.canon_rope(qkv2, w2, cu)
    sum(o.square().sum() for o in refs).backward()
    for a, b in zip(outs, refs, strict=True):
        assert _rel(a.detach(), b.detach()) < 1e-5
    assert _rel(qkv.grad, qkv2.grad) < 1e-5 and _rel(w.grad, w2.grad) < 1e-5


# -- the chunked LM head ---------------------------------------------------------------------------


@pytest.mark.parametrize("chunk", [1, 7, 64, 1000])
def test_chunked_head_matches_full_logits(chunk):
    g = torch.Generator().manual_seed(11)
    x = torch.randn(50, 16, generator=g, dtype=torch.float64).float().requires_grad_()
    w = torch.randn(97, 16, generator=g).requires_grad_()
    labels = torch.randint(0, 97, (50,), generator=g)
    labels[::9] = -100
    loss = flashlegacy.lm_head_loss(x, w, labels, chunk_rows=chunk)
    loss.backward()
    x2, w2 = x.detach().clone().requires_grad_(), w.detach().clone().requires_grad_()
    ref = reference.lm_head_loss(x2, w2, labels)
    ref.backward()
    assert torch.allclose(loss, ref, atol=1e-5)
    assert torch.allclose(x.grad, x2.grad, atol=1e-5) and torch.allclose(w.grad, w2.grad, atol=1e-5)


def test_chunked_head_scales_with_the_outer_gradient_and_skips_work_without_grad():
    g = torch.Generator().manual_seed(12)
    x = torch.randn(10, 8, generator=g).requires_grad_()
    w = torch.randn(20, 8, generator=g)
    labels = torch.randint(0, 20, (10,), generator=g)
    (3.0 * flashlegacy.lm_head_loss(x, w, labels, chunk_rows=3)).backward()
    x2 = x.detach().clone().requires_grad_()
    (3.0 * reference.lm_head_loss(x2, w, labels)).backward()
    assert torch.allclose(x.grad, x2.grad, atol=1e-5)
    with torch.no_grad():
        val = flashlegacy.lm_head_loss(x, w, labels)
    assert torch.allclose(val, reference.lm_head_loss(x, w, labels), atol=1e-5)
    with pytest.raises(ValueError, match="tokens"):
        flashlegacy.lm_head_loss(x, w, labels[:5])


# -- compiling with NVRTC ----------------------------------------------------------------------


def test_nvrtc_compiles_every_kernel_for_pascal():
    from hypernix.flashlegacy import runtime

    try:
        runtime.find_nvrtc()
    except runtime.RuntimeUnavailable as exc:
        pytest.skip(str(exc))
    image, kind, _log = runtime.compile_source(abi.source_text(), 61)
    assert kind == "cubin" and image[:4] == b"\x7fELF"
    for name in [abi.fwd_kernel(d, dt, i8) for d in abi.HEAD_DIMS
                 for dt in (torch.float16, torch.float32) for i8 in (False, True)] + \
            [abi.bwd_kernel(d, dt) for d in abi.HEAD_DIMS for dt in (torch.float16, torch.float32)] + \
            [abi.canon_kernel(torch.float16), abi.canon_kernel(torch.float32)]:
        assert name.encode() in image, name


def test_status_without_a_gpu_says_so(monkeypatch):
    monkeypatch.delenv(kernels.ENV, raising=False)
    if torch.cuda.is_available():
        pytest.skip("this machine has CUDA")
    st = flashlegacy.status()
    assert st["active"] is False and "reference" in st["reason"]
    monkeypatch.setenv(kernels.ENV, "off")
    assert "off" in flashlegacy.status()["reason"]


def test_ops_module_is_the_package_api():
    assert flashlegacy.attention is ops.attention and flashlegacy.lm_head_loss is ops.lm_head_loss
