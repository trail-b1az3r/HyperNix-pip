"""The kernels in csrc/flashlegacy.cu, executed on a CPU, against the reference."""
from __future__ import annotations

import ctypes
import sys

import pytest
import torch
from _fl_emu import emu_fixture  # noqa: F401 - the `emu` fixture
from _fl_helpers import packed

from hypernix.flashlegacy import abi, reference

# Documents that cross tile edges in every way: one token, exactly a tile,
# one past it, a long one, and lengths that are no multiple of anything.
LENGTHS = [1, 32, 33, 97, 64, 5]


def _rel(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.double() - b.double()).norm() / b.double().norm().clamp_min(1e-30))


@pytest.mark.parametrize("dim", abi.HEAD_DIMS)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
@pytest.mark.parametrize("causal", [True, False])
def test_forward_matches_the_reference(emu, dim, dtype, causal):
    q, k, v, cu = packed(LENGTHS, 2, 2, dim, dtype=dtype, seed=dim)
    out, lse = emu.fwd(q, k, v, cu, causal=causal)
    ref, ref_lse = reference.attention_lse(q, k, v, cu, causal=causal)
    tol = 1e-5 if dtype == torch.float32 else 2e-3
    assert _rel(out.float(), ref.float()) < tol
    assert torch.allclose(lse, ref_lse, atol=1e-4, rtol=1e-5)


@pytest.mark.parametrize("dim", [64, 128])
def test_grouped_and_multi_query_heads(emu, dim):
    for heads, kv in ((4, 2), (4, 1)):
        q, k, v, cu = packed([40, 70], heads, kv, dim, seed=heads + kv)
        out, lse = emu.fwd(q, k, v, cu)
        ref, ref_lse = reference.attention_lse(q, k, v, cu)
        assert _rel(out, ref) < 1e-5
        assert torch.allclose(lse, ref_lse, atol=1e-4)


def test_documents_never_see_each_other(emu):
    q, k, v, cu = packed([50, 50], 2, 2, 64, seed=3)
    out, _ = emu.fwd(q, k, v, cu)
    v2 = v.clone()
    v2[50:] += 100.0                            # change only the second document
    out2, _ = emu.fwd(q, k, v2, cu)
    assert torch.equal(out[:50], out2[:50])
    assert not torch.allclose(out[50:], out2[50:])


def test_large_scores_do_not_overflow(emu):
    q, k, v, cu = packed([90, 17], 2, 2, 64, seed=5, spread=8.0)
    out, lse = emu.fwd(q, k, v, cu)
    ref, ref_lse = reference.attention_lse(q, k, v, cu)
    assert torch.isfinite(out).all() and torch.isfinite(lse).all()
    assert _rel(out, ref) < 1e-5


@pytest.mark.parametrize("dim", abi.HEAD_DIMS)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
@pytest.mark.parametrize("causal", [True, False])
def test_backward_matches_autograd(emu, dim, dtype, causal):
    q, k, v, cu = packed(LENGTHS, 2, 2, dim, dtype=dtype, seed=10 + dim)
    dout = torch.randn(q.shape, generator=torch.Generator().manual_seed(1)).to(dtype)
    out, lse = emu.fwd(q, k, v, cu, causal=causal)
    dq, dk, dv = emu.bwd(q, k, v, out, dout, lse, cu, causal=causal)

    qr, kr, vr = (t.detach().double().requires_grad_() for t in (q, k, v))
    ref = reference.attention(qr, kr, vr, cu, causal=causal)
    ref.backward(dout.double())
    tol = 1e-5 if dtype == torch.float32 else 5e-3
    for got, want in ((dq, qr.grad), (dk, kr.grad), (dv, vr.grad)):
        assert _rel(got, want) < tol


def test_backward_with_grouped_heads(emu):
    q, k, v, cu = packed([45, 30], 4, 2, 64, seed=21)
    dout = torch.randn(q.shape, generator=torch.Generator().manual_seed(2))
    out, lse = emu.fwd(q, k, v, cu)
    dq, dk, dv = emu.bwd(q, k, v, out, dout, lse, cu)
    qr, kr, vr = (t.detach().double().requires_grad_() for t in (q, k, v))
    reference.attention(qr, kr, vr, cu).backward(dout.double())
    for got, want in ((dq, qr.grad), (dk, kr.grad), (dv, vr.grad)):
        assert _rel(got, want) < 1e-5


@pytest.mark.parametrize("dim", abi.HEAD_DIMS)
def test_int8_forward_matches_its_reference(emu, dim):
    q, k, v, cu = packed(LENGTHS, 2, 2, dim, seed=30 + dim)
    qp, qs = reference.quantize_int8_rows(q)
    kp, ks = reference.quantize_int8_rows(k)
    out, lse = emu.fwd(qp, kp, v, cu, int8=True, q_scale=qs, k_scale=ks)
    ref, ref_lse = reference.attention_int8(q, k, v, cu)
    assert _rel(out, ref) < 1e-5
    assert torch.allclose(lse, ref_lse, atol=1e-4)
    # And how far int8 scores move the answer from exact attention.
    exact, _ = reference.attention_lse(q, k, v, cu)
    assert _rel(out, exact) < 0.05


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
@pytest.mark.parametrize("residual,rope", [(True, True), (False, True), (True, False)])
def test_canon_rope_matches_the_reference(emu, dtype, residual, rope):
    g = torch.Generator().manual_seed(7)
    lengths = [1, 2, 3, 40, 9]
    total, heads, dim = sum(lengths), 2, 64
    cu = torch.tensor([0, *torch.tensor(lengths).cumsum(0).tolist()], dtype=torch.int32)
    qkv = torch.randn(total, 3, heads, dim, generator=g).to(dtype)
    weight = torch.randn(3, heads * dim, 3, generator=g) * 0.5
    got = emu.canon(qkv, weight, cu, residual=residual, rope=rope)
    want = reference.canon_rope(qkv, weight, cu, residual=residual, rope=rope)
    tol = 1e-5 if dtype == torch.float32 else 2e-3
    for a, b in zip(got, want, strict=True):
        assert _rel(a.float(), b.float()) < tol


def test_parameter_blocks_match_the_ctypes_mirrors(emu):
    for kind, struct in ((0, abi.FwdParams), (1, abi.BwdParams), (2, abi.CanonParams)):
        layout = emu.layout(kind)
        offsets = [getattr(struct, name).offset for name, _ in struct._fields_]
        assert layout[:-1] == offsets, struct.__name__
        assert layout[-1] == __import__("ctypes").sizeof(struct), struct.__name__


def test_shared_memory_fits_a_pascal_block():
    for dim in abi.HEAD_DIMS:
        assert abi.fwd_smem_bytes(dim) <= 48 * 1024
        assert abi.fwd_smem_bytes(dim, int8=True) <= 48 * 1024
        assert abi.bwd_smem_bytes(dim) <= 48 * 1024


def test_tile_schedule_is_longest_document_first():
    cu = torch.tensor([0, 10, 200, 260], dtype=torch.int32)
    docs, q0s = abi.fwd_tiles(cu, 64)
    assert docs[:3] == [1, 1, 1] and q0s[:3] == [128, 64, 0]
    assert sorted(zip(docs, q0s, strict=True)) == sorted({(1, 0), (1, 64), (1, 128), (2, 0), (0, 0)})
    kdocs, k0s = abi.bwd_tiles(cu, 32)
    assert kdocs[0] == 1 and k0s[:2] == [0, 32]


# `kernels.verify_launcher` launches every kernel it checks on the CPU
# emulator, which runs each CUDA thread as an OS thread: about 12 s a head
# dim on Linux, and past the 15-minute test limit on the macOS runners. The
# routine is the same code on every OS, so Linux checks it; the other kernel
# tests here still run on every OS.
verify_on_linux_only = pytest.mark.skipif(
    not sys.platform.startswith("linux"),
    reason="verify_launcher on the CPU emulator is too slow off Linux")


@verify_on_linux_only
def test_the_build_verification_passes_the_emulated_kernels(emu):
    # The same routine `hnx flash build` runs on the GPU decides what is used.
    from hypernix.flashlegacy import kernels

    results = kernels.verify_launcher(emu, "cpu", head_dims=abi.HEAD_DIMS)   # 128 too: it was never checked
    failed = {name: r for name, r in results.items() if not r["ok"]}
    assert not failed, failed
    assert {abi.fwd_kernel(64, torch.float16), abi.bwd_kernel(32, torch.float32),
            abi.fwd_kernel(64, torch.float32, True), abi.canon_kernel(torch.float16)} <= set(results)


@verify_on_linux_only
def test_verification_fails_a_wrong_kernel(emu):
    from hypernix.flashlegacy import kernels

    class Broken:
        def launch(self, name, grid, threads, smem, params):
            emu.launch(name, grid, threads, smem, params)
            if name == abi.fwd_kernel(32, torch.float32):
                ctypes.memset(params.o, 0, 64)     # a kernel that gets 16 outputs wrong

    results = kernels.verify_launcher(Broken(), "cpu", head_dims=(32,))
    assert results[abi.fwd_kernel(32, torch.float32)]["ok"] is False
    assert results[abi.fwd_kernel(32, torch.float16)]["ok"] is True


@verify_on_linux_only
def test_the_int8_check_gives_the_kernel_and_the_reference_the_same_int8_values(emu):
    """Quantising twice (GPU for the kernel, CPU for the reference) rounds the rotation
    differently: one int8 value in 92,672 moved a 128-wide head by 1.14e-4 and the GTX 1080
    refused a correct fl_fwd_d128_f32_i8. Here the "device" quantiser is made to round
    differently, as a GPU's would; the check must still pass the kernel."""
    from hypernix.flashlegacy import kernels

    real = reference.quantize_int8_rows

    def gpu_like(x):
        xf = (x.double() @ reference.hadamard(x.shape[-1], device=x.device).double()).float()
        s = xf.abs().amax(dim=-1).clamp_min(1e-30) / 127.0
        q8 = torch.round(xf / s.unsqueeze(-1)).clamp_(-127, 127).to(torch.int8)
        return q8.contiguous().view(torch.int32), s.contiguous()

    # The old check quantised the kernel's inputs with one rounding and the reference's with
    # another; this is how far that alone moves the 128-wide result.
    q, k, v, cu = kernels._inputs(128, torch.float32, "cpu", 328)
    a = reference.attention_int8_packed(*real(q), *real(k), v, cu)[0]
    b = reference.attention_int8_packed(*gpu_like(q), *gpu_like(k), v, cu)[0]
    assert kernels._rel(a, b) > kernels.INT8_TOLERANCE

    results = kernels.verify_launcher(emu, "cpu", head_dims=(128,))
    name = abi.fwd_kernel(128, torch.float32, True)
    assert results[name]["ok"] and results[name]["error"] < 1e-5, results[name]


# -- the sliding window (HyperNix0xV4's sliding-window attention) ---------------------------------

WINDOW_LENGTHS = [1, 40, 200, 131, 7]


@pytest.mark.parametrize("dim", abi.HEAD_DIMS)
@pytest.mark.parametrize("window", [1, 5, 32, 64, 97, 1024])
def test_a_sliding_window_matches_the_reference(emu, dim, window):
    """Each query sees itself and the window - 1 keys before it: shorter than a tile, a tile,
    several tiles, and longer than every document (then it is plain causal attention)."""
    q, k, v, cu = packed(WINDOW_LENGTHS, 4, 2, dim, seed=400 + dim + window)
    out, lse = emu.fwd(q, k, v, cu, window=window)
    ref, ref_lse = reference.attention_lse(q.double(), k.double(), v.double(), cu, window=window)
    assert _rel(out, ref) < 1e-5
    assert torch.allclose(lse, ref_lse, atol=1e-4)
    if window >= max(WINDOW_LENGTHS):
        plain, _ = emu.fwd(q, k, v, cu)
        assert torch.equal(out, plain)


@pytest.mark.parametrize("dim", abi.HEAD_DIMS)
@pytest.mark.parametrize("window", [1, 13, 64, 150])
def test_a_sliding_window_backward_matches_the_reference(emu, dim, window):
    q, k, v, cu = packed(WINDOW_LENGTHS, 4, 2, dim, seed=500 + dim + window)
    dout = torch.randn(q.shape, generator=torch.Generator().manual_seed(window))
    out, lse = emu.fwd(q, k, v, cu, window=window)
    dq, dk, dv = emu.bwd(q, k, v, out, dout, lse, cu, window=window)
    qr, kr, vr = (t.detach().double().requires_grad_() for t in (q, k, v))
    reference.attention(qr, kr, vr, cu, window=window).backward(dout.double())
    for got, want in ((dq, qr.grad), (dk, kr.grad), (dv, vr.grad)):
        if want.norm() < 1e-9:
            # window 1: a token sees only itself, so dq and dk are zero; float32 rounding
            # leaves ~1e-7, which no relative error can judge.
            assert got.abs().max() < 1e-5
        else:
            assert _rel(got, want) < 1e-5


def test_a_sliding_window_with_int8_scores(emu):
    q, k, v, cu = packed(WINDOW_LENGTHS, 2, 2, 64, seed=77)
    qp, qs = reference.quantize_int8_rows(q)
    kp, ks = reference.quantize_int8_rows(k)
    out, _ = emu.fwd(qp, kp, v, cu, int8=True, q_scale=qs, k_scale=ks, window=33)
    ref, _ = reference.attention_int8_packed(qp, qs, kp, ks, v, cu, window=33)
    assert _rel(out, ref) < 1e-5


def test_the_reference_window_is_hypernix0xv4s():
    """The window here is the one HyperNix0xV4's SlidingWindowAttention masks with."""
    import torch.nn.functional as F

    g = torch.Generator().manual_seed(3)
    n, window = 50, 9
    q, k, v = (torch.randn(1, n, 2, 16, generator=g) for _ in range(3))
    cu = torch.tensor([0, n], dtype=torch.int32)
    ours = reference.attention(q[0], k[0], v[0], cu, window=window)
    qi, kj = torch.arange(n)[:, None], torch.arange(n)[None, :]
    mask = (kj <= qi) & (kj > qi - window)                     # hnx0xv4.SlidingWindowAttention
    theirs = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
                                            attn_mask=mask).transpose(1, 2)[0]
    assert torch.allclose(ours, theirs, atol=1e-6)
