"""The pascalfuse kernels, run by the CPU emulator through the GPU path's own host code,
against PyTorch in float64 (the same check `python -m hypernix.pascalfuse build` makes on a GPU)."""
from __future__ import annotations

import ctypes

import pytest
import torch

from hypernix.pascalfuse import abi, kernels, launch, ops

from _pk_emu import pk_emu_fixture  # noqa: F401 - the fixture, by name


def test_params_layout_matches_the_cuda_struct(pk_emu):
    off = pk_emu.layout()
    assert off == [abi.PkParams.p.offset, abi.PkParams.f.offset, abi.PkParams.i.offset, ctypes.sizeof(abi.PkParams)]


def test_every_kernel_verifies(pk_emu):
    results = kernels.verify_launcher(pk_emu, "cpu")
    assert set(results) == set(abi.KERNELS)
    bad = {k: v for k, v in results.items() if not v["ok"]}
    assert not bad, bad


def test_ce_rows_ignores_rows_and_writes_the_gradient_in_place(pk_emu):
    torch.manual_seed(1)
    logits = torch.randn(4, 300)
    tgt = torch.tensor([5, -100, 299, 0])
    work = logits.clone()
    loss, lse = launch.ce_rows(pk_emu, work, tgt, 1 / 3)
    assert loss[1] == 0 and torch.all(work[1] == 0)
    torch.testing.assert_close(lse, torch.logsumexp(logits, -1))
    ref = torch.nn.functional.cross_entropy(logits, tgt, ignore_index=-100, reduction="sum") / 3
    torch.testing.assert_close(loss.sum() / 3, ref, rtol=1e-5, atol=1e-5)


def test_rmsnorm_rows_past_one_grid(pk_emu, monkeypatch):
    monkeypatch.setattr(launch, "_MAX_GRID", 3)          # slices of 3 rows: the offset arithmetic
    x, w = torch.randn(8, 64), torch.rand(64) + 0.5
    y, _ = launch.rmsnorm_fwd(pk_emu, x, w, 1e-6)
    torch.testing.assert_close(y, ops._rms_torch(x, w, 1e-6, 1.0), rtol=1e-5, atol=1e-6)


def test_kda_step_matches_many_steps_of_the_reference(pk_emu):
    torch.manual_seed(2)
    BH, dk, dv = 3, 16, 40
    S_ref = torch.zeros(BH, dk, dv, dtype=torch.float64)
    S = torch.zeros(BH, dk, dv)
    for _ in range(12):
        q, k, v = torch.randn(BH, dk) * 0.25, torch.nn.functional.normalize(torch.randn(BH, dk), dim=-1), torch.randn(BH, dv)
        g = -torch.nn.functional.softplus(torch.randn(BH, dk))
        b, w = torch.rand(BH, dk), torch.rand(BH, dv)
        o = launch.kda_step(pk_emu, q, k, v, g, b, w, S)
        o_ref, S_ref = ops.reference_kda_step(*(t.double() for t in (q, k, v, g, b, w)), S_ref)
        torch.testing.assert_close(o.double(), o_ref, rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(S.double(), S_ref, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("z_loss", [0.0, 1e-4])
def test_linear_cross_entropy_matches_the_unchunked_loss(z_loss):
    torch.manual_seed(3)
    h = torch.randn(2, 7, 24, requires_grad=True)
    W = torch.randn(50, 24, requires_grad=True)
    y = torch.randint(0, 50, (2, 7))
    y[0, 3] = -100
    loss = ops.linear_cross_entropy(h, W, y, chunk=4, z_loss=z_loss)
    loss.backward()
    h2, W2 = h.detach().clone().requires_grad_(), W.detach().clone().requires_grad_()
    logits = (h2 @ W2.t()).view(-1, 50)
    keep = y.view(-1) != -100
    lse = torch.logsumexp(logits, -1)
    ref = (torch.nn.functional.cross_entropy(logits, y.view(-1), ignore_index=-100, reduction="none")
           + z_loss * lse ** 2)[keep].mean()
    ref.backward()
    torch.testing.assert_close(loss, ref)
    torch.testing.assert_close(h.grad, h2.grad, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(W.grad, W2.grad, rtol=1e-5, atol=1e-6)


def test_ops_fall_back_to_pytorch_off_cuda():
    x, w = torch.randn(3, 8), torch.ones(8)
    torch.testing.assert_close(ops.rms_norm(x, w), ops._rms_torch(x, w, 1e-6, 1.0))
    g, u = torch.randn(5), torch.randn(5)
    torch.testing.assert_close(ops.swiglu(g, u), torch.nn.functional.silu(g) * u)
    assert kernels.status()["cuda"] is torch.cuda.is_available()
