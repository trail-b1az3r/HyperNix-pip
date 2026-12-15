"""HyperNix0xV4's sliding-window layers through FlashLegacy equal PyTorch's path.

The kernels run in the CPU emulator of csrc/flashlegacy.cu; on a GPU they run
only after ``hnx flash build`` verified them. The micro model's 40-wide heads
are zero-padded to FlashLegacy's 64 with the scale kept at 1/sqrt(40).
"""
from __future__ import annotations

import pytest
import torch
from _fl_emu import emu_fixture  # noqa: F401 - the `emu` fixture

from hypernix.flashlegacy import kernels
from hypernix.models import hnx0xv4 as v4

ARCH = dict(d_model=80, n_layers=2, n_heads=2, attn_heads=2, n_kv_heads=1, attn_every=2, window=37,
            max_seq_len=128, chunk_size=16, ngram_heads=2, ngram_table=53, d_ff=128, vocab_size=300,
            ngram_compress=False)


class _Counting:
    """The emulator, counting the kernels it runs (so a silent fallback fails the test)."""

    def __init__(self, emu):
        self.emu, self.names = emu, []

    def launch(self, name, grid, threads, smem, params):
        self.names.append(name)
        return self.emu.launch(name, grid, threads, smem, params)


@pytest.fixture()
def on_emulator(emu, monkeypatch):
    counting = _Counting(emu)
    monkeypatch.setattr(v4, "_FLASH_LEGACY_DEVICES", ("cuda", "cpu"))
    monkeypatch.setattr(kernels, "available", lambda name, device: counting)
    return counting


def _pair():
    torch.manual_seed(0)
    a = v4.HyperNix0xV4Model(v4.HyperNix0xV4Config(**ARCH))
    b = v4.HyperNix0xV4Model(v4.HyperNix0xV4Config(**ARCH, attn_implementation="flash_legacy"))
    b.load_state_dict(a.state_dict())
    return a, b


def test_v4_logits_and_gradients_equal_with_flash_legacy(on_emulator):
    a, b = _pair()
    assert a.cfg.attn_head_dim == 40                     # padded to 64 inside
    ids = torch.randint(1, 300, (2, 90))                 # longer than the window
    la, lb = a(ids), b(ids)
    assert torch.allclose(la, lb, atol=2e-5), (la - lb).abs().max()
    la.square().mean().backward()
    lb.square().mean().backward()
    assert "fl_fwd_d64_f32" in on_emulator.names and "fl_bwd_d64_f32" in on_emulator.names
    for (name, pa), (_, pb) in zip(a.named_parameters(), b.named_parameters(), strict=True):
        if pa.grad is not None:
            assert torch.allclose(pa.grad, pb.grad, atol=1e-5, rtol=1e-4), name


def test_without_a_verified_kernel_v4_uses_pytorchs_path(emu, monkeypatch):
    monkeypatch.setattr(v4, "_FLASH_LEGACY_DEVICES", ("cuda", "cpu"))
    monkeypatch.setattr(kernels, "available", lambda name, device: None)
    a, b = _pair()
    ids = torch.randint(1, 300, (1, 50))
    assert torch.equal(a(ids), b(ids))


def test_the_setting_round_trips_and_old_configs_load():
    cfg = v4.HyperNix0xV4Config(**ARCH, attn_implementation="flash_legacy")
    assert v4.HyperNix0xV4Config.from_dict(cfg.to_dict()).attn_implementation == "flash_legacy"
    old = {k: v for k, v in cfg.to_dict().items() if k != "attn_implementation"}
    assert v4.HyperNix0xV4Config.from_dict(old).attn_implementation == "sdpa"


def test_v41_sliding_window_layers_use_flash_legacy_too(on_emulator):
    """V4.1's SWA layers are V4's, so the setting reaches them; Tidepool layers keep PyTorch."""
    from hypernix.models import hnx0xv4_1 as v41

    arch = dict(ARCH, n_layers=4, attn_every=2, tide_chunk=16, n_slots=4, n_prelude=1, n_coda=1,
                n_loops=1, kv_bits=0)
    torch.manual_seed(0)
    a = v41.HyperNix0xV41Model(v41.HyperNix0xV41Config(**arch))
    b = v41.HyperNix0xV41Model(v41.HyperNix0xV41Config(**arch, attn_implementation="flash_legacy"))
    b.load_state_dict(a.state_dict())
    assert "swa" in a.kinds and "tidepool" in a.kinds
    ids = torch.randint(1, 300, (2, 90))
    la, lb = a(ids), b(ids)
    assert torch.allclose(la, lb, atol=2e-5), (la - lb).abs().max()
    assert "fl_fwd_d64_f32" in on_emulator.names
