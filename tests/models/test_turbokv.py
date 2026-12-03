"""TurboQuant (hypernix.models.turbokv): codebooks, distortion, unbiasedness, packing."""
from __future__ import annotations

import math

import pytest

torch = pytest.importorskip("torch")

from hypernix.models.turbokv import (  # noqa: E402
    KVQuantizer,
    PackedStore,
    TurboQuant,
    codebook,
    pack_bits,
    unpack_bits,
)


def test_codebooks_are_the_papers():
    d = 128
    one = codebook(d, 1) * math.sqrt(d)
    assert torch.allclose(one, torch.tensor([-1.0, 1.0]) * math.sqrt(2 / math.pi), atol=2e-3)
    two = codebook(d, 2) * math.sqrt(d)
    assert torch.allclose(two, torch.tensor([-1.51, -0.453, 0.453, 1.51]), atol=1e-2)
    for b in (1, 2, 3, 4):
        c = codebook(d, b)
        assert c.numel() == 2 ** b and torch.all(c[1:] > c[:-1]) and torch.allclose(c, -c.flip(0))


@pytest.mark.parametrize(("bits", "bound"), [(1, 0.37), (2, 0.12), (3, 0.035), (4, 0.0095)])
def test_mse_distortion_matches_the_paper(bits, bound):
    torch.manual_seed(0)
    x = torch.randn(3000, 64)
    q = TurboQuant(64, bits, "mse")
    u = x / x.norm(dim=-1, keepdim=True)
    err = ((q.roundtrip(x) - x) / x.norm(dim=-1, keepdim=True)).pow(2).sum(-1).mean()
    assert err < bound
    # The upper bound the paper proves: √3·π/2 · 4^-b.
    assert err < math.sqrt(3) * math.pi / 2 * 4 ** -bits
    assert torch.allclose(u.norm(dim=-1), torch.ones(3000))


def test_prod_inner_products_are_unbiased_and_mse_shrinks_them():
    torch.manual_seed(1)
    d, n = 64, 4000
    y = torch.randn(d)
    x = torch.randn(n, d)
    x = x + 0.8 * y / y.norm()                 # correlated with y, so ⟨y, x⟩ is far from 0
    exact = x @ y
    prod = TurboQuant(d, 2, "prod", seed=3)
    mse = TurboQuant(d, 1, "mse", seed=3)
    prod_ratio = float((prod.roundtrip(x) @ y).mean() / exact.mean())
    mse_ratio = float((mse.roundtrip(x) @ y).mean() / exact.mean())
    assert abs(prod_ratio - 1) < 0.05
    assert abs(mse_ratio - 2 / math.pi) < 0.06         # the 2/π shrinkage at one bit


def test_bit_packing_roundtrips_and_is_small():
    torch.manual_seed(2)
    for bits in (1, 2, 3, 4, 7):
        codes = torch.randint(0, 2 ** bits, (3, 2, 5, 77))
        packed = pack_bits(codes, bits)
        assert packed.dtype == torch.uint8 and packed.shape[-1] == bits * 10
        assert torch.equal(unpack_bits(packed, bits, 77), codes)
    q = TurboQuant(64, 3, "prod")
    assert q.bytes_per_vector() == 2 * 8 + 2 + 8 + 2       # codes, norm, signs, gamma


def test_fractional_bits_give_outlier_channels_more():
    q = KVQuantizer(128, 2.5, "mse")
    assert q.n_hi == 64 and q.effective_bits == 2.5
    torch.manual_seed(3)
    x = torch.randn(1, 2, 50, 128)
    x[:, 0, :, 7] *= 30                               # head 0's outlier channel
    order = q.channels(x)
    assert order is not None and int(order[0, 0]) == 7
    rel = (q.roundtrip(x) - x).norm() / x.norm()
    assert rel < 0.35
    assert KVQuantizer(64, 3, "mse").channels(x[..., :64]) is None


def test_fake_quant_is_straight_through():
    q = KVQuantizer(32, 3, "mse")
    x = torch.randn(1, 1, 6, 32, requires_grad=True)
    y = q.fake(x)
    assert not torch.equal(y, x)
    y.sum().backward()
    assert x.grad is not None and torch.equal(x.grad, torch.ones_like(x))


def test_store_appends_selects_and_is_compact():
    torch.manual_seed(4)
    x = torch.randn(2, 2, 40, 64)
    raw, packed = PackedStore(), PackedStore(KVQuantizer(64, 3, "mse"))
    for store in (raw, packed):
        store.append(x[:, :, :25])
        store.append(x[:, :, 25:])
        assert len(store) == 40
    assert torch.equal(raw.read(), x)
    got = packed.read()
    assert got is not None and (got - x).norm() / x.norm() < 0.25
    assert packed.nbytes() * 4 < x.numel() * 2       # well over 4x below fp16
    idx = torch.tensor([[[3, 9], [0, 1]], [[5, 6], [7, 8]]])
    packed.keep(idx)
    kept = packed.read()
    assert kept is not None and kept.shape == (2, 2, 2, 64)
    assert torch.allclose(kept[0, 0, 1], got[0, 0, 9])
