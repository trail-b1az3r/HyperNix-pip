"""Inputs for the flashlegacy tests."""
from __future__ import annotations

import torch


def packed(lengths, heads, kv_heads, dim, dtype=torch.float32, seed=0, spread=1.0):
    """q, k, v and cu_seqlens for documents of these lengths."""
    g = torch.Generator().manual_seed(seed)
    total = sum(lengths)
    q = (torch.randn(total, heads, dim, generator=g) * spread).to(dtype)
    k = (torch.randn(total, kv_heads, dim, generator=g) * spread).to(dtype)
    v = torch.randn(total, kv_heads, dim, generator=g).to(dtype)
    cu = torch.tensor([0, *torch.tensor(lengths).cumsum(0).tolist()], dtype=torch.int32)
    return q, k, v, cu
