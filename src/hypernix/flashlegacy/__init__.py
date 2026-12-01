"""hypernix.flashlegacy — attention and Canon+RoPE kernels for Pascal GPUs.

For the GTX 10-series (sm_61) above all, and any CUDA GPU from sm_60 on:

* :func:`attention` — varlen causal attention over packed documents, with
  autograd; ``int8=True`` for an int8 forward (FlashAttention-3's
  low-precision idea on Pascal's dp4a);
* :func:`canon_rope` — Canon's causal 3-tap convolution, then rotary
  embeddings, from a fused qkv projection;
* :func:`lm_head_loss` — cross-entropy that never builds the full logits.

Kernels are compiled on your machine by ``hnx flash build`` (NVRTC, shipped
with PyTorch's CUDA wheels: no CUDA toolkit needed) and each is used only
after it matched the PyTorch reference on your GPU. Until then, and on a
CPU, the same calls run the reference. See :mod:`.kernels` and the wiki's
FlashLegacy page.
"""
from __future__ import annotations

from .ops import attention, canon_rope, lm_head_loss

__all__ = ["attention", "canon_rope", "lm_head_loss", "build", "status", "verify", "remove"]


def build(device: int | None = None, *, force: bool = False):
    from .kernels import build as _build

    return _build(device, force=force)


def status():
    from .kernels import status as _status

    return _status()


def verify(device: int | None = None):
    from .kernels import verify as _verify

    return _verify(device)


def remove() -> int:
    from .kernels import remove as _remove

    return _remove()
