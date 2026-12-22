"""hypernix.pascalfuse — fused kernels for training HyperNix0xV4.2.5 on Pascal GPUs (GTX 1080, sm_61).

A GTX 1080 has full-rate fp32, no tensor cores, fp16 arithmetic at 1/64 rate
and no bf16, and Triton (so ``torch.compile``'s GPU backend) needs compute
capability 7.0. So the kernels here are plain CUDA C, compiled at run time by
NVRTC like :mod:`hypernix.flashlegacy`, and all fp32. They save memory traffic
and kernel launches: a fused RMSNorm and SwiGLU, a chunked LM head with a
fused cross-entropy, and a KDA+ decoding step. See :mod:`.ops` for the ops,
:mod:`.kernels` for building and verifying them::

    python -m hypernix.pascalfuse build
"""
from __future__ import annotations

from .ops import kda_step, linear_cross_entropy, rms_norm, swiglu

__all__ = ["rms_norm", "swiglu", "linear_cross_entropy", "kda_step"]
