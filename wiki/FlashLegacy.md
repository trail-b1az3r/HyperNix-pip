# FlashLegacy — attention kernels for the GTX 1080

New in 0.73.1 (part one, `0.73.1.dev1`). Module: `hypernix.flashlegacy`;
command: `hnx flash`.

Fast attention for GPUs the official FlashAttention does not support,
aimed at the GTX 10-series (Pascal, sm_61) and running on any CUDA GPU from
sm_60 on. It brings two things down to a card with no tensor cores and fp16
arithmetic at 1/64 of fp32:

- the training kernels of **"Outrageously Fast Training on Volta"**
  (J. Jones, 2026, [doi:10.5281/zenodo.24024515](https://zenodo.org/records/24024515),
  CC BY-SA 4.0): varlen causal attention with exact document isolation, a
  fused Canon-convolution + rotary-embedding kernel, a cross-entropy head
  that never builds the logits, and an fp32 residual stream;
- the ideas of **FlashAttention-3** in the form Pascal can use, after
  [flash-attention-legacy](https://github.com/sirCamp/flash-attention-legacy)
  (MIT), which brought FlashAttention-2 to Pascal, Volta and Turing.

> **Status, plainly.** No GPU was available where this was written. Every
> kernel compiles for sm_60, 61, 70, 75 and 86 with no register spills, and
> the *same source* is executed on a CPU in the tests (see
> [How it was tested](#how-it-was-tested)) and matches an exact PyTorch
> reference. Its speed on a real 1080 has **not** been measured: run
> `hnx flash bench` and see for yourself. Until `hnx flash build` has
> verified the kernels on your GPU, nothing uses them.

## Quick start

```bash
hnx flash build          # compile for this GPU with NVRTC, verify every kernel
hnx flash status         # what is in use, and why
hnx flash bench          # time against PyTorch's attention, the paper's method
hnx flash train --preset gtx1080 --data corpus.jsonl --steps 2000 --out run/
```

No CUDA toolkit is needed. PyTorch's CUDA 12 wheels ship NVIDIA's runtime
compiler (NVRTC), and the kernels are compiled with it for your GPU's exact
architecture, then launched through the CUDA driver on PyTorch's own stream.

```python
import torch
from hypernix import flashlegacy

# Three documents packed into one batch of 130 tokens; attention never crosses them.
cu = torch.tensor([0, 40, 97, 130], dtype=torch.int32, device="cuda")
q = torch.randn(130, 8, 64, device="cuda", dtype=torch.float16, requires_grad=True)
k = torch.randn(130, 8, 64, device="cuda", dtype=torch.float16, requires_grad=True)
v = torch.randn(130, 8, 64, device="cuda", dtype=torch.float16, requires_grad=True)
out = flashlegacy.attention(q, k, v, cu)          # causal by default
out.sum().backward()
```

The same call runs on a CPU, or on a GPU whose kernels are not built, through
the PyTorch reference, so model code does not change.

## What is in it

| Operation | What it does | Kernel |
|---|---|---|
| `attention(q, k, v, cu_seqlens)` | Varlen attention over packed documents, MHA/GQA/MQA, head dim 32, 64 or 128, fp16 or fp32 storage | forward and backward |
| `attention(..., window=W)` | A sliding window (causal): each query sees itself and the `W - 1` keys before it, as HyperNix0xV4's sliding-window layers do. Key tiles wholly outside the window are skipped | forward and backward |
| `attention(..., int8=True)` | Scores from int8 q and k (Hadamard-rotated, per-row scales) on Pascal's `dp4a`; an approximation, forward only | forward |
| `canon_rope(qkv, weight, cu_seqlens)` | Canon's causal 3-tap depthwise convolution (zero across documents) on q, k, v, then rotary embeddings with positions that restart per document | forward (backward in PyTorch) |
| `lm_head_loss(x, weight, labels)` | Cross-entropy in row chunks: the `[tokens, vocab]` logits never exist; fp32 GEMMs, dW accumulated in fp32 | PyTorch |

### From the paper

- **Document isolation is exact**: a block of threads reads only the keys of
  its own document.
- **Longest document first**: the host orders the tiles so the longest-running
  blocks start early (the paper measured +6.5% forward, +5.6% backward on Volta).
- **Mask only where needed**: the per-element mask runs only on tiles that
  cross the diagonal or a document's end.
- **fp32 log-sum-exp** for the backward pass; **dQ in fp32** with atomic adds
  (deterministic up to fp32 summation order, as in the paper);
  `D = rowsum(dO·O)` computed outside the kernel (the paper measured it
  inside as 68% slower).
- **fp32 residual stream**: the paper's fp16 residual overflowed (65,617 >
  65,504) and NaN'd its runs. A 1080 has no bf16 either.

### FlashAttention-3, on Pascal

| FlashAttention-3 on Hopper | Here, on Pascal |
|---|---|
| Asynchrony: TMA loads by a producer warp group, overlapping the matmuls | The next K/V tile is loaded from global memory into registers while the current tile is computed |
| Low precision: fp8 matmuls with block quantisation and a Hadamard rotation ("incoherent processing") | int8 Q·Kᵀ with `dp4a` (4 int8 multiply-adds per lane per cycle, against 1 fp32 FMA) on Hadamard-rotated, per-row-scaled values |
| Ping-pong scheduling of softmax and GEMM across warp groups | Not done: Pascal has no separate matrix units to overlap with |

### What changes on a GTX 1080

- **Every matmul is fp32.** GP104's fp16 arithmetic runs at 1/64 of fp32, so
  fp16 buys no speed; it is used only for what the attention kernel stores,
  which halves its memory traffic while it computes in fp32.
- **48 KB of shared memory per block.** The tiles are sized for it (d=64:
  64 query rows × 32 keys); every kernel fits, and a test checks it.
- **Registers.** 96–128 per thread for d = 32/64 (two blocks per SM), 168
  for the d = 128 forward; no spills anywhere.

## Building and verifying

`hnx flash build` compiles `csrc/flashlegacy.cu` with NVRTC for your GPU,
then runs **every kernel** on packed documents of awkward lengths (1, 32, 33,
97, 64, 5 and 130 tokens), with and without a sliding window, and compares it
with the PyTorch reference in float64. Each kernel that agrees is recorded in the build's manifest; the
operations use those and no others. A kernel that disagrees costs that
kernel, not your run.

| Allowed relative error | |
|---|---|
| fp32 storage | 1e-4 |
| fp16 storage | 5e-3 |
| int8 forward | 1e-4 (fp32) or 5e-3 (fp16), against the same int8 values given to the kernel, scored in float64 |

The int8 check quantises q and k once and hands those very values to both
the kernel and the reference. Before 0.73.3 it quantised them again on the
CPU for the reference, and the Hadamard rotation in front of the rounding
rounds differently there than on the GPU: on a GTX 1080 one int8 value in
92,672 landed on the other side of a rounding step, moved the 128-wide
head's output by 1.14e-4, and a correct `fl_fwd_d128_f32_i8` was refused
("19 of 20 kernels verified"). After upgrading, `hnx flash build` builds
again by itself (the source changed) and verifies all 20.

Builds live in `~/.hypernix/flashlegacy/<key>/` (the key covers the source,
NVRTC's version and the GPU's architecture) and are refused if anyone but
you can write them. `HNX_FLASH_LEGACY=off` ignores a build;
`HNX_FLASH_LEGACY=build` builds on first use. `HNX_NVRTC_LIB` points at
NVRTC if it is not where PyTorch's wheels put it.

## HyperNix0xV4

`HyperNix0xV4Config(attn_implementation="flash_legacy")` runs V4's
sliding-window attention layers through these kernels, with the window in
the kernel. A head width FlashLegacy has no kernel for is zero-padded to the
next one (40 to 64 for `hypernix.4.5-micro`) with the softmax scale kept at
1/sqrt(40), which changes no score. Logits and gradients equal PyTorch's
path; where no kernel was verified on this GPU for the width and dtype (or
on a CPU, or in bf16) the layers use PyTorch's path. The setting adds no
weight: a checkpoint trained one way loads the other.

## Training the paper's model on a 1080

`hnx flash train` trains `PaperDecoder`, the paper's model on these
operations: 31 layers, width 512, 8 heads of 64, SwiGLU (hidden 1664), Canon
on q/k/v, rotary embeddings per document, a tied 32,768-entry embedding.
That is **128.7M parameters**, without the paper's 15M-parameter n-gram table.

- Documents are laid end to end into rows of `--context` tokens, as the
  paper does; one that reaches a row's end continues as a new segment.
- `--micro-batch auto` finds the largest micro-batch that fits by **running**
  1, 2, 4, … rows with a real forward and backward, keeping `--headroom`
  (10%) of the card free. It does not estimate.
- `--tokens-per-step` sets gradient accumulation (the paper used 524,288).
- `--optimizer` takes any `hnx optimizer list` key (AdamW by default; the
  paper used Muon, which HyperNix does not have).
- `--tokenizer bytes` (default) or a tokenizer folder already on the
  machine; nothing is downloaded.

It writes `model.pt` and `train-summary.json`: tokens/s per step (measured),
peak GPU memory (measured), and the loss history.

## How it was tested

The kernels could not be run on a GPU where they were written, so the tests
**compile the same CUDA source for the CPU** against a small shim
(`tests/flashlegacy/emu.cpp`) that runs every CUDA thread as an OS thread:
`__syncthreads` is a barrier over the block, warp shuffles and `__syncwarp` a
barrier over the warp, `atomicAdd` a `std::atomic_ref`, and shared memory
has a guard region that fails the test if a kernel writes past its size.
They then drive those kernels through the **same host code** the GPU path
uses (`launch.py`) and compare with the reference:

- forward and backward, fp16 and fp32, d = 32, 64, 128, causal and not,
  GQA and MQA, document isolation, large scores, the int8 path, Canon+RoPE;
- the build verification itself, including that it rejects a deliberately
  broken kernel and keeps the others;
- a whole training step of `PaperDecoder` through the emulated kernels gives
  the reference path's loss and gradients.

What the emulator cannot show: speed, and anything specific to the real
hardware (timing, memory ordering beyond what the barriers give). The first
`hnx flash build` on your 1080 is the first time these kernels run on a GPU;
its verification decides what is used.

## See also

- [Benchie](Benchie.md): bench a model on any benchmark
- [Pressure Cooker V7](Pressure-Cooker-V7.md): the optimizers `--optimizer` can name
- [Strife](Strife.md): HyperNix's GGUF runtime
