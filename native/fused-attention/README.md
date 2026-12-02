# Fused attention — Pascal mirror

`attention_sm61.cu` is the native CUDA fallback for the fused attention
dispatcher in `src/hypernix/runtime/fused_attention.py`.

| Device | Backend |
| --- | --- |
| SM 8.0+ (Ampere, Ada, Hopper, Blackwell) | Triton kernel, FP16/BF16 Tensor Cores |
| SM 6.0 / 6.1 (P100, GTX 10-series, P40, P4) | this file, FP32 |
| anything else, CPU, packed varlen | SDPA / `flash-attention-legacy` |

The dispatcher compiles this file on first use through
`torch.utils.cpp_extension.load` with `sm_60` and `sm_61` gencode. A
machine without `nvcc` records the failure and uses SDPA; it does not
raise out of a training run.

The kernel is a correctness mirror, not a tuned Pascal kernel: one
thread per output element, keys streamed in order, online softmax in
FP32. Pascal's fast arithmetic is FP32, which is the point. A
shared-memory tiled revision can replace it without changing the Python
interface.

## Manual build

```bash
python -c "from hypernix.runtime.fused_attention import _load_native; print(_load_native())"
```

The source is not part of the Python wheel's compiled artifacts; it is
shipped so the extension can be built against the local CUDA toolkit.
