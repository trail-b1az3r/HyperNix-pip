// Pascal (SM 6.0 / SM 6.1) FP32 mirror of the fused attention kernel.
//
// Pascal has no Tensor Cores, and on consumer Pascal (GP104/GP102/GP106)
// FP16 arithmetic runs at 1/64 of FP32.  The Triton kernel in
// src/hypernix/runtime/fused_attention.py targets SM 8.0+ and half
// precision; this is the "same operation, right arithmetic" mirror the
// dispatcher loads on a 1080/P100.
//
// It is deliberately simple: one thread per output element, keys streamed
// in order, online softmax in FP32.  It is a correctness mirror and a
// starting point for a shared-memory tiled Pascal kernel, not a claim of
// Tensor-Core parity.  The Python side casts to FP32 before the call and
// back afterwards.
//
// Built on demand with sm_60/sm_61 gencode by
// hypernix.runtime.fused_attention._load_native(); a missing toolchain is
// caught there and the run falls back to SDPA.

#include <torch/extension.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>

__global__ void attn_fwd_f32_kernel(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    float* __restrict__ out,
    int B, int H, int HKV, int T, int D,
    float scale, bool causal)
{
    const long long total = (long long)B * H * T * D;
    const long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) {
        return;
    }

    const int d = (int)(idx % D);
    const int m = (int)((idx / D) % T);
    const int h = (int)((idx / ((long long)D * T)) % H);
    const int b = (int)(idx / ((long long)D * T * H));

    const int group = H / HKV;
    const int hkv = h / group;
    const int n_end = causal ? (m + 1) : T;

    const float* qrow = q + (((long long)b * H + h) * T + m) * D;

    float m_i = -INFINITY;
    float l_i = 0.0f;
    float acc = 0.0f;

    for (int n = 0; n < n_end; ++n) {
        const float* krow = k + (((long long)b * HKV + hkv) * T + n) * D;
        float dot = 0.0f;
        for (int e = 0; e < D; ++e) {
            dot += qrow[e] * krow[e];
        }
        const float score = dot * scale;
        const float m_new = fmaxf(m_i, score);
        const float alpha = __expf(m_i - m_new);
        const float p = __expf(score - m_new);
        l_i = l_i * alpha + p;
        acc = acc * alpha + p * v[(((long long)b * HKV + hkv) * T + n) * D + d];
        m_i = m_new;
    }

    out[idx] = acc / l_i;
}

torch::Tensor attention_forward(
    torch::Tensor q,
    torch::Tensor k,
    torch::Tensor v,
    bool causal,
    double scale)
{
    TORCH_CHECK(q.is_cuda(), "attention_forward: q must be a CUDA tensor");
    TORCH_CHECK(k.is_cuda() && v.is_cuda(), "attention_forward: k/v must be CUDA tensors");
    TORCH_CHECK(q.scalar_type() == torch::kFloat32, "attention_forward: FP32 mirror only");
    TORCH_CHECK(k.scalar_type() == torch::kFloat32 && v.scalar_type() == torch::kFloat32,
                "attention_forward: FP32 mirror only");
    TORCH_CHECK(q.dim() == 4 && k.dim() == 4 && v.dim() == 4,
                "attention_forward: expected (B, H, T, D)");
    TORCH_CHECK(q.is_contiguous() && k.is_contiguous() && v.is_contiguous(),
                "attention_forward: tensors must be contiguous");

    const int B = (int)q.size(0);
    const int H = (int)q.size(1);
    const int T = (int)q.size(2);
    const int D = (int)q.size(3);
    const int HKV = (int)k.size(1);
    TORCH_CHECK(k.size(0) == B && v.size(0) == B, "attention_forward: batch mismatch");
    TORCH_CHECK(k.size(2) == T && v.size(2) == T, "attention_forward: sequence mismatch");
    TORCH_CHECK(H % HKV == 0, "attention_forward: H must be divisible by HKV");

    auto out = torch::empty_like(q);
    const long long total = (long long)B * H * T * D;
    const int threads = 256;
    const long long blocks = (total + threads - 1) / threads;

    attn_fwd_f32_kernel<<<(unsigned int)blocks, threads>>>(
        q.data_ptr<float>(), k.data_ptr<float>(), v.data_ptr<float>(),
        out.data_ptr<float>(), B, H, HKV, T, D,
        (float)scale, causal);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("attention_forward", &attention_forward,
          "Pascal FP32 fused attention forward (B, H, T, D)");
}
