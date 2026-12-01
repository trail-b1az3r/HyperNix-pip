// Pressure Cooker V7R — fused CUDA optimizer steps.
//
// V7's common path is two passes per tensor: update the momentum buffer,
// then apply decay + the momentum step to the weights.  These two kernels
// do exactly that, in place, with the momentum kept in FP32 and the
// parameter/gradient in their own dtype.  On Pascal the arithmetic is
// FP32, which is the fast path there (see hypernix.system.pascal).
//
// The Python side (hypernix.optimizers.pressure_cooker_v7r) only calls
// these for the plain, non-factored, FP32-momentum case; every other
// feature stays on V7's own implementation.  A missing toolchain is
// caught in the loader and V7R falls back to V7.

#include <torch/extension.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>

template <typename T>
__global__ void momentum_kernel(
    const T* __restrict__ grad,
    float* __restrict__ mom,
    long long n,
    const float* __restrict__ beta_t,
    const float* __restrict__ gscale,
    float beta,
    float one_minus_beta)
{
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    const float bt = beta_t ? beta_t[0] : beta;
    const float gs = gscale ? gscale[0] : 1.0f;
    mom[i] = bt * mom[i] + one_minus_beta * gs * static_cast<float>(grad[i]);
}

template <typename T>
__global__ void apply_kernel(
    T* __restrict__ param,
    const float* __restrict__ mom,
    long long n,
    const float* __restrict__ coef,
    float decay,
    float step)
{
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    const float c = coef ? coef[0] : 1.0f;
    const float updated = static_cast<float>(param[i]) * decay - step * c * mom[i];
    param[i] = static_cast<T>(updated);
}

void check_tensor(const torch::Tensor& t, const char* name) {
    TORCH_CHECK(t.is_cuda(), "V7R: ", name, " must be a CUDA tensor");
    TORCH_CHECK(t.is_contiguous(), "V7R: ", name, " must be contiguous");
}

void v7r_momentum(
    std::vector<torch::Tensor> params,
    std::vector<torch::Tensor> grads,
    std::vector<torch::Tensor> moms,
    torch::Tensor beta_t,
    torch::Tensor gscale,
    double beta,
    double one_minus_beta)
{
    TORCH_CHECK(params.size() == grads.size() && params.size() == moms.size(),
                "V7R momentum: parameter/gradient/momentum list mismatch");
    const bool has_beta = beta_t.defined() && beta_t.numel() > 0;
    const bool has_scale = gscale.defined() && gscale.numel() > 0;
    if (has_beta) {
        check_tensor(beta_t, "beta_t");
        TORCH_CHECK(beta_t.scalar_type() == torch::kFloat32, "V7R: beta_t must be FP32");
    }
    if (has_scale) {
        check_tensor(gscale, "gscale");
        TORCH_CHECK(gscale.scalar_type() == torch::kFloat32, "V7R: gscale must be FP32");
    }

    for (size_t k = 0; k < params.size(); ++k) {
        auto& p = params[k];
        auto& g = grads[k];
        auto& m = moms[k];
        check_tensor(p, "parameter");
        check_tensor(g, "gradient");
        check_tensor(m, "momentum");
        TORCH_CHECK(m.scalar_type() == torch::kFloat32, "V7R: momentum must be FP32");
        TORCH_CHECK(g.scalar_type() == p.scalar_type(), "V7R: gradient/parameter dtype mismatch");
        const long long n = p.numel();
        if (n == 0) {
            continue;
        }
        const int threads = 256;
        const long long blocks = (n + threads - 1) / threads;
        const float* beta_ptr = has_beta ? beta_t.data_ptr<float>() + k : nullptr;
        const float* scale_ptr = has_scale ? gscale.data_ptr<float>() + k : nullptr;
        AT_DISPATCH_FLOATING_TYPES_AND2(
            at::kHalf, at::kBFloat16, p.scalar_type(), "v7r_momentum", [&] {
                momentum_kernel<scalar_t><<<(unsigned int)blocks, threads>>>(
                    g.data_ptr<scalar_t>(), m.data_ptr<float>(), n,
                    beta_ptr, scale_ptr, (float)beta, (float)one_minus_beta);
            });
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
}

void v7r_apply(
    std::vector<torch::Tensor> params,
    std::vector<torch::Tensor> moms,
    torch::Tensor coef,
    double decay,
    double step)
{
    TORCH_CHECK(params.size() == moms.size(), "V7R apply: parameter/momentum list mismatch");
    const bool has_coef = coef.defined() && coef.numel() > 0;
    if (has_coef) {
        check_tensor(coef, "coef");
        TORCH_CHECK(coef.scalar_type() == torch::kFloat32, "V7R: coef must be FP32");
    }
    for (size_t k = 0; k < params.size(); ++k) {
        auto& p = params[k];
        auto& m = moms[k];
        check_tensor(p, "parameter");
        check_tensor(m, "momentum");
        TORCH_CHECK(m.scalar_type() == torch::kFloat32, "V7R: momentum must be FP32");
        const long long n = p.numel();
        if (n == 0) {
            continue;
        }
        const int threads = 256;
        const long long blocks = (n + threads - 1) / threads;
        const float* coef_ptr = has_coef ? coef.data_ptr<float>() + k : nullptr;
        AT_DISPATCH_FLOATING_TYPES_AND2(
            at::kHalf, at::kBFloat16, p.scalar_type(), "v7r_apply", [&] {
                apply_kernel<scalar_t><<<(unsigned int)blocks, threads>>>(
                    p.data_ptr<scalar_t>(), m.data_ptr<float>(), n,
                    coef_ptr, (float)decay, (float)step);
            });
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("v7r_momentum", &v7r_momentum, "V7R fused momentum update");
    m.def("v7r_apply", &v7r_apply, "V7R fused decay + parameter update");
}
