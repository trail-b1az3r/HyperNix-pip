// pascalfuse.cu -- fused training and decoding kernels for HyperNix0xV4.2.5 on Pascal (sm_61).
//
// Same rules as flashlegacy.cu, for the same reason: NVRTC compiles this file
// for the GPU it runs on (no CUDA toolkit needed), and the tests compile it
// with a host C++20 compiler against a shim (tests/pascalfuse/emu.cpp) that
// runs every CUDA thread as an OS thread, so the CPU runs these exact kernels.
// Shared memory is only the dynamic `pk_smem` block, nothing returns before a
// barrier, and CUDA built-ins are reached through the PK_* macros.
//
// A GTX 1080 runs fp32 at full rate, has no tensor cores, and runs fp16
// arithmetic at 1/64 of that. Everything here is fp32 in and out. The win is
// fewer trips through 8 GB of GDDR5X and fewer kernel launches, not faster math:
//   * pk_rmsnorm_fwd / pk_rmsnorm_bwd: one row per block, one read of x on
//     the way in, rstd kept for the backward pass (PyTorch's eager RMSNorm is
//     five kernels and four full-size temporaries).
//   * pk_swiglu_fwd / pk_swiglu_bwd: silu(g) * u and its two gradients in one pass.
//   * pk_ce_rows: log-softmax cross-entropy over a chunk of logits, writing
//     d(loss)/d(logits) over the logits in place, so the LM head never
//     holds probabilities and logits at once (chunked linear cross-entropy).
//   * pk_kda_step: one decoding step of the KDA+ recurrence, the state updated
//     in place, one block per (batch, head), one thread per value column.
//
// Every kernel takes one PkParams block by value: pointers, then floats, then
// ints, so there is no padding to disagree about. hypernix.pascalfuse.abi
// mirrors it with ctypes, and a test compares the two field by field.

#ifndef PK_EMU
#define PK_DEV __device__ __forceinline__
#define PK_GLOBAL extern "C" __global__
#define PK_SMEM_DECL extern __shared__ float pk_smem[];
#define PK_SYNC() __syncthreads()
#define PK_SHFL_XOR(v, m) __shfl_xor_sync(0xffffffffu, (v), (m))
#define PK_TID ((int)threadIdx.x)
#define PK_NT ((int)blockDim.x)
#define PK_BIDX ((int)blockIdx.x)
#define PK_GSTRIDE ((long long)gridDim.x * blockDim.x)
#define PK_GTID ((long long)blockIdx.x * blockDim.x + threadIdx.x)
#define PK_INF __int_as_float(0x7f800000)
PK_DEV float pk_exp(float x) { return __expf(x); }
PK_DEV float pk_log(float x) { return __logf(x); }
PK_DEV float pk_rsqrt(float x) { return rsqrtf(x); }
#endif

struct PkParams {
  void* p[8];
  float f[4];
  int i[8];
};

// Block-wide sum or max over PK_NT threads (a multiple of 32, at most 1024).
// `scratch` is 32 floats of shared memory; every thread gets the result.
PK_DEV float pk_block_reduce(float v, float* scratch, int is_max) {
  for (int m = 16; m > 0; m >>= 1) {
    const float o = PK_SHFL_XOR(v, m);
    v = is_max ? fmaxf(v, o) : v + o;
  }
  const int warp = PK_TID / 32, lane = PK_TID % 32, warps = PK_NT / 32;
  PK_SYNC();
  if (lane == 0) scratch[warp] = v;
  PK_SYNC();
  float r = lane < warps ? scratch[lane] : (is_max ? -PK_INF : 0.f);
  for (int m = 16; m > 0; m >>= 1) {
    const float o = PK_SHFL_XOR(r, m);
    r = is_max ? fmaxf(r, o) : r + o;
  }
  return r;
}

// ---------------------------------------------------------------------------
// RMSNorm. p: x, weight, y, rstd. f: eps, scale. i: rows, D.
// y = x * rstd * weight * scale, rstd = 1 / sqrt(mean(x^2) + eps).
// ---------------------------------------------------------------------------
PK_GLOBAL void pk_rmsnorm_fwd(PkParams a) {
  PK_SMEM_DECL
  const float* x = (const float*)a.p[0];
  const float* w = (const float*)a.p[1];
  float* y = (float*)a.p[2];
  float* rstd = (float*)a.p[3];
  const int D = a.i[1];
  const long long row = PK_BIDX;
  const float* xr = x + row * D;
  float ss = 0.f;
  for (int j = PK_TID; j < D; j += PK_NT) ss += xr[j] * xr[j];
  ss = pk_block_reduce(ss, pk_smem, 0);
  const float r = pk_rsqrt(ss / (float)D + a.f[0]);
  if (PK_TID == 0) rstd[row] = r;
  const float s = r * a.f[1];
  for (int j = PK_TID; j < D; j += PK_NT) y[row * D + j] = xr[j] * s * w[j];
}

// p: x, weight, dy, rstd, dx. f: scale. i: rows, D.
// With g = dy * weight * scale: dx = rstd * g - x * rstd^3 * mean(g * x).
// The weight's gradient is a column sum; the host does it in one pass.
PK_GLOBAL void pk_rmsnorm_bwd(PkParams a) {
  PK_SMEM_DECL
  const float* x = (const float*)a.p[0];
  const float* w = (const float*)a.p[1];
  const float* dy = (const float*)a.p[2];
  const float* rstd = (const float*)a.p[3];
  float* dx = (float*)a.p[4];
  const int D = a.i[1];
  const long long row = PK_BIDX;
  const float* xr = x + row * D;
  const float* dyr = dy + row * D;
  const float sc = a.f[0];
  float dot = 0.f;
  for (int j = PK_TID; j < D; j += PK_NT) dot += dyr[j] * w[j] * sc * xr[j];
  dot = pk_block_reduce(dot, pk_smem, 0);
  const float r = rstd[row];
  const float c = r * r * r * dot / (float)D;
  for (int j = PK_TID; j < D; j += PK_NT) dx[row * D + j] = r * dyr[j] * w[j] * sc - xr[j] * c;
}

// ---------------------------------------------------------------------------
// SwiGLU. Forward p: gate, up, y. i: n. Backward p: gate, up, dy, dgate, dup. i: n.
// ---------------------------------------------------------------------------
PK_GLOBAL void pk_swiglu_fwd(PkParams a) {
  const float* g = (const float*)a.p[0];
  const float* u = (const float*)a.p[1];
  float* y = (float*)a.p[2];
  const long long n = (long long)a.i[0] * a.i[1];
  for (long long t = PK_GTID; t < n; t += PK_GSTRIDE) {
    const float s = 1.f / (1.f + pk_exp(-g[t]));
    y[t] = g[t] * s * u[t];
  }
}

PK_GLOBAL void pk_swiglu_bwd(PkParams a) {
  const float* g = (const float*)a.p[0];
  const float* u = (const float*)a.p[1];
  const float* dy = (const float*)a.p[2];
  float* dg = (float*)a.p[3];
  float* du = (float*)a.p[4];
  const long long n = (long long)a.i[0] * a.i[1];
  for (long long t = PK_GTID; t < n; t += PK_GSTRIDE) {
    const float s = 1.f / (1.f + pk_exp(-g[t]));
    const float silu = g[t] * s;
    du[t] = dy[t] * silu;
    dg[t] = dy[t] * u[t] * s * (1.f + g[t] * (1.f - s));
  }
}

// ---------------------------------------------------------------------------
// Cross-entropy over rows of logits, gradient in place.
// p: logits (rows, V; overwritten by the gradient), targets (int32), loss (rows), lse (rows).
// f: grad_scale (1 / tokens counted), z_loss. i: rows, V, ignore_index.
// loss = lse - x[t] + z * lse^2; d/dx = scale * (softmax * (1 + 2 z lse) - onehot).
// An ignored row gets loss 0 and gradient 0.
// ---------------------------------------------------------------------------
PK_GLOBAL void pk_ce_rows(PkParams a) {
  PK_SMEM_DECL
  float* x = (float*)a.p[0];
  const int* tgt = (const int*)a.p[1];
  float* loss = (float*)a.p[2];
  float* lse_out = (float*)a.p[3];
  const int V = a.i[1];
  const long long row = PK_BIDX;
  float* xr = x + row * V;
  const int t = tgt[row];
  const int ignore = (t == a.i[2]) || t < 0 || t >= V;
  float m = -PK_INF;
  for (int j = PK_TID; j < V; j += PK_NT) m = fmaxf(m, xr[j]);
  m = pk_block_reduce(m, pk_smem, 1);
  float s = 0.f;
  for (int j = PK_TID; j < V; j += PK_NT) s += pk_exp(xr[j] - m);
  s = pk_block_reduce(s, pk_smem, 0);
  const float lse = m + pk_log(s);
  const float zl = a.f[1];
  if (PK_TID == 0) {
    lse_out[row] = lse;
    loss[row] = ignore ? 0.f : lse - xr[t] + zl * lse * lse;
  }
  PK_SYNC();  // every thread has read xr[t] (thread 0) before anyone overwrites it
  const float sc = ignore ? 0.f : a.f[0];
  const float pz = 1.f + 2.f * zl * lse;
  for (int j = PK_TID; j < V; j += PK_NT) {
    const float p = pk_exp(xr[j] - lse) * pz;
    xr[j] = sc * (p - (j == t ? 1.f : 0.f));
  }
}

// ---------------------------------------------------------------------------
// One KDA+ decoding step (arXiv:2611.34051, Eq. 14), per (batch, head):
//   u = sqrt(b) * k,  r = sqrt(1 - d^2) * (k - u),  z = w * v,  d = exp(g)
//   S <- (I - u u^T) D S + (u + r) z^T,  o = S^T q
// p: q, k, g, b (BH, dk); v, w (BH, dv); S (BH, dk, dv) in place; o (BH, dv).
// i: BH, dk, dv. Shared memory: u, r, d, q (4 * dk floats).
// Thread j owns column j of S, so no reduction crosses threads.
// ---------------------------------------------------------------------------
PK_GLOBAL void pk_kda_step(PkParams a) {
  PK_SMEM_DECL
  const float* q = (const float*)a.p[0];
  const float* k = (const float*)a.p[1];
  const float* g = (const float*)a.p[2];
  const float* b = (const float*)a.p[3];
  const float* v = (const float*)a.p[4];
  const float* w = (const float*)a.p[5];
  float* S = (float*)a.p[6];
  float* o = (float*)a.p[7];
  const int dk = a.i[1], dv = a.i[2];
  const long long bh = PK_BIDX;
  float* su = pk_smem;
  float* sr = su + dk;
  float* sd = sr + dk;
  float* sq = sd + dk;
  for (int i = PK_TID; i < dk; i += PK_NT) {
    const float kk = k[bh * dk + i];
    const float uu = sqrtf(b[bh * dk + i]) * kk;
    const float gg = g[bh * dk + i];
    const float dd = pk_exp(gg);
    const float one_minus = fmaxf(1.f - dd * dd, 0.f);
    su[i] = uu;
    sr[i] = sqrtf(one_minus) * (kk - uu);
    sd[i] = dd;
    sq[i] = q[bh * dk + i];
  }
  PK_SYNC();
  const int j = PK_TID;
  if (j < dv) {
    float* Sc = S + bh * (long long)dk * dv + j;
    const float z = w[bh * dv + j] * v[bh * dv + j];
    float acc = 0.f;
    for (int i = 0; i < dk; ++i) acc += su[i] * sd[i] * Sc[(long long)i * dv];
    float out = 0.f;
    for (int i = 0; i < dk; ++i) {
      const float s = sd[i] * Sc[(long long)i * dv] - su[i] * acc + (su[i] + sr[i]) * z;
      Sc[(long long)i * dv] = s;
      out += sq[i] * s;
    }
    o[bh * dv + j] = out;
  }
}
