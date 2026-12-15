// flashlegacy.cu -- attention and Canon+RoPE kernels for Pascal (GTX 10-series, sm_61).
//
// One source, two compilers:
//   * NVRTC compiles it for the GPU on the machine that runs it
//     (hypernix.flashlegacy.runtime), with no CUDA toolkit installed;
//   * a C++20 host compiler compiles it with FL_EMU defined, against a shim
//     that runs every CUDA thread as an OS thread, so the tests execute these
//     exact kernels on a CPU (tests/flashlegacy/emu.cpp).
// That second use is why the kernels keep to a few rules: shared memory is
// only the dynamic `fl_smem` block, nothing returns before a barrier, and the
// CUDA built-ins are reached through the FL_* macros below.
//
// The design follows "Outrageously Fast Training on Volta" (J. Jones, 2026,
// doi:10.5281/zenodo.24024515), brought down to a GPU with no tensor cores and
// fp16 arithmetic at 1/64 rate: fp16 (or fp32) storage, fp32 arithmetic.
//   * varlen causal attention with exact document isolation: a CTA reads only
//     the keys of its own document;
//   * tiles are scheduled longest document first, and within a document the
//     most expensive tile first (the host builds that order);
//   * the per-element mask runs only on tiles that cross the diagonal or the
//     document's end: a CTA-uniform branch;
//   * log-sum-exp in fp32 for the backward pass, dQ accumulated in fp32 with
//     atomics (deterministic only up to fp32 summation order);
//   * D = rowsum(dO * O) is computed outside the backward kernel (the paper
//     measured it inside as 68% slower).
// And what FlashAttention-3 does on Hopper, in the form Pascal can use:
//   * asynchrony: the next key/value tile is loaded from global memory into
//     registers while the current tile is computed (Hopper uses TMA and a
//     producer warp group; Pascal has neither, so the loads are issued early
//     and consumed after the math);
//   * low precision: Q.K^T in int8 with the sm_61 dp4a instruction (4 int8
//     multiply-adds per lane per cycle, against 1 fp32 FMA) on per-row scaled
//     values, after a Hadamard rotation that spreads outliers (done on the
//     host). FA3 does this with fp8; Pascal has no fp8. Forward only.

#ifndef FL_EMU
#define FL_DEV __device__ __forceinline__
#define FL_GLOBAL extern "C" __global__
#define FL_SMEM_DECL extern __shared__ float fl_smem[];
#define FL_SYNC() __syncthreads()
#define FL_SYNCWARP() __syncwarp()
#define FL_SHFL_XOR(v, m) __shfl_xor_sync(0xffffffffu, (v), (m))
#define FL_ATOMIC_ADD(p, v) atomicAdd((p), (v))
#define FL_TID ((int)threadIdx.x)
#define FL_BIDX ((int)blockIdx.x)
#define FL_BIDY ((int)blockIdx.y)
#define FL_GSTRIDE ((long long)gridDim.x * blockDim.x)
#define FL_GTID ((long long)blockIdx.x * blockDim.x + threadIdx.x)
#define FL_INF __int_as_float(0x7f800000)
FL_DEV float fl_h2f(unsigned short h) { float f; asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h)); return f; }
FL_DEV unsigned short fl_f2h(float f) { unsigned short h; asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(f)); return h; }
FL_DEV int fl_dp4a(int a, int b, int c) {
#if __CUDA_ARCH__ >= 610
  // The instruction itself, not the __dp4a intrinsic: some NVRTC installs declare
  // __dp4a without the definition its header should carry, and ptxas then fails
  // with "Unresolved extern function '_Z6__dp4aiii'" (seen on a GTX 1080).
  int d;
  asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
  return d;
#else  // sm_60 (P100) has no dp4a: the same sum, a byte at a time
  for (int i = 0; i < 4; ++i) c += (int)(signed char)(a >> (8 * i)) * (int)(signed char)(b >> (8 * i));
  return c;
#endif
}
FL_DEV float fl_exp2(float x) { return exp2f(x); }
FL_DEV float fl_log2(float x) { return log2f(x); }
FL_DEV void fl_sincos(float x, float* s, float* c) { sincosf(x, s, c); }
FL_DEV int fl_f2i(float x) { return __float_as_int(x); }
FL_DEV float fl_i2f(int x) { return __int_as_float(x); }
#endif

typedef unsigned short fl_half;

// ---------------------------------------------------------------------------
// Parameter blocks. Pointers first, then 4-byte fields, so the layout has no
// padding to disagree about; hypernix.flashlegacy.runtime mirrors them with
// ctypes, and a test compares the two field by field.
// ---------------------------------------------------------------------------

struct FwdParams {
  const void* q;           // [T, H, D] (int8 path: [T, H, D/4] packed int32)
  const void* k;           // [T, Hk, D] (int8 path: [T, Hk, D/4])
  const void* v;           // [T, Hk, D]
  void* o;                 // [T, H, D]
  float* lse;              // [H, T], natural log
  const int* cu_seqlens;   // [B + 1]
  const int* tile_doc;     // [n_tiles]
  const int* tile_q0;      // [n_tiles], document-relative
  const float* q_scale;    // int8 path: [T, H]
  const float* k_scale;    // int8 path: [T, Hk]
  float scale_log2;        // softmax scale * log2(e)
  int H;
  int Hk;
  int total;
  int causal;
  int window;              // > 0: a query sees only itself and the window - 1 keys before it
};

struct BwdParams {
  const void* q;
  const void* k;
  const void* v;
  const void* dout;        // [T, H, D]
  const float* lse;        // [H, T]
  const float* dvec;       // [H, T], rowsum(dO * O)
  float* dq;               // [T, H, D], fp32, zeroed by the host
  float* dk;               // [T, H, D], fp32, per query head (the host sums groups)
  float* dv;               // [T, H, D], fp32
  const int* cu_seqlens;
  const int* tile_doc;
  const int* tile_k0;
  float scale;
  float scale_log2;
  int H;
  int Hk;
  int total;
  int causal;
  int window;              // as FwdParams::window
  int pad_;
};

struct CanonParams {
  const void* qkv;         // [T, 3, H, D]
  const float* weight;     // [3, H * D, 3]: tap 0 is x[t], 1 is x[t-1], 2 is x[t-2]
  const int* doc_start;    // [T]: index of the first token of t's document
  void* q;                 // [T, H, D]
  void* k;
  void* v;
  void* pad_ptr_;
  float rope_log2_base;
  int total;
  int H;
  int D;
  int residual;
  int rope;
};

FL_DEV float fl_ld(const float* p, long long i) { return p[i]; }
FL_DEV float fl_ld(const fl_half* p, long long i) { return fl_h2f(p[i]); }
FL_DEV void fl_st(float* p, long long i, float v) { p[i] = v; }
FL_DEV void fl_st(fl_half* p, long long i, float v) { p[i] = fl_f2h(v); }
FL_DEV int fl_imin(int a, int b) { return a < b ? a : b; }
FL_DEV int fl_imax(int a, int b) { return a > b ? a : b; }
FL_DEV float fl_fmax(float a, float b) { return a > b ? a : b; }

#define FL_LN2 0.6931471805599453f
#define FL_LOG2E 1.4426950408889634f

// ---------------------------------------------------------------------------
// Forward. A CTA of NT threads owns BR query rows of one head of one document;
// four threads share a row. Thread (r, l) scores keys l, l+4, ... of each
// BC-key tile and accumulates output dimensions l, l+4, ... of row r.
// ---------------------------------------------------------------------------

template <int D, int BR, int BC, int NT, typename T, bool I8>
FL_DEV void fl_fwd(const FwdParams& p) {
  constexpr int TPR = NT / BR;
  static_assert(TPR == 4, "four threads per query row");
  constexpr int KPT = BC / TPR;                 // keys per thread per tile
  constexpr int DPT = D / TPR;                  // output dimensions per thread
  constexpr int QW = I8 ? D / 4 : D;            // 4-byte words per Q/K row
  constexpr int QP = QW + 1;                    // padded: rows land in different banks
  constexpr int KE = (BC * QW + NT - 1) / NT;   // K words each thread prefetches
  constexpr int VE = (BC * D + NT - 1) / NT;    // V elements each thread prefetches
  FL_SMEM_DECL
  float* sQ = fl_smem;                          // BR x QP
  float* sK = sQ + BR * QP;                     // BC x QP
  float* sV = sK + BC * QP;                     // BC x D
  float* sP = sV + BC * D;                      // BR x (BC + 1)
  float* sKs = sP + BR * (BC + 1);              // BC key scales (int8 path)

  const int tid = FL_TID;
  const int r = tid / TPR;
  const int l = tid % TPR;
  const int tile = FL_BIDX;
  const int h = FL_BIDY;
  const int doc = p.tile_doc[tile];
  const int start = p.cu_seqlens[doc];
  const int len = p.cu_seqlens[doc + 1] - start;
  const int q0 = p.tile_q0[tile];
  const int hk = h / (p.H / p.Hk);
  const int qrow = q0 + r;
  const bool row_ok = qrow < len;
  const long long qstride = (long long)p.H * QW;
  const long long kstride = (long long)p.Hk * QW;
  const long long vstride = (long long)p.Hk * D;

  // Q tile into shared memory (zeros past the document's end).
  for (int idx = tid; idx < BR * QW; idx += NT) {
    const int rr = idx / QW, w = idx % QW;
    const int row = q0 + rr;
    float val = 0.f;
    if (row < len) {
      const long long g = (long long)(start + row) * qstride + (long long)h * QW + w;
      if (I8) val = fl_i2f(((const int*)p.q)[g]);
      else val = fl_ld((const T*)p.q, g);
    }
    sQ[rr * QP + w] = val;
  }
  float qsc = 1.f;
  if (I8) qsc = row_ok ? p.q_scale[(long long)(start + qrow) * p.H + h] : 0.f;

  const int kv_end = p.causal ? fl_imin(q0 + BR, len) : len;
  const int n_kv = (kv_end + BC - 1) / BC;
  // Sliding window: no key before the tile's first row's window is seen by any of its rows.
  const int t_begin = p.window > 0 ? fl_imax(0, q0 - p.window + 1) / BC : 0;

  float rk[KE];
  float rv[VE];
  float rks = 0.f;
  // Issue the global loads for K/V tile t into registers.
  auto prefetch = [&](int t) {
    const int k0 = t * BC;
#pragma unroll
    for (int e = 0; e < KE; ++e) {
      const int idx = tid + e * NT;
      float val = 0.f;
      if (idx < BC * QW) {
        const int c = idx / QW, w = idx % QW;
        const int key = k0 + c;
        if (key < len) {
          const long long g = (long long)(start + key) * kstride + (long long)hk * QW + w;
          if (I8) val = fl_i2f(((const int*)p.k)[g]);
          else val = fl_ld((const T*)p.k, g);
        }
      }
      rk[e] = val;
    }
#pragma unroll
    for (int e = 0; e < VE; ++e) {
      const int idx = tid + e * NT;
      float val = 0.f;
      if (idx < BC * D) {
        const int c = idx / D, d = idx % D;
        const int key = k0 + c;
        if (key < len) val = fl_ld((const T*)p.v, (long long)(start + key) * vstride + (long long)hk * D + d);
      }
      rv[e] = val;
    }
    if (I8) {
      rks = 0.f;
      if (tid < BC && k0 + tid < len) rks = p.k_scale[(long long)(start + k0 + tid) * p.Hk + hk];
    }
  };

  float m = -FL_INF;
  float lsum = 0.f;
  float o[DPT];
#pragma unroll
  for (int i = 0; i < DPT; ++i) o[i] = 0.f;

  if (n_kv > t_begin) prefetch(t_begin);
  for (int t = t_begin; t < n_kv; ++t) {
    const int k0 = t * BC;
    FL_SYNC();  // every thread is done with the previous K/V tile
#pragma unroll
    for (int e = 0; e < KE; ++e) {
      const int idx = tid + e * NT;
      if (idx < BC * QW) sK[(idx / QW) * QP + idx % QW] = rk[e];
    }
#pragma unroll
    for (int e = 0; e < VE; ++e) {
      const int idx = tid + e * NT;
      if (idx < BC * D) sV[idx] = rv[e];
    }
    if (I8 && tid < BC) sKs[tid] = rks;
    FL_SYNC();
    if (t + 1 < n_kv) prefetch(t + 1);  // in flight while this tile is computed

    const bool need_mask = (p.causal && k0 + BC > q0) || (k0 + BC > len) ||
                           (p.window > 0 && k0 < q0 + BR - p.window);
    // Dimension outer, keys inner: each Q value is read once into one
    // register and used for all KPT keys.
    float s[KPT];
    if (I8) {
      int iacc[KPT];
#pragma unroll
      for (int j = 0; j < KPT; ++j) iacc[j] = 0;
#pragma unroll 4
      for (int w = 0; w < QW; ++w) {
        const int qv = fl_f2i(sQ[r * QP + w]);
#pragma unroll
        for (int j = 0; j < KPT; ++j) iacc[j] = fl_dp4a(qv, fl_f2i(sK[(l + TPR * j) * QP + w]), iacc[j]);
      }
#pragma unroll
      for (int j = 0; j < KPT; ++j) s[j] = (float)iacc[j] * qsc * sKs[l + TPR * j];
    } else {
#pragma unroll
      for (int j = 0; j < KPT; ++j) s[j] = 0.f;
#pragma unroll 4
      for (int kk = 0; kk < D; ++kk) {
        const float qv = sQ[r * QP + kk];
#pragma unroll
        for (int j = 0; j < KPT; ++j) s[j] += qv * sK[(l + TPR * j) * QP + kk];
      }
    }
    float mloc = -FL_INF;
#pragma unroll
    for (int j = 0; j < KPT; ++j) {
      const int c = l + TPR * j;
      float sv = s[j] * p.scale_log2;
      if (need_mask) {
        const int key = k0 + c;
        if (key >= len || (p.causal && key > qrow) || (p.window > 0 && key <= qrow - p.window)) sv = -FL_INF;
      }
      s[j] = sv;
      mloc = fl_fmax(mloc, sv);
    }
    mloc = fl_fmax(mloc, FL_SHFL_XOR(mloc, 1));
    mloc = fl_fmax(mloc, FL_SHFL_XOR(mloc, 2));
    const float m_new = fl_fmax(m, mloc);
    const float alpha = (m == -FL_INF) ? 0.f : fl_exp2(m - m_new);
    float psum = 0.f;
#pragma unroll
    for (int j = 0; j < KPT; ++j) {
      const float pj = (s[j] == -FL_INF) ? 0.f : fl_exp2(s[j] - m_new);
      sP[r * (BC + 1) + l + TPR * j] = pj;
      psum += pj;
    }
    psum += FL_SHFL_XOR(psum, 1);
    psum += FL_SHFL_XOR(psum, 2);
    lsum = lsum * alpha + psum;
#pragma unroll
    for (int i = 0; i < DPT; ++i) o[i] *= alpha;
    FL_SYNCWARP();  // the row's four lanes have written its probabilities
    for (int c = 0; c < BC; ++c) {
      const float pc = sP[r * (BC + 1) + c];
#pragma unroll
      for (int i = 0; i < DPT; ++i) o[i] += pc * sV[c * D + l + TPR * i];
    }
    m = m_new;
  }

  if (row_ok) {
    const float inv = lsum > 0.f ? 1.f / lsum : 0.f;
    const long long tok = start + qrow;
#pragma unroll
    for (int i = 0; i < DPT; ++i)
      fl_st((T*)p.o, (tok * p.H + h) * D + l + TPR * i, o[i] * inv);
    if (l == 0) p.lse[(long long)h * p.total + tok] = lsum > 0.f ? (m + fl_log2(lsum)) * FL_LN2 : -FL_INF;
  }
}

// ---------------------------------------------------------------------------
// Backward. A CTA owns BC keys of one query head of one document and walks
// the document's query tiles from the diagonal on. Thread (c, l) accumulates
// dK and dV for key c, dimensions l, l+4, ...; dQ goes to fp32 with atomics.
// ---------------------------------------------------------------------------

template <int D, int BQ, int BC, int NT, typename T>
FL_DEV void fl_bwd(const BwdParams& p) {
  constexpr int TPK = NT / BC;
  static_assert(TPK == 4, "four threads per key");
  constexpr int DPT = D / TPK;
  constexpr int RPT = BQ / TPK;                 // query rows each thread scores
  constexpr int DP = D + 1;
  FL_SMEM_DECL
  float* sK = fl_smem;                          // BC x DP
  float* sV = sK + BC * DP;                     // BC x DP
  float* sQ = sV + BC * DP;                     // BQ x DP
  float* sO = sQ + BQ * DP;                     // BQ x DP (dO)
  float* sP = sO + BQ * DP;                     // BQ x (BC + 1)
  float* sS = sP + BQ * (BC + 1);               // BQ x (BC + 1) (dS)
  float* sL = sS + BQ * (BC + 1);               // BQ: lse in log2 units
  float* sDv = sL + BQ;                         // BQ: rowsum(dO * O)

  const int tid = FL_TID;
  const int c = tid / TPK;
  const int l = tid % TPK;
  const int tile = FL_BIDX;
  const int h = FL_BIDY;
  const int doc = p.tile_doc[tile];
  const int start = p.cu_seqlens[doc];
  const int len = p.cu_seqlens[doc + 1] - start;
  const int k0 = p.tile_k0[tile];
  const int hk = h / (p.H / p.Hk);
  const int key = k0 + c;
  const long long hs = (long long)p.H * D;
  const long long ks = (long long)p.Hk * D;

  for (int idx = tid; idx < BC * D; idx += NT) {
    const int cc = idx / D, d = idx % D;
    const int kk = k0 + cc;
    float kv = 0.f, vv = 0.f;
    if (kk < len) {
      const long long g = (long long)(start + kk) * ks + (long long)hk * D + d;
      kv = fl_ld((const T*)p.k, g);
      vv = fl_ld((const T*)p.v, g);
    }
    sK[cc * DP + d] = kv;
    sV[cc * DP + d] = vv;
  }

  float dk[DPT], dv[DPT];
#pragma unroll
  for (int i = 0; i < DPT; ++i) { dk[i] = 0.f; dv[i] = 0.f; }

  const int q_begin = p.causal ? (k0 / BQ) * BQ : 0;
  // Sliding window: the last query that sees any of these keys is window - 1 past the last.
  const int q_end = p.window > 0 ? fl_imin(len, k0 + BC - 1 + p.window) : len;
  for (int qs = q_begin; qs < q_end; qs += BQ) {
    FL_SYNC();
    for (int idx = tid; idx < BQ * D; idx += NT) {
      const int i = idx / D, d = idx % D;
      const int row = qs + i;
      float qv = 0.f, ov = 0.f;
      if (row < len) {
        const long long g = (long long)(start + row) * hs + (long long)h * D + d;
        qv = fl_ld((const T*)p.q, g);
        ov = fl_ld((const T*)p.dout, g);
      }
      sQ[i * DP + d] = qv;
      sO[i * DP + d] = ov;
    }
    for (int i = tid; i < BQ; i += NT) {
      const int row = qs + i;
      const bool ok = row < len;
      sL[i] = ok ? p.lse[(long long)h * p.total + start + row] * FL_LOG2E : 0.f;
      sDv[i] = ok ? p.dvec[(long long)h * p.total + start + row] : 0.f;
    }
    FL_SYNC();

    const bool need_mask = (p.causal && qs < k0 + BC) || (qs + BQ > len) || (k0 + BC > len) ||
                           (p.window > 0 && qs + BQ - p.window > k0);
#pragma unroll
    for (int j = 0; j < RPT; ++j) {
      const int i = l + TPK * j;
      const int row = qs + i;
      float sdot = 0.f, dp = 0.f;
#pragma unroll 4
      for (int kk = 0; kk < D; ++kk) {
        sdot += sQ[i * DP + kk] * sK[c * DP + kk];
        dp += sO[i * DP + kk] * sV[c * DP + kk];
      }
      float pv = fl_exp2(sdot * p.scale_log2 - sL[i]);
      if (need_mask && (row >= len || key >= len || (p.causal && key > row) ||
                        (p.window > 0 && key <= row - p.window))) pv = 0.f;
      sP[i * (BC + 1) + c] = pv;
      sS[i * (BC + 1) + c] = pv * (dp - sDv[i]);
    }
    FL_SYNC();

    for (int i = 0; i < BQ; ++i) {
      const float pv = sP[i * (BC + 1) + c];
      const float ds = sS[i * (BC + 1) + c];
#pragma unroll
      for (int ii = 0; ii < DPT; ++ii) {
        dv[ii] += pv * sO[i * DP + l + TPK * ii];
        dk[ii] += ds * sQ[i * DP + l + TPK * ii];
      }
    }
    for (int idx = tid; idx < BQ * D; idx += NT) {
      const int i = idx / D, d = idx % D;
      const int row = qs + i;
      if (row < len) {
        float acc = 0.f;
        for (int cc = 0; cc < BC; ++cc) acc += sS[i * (BC + 1) + cc] * sK[cc * DP + d];
        FL_ATOMIC_ADD(&p.dq[(long long)(start + row) * hs + (long long)h * D + d], acc * p.scale);
      }
    }
  }

  if (key < len) {
    const long long g = (long long)(start + key) * hs + (long long)h * D;
#pragma unroll
    for (int ii = 0; ii < DPT; ++ii) {
      p.dk[g + l + TPK * ii] = dk[ii] * p.scale;
      p.dv[g + l + TPK * ii] = dv[ii];
    }
  }
}

// ---------------------------------------------------------------------------
// Canon + RoPE forward. One thread per (token, q|k|v, head, i < D/2): the
// depthwise 3-tap causal convolution of channels i and i + D/2 (zero across
// the document boundary), then the rotary embedding of the pair, with the
// position counted from the document's start. Reads the fused qkv once and
// writes q, k and v once.
// ---------------------------------------------------------------------------

template <typename T>
FL_DEV void fl_canon(const CanonParams& p) {
  const int half = p.D / 2;
  const long long hd = (long long)p.H * p.D;
  const long long n = (long long)p.total * 3 * p.H * half;
  for (long long idx = FL_GTID; idx < n; idx += FL_GSTRIDE) {
    const int i = (int)(idx % half);
    long long rest = idx / half;
    const int h = (int)(rest % p.H);
    rest /= p.H;
    const int which = (int)(rest % 3);
    const long long t = rest / 3;
    const long long ds = p.doc_start[t];
    float out[2];
    for (int side = 0; side < 2; ++side) {
      const long long ch = (long long)h * p.D + i + side * half;
      const float* w = p.weight + ((long long)which * hd + ch) * 3;
      const float x0 = fl_ld((const T*)p.qkv, (t * 3 + which) * hd + ch);
      float y = p.residual ? x0 : 0.f;
      y += w[0] * x0;
      if (t - 1 >= ds) y += w[1] * fl_ld((const T*)p.qkv, ((t - 1) * 3 + which) * hd + ch);
      if (t - 2 >= ds) y += w[2] * fl_ld((const T*)p.qkv, ((t - 2) * 3 + which) * hd + ch);
      out[side] = y;
    }
    float a = out[0], b = out[1];
    if (p.rope && which < 2) {
      const float inv = fl_exp2(-(2.f * (float)i / (float)p.D) * p.rope_log2_base);
      float sn, cs;
      fl_sincos((float)(t - ds) * inv, &sn, &cs);
      const float a2 = a * cs - b * sn;
      const float b2 = b * cs + a * sn;
      a = a2;
      b = b2;
    }
    T* dst = (T*)(which == 0 ? p.q : which == 1 ? p.k : p.v);
    const long long base = (t * p.H + h) * p.D;
    fl_st(dst, base + i, a);
    fl_st(dst, base + i + half, b);
  }
}

// ---------------------------------------------------------------------------
// Entry points. Tile shapes per head dimension (the host's KERNEL_CONFIGS
// repeats them, with the shared memory each needs):
//   forward  d32: 64x32, 256 threads; d64: 64x32, 256; d128: 32x16, 128
//   backward d32: 32x32, 128 threads; d64: 32x32, 128; d128: 16x16, 64
// ---------------------------------------------------------------------------

#define FL_FWD(D, BR, BC, NT)                                                                     \
  FL_GLOBAL void fl_fwd_d##D##_f16(FwdParams p) { fl_fwd<D, BR, BC, NT, fl_half, false>(p); }     \
  FL_GLOBAL void fl_fwd_d##D##_f32(FwdParams p) { fl_fwd<D, BR, BC, NT, float, false>(p); }       \
  FL_GLOBAL void fl_fwd_d##D##_f16_i8(FwdParams p) { fl_fwd<D, BR, BC, NT, fl_half, true>(p); }   \
  FL_GLOBAL void fl_fwd_d##D##_f32_i8(FwdParams p) { fl_fwd<D, BR, BC, NT, float, true>(p); }

#define FL_BWD(D, BQ, BC, NT)                                                                     \
  FL_GLOBAL void fl_bwd_d##D##_f16(BwdParams p) { fl_bwd<D, BQ, BC, NT, fl_half>(p); }            \
  FL_GLOBAL void fl_bwd_d##D##_f32(BwdParams p) { fl_bwd<D, BQ, BC, NT, float>(p); }

FL_FWD(32, 64, 32, 256)
FL_FWD(64, 64, 32, 256)
FL_FWD(128, 32, 16, 128)
FL_BWD(32, 32, 32, 128)
FL_BWD(64, 32, 32, 128)
FL_BWD(128, 16, 16, 64)

FL_GLOBAL void fl_canon_f16(CanonParams p) { fl_canon<fl_half>(p); }
FL_GLOBAL void fl_canon_f32(CanonParams p) { fl_canon<float>(p); }
