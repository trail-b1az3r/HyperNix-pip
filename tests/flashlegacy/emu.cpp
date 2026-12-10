// emu.cpp -- run csrc/flashlegacy.cu on a CPU, for the tests.
//
// Every CUDA thread of a block is an OS thread; __syncthreads is a barrier
// over the block, __syncwarp and the warp shuffles a barrier over the 32
// threads of the warp, atomicAdd a std::atomic_ref. Blocks run one after
// another. It is slow and exists to execute the kernels' own source, so the
// tests compare what the GPU code computes, not a re-implementation of it.
//
// Shared memory is allocated with a guard region behind it; emu_launch
// returns -1 when a kernel wrote past the size the host asked for.
#include <algorithm>
#include <atomic>
#include <barrier>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <thread>
#include <vector>

#define FL_EMU 1

struct FlBlock {
  std::barrier<>* block;
  std::vector<std::unique_ptr<std::barrier<>>> warps;
  std::vector<float> xch;
  int tid_count;
};

thread_local int fl_tid_, fl_bidx_, fl_bidy_, fl_bdim_, fl_gdimx_;
thread_local float* fl_smem_ptr;
thread_local FlBlock* fl_blk;

static inline std::barrier<>& fl_warp() { return *fl_blk->warps[fl_tid_ / 32]; }
static inline float fl_shfl_xor(float v, int m) {
  fl_blk->xch[fl_tid_] = v;
  fl_warp().arrive_and_wait();
  const int partner = (fl_tid_ / 32) * 32 + ((fl_tid_ % 32) ^ m);
  const float r = fl_blk->xch[partner];
  fl_warp().arrive_and_wait();
  return r;
}

#define FL_DEV static inline
#define FL_GLOBAL extern "C"
#define FL_SMEM_DECL float* fl_smem = fl_smem_ptr;
#define FL_SYNC() fl_blk->block->arrive_and_wait()
#define FL_SYNCWARP() fl_warp().arrive_and_wait()
#define FL_SHFL_XOR(v, m) fl_shfl_xor((v), (m))
#define FL_ATOMIC_ADD(p, v) std::atomic_ref<float>(*(p)).fetch_add(v)
#define FL_TID fl_tid_
#define FL_BIDX fl_bidx_
#define FL_BIDY fl_bidy_
#define FL_GSTRIDE ((long long)fl_gdimx_ * fl_bdim_)
#define FL_GTID ((long long)fl_bidx_ * fl_bdim_ + fl_tid_)
#define FL_INF INFINITY

// IEEE 754 binary16 <-> binary32, round to nearest even, in plain C++: no
// _Float16, which older compilers (clang 14 on x86) do not support.
static inline float fl_h2f(unsigned short h) {
  const unsigned sign = (unsigned)(h & 0x8000u) << 16;
  const unsigned exp = (h >> 10) & 0x1fu, man = h & 0x3ffu;
  unsigned bits;
  if (exp == 0x1fu) {
    bits = sign | 0x7f800000u | (man << 13);                 // inf / nan
  } else if (exp != 0) {
    bits = sign | ((exp + 112u) << 23) | (man << 13);        // normal
  } else if (man == 0) {
    bits = sign;                                             // zero
  } else {                                                   // subnormal
    unsigned e = 113u, m = man;
    while (!(m & 0x400u)) { m <<= 1; --e; }
    bits = sign | (e << 23) | ((m & 0x3ffu) << 13);
  }
  float f; std::memcpy(&f, &bits, 4); return f;
}
static inline unsigned short fl_f2h(float f) {
  unsigned x; std::memcpy(&x, &f, 4);
  const unsigned short sign = (unsigned short)((x >> 16) & 0x8000u);
  const unsigned absx = x & 0x7fffffffu;
  if (absx >= 0x7f800000u) {                                 // inf / nan
    return (unsigned short)(sign | 0x7c00u | (absx > 0x7f800000u ? 0x200u | ((absx >> 13) & 0x3ffu) : 0u));
  }
  if (absx >= 0x477ff000u) return (unsigned short)(sign | 0x7c00u);   // rounds past 65504: inf
  if (absx < 0x38800000u) {                                  // below the smallest normal half
    if (absx < 0x33000000u) return sign;                     // below half the smallest subnormal: 0
    const unsigned e = absx >> 23, m = (absx & 0x7fffffu) | 0x800000u;
    const unsigned shift = 126u - e;                         // 14..24
    unsigned r = m >> shift;
    const unsigned rem = m & ((1u << shift) - 1u), half = 1u << (shift - 1u);
    if (rem > half || (rem == half && (r & 1u))) ++r;
    return (unsigned short)(sign | r);
  }
  unsigned r = (absx - 0x38000000u) >> 13;                    // rebias the exponent
  const unsigned rem = absx & 0x1fffu;
  if (rem > 0x1000u || (rem == 0x1000u && (r & 1u))) ++r;     // ties to even; a carry moves the exponent
  return (unsigned short)(sign | r);
}
static inline int fl_dp4a(int a, int b, int c) {
  for (int i = 0; i < 4; ++i) c += (int)(int8_t)(a >> (8 * i)) * (int)(int8_t)(b >> (8 * i));
  return c;
}
static inline float fl_exp2(float x) { return std::exp2(x); }
static inline float fl_log2(float x) { return std::log2(x); }
static inline void fl_sincos(float x, float* s, float* c) { *s = std::sin(x); *c = std::cos(x); }
static inline int fl_f2i(float x) { int i; std::memcpy(&i, &x, 4); return i; }
static inline float fl_i2f(int i) { float x; std::memcpy(&x, &i, 4); return x; }

#include "../../src/hypernix/flashlegacy/csrc/flashlegacy.cu"

extern "C" {

int emu_launch(void* fn, int kind, int gx, int gy, int threads, int smem_bytes, const void* params) {
  constexpr int GUARD = 4096;
  const unsigned char POISON = 0xA5;
  for (int by = 0; by < gy; ++by) {
    for (int bx = 0; bx < gx; ++bx) {
      std::vector<unsigned char> smem(smem_bytes + GUARD, POISON);
      std::barrier<> block(threads);
      FlBlock blk;
      blk.block = &block;
      for (int w = 0; w < (threads + 31) / 32; ++w)
        blk.warps.push_back(std::make_unique<std::barrier<>>(std::min(32, threads - w * 32)));
      blk.xch.assign(threads, 0.f);
      blk.tid_count = threads;
      std::vector<std::thread> pool;
      pool.reserve(threads);
      for (int t = 0; t < threads; ++t) {
        pool.emplace_back([&, t] {
          fl_tid_ = t; fl_bidx_ = bx; fl_bidy_ = by; fl_bdim_ = threads; fl_gdimx_ = gx;
          fl_smem_ptr = reinterpret_cast<float*>(smem.data());
          fl_blk = &blk;
          if (kind == 0) reinterpret_cast<void (*)(FwdParams)>(fn)(*static_cast<const FwdParams*>(params));
          else if (kind == 1) reinterpret_cast<void (*)(BwdParams)>(fn)(*static_cast<const BwdParams*>(params));
          else reinterpret_cast<void (*)(CanonParams)>(fn)(*static_cast<const CanonParams*>(params));
        });
      }
      for (auto& th : pool) th.join();
      for (int i = 0; i < GUARD; ++i)
        if (smem[smem_bytes + i] != POISON) return -1;
    }
  }
  return 0;
}

// Field offsets and sizes, for the test that the ctypes mirrors agree.
int emu_layout(int kind, long long* out) {
#define OFF(S, f) out[n++] = (long long)offsetof(S, f)
  int n = 0;
  if (kind == 0) {
    OFF(FwdParams, q); OFF(FwdParams, k); OFF(FwdParams, v); OFF(FwdParams, o); OFF(FwdParams, lse);
    OFF(FwdParams, cu_seqlens); OFF(FwdParams, tile_doc); OFF(FwdParams, tile_q0);
    OFF(FwdParams, q_scale); OFF(FwdParams, k_scale); OFF(FwdParams, scale_log2); OFF(FwdParams, H);
    OFF(FwdParams, Hk); OFF(FwdParams, total); OFF(FwdParams, causal); OFF(FwdParams, window);
    out[n++] = (long long)sizeof(FwdParams);
  } else if (kind == 1) {
    OFF(BwdParams, q); OFF(BwdParams, k); OFF(BwdParams, v); OFF(BwdParams, dout); OFF(BwdParams, lse);
    OFF(BwdParams, dvec); OFF(BwdParams, dq); OFF(BwdParams, dk); OFF(BwdParams, dv);
    OFF(BwdParams, cu_seqlens); OFF(BwdParams, tile_doc); OFF(BwdParams, tile_k0); OFF(BwdParams, scale);
    OFF(BwdParams, scale_log2); OFF(BwdParams, H); OFF(BwdParams, Hk); OFF(BwdParams, total);
    OFF(BwdParams, causal); OFF(BwdParams, window); OFF(BwdParams, pad_);
    out[n++] = (long long)sizeof(BwdParams);
  } else {
    OFF(CanonParams, qkv); OFF(CanonParams, weight); OFF(CanonParams, doc_start); OFF(CanonParams, q);
    OFF(CanonParams, k); OFF(CanonParams, v); OFF(CanonParams, pad_ptr_); OFF(CanonParams, rope_log2_base);
    OFF(CanonParams, total); OFF(CanonParams, H); OFF(CanonParams, D); OFF(CanonParams, residual);
    OFF(CanonParams, rope);
    out[n++] = (long long)sizeof(CanonParams);
  }
#undef OFF
  return n;
}

}  // extern "C"
