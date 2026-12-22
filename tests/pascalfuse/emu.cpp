// emu.cpp -- run csrc/pascalfuse.cu on a CPU, for the tests (the shim of
// tests/flashlegacy/emu.cpp, cut down to what pascalfuse.cu uses).
//
// Every CUDA thread of a block is an OS thread; __syncthreads is a barrier
// over the block and the warp shuffle a barrier over the 32 threads of the
// warp. Blocks run one after another. Shared memory has a guard region
// behind it; emu_launch returns -1 when a kernel wrote past its size.
#include <algorithm>
#include <barrier>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <memory>
#include <thread>
#include <vector>

#define PK_EMU 1

struct PkBlock {
  std::barrier<>* block;
  std::vector<std::unique_ptr<std::barrier<>>> warps;
  std::vector<float> xch;
};

thread_local int pk_tid_, pk_bidx_, pk_bdim_, pk_gdimx_;
thread_local float* pk_smem_ptr;
thread_local PkBlock* pk_blk;

static inline float pk_shfl_xor(float v, int m) {
  auto& warp = *pk_blk->warps[pk_tid_ / 32];
  pk_blk->xch[pk_tid_] = v;
  warp.arrive_and_wait();
  const float r = pk_blk->xch[(pk_tid_ / 32) * 32 + ((pk_tid_ % 32) ^ m)];
  warp.arrive_and_wait();
  return r;
}

#define PK_DEV static inline
#define PK_GLOBAL extern "C"
#define PK_SMEM_DECL float* pk_smem = pk_smem_ptr;
#define PK_SYNC() pk_blk->block->arrive_and_wait()
#define PK_SHFL_XOR(v, m) pk_shfl_xor((v), (m))
#define PK_TID pk_tid_
#define PK_NT pk_bdim_
#define PK_BIDX pk_bidx_
#define PK_GSTRIDE ((long long)pk_gdimx_ * pk_bdim_)
#define PK_GTID ((long long)pk_bidx_ * pk_bdim_ + pk_tid_)
#define PK_INF INFINITY
static inline float pk_exp(float x) { return std::exp(x); }
static inline float pk_log(float x) { return std::log(x); }
static inline float pk_rsqrt(float x) { return 1.f / std::sqrt(x); }
#include <math.h>

#include "../../src/hypernix/pascalfuse/csrc/pascalfuse.cu"

extern "C" {

int emu_launch(void* fn, int gx, int threads, int smem_bytes, const PkParams* params) {
  constexpr int GUARD = 4096;
  const unsigned char POISON = 0xA5;
  for (int bx = 0; bx < gx; ++bx) {
    std::vector<unsigned char> smem(smem_bytes + GUARD, POISON);
    std::barrier<> block(threads);
    PkBlock blk;
    blk.block = &block;
    for (int w = 0; w < (threads + 31) / 32; ++w)
      blk.warps.push_back(std::make_unique<std::barrier<>>(std::min(32, threads - w * 32)));
    blk.xch.assign(threads, 0.f);
    std::vector<std::thread> pool;
    pool.reserve(threads);
    for (int t = 0; t < threads; ++t) {
      pool.emplace_back([&, t] {
        pk_tid_ = t; pk_bidx_ = bx; pk_bdim_ = threads; pk_gdimx_ = gx;
        pk_smem_ptr = reinterpret_cast<float*>(smem.data());
        pk_blk = &blk;
        reinterpret_cast<void (*)(PkParams)>(fn)(*params);
      });
    }
    for (auto& th : pool) th.join();
    for (int i = 0; i < GUARD; ++i)
      if (smem[smem_bytes + i] != POISON) return -1;
  }
  return 0;
}

int emu_layout(long long* out) {
  out[0] = (long long)offsetof(PkParams, p);
  out[1] = (long long)offsetof(PkParams, f);
  out[2] = (long long)offsetof(PkParams, i);
  out[3] = (long long)sizeof(PkParams);
  return 4;
}

}  // extern "C"
