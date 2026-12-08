#pragma once
// What this machine has: CPU, memory, GPUs.

#include "util.hpp"

namespace hnxlab {

struct Gpu {
    std::string name;
    std::string vendor;     // "nvidia", "amd", "apple", "other"
    uint64_t vram_total = 0;
    uint64_t vram_free = 0;
};

struct Hardware {
    std::string cpu;
    int cores = 0;
    int threads = 0;
    std::vector<std::string> cpu_features;   // avx2, avx512f, neon...
    uint64_t ram_total = 0;
    uint64_t ram_available = 0;
    std::vector<Gpu> gpus;
    std::string os;
    json to_json() const;
    uint64_t vram_free() const;
};

Hardware probe_hardware();

// Where a model of *bytes* fits: "gpu" (fully), "partial", "cpu", or "too-large".
std::string fit_for(const Hardware &hw, uint64_t bytes);

}  // namespace hnxlab
