#pragma once
// Reads a GGUF file's header: metadata and tensor shapes, never the weights.

#include "util.hpp"

namespace hnxlab {

struct GgufInfo {
    std::string architecture;
    std::string name;
    uint32_t version = 0;
    uint64_t tensor_count = 0;
    uint64_t parameters = 0;          // elements over all tensors
    uint64_t context_length = 0;
    uint64_t block_count = 0;
    uint64_t embedding_length = 0;
    uint64_t head_count = 0;
    uint64_t head_count_kv = 0;
    uint64_t key_length = 0;          // per-head key width, when the file says
    uint64_t value_length = 0;
    uint64_t vocab_size = 0;
    uint32_t file_type = 0;
    std::string chat_template;
    bool has_vision = false;          // an mmproj / clip projector
    json metadata;                    // every scalar key; arrays as {"array": n}
    json to_json() const;
};

// Throws LabError for a file that is not GGUF.
GgufInfo read_gguf(const fs::path &path);

// The memory a model needs at *context* tokens: weights (file sizes) plus an f16 KV cache.
struct MemoryEstimate {
    uint64_t weights = 0;
    uint64_t kv_cache = 0;
    uint64_t total() const { return weights + kv_cache; }
};
MemoryEstimate estimate_memory(const GgufInfo &info, uint64_t file_bytes, uint64_t context);

}  // namespace hnxlab
