#pragma once
// Loaded models: one llama-server per model, from the engine the user picked.

#include "context.hpp"
#include "engines.hpp"
#include "library.hpp"

#include <atomic>
#include <deque>
#include <map>
#include <memory>
#include <mutex>
#include <thread>

namespace hnxlab {

struct LoadParams {
    uint64_t context = 0;             // 0: min(model's, 8192)
    int gpu_layers = -1;              // -1: as many as fit (999), 0: CPU only
    int threads = 0;                  // 0: the engine decides
    int batch = 0, ubatch = 0;
    std::string flash_attn = "auto";  // on, off, auto
    bool mmap = true, mlock = false;
    int parallel = 1;
    std::string cache_type_k, cache_type_v;   // f16, q8_0, q4_0...
    bool embedding = false;           // serve /v1/embeddings (a retrieval model)
    std::string pooling;              // mean, cls, last (embeddings)
    std::string mmproj;               // a vision projector
    int seed = -1;
    std::string reasoning_format;     // none, deepseek...
    std::string draft;                // speculative decoding: a small model with the same vocabulary
    int draft_gpu_layers = -1;        // -1: as many as fit
    int draft_max = 0;                // tokens drafted per step; 0: the engine's default
    std::vector<std::string> extra;   // passed through as they are
    static LoadParams from_json(const json &j);
    json to_json() const;
};

// The Strife server command line (python -m hypernix.strife.server) for *params*.
std::vector<std::string> strife_args(const fs::path &python, const std::string &model, const std::string &alias,
                                     int port, const LoadParams &params);

// The llama-server command line for *params* on an engine with *capabilities*.
std::vector<std::string> server_args(const fs::path &server, const std::string &model, const std::string &alias,
                                     int port, const LoadParams &params, const json &capabilities);

class Runtimes {
public:
    Runtimes(Context &ctx, Engines &engines, Library &library);
    ~Runtimes();

    // {model, engine?, alias?, params?, ttl? (minutes idle before unloading; 0: never), jit?}.
    // Parameters are the global load defaults, then the model's own saved ones, then *params*.
    // A JIT load (jit: true, what chat and the API do for a model nobody loaded) gets the
    // jit_ttl_minutes setting as its TTL and, with jit_auto_evict, unloads the previous JIT model.
    // Returns the runtime record (state "loading").
    json load(const json &args);
    // load(), then waits until it serves or fails.
    json load_and_wait(const json &args, int timeout_ms = 600000);
    void unload(const std::string &id);
    void unload_all();
    json list() const;
    json get(const std::string &id) const;
    json logs(const std::string &id, size_t last = 400) const;
    // The runtime serving *model* (an id, alias or model path), or "".
    std::string find(const std::string &model) const;
    // The runtime serving *model* for embeddings (started with --embeddings), or "".
    std::string find_embedding(const std::string &model) const;
    std::string base_url(const std::string &id) const;

    // Saved load settings for one model (LM Studio's per-model defaults): {model} -> params.
    json model_defaults(const std::string &model) const;
    // The model's path and the cleaned settings to save for it ({model, params}; params null clears).
    // The caller persists them under settings.model_defaults.
    json set_model_defaults(const std::string &model, const json &params);

    // Unload what has been idle past its TTL; called once a second by the reaper.
    void reap();

private:
    struct Instance {
        json record;
        std::unique_ptr<Process> process;
        std::deque<std::string> log;
    };
    Context &ctx_;
    Engines &engines_;
    Library &library_;
    mutable std::mutex mu_;
    std::map<std::string, std::shared_ptr<Instance>> instances_;
    std::vector<std::thread> watchers_;
    std::thread reaper_;
    std::atomic<bool> stop_{false};
    void touch(const std::string &id) const;
    void set(const std::string &id, const json &patch);
    void watch(std::shared_ptr<Instance> inst);
};

}  // namespace hnxlab
