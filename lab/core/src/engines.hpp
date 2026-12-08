#pragma once
// Engines: any llama.cpp (or fork) that builds a llama-server, from a GitHub URL or a folder.

#include "context.hpp"
#include "process.hpp"

#include <map>
#include <memory>
#include <mutex>
#include <thread>

namespace hnxlab {

struct EngineSource {
    enum Kind { Git, Folder, Strife } kind = Folder;
    std::string url;       // Git: the clone URL
    std::string ref;       // Git: a branch, tag or commit ("" = default branch)
    fs::path path;         // Folder; Strife: the Python that has the hypernix package
};

// "https://github.com/ikawrakow/ik_llama.cpp", ".../tree/b6000", "...git#main", "git@...", a folder,
// or "strife" / "strife:/path/to/python": HyperNix's own GGUF runtime (python -m hypernix.strife.server),
// which runs what no llama.cpp does, such as hnx0xv4 on any machine.
EngineSource parse_engine_source(const std::string &source);

// The llama-server (or older "server") binary under *dir*, searched a few levels deep.
std::optional<fs::path> find_server_binary(const fs::path &dir);

// CMake options for a backend: cpu, cuda, vulkan, metal, hip, sycl, opencl.
std::vector<std::string> backend_flags(const std::string &backend);

class Engines {
public:
    explicit Engines(Context &ctx);
    ~Engines();

    json list() const;
    json get(const std::string &id) const;
    // Starts cloning/building in the background; returns the engine record.
    json add(const json &args);
    json rebuild(const std::string &id);
    json update(const std::string &id);      // git pull, then rebuild
    void remove(const std::string &id);
    void set_default(const std::string &id);
    std::string default_id() const;
    // The llama-server of an engine ("" = the default); throws when it is not ready.
    fs::path server_binary(const std::string &id) const;
    json probe(const std::string &id);
    void cancel(const std::string &id);

private:
    Context &ctx_;
    mutable std::mutex mu_;
    json engines_ = json::array();
    std::string default_;
    std::map<std::string, std::thread> jobs_;
    std::map<std::string, std::shared_ptr<std::atomic<bool>>> cancels_;

    fs::path registry() const { return ctx_.engines_dir() / "engines.json"; }
    void save();
    void set(const std::string &id, const json &patch);
    void log(const std::string &id, const std::string &line);
    bool run_step(const std::string &id, const std::vector<std::string> &argv, const fs::path &cwd);
    void build(const std::string &id);
    void start(const std::string &id, std::function<void()> work);
};

}  // namespace hnxlab
