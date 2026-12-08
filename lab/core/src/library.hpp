#pragma once
// The models on this machine: every GGUF under the model folders, with what each one is.

#include "context.hpp"
#include "gguf.hpp"

#include <map>
#include <mutex>

namespace hnxlab {

class Library {
public:
    explicit Library(Context &ctx) : ctx_(ctx) {}

    // Every model (a shard set counts once), newest first.
    json list();
    // One model's header, sizes and what it needs at *context* tokens.
    json info(const std::string &path, uint64_t context = 0);
    void remove(const std::string &path);
    json folders() const;
    void add_folder(const std::string &path);
    void remove_folder(const std::string &path);
    // Finds a model by id (its path), file name, or "repo" name.
    std::string resolve(const std::string &name);

private:
    Context &ctx_;
    std::mutex mu_;
    std::map<std::string, std::pair<int64_t, json>> cache_;   // path -> (mtime, info)
    json describe(const fs::path &path, const fs::path &root);
};

}  // namespace hnxlab
