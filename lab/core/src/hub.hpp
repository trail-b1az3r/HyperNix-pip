#pragma once
// The Hugging Face hub: search GGUF models, list a repo's files, download them.

#include "context.hpp"
#include "http.hpp"

#include <map>
#include <memory>
#include <mutex>
#include <thread>

namespace hnxlab {

class Hub {
public:
    explicit Hub(Context &ctx);
    ~Hub();

    // {query, sort: downloads|likes|trending|recent, limit, author}
    json search(const json &args) const;
    // A repo's GGUF files grouped into models (shards together), with quant, size and fit.
    json files(const std::string &repo) const;
    json readme(const std::string &repo) const;

    // {repo, file} or {repo, files: [...]} (shards); returns the download record.
    json download(const json &args);
    json downloads() const;
    void cancel(const std::string &id);
    void clear_finished();

    std::string endpoint() const;

private:
    Context &ctx_;
    mutable std::mutex mu_;
    json downloads_ = json::array();
    std::map<std::string, std::thread> jobs_;
    std::map<std::string, std::shared_ptr<std::atomic<bool>>> cancels_;
    HttpOptions options() const;
    void set(const std::string &id, const json &patch);
};

}  // namespace hnxlab
