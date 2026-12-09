#pragma once
// The local API: one OpenAI-compatible endpoint for every loaded model (and Anthropic's Messages
// API on top of it), with API keys and a request log.

#include "context.hpp"
#include "runtime.hpp"

#include <atomic>
#include <deque>
#include <map>
#include <mutex>
#include <thread>

namespace hnxlab {

struct HttpRequest {
    std::string method, path, query, body, client;
    std::map<std::string, std::string> headers;   // lower-case names
};

// Parses one request from *raw* (headers and the body so far). Returns false while incomplete.
bool parse_http_request(const std::string &raw, HttpRequest &out, size_t &consumed);

class Gateway {
public:
    Gateway(Context &ctx, Runtimes &runtimes, Library &library)
        : ctx_(ctx), runtimes_(runtimes), library_(library) {}
    ~Gateway();

    json start(const json &args);     // {host?, port?, cors?, require_key?}
    void stop();
    json status() const;

    json keys() const;
    json create_key(const json &args);  // {name, rate_per_minute?, models?}: the key is shown once
    void revoke_key(int64_t id);
    json log(int limit = 200) const;
    json usage() const;                 // totals per key and model

    // Checks an Authorization header; returns the key's name ("" when no key is needed) or throws.
    std::string authorize(const std::string &header, const std::string &model);

private:
    Context &ctx_;
    Runtimes &runtimes_;
    Library &library_;
    mutable std::mutex mu_;
    int listen_fd_ = -1;
    std::atomic<bool> running_{false};
    std::atomic<int> active_{0};
    std::thread acceptor_;
    json config_ = json::object();
    std::map<std::string, std::deque<int64_t>> recent_;   // key hash -> request times (rate limits)

    void serve(int fd, std::string client);
    void handle(int fd, const HttpRequest &req);
    void proxy(int fd, const HttpRequest &req, const std::string &key_name, int64_t t0);
    void messages(int fd, const HttpRequest &req, const std::string &key_name, int64_t t0);
    // The runtime a request's model names (loaded on demand when allowed); throws HttpError.
    json runtime_for(json &body, bool embeddings);
    void log_request(const HttpRequest &req, int64_t t0, const std::string &key, const std::string &model, long status,
                     int64_t prompt_tokens, int64_t completion_tokens);
    bool cors() const;
};

}  // namespace hnxlab
