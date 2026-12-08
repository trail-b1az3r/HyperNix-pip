#pragma once
// HTTP through libcurl: JSON requests, server-sent-event streams, resumable downloads.

#include "util.hpp"

#include <atomic>
#include <functional>
#include <map>
#include <string>

namespace hnxlab {

struct HttpResponse {
    long status = 0;
    std::string body;
    std::map<std::string, std::string> headers;  // lower-case names
};

struct HttpOptions {
    std::map<std::string, std::string> headers;
    long timeout_ms = 60000;          // 0: none
    long connect_timeout_ms = 10000;
    const std::atomic<bool> *cancel = nullptr;
};

HttpResponse http_request(const std::string &method, const std::string &url, const std::string &body,
                          const HttpOptions &opts = {});
json http_json(const std::string &method, const std::string &url, const json &body = nullptr,
               const HttpOptions &opts = {});

// Parses "data: ..." lines of an event stream and calls on_data for each payload
// (without the "data: " prefix). Returns the HTTP status.
long http_sse(const std::string &url, const std::string &body, const HttpOptions &opts,
              const std::function<void(const std::string &data)> &on_data);

// Streams the raw response body to on_chunk (a proxy); returns the status and headers.
HttpResponse http_stream_raw(const std::string &method, const std::string &url, const std::string &body,
                             const HttpOptions &opts,
                             const std::function<bool(const char *data, size_t n)> &on_chunk);

// Downloads url to dest (via dest.part, resumed if it exists). progress(done, total).
void http_download(const std::string &url, const fs::path &dest, const HttpOptions &opts,
                   const std::function<void(uint64_t done, uint64_t total)> &progress);

// Incremental SSE parser, for callers that receive bytes themselves.
class SseParser {
public:
    explicit SseParser(std::function<void(const std::string &)> on_data) : on_data_(std::move(on_data)) {}
    void feed(const char *data, size_t n);
private:
    std::string buf_;
    std::function<void(const std::string &)> on_data_;
};

}  // namespace hnxlab
