#include "http.hpp"

#include <curl/curl.h>

#include <cstdio>
#include <mutex>

namespace hnxlab {

namespace {

struct CurlInit {
    CurlInit() { curl_global_init(CURL_GLOBAL_DEFAULT); }
    ~CurlInit() { curl_global_cleanup(); }
};

void ensure_init() {
    static CurlInit init;
    (void)init;
}

struct Ctx {
    std::function<bool(const char *, size_t)> on_chunk;
    std::string *body = nullptr;
    std::map<std::string, std::string> *headers = nullptr;
    const std::atomic<bool> *cancel = nullptr;
};

size_t write_cb(char *ptr, size_t size, size_t nmemb, void *userdata) {
    auto *ctx = static_cast<Ctx *>(userdata);
    size_t n = size * nmemb;
    if (ctx->cancel && ctx->cancel->load()) return 0;
    if (ctx->on_chunk) return ctx->on_chunk(ptr, n) ? n : 0;
    if (ctx->body) ctx->body->append(ptr, n);
    return n;
}

size_t header_cb(char *buf, size_t size, size_t nitems, void *userdata) {
    auto *ctx = static_cast<Ctx *>(userdata);
    size_t n = size * nitems;
    std::string line(buf, n);
    auto colon = line.find(':');
    if (ctx->headers && colon != std::string::npos)
        (*ctx->headers)[lower(trim(line.substr(0, colon)))] = trim(line.substr(colon + 1));
    return n;
}

int xfer_cb(void *userdata, curl_off_t, curl_off_t, curl_off_t, curl_off_t) {
    auto *ctx = static_cast<Ctx *>(userdata);
    return (ctx->cancel && ctx->cancel->load()) ? 1 : 0;
}

CURL *prepare(const std::string &method, const std::string &url, const std::string &body, const HttpOptions &opts,
              curl_slist **list, Ctx &ctx) {
    ensure_init();
    CURL *c = curl_easy_init();
    if (!c) throw LabError("curl init failed");
    curl_easy_setopt(c, CURLOPT_URL, url.c_str());
    curl_easy_setopt(c, CURLOPT_FOLLOWLOCATION, 1L);
    curl_easy_setopt(c, CURLOPT_USERAGENT, "HyperNixLab/0.1");
    curl_easy_setopt(c, CURLOPT_NOSIGNAL, 1L);
    curl_easy_setopt(c, CURLOPT_CONNECTTIMEOUT_MS, opts.connect_timeout_ms);
    if (opts.timeout_ms > 0) curl_easy_setopt(c, CURLOPT_TIMEOUT_MS, opts.timeout_ms);
    if (method == "POST" || method == "PUT" || method == "PATCH" || method == "DELETE") {
        curl_easy_setopt(c, CURLOPT_CUSTOMREQUEST, method.c_str());
        curl_easy_setopt(c, CURLOPT_POSTFIELDS, body.c_str());
        curl_easy_setopt(c, CURLOPT_POSTFIELDSIZE, static_cast<long>(body.size()));
    } else if (method == "HEAD") {
        curl_easy_setopt(c, CURLOPT_NOBODY, 1L);
    }
    for (const auto &[k, v] : opts.headers) *list = curl_slist_append(*list, (k + ": " + v).c_str());
    if (*list) curl_easy_setopt(c, CURLOPT_HTTPHEADER, *list);
    curl_easy_setopt(c, CURLOPT_WRITEFUNCTION, write_cb);
    curl_easy_setopt(c, CURLOPT_WRITEDATA, &ctx);
    curl_easy_setopt(c, CURLOPT_HEADERFUNCTION, header_cb);
    curl_easy_setopt(c, CURLOPT_HEADERDATA, &ctx);
    curl_easy_setopt(c, CURLOPT_NOPROGRESS, 0L);
    curl_easy_setopt(c, CURLOPT_XFERINFOFUNCTION, xfer_cb);
    curl_easy_setopt(c, CURLOPT_XFERINFODATA, &ctx);
    return c;
}

HttpResponse perform(CURL *c, curl_slist *list, HttpResponse &resp, const HttpOptions &opts) {
    CURLcode rc = curl_easy_perform(c);
    curl_easy_getinfo(c, CURLINFO_RESPONSE_CODE, &resp.status);
    curl_slist_free_all(list);
    curl_easy_cleanup(c);
    if (rc != CURLE_OK && !(opts.cancel && opts.cancel->load()) && rc != CURLE_WRITE_ERROR)
        throw LabError(std::string("network error: ") + curl_easy_strerror(rc));
    return resp;
}

}  // namespace

HttpResponse http_request(const std::string &method, const std::string &url, const std::string &body,
                          const HttpOptions &opts) {
    HttpResponse resp;
    Ctx ctx;
    ctx.body = &resp.body;
    ctx.headers = &resp.headers;
    ctx.cancel = opts.cancel;
    curl_slist *list = nullptr;
    CURL *c = prepare(method, url, body, opts, &list, ctx);
    return perform(c, list, resp, opts);
}

json http_json(const std::string &method, const std::string &url, const json &body, const HttpOptions &opts) {
    HttpOptions o = opts;
    if (!body.is_null()) o.headers["Content-Type"] = "application/json";
    HttpResponse r = http_request(method, url, body.is_null() ? std::string() : body.dump(), o);
    if (r.status < 200 || r.status >= 300) {
        std::string msg = r.body.substr(0, 400);
        try {
            json j = json::parse(r.body);
            if (j.contains("error")) msg = j["error"].is_string() ? j["error"].get<std::string>()
                                                                  : j["error"].value("message", j["error"].dump());
        } catch (...) {
        }
        throw LabError("HTTP " + std::to_string(r.status) + " from " + url + ": " + msg);
    }
    if (r.body.empty()) return json::object();
    try {
        return json::parse(r.body);
    } catch (const std::exception &) {
        throw LabError("not JSON from " + url);
    }
}

void SseParser::feed(const char *data, size_t n) {
    buf_.append(data, n);
    size_t pos;
    while ((pos = buf_.find('\n')) != std::string::npos) {
        std::string line = buf_.substr(0, pos);
        buf_.erase(0, pos + 1);
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (starts_with(line, "data:")) {
            std::string payload = trim(line.substr(5));
            if (!payload.empty()) on_data_(payload);
        }
    }
}

long http_sse(const std::string &url, const std::string &body, const HttpOptions &opts,
              const std::function<void(const std::string &data)> &on_data) {
    SseParser parser(on_data);
    std::string error_body;
    HttpOptions o = opts;
    o.headers["Content-Type"] = "application/json";
    o.headers["Accept"] = "text/event-stream";
    HttpResponse r = http_stream_raw("POST", url, body, o, [&](const char *d, size_t n) {
        parser.feed(d, n);
        if (error_body.size() < 2000) error_body.append(d, n);
        return true;
    });
    if (r.status >= 400) throw LabError("HTTP " + std::to_string(r.status) + ": " + error_body.substr(0, 400));
    return r.status;
}

HttpResponse http_stream_raw(const std::string &method, const std::string &url, const std::string &body,
                             const HttpOptions &opts,
                             const std::function<bool(const char *data, size_t n)> &on_chunk) {
    HttpResponse resp;
    Ctx ctx;
    ctx.on_chunk = on_chunk;
    ctx.headers = &resp.headers;
    ctx.cancel = opts.cancel;
    curl_slist *list = nullptr;
    CURL *c = prepare(method, url, body, opts, &list, ctx);
    return perform(c, list, resp, opts);
}

void http_download(const std::string &url, const fs::path &dest, const HttpOptions &opts,
                   const std::function<void(uint64_t done, uint64_t total)> &progress) {
    fs::create_directories(dest.parent_path());
    fs::path part = dest;
    part += ".part";
    std::error_code ec;
    uint64_t have = fs::exists(part, ec) ? fs::file_size(part, ec) : 0;
    FILE *f = std::fopen(part.c_str(), have ? "ab" : "wb");
    if (!f) throw LabError("cannot write " + part.string());
    uint64_t total = 0, done = have;
    int64_t last = 0;
    HttpOptions o = opts;
    o.timeout_ms = 0;
    if (have) o.headers["Range"] = "bytes=" + std::to_string(have) + "-";
    HttpResponse resp;
    Ctx ctx;
    ctx.headers = &resp.headers;
    ctx.cancel = opts.cancel;
    bool restarted = false;
    ctx.on_chunk = [&](const char *d, size_t n) {
        if (total == 0) {
            auto it = resp.headers.find("content-length");
            uint64_t len = it != resp.headers.end() ? std::stoull(it->second) : 0;
            // A server that ignored the Range header sends the whole file: start over.
            if (have && resp.headers.find("content-range") == resp.headers.end() && !restarted) {
                std::fclose(f);
                f = std::fopen(part.c_str(), "wb");
                done = 0;
                restarted = true;
                total = len;
            } else {
                total = len + have;
            }
        }
        if (std::fwrite(d, 1, n, f) != n) return false;
        done += n;
        int64_t t = now_ms();
        if (progress && t - last > 200) {
            last = t;
            progress(done, total);
        }
        return true;
    };
    curl_slist *list = nullptr;
    CURL *c = prepare("GET", url, "", o, &list, ctx);
    try {
        perform(c, list, resp, o);
    } catch (...) {
        std::fclose(f);
        throw;
    }
    std::fclose(f);
    if (opts.cancel && opts.cancel->load()) throw LabError("cancelled");
    if (resp.status >= 400) {
        if (resp.status == 416 && have) {  // already complete
            fs::rename(part, dest);
            return;
        }
        throw LabError("HTTP " + std::to_string(resp.status) + " downloading " + url +
                       (resp.status == 401 || resp.status == 403 ? " (a gated repo: set a Hugging Face token)" : ""));
    }
    if (progress) progress(done, total ? total : done);
    fs::rename(part, dest);
}

}  // namespace hnxlab
