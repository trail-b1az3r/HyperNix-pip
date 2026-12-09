#include "gateway.hpp"

#include "anthropic.hpp"
#include "http.hpp"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

#include <cstring>
#include <sstream>

namespace hnxlab {

namespace {

const char *reason(int status) {
    switch (status) {
        case 200: return "OK";
        case 204: return "No Content";
        case 400: return "Bad Request";
        case 401: return "Unauthorized";
        case 403: return "Forbidden";
        case 404: return "Not Found";
        case 405: return "Method Not Allowed";
        case 413: return "Payload Too Large";
        case 429: return "Too Many Requests";
        case 500: return "Internal Server Error";
        case 502: return "Bad Gateway";
        case 503: return "Service Unavailable";
        default: return "OK";
    }
}

bool send_all(int fd, const char *data, size_t n) {
    while (n) {
        ssize_t w = ::send(fd, data, n, MSG_NOSIGNAL);
        if (w <= 0) return false;
        data += w;
        n -= static_cast<size_t>(w);
    }
    return true;
}

struct HttpError : LabError {
    int status;
    HttpError(int s, const std::string &m) : LabError(m), status(s) {}
};

}  // namespace

bool parse_http_request(const std::string &raw, HttpRequest &out, size_t &consumed) {
    auto end = raw.find("\r\n\r\n");
    if (end == std::string::npos) return false;
    std::istringstream is(raw.substr(0, end));
    std::string line;
    std::getline(is, line);
    if (!line.empty() && line.back() == '\r') line.pop_back();
    std::istringstream rl(line);
    std::string target, version;
    rl >> out.method >> target >> version;
    if (out.method.empty() || target.empty()) throw HttpError(400, "malformed request line");
    auto q = target.find('?');
    out.path = target.substr(0, q);
    out.query = q == std::string::npos ? "" : target.substr(q + 1);
    out.headers.clear();
    while (std::getline(is, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        auto colon = line.find(':');
        if (colon != std::string::npos) out.headers[lower(trim(line.substr(0, colon)))] = trim(line.substr(colon + 1));
    }
    size_t length = 0;
    auto it = out.headers.find("content-length");
    if (it != out.headers.end()) {
        try { length = std::stoull(it->second); } catch (...) { throw HttpError(400, "bad Content-Length"); }
    }
    if (length > 64u * 1024 * 1024) throw HttpError(413, "request too large");
    if (raw.size() < end + 4 + length) return false;
    out.body = raw.substr(end + 4, length);
    consumed = end + 4 + length;
    return true;
}

Gateway::~Gateway() { stop(); }

json Gateway::start(const json &args) {
    stop();
    json s = ctx_.settings().value("gateway", json::object());
    s.update(args);
    std::string host = s.value("host", "127.0.0.1");
    int port = s.value("port", 4848);
    int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) throw LabError("socket failed");
    int one = 1;
    ::setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(static_cast<uint16_t>(port));
    if (::inet_pton(AF_INET, host.c_str(), &addr.sin_addr) != 1) {
        ::close(fd);
        throw LabError("host must be an IPv4 address (127.0.0.1, or 0.0.0.0 for the network)");
    }
    if (::bind(fd, reinterpret_cast<sockaddr *>(&addr), sizeof addr) != 0 || ::listen(fd, 64) != 0) {
        std::string err = std::strerror(errno);
        ::close(fd);
        throw LabError("cannot listen on " + host + ":" + std::to_string(port) + ": " + err);
    }
    {
        std::lock_guard<std::mutex> lock(mu_);
        listen_fd_ = fd;
        config_ = s;
        config_["host"] = host;
        config_["port"] = port;
    }
    running_ = true;
    acceptor_ = std::thread([this, fd] {
        while (running_) {
            pollfd p{fd, POLLIN, 0};
            if (::poll(&p, 1, 200) <= 0) continue;
            sockaddr_in peer{};
            socklen_t len = sizeof peer;
            int c = ::accept(fd, reinterpret_cast<sockaddr *>(&peer), &len);
            if (c < 0) continue;
            char ip[INET_ADDRSTRLEN] = {0};
            ::inet_ntop(AF_INET, &peer.sin_addr, ip, sizeof ip);
            int nodelay = 1;
            ::setsockopt(c, IPPROTO_TCP, TCP_NODELAY, &nodelay, sizeof nodelay);
            ++active_;
            std::thread([this, c, client = std::string(ip)] {
                serve(c, client);
                --active_;
            }).detach();
        }
    });
    ctx_.emit("gateway.state", status());
    return status();
}

void Gateway::stop() {
    if (!running_.exchange(false)) return;
    if (acceptor_.joinable()) acceptor_.join();
    {
        std::lock_guard<std::mutex> lock(mu_);
        if (listen_fd_ >= 0) ::close(listen_fd_);
        listen_fd_ = -1;
    }
    for (int i = 0; i < 100 && active_ > 0; ++i) ::usleep(50000);
    ctx_.emit("gateway.state", status());
}

json Gateway::status() const {
    std::lock_guard<std::mutex> lock(mu_);
    json s = config_;
    s["running"] = running_.load();
    if (running_) s["url"] = "http://" + config_.value("host", "127.0.0.1") + ":" + std::to_string(config_.value("port", 0)) + "/v1";
    return s;
}

json Gateway::keys() const {
    json rows = ctx_.store->query("SELECT id, name, prefix, rate_per_minute, models, revoked, created, last_used FROM api_keys"
                                  " ORDER BY id DESC");
    for (auto &r : rows) r["models"] = json::parse(r["models"].get<std::string>());
    return rows;
}

json Gateway::create_key(const json &args) {
    std::string name = trim(args.value("name", ""));
    if (name.empty()) throw LabError("a key needs a name");
    std::string key = "hnx-" + random_token(40);
    int64_t id = ctx_.store->exec(
        "INSERT INTO api_keys(name, prefix, hash, rate_per_minute, models, created) VALUES(?,?,?,?,?,?)",
        {name, key.substr(0, 10), sha256_hex(key), args.value("rate_per_minute", 0),
         args.value("models", json::array()).dump(), now_ms()});
    return {{"id", id}, {"name", name}, {"key", key}, {"prefix", key.substr(0, 10)}};
}

void Gateway::revoke_key(int64_t id) { ctx_.store->exec("UPDATE api_keys SET revoked=1 WHERE id=?", {id}); }

json Gateway::log(int limit) const {
    return ctx_.store->query("SELECT * FROM request_log ORDER BY id DESC LIMIT ?", {limit});
}

json Gateway::usage() const {
    return ctx_.store->query(
        "SELECT key_name, model, COUNT(*) AS requests, SUM(prompt_tokens) AS prompt_tokens,"
        " SUM(completion_tokens) AS completion_tokens, SUM(CASE WHEN status>=400 THEN 1 ELSE 0 END) AS errors"
        " FROM request_log GROUP BY key_name, model ORDER BY requests DESC");
}

std::string Gateway::authorize(const std::string &header, const std::string &model) {
    bool required;
    {
        std::lock_guard<std::mutex> lock(mu_);
        required = config_.value("require_key", false);
    }
    std::string token = header;
    if (starts_with(lower(token), "bearer ")) token = trim(token.substr(7));
    if (token.empty()) {
        if (required) throw HttpError(401, "an API key is required (Authorization: Bearer hnx-...)");
        return "";
    }
    json rows = ctx_.store->query("SELECT * FROM api_keys WHERE hash=?", {sha256_hex(token)});
    if (rows.empty()) {
        if (!required) return "";       // keys not required: an unknown token is ignored, as llama-server does
        throw HttpError(401, "unknown API key");
    }
    const json &k = rows[0];
    if (k["revoked"].get<int64_t>()) throw HttpError(401, "this API key was revoked");
    json models = json::parse(k["models"].get<std::string>());
    if (!models.empty() && !model.empty()) {
        bool ok = false;
        for (const auto &m : models) ok = ok || m == model;
        if (!ok) throw HttpError(403, "this API key may not use " + model);
    }
    int64_t rate = k["rate_per_minute"];
    if (rate > 0) {
        std::lock_guard<std::mutex> lock(mu_);
        auto &q = recent_[k["hash"]];
        int64_t now = now_ms();
        while (!q.empty() && now - q.front() > 60000) q.pop_front();
        if (static_cast<int64_t>(q.size()) >= rate) throw HttpError(429, "rate limit: " + std::to_string(rate) + " a minute");
        q.push_back(now);
    }
    ctx_.store->exec("UPDATE api_keys SET last_used=? WHERE id=?", {now_ms(), k["id"]});
    return k["name"];
}

void Gateway::serve(int fd, std::string client) {
    std::string raw;
    char buf[65536];
    HttpRequest req;
    size_t consumed = 0;
    try {
        while (true) {
            pollfd p{fd, POLLIN, 0};
            if (::poll(&p, 1, 30000) <= 0) break;
            ssize_t n = ::recv(fd, buf, sizeof buf, 0);
            if (n <= 0) break;
            raw.append(buf, static_cast<size_t>(n));
            if (parse_http_request(raw, req, consumed)) {
                req.client = client;
                handle(fd, req);
                break;
            }
        }
    } catch (const HttpError &e) {
        std::string body = json{{"error", {{"message", e.what()}, {"code", e.status}}}}.dump();
        std::string head = "HTTP/1.1 " + std::to_string(e.status) + " " + reason(e.status) +
                           "\r\nContent-Type: application/json\r\nContent-Length: " + std::to_string(body.size()) +
                           "\r\nConnection: close\r\n\r\n";
        send_all(fd, head.data(), head.size());
        send_all(fd, body.data(), body.size());
    } catch (...) {
    }
    ::close(fd);
}

void Gateway::handle(int fd, const HttpRequest &req) {
    int64_t t0 = now_ms();
    bool cors;
    {
        std::lock_guard<std::mutex> lock(mu_);
        cors = config_.value("cors", false);
    }
    auto reply = [&](int status, const json &body, const std::string &key_name, const std::string &model) {
        std::string b = body.dump();
        std::string head = "HTTP/1.1 " + std::to_string(status) + " " + reason(status) +
                           "\r\nContent-Type: application/json\r\nContent-Length: " + std::to_string(b.size()) +
                           (cors ? "\r\nAccess-Control-Allow-Origin: *" : "") + "\r\nConnection: close\r\n\r\n";
        send_all(fd, head.data(), head.size());
        send_all(fd, b.data(), b.size());
        ctx_.store->exec("INSERT INTO request_log(ts, key_name, method, path, model, status, ms, client) VALUES(?,?,?,?,?,?,?,?)",
                         {t0, key_name, req.method, req.path, model, status, now_ms() - t0, req.client});
        ctx_.emit("gateway.request", {{"method", req.method}, {"path", req.path}, {"status", status}, {"model", model},
                                      {"key", key_name}, {"ms", now_ms() - t0}});
    };
    if (req.method == "OPTIONS") {
        std::string head = std::string("HTTP/1.1 204 No Content\r\n") +
                           (cors ? "Access-Control-Allow-Origin: *\r\nAccess-Control-Allow-Headers: Authorization, Content-Type\r\n"
                                   "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n" : "") +
                           "Connection: close\r\n\r\n";
        send_all(fd, head.data(), head.size());
        return;
    }
    std::string auth = req.headers.count("authorization") ? req.headers.at("authorization") : "";
    // Anthropic's clients send the key as x-api-key.
    if (auth.empty() && req.headers.count("x-api-key")) auth = req.headers.at("x-api-key");
    const bool anthropic = req.path == "/v1/messages" || req.path == "/v1/messages/count_tokens";
    auto error_body = [&](int status, const std::string &message) {
        return anthropic ? anthropic_error(status, message) : json{{"error", {{"message", message}, {"code", status}}}};
    };
    try {
        if (req.method == "GET" && (req.path == "/health" || req.path == "/v1/health")) {
            reply(200, {{"status", "ok"}}, "", "");
            return;
        }
        if (req.method == "GET" && req.path == "/v1/models") {
            std::string key = authorize(auth, "");
            json data = json::array();
            for (const auto &r : runtimes_.list())
                data.push_back({{"id", r["alias"]}, {"object", "model"}, {"owned_by", "hypernix-lab"},
                                {"state", r["state"]}, {"loaded", true}});
            if (ctx_.settings().value("jit_load", true))
                for (const auto &m : library_.list())
                    if (m.value("kind", "") != "projector")
                        data.push_back({{"id", m["name"]}, {"object", "model"}, {"owned_by", "hypernix-lab"},
                                        {"loaded", false}});
            reply(200, {{"object", "list"}, {"data", data}}, key, "");
            return;
        }
        bool api = req.method == "POST" && (req.path == "/v1/chat/completions" || req.path == "/v1/completions" ||
                                            req.path == "/v1/embeddings" || anthropic);
        if (!api) throw HttpError(404, "no route " + req.method + " " + req.path);
        std::string key = authorize(auth, [&] {
            try { return json::parse(req.body).value("model", ""); } catch (...) { return std::string(); }
        }());
        if (anthropic) messages(fd, req, key, t0);
        else proxy(fd, req, key, t0);
    } catch (const HttpError &e) {
        reply(e.status, error_body(e.status, e.what()), "", "");
    } catch (const std::exception &e) {
        reply(500, error_body(500, e.what()), "", "");
    }
}

void Gateway::proxy(int fd, const HttpRequest &req, const std::string &key_name, int64_t t0) {
    json body;
    try {
        body = json::parse(req.body);
    } catch (...) {
        throw HttpError(400, "the body is not JSON");
    }
    bool embeddings = req.path == "/v1/embeddings";
    json r = runtime_for(body, embeddings);
    bool stream = body.value("stream", false);
    if (stream && !embeddings) {
        json opts = body.value("stream_options", json::object());
        opts["include_usage"] = true;
        body["stream_options"] = opts;
    }
    const bool cors = this->cors();
    HttpOptions o;
    o.timeout_ms = 0;
    o.headers["Content-Type"] = "application/json";
    int64_t prompt_tokens = 0, completion_tokens = 0;
    auto read_usage = [&](const json &j) {
        if (j.contains("usage") && j["usage"].is_object()) {
            prompt_tokens = j["usage"].value("prompt_tokens", prompt_tokens);
            completion_tokens = j["usage"].value("completion_tokens", completion_tokens);
        }
    };
    long status = 0;
    if (stream) {
        std::string head = std::string("HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\n") +
                           (cors ? "Access-Control-Allow-Origin: *\r\n" : "") + "Connection: close\r\n\r\n";
        send_all(fd, head.data(), head.size());
        SseParser usage([&](const std::string &data) {
            try { read_usage(json::parse(data)); } catch (...) {}
        });
        HttpResponse resp = http_stream_raw("POST", r["url"].get<std::string>() + req.path, body.dump(), o,
                                            [&](const char *d, size_t n) {
                                                usage.feed(d, n);
                                                return send_all(fd, d, n);
                                            });
        status = resp.status;
    } else {
        HttpResponse resp = http_request("POST", r["url"].get<std::string>() + req.path, body.dump(), o);
        status = resp.status;
        try { read_usage(json::parse(resp.body)); } catch (...) {}
        std::string head = "HTTP/1.1 " + std::to_string(status) + " " + reason(static_cast<int>(status)) +
                           "\r\nContent-Type: application/json\r\nContent-Length: " + std::to_string(resp.body.size()) +
                           (cors ? "\r\nAccess-Control-Allow-Origin: *" : "") + "\r\nConnection: close\r\n\r\n";
        send_all(fd, head.data(), head.size());
        send_all(fd, resp.body.data(), resp.body.size());
    }
    log_request(req, t0, key_name, r["alias"], status, prompt_tokens, completion_tokens);
}

bool Gateway::cors() const {
    std::lock_guard<std::mutex> lock(mu_);
    return config_.value("cors", false);
}

void Gateway::log_request(const HttpRequest &req, int64_t t0, const std::string &key, const std::string &model, long status,
                          int64_t prompt_tokens, int64_t completion_tokens) {
    ctx_.store->exec("INSERT INTO request_log(ts, key_name, method, path, model, status, prompt_tokens, completion_tokens,"
                     " ms, client) VALUES(?,?,?,?,?,?,?,?,?,?)",
                     {t0, key, req.method, req.path, model, status, prompt_tokens, completion_tokens, now_ms() - t0, req.client});
    ctx_.emit("gateway.request", {{"method", req.method}, {"path", req.path}, {"status", status}, {"model", model},
                                  {"key", key}, {"ms", now_ms() - t0}, {"prompt_tokens", prompt_tokens},
                                  {"completion_tokens", completion_tokens}});
}

json Gateway::runtime_for(json &body, bool embeddings) {
    std::string model = body.value("model", "");
    std::string rt = runtimes_.find(model);
    if (rt.empty() && model.empty()) {
        for (const auto &r : runtimes_.list())
            if (r["state"] == "ready" && r.value("embedding", false) == embeddings) { rt = r["id"]; break; }
    }
    if (rt.empty()) {
        if (model.empty()) throw HttpError(400, "name a model (GET /v1/models lists them)");
        if (!ctx_.settings().value("jit_load", true)) throw HttpError(404, model + " is not loaded");
        try {
            json params = embeddings ? json{{"embedding", true}, {"pooling", "mean"}} : json::object();
            json load = {{"model", model}, {"params", params}, {"jit", true}};
            // The request may say how long the model stays after its last use (minutes).
            if (body.contains("ttl") && body["ttl"].is_number()) load["ttl"] = body["ttl"].get<double>() / 60.0;
            rt = runtimes_.load_and_wait(load)["id"];
        } catch (const LabError &e) {
            throw HttpError(404, e.what());
        }
    }
    json r = runtimes_.get(rt);
    if (r["state"] != "ready") throw HttpError(503, r.value("alias", model) + " is " + r.value("state", "loading"));
    body["model"] = r["alias"];
    return r;
}

void Gateway::messages(int fd, const HttpRequest &req, const std::string &key_name, int64_t t0) {
    json body;
    try {
        body = json::parse(req.body);
    } catch (...) {
        throw HttpError(400, "the body is not JSON");
    }
    json oreq;
    try {
        oreq = anthropic_to_openai(body);
    } catch (const std::invalid_argument &e) {
        throw HttpError(400, e.what());
    }
    // Anthropic's clients name their own models (a claude-... id): a name the Lab does not have
    // means the model that is loaded.
    {
        std::string want = oreq.value("model", "");
        bool known = want.empty() || !runtimes_.find(want).empty();
        for (const auto &m : library_.list()) known = known || m.value("name", "") == want;
        if (!known)
            for (const auto &x : runtimes_.list())
                if (x["state"] == "ready" && !x.value("embedding", false)) { oreq["model"] = ""; break; }
    }
    json r = runtime_for(oreq, false);
    const std::string alias = r["alias"], base = r["url"];
    const bool cors = this->cors();
    auto send_json = [&](long status, const json &j) {
        std::string b = j.dump();
        std::string head = "HTTP/1.1 " + std::to_string(status) + " " + reason(static_cast<int>(status)) +
                           "\r\nContent-Type: application/json\r\nContent-Length: " + std::to_string(b.size()) +
                           (cors ? "\r\nAccess-Control-Allow-Origin: *" : "") + "\r\nConnection: close\r\n\r\n";
        send_all(fd, head.data(), head.size());
        send_all(fd, b.data(), b.size());
    };

    if (req.path == "/v1/messages/count_tokens") {
        // The engine's own template and tokenizer when it has them (llama-server does), else a
        // rough count (four characters a token).
        int64_t n = -1;
        try {
            HttpOptions o;
            o.headers["Content-Type"] = "application/json";
            json t = {{"messages", oreq["messages"]}};
            if (oreq.contains("tools")) t["tools"] = oreq["tools"];
            HttpResponse a = http_request("POST", base + "/apply-template", t.dump(), o);
            if (a.status == 200) {
                std::string prompt = json::parse(a.body).value("prompt", "");
                HttpResponse k = http_request("POST", base + "/tokenize", json{{"content", prompt}}.dump(), o);
                if (k.status == 200) n = static_cast<int64_t>(json::parse(k.body).value("tokens", json::array()).size());
            }
        } catch (...) {
        }
        if (n < 0) n = static_cast<int64_t>((oreq["messages"].dump().size() + oreq.value("tools", json::array()).dump().size()) / 4);
        send_json(200, {{"input_tokens", n}});
        log_request(req, t0, key_name, alias, 200, n, 0);
        return;
    }

    // The engine always streams; a client that did not ask to stream gets the message at the end.
    const bool stream = body.value("stream", false);
    AnthropicStream out("msg_" + random_token(12), alias);
    bool head_sent = false, gone = false;
    auto send = [&](const std::string &s) {
        if (s.empty() || gone) return;
        if (!head_sent) {
            std::string head = std::string("HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\n") +
                               (cors ? "Access-Control-Allow-Origin: *\r\n" : "") + "Connection: close\r\n\r\n";
            gone = !send_all(fd, head.data(), head.size());
            head_sent = true;
        }
        if (!gone) gone = !send_all(fd, s.data(), s.size());
    };
    SseParser parser([&](const std::string &data) {
        if (data == "[DONE]") return;
        json j;
        try { j = json::parse(data); } catch (...) { return; }
        std::string ev = out.feed(j);
        if (stream) send(ev);
    });
    std::string raw;
    HttpOptions o;
    o.timeout_ms = 0;
    o.headers["Content-Type"] = "application/json";
    o.headers["Accept"] = "text/event-stream";
    long status = 0;
    try {
        HttpResponse resp = http_stream_raw("POST", base + "/v1/chat/completions", oreq.dump(), o, [&](const char *d, size_t n) {
            if (raw.size() < 4000) raw.append(d, n);
            parser.feed(d, n);
            return !gone;
        });
        status = resp.status;
    } catch (const std::exception &e) {
        if (!head_sent) throw HttpError(502, std::string("the engine did not answer: ") + e.what());
        status = 502;
    }
    if (status >= 400 || status == 0) {
        std::string message = raw;
        try { message = json::parse(raw)["error"].value("message", raw); } catch (...) {}
        long code = status ? status : 502;
        if (head_sent) send(sse_event("error", anthropic_error(static_cast<int>(code), message)));
        else send_json(code, anthropic_error(static_cast<int>(code), message.empty() ? "the engine failed" : message));
        log_request(req, t0, key_name, alias, code, 0, 0);
        return;
    }
    std::string tail = out.finish();
    if (stream) send(tail);
    else send_json(200, out.message());
    log_request(req, t0, key_name, alias, 200, out.input_tokens(), out.output_tokens());
}

}  // namespace hnxlab
