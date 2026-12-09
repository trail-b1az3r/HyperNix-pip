#include "mcp.hpp"

#include "http.hpp"

#include <cerrno>
#include <csignal>
#include <cstring>
#include <fcntl.h>
#include <sys/wait.h>
#include <unistd.h>

#include <chrono>
#include <regex>

extern char **environ;

namespace hnxlab {

namespace {

constexpr const char *PROTOCOL = "2025-06-18";
constexpr size_t LOG_LINES = 400;

void push_log(std::deque<std::string> &log, std::string line) {
    log.push_back(std::move(line));
    while (log.size() > LOG_LINES) log.pop_front();
}

json reply_of(const json &msg) {
    if (msg.contains("error")) {
        const json &e = msg["error"];
        throw LabError("MCP error " + std::to_string(e.value("code", 0)) + ": " + e.value("message", "unknown"));
    }
    return msg.value("result", json::object());
}

}  // namespace

// ---- stdio ---------------------------------------------------------------------------------

McpStdio::McpStdio(const std::vector<std::string> &argv, const std::map<std::string, std::string> &env,
                   const fs::path &cwd) {
    if (argv.empty()) throw LabError("an MCP server needs a command");
    int in[2], out[2], err[2];
    if (::pipe(in) != 0 || ::pipe(out) != 0 || ::pipe(err) != 0) throw LabError(std::string("pipe: ") + std::strerror(errno));
    std::vector<std::string> envs;
    for (char **e = environ; e && *e; ++e) {
        std::string kv(*e);
        auto eq = kv.find('=');
        if (eq != std::string::npos && env.count(kv.substr(0, eq))) continue;
        envs.push_back(kv);
    }
    for (const auto &[k, v] : env) envs.push_back(k + "=" + v);
    std::vector<char *> cargv, cenv;
    for (const auto &a : argv) cargv.push_back(const_cast<char *>(a.c_str()));
    cargv.push_back(nullptr);
    for (const auto &e : envs) cenv.push_back(const_cast<char *>(e.c_str()));
    cenv.push_back(nullptr);
    std::string dir = cwd.string();
    pid_t pid = ::fork();
    if (pid < 0) throw LabError(std::string("fork: ") + std::strerror(errno));
    if (pid == 0) {
        ::setpgid(0, 0);
        ::dup2(in[0], 0);
        ::dup2(out[1], 1);
        ::dup2(err[1], 2);
        for (int fd : {in[0], in[1], out[0], out[1], err[0], err[1]}) ::close(fd);
        if (!dir.empty() && ::chdir(dir.c_str()) != 0) _exit(126);
        if (std::strchr(cargv[0], '/')) ::execve(cargv[0], cargv.data(), cenv.data());
        else {
            environ = cenv.data();
            ::execvp(cargv[0], cargv.data());
        }
        _exit(127);
    }
    pid_ = pid;
    ::close(in[0]);
    ::close(out[1]);
    ::close(err[1]);
    in_ = in[1];
    out_ = out[0];
    err_ = err[0];
    ::fcntl(in_, F_SETFD, FD_CLOEXEC);
    ::fcntl(out_, F_SETFD, FD_CLOEXEC);
    ::fcntl(err_, F_SETFD, FD_CLOEXEC);
    ::signal(SIGPIPE, SIG_IGN);    // a server that exits must not take the app with it
    auto lines = [](int fd, const std::function<void(std::string)> &each) {
        std::string buf;
        char chunk[8192];
        for (;;) {
            ssize_t n = ::read(fd, chunk, sizeof chunk);
            if (n <= 0) break;
            buf.append(chunk, static_cast<size_t>(n));
            size_t nl;
            while ((nl = buf.find('\n')) != std::string::npos) {
                std::string line = buf.substr(0, nl);
                buf.erase(0, nl + 1);
                if (!line.empty() && line.back() == '\r') line.pop_back();
                each(std::move(line));
            }
        }
        if (!buf.empty()) each(std::move(buf));
    };
    out_reader_ = std::thread([this, lines] {
        lines(out_, [this](std::string line) {
            json msg;
            try {
                msg = json::parse(line);
            } catch (...) {
                std::lock_guard<std::mutex> lock(mu_);
                push_log(log_, "stdout: " + line);
                return;
            }
            std::lock_guard<std::mutex> lock(mu_);
            if (msg.contains("id") && msg["id"].is_number_integer() && (msg.contains("result") || msg.contains("error"))) {
                replies_[msg["id"].get<int64_t>()] = msg;
                cv_.notify_all();
            } else if (msg.contains("method") && msg.contains("id")) {
                // A request from the server (sampling, roots...): not offered, so refused.
                json no = {{"jsonrpc", "2.0"}, {"id", msg["id"]},
                           {"error", {{"code", -32601}, {"message", "not supported by HyperNix Lab"}}}};
                std::string s = no.dump() + "\n";
                if (in_ >= 0) (void) !::write(in_, s.data(), s.size());
            }
        });
        std::lock_guard<std::mutex> lock(mu_);
        closed_ = true;
        cv_.notify_all();
    });
    err_reader_ = std::thread([this, lines] {
        lines(err_, [this](std::string line) {
            std::lock_guard<std::mutex> lock(mu_);
            push_log(log_, std::move(line));
        });
    });
}

McpStdio::~McpStdio() {
    if (in_ >= 0) ::close(in_);          // MCP's shutdown: close stdin, then signals
    in_ = -1;
    if (pid_ > 0) {
        for (int i = 0; i < 20; ++i) {
            if (::waitpid(pid_, nullptr, WNOHANG) == pid_) { pid_ = -1; break; }
            ::usleep(50000);
        }
        if (pid_ > 0) {
            ::kill(-pid_, SIGTERM);
            for (int i = 0; i < 20 && ::waitpid(pid_, nullptr, WNOHANG) != pid_; ++i) ::usleep(50000);
            ::kill(-pid_, SIGKILL);
            ::waitpid(pid_, nullptr, 0);
        }
    }
    if (out_reader_.joinable()) out_reader_.join();
    if (err_reader_.joinable()) err_reader_.join();
    if (out_ >= 0) ::close(out_);
    if (err_ >= 0) ::close(err_);
}

void McpStdio::write_line(const std::string &s) {
    std::string line = s + "\n";
    size_t done = 0;
    while (done < line.size()) {
        ssize_t n = ::write(in_, line.data() + done, line.size() - done);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) throw LabError("the MCP server stopped reading");
        done += static_cast<size_t>(n);
    }
}

json McpStdio::request(const std::string &method, const json &params, int timeout_ms) {
    int64_t id;
    {
        std::lock_guard<std::mutex> lock(mu_);
        id = next_id_++;
        write_line(json{{"jsonrpc", "2.0"}, {"id", id}, {"method", method}, {"params", params}}.dump());
    }
    std::unique_lock<std::mutex> lock(mu_);
    bool got = cv_.wait_for(lock, std::chrono::milliseconds(timeout_ms), [&] { return replies_.count(id) || closed_.load(); });
    if (!replies_.count(id)) {
        if (closed_) throw LabError("the MCP server exited");
        if (!got) throw LabError(method + " timed out");
    }
    json msg = replies_[id];
    replies_.erase(id);
    lock.unlock();
    return reply_of(msg);
}

void McpStdio::notify(const std::string &method, const json &params) {
    std::lock_guard<std::mutex> lock(mu_);
    write_line(json{{"jsonrpc", "2.0"}, {"method", method}, {"params", params}}.dump());
}

bool McpStdio::alive() {
    if (pid_ <= 0 || closed_) return false;
    return ::waitpid(pid_, nullptr, WNOHANG) == 0;
}

std::vector<std::string> McpStdio::log() const {
    std::lock_guard<std::mutex> lock(mu_);
    return {log_.begin(), log_.end()};
}

// ---- HTTP ----------------------------------------------------------------------------------

McpHttp::McpHttp(std::string url, std::map<std::string, std::string> headers)
    : url_(std::move(url)), headers_(std::move(headers)) {}

json McpHttp::post(const json &message, int64_t id, int timeout_ms) {
    HttpOptions o;
    o.timeout_ms = timeout_ms;
    o.headers = headers_;
    o.headers["Content-Type"] = "application/json";
    o.headers["Accept"] = "application/json, text/event-stream";
    o.headers["MCP-Protocol-Version"] = PROTOCOL;
    {
        std::lock_guard<std::mutex> lock(mu_);
        if (!session_.empty()) o.headers["Mcp-Session-Id"] = session_;
    }
    HttpResponse r = http_request("POST", url_, message.dump(), o);
    {
        std::lock_guard<std::mutex> lock(mu_);
        if (r.headers.count("mcp-session-id")) session_ = r.headers["mcp-session-id"];
        push_log(log_, "POST " + message.value("method", "") + " -> " + std::to_string(r.status));
    }
    if (r.status == 202 || id < 0) return nullptr;
    if (r.status >= 400) throw LabError("the MCP server answered HTTP " + std::to_string(r.status) + ": " + r.body.substr(0, 300));
    std::string type = r.headers.count("content-type") ? r.headers["content-type"] : "";
    if (type.find("text/event-stream") != std::string::npos) {
        json found;
        SseParser sse([&](const std::string &data) {
            try {
                json m = json::parse(data);
                if (m.contains("id") && m["id"] == id) found = m;
            } catch (...) {
            }
        });
        sse.feed(r.body.data(), r.body.size());
        sse.feed("\n\n", 2);
        if (found.is_null()) throw LabError("the MCP server's event stream had no answer");
        return reply_of(found);
    }
    return reply_of(json::parse(r.body));
}

json McpHttp::request(const std::string &method, const json &params, int timeout_ms) {
    int64_t id;
    {
        std::lock_guard<std::mutex> lock(mu_);
        id = next_id_++;
    }
    return post({{"jsonrpc", "2.0"}, {"id", id}, {"method", method}, {"params", params}}, id, timeout_ms);
}

void McpHttp::notify(const std::string &method, const json &params) {
    post({{"jsonrpc", "2.0"}, {"method", method}, {"params", params}}, -1, 30000);
}

std::vector<std::string> McpHttp::log() const {
    std::lock_guard<std::mutex> lock(mu_);
    return {log_.begin(), log_.end()};
}

// ---- the registry ----------------------------------------------------------------------------

std::string mcp_function_name(const std::string &server, const std::string &tool) {
    std::string out;
    for (char c : server + "__" + tool) out += (std::isalnum(static_cast<unsigned char>(c)) || c == '_' || c == '-') ? c : '_';
    return out.size() > 64 ? out.substr(0, 64) : out;
}

Mcp::~Mcp() {
    stop_ = true;
    if (starter_.joinable()) starter_.join();
    std::lock_guard<std::mutex> lock(mu_);
    servers_.clear();
}

json Mcp::config() const {
    json c = read_json(file(), json::object());
    if (!c.is_object()) c = json::object();
    if (!c.contains("mcpServers") || !c["mcpServers"].is_object()) c["mcpServers"] = json::object();
    return c;
}

json Mcp::set_config(const json &config) {
    if (!config.is_object() || !config.contains("mcpServers") || !config["mcpServers"].is_object())
        throw LabError("the MCP configuration is {\"mcpServers\": {name: {command, args, env} or {url, headers}}}");
    for (const auto &[name, s] : config["mcpServers"].items()) {
        if (!s.is_object()) throw LabError("MCP server " + name + " is not an object");
        bool cmd = s.contains("command") && s["command"].is_string() && !s["command"].get<std::string>().empty();
        bool url = s.contains("url") && s["url"].is_string() && !s["url"].get<std::string>().empty();
        if (cmd == url) throw LabError("MCP server " + name + " needs either a command or a url");
        if (s.contains("args") && !s["args"].is_array()) throw LabError("MCP server " + name + ": args is a list");
        if (s.contains("env") && !s["env"].is_object()) throw LabError("MCP server " + name + ": env is an object");
        if (s.contains("headers") && !s["headers"].is_object()) throw LabError("MCP server " + name + ": headers is an object");
    }
    write_json(file(), config);
    reload();
    return status();
}

void Mcp::start(const std::shared_ptr<Server> &s) {
    // Everything is built locally and published under the lock: status() reads concurrently.
    std::unique_ptr<McpClient> client;
    json tools = json::array();
    std::string state = "ready", error;
    {
        std::lock_guard<std::mutex> lock(mu_);
        s->state = "starting";
    }
    try {
        const json &spec = s->spec;
        if (spec.contains("url")) {
            std::map<std::string, std::string> headers;
            for (const auto &[k, v] : spec.value("headers", json::object()).items()) headers[k] = v.get<std::string>();
            client = std::make_unique<McpHttp>(spec["url"].get<std::string>(), headers);
        } else {
            std::vector<std::string> argv = {spec["command"].get<std::string>()};
            for (const auto &a : spec.value("args", json::array())) argv.push_back(a.get<std::string>());
            std::map<std::string, std::string> env;
            for (const auto &[k, v] : spec.value("env", json::object()).items())
                env[k] = v.is_string() ? v.get<std::string>() : v.dump();
            fs::path cwd = spec.contains("cwd") ? fs::path(spec["cwd"].get<std::string>()) : ctx_.data_dir;
            client = std::make_unique<McpStdio>(argv, env, cwd);
        }
        client->request("initialize", {{"protocolVersion", PROTOCOL}, {"capabilities", json::object()},
                                       {"clientInfo", {{"name", "hypernix-lab"}, {"version", "0.1.0"}}}}, 120000);
        client->notify("notifications/initialized", json::object());
        json cursor = nullptr;
        for (int page = 0; page < 20; ++page) {
            json params = cursor.is_null() ? json::object() : json{{"cursor", cursor}};
            json r = client->request("tools/list", params, 60000);
            for (const auto &t : r.value("tools", json::array())) tools.push_back(t);
            if (!r.contains("nextCursor") || r["nextCursor"].is_null()) break;
            cursor = r["nextCursor"];
        }
    } catch (const std::exception &e) {
        state = "failed";
        error = e.what();
        if (client) {
            auto log = client->log();
            for (size_t i = log.size() > 6 ? log.size() - 6 : 0; i < log.size(); ++i) error += "\n" + log[i];
        }
    }
    {
        std::lock_guard<std::mutex> lock(mu_);
        s->client = std::move(client);
        s->tools = tools;
        s->state = state;
        s->error = error;
    }
    ctx_.emit("mcp.state", {{"name", s->name}, {"state", state}, {"error", error}});
}

void Mcp::reload() {
    json c = config();
    std::map<std::string, std::shared_ptr<Server>> next;
    for (const auto &[name, spec] : c["mcpServers"].items()) {
        auto s = std::make_shared<Server>();
        s->name = name;
        s->spec = spec;
        s->state = spec.value("disabled", false) ? "disabled" : "stopped";
        next[name] = s;
    }
    {
        std::lock_guard<std::mutex> lock(mu_);
        servers_.swap(next);      // the old clients close here, outside start()
    }
    next.clear();
    std::vector<std::shared_ptr<Server>> todo;
    {
        std::lock_guard<std::mutex> lock(mu_);
        for (auto &[_, s] : servers_)
            if (s->state != "disabled") todo.push_back(s);
    }
    // In the background: a server fetched on first use (npx, uvx) can take a minute to answer.
    if (starter_.joinable()) starter_.join();
    starter_ = std::thread([this, todo] {
        for (auto &s : todo) {
            if (stop_) return;
            start(s);
        }
    });
}

void Mcp::wait_ready(int timeout_ms) {
    for (int waited = 0; waited < timeout_ms; waited += 50) {
        {
            std::lock_guard<std::mutex> lock(mu_);
            bool busy = false;
            for (auto &[_, s] : servers_) busy = busy || s->state == "starting" || s->state == "stopped";
            if (!busy) return;
        }
        ::usleep(50000);
    }
}

json Mcp::status() {
    std::lock_guard<std::mutex> lock(mu_);
    json out = json::array();
    for (auto &[name, s] : servers_) {
        if (s->state == "ready" && s->client && !s->client->alive()) {
            s->state = "failed";
            s->error = "the server exited";
        }
        json tools = json::array();
        for (const auto &t : s->tools) tools.push_back({{"name", t.value("name", "")}, {"description", t.value("description", "")}});
        out.push_back({{"name", name}, {"kind", s->spec.contains("url") ? "http" : "stdio"}, {"state", s->state},
                       {"error", s->error}, {"tools", tools}, {"trusted", s->spec.value("trusted", false)},
                       {"disabled", s->spec.value("disabled", false)}});
    }
    return out;
}

json Mcp::openai_tools() {
    std::lock_guard<std::mutex> lock(mu_);
    json out = json::array();
    for (auto &[name, s] : servers_) {
        if (s->state != "ready") continue;
        for (const auto &t : s->tools) {
            json schema = t.value("inputSchema", json{{"type", "object"}, {"properties", json::object()}});
            if (!schema.is_object()) schema = {{"type", "object"}, {"properties", json::object()}};
            out.push_back({{"type", "function"},
                           {"function", {{"name", mcp_function_name(name, t.value("name", ""))},
                                         {"description", t.value("description", "")}, {"parameters", schema}}}});
        }
    }
    return out;
}

std::pair<std::string, std::string> Mcp::resolve(const std::string &function) const {
    std::lock_guard<std::mutex> lock(mu_);
    for (const auto &[name, s] : servers_)
        for (const auto &t : s->tools)
            if (mcp_function_name(name, t.value("name", "")) == function) return {name, t.value("name", "")};
    return {"", ""};
}

bool Mcp::trusted(const std::string &server) const {
    std::lock_guard<std::mutex> lock(mu_);
    auto it = servers_.find(server);
    return it != servers_.end() && it->second->spec.value("trusted", false);
}

json Mcp::call(const std::string &server, const std::string &tool, const json &arguments, int timeout_ms) {
    std::shared_ptr<Server> s;
    {
        std::lock_guard<std::mutex> lock(mu_);
        auto it = servers_.find(server);
        if (it == servers_.end()) throw LabError("no MCP server " + server);
        s = it->second;
    }
    std::shared_ptr<McpClient> client;
    {
        std::lock_guard<std::mutex> lock(mu_);
        if (s->state != "ready" || !s->client) throw LabError("MCP server " + server + " is " + s->state);
        client = s->client;
    }
    json r = client->request("tools/call", {{"name", tool}, {"arguments", arguments.is_object() ? arguments : json::object()}},
                                timeout_ms);
    std::string text;
    for (const auto &c : r.value("content", json::array())) {
        std::string type = c.value("type", "");
        if (type == "text") text += c.value("text", "");
        else if (type == "resource" && c.contains("resource")) text += c["resource"].value("text", "[resource]");
        else text += "[" + type + "]";
        text += "\n";
    }
    if (r.contains("structuredContent") && text.empty()) text = r["structuredContent"].dump();
    while (!text.empty() && text.back() == '\n') text.pop_back();
    return {{"text", text}, {"is_error", r.value("isError", false)}};
}

json Mcp::server_log(const std::string &server) const {
    std::lock_guard<std::mutex> lock(mu_);
    auto it = servers_.find(server);
    if (it == servers_.end() || !it->second->client) return json::array();
    return it->second->client->log();
}

}  // namespace hnxlab
