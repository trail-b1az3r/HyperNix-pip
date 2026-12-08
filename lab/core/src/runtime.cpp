#include "runtime.hpp"

#include "http.hpp"

#include <thread>
#include <unistd.h>

namespace hnxlab {

LoadParams LoadParams::from_json(const json &j) {
    LoadParams p;
    p.context = j.value("context", 0ull);
    p.gpu_layers = j.value("gpu_layers", -1);
    p.threads = j.value("threads", 0);
    p.batch = j.value("batch", 0);
    p.ubatch = j.value("ubatch", 0);
    p.flash_attn = j.value("flash_attn", "auto");
    p.mmap = j.value("mmap", true);
    p.mlock = j.value("mlock", false);
    p.parallel = j.value("parallel", 1);
    p.cache_type_k = j.value("cache_type_k", "");
    p.cache_type_v = j.value("cache_type_v", "");
    p.embedding = j.value("embedding", false);
    p.pooling = j.value("pooling", "");
    p.mmproj = j.value("mmproj", "");
    p.seed = j.value("seed", -1);
    p.reasoning_format = j.value("reasoning_format", "");
    if (j.contains("extra")) p.extra = j["extra"].get<std::vector<std::string>>();
    return p;
}

json LoadParams::to_json() const {
    return {{"context", context}, {"gpu_layers", gpu_layers}, {"threads", threads}, {"batch", batch},
            {"ubatch", ubatch}, {"flash_attn", flash_attn}, {"mmap", mmap}, {"mlock", mlock},
            {"parallel", parallel}, {"cache_type_k", cache_type_k}, {"cache_type_v", cache_type_v},
            {"embedding", embedding}, {"pooling", pooling}, {"mmproj", mmproj}, {"seed", seed},
            {"reasoning_format", reasoning_format}, {"extra", extra}};
}

std::vector<std::string> server_args(const fs::path &server, const std::string &model, const std::string &alias,
                                     int port, const LoadParams &p, const json &caps) {
    auto has = [&](const std::string &flag) {
        for (const auto &f : caps.value("flags", json::array()))
            if (f == flag) return true;
        return false;
    };
    std::vector<std::string> a = {server.string(), "-m", model, "--host", "127.0.0.1",
                                  "--port", std::to_string(port), "--alias", alias};
    if (p.context) { a.push_back("-c"); a.push_back(std::to_string(p.context)); }
    a.push_back("-ngl");
    a.push_back(std::to_string(p.gpu_layers < 0 ? 999 : p.gpu_layers));
    if (p.threads > 0) { a.push_back("-t"); a.push_back(std::to_string(p.threads)); }
    if (p.batch > 0) { a.push_back("-b"); a.push_back(std::to_string(p.batch)); }
    if (p.ubatch > 0) { a.push_back("-ub"); a.push_back(std::to_string(p.ubatch)); }
    if (has("--flash-attn")) {
        if (caps.value("flash_attn_value", false)) { a.push_back("-fa"); a.push_back(p.flash_attn); }
        else if (p.flash_attn == "on") a.push_back("-fa");
    }
    if (!p.mmap && has("--no-mmap")) a.push_back("--no-mmap");
    if (p.mlock && has("--mlock")) a.push_back("--mlock");
    if (p.parallel > 0 && has("--parallel")) { a.push_back("-np"); a.push_back(std::to_string(p.parallel)); }
    if (!p.cache_type_k.empty()) { a.push_back("-ctk"); a.push_back(p.cache_type_k); }
    if (!p.cache_type_v.empty()) { a.push_back("-ctv"); a.push_back(p.cache_type_v); }
    if (p.embedding) {
        a.push_back(has("--embeddings") ? "--embeddings" : "--embedding");
        if (!p.pooling.empty()) { a.push_back("--pooling"); a.push_back(p.pooling); }
    }
    if (!p.mmproj.empty()) { a.push_back("--mmproj"); a.push_back(p.mmproj); }
    if (p.seed >= 0) { a.push_back("-s"); a.push_back(std::to_string(p.seed)); }
    if (!p.reasoning_format.empty() && has("--reasoning-format")) {
        a.push_back("--reasoning-format");
        a.push_back(p.reasoning_format);
    }
    if (has("--jinja")) a.push_back("--jinja");
    if (has("--no-webui")) a.push_back("--no-webui");
    if (has("--metrics")) a.push_back("--metrics");
    for (const auto &x : p.extra) a.push_back(x);
    return a;
}

Runtimes::~Runtimes() {
    unload_all();
    std::vector<std::thread> watchers;
    {
        std::lock_guard<std::mutex> lock(mu_);
        watchers.swap(watchers_);
    }
    for (auto &t : watchers)
        if (t.joinable()) t.join();
}

void Runtimes::set(const std::string &id, const json &patch) {
    json snapshot;
    {
        std::lock_guard<std::mutex> lock(mu_);
        auto it = instances_.find(id);
        if (it == instances_.end()) return;
        it->second->record.update(patch);
        snapshot = it->second->record;
    }
    ctx_.emit("runtime.state", snapshot);
}

json Runtimes::load(const json &args) {
    std::string model = library_.resolve(args.value("model", ""));
    std::string engine_id = args.value("engine", "");
    if (engine_id.empty()) engine_id = engines_.default_id();
    fs::path server = engines_.server_binary(engine_id);
    json engine = engines_.get(engine_id);
    LoadParams params = LoadParams::from_json(args.value("params", json::object()));
    if (!params.context) {
        json defaults = ctx_.settings().value("load_defaults", json::object());
        params = LoadParams::from_json([&] {
            json merged = defaults;
            merged.update(args.value("params", json::object()));
            return merged;
        }());
    }
    if (!params.context) {
        try {
            GgufInfo g = read_gguf(model);
            params.context = std::min<uint64_t>(g.context_length ? g.context_length : 4096, 8192);
        } catch (...) {
            params.context = 4096;
        }
    }
    std::string alias = trim(args.value("alias", ""));
    if (alias.empty()) alias = shard_of(fs::path(model).filename().string()).base;
    {
        std::lock_guard<std::mutex> lock(mu_);
        for (const auto &[id, inst] : instances_)
            if (inst->record["alias"] == alias) throw LabError(alias + " is already loaded; give it another identifier");
    }
    int port = free_port();
    auto argv = server_args(server, model, alias, port, params, engine.value("capabilities", json::object()));
    std::string id = new_id("rt");
    auto inst = std::make_shared<Instance>();
    inst->record = {{"id", id}, {"model", model}, {"alias", alias}, {"engine", engine_id},
                    {"engine_name", engine.value("name", "")}, {"port", port},
                    {"url", "http://127.0.0.1:" + std::to_string(port)}, {"state", "loading"},
                    {"params", params.to_json()}, {"started", now_ms()}, {"error", ""}, {"argv", argv},
                    {"embedding", params.embedding}};
    {
        std::lock_guard<std::mutex> lock(mu_);
        instances_[id] = inst;
    }
    ctx_.emit("runtime.state", inst->record);
    std::weak_ptr<Instance> weak = inst;
    inst->process = std::make_unique<Process>(argv, server.parent_path(), std::map<std::string, std::string>{},
                                              [this, id, weak](const std::string &line) {
        if (auto i = weak.lock()) {
            {
                std::lock_guard<std::mutex> lock(mu_);
                i->log.push_back(line);
                if (i->log.size() > 2000) i->log.pop_front();
            }
            ctx_.emit("runtime.log", {{"id", id}, {"line", line}});
        }
    });
    inst->record["pid"] = inst->process->pid();
    std::lock_guard<std::mutex> lock(mu_);
    watchers_.emplace_back([this, inst] { watch(inst); });
    return inst->record;
}

void Runtimes::watch(std::shared_ptr<Instance> inst) {
    const std::string id = inst->record["id"];
    const std::string url = inst->record["url"].get<std::string>() + "/health";
    int64_t deadline = now_ms() + 15 * 60 * 1000;
    while (now_ms() < deadline) {
        if (!inst->process->running()) {
            std::string tail;
            {
                std::lock_guard<std::mutex> lock(mu_);
                for (size_t i = inst->log.size() > 12 ? inst->log.size() - 12 : 0; i < inst->log.size(); ++i)
                    tail += inst->log[i] + "\n";
            }
            set(id, {{"state", "failed"}, {"error", "llama-server exited (" + std::to_string(inst->process->wait()) +
                                                    "):\n" + tail}});
            return;
        }
        try {
            HttpOptions o;
            o.timeout_ms = 2000;
            HttpResponse r = http_request("GET", url, "", o);
            if (r.status == 200) {
                set(id, {{"state", "ready"}, {"ready_at", now_ms()}});
                break;
            }
        } catch (...) {
        }
        ::usleep(250000);
    }
    // Keep watching: a crash after loading is reported too.
    while (inst->process->running()) {
        {
            std::lock_guard<std::mutex> lock(mu_);
            if (!instances_.count(id)) return;
        }
        ::usleep(500000);
    }
    std::lock_guard<std::mutex> lock(mu_);
    if (instances_.count(id) && inst->record.value("state", "") != "unloaded") {
        inst->record["state"] = "failed";
        inst->record["error"] = "llama-server stopped";
        ctx_.emit("runtime.state", inst->record);
    }
}

json Runtimes::load_and_wait(const json &args, int timeout_ms) {
    json rec = load(args);
    std::string id = rec["id"];
    int64_t deadline = now_ms() + timeout_ms;
    while (now_ms() < deadline) {
        json r = get(id);
        if (r["state"] == "ready") return r;
        if (r["state"] == "failed") throw LabError("loading failed: " + r.value("error", ""));
        ::usleep(100000);
    }
    unload(id);
    throw LabError("loading timed out");
}

void Runtimes::unload(const std::string &id) {
    std::shared_ptr<Instance> inst;
    {
        std::lock_guard<std::mutex> lock(mu_);
        auto it = instances_.find(id);
        if (it == instances_.end()) throw LabError("nothing loaded as " + id);
        inst = it->second;
        inst->record["state"] = "unloaded";
        instances_.erase(it);
    }
    inst->process->stop(3000);
    ctx_.emit("runtime.unloaded", {{"id", id}});
}

void Runtimes::unload_all() {
    std::vector<std::string> ids;
    {
        std::lock_guard<std::mutex> lock(mu_);
        for (const auto &[id, _] : instances_) ids.push_back(id);
    }
    for (const auto &id : ids) {
        try { unload(id); } catch (...) {}
    }
}

json Runtimes::list() const {
    std::lock_guard<std::mutex> lock(mu_);
    json out = json::array();
    for (const auto &[id, inst] : instances_) out.push_back(inst->record);
    return out;
}

json Runtimes::get(const std::string &id) const {
    std::lock_guard<std::mutex> lock(mu_);
    auto it = instances_.find(id);
    if (it == instances_.end()) throw LabError("nothing loaded as " + id);
    return it->second->record;
}

json Runtimes::logs(const std::string &id, size_t last) const {
    std::lock_guard<std::mutex> lock(mu_);
    auto it = instances_.find(id);
    if (it == instances_.end()) throw LabError("nothing loaded as " + id);
    json out = json::array();
    const auto &log = it->second->log;
    for (size_t i = log.size() > last ? log.size() - last : 0; i < log.size(); ++i) out.push_back(log[i]);
    return out;
}

std::string Runtimes::find(const std::string &model) const {
    std::lock_guard<std::mutex> lock(mu_);
    for (const auto &[id, inst] : instances_) {
        const json &r = inst->record;
        if (id == model || r["alias"] == model || r["model"] == model) return id;
    }
    return "";
}

std::string Runtimes::find_embedding(const std::string &model) const {
    std::string path;
    try { path = library_.resolve(model); } catch (...) {}
    std::lock_guard<std::mutex> lock(mu_);
    for (const auto &[id, inst] : instances_) {
        const json &r = inst->record;
        if (!r.value("embedding", false)) continue;
        if (id == model || r["alias"] == model || r["model"] == model || (!path.empty() && r["model"] == path)) return id;
    }
    return "";
}

std::string Runtimes::base_url(const std::string &id) const {
    json r = get(id);
    if (r["state"] != "ready") throw LabError(r.value("alias", id) + " is " + r.value("state", "not ready"));
    return r["url"];
}

}  // namespace hnxlab
