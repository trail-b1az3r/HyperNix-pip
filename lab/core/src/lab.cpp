#include "lab.hpp"

#include "hardware.hpp"

#include <sys/stat.h>

namespace hnxlab {

std::string Context::hf_token() const {
    std::string t = settings().value("hf_token", "");
    if (t.empty()) {
        const char *env = std::getenv("HF_TOKEN");
        if (env) t = env;
    }
    return t;
}

fs::path Context::models_dir() const {
    std::string d = settings().value("download_dir", "");
    return d.empty() ? data_dir / "models" : fs::path(d);
}

json default_settings() {
    return {{"download_dir", ""},
            {"model_dirs", json::array()},
            {"hf_token", ""},
            {"hf_endpoint", ""},
            {"jit_load", true},
            {"jit_ttl_minutes", 60},           // a JIT-loaded model unloads after this long idle; 0: never
            {"jit_auto_evict", true},          // loading a JIT model unloads the previous JIT model
            {"model_defaults", json::object()},
            {"tools_in_chat", true},           // offer the MCP servers' tools to the model in chats
            {"tools_confirm", true},           // ask before each tool call (servers marked trusted do not ask)
            {"tool_rounds", 8},                // tool calls and answers a reply may go through
            {"gateway", {{"host", "127.0.0.1"}, {"port", 4848}, {"cors", false}, {"require_key", false},
                         {"autostart", false}}},
            {"load_defaults", {{"context", 0}, {"gpu_layers", -1}, {"flash_attn", "auto"}, {"parallel", 1}}},
            {"chat_defaults", {{"temperature", 0.7}, {"top_p", 0.95}, {"top_k", 40}, {"min_p", 0.05},
                               {"repeat_penalty", 1.1}, {"max_tokens", 0}}},
            {"default_system_prompt", ""}};
}

Lab::Lab(const fs::path &data_dir) {
    ctx_.data_dir = data_dir.empty() ? default_data_dir() : data_dir;
    fs::create_directories(ctx_.data_dir);
    json s = default_settings();
    s.merge_patch(read_json(ctx_.data_dir / "settings.json", json::object()));
    ctx_.set_settings(s);
    ctx_.emit_fn = [this](const std::string &kind, const json &payload) {
        std::function<void(const std::string &, const json &)> sink;
        {
            std::lock_guard<std::mutex> lock(sink_mu_);
            sink = sink_;
        }
        if (sink) sink(kind, payload);
    };
    store_ = std::make_unique<Store>(ctx_.data_dir / "lab.db");
    ctx_.store = store_.get();
    engines_ = std::make_unique<Engines>(ctx_);
    hub_ = std::make_unique<Hub>(ctx_);
    library_ = std::make_unique<Library>(ctx_);
    runtimes_ = std::make_unique<Runtimes>(ctx_, *engines_, *library_);
    rag_ = std::make_unique<Rag>(ctx_, *runtimes_);
    mcp_ = std::make_unique<Mcp>(ctx_);
    mcp_->reload();
    chat_ = std::make_unique<Chat>(ctx_, *runtimes_, *rag_, *mcp_);
    gateway_ = std::make_unique<Gateway>(ctx_, *runtimes_, *library_);
    register_methods();
    if (s["gateway"].value("autostart", false)) {
        try { gateway_->start(json::object()); } catch (...) {}
    }
}

Lab::~Lab() {
    set_event_sink(nullptr);
    gateway_.reset();
    chat_.reset();
    mcp_.reset();
    rag_.reset();
    runtimes_.reset();
    hub_.reset();
    engines_.reset();
}

void Lab::set_event_sink(std::function<void(const std::string &, const json &)> fn) {
    std::lock_guard<std::mutex> lock(sink_mu_);
    sink_ = std::move(fn);
}

json Lab::settings_view() const {
    json s = ctx_.settings();
    std::string token = s.value("hf_token", "");
    s["hf_token"] = token.empty() ? "" : "set";            // never handed back
    s["hf_token_from_env"] = token.empty() && std::getenv("HF_TOKEN") != nullptr;
    s["data_dir"] = ctx_.data_dir.string();
    s["models_dir"] = ctx_.models_dir().string();
    return s;
}

void Lab::save_settings(const json &patch) {
    json s = ctx_.settings();
    json p = patch;
    if (p.contains("hf_token") && p["hf_token"] == "set") p.erase("hf_token");   // unchanged
    s.merge_patch(p);
    ctx_.set_settings(s);
    fs::path file = ctx_.data_dir / "settings.json";
    write_json(file, s);
    ::chmod(file.c_str(), 0600);    // it can hold a token
}

std::vector<std::string> Lab::methods() const {
    std::vector<std::string> out;
    for (const auto &[k, _] : methods_) out.push_back(k);
    return out;
}

json Lab::call(const std::string &method, const json &args) {
    auto it = methods_.find(method);
    if (it == methods_.end()) throw LabError("unknown method " + method);
    return it->second(args.is_null() ? json::object() : args);
}

void Lab::register_methods() {
    auto &m = methods_;
    auto id64 = [](const json &a, const char *k) { return a.at(k).get<int64_t>(); };
    auto str = [](const json &a, const char *k) { return a.value(k, std::string()); };

    m["app.info"] = [this](const json &) {
        return json{{"name", "HyperNix Lab"}, {"version", "0.1.0"}, {"data_dir", ctx_.data_dir.string()},
                    {"models_dir", ctx_.models_dir().string()}};
    };
    m["app.methods"] = [this](const json &) { return json(methods()); };
    m["settings.get"] = [this](const json &) { return settings_view(); };
    m["settings.set"] = [this](const json &a) { save_settings(a); return settings_view(); };
    m["hardware.info"] = [](const json &) { return probe_hardware().to_json(); };

    m["engines.list"] = [this](const json &) { return engines_->list(); };
    m["engines.add"] = [this](const json &a) { return engines_->add(a); };
    m["engines.rebuild"] = [this, str](const json &a) { return engines_->rebuild(str(a, "id")); };
    m["engines.update"] = [this, str](const json &a) { return engines_->update(str(a, "id")); };
    m["engines.probe"] = [this, str](const json &a) { return engines_->probe(str(a, "id")); };
    m["engines.cancel"] = [this, str](const json &a) { engines_->cancel(str(a, "id")); return json(true); };
    m["engines.remove"] = [this, str](const json &a) { engines_->remove(str(a, "id")); return json(true); };
    m["engines.setDefault"] = [this, str](const json &a) { engines_->set_default(str(a, "id")); return engines_->list(); };
    m["engines.log"] = [this, str](const json &a) {
        fs::path f = ctx_.engines_dir() / str(a, "id") / "build.log";
        std::error_code ec;
        std::string text = fs::exists(f, ec) ? read_file(f) : "";
        if (text.size() > 200000) text = text.substr(text.size() - 200000);
        return json(text);
    };

    m["hub.search"] = [this](const json &a) { return hub_->search(a); };
    m["hub.files"] = [this, str](const json &a) { return hub_->files(str(a, "repo")); };
    m["hub.readme"] = [this, str](const json &a) { return hub_->readme(str(a, "repo")); };
    m["downloads.start"] = [this](const json &a) { return hub_->download(a); };
    m["downloads.list"] = [this](const json &) { return hub_->downloads(); };
    m["downloads.cancel"] = [this, str](const json &a) { hub_->cancel(str(a, "id")); return json(true); };
    m["downloads.clear"] = [this](const json &) { hub_->clear_finished(); return hub_->downloads(); };

    m["models.list"] = [this](const json &) { return library_->list(); };
    m["models.info"] = [this, str](const json &a) { return library_->info(str(a, "path"), a.value("context", 0ull)); };
    m["models.delete"] = [this, str](const json &a) { library_->remove(str(a, "path")); return json(true); };
    m["models.folders"] = [this](const json &) { return library_->folders(); };
    m["models.addFolder"] = [this, str](const json &a) { library_->add_folder(str(a, "path")); return library_->folders(); };
    m["models.removeFolder"] = [this, str](const json &a) { library_->remove_folder(str(a, "path")); return library_->folders(); };

    m["runtime.load"] = [this](const json &a) { return runtimes_->load(a); };
    m["models.defaults"] = [this, str](const json &a) { return runtimes_->model_defaults(str(a, "model")); };
    m["models.setDefaults"] = [this, str](const json &a) {
        json r = runtimes_->set_model_defaults(str(a, "model"), a.value("params", json()));
        const std::string path = r["model"];
        save_settings({{"model_defaults", {{path, nullptr}}}});            // replace, not merge
        if (!r["params"].is_null()) save_settings({{"model_defaults", {{path, r["params"]}}}});
        return runtimes_->model_defaults(path);
    };
    m["runtime.unload"] = [this, str](const json &a) { runtimes_->unload(str(a, "id")); return json(true); };
    m["runtime.unloadAll"] = [this](const json &) { runtimes_->unload_all(); return json(true); };
    m["runtime.list"] = [this](const json &) { return runtimes_->list(); };
    m["runtime.logs"] = [this, str](const json &a) { return runtimes_->logs(str(a, "id")); };

    m["chat.conversations"] = [this, str](const json &a) { return chat_->conversations(str(a, "search")); };
    m["chat.create"] = [this](const json &a) { return chat_->create(a); };
    m["chat.update"] = [this](const json &a) { return chat_->update(a); };
    m["chat.delete"] = [this, id64](const json &a) { chat_->remove(id64(a, "id")); return json(true); };
    m["chat.messages"] = [this, id64](const json &a) { return chat_->messages(id64(a, "conversation")); };
    m["chat.send"] = [this](const json &a) { return chat_->send(a); };
    m["chat.regenerate"] = [this, id64](const json &a) { return chat_->regenerate(id64(a, "conversation")); };
    m["chat.edit"] = [this](const json &a) { return chat_->edit(a); };
    m["chat.stop"] = [this, id64](const json &a) { chat_->stop(id64(a, "conversation")); return json(true); };
    m["chat.toolDecision"] = [this, str](const json &a) {
        chat_->decide_tool(str(a, "call"), a.value("allow", false));
        return json(true);
    };

    m["mcp.config"] = [this](const json &) { return mcp_->config(); };
    m["mcp.setConfig"] = [this](const json &a) { return mcp_->set_config(a.value("config", a)); };
    m["mcp.status"] = [this](const json &) { return mcp_->status(); };
    m["mcp.reload"] = [this](const json &) { mcp_->reload(); return mcp_->status(); };
    m["mcp.log"] = [this, str](const json &a) { return mcp_->server_log(str(a, "name")); };
    m["mcp.call"] = [this, str](const json &a) {
        return mcp_->call(str(a, "server"), str(a, "tool"), a.value("arguments", json::object()));
    };
    m["chat.export"] = [this, id64](const json &a) { return json(chat_->export_markdown(id64(a, "conversation"))); };

    m["assistants.list"] = [this](const json &) { return chat_->assistants(); };
    m["assistants.save"] = [this](const json &a) { return chat_->save_assistant(a); };
    m["assistants.delete"] = [this, id64](const json &a) { chat_->remove_assistant(id64(a, "id")); return json(true); };
    m["presets.list"] = [this](const json &) { return chat_->presets(); };
    m["presets.save"] = [this](const json &a) { return chat_->save_preset(a); };
    m["presets.export"] = [this, id64, str](const json &a) {
        chat_->export_preset(id64(a, "id"), str(a, "path"));
        return json(true);
    };
    m["presets.import"] = [this, str](const json &a) { return chat_->import_preset(str(a, "path")); };
    m["chat.truncate"] = [this, id64](const json &a) { return chat_->truncate(id64(a, "message")); };
    m["chat.duplicate"] = [this, id64](const json &a) { return chat_->duplicate(id64(a, "id")); };
    m["presets.delete"] = [this, id64](const json &a) { chat_->remove_preset(id64(a, "id")); return json(true); };

    m["datasets.list"] = [this](const json &) { return rag_->datasets(); };
    m["datasets.create"] = [this](const json &a) { return rag_->create(a); };
    m["datasets.update"] = [this](const json &a) { return rag_->update(a); };
    m["datasets.delete"] = [this, id64](const json &a) { rag_->remove(id64(a, "id")); return json(true); };
    m["datasets.documents"] = [this, id64](const json &a) { return rag_->documents(id64(a, "dataset")); };
    m["datasets.removeDocument"] = [this, id64](const json &a) { rag_->remove_document(id64(a, "id")); return json(true); };
    m["datasets.ingest"] = [this, id64](const json &a) {
        return rag_->ingest(id64(a, "dataset"), a.value("paths", json::array()).get<std::vector<std::string>>());
    };
    m["datasets.search"] = [this](const json &a) {
        return rag_->search(a.value("datasets", json::array()).get<std::vector<int64_t>>(), a.value("query", ""),
                            a.value("k", 5));
    };

    m["gateway.start"] = [this](const json &a) {
        json patch = {{"gateway", a}};
        save_settings(patch);
        return gateway_->start(a);
    };
    m["gateway.stop"] = [this](const json &) { gateway_->stop(); return gateway_->status(); };
    m["gateway.status"] = [this](const json &) { return gateway_->status(); };
    m["gateway.log"] = [this](const json &a) { return gateway_->log(a.value("limit", 200)); };
    m["gateway.usage"] = [this](const json &) { return gateway_->usage(); };
    m["keys.list"] = [this](const json &) { return gateway_->keys(); };
    m["keys.create"] = [this](const json &a) { return gateway_->create_key(a); };
    m["keys.revoke"] = [this, id64](const json &a) { gateway_->revoke_key(id64(a, "id")); return gateway_->keys(); };
}

}  // namespace hnxlab
