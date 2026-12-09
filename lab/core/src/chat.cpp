#include "chat.hpp"

#include "http.hpp"

#include <sstream>

namespace hnxlab {

namespace {

const char *SAMPLING[] = {"temperature", "top_p", "top_k", "min_p", "repeat_penalty", "presence_penalty",
                          "frequency_penalty", "seed", "stop", "max_tokens", "response_format",
                          "repeat_last_n", "typical_p", "mirostat", "mirostat_tau", "mirostat_eta"};

std::string title_from(const std::string &text) {
    std::istringstream is(text);
    std::string word, out;
    for (int i = 0; i < 8 && is >> word; ++i) out += (out.empty() ? "" : " ") + word;
    if (out.size() > 60) out = out.substr(0, 57) + "...";
    return out.empty() ? "New chat" : out;
}

}  // namespace

std::string excerpts_block(const json &hits) {
    if (hits.empty()) return "";
    std::ostringstream os;
    os << "\n\nAnswer from these excerpts when they are relevant, and cite them as [n]. "
          "If they do not hold the answer, say so.\n";
    int n = 1;
    for (const auto &h : hits)
        os << "\n[" << n++ << "] (" << h.value("name", "") << ")\n" << h.value("text", "") << "\n";
    return os.str();
}

json build_chat_request(const std::string &alias, const std::string &system, const json &history, const json &params) {
    json messages = json::array();
    if (!trim(system).empty()) messages.push_back({{"role", "system"}, {"content", system}});
    for (const auto &m : history) {
        std::string role = m.value("role", "");
        if (role != "user" && role != "assistant") continue;
        messages.push_back({{"role", role}, {"content", m.value("content", "")}});
    }
    json req = {{"model", alias}, {"messages", messages}, {"stream", true},
                {"stream_options", {{"include_usage", true}}}};
    for (const char *k : SAMPLING)
        if (params.contains(k) && !params[k].is_null()) req[k] = params[k];
    if (req.contains("max_tokens") && req["max_tokens"].is_number() && req["max_tokens"].get<int64_t>() <= 0)
        req.erase("max_tokens");
    return req;
}

Chat::~Chat() {
    {
        std::lock_guard<std::mutex> lock(mu_);
        for (auto &[id, flag] : running_) flag->store(true);
        decided_.notify_all();               // a reply waiting for a tool decision stops waiting
    }
    std::vector<std::thread> jobs;
    {
        std::lock_guard<std::mutex> lock(mu_);
        jobs.swap(jobs_);
    }
    for (auto &t : jobs)
        if (t.joinable()) t.join();
}

json Chat::conversations(const std::string &search) const {
    if (search.empty())
        return ctx_.store->query("SELECT id, title, folder, assistant_id, model, pinned, created, updated FROM conversations"
                                 " ORDER BY pinned DESC, updated DESC");
    std::string like = "%" + search + "%";
    return ctx_.store->query(
        "SELECT DISTINCT c.id, c.title, c.folder, c.assistant_id, c.model, c.pinned, c.created, c.updated"
        " FROM conversations c LEFT JOIN messages m ON m.conversation_id=c.id"
        " WHERE c.title LIKE ?1 OR m.content LIKE ?1 ORDER BY c.pinned DESC, c.updated DESC", {like});
}

json Chat::create(const json &args) {
    int64_t t = now_ms();
    std::string system = args.value("system_prompt", "");
    json params = args.value("params", json::object());
    std::string model = args.value("model", "");
    json assistant_id = args.value("assistant_id", json(nullptr));
    if (!assistant_id.is_null()) {
        json a = ctx_.store->query("SELECT * FROM assistants WHERE id=?", {assistant_id});
        if (a.empty()) throw LabError("no assistant " + assistant_id.dump());
        if (system.empty()) system = a[0]["system_prompt"];
        if (model.empty()) model = a[0]["model"];
        if (params.empty()) params = json::parse(a[0]["params"].get<std::string>());
    }
    int64_t id = ctx_.store->exec(
        "INSERT INTO conversations(title, folder, assistant_id, model, system_prompt, params, created, updated)"
        " VALUES(?,?,?,?,?,?,?,?)",
        {args.value("title", "New chat"), args.value("folder", ""), assistant_id, model, system, params.dump(), t, t});
    return ctx_.store->query("SELECT * FROM conversations WHERE id=?", {id})[0];
}

json Chat::update(const json &args) {
    int64_t id = args.at("id").get<int64_t>();
    json cur = ctx_.store->query("SELECT * FROM conversations WHERE id=?", {id});
    if (cur.empty()) throw LabError("no conversation " + std::to_string(id));
    json c = cur[0];
    for (const char *k : {"title", "folder", "pinned", "model", "system_prompt"})
        if (args.contains(k)) c[k] = args[k];
    if (args.contains("params")) c["params"] = args["params"].dump();
    ctx_.store->exec("UPDATE conversations SET title=?, folder=?, pinned=?, model=?, system_prompt=?, params=?,"
                     " updated=? WHERE id=?",
                     {c["title"], c["folder"], c["pinned"], c["model"], c["system_prompt"], c["params"], now_ms(), id});
    return ctx_.store->query("SELECT * FROM conversations WHERE id=?", {id})[0];
}

void Chat::remove(int64_t id) {
    stop(id);
    ctx_.store->exec("DELETE FROM messages WHERE conversation_id=?", {id});
    ctx_.store->exec("DELETE FROM conversations WHERE id=?", {id});
}

json Chat::messages(int64_t conversation) const {
    json rows = ctx_.store->query("SELECT * FROM messages WHERE conversation_id=? ORDER BY id", {conversation});
    for (auto &r : rows) r["meta"] = json::parse(r["meta"].get<std::string>());
    return rows;
}

std::string Chat::runtime_for(const std::string &model) {
    std::string rt = model.empty() ? "" : runtimes_.find(model);
    if (!rt.empty()) return rt;
    if (model.empty()) {
        json all = runtimes_.list();
        for (const auto &r : all)
            if (r["state"] == "ready" && !r.value("embedding", false)) return r["id"];
        throw LabError("no model is loaded: pick one at the top to load it");
    }
    if (!ctx_.settings().value("jit_load", true)) throw LabError(model + " is not loaded");
    return runtimes_.load_and_wait({{"model", model}, {"jit", true}})["id"];
}

json Chat::send(const json &args) {
    int64_t conv = args.at("conversation").get<int64_t>();
    json cur = ctx_.store->query("SELECT * FROM conversations WHERE id=?", {conv});
    if (cur.empty()) throw LabError("no conversation " + std::to_string(conv));
    {
        std::lock_guard<std::mutex> lock(mu_);
        auto it = running_.find(conv);
        if (it != running_.end() && !it->second->load()) throw LabError("this chat is still answering");
    }
    std::string text = args.value("text", "");
    json attachments = json::array();
    for (const auto &p : args.value("attachments", json::array())) {
        fs::path path = p.get<std::string>();
        std::string body = extract_text(path);
        if (body.size() > 60000) body = body.substr(0, 60000) + "\n[...]";
        text += "\n\n--- " + path.filename().string() + " ---\n" + body;
        attachments.push_back(path.filename().string());
    }
    if (trim(text).empty()) throw LabError("nothing to send");
    int64_t t = now_ms();
    int64_t user = ctx_.store->exec("INSERT INTO messages(conversation_id, role, content, meta, created) VALUES(?,?,?,?,?)",
                                    {conv, "user", text, json{{"attachments", attachments}}.dump(), t});
    if (cur[0]["title"] == "New chat") ctx_.store->exec("UPDATE conversations SET title=? WHERE id=?", {title_from(args.value("text", text)), conv});
    int64_t reply = ctx_.store->exec("INSERT INTO messages(conversation_id, role, content, meta, created) VALUES(?,?,?,?,?)",
                                     {conv, "assistant", "", json{{"streaming", true}}.dump(), t + 1});
    ctx_.store->exec("UPDATE conversations SET updated=? WHERE id=?", {t, conv});
    {
        std::lock_guard<std::mutex> lock(mu_);
        running_[conv] = std::make_shared<std::atomic<bool>>(false);
        jobs_.emplace_back([this, conv, reply] { generate(conv, reply); });
    }
    return {{"conversation", conv}, {"user_message", user}, {"message", reply}};
}

void Chat::generate(int64_t conv, int64_t message) {
    std::shared_ptr<std::atomic<bool>> cancel;
    {
        std::lock_guard<std::mutex> lock(mu_);
        cancel = running_[conv];
    }
    std::string content, reasoning;
    json meta = json::object();
    int64_t t0 = now_ms();
    try {
        json c = ctx_.store->query("SELECT * FROM conversations WHERE id=?", {conv})[0];
        json params = json::parse(c["params"].get<std::string>());
        std::string system = c["system_prompt"];
        json history = ctx_.store->query("SELECT role, content FROM messages WHERE conversation_id=? AND id<? ORDER BY id",
                                         {conv, message});
        // An assistant with datasets: retrieve for the newest question.
        if (!c["assistant_id"].is_null()) {
            json a = ctx_.store->query("SELECT * FROM assistants WHERE id=?", {c["assistant_id"]});
            if (!a.empty()) {
                std::vector<int64_t> ds = json::parse(a[0]["datasets"].get<std::string>()).get<std::vector<int64_t>>();
                if (!ds.empty() && !history.empty()) {
                    ctx_.emit("chat.status", {{"conversation", conv}, {"message", message}, {"status", "searching"}});
                    json hits = rag_.search(ds, history.back()["content"], static_cast<int>(a[0].value("top_k", 4)));
                    system += excerpts_block(hits);
                    json cites = json::array();
                    for (const auto &h : hits)
                        cites.push_back({{"name", h["name"]}, {"path", h["path"]}, {"score", h["score"]},
                                         {"text", h["text"].get<std::string>().substr(0, 400)}});
                    meta["citations"] = cites;
                }
            }
        }
        ctx_.emit("chat.status", {{"conversation", conv}, {"message", message}, {"status", "loading"}});
        std::string rt = runtime_for(c["model"]);
        json r = runtimes_.get(rt);
        meta["model"] = r["alias"];
        meta["runtime"] = rt;
        ctx_.emit("chat.status", {{"conversation", conv}, {"message", message}, {"status", "generating"}});
        json req = build_chat_request(r["alias"], system, history, params);
        // MCP tools, unless the chat turned them off ("tools": false in its parameters).
        json tools = json::array();
        if (ctx_.settings().value("tools_in_chat", true) && params.value("tools", true)) {
            // Servers start in the background when the Lab opens; a first message sent right away
            // waits for them (a little) rather than going out without their tools.
            mcp_.wait_ready(15000);
            tools = mcp_.openai_tools();
        }
        HttpOptions o;
        o.timeout_ms = 0;
        o.cancel = cancel.get();
        int64_t first = 0;
        json usage, timings, tool_log = json::array();
        std::string finish;
        const int max_rounds = ctx_.settings().value("tool_rounds", 8);
        for (int round = 0;; ++round) {
            if (!tools.empty()) req["tools"] = tools;
            else req.erase("tools");
            std::map<int, json> calls;        // index -> {id, name, arguments}
            std::string said;                  // this round's text, for the history the tools see
            long status = 0;
            try {
            status = http_sse(r["url"].get<std::string>() + "/v1/chat/completions", req.dump(), o, [&](const std::string &data) {
                if (data == "[DONE]") return;
                json j;
                try { j = json::parse(data); } catch (...) { return; }
                if (j.contains("usage") && !j["usage"].is_null()) usage = j["usage"];
                if (j.contains("timings")) timings = j["timings"];
                for (const auto &ch : j.value("choices", json::array())) {
                    const json delta = ch.value("delta", json::object());
                    std::string d = delta.contains("content") && delta["content"].is_string() ? delta["content"].get<std::string>() : "";
                    std::string rd = delta.contains("reasoning_content") && delta["reasoning_content"].is_string()
                                         ? delta["reasoning_content"].get<std::string>() : "";
                    if (!d.empty() || !rd.empty()) {
                        if (!first) first = now_ms();
                        content += d;
                        said += d;
                        reasoning += rd;
                        ctx_.emit("chat.token", {{"conversation", conv}, {"message", message}, {"delta", d},
                                                 {"reasoning", rd}});
                    }
                    for (const auto &tc : delta.value("tool_calls", json::array())) {
                        json &c = calls[tc.value("index", 0)];
                        if (c.is_null()) c = {{"id", ""}, {"name", ""}, {"arguments", ""}};
                        if (tc.contains("id") && tc["id"].is_string()) c["id"] = c["id"].get<std::string>() + tc["id"].get<std::string>();
                        const json fn = tc.value("function", json::object());
                        if (fn.contains("name") && fn["name"].is_string()) c["name"] = c["name"].get<std::string>() + fn["name"].get<std::string>();
                        if (fn.contains("arguments") && fn["arguments"].is_string())
                            c["arguments"] = c["arguments"].get<std::string>() + fn["arguments"].get<std::string>();
                    }
                    if (ch.contains("finish_reason") && ch["finish_reason"].is_string()) finish = ch["finish_reason"];
                }
            });
            } catch (const LabError &e) {
                // The engine refused the request with tools (a chat template that takes none, or no
                // --jinja): answer without them rather than not at all.
                if (tools.empty() || round != 0 || !content.empty() || std::string(e.what()).rfind("HTTP ", 0) != 0) throw;
                meta["tools_unavailable"] = true;
                tools = json::array();
                continue;
            }
            if (status >= 400) throw LabError("the engine answered HTTP " + std::to_string(status));
            if (cancel->load() || calls.empty()) break;
            if (round + 1 >= max_rounds) {
                meta["tool_rounds_exhausted"] = true;
                break;
            }
            // Run the calls, then let the model read their results.
            json assistant = {{"role", "assistant"}, {"content", said}, {"tool_calls", json::array()}};
            for (auto &[i, c] : calls) {
                if (c["id"].get<std::string>().empty()) c["id"] = "call_" + std::to_string(message) + "_" + std::to_string(round) + "_" + std::to_string(i);
                assistant["tool_calls"].push_back({{"id", c["id"]}, {"type", "function"},
                                                   {"function", {{"name", c["name"]}, {"arguments", c["arguments"]}}}});
            }
            req["messages"].push_back(assistant);
            for (auto &[i, c] : calls) {
                const std::string id = c["id"], name = c["name"];
                json args = json::object();
                bool bad_args = false;
                try {
                    std::string a = c["arguments"];
                    args = trim(a).empty() ? json::object() : json::parse(a);
                } catch (...) {
                    bad_args = true;
                }
                auto [server, tool] = mcp_.resolve(name);
                json entry = {{"id", id}, {"name", name}, {"server", server}, {"tool", tool}, {"arguments", args},
                              {"at", content.size()}};  // where in the answer's text the call came
                std::string result;
                bool is_error = false;
                if (server.empty()) {
                    result = "There is no tool called " + name + ".";
                    is_error = true;
                } else if (bad_args) {
                    result = "The arguments were not valid JSON: " + c["arguments"].get<std::string>();
                    is_error = true;
                } else {
                    bool allowed = true;
                    if (!mcp_.trusted(server) && ctx_.settings().value("tools_confirm", true)) {
                        ctx_.emit("chat.tool", {{"conversation", conv}, {"message", message}, {"call", entry}, {"state", "asking"}});
                        allowed = await_decision(id, *cancel);
                    }
                    if (!allowed) {
                        result = "The user declined this tool call.";
                        entry["declined"] = true;
                    } else {
                        ctx_.emit("chat.tool", {{"conversation", conv}, {"message", message}, {"call", entry}, {"state", "running"}});
                        try {
                            json out = mcp_.call(server, tool, args);
                            result = out.value("text", "");
                            is_error = out.value("is_error", false);
                        } catch (const std::exception &e) {
                            result = std::string("The tool failed: ") + e.what();
                            is_error = true;
                        }
                    }
                }
                if (result.size() > 24000) result = result.substr(0, 24000) + "\n[...]";
                entry["result"] = result.size() > 4000 ? result.substr(0, 4000) + "\n[...]" : result;
                entry["is_error"] = is_error;
                tool_log.push_back(entry);
                ctx_.emit("chat.tool", {{"conversation", conv}, {"message", message}, {"call", entry}, {"state", "done"}});
                req["messages"].push_back({{"role", "tool"}, {"tool_call_id", id}, {"content", result}});
                if (cancel->load()) break;
            }
            meta["tool_calls"] = tool_log;
            if (cancel->load()) break;
            if (!content.empty() && content.back() != '\n') {
                content += "\n\n";
                ctx_.emit("chat.token", {{"conversation", conv}, {"message", message}, {"delta", "\n\n"}, {"reasoning", ""}});
            }
        }
        int64_t t1 = now_ms();
        meta["finish_reason"] = cancel->load() ? "stopped" : finish;
        meta["ttft_ms"] = first ? first - t0 : 0;
        meta["ms"] = t1 - t0;
        if (!usage.is_null()) meta["usage"] = usage;
        if (!timings.is_null()) {
            meta["tokens_per_second"] = timings.value("predicted_per_second", 0.0);
            meta["prompt_per_second"] = timings.value("prompt_per_second", 0.0);
            meta["completion_tokens"] = timings.value("predicted_n", 0);
        }
    } catch (const std::exception &ex) {
        meta["error"] = ex.what();
    }
    if (!reasoning.empty()) meta["reasoning"] = reasoning;
    ctx_.store->exec("UPDATE messages SET content=?, meta=? WHERE id=?", {content, meta.dump(), message});
    {
        std::lock_guard<std::mutex> lock(mu_);
        running_[conv]->store(true);
    }
    ctx_.emit("chat.done", {{"conversation", conv}, {"message", message}, {"content", content}, {"meta", meta}});
}

json Chat::regenerate(int64_t conv) {
    json last = ctx_.store->query("SELECT * FROM messages WHERE conversation_id=? ORDER BY id DESC LIMIT 1", {conv});
    if (last.empty()) throw LabError("nothing to regenerate");
    if (last[0]["role"] == "assistant") ctx_.store->exec("DELETE FROM messages WHERE id=?", {last[0]["id"]});
    json user = ctx_.store->query("SELECT * FROM messages WHERE conversation_id=? AND role='user' ORDER BY id DESC LIMIT 1", {conv});
    if (user.empty()) throw LabError("no question to answer again");
    int64_t reply = ctx_.store->exec("INSERT INTO messages(conversation_id, role, content, meta, created) VALUES(?,?,?,?,?)",
                                     {conv, "assistant", "", json{{"streaming", true}}.dump(), now_ms()});
    std::lock_guard<std::mutex> lock(mu_);
    running_[conv] = std::make_shared<std::atomic<bool>>(false);
    jobs_.emplace_back([this, conv, reply] { generate(conv, reply); });
    return {{"conversation", conv}, {"message", reply}};
}

json Chat::edit(const json &args) {
    int64_t id = args.at("message").get<int64_t>();
    json m = ctx_.store->query("SELECT * FROM messages WHERE id=?", {id});
    if (m.empty()) throw LabError("no message " + std::to_string(id));
    int64_t conv = m[0]["conversation_id"];
    ctx_.store->exec("UPDATE messages SET content=? WHERE id=?", {args.value("content", ""), id});
    ctx_.store->exec("DELETE FROM messages WHERE conversation_id=? AND id>?", {conv, id});
    if (m[0]["role"] == "user" && args.value("resend", true)) {
        int64_t reply = ctx_.store->exec("INSERT INTO messages(conversation_id, role, content, meta, created) VALUES(?,?,?,?,?)",
                                         {conv, "assistant", "", json{{"streaming", true}}.dump(), now_ms()});
        std::lock_guard<std::mutex> lock(mu_);
        running_[conv] = std::make_shared<std::atomic<bool>>(false);
        jobs_.emplace_back([this, conv, reply] { generate(conv, reply); });
        return {{"conversation", conv}, {"message", reply}};
    }
    return {{"conversation", conv}};
}

void Chat::stop(int64_t conv) {
    std::lock_guard<std::mutex> lock(mu_);
    auto it = running_.find(conv);
    if (it != running_.end()) it->second->store(true);
    decided_.notify_all();
}

void Chat::decide_tool(const std::string &call, bool allow) {
    std::lock_guard<std::mutex> lock(mu_);
    decisions_[call] = allow;
    decided_.notify_all();
}

bool Chat::await_decision(const std::string &call, const std::atomic<bool> &cancel) {
    std::unique_lock<std::mutex> lock(mu_);
    // Ten minutes, then the call is declined: nobody is there to answer.
    bool got = decided_.wait_for(lock, std::chrono::minutes(10), [&] { return decisions_.count(call) || cancel.load(); });
    if (!got || !decisions_.count(call)) return false;
    bool allow = decisions_[call];
    decisions_.erase(call);
    return allow;
}

std::string Chat::export_markdown(int64_t conv) const {
    json c = ctx_.store->query("SELECT * FROM conversations WHERE id=?", {conv});
    if (c.empty()) throw LabError("no conversation " + std::to_string(conv));
    std::ostringstream os;
    os << "# " << c[0]["title"].get<std::string>() << "\n\n";
    if (!c[0]["system_prompt"].get<std::string>().empty())
        os << "> System: " << c[0]["system_prompt"].get<std::string>() << "\n\n";
    for (const auto &m : messages(conv))
        os << "**" << (m["role"] == "user" ? "You" : "Assistant") << "**\n\n" << m["content"].get<std::string>() << "\n\n";
    return os.str();
}

json Chat::assistants() const {
    json rows = ctx_.store->query("SELECT * FROM assistants ORDER BY name");
    for (auto &r : rows) {
        r["params"] = json::parse(r["params"].get<std::string>());
        r["datasets"] = json::parse(r["datasets"].get<std::string>());
    }
    return rows;
}

json Chat::save_assistant(const json &args) {
    std::string name = trim(args.value("name", ""));
    if (name.empty()) throw LabError("an assistant needs a name");
    json values = {name, args.value("description", ""), args.value("system_prompt", ""), args.value("model", ""),
                   args.value("params", json::object()).dump(), args.value("datasets", json::array()).dump(),
                   args.value("top_k", 4)};
    if (args.contains("id") && !args["id"].is_null()) {
        values.push_back(args["id"]);
        ctx_.store->exec("UPDATE assistants SET name=?, description=?, system_prompt=?, model=?, params=?, datasets=?,"
                         " top_k=? WHERE id=?", values);
        return args;
    }
    values.push_back(now_ms());
    int64_t id = ctx_.store->exec("INSERT INTO assistants(name, description, system_prompt, model, params, datasets, top_k,"
                                  " created) VALUES(?,?,?,?,?,?,?,?)", values);
    json out = args;
    out["id"] = id;
    return out;
}

void Chat::remove_assistant(int64_t id) { ctx_.store->exec("DELETE FROM assistants WHERE id=?", {id}); }

json Chat::presets() const {
    json rows = ctx_.store->query("SELECT * FROM presets ORDER BY name");
    for (auto &r : rows) r["body"] = json::parse(r["body"].get<std::string>());
    return rows;
}

json Chat::save_preset(const json &args) {
    std::string name = trim(args.value("name", ""));
    if (name.empty()) throw LabError("a preset needs a name");
    ctx_.store->exec("INSERT INTO presets(name, body, created) VALUES(?,?,?) ON CONFLICT(name) DO UPDATE SET body=excluded.body",
                     {name, args.value("body", json::object()).dump(), now_ms()});
    json row = ctx_.store->query("SELECT * FROM presets WHERE name=?", {name})[0];
    row["body"] = json::parse(row["body"].get<std::string>());
    return row;
}

void Chat::remove_preset(int64_t id) { ctx_.store->exec("DELETE FROM presets WHERE id=?", {id}); }

json Chat::duplicate(int64_t id) {
    json cur = ctx_.store->query("SELECT * FROM conversations WHERE id=?", {id});
    if (cur.empty()) throw LabError("no conversation " + std::to_string(id));
    const json &c = cur[0];
    int64_t t = now_ms();
    int64_t copy = ctx_.store->exec(
        "INSERT INTO conversations(title, folder, assistant_id, model, system_prompt, params, pinned, created, updated)"
        " VALUES(?,?,?,?,?,?,0,?,?)",
        {c["title"].get<std::string>() + " (copy)", c["folder"], c["assistant_id"], c["model"], c["system_prompt"],
         c["params"], t, t});
    // Messages in order, attachments (in meta) included.
    ctx_.store->exec("INSERT INTO messages(conversation_id, role, content, meta, created)"
                     " SELECT ?, role, content, meta, created FROM messages WHERE conversation_id=? ORDER BY id",
                     {copy, id});
    return ctx_.store->query("SELECT * FROM conversations WHERE id=?", {copy})[0];
}

json Chat::truncate(int64_t message) {
    json m = ctx_.store->query("SELECT * FROM messages WHERE id=?", {message});
    if (m.empty()) throw LabError("no message " + std::to_string(message));
    int64_t conv = m[0]["conversation_id"];
    {
        std::lock_guard<std::mutex> lock(mu_);
        auto it = running_.find(conv);
        if (it != running_.end() && !it->second->load()) throw LabError("this chat is still answering");
    }
    ctx_.store->exec("DELETE FROM messages WHERE conversation_id=? AND id>=?", {conv, message});
    ctx_.store->exec("UPDATE conversations SET updated=? WHERE id=?", {now_ms(), conv});
    return {{"conversation", conv}, {"removed", m[0]}};
}

static const char *PRESET_FORMAT = "hnxlab-preset/1";

void Chat::export_preset(int64_t id, const fs::path &path) const {
    json rows = ctx_.store->query("SELECT * FROM presets WHERE id=?", {id});
    if (rows.empty()) throw LabError("no preset " + std::to_string(id));
    write_json(path, {{"format", PRESET_FORMAT}, {"name", rows[0]["name"]},
                      {"body", json::parse(rows[0]["body"].get<std::string>())}});
}

json Chat::import_preset(const fs::path &path) {
    json j = read_json(path, json());
    if (!j.is_object() || j.value("format", "") != PRESET_FORMAT || !j.contains("body") || !j["body"].is_object())
        throw LabError(path.string() + " is not a HyperNix Lab preset");
    // Only what a preset holds: a system prompt and sampling parameters.
    json body = json::object();
    for (const char *k : {"system_prompt", "params"})
        if (j["body"].contains(k)) body[k] = j["body"][k];
    return save_preset({{"name", j.value("name", path.stem().string())}, {"body", body}});
}

}  // namespace hnxlab
