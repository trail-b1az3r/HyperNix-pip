#include "library.hpp"

#include "hardware.hpp"

#include <algorithm>
#include <set>

namespace hnxlab {

json Library::folders() const {
    json dirs = json::array();
    dirs.push_back(ctx_.models_dir().string());
    for (const auto &d : ctx_.settings().value("model_dirs", json::array()))
        if (d.get<std::string>() != ctx_.models_dir().string()) dirs.push_back(d);
    return dirs;
}

void Library::add_folder(const std::string &path) {
    std::error_code ec;
    fs::path p = fs::canonical(path, ec);
    if (ec || !fs::is_directory(p)) throw LabError(path + " is not a folder");
    json s = ctx_.settings();
    json dirs = s.value("model_dirs", json::array());
    for (const auto &d : dirs)
        if (d == p.string()) return;
    dirs.push_back(p.string());
    s["model_dirs"] = dirs;
    ctx_.set_settings(s);
    write_json(ctx_.data_dir / "settings.json", s);
}

void Library::remove_folder(const std::string &path) {
    json s = ctx_.settings();
    json kept = json::array();
    for (const auto &d : s.value("model_dirs", json::array()))
        if (d != path) kept.push_back(d);
    s["model_dirs"] = kept;
    ctx_.set_settings(s);
    write_json(ctx_.data_dir / "settings.json", s);
}

json Library::describe(const fs::path &path, const fs::path &root) {
    std::error_code ec;
    int64_t mtime = static_cast<int64_t>(fs::last_write_time(path, ec).time_since_epoch().count());
    {
        std::lock_guard<std::mutex> lock(mu_);
        auto it = cache_.find(path.string());
        if (it != cache_.end() && it->second.first == mtime) return it->second.second;
    }
    std::string name = path.filename().string();
    ShardName sh = shard_of(name);
    uint64_t bytes = fs::file_size(path, ec);
    std::vector<std::string> shard_files{path.string()};
    if (sh.count > 1) {
        for (int i = 2; i <= sh.count; ++i) {
            char buf[64];
            std::snprintf(buf, sizeof buf, "-%05d-of-%05d.gguf", i, sh.count);
            fs::path other = path.parent_path() / (sh.base + buf);
            if (fs::exists(other, ec)) {
                bytes += fs::file_size(other, ec);
                shard_files.push_back(other.string());
            }
        }
    }
    fs::path rel = fs::relative(path, root, ec);
    auto parts = split(rel.parent_path().string(), '/');
    std::string repo = parts.size() >= 2 ? parts[0] + "/" + parts[1] : rel.parent_path().string();
    json entry = {{"id", path.string()}, {"path", path.string()}, {"file", name}, {"name", sh.base},
                  {"repo", repo}, {"quant", quant_from_name(name)}, {"bytes", bytes}, {"size", human_bytes(bytes)},
                  {"shards", sh.count}, {"shard_files", shard_files},
                  {"complete", sh.count == 0 || static_cast<int>(shard_files.size()) == sh.count},
                  {"modified", mtime}};
    try {
        GgufInfo g = read_gguf(path);
        entry["arch"] = g.architecture;
        entry["title"] = g.name.empty() ? sh.base : g.name;
        entry["parameters"] = g.parameters;
        entry["context_length"] = g.context_length;
        entry["layers"] = g.block_count;
        entry["vision"] = g.has_vision;
        entry["kind"] = g.architecture == "clip" ? "projector"
                        : (g.metadata.contains(g.architecture + ".pooling_type") ? "embedding" : "llm");
    } catch (const std::exception &ex) {
        entry["error"] = ex.what();
        entry["kind"] = "unknown";
    }
    std::lock_guard<std::mutex> lock(mu_);
    cache_[path.string()] = {mtime, entry};
    return entry;
}

json Library::list() {
    json out = json::array();
    std::set<std::string> seen;
    for (const auto &dir : folders()) {
        fs::path root = dir.get<std::string>();
        std::error_code ec;
        if (!fs::is_directory(root, ec)) continue;
        auto it = fs::recursive_directory_iterator(root, fs::directory_options::skip_permission_denied |
                                                         fs::directory_options::follow_directory_symlink, ec);
        for (; it != fs::recursive_directory_iterator(); it.increment(ec)) {
            if (ec) break;
            if (it.depth() > 6) { it.disable_recursion_pending(); continue; }
            const fs::path &p = it->path();
            if (!it->is_regular_file(ec) || !ends_with(lower(p.filename().string()), ".gguf")) continue;
            ShardName sh = shard_of(p.filename().string());
            if (sh.count > 1 && sh.index != 1) continue;     // the first shard stands for the set
            std::string key = fs::weakly_canonical(p, ec).string();
            if (!seen.insert(key).second) continue;
            out.push_back(describe(p, root));
        }
    }
    std::sort(out.begin(), out.end(), [](const json &a, const json &b) { return a["modified"] > b["modified"]; });
    return out;
}

json Library::info(const std::string &path, uint64_t context) {
    fs::path p = path;
    std::error_code ec;
    if (!fs::is_regular_file(p, ec)) throw LabError("no model at " + path);
    GgufInfo g = read_gguf(p);
    json entry = describe(p, p.parent_path());
    uint64_t ctx = context ? context : std::min<uint64_t>(g.context_length ? g.context_length : 4096, 8192);
    MemoryEstimate m = estimate_memory(g, entry["bytes"].get<uint64_t>(), ctx);
    Hardware hw = probe_hardware();
    entry["gguf"] = g.to_json();
    entry["estimate"] = {{"context", ctx}, {"weights", m.weights}, {"kv_cache", m.kv_cache}, {"total", m.total()},
                         {"total_human", human_bytes(m.total())}, {"fit", fit_for(hw, m.total())}};
    entry["chat_template"] = g.chat_template.substr(0, 20000);
    return entry;
}

void Library::remove(const std::string &path) {
    // Only files the library lists can be deleted, and only GGUF files.
    json all = list();
    for (const auto &m : all) {
        if (m["path"] != path) continue;
        std::error_code ec;
        for (const auto &f : m["shard_files"]) fs::remove(f.get<std::string>(), ec);
        fs::path dir = fs::path(path).parent_path();
        if (fs::is_empty(dir, ec)) fs::remove(dir, ec);
        std::lock_guard<std::mutex> lock(mu_);
        cache_.erase(path);
        return;
    }
    throw LabError(path + " is not a model in the library");
}

std::string Library::resolve(const std::string &name) {
    std::error_code ec;
    if (fs::is_regular_file(name, ec)) return name;
    json all = list();
    for (const auto &m : all)
        if (m["file"] == name || m["name"] == name || m["repo"] == name || m.value("title", "") == name)
            return m["path"];
    std::string want = lower(name);
    for (const auto &m : all)
        if (lower(m["name"].get<std::string>()).find(want) != std::string::npos) return m["path"];
    throw LabError("no model called " + name + " in the library");
}

}  // namespace hnxlab
