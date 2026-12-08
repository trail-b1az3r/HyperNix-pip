#include "hub.hpp"

#include "hardware.hpp"

#include <curl/curl.h>

#include <algorithm>
#include <map>

namespace hnxlab {

namespace {

std::string urlencode(const std::string &s) {
    char *e = curl_easy_escape(nullptr, s.c_str(), static_cast<int>(s.size()));
    std::string out = e ? e : "";
    curl_free(e);
    return out;
}

std::string encode_path(const std::string &path) {
    std::string out;
    for (const auto &part : split(path, '/')) out += (out.empty() ? "" : "/") + urlencode(part);
    return out;
}

void check_repo(const std::string &repo) {
    auto parts = split(repo, '/');
    if (parts.size() != 2 || parts[0].empty() || parts[1].empty() || repo.find("..") != std::string::npos)
        throw LabError("a repo is owner/name, not " + repo);
}

}  // namespace

Hub::Hub(Context &ctx) : ctx_(ctx) {
    downloads_ = read_json(ctx_.data_dir / "downloads.json", json::array());
    for (auto &d : downloads_)
        if (d.value("state", "") == "downloading" || d.value("state", "") == "queued") d["state"] = "paused";
}

Hub::~Hub() {
    {
        std::lock_guard<std::mutex> lock(mu_);
        for (auto &[id, flag] : cancels_) flag->store(true);
    }
    for (auto &[id, t] : jobs_)
        if (t.joinable()) t.join();
}

std::string Hub::endpoint() const {
    std::string e = ctx_.settings().value("hf_endpoint", "");
    if (e.empty()) {
        const char *env = std::getenv("HF_ENDPOINT");
        e = env ? env : "https://huggingface.co";
    }
    while (!e.empty() && e.back() == '/') e.pop_back();
    return e;
}

HttpOptions Hub::options() const {
    HttpOptions o;
    std::string token = ctx_.hf_token();
    if (!token.empty()) o.headers["Authorization"] = "Bearer " + token;
    return o;
}

json Hub::search(const json &args) const {
    std::string q = trim(args.value("query", ""));
    std::string sort = args.value("sort", "downloads");
    int limit = std::clamp(args.value("limit", 40), 1, 100);
    std::map<std::string, std::string> sorts = {{"downloads", "downloads"}, {"likes", "likes"},
                                                {"trending", "trendingScore"}, {"recent", "lastModified"}};
    std::string url = endpoint() + "/api/models?filter=gguf&full=false&limit=" + std::to_string(limit) +
                      "&sort=" + (sorts.count(sort) ? sorts[sort] : "downloads") + "&direction=-1";
    if (!q.empty()) url += "&search=" + urlencode(q);
    if (args.contains("author") && !args["author"].get<std::string>().empty())
        url += "&author=" + urlencode(args["author"].get<std::string>());
    json raw = http_json("GET", url, nullptr, options());
    json out = json::array();
    for (const auto &m : raw) {
        std::string id = m.value("id", m.value("modelId", ""));
        auto parts = split(id, '/');
        out.push_back({{"repo", id}, {"author", parts.size() > 1 ? parts[0] : ""},
                       {"name", parts.back()}, {"downloads", m.value("downloads", 0)},
                       {"likes", m.value("likes", 0)}, {"updated", m.value("lastModified", "")},
                       {"pipeline", m.value("pipeline_tag", "")}, {"tags", m.value("tags", json::array())},
                       {"gated", m.contains("gated") && !m["gated"].is_boolean() ? true : m.value("gated", false)}});
    }
    return out;
}

json Hub::files(const std::string &repo) const {
    check_repo(repo);
    json tree = http_json("GET", endpoint() + "/api/models/" + repo + "/tree/main?recursive=true", nullptr, options());
    Hardware hw = probe_hardware();
    struct Group { std::string base, quant, dir; uint64_t bytes = 0; std::vector<std::string> files; int count = 0; };
    std::map<std::string, Group> groups;
    std::vector<std::string> projectors;
    for (const auto &f : tree) {
        if (f.value("type", "") != "file") continue;
        std::string path = f.value("path", "");
        if (!ends_with(lower(path), ".gguf")) continue;
        std::string name = fs::path(path).filename().string();
        uint64_t size = f.contains("lfs") ? f["lfs"].value("size", 0ull) : f.value("size", 0ull);
        if (lower(name).find("mmproj") != std::string::npos) {
            projectors.push_back(path);
            continue;
        }
        ShardName sh = shard_of(name);
        std::string key = fs::path(path).parent_path().string() + "/" + sh.base;
        Group &g = groups[key];
        g.base = sh.base;
        g.dir = fs::path(path).parent_path().string();
        g.quant = quant_from_name(name);
        g.bytes += size;
        g.count = sh.count;
        g.files.push_back(path);
    }
    json out = json::array();
    for (auto &[key, g] : groups) {
        std::sort(g.files.begin(), g.files.end());
        out.push_back({{"name", g.base + ".gguf"}, {"quant", g.quant}, {"bytes", g.bytes},
                       {"size", human_bytes(g.bytes)}, {"files", g.files},
                       {"shards", g.count}, {"complete", g.count == 0 || static_cast<int>(g.files.size()) == g.count},
                       {"fit", fit_for(hw, g.bytes)}});
    }
    std::sort(out.begin(), out.end(), [](const json &a, const json &b) { return a["bytes"] < b["bytes"]; });
    return {{"repo", repo}, {"models", out}, {"projectors", projectors}};
}

json Hub::readme(const std::string &repo) const {
    check_repo(repo);
    HttpResponse r = http_request("GET", endpoint() + "/" + repo + "/raw/main/README.md", "", options());
    return {{"repo", repo}, {"markdown", r.status == 200 ? r.body : ""}};
}

void Hub::set(const std::string &id, const json &patch) {
    json snapshot;
    {
        std::lock_guard<std::mutex> lock(mu_);
        for (auto &d : downloads_)
            if (d["id"] == id) {
                d.update(patch);
                snapshot = d;
            }
        write_json(ctx_.data_dir / "downloads.json", downloads_);
    }
    if (!snapshot.is_null()) ctx_.emit("download.progress", snapshot);
}

json Hub::download(const json &args) {
    std::string repo = args.value("repo", "");
    check_repo(repo);
    std::vector<std::string> files;
    if (args.contains("files")) files = args["files"].get<std::vector<std::string>>();
    else files.push_back(args.value("file", ""));
    for (const auto &f : files)
        if (f.empty() || f.find("..") != std::string::npos || f[0] == '/') throw LabError("bad file name " + f);
    fs::path dest_dir = ctx_.models_dir() / split(repo, '/')[0] / split(repo, '/')[1];
    std::string id = new_id("dl");
    json rec = {{"id", id}, {"repo", repo}, {"files", files}, {"dest", dest_dir.string()},
                {"state", "queued"}, {"done", 0}, {"total", args.value("bytes", 0ull)}, {"error", ""},
                {"started", now_ms()}, {"speed", 0}};
    {
        std::lock_guard<std::mutex> lock(mu_);
        downloads_.push_back(rec);
        cancels_[id] = std::make_shared<std::atomic<bool>>(false);
    }
    auto cancel = cancels_[id];
    HttpOptions base = options();
    std::string ep = endpoint();
    std::thread t([this, id, repo, files, dest_dir, cancel, base, ep] {
        uint64_t before = 0;
        int64_t t0 = now_ms();
        try {
            set(id, {{"state", "downloading"}});
            for (const auto &f : files) {
                HttpOptions o = base;
                o.cancel = cancel.get();
                fs::path dest = dest_dir / f;
                std::error_code ec;
                if (fs::exists(dest, ec)) {
                    before += fs::file_size(dest, ec);
                    continue;
                }
                std::string url = ep + "/" + repo + "/resolve/main/" + encode_path(f) + "?download=true";
                uint64_t base_done = before;
                http_download(url, dest, o, [&](uint64_t done, uint64_t total) {
                    double secs = std::max(0.001, (now_ms() - t0) / 1000.0);
                    set(id, {{"done", base_done + done}, {"file", f}, {"file_total", total},
                             {"speed", static_cast<uint64_t>((base_done + done) / secs)}});
                });
                before += fs::file_size(dest, ec);
            }
            set(id, {{"state", "done"}, {"done", before}, {"total", before}, {"finished", now_ms()},
                     {"path", (dest_dir / files.front()).string()}});
            ctx_.emit("library.changed", {{"path", (dest_dir / files.front()).string()}});
        } catch (const std::exception &ex) {
            set(id, {{"state", cancel->load() ? "cancelled" : "failed"}, {"error", ex.what()}});
        }
    });
    std::lock_guard<std::mutex> lock(mu_);
    jobs_[id] = std::move(t);
    return rec;
}

json Hub::downloads() const {
    std::lock_guard<std::mutex> lock(mu_);
    return downloads_;
}

void Hub::cancel(const std::string &id) {
    std::lock_guard<std::mutex> lock(mu_);
    auto it = cancels_.find(id);
    if (it != cancels_.end()) it->second->store(true);
}

void Hub::clear_finished() {
    std::lock_guard<std::mutex> lock(mu_);
    json kept = json::array();
    for (const auto &d : downloads_) {
        std::string st = d.value("state", "");
        if (st == "downloading" || st == "queued") kept.push_back(d);
    }
    downloads_ = kept;
    write_json(ctx_.data_dir / "downloads.json", downloads_);
}

}  // namespace hnxlab
