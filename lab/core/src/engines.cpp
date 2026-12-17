#include "engines.hpp"

#include <algorithm>
#include <cstdlib>
#include <fstream>
#include <tuple>
#include <regex>
#include <set>
#include <thread>
#include <unistd.h>

namespace hnxlab {

EngineSource parse_engine_source(const std::string &raw) {
    std::string s = trim(raw);
    if (s.empty()) throw LabError("give a GitHub URL or a folder path");
    EngineSource src;
    if (s == "strife" || starts_with(s, "strife:")) {
        src.kind = EngineSource::Strife;
        std::string py = s.size() > 7 ? trim(s.substr(7)) : "";
        if (py.empty()) {
            auto found = which("python3");
            if (!found) found = which("python");
            if (!found) throw LabError("no python3 on PATH: give strife:/path/to/python");
            src.path = *found;
        } else {
            src.path = starts_with(py, "~/") ? home_dir() / py.substr(2) : fs::path(py);
        }
        return src;
    }
    bool remote = starts_with(s, "https://") || starts_with(s, "http://") || starts_with(s, "git@") ||
                  starts_with(s, "ssh://") || starts_with(s, "github.com/");
    if (!remote) {
        fs::path p = s;
        if (starts_with(s, "~/")) p = home_dir() / s.substr(2);
        std::error_code ec;
        if (!fs::is_directory(p, ec)) throw LabError(p.string() + " is not a folder");
        src.kind = EngineSource::Folder;
        src.path = fs::canonical(p, ec);
        return src;
    }
    src.kind = EngineSource::Git;
    if (starts_with(s, "github.com/")) s = "https://" + s;
    auto hash = s.find('#');
    if (hash != std::string::npos) {
        src.ref = s.substr(hash + 1);
        s = s.substr(0, hash);
    }
    // A browser URL: https://github.com/owner/repo/tree/<ref> or /commit/<sha> or /releases/tag/<tag>.
    static const std::regex web(R"(^(https?://[^/]+/[^/]+/[^/]+?)(?:\.git)?/(?:tree|commit|releases/tag)/(.+?)/?$)");
    std::smatch m;
    if (std::regex_match(s, m, web)) {
        s = m[1].str();
        if (src.ref.empty()) src.ref = m[2].str();
    }
    while (!s.empty() && s.back() == '/') s.pop_back();
    src.url = s;
    return src;
}

std::optional<fs::path> find_server_binary(const fs::path &dir) {
    std::error_code ec;
    const std::vector<fs::path> likely = {"llama-server", "bin/llama-server", "build/bin/llama-server",
                                          "build/bin/Release/llama-server", "build/llama-server", "server",
                                          "build/bin/server"};
    for (const auto &rel : likely) {
        fs::path p = dir / rel;
        if (fs::is_regular_file(p, ec) && ::access(p.c_str(), X_OK) == 0) return p;
    }
    auto it = fs::recursive_directory_iterator(dir, fs::directory_options::skip_permission_denied, ec);
    for (; it != fs::recursive_directory_iterator(); it.increment(ec)) {
        if (ec) break;
        if (it.depth() > 4) { it.disable_recursion_pending(); continue; }
        const auto name = it->path().filename().string();
        if (name == ".git" || name == "node_modules") { it.disable_recursion_pending(); continue; }
        if (name == "llama-server" && it->is_regular_file(ec) && ::access(it->path().c_str(), X_OK) == 0)
            return it->path();
    }
    return std::nullopt;
}

std::vector<std::string> backend_flags(const std::string &backend) {
    const std::string b = lower(backend);
    if (b == "cuda") return {"-DGGML_CUDA=ON"};
    if (b == "vulkan") return {"-DGGML_VULKAN=ON"};
    if (b == "metal") return {"-DGGML_METAL=ON"};
    if (b == "hip" || b == "rocm") return {"-DGGML_HIP=ON"};
    if (b == "sycl") return {"-DGGML_SYCL=ON"};
    if (b == "opencl") return {"-DGGML_OPENCL=ON"};
    if (b == "cpu" || b.empty()) return {};
    throw LabError("unknown backend " + backend + " (cpu, cuda, vulkan, metal, hip, sycl, opencl)");
}

std::pair<int, int> nvcc_release(const std::string &out) {
    static const std::regex re(R"(release\s+(\d+)\.(\d+))");
    std::smatch m;
    if (!std::regex_search(out, m, re)) return {0, 0};
    return {std::stoi(m[1].str()), std::stoi(m[2].str())};
}

std::vector<int> parse_compute_caps(const std::string &out) {
    std::vector<int> caps;
    static const std::regex re(R"((\d+)\.(\d+))");
    for (auto it = std::sregex_iterator(out.begin(), out.end(), re); it != std::sregex_iterator(); ++it)
        caps.push_back(std::stoi((*it)[1].str()) * 10 + std::stoi((*it)[2].str()));
    std::sort(caps.begin(), caps.end());
    caps.erase(std::unique(caps.begin(), caps.end()), caps.end());
    return caps;
}

std::vector<std::string> cuda_flags(const std::vector<int> &caps, const CudaToolkit &system,
                                    const std::vector<CudaToolkit> &legacy) {
    std::vector<std::string> flags;
    if (caps.empty()) return flags;
    std::string arch;
    for (int c : caps) arch += (arch.empty() ? "" : ";") + std::to_string(c);
    const int oldest = caps.front();
    const bool needs_legacy = oldest < 75 && (system.major == 0 || system.major >= 13);
    if (needs_legacy) {
        const CudaToolkit *best = nullptr;
        for (const auto &t : legacy)
            if (t.major > 0 && t.major <= 12 && (!best || std::tie(t.major, t.minor) > std::tie(best->major, best->minor)))
                best = &t;
        if (!best) {
            std::string gpu = std::to_string(oldest / 10) + "." + std::to_string(oldest % 10);
            throw LabError(
                "this GPU is compute " + gpu + ", and " +
                (system.major ? "the system CUDA " + std::to_string(system.major) + "." + std::to_string(system.minor)
                              : std::string("CUDA 13")) +
                " cannot build for anything below 7.5. Install CUDA 12.9 beside it (on Arch the AUR package "
                "cuda-12.9, elsewhere NVIDIA's 12.9 runfile into /opt/cuda-12.9), or run `hnx cuda-cc61`, then "
                "rebuild this engine. The Vulkan backend also runs on this GPU without CUDA 12.");
        }
        flags.push_back("-DCMAKE_CUDA_COMPILER=" + (best->root / "bin" / "nvcc").string());
        flags.push_back("-DCUDAToolkit_ROOT=" + best->root.string());
    }
    flags.push_back("-DCMAKE_CUDA_ARCHITECTURES=" + arch);
    return flags;
}

namespace {

CudaToolkit read_toolkit(const fs::path &nvcc) {
    std::error_code ec;
    if (!fs::is_regular_file(nvcc, ec)) return {};
    auto [rc, out] = run_capture({nvcc.string(), "--version"}, {}, 20000);
    if (rc != 0) return {};
    auto [major, minor] = nvcc_release(out);
    return {fs::weakly_canonical(nvcc, ec).parent_path().parent_path(), major, minor};
}

// The toolkit CMake would pick on its own: $CUDACXX, nvcc on PATH, then the usual prefixes.
CudaToolkit system_toolkit() {
    if (const char *cxx = std::getenv("CUDACXX"); cxx && *cxx) return read_toolkit(cxx);
    if (auto nvcc = which("nvcc")) return read_toolkit(*nvcc);
    for (const char *p : {"/opt/cuda/bin/nvcc", "/usr/local/cuda/bin/nvcc"})
        if (auto t = read_toolkit(p); t.major) return t;
    return {};
}

// CUDA 11/12 toolkits installed beside the system one (the places `hnx cuda-cc61` looks).
std::vector<CudaToolkit> legacy_toolkits() {
    std::vector<CudaToolkit> found;
    static const std::regex name(R"(cuda-?1[12](\..*)?)");
    std::error_code ec;
    for (const fs::path base : {fs::path("/opt"), fs::path("/usr/local")}) {
        for (const auto &entry : fs::directory_iterator(base, ec)) {
            if (!std::regex_match(entry.path().filename().string(), name)) continue;
            if (auto t = read_toolkit(entry.path() / "bin" / "nvcc"); t.major && t.major <= 12) found.push_back(t);
        }
    }
    for (const auto &entry : fs::directory_iterator("/opt/cuda/legacy", ec))
        if (auto t = read_toolkit(entry.path() / "bin" / "nvcc"); t.major && t.major <= 12) found.push_back(t);
    return found;
}

std::vector<int> gpu_compute_caps() {
    if (!which("nvidia-smi")) return {};
    auto [rc, out] = run_capture({"nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"}, {}, 20000);
    return rc == 0 ? parse_compute_caps(out) : std::vector<int>{};
}

// The newest g++ a CUDA toolkit accepts as its host compiler, when the default one is too new for it.
// CUDA 12.8+ takes GCC up to 14, 12.4-12.7 up to 13, older 12.x up to 12 (NVIDIA's install guides).
std::optional<std::string> cuda_host_compiler(const CudaToolkit &t) {
    if (!t.major || t.major >= 13) return std::nullopt;
    int max_gcc = t.minor >= 8 ? 14 : t.minor >= 4 ? 13 : 12;
    auto [rc, out] = run_capture({"g++", "-dumpversion"}, {}, 10000);
    int gcc = rc == 0 ? std::atoi(trim(out).c_str()) : 0;
    if (gcc && gcc <= max_gcc) return std::nullopt;
    for (int v = max_gcc; v >= 11; --v)
        if (auto gxx = which("g++-" + std::to_string(v))) return gxx->string();
    return std::nullopt;
}

bool names_option(const json &args, const std::string &flag) {
    const std::string key = flag.substr(0, flag.find('=') + 1);   // "-DNAME="
    for (const auto &a : args)
        if (a.is_string() && starts_with(a.get<std::string>(), key)) return true;
    return false;
}

}  // namespace

Engines::Engines(Context &ctx) : ctx_(ctx) {
    json reg = read_json(registry(), json::object());
    engines_ = reg.value("engines", json::array());
    default_ = reg.value("default", "");
    // A build that was running when the app closed did not finish.
    for (auto &e : engines_) {
        std::string st = e.value("state", "");
        if (st != "ready" && st != "failed") {
            e["state"] = "failed";
            e["error"] = "interrupted";
        }
    }
}

Engines::~Engines() {
    {
        std::lock_guard<std::mutex> lock(mu_);
        for (auto &[id, flag] : cancels_) flag->store(true);
    }
    for (auto &[id, t] : jobs_)
        if (t.joinable()) t.join();
}

void Engines::save() {
    write_json(registry(), {{"engines", engines_}, {"default", default_}});
}

json Engines::list() const {
    std::lock_guard<std::mutex> lock(mu_);
    json out = json::array();
    for (auto e : engines_) {
        e["default"] = e["id"] == default_;
        out.push_back(e);
    }
    return out;
}

json Engines::get(const std::string &id) const {
    std::lock_guard<std::mutex> lock(mu_);
    for (const auto &e : engines_)
        if (e["id"] == id) return e;
    throw LabError("no engine " + id);
}

void Engines::set(const std::string &id, const json &patch) {
    json snapshot;
    {
        std::lock_guard<std::mutex> lock(mu_);
        for (auto &e : engines_) {
            if (e["id"] != id) continue;
            e.update(patch);
            snapshot = e;
        }
        save();
    }
    if (!snapshot.is_null()) ctx_.emit("engine.state", snapshot);
}

void Engines::log(const std::string &id, const std::string &line) {
    fs::path file = ctx_.engines_dir() / id / "build.log";
    fs::create_directories(file.parent_path());
    std::ofstream(file, std::ios::app) << line << '\n';
    ctx_.emit("engine.log", {{"id", id}, {"line", line}});
}

bool Engines::run_step(const std::string &id, const std::vector<std::string> &argv, const fs::path &cwd) {
    std::string cmd;
    for (const auto &a : argv) cmd += (cmd.empty() ? "" : " ") + a;
    log(id, "$ " + cmd);
    auto flag = cancels_.at(id);
    Process p(argv, cwd, {{"GIT_TERMINAL_PROMPT", "0"}}, [&](const std::string &line) { log(id, line); });
    while (p.running()) {
        if (flag->load()) {
            p.stop(2000);
            log(id, "cancelled");
            return false;
        }
        ::usleep(50000);
    }
    int rc = p.wait();
    if (rc != 0) log(id, "exit status " + std::to_string(rc));
    return rc == 0;
}

void Engines::start(const std::string &id, std::function<void()> work) {
    std::lock_guard<std::mutex> lock(mu_);
    auto it = jobs_.find(id);
    if (it != jobs_.end() && it->second.joinable()) it->second.join();
    cancels_[id] = std::make_shared<std::atomic<bool>>(false);
    jobs_[id] = std::thread([work = std::move(work)] { work(); });
}

json Engines::add(const json &args) {
    EngineSource src = parse_engine_source(args.value("source", ""));
    std::string backend = lower(args.value("backend", "cpu"));
    backend_flags(backend);   // validates
    std::string id = new_id("eng");
    std::string name = trim(args.value("name", ""));
    if (name.empty()) {
        if (src.kind == EngineSource::Git) {
            auto parts = split(src.url, '/');
            name = parts.back();
            if (ends_with(name, ".git")) name = name.substr(0, name.size() - 4);
            if (!src.ref.empty()) name += "@" + src.ref;
        } else if (src.kind == EngineSource::Strife) {
            name = "Strife";
        } else {
            name = src.path.filename().string();
        }
    }
    const char *kind = src.kind == EngineSource::Git ? "git" : src.kind == EngineSource::Strife ? "strife" : "folder";
    json rec = {{"id", id}, {"name", name}, {"backend", src.kind == EngineSource::Strife ? "cpu" : backend},
                {"created", now_ms()}, {"kind", kind},
                {"source", src.kind == EngineSource::Git ? src.url : src.path.string()}, {"ref", src.ref},
                {"state", "queued"}, {"error", ""}, {"server", ""}, {"version", ""},
                {"cmake_args", args.value("cmake_args", json::array())}, {"capabilities", json::object()}};
    {
        std::lock_guard<std::mutex> lock(mu_);
        engines_.push_back(rec);
        if (default_.empty()) default_ = id;
        save();
    }
    start(id, [this, id] { build(id); });
    return rec;
}

void Engines::build(const std::string &id) {
    try {
        json e = get(id);
        fs::path home = ctx_.engines_dir() / id;
        fs::create_directories(home);
        fs::path src_dir;
        if (e["kind"] == "strife") {
            // Nothing to build: the "server" is the Python that runs hypernix.strife.server.
            set(id, {{"server", e["source"]}, {"prebuilt", true}});
            probe(id);
            return;
        }
        if (e["kind"] == "git") {
            src_dir = home / "src";
            std::error_code ec;
            if (!fs::exists(src_dir / ".git", ec)) {
                set(id, {{"state", "cloning"}});
                fs::remove_all(src_dir, ec);
                std::vector<std::string> argv = {"git", "clone", "--depth", "1", "--recurse-submodules",
                                                 "--shallow-submodules"};
                std::string ref = e.value("ref", "");
                bool sha = std::regex_match(ref, std::regex("[0-9a-f]{7,40}"));
                if (!ref.empty() && !sha) { argv.push_back("--branch"); argv.push_back(ref); }
                argv.push_back(e["source"]);
                argv.push_back(src_dir.string());
                if (!run_step(id, argv, home)) throw LabError("git clone failed (see the build log)");
                if (sha) {
                    run_step(id, {"git", "fetch", "--depth", "1", "origin", ref}, src_dir);
                    if (!run_step(id, {"git", "checkout", ref}, src_dir)) throw LabError("no commit " + ref);
                }
            }
        } else {
            src_dir = fs::path(e["source"].get<std::string>());
        }
        // A folder that already has a llama-server is used as it is.
        if (e["kind"] == "folder") {
            if (auto bin = find_server_binary(src_dir)) {
                set(id, {{"server", bin->string()}, {"kind", "folder"}, {"prebuilt", true}});
                probe(id);
                return;
            }
        }
        std::error_code ec;
        if (!fs::exists(src_dir / "CMakeLists.txt", ec))
            throw LabError(src_dir.string() + " has neither a llama-server binary nor a CMakeLists.txt to build one");
        if (!which("cmake")) throw LabError("cmake is not installed: it is needed to build an engine");
        fs::path build_dir = home / "build";
        set(id, {{"state", "configuring"}, {"src", src_dir.string()}, {"build", build_dir.string()}});
        std::vector<std::string> cfg = {"cmake", "-S", src_dir.string(), "-B", build_dir.string(),
                                        "-DCMAKE_BUILD_TYPE=Release", "-DLLAMA_CURL=OFF",
                                        "-DLLAMA_BUILD_TESTS=OFF", "-DLLAMA_BUILD_EXAMPLES=OFF"};
        if (which("ninja")) { cfg.push_back("-G"); cfg.push_back("Ninja"); }
        const std::string backend = lower(e.value("backend", "cpu"));
        for (const auto &f : backend_flags(backend)) cfg.push_back(f);
        const json user_args = e.value("cmake_args", json::array());
        if (backend == "cuda") {
            CudaToolkit system = system_toolkit();
            std::vector<int> caps = gpu_compute_caps();
            std::vector<CudaToolkit> legacy = legacy_toolkits();
            std::vector<std::string> extra = cuda_flags(caps, system, legacy);
            CudaToolkit used = system;
            for (const auto &f : extra) {
                if (names_option(user_args, f)) continue;   // the engine's own cmake_args win
                cfg.push_back(f);
                if (starts_with(f, "-DCUDAToolkit_ROOT="))
                    for (const auto &t : legacy)
                        if (t.root.string() == f.substr(19)) used = t;
            }
            if (used.root != system.root)
                log(id, "CUDA " + std::to_string(used.major) + "." + std::to_string(used.minor) + " at " +
                            used.root.string() + " builds for this GPU (the system CUDA cannot)");
            if (auto host = cuda_host_compiler(used); host && !names_option(user_args, "-DCMAKE_CUDA_HOST_COMPILER="))
                cfg.push_back("-DCMAKE_CUDA_HOST_COMPILER=" + *host);
            // A cache from an earlier try keeps the compiler it found; start the configure clean.
            fs::remove(build_dir / "CMakeCache.txt", ec);
            fs::remove_all(build_dir / "CMakeFiles", ec);
        }
        for (const auto &a : user_args) cfg.push_back(a.get<std::string>());
        if (!run_step(id, cfg, src_dir)) throw LabError("cmake configure failed (see the build log)");
        set(id, {{"state", "building"}});
        unsigned jobs = std::max(1u, std::thread::hardware_concurrency());
        if (!run_step(id, {"cmake", "--build", build_dir.string(), "--config", "Release", "--target",
                           "llama-server", "-j", std::to_string(jobs)}, src_dir)) {
            // Older trees call it "server".
            if (!run_step(id, {"cmake", "--build", build_dir.string(), "--config", "Release", "--target", "server",
                               "-j", std::to_string(jobs)}, src_dir))
                throw LabError("build failed (see the build log)");
        }
        auto bin = find_server_binary(build_dir);
        if (!bin) throw LabError("the build finished but made no llama-server");
        set(id, {{"server", bin->string()}});
        probe(id);
    } catch (const std::exception &ex) {
        log(id, std::string("error: ") + ex.what());
        set(id, {{"state", "failed"}, {"error", ex.what()}});
    }
}

json Engines::probe(const std::string &id) {
    json e = get(id);
    fs::path bin = e.value("server", "");
    if (bin.empty()) throw LabError("engine " + id + " has no llama-server yet");
    if (e.value("kind", "") == "strife") {
        auto [rc, out] = run_capture({bin.string(), "-c",
                                      "import hypernix, hypernix.strife.server; print(hypernix.__version__)"},
                                     {}, 60000);
        if (rc != 0)
            throw LabError(bin.string() + " cannot import hypernix.strife (pip install hypernix): " +
                           out.substr(out.size() > 400 ? out.size() - 400 : 0));
        set(id, {{"state", "ready"}, {"version", "hypernix " + trim(out)},
                 {"capabilities", {{"strife", true}, {"flags", json::array()}, {"embeddings", false},
                                   {"flash_attn", false}, {"jinja", true}}},
                 {"error", ""}});
        return get(id);
    }
    auto [rc_v, version_out] = run_capture({bin.string(), "--version"}, bin.parent_path(), 20000);
    std::string version;
    static const std::regex vre(R"(version:\s*([^\s(]+))");
    static const std::regex cre(R"(commit[ :]*([0-9a-f]{7,40})|\(([0-9a-f]{7,40})\))");
    std::smatch m, c;
    if (std::regex_search(version_out, m, vre)) version = m[1].str();
    if (std::regex_search(version_out, c, cre)) version += " (" + (c[1].matched ? c[1].str() : c[2].str()) + ")";
    auto [rc_h, help] = run_capture({bin.string(), "--help"}, bin.parent_path(), 20000);
    if (version.empty() && rc_h != 0 && rc_v != 0) throw LabError(bin.string() + " does not run: " + help.substr(0, 300));
    std::set<std::string> flags;
    static const std::regex fre(R"((^|[\s,])(--[a-z0-9][a-z0-9-]+))");
    for (auto it = std::sregex_iterator(help.begin(), help.end(), fre); it != std::sregex_iterator(); ++it)
        flags.insert((*it)[2].str());
    auto has = [&](const char *f) { return flags.count(f) > 0; };
    // Newer servers take --flash-attn on|off|auto; older ones a bare switch.
    static const std::regex fa_value(R"(--flash-attn\s*[\[{<]?\s*on)");
    json caps = {{"flags", std::vector<std::string>(flags.begin(), flags.end())},
                 {"flash_attn", has("--flash-attn")}, {"flash_attn_value", std::regex_search(help, fa_value)}, {"jinja", has("--jinja")},
                 {"embeddings", has("--embedding") || has("--embeddings")}, {"mmproj", has("--mmproj")},
                 {"reranking", has("--reranking") || has("--rerank")}, {"api_key", has("--api-key")},
                 {"metrics", has("--metrics")}, {"no_webui", has("--no-webui")},
                 {"reasoning", has("--reasoning-format")}, {"cache_type", has("--cache-type-k")}};
    set(id, {{"state", "ready"}, {"version", version.empty() ? "unknown" : version}, {"capabilities", caps},
             {"error", ""}});
    return get(id);
}

json Engines::rebuild(const std::string &id) {
    json e = get(id);
    std::error_code ec;
    fs::remove_all(ctx_.engines_dir() / id / "build", ec);
    set(id, {{"state", "queued"}, {"error", ""}});
    start(id, [this, id] { build(id); });
    return get(id);
}

json Engines::update(const std::string &id) {
    json e = get(id);
    if (e["kind"] != "git") throw LabError("only an engine from a URL can be updated; rebuild a folder instead");
    set(id, {{"state", "queued"}});
    start(id, [this, id] {
        fs::path src = ctx_.engines_dir() / id / "src";
        if (!run_step(id, {"git", "pull", "--ff-only"}, src)) {
            set(id, {{"state", "failed"}, {"error", "git pull failed"}});
            return;
        }
        build(id);
    });
    return get(id);
}

void Engines::cancel(const std::string &id) {
    std::lock_guard<std::mutex> lock(mu_);
    auto it = cancels_.find(id);
    if (it != cancels_.end()) it->second->store(true);
}

void Engines::remove(const std::string &id) {
    cancel(id);
    {
        std::lock_guard<std::mutex> lock(mu_);
        auto it = jobs_.find(id);
        if (it != jobs_.end() && it->second.joinable()) {
            std::thread t = std::move(it->second);
            jobs_.erase(it);
            mu_.unlock();
            t.join();
            mu_.lock();
        }
        json kept = json::array();
        for (const auto &e : engines_)
            if (e["id"] != id) kept.push_back(e);
        engines_ = kept;
        if (default_ == id) default_ = engines_.empty() ? "" : engines_[0]["id"].get<std::string>();
        save();
    }
    std::error_code ec;
    fs::remove_all(ctx_.engines_dir() / id, ec);   // only what Lab made: never the user's folder
    ctx_.emit("engine.removed", {{"id", id}});
}

void Engines::set_default(const std::string &id) {
    get(id);
    std::lock_guard<std::mutex> lock(mu_);
    default_ = id;
    save();
}

std::string Engines::default_id() const {
    std::lock_guard<std::mutex> lock(mu_);
    return default_;
}

fs::path Engines::server_binary(const std::string &id) const {
    std::string want = id.empty() ? default_id() : id;
    if (want.empty()) throw LabError("no engine yet: add a llama.cpp from a GitHub URL or a folder");
    json e = get(want);
    if (e.value("state", "") != "ready") throw LabError("engine " + e.value("name", want) + " is " + e.value("state", "not ready"));
    return e.value("server", "");
}

}  // namespace hnxlab
