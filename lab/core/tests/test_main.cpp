// HyperNix Lab core tests. Pure logic always; with HNXLAB_TEST_ENGINE (a folder holding a
// llama-server, or a llama.cpp checkout) and HNXLAB_TEST_MODEL (a GGUF chat model) also the
// whole path: engine -> load -> chat -> datasets -> gateway, against a real llama-server.

#include "chat.hpp"
#include "engines.hpp"
#include "gateway.hpp"
#include "gguf.hpp"
#include "http.hpp"
#include "lab.hpp"
#include "process.hpp"
#include "rag.hpp"
#include "runtime.hpp"
#include "store.hpp"
#include "util.hpp"

#include <unistd.h>

#include <atomic>
#include <cstdio>
#include <fstream>
#include <functional>
#include <iostream>
#include <mutex>
#include <vector>

using namespace hnxlab;

static int failures = 0, checks = 0;
#define CHECK(cond)                                                                   \
    do {                                                                              \
        ++checks;                                                                     \
        if (!(cond)) {                                                                \
            ++failures;                                                               \
            std::cerr << __FILE__ << ":" << __LINE__ << ": CHECK failed: " #cond "\n"; \
        }                                                                             \
    } while (0)
#define CHECK_THROWS(expr)                     \
    do {                                       \
        bool threw = false;                    \
        try { (void)(expr); } catch (...) { threw = true; } \
        CHECK(threw);                          \
    } while (0)

static fs::path temp_dir(const std::string &name) {
    fs::path p = fs::temp_directory_path() / ("hnxlab-test-" + name + "-" + std::to_string(::getpid()));
    fs::remove_all(p);
    fs::create_directories(p);
    return p;
}

// --- a minimal GGUF writer, for the reader's test --------------------------------------
struct GgufWriter {
    std::string buf;
    template <typename T> void put(T v) { buf.append(reinterpret_cast<const char *>(&v), sizeof v); }
    void str(const std::string &s) { put<uint64_t>(s.size()); buf += s; }
    void kv_u32(const std::string &k, uint32_t v) { str(k); put<uint32_t>(4); put<uint32_t>(v); }
    void kv_str(const std::string &k, const std::string &v) { str(k); put<uint32_t>(8); str(v); }
    void kv_strings(const std::string &k, const std::vector<std::string> &v) {
        str(k); put<uint32_t>(9); put<uint32_t>(8); put<uint64_t>(v.size());
        for (const auto &s : v) str(s);
    }
};

static void test_util() {
    CHECK(quant_from_name("Qwen2.5-7B-Instruct-Q4_K_M.gguf") == "Q4_K_M");
    CHECK(quant_from_name("model-IQ3_XXS.gguf") == "IQ3_XXS");
    CHECK(quant_from_name("llama-3-8b.f16.gguf") == "F16");
    CHECK(quant_from_name("tiny-q8_0.gguf") == "Q8_0");
    CHECK(quant_from_name("plain.gguf").empty());
    auto s = shard_of("big-model-Q4_K_M-00002-of-00005.gguf");
    CHECK(s.base == "big-model-Q4_K_M" && s.index == 2 && s.count == 5);
    CHECK(shard_of("single.gguf").count == 0 && shard_of("single.gguf").base == "single");
    CHECK(human_bytes(1536) == "1.50 KB");
    CHECK(sha256_hex("abc") == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    CHECK(random_token(40).size() == 40 && random_token(8) != random_token(8));
}

static void test_engine_sources() {
    auto a = parse_engine_source("https://github.com/ggml-org/llama.cpp");
    CHECK(a.kind == EngineSource::Git && a.url == "https://github.com/ggml-org/llama.cpp" && a.ref.empty());
    auto b = parse_engine_source("https://github.com/ikawrakow/ik_llama.cpp/tree/main");
    CHECK(b.url == "https://github.com/ikawrakow/ik_llama.cpp" && b.ref == "main");
    auto c = parse_engine_source("https://github.com/ggml-org/llama.cpp.git#b6000");
    CHECK(c.url == "https://github.com/ggml-org/llama.cpp.git" && c.ref == "b6000");
    auto d = parse_engine_source("github.com/owner/fork/releases/tag/v1.2");
    CHECK(d.url == "https://github.com/owner/fork" && d.ref == "v1.2");
    fs::path dir = temp_dir("engine");
    auto f = parse_engine_source(dir.string());
    CHECK(f.kind == EngineSource::Folder);
    CHECK_THROWS(parse_engine_source("/no/such/folder/here"));
    CHECK(!find_server_binary(dir));
    fs::create_directories(dir / "build" / "bin");
    std::ofstream(dir / "build" / "bin" / "llama-server") << "#!/bin/sh\necho version: 42 \\(abcdef1\\)\n";
    fs::permissions(dir / "build" / "bin" / "llama-server", fs::perms::owner_all);
    CHECK(find_server_binary(dir) && find_server_binary(dir)->filename() == "llama-server");
    CHECK(backend_flags("cuda") == std::vector<std::string>{"-DGGML_CUDA=ON"});
    CHECK(backend_flags("cpu").empty());
    CHECK_THROWS(backend_flags("quantum"));
    // CUDA 13 cannot build for Pascal: a GTX 1080 goes to a CUDA 12 toolkit beside it.
    CHECK((nvcc_release("Cuda compilation tools, release 12.9, V12.9.86") == std::pair<int, int>{12, 9}));
    CHECK((nvcc_release("nothing") == std::pair<int, int>{0, 0}));
    CHECK((parse_compute_caps("6.1\n8.6\n6.1\n") == std::vector<int>{61, 86}));
    CudaToolkit cuda13{"/opt/cuda", 13, 0}, cuda129{"/opt/cuda-12.9", 12, 9}, cuda124{"/opt/cuda-12.4", 12, 4};
    auto pascal = cuda_flags({61}, cuda13, {cuda124, cuda129});
    CHECK((pascal == std::vector<std::string>{"-DCMAKE_CUDA_COMPILER=/opt/cuda-12.9/bin/nvcc",
                                              "-DCUDAToolkit_ROOT=/opt/cuda-12.9",
                                              "-DCMAKE_CUDA_ARCHITECTURES=61"}));
    CHECK_THROWS(cuda_flags({61}, cuda13, {}));
    CHECK((cuda_flags({61}, cuda129, {}) == std::vector<std::string>{"-DCMAKE_CUDA_ARCHITECTURES=61"}));
    CHECK((cuda_flags({86, 89}, cuda13, {}) == std::vector<std::string>{"-DCMAKE_CUDA_ARCHITECTURES=86;89"}));
    CHECK(cuda_flags({}, cuda13, {}).empty());
}

static void write_tiny_gguf(const fs::path &file) {
    GgufWriter w;
    w.buf = "GGUF";
    w.put<uint32_t>(3);
    w.put<uint64_t>(2);    // tensors
    w.put<uint64_t>(9);    // kv pairs
    w.kv_str("general.architecture", "llama");
    w.kv_str("general.name", "Tiny Test");
    w.kv_u32("llama.context_length", 4096);
    w.kv_u32("llama.block_count", 8);
    w.kv_u32("llama.embedding_length", 512);
    w.kv_u32("llama.attention.head_count", 8);
    w.kv_u32("llama.attention.head_count_kv", 2);
    w.kv_str("tokenizer.chat_template", "{{ messages }}");
    w.kv_strings("tokenizer.ggml.tokens", {"a", "b", "c"});
    for (auto [name, dims] : std::vector<std::pair<std::string, std::vector<uint64_t>>>{
             {"tok.weight", {512, 3}}, {"out.weight", {512, 3}}}) {
        w.str(name);
        w.put<uint32_t>(static_cast<uint32_t>(dims.size()));
        for (auto d : dims) w.put<uint64_t>(d);
        w.put<uint32_t>(1);
        w.put<uint64_t>(0);
    }
    std::ofstream(file, std::ios::binary) << w.buf;
}

static void test_gguf() {
    fs::path file = temp_dir("gguf") / "tiny-Q4_K_M.gguf";
    write_tiny_gguf(file);
    GgufInfo g = read_gguf(file);
    CHECK(g.architecture == "llama" && g.name == "Tiny Test");
    CHECK(g.context_length == 4096 && g.block_count == 8 && g.head_count_kv == 2);
    CHECK(g.vocab_size == 3 && g.parameters == 2 * 512 * 3 && !g.chat_template.empty());
    MemoryEstimate m = estimate_memory(g, 1000, 1024);
    CHECK(m.kv_cache == 8ull * 1024 * 2 * (64 + 64) * 2);
    std::ofstream(file.parent_path() / "bad.gguf") << "nope";
    CHECK_THROWS(read_gguf(file.parent_path() / "bad.gguf"));
}

static void test_text() {
    std::string text;
    for (int i = 0; i < 40; ++i) text += "Sentence number " + std::to_string(i) + " is about tide pools. ";
    auto chunks = chunk_text(text, 200, 40);
    CHECK(chunks.size() > 5);
    for (const auto &c : chunks) CHECK(c.size() <= 240);
    CHECK(chunk_text("", 200, 40).empty());
    std::string utf8;
    for (int i = 0; i < 300; ++i) utf8 += "日本語";
    for (const auto &c : chunk_text(utf8, 100, 10)) CHECK((static_cast<unsigned char>(c[0]) & 0xC0) != 0x80);
    CHECK(keyword_score("tide pools crabs", "crabs live in tide pools") > keyword_score("tide pools crabs", "the stock market"));
    fs::path html = temp_dir("text") / "page.html";
    std::ofstream(html) << "<html><script>var x=1;</script><p>Hello &amp; <b>world</b></p></html>";
    CHECK(extract_text(html) == "Hello & world");
}

static void test_store() {
    Store s(temp_dir("store") / "t.db");
    int64_t id = s.exec("INSERT INTO datasets(name, created) VALUES(?, ?)", {"d", 1});
    std::vector<float> v = {0.5f, -1.25f, 3.0f};
    s.exec("INSERT INTO documents(dataset_id, path, name, bytes, created) VALUES(?,?,?,?,?)", {id, "/x", "x", 3, 1});
    s.exec("INSERT INTO chunks(document_id, dataset_id, ord, text, embedding) VALUES(1, ?, 0, 't', ?)",
           {id, json{{"$blob", floats_to_blob(v)}}});
    json rows = s.query("SELECT embedding FROM chunks");
    CHECK(rows.size() == 1 && blob_to_floats(rows[0]["embedding"]["$blob"]) == v);
    CHECK_THROWS(s.query("SELECT * FROM no_such_table"));
}

static void test_http_parse() {
    HttpRequest r;
    size_t used = 0;
    CHECK(!parse_http_request("POST /v1/chat/completions HTTP/1.1\r\nContent-Length: 5\r\n\r\nab", r, used));
    CHECK(parse_http_request("POST /v1/x?y=1 HTTP/1.1\r\nContent-Length: 5\r\nAuthorization: Bearer k\r\n\r\nabcde", r, used));
    CHECK(r.method == "POST" && r.path == "/v1/x" && r.query == "y=1" && r.body == "abcde");
    CHECK(r.headers["authorization"] == "Bearer k");
    CHECK_THROWS(parse_http_request("GET / HTTP/1.1\r\nContent-Length: 99999999999\r\n\r\n", r, used));
    std::vector<std::string> got;
    SseParser p([&](const std::string &d) { got.push_back(d); });
    std::string stream = "data: {\"a\":1}\n\ndata: [DONE]\n\n";
    for (char c : stream) p.feed(&c, 1);
    CHECK(got.size() == 2 && got[0] == "{\"a\":1}" && got[1] == "[DONE]");
}

static void test_chat_request() {
    json history = json::array({{{"role", "user"}, {"content", "hi"}}, {{"role", "assistant"}, {"content", "hello"}},
                                {{"role", "tool"}, {"content", "x"}}});
    json req = build_chat_request("m", "be brief", history, {{"temperature", 0.2}, {"max_tokens", 0}, {"junk", 1}});
    CHECK(req["model"] == "m" && req["stream"] == true && req["messages"].size() == 3);
    CHECK(req["messages"][0]["role"] == "system" && req["temperature"] == 0.2);
    CHECK(!req.contains("max_tokens") && !req.contains("junk"));
    std::string ex = excerpts_block(json::array({{{"name", "a.md"}, {"text", "Crabs hide."}}}));
    CHECK(ex.find("[1] (a.md)") != std::string::npos);
    json caps = {{"flags", {"--flash-attn", "--jinja", "--no-webui", "--embeddings", "--parallel"}},
                 {"flash_attn_value", true}};
    LoadParams lp;
    lp.context = 2048;
    lp.gpu_layers = 0;
    lp.embedding = true;
    lp.pooling = "mean";
    auto args = server_args("/e/llama-server", "/m.gguf", "m", 9000, lp, caps);
    auto has = [&](const std::string &a, const std::string &b) {
        for (size_t i = 0; i + 1 < args.size(); ++i)
            if (args[i] == a && args[i + 1] == b) return true;
        return false;
    };
    CHECK(has("-c", "2048") && has("-ngl", "0") && has("-fa", "auto") && has("--pooling", "mean"));
    CHECK(std::find(args.begin(), args.end(), "--embeddings") != args.end());
    CHECK(std::find(args.begin(), args.end(), "--no-webui") != args.end());

    // Speculative decoding: a draft model, only on an engine that has it.
    LoadParams sp;
    sp.draft = "/d.gguf";
    sp.draft_max = 8;
    CHECK_THROWS(server_args("/e/llama-server", "/m.gguf", "m", 9000, sp, caps));
    caps["flags"].push_back("--model-draft");
    args = server_args("/e/llama-server", "/m.gguf", "m", 9000, sp, caps);
    CHECK(has("-md", "/d.gguf") && has("-ngld", "999") && has("--draft-max", "8"));
    CHECK(LoadParams::from_json(sp.to_json()).draft == "/d.gguf");
    caps["flags"].push_back("--spec-draft-n-max");
    args = server_args("/e/llama-server", "/m.gguf", "m", 9000, sp, caps);
    CHECK(has("--spec-draft-n-max", "8"));

    // Strife: HyperNix's own runtime, started as python -m hypernix.strife.server.
    EngineSource st = parse_engine_source("strife:/opt/py/bin/python3");
    CHECK(st.kind == EngineSource::Strife && st.path == "/opt/py/bin/python3");
    CHECK(parse_engine_source("strife").kind == EngineSource::Strife);
    LoadParams p2;
    p2.context = 1024;
    auto sa = strife_args("/opt/py/bin/python3", "/m.gguf", "v4", 9001, p2);
    CHECK(sa[0] == "/opt/py/bin/python3" && sa[1] == "-m" && sa[2] == "hypernix.strife.server");
    CHECK(std::find(sa.begin(), sa.end(), "--ctx") != sa.end() && std::find(sa.begin(), sa.end(), "1024") != sa.end());
    p2.embedding = true;
    CHECK_THROWS(strife_args("/py", "/m.gguf", "v4", 9001, p2));
}

static void test_lab_and_gateway() {
    fs::path dir = temp_dir("lab");
    Lab lab(dir);
    json s = lab.call("settings.set", {{"hf_token", "hf_secret"}, {"jit_load", false}});
    CHECK(s["hf_token"] == "set");          // never handed back
    CHECK(lab.call("settings.get", {})["jit_load"] == false);
    CHECK((fs::status(dir / "settings.json").permissions() & fs::perms::others_read) == fs::perms::none);
    CHECK(lab.call("models.list", {}).empty());
    CHECK_THROWS(lab.call("no.such", {}));
    json conv = lab.call("chat.create", {{"system_prompt", "hi"}});
    CHECK(conv["title"] == "New chat");
    CHECK_THROWS(lab.call("chat.send", {{"conversation", conv["id"]}, {"text", "   "}}));

    // Duplicating a chat, and presets as files.
    json copy = lab.call("chat.duplicate", {{"id", conv["id"]}});
    CHECK(copy["title"] == "New chat (copy)" && copy["system_prompt"] == "hi" && copy["id"] != conv["id"]);
    json pre = lab.call("presets.save", {{"name", "terse"}, {"body", {{"system_prompt", "Be brief."},
                                                                       {"params", {{"temperature", 0.1}}}}}});
    fs::path pf = dir / "terse.json";
    lab.call("presets.export", {{"id", pre["id"]}, {"path", pf.string()}});
    lab.call("presets.delete", {{"id", pre["id"]}});
    json back = lab.call("presets.import", {{"path", pf.string()}});
    CHECK(back["name"] == "terse" && back["body"]["params"]["temperature"] == 0.1);
    std::ofstream(dir / "junk.json") << "{\"name\": \"x\"}";
    CHECK_THROWS(lab.call("presets.import", {{"path", (dir / "junk.json").string()}}));

    // Per-model load settings: saved, read back, replaced, cleared.
    fs::path mdir = dir / "models";
    fs::create_directories(mdir);
    write_tiny_gguf(mdir / "tiny-Q4_K_M.gguf");
    lab.call("models.addFolder", {{"path", mdir.string()}});
    std::string mpath = (mdir / "tiny-Q4_K_M.gguf").string();
    json d = lab.call("models.setDefaults", {{"model", mpath}, {"params", {{"context", 1024}, {"gpu_layers", 0},
                                                                           {"junk", 1}}}});
    CHECK(d["context"] == 1024 && d["gpu_layers"] == 0 && !d.contains("junk"));
    d = lab.call("models.setDefaults", {{"model", mpath}, {"params", {{"flash_attn", "on"}}}});
    CHECK(d.size() == 1 && d["flash_attn"] == "on");                  // replaced, not merged
    CHECK(lab.call("models.defaults", {{"model", mpath}})["flash_attn"] == "on");
    CHECK(lab.call("models.setDefaults", {{"model", mpath}, {"params", nullptr}}).empty());
    CHECK(lab.call("settings.get", {})["jit_ttl_minutes"] == 60 && lab.call("settings.get", {})["jit_auto_evict"] == true);

    int port = free_port();
    json st = lab.call("gateway.start", {{"port", port}, {"require_key", true}});
    CHECK(st["running"] == true);
    std::string base = "http://127.0.0.1:" + std::to_string(port);
    CHECK(http_request("GET", base + "/health", "").status == 200);
    CHECK(http_request("GET", base + "/v1/models", "").status == 401);
    json key = lab.call("keys.create", {{"name", "ci"}, {"rate_per_minute", 3}});
    std::string k = key["key"];
    CHECK(starts_with(k, "hnx-") && k.size() == 44);
    HttpOptions o;
    o.headers["Authorization"] = "Bearer " + k;
    CHECK(http_request("GET", base + "/v1/models", "", o).status == 200);
    CHECK(http_request("GET", base + "/v1/models", "", o).status == 200);
    CHECK(http_request("GET", base + "/v1/models", "", o).status == 200);
    CHECK(http_request("GET", base + "/v1/models", "", o).status == 429);     // 3 a minute
    o.headers["Content-Type"] = "application/json";
    HttpResponse nf = http_request("POST", base + "/v1/chat/completions", "{\"model\":\"nothing\"}", o);
    CHECK(nf.status == 429 || nf.status == 404);
    lab.call("keys.revoke", {{"id", key["id"]}});
    CHECK(http_request("GET", base + "/v1/models", "", o).status == 401);
    CHECK(http_request("GET", base + "/nope", "").status == 401 || http_request("GET", base + "/nope", "").status == 404);
    CHECK(!lab.call("gateway.log", {}).empty());
    lab.call("gateway.stop", {});
    CHECK(lab.call("gateway.status", {})["running"] == false);
}

// --- MCP servers and tool calls, with a stand-in engine (tests/fake_llama_server.py) ------
static json wait_for(const std::function<json()> &poll, const std::function<bool(const json &)> &done, int seconds);

static void test_mcp_and_tools() {
    if (!which("python3")) { std::cerr << "(no python3: the MCP test is skipped)\n"; return; }
    const fs::path here = fs::path(__FILE__).parent_path();
    fs::path dir = temp_dir("mcp");
    Lab lab(dir);
    std::mutex mu;
    std::vector<std::pair<std::string, json>> events;
    std::atomic<int> answer{1};                     // 1 allow, 0 decline
    lab.set_event_sink([&](const std::string &k, const json &p) {
        {
            std::lock_guard<std::mutex> lock(mu);
            events.emplace_back(k, p);
        }
        if (k == "chat.tool" && p["state"] == "asking")
            lab.call("chat.toolDecision", {{"call", p["call"]["id"]}, {"allow", answer.load() == 1}});
    });
    auto count = [&](const std::string &kind, const std::string &state) {
        std::lock_guard<std::mutex> lock(mu);
        int n = 0;
        for (const auto &[k, p] : events) n += k == kind && p.value("state", "") == state;
        return n;
    };

    // The MCP servers: one that works, one that cannot start, one switched off.
    CHECK_THROWS(lab.call("mcp.setConfig", {{"mcpServers", {{"x", {{"args", {"a"}}}}}}}));
    json cfg = {{"mcpServers", {{"fixture", {{"command", "python3"}, {"args", {(here / "mcp_fixture.py").string()}}}},
                                {"broken", {{"command", "/nonexistent/server"}}},
                                {"off", {{"command", "python3"}, {"disabled", true}}}}}};
    lab.call("mcp.setConfig", {{"config", cfg}});
    json st = wait_for([&] { return lab.call("mcp.status", {}); }, [](const json &l) {
        for (const auto &s : l) if (s["state"] == "starting" || s["state"] == "stopped") return false;
        return true;
    }, 60);
    CHECK(!st.is_null());
    if (st.is_null()) return;
    for (const auto &s : st) {
        if (s["name"] == "fixture") { CHECK(s["state"] == "ready" && s["tools"].size() == 3); if (s["state"] != "ready") std::cerr << s.dump() << "\n"; }
        if (s["name"] == "broken") CHECK(s["state"] == "failed" && !s["error"].get<std::string>().empty());
        if (s["name"] == "off") CHECK(s["state"] == "disabled");
    }
    CHECK(lab.call("mcp.call", {{"server", "fixture"}, {"tool", "add"}, {"arguments", {{"a", 2}, {"b", 3}}}})["text"] == "5");
    CHECK(lab.call("mcp.call", {{"server", "fixture"}, {"tool", "fail"}})["is_error"] == true);
    CHECK_THROWS(lab.call("mcp.call", {{"server", "fixture"}, {"tool", "nope"}}));
    CHECK(lab.call("mcp.config", {})["mcpServers"].contains("fixture"));
    {
        bool stderr_logged = false;
        for (const auto &l : lab.call("mcp.log", {{"name", "fixture"}})) stderr_logged |= l.get<std::string>().find("got tools/call") != std::string::npos;
        CHECK(stderr_logged);                       // stderr is the log, never the protocol
    }

    // A stand-in llama-server as the engine, and two "models" for it.
    fs::path eng = dir / "fake-engine";
    fs::create_directories(eng);
    std::ofstream(eng / "llama-server") << "#!/bin/sh\nexec python3 " << (here / "fake_llama_server.py").string() << " \"$@\"\n";
    fs::permissions(eng / "llama-server", fs::perms::owner_all);
    fs::path models = dir / "models";
    fs::create_directories(models);
    write_tiny_gguf(models / "calc-Q4_K_M.gguf");
    write_tiny_gguf(models / "notools-Q4_K_M.gguf");
    lab.call("models.addFolder", {{"path", models.string()}});
    lab.call("engines.add", {{"source", eng.string()}});
    json ready = wait_for([&] { return lab.call("engines.list", {})[0]; },
                          [](const json &e) { return e["state"] == "ready" || e["state"] == "failed"; }, 60);
    CHECK(!ready.is_null() && ready["state"] == "ready");
    auto load = [&](const std::string &name) {
        json r = lab.call("runtime.load", {{"model", (models / name).string()}, {"params", {{"context", 512}}}});
        return wait_for([&] { return lab.call("runtime.list", {}); }, [&](const json &l) {
            for (const auto &x : l) if (x["id"] == r["id"]) return x["state"] != "loading";
            return false;
        }, 60).is_null() ? std::string() : r["alias"].get<std::string>();
    };
    std::string calc = load("calc-Q4_K_M.gguf");
    CHECK(!calc.empty());
    auto ask = [&](const json &params, const std::string &model) {
        json c = lab.call("chat.create", {{"model", model}, {"params", params}});
        lab.call("chat.send", {{"conversation", c["id"]}, {"text", "Add 2 and 3."}});
        json m = wait_for([&] { return lab.call("chat.messages", {{"conversation", c["id"]}}); },
                          [](const json &x) { return x.size() == 2 && !x[1]["meta"].contains("streaming"); }, 60);
        return m.is_null() ? json() : m[1];
    };

    // Asked, allowed, run, answered from the result.
    json r1 = ask(json::object(), calc);
    CHECK(!r1.is_null() && r1["content"] == "Let me add them.\n\nThe sum is 5.");
    if (!r1.is_null()) {
        const json &calls = r1["meta"]["tool_calls"];
        CHECK(calls.size() == 1 && calls[0]["name"] == "fixture__add" && calls[0]["server"] == "fixture" &&
              calls[0]["tool"] == "add" && calls[0]["arguments"]["b"] == 3 && calls[0]["result"] == "5");
        // Where in the text the call was made, so the apps can draw it there.
        CHECK(calls.size() == 1 && calls[0].value("at", 0) == std::string("Let me add them.").size());
        if (r1["content"] != "Let me add them.\n\nThe sum is 5.") std::cerr << r1.dump(2) << "\n";
    }
    CHECK(count("chat.tool", "asking") == 1 && count("chat.tool", "running") == 1 && count("chat.tool", "done") == 1);

    // Declined: the tool does not run and the model is told so.
    answer = 0;
    json r2 = ask(json::object(), calc);
    CHECK(!r2.is_null() && r2["meta"]["tool_calls"][0].value("declined", false) &&
          r2["content"].get<std::string>().find("declined") != std::string::npos);
    CHECK(count("chat.tool", "running") == 1);

    // A trusted server is not asked about.
    cfg["mcpServers"]["fixture"]["trusted"] = true;
    lab.call("mcp.setConfig", {{"config", cfg}});
    wait_for([&] { return lab.call("mcp.status", {}); }, [](const json &l) {
        for (const auto &s : l) if (s["name"] == "fixture") return s["state"] == "ready";
        return false;
    }, 60);
    int asked = count("chat.tool", "asking");
    json r3 = ask(json::object(), calc);
    CHECK(!r3.is_null() && r3["content"] == "Let me add them.\n\nThe sum is 5." && count("chat.tool", "asking") == asked);

    // Anthropic's Messages API on the gateway, over the same engine.
    {
        int port = free_port();
        lab.call("gateway.start", {{"port", port}, {"require_key", true}});
        std::string base = "http://127.0.0.1:" + std::to_string(port);
        HttpOptions o;
        o.headers["x-api-key"] = lab.call("keys.create", {{"name", "anthropic"}})["key"];
        o.headers["anthropic-version"] = "2023-06-01";
        o.headers["Content-Type"] = "application/json";
        auto post = [&](const std::string &path, const json &body) { return http_request("POST", base + path, body.dump(), o); };
        json schema = {{"type", "object"}, {"properties", {{"a", {{"type", "integer"}}}, {"b", {{"type", "integer"}}}}}};
        json tool = {{"name", "calc__add"}, {"description", "Add."}, {"input_schema", schema}};
        json tools = json::array({tool});
        json ask = {{"model", "claude-some-model"}, {"max_tokens", 64}, {"system", "Be brief."}, {"tools", tools},
                    {"messages", json::array({{{"role", "user"}, {"content", "Add 2 and 3."}}})}};
        HttpResponse r1 = post("/v1/messages", ask);
        json m1 = r1.status == 200 ? json::parse(r1.body) : json();
        if (r1.status != 200) std::cerr << r1.status << " " << r1.body << "\n";
        CHECK(r1.status == 200 && m1["type"] == "message" && m1["role"] == "assistant" && m1["model"] == calc &&
              m1["stop_reason"] == "tool_use" && m1["content"].size() == 2);
        if (m1.is_object() && m1["content"].size() == 2) {
            CHECK(m1["content"][0]["type"] == "text" && m1["content"][0]["text"] == "Let me add them.");
            const json &use = m1["content"][1];
            CHECK(use["type"] == "tool_use" && use["name"] == "calc__add" && use["id"] == "call_1" &&
                  use["input"] == json({{"a", 2}, {"b", 3}}));
            CHECK(m1["usage"]["input_tokens"] == 10 && m1["usage"]["output_tokens"] == 5);
            // The result goes back as a tool_result block; the answer is read from it.
            json follow = ask;
            follow["messages"].push_back({{"role", "assistant"}, {"content", m1["content"]}});
            follow["messages"].push_back({{"role", "user"}, {"content", json::array({{{"type", "tool_result"},
                {"tool_use_id", "call_1"}, {"content", json::array({{{"type", "text"}, {"text", "5"}}})}}})}});
            HttpResponse r2 = post("/v1/messages", follow);
            json m2 = r2.status == 200 ? json::parse(r2.body) : json();
            CHECK(r2.status == 200 && m2["stop_reason"] == "end_turn" && m2["content"][0]["text"] == "The sum is 5.");
        }
        // Streamed: the events in the order Anthropic's clients read them.
        ask["stream"] = true;
        HttpResponse s1 = post("/v1/messages", ask);
        std::vector<std::string> kinds;
        std::string partial;
        SseParser sp([&](const std::string &d) {
            json e = json::parse(d);
            kinds.push_back(e["type"]);
            if (e["type"] == "content_block_delta" && e["delta"]["type"] == "input_json_delta") partial += e["delta"]["partial_json"].get<std::string>();
            if (e["type"] == "message_delta") CHECK(e["delta"]["stop_reason"] == "tool_use");
        });
        sp.feed(s1.body.data(), s1.body.size());
        std::vector<std::string> want = {"message_start", "content_block_start", "content_block_delta", "content_block_stop",
                                         "content_block_start", "content_block_delta", "content_block_delta",
                                         "content_block_stop", "message_delta", "message_stop"};
        CHECK(s1.status == 200 && kinds == want && json::parse(partial) == json({{"a", 2}, {"b", 3}}));
        if (kinds != want) std::cerr << s1.body << "\n";
        // No tools: plain text. Errors in Anthropic's shape. A token count.
        json plain = {{"model", calc}, {"max_tokens", 16}, {"messages", json::array({{{"role", "user"},
                      {"content", json::array({{{"type", "text"}, {"text", "Hi"}}})}}})}};
        HttpResponse r3 = post("/v1/messages", plain);
        CHECK(r3.status == 200 && json::parse(r3.body)["content"][0]["text"] == "No tools here.");
        HttpResponse bad = post("/v1/messages", {{"model", calc}});
        CHECK(bad.status == 400 && json::parse(bad.body)["type"] == "error" &&
              json::parse(bad.body)["error"]["type"] == "invalid_request_error");
        HttpOptions nokey = o;
        nokey.headers.erase("x-api-key");
        HttpResponse unauth = http_request("POST", base + "/v1/messages", plain.dump(), nokey);
        CHECK(unauth.status == 401 && json::parse(unauth.body)["error"]["type"] == "authentication_error");
        HttpResponse ct = post("/v1/messages/count_tokens", plain);
        CHECK(ct.status == 200 && json::parse(ct.body)["input_tokens"].get<int64_t>() > 0);
        lab.call("gateway.stop", {});
    }

    // Tools switched off for one chat, and a model whose template takes none.
    json r4 = ask({{"tools", false}}, calc);
    CHECK(!r4.is_null() && r4["content"] == "No tools here." && !r4["meta"].contains("tool_calls"));
    std::string plain = load("notools-Q4_K_M.gguf");
    json r5 = ask(json::object(), plain);
    CHECK(!r5.is_null() && r5["content"] == "No tools here." && r5["meta"].value("tools_unavailable", false));
    lab.call("runtime.unloadAll", {});
}

// --- the whole path, with a real engine and model ----------------------------------------
static json wait_for(const std::function<json()> &poll, const std::function<bool(const json &)> &done, int seconds) {
    for (int i = 0; i < seconds * 10; ++i) {
        json j = poll();
        if (done(j)) return j;
        ::usleep(100000);
    }
    return nullptr;
}

static void test_end_to_end(const std::string &engine_dir, const std::string &model) {
    std::cerr << "end to end with " << engine_dir << " and " << model << "\n";
    fs::path dir = temp_dir("e2e");
    Lab lab(dir);
    std::mutex mu;
    std::vector<std::pair<std::string, json>> events;
    lab.set_event_sink([&](const std::string &k, const json &p) {
        std::lock_guard<std::mutex> lock(mu);
        events.emplace_back(k, p);
    });
    lab.call("models.addFolder", {{"path", fs::path(model).parent_path().string()}});
    json eng = lab.call("engines.add", {{"source", engine_dir}});
    json ready = wait_for([&] { return lab.call("engines.list", {})[0]; },
                          [](const json &e) { return e["state"] == "ready" || e["state"] == "failed"; }, 3600);
    CHECK(!ready.is_null() && ready["state"] == "ready");
    if (ready.is_null() || ready["state"] != "ready") { std::cerr << ready.dump(2) << "\n"; return; }
    CHECK(!ready["version"].get<std::string>().empty() && ready["capabilities"]["jinja"].is_boolean());
    json models = lab.call("models.list", {});
    CHECK(!models.empty());
    json info = lab.call("models.info", {{"path", model}});
    CHECK(info["gguf"]["layers"].get<int>() > 0 && info["estimate"]["total"].get<uint64_t>() > 0);

    json rt = lab.call("runtime.load", {{"model", model}, {"alias", "e2e"}, {"params", {{"context", 2048}, {"gpu_layers", 0}}}});
    json loaded = wait_for([&] { return lab.call("runtime.list", {})[0]; },
                           [](const json &r) { return r["state"] != "loading"; }, 300);
    CHECK(!loaded.is_null() && loaded["state"] == "ready");
    if (loaded.is_null() || loaded["state"] != "ready") {
        std::cerr << (loaded.is_null() ? "timeout" : loaded.dump(2)) << "\n";
        return;
    }

    json conv = lab.call("chat.create", {{"model", "e2e"}, {"params", {{"temperature", 0}, {"max_tokens", 24}}}});
    json sent = lab.call("chat.send", {{"conversation", conv["id"]}, {"text", "Say hello in one short sentence."}});
    json msgs = wait_for([&] { return lab.call("chat.messages", {{"conversation", conv["id"]}}); },
                         [](const json &m) { return m.size() == 2 && !m[1]["meta"].contains("streaming"); }, 300);
    CHECK(!msgs.is_null());
    if (!msgs.is_null()) {
        std::cerr << "reply: " << msgs[1]["content"] << " meta " << msgs[1]["meta"].dump() << "\n";
        CHECK(!msgs[1]["content"].get<std::string>().empty() && !msgs[1]["meta"].contains("error"));
        CHECK(msgs[1]["meta"].value("tokens_per_second", 0.0) > 0);
    }
    {
        std::lock_guard<std::mutex> lock(mu);
        int tokens = 0;
        for (const auto &[k, p] : events) tokens += k == "chat.token";
        CHECK(tokens > 1);   // it streamed
    }
    CHECK(lab.call("chat.conversations", {})[0]["title"] == "Say hello in one short sentence.");
    CHECK(lab.call("chat.export", {{"conversation", conv["id"]}}).get<std::string>().find("**You**") != std::string::npos);

    // A dataset with the chat model as its embedding model, and an assistant that retrieves from it.
    fs::path docs = dir / "docs";
    fs::create_directories(docs);
    std::ofstream(docs / "tides.md") << "# Tides\n\nThe secret harbour code is BLUE-HERON-42. Tides follow the moon.\n";
    std::ofstream(docs / "cooking.txt") << "Boil pasta in salted water for nine minutes.\n";
    json ds = lab.call("datasets.create", {{"name", "notes"}, {"embed_model", model}});
    lab.call("datasets.ingest", {{"dataset", ds["id"]}, {"paths", {docs.string()}}});
    json docs_ready = wait_for([&] { return lab.call("datasets.documents", {{"dataset", ds["id"]}}); },
                               [](const json &d) {
                                   if (d.size() != 2) return false;
                                   for (const auto &x : d) if (x["status"] != "ready" && x["status"] != "failed") return false;
                                   return true;
                               }, 600);
    CHECK(!docs_ready.is_null());
    if (!docs_ready.is_null()) for (const auto &d : docs_ready) { CHECK(d["status"] == "ready"); if (d["status"] != "ready") std::cerr << d.dump() << "\n"; }
    json hits = lab.call("datasets.search", {{"datasets", {ds["id"]}}, {"query", "harbour code"}, {"k", 1}});
    CHECK(hits.size() == 1 && hits[0]["name"] == "tides.md");
    json asst = lab.call("assistants.save", {{"name", "Harbour"}, {"system_prompt", "Answer briefly."},
                                             {"model", "e2e"}, {"datasets", {ds["id"]}}, {"top_k", 1}});
    json c2 = lab.call("chat.create", {{"assistant_id", asst["id"]}, {"params", {{"temperature", 0}, {"max_tokens", 16}}}});
    lab.call("chat.send", {{"conversation", c2["id"]}, {"text", "What is the harbour code?"}});
    json m2 = wait_for([&] { return lab.call("chat.messages", {{"conversation", c2["id"]}}); },
                       [](const json &m) { return m.size() == 2 && !m[1]["meta"].contains("streaming"); }, 300);
    CHECK(!m2.is_null() && m2[1]["meta"].contains("citations") && m2[1]["meta"]["citations"][0]["name"] == "tides.md");

    // The gateway in front of it, with a key, streaming and not.
    int port = free_port();
    lab.call("gateway.start", {{"port", port}, {"require_key", true}});
    std::string key = lab.call("keys.create", {{"name", "e2e"}})["key"];
    HttpOptions o;
    o.headers["Authorization"] = "Bearer " + key;
    json body = {{"model", "e2e"}, {"messages", {{{"role", "user"}, {"content", "Count to three."}}}}, {"max_tokens", 12}};
    json r = http_json("POST", "http://127.0.0.1:" + std::to_string(port) + "/v1/chat/completions", body, o);
    CHECK(!r["choices"][0]["message"]["content"].get<std::string>().empty());
    body["stream"] = true;
    int chunks = 0;
    http_sse("http://127.0.0.1:" + std::to_string(port) + "/v1/chat/completions", body.dump(), o,
             [&](const std::string &d) { chunks += d != "[DONE]"; });
    CHECK(chunks > 1);
    json log = lab.call("gateway.log", {});
    CHECK(log.size() >= 2 && log[0]["key_name"] == "e2e" && log[0]["completion_tokens"].get<int>() > 0);
    // Anthropic's Messages API on the real engine, streamed and not; its count_tokens uses the
    // engine's template and tokenizer.
    {
        HttpOptions ao;
        ao.headers["x-api-key"] = key;
        json mbody = {{"model", "e2e"}, {"max_tokens", 12}, {"system", "Be brief."},
                      {"messages", {{{"role", "user"}, {"content", "Count to three."}}}}};
        json m = http_json("POST", "http://127.0.0.1:" + std::to_string(port) + "/v1/messages", mbody, ao);
        CHECK(m["type"] == "message" && m["content"][0]["type"] == "text" &&
              !m["content"][0]["text"].get<std::string>().empty() && m["usage"]["output_tokens"].get<int>() > 0);
        mbody["stream"] = true;
        int deltas = 0;
        bool stopped = false;
        ao.headers["Accept"] = "text/event-stream";
        http_sse("http://127.0.0.1:" + std::to_string(port) + "/v1/messages", mbody.dump(), ao, [&](const std::string &d) {
            json e = json::parse(d);
            deltas += e["type"] == "content_block_delta";
            stopped = stopped || e["type"] == "message_stop";
        });
        CHECK(deltas > 1 && stopped);
        mbody.erase("stream");
        json ct = http_json("POST", "http://127.0.0.1:" + std::to_string(port) + "/v1/messages/count_tokens", mbody, ao);
        CHECK(ct["input_tokens"].get<int>() > 5 && ct["input_tokens"].get<int>() < 200);
    }
    lab.call("runtime.unloadAll", {});
    CHECK(lab.call("runtime.list", {}).empty());

    // A copy of a chat carries its messages.
    json dup = lab.call("chat.duplicate", {{"id", conv["id"]}});
    json dm = lab.call("chat.messages", {{"conversation", dup["id"]}});
    CHECK(dm.size() == 2);
    // Undo: the user's message and everything after it go; the text comes back to the caller.
    json undone = lab.call("chat.truncate", {{"message", dm[0]["id"]}});
    CHECK(undone["removed"]["role"] == "user" && lab.call("chat.messages", {{"conversation", dup["id"]}}).empty());

    // Per-model settings apply at load; the model as its own draft (same vocabulary).
    lab.call("models.setDefaults", {{"model", model}, {"params", {{"context", 1024}, {"gpu_layers", 0}}}});
    auto wait_ready = [&](const std::string &id) {
        return wait_for([&] { return lab.call("runtime.list", {}); }, [&](const json &l) {
            for (const auto &r : l) if (r["id"] == id) return r["state"] != "loading";
            return true;
        }, 300);
    };
    json sd = lab.call("runtime.load", {{"model", model}, {"alias", "spec"}, {"params", {{"draft", model}, {"draft_max", 4}}}});
    wait_ready(sd["id"]);
    json spec = lab.call("runtime.list", {})[0];
    CHECK(spec["state"] == "ready" && spec["params"]["context"] == 1024 && spec["params"]["draft"] == model);
    if (spec["state"] != "ready") std::cerr << spec.dump(2).substr(0, 3000) << "\n";
    bool md = false;
    for (const auto &a : spec["argv"]) md = md || a == "-md";
    CHECK(md);
    lab.call("runtime.unloadAll", {});
    lab.call("models.setDefaults", {{"model", model}, {"params", nullptr}});

    // JIT models: a new one evicts the previous; an idle one unloads after its TTL.
    json j1 = lab.call("runtime.load", {{"model", model}, {"alias", "j1"}, {"jit", true}, {"ttl", 0.0}});
    wait_ready(j1["id"]);
    json j2 = lab.call("runtime.load", {{"model", model}, {"alias", "j2"}, {"jit", true}, {"ttl", 0.03}});
    json l2 = lab.call("runtime.list", {});
    CHECK(l2.size() == 1 && l2[0]["alias"] == "j2");
    wait_ready(j2["id"]);
    json gone = wait_for([&] { return lab.call("runtime.list", {}); }, [](const json &l) { return l.empty(); }, 30);
    CHECK(!gone.is_null());                                            // 1.8 s idle, then unloaded
}

// Strife as an engine: a V4 GGUF (or any GGUF Strife runs) served by python -m hypernix.strife.server.
static void test_strife(const std::string &python, const std::string &model) {
    std::cerr << "strife with " << python << " and " << model << "\n";
    fs::path dir = temp_dir("strife");
    Lab lab(dir);
    lab.call("models.addFolder", {{"path", fs::path(model).parent_path().string()}});
    json e = lab.call("engines.add", {{"source", "strife:" + python}});
    CHECK(e["kind"] == "strife" && e["name"] == "Strife");
    json ready = wait_for([&] { return lab.call("engines.list", {})[0]; },
                          [](const json &x) { return x["state"] == "ready" || x["state"] == "failed"; }, 120);
    CHECK(!ready.is_null() && ready["state"] == "ready" && ready["capabilities"]["strife"] == true);
    if (ready.is_null() || ready["state"] != "ready") { std::cerr << (ready.is_null() ? "timeout" : ready.dump(2)) << "\n"; return; }
    lab.call("runtime.load", {{"model", model}, {"alias", "v4"}, {"params", {{"context", 512}}}});
    json loaded = wait_for([&] { return lab.call("runtime.list", {})[0]; },
                           [](const json &r) { return r["state"] != "loading"; }, 300);
    CHECK(!loaded.is_null() && loaded["state"] == "ready");
    if (loaded.is_null() || loaded["state"] != "ready") { std::cerr << (loaded.is_null() ? "timeout" : loaded.dump(2)) << "\n"; return; }
    json conv = lab.call("chat.create", {{"model", "v4"}, {"params", {{"temperature", 0}, {"max_tokens", 8}}}});
    lab.call("chat.send", {{"conversation", conv["id"]}, {"text", "The tide"}});
    json msgs = wait_for([&] { return lab.call("chat.messages", {{"conversation", conv["id"]}}); },
                         [](const json &m) { return m.size() == 2 && !m[1]["meta"].contains("streaming"); }, 300);
    CHECK(!msgs.is_null() && !msgs[1]["meta"].contains("error"));
    if (!msgs.is_null()) std::cerr << "strife reply: " << msgs[1]["content"] << " meta " << msgs[1]["meta"].dump() << "\n";
    CHECK_THROWS(lab.call("runtime.load", {{"model", model}, {"alias", "emb"}, {"params", {{"embedding", true}}}}));
    lab.call("runtime.unloadAll", {});
}

// An engine from a GitHub URL: cloned and built by the core (slow: a full llama.cpp build).
static void test_engine_from_url(const std::string &url) {
    std::cerr << "engine from " << url << "\n";
    fs::path dir = temp_dir("url");
    Lab lab(dir);
    json e = lab.call("engines.add", {{"source", url}});
    CHECK(e["kind"] == "git");
    json done = wait_for([&] { return lab.call("engines.list", {})[0]; },
                         [](const json &x) { return x["state"] == "ready" || x["state"] == "failed"; }, 7200);
    CHECK(!done.is_null() && done["state"] == "ready");
    if (!done.is_null()) std::cerr << "state " << done["state"] << " version " << done["version"] << " server " << done["server"] << "\n";
    if (!done.is_null() && done["state"] != "ready") std::cerr << lab.call("engines.log", {{"id", e["id"]}}).get<std::string>().substr(0, 4000) << "\n";
}

int main() {
    test_util();
    test_engine_sources();
    test_gguf();
    test_text();
    test_store();
    test_http_parse();
    test_chat_request();
    test_lab_and_gateway();
    test_mcp_and_tools();
    const char *engine = std::getenv("HNXLAB_TEST_ENGINE");
    const char *model = std::getenv("HNXLAB_TEST_MODEL");
    if (engine && model) test_end_to_end(engine, model);
    else std::cerr << "(set HNXLAB_TEST_ENGINE and HNXLAB_TEST_MODEL for the end-to-end test)\n";
    if (const char *url = std::getenv("HNXLAB_TEST_ENGINE_URL")) test_engine_from_url(url);
    const char *py = std::getenv("HNXLAB_TEST_STRIFE_PYTHON");
    const char *sm = std::getenv("HNXLAB_TEST_STRIFE_MODEL");
    if (py && sm) test_strife(py, sm);
    else std::cerr << "(set HNXLAB_TEST_STRIFE_PYTHON and HNXLAB_TEST_STRIFE_MODEL for the Strife test)\n";
    std::cerr << checks - failures << "/" << checks << " checks passed\n";
    return failures ? 1 : 0;
}
