#include "rag.hpp"

#include "http.hpp"
#include "process.hpp"

#include <algorithm>
#include <cmath>
#include <regex>
#include <set>
#include <unordered_map>

namespace hnxlab {

namespace {

const std::set<std::string> TEXT_EXT = {
    ".txt", ".md", ".markdown", ".rst", ".csv", ".tsv", ".json", ".jsonl", ".yaml", ".yml", ".toml", ".ini",
    ".log", ".xml", ".tex", ".py", ".js", ".ts", ".tsx", ".jsx", ".c", ".h", ".cc", ".cpp", ".hpp", ".rs",
    ".go", ".java", ".kt", ".swift", ".rb", ".php", ".sh", ".sql", ".lua", ".cs", ".m", ".r", ".qml", ".css",
    ".scss", ".vue", ".svelte", ".org", ".adoc"};

std::string strip_html(const std::string &html) {
    std::string s = std::regex_replace(html, std::regex(R"(<(script|style)[^>]*>[\s\S]*?</\1>)", std::regex::icase), " ");
    s = std::regex_replace(s, std::regex(R"(<br\s*/?>|</p>|</div>|</h[1-6]>|</li>)", std::regex::icase), "\n");
    s = std::regex_replace(s, std::regex(R"(<[^>]+>)"), " ");
    const std::pair<const char *, const char *> ents[] = {{"&nbsp;", " "}, {"&amp;", "&"}, {"&lt;", "<"},
                                                          {"&gt;", ">"}, {"&quot;", "\""}, {"&#39;", "'"}};
    for (const auto &[from, to] : ents) s = std::regex_replace(s, std::regex(from), to);
    s = std::regex_replace(s, std::regex(R"([ \t]+)"), " ");
    s = std::regex_replace(s, std::regex(R"(\n\s*\n\s*\n+)"), "\n\n");
    return trim(s);
}

std::vector<std::string> tokens_of(const std::string &text) {
    std::vector<std::string> out;
    std::string cur;
    for (unsigned char c : text) {
        if (std::isalnum(c) || c >= 0x80) cur.push_back(static_cast<char>(std::tolower(c)));
        else if (!cur.empty()) { out.push_back(cur); cur.clear(); }
    }
    if (!cur.empty()) out.push_back(cur);
    return out;
}

void normalise(std::vector<float> &v) {
    double n = 0;
    for (float x : v) n += static_cast<double>(x) * x;
    n = std::sqrt(n);
    if (n > 0) for (float &x : v) x = static_cast<float>(x / n);
}

}  // namespace

std::string extract_text(const fs::path &path) {
    std::string ext = lower(path.extension().string());
    if (ext == ".html" || ext == ".htm") return strip_html(read_file(path));
    if (ext == ".pdf") {
        if (!which("pdftotext")) throw LabError("reading PDFs needs pdftotext (poppler-utils)");
        auto [rc, out] = run_capture({"pdftotext", "-layout", "-enc", "UTF-8", path.string(), "-"}, {}, 120000);
        if (rc != 0) throw LabError("pdftotext could not read " + path.filename().string());
        return out;
    }
    if (TEXT_EXT.count(ext) || ext.empty()) {
        std::string s = read_file(path);
        if (s.find('\0') != std::string::npos) throw LabError(path.filename().string() + " is not text");
        return s;
    }
    throw LabError("cannot read " + ext + " files yet (text, code, Markdown, HTML and PDF)");
}

std::vector<std::string> chunk_text(const std::string &text, size_t size, size_t overlap) {
    std::vector<std::string> out;
    if (size < 64) size = 64;
    if (overlap >= size / 2) overlap = size / 4;
    size_t pos = 0;
    const size_t n = text.size();
    while (pos < n) {
        size_t end = std::min(n, pos + size);
        if (end < n) {
            // Prefer to end at a paragraph, then a sentence, then a word.
            size_t window_start = pos + size / 2;
            size_t cut = text.rfind("\n\n", end);
            if (cut == std::string::npos || cut < window_start) {
                cut = std::string::npos;
                for (const char *p : {". ", "! ", "? ", "\n"}) {
                    size_t c = text.rfind(p, end);
                    if (c != std::string::npos && c >= window_start && (cut == std::string::npos || c > cut)) cut = c + 1;
                }
            }
            if (cut == std::string::npos || cut < window_start) {
                size_t sp = text.rfind(' ', end);
                cut = (sp != std::string::npos && sp >= window_start) ? sp : end;
            }
            end = cut;
        }
        // Never split a UTF-8 sequence.
        while (end < n && (static_cast<unsigned char>(text[end]) & 0xC0) == 0x80) ++end;
        std::string piece = trim(text.substr(pos, end - pos));
        if (!piece.empty()) out.push_back(piece);
        if (end >= n) break;
        size_t next = end > overlap ? end - overlap : end;
        while (next < n && (static_cast<unsigned char>(text[next]) & 0xC0) == 0x80) ++next;
        pos = std::max(next, pos + 1);
    }
    return out;
}

double keyword_score(const std::string &query, const std::string &text) {
    auto q = tokens_of(query);
    auto t = tokens_of(text);
    if (q.empty() || t.empty()) return 0;
    std::unordered_map<std::string, int> tf;
    for (const auto &w : t) ++tf[w];
    double score = 0;
    std::set<std::string> uniq(q.begin(), q.end());
    for (const auto &w : uniq) {
        auto it = tf.find(w);
        if (it == tf.end()) continue;
        double weight = std::log(1.0 + static_cast<double>(w.size()));   // longer words are rarer
        score += weight * (1.0 + std::log(static_cast<double>(it->second)));
    }
    return score / std::sqrt(static_cast<double>(t.size()));
}

Rag::~Rag() {
    std::vector<std::thread> jobs;
    {
        std::lock_guard<std::mutex> lock(mu_);
        jobs.swap(jobs_);
    }
    for (auto &t : jobs)
        if (t.joinable()) t.join();
}

json Rag::datasets() const {
    return ctx_.store->query(
        "SELECT d.*, (SELECT COUNT(*) FROM documents WHERE dataset_id=d.id) AS documents,"
        " (SELECT COUNT(*) FROM chunks WHERE dataset_id=d.id) AS chunks FROM datasets d ORDER BY d.name");
}

json Rag::create(const json &args) {
    std::string name = trim(args.value("name", ""));
    if (name.empty()) throw LabError("a dataset needs a name");
    int64_t id = ctx_.store->exec(
        "INSERT INTO datasets(name, description, embed_model, chunk_chars, overlap_chars, created) VALUES(?,?,?,?,?,?)",
        {name, args.value("description", ""), args.value("embed_model", ""), args.value("chunk_chars", 1200),
         args.value("overlap_chars", 200), now_ms()});
    return ctx_.store->query("SELECT * FROM datasets WHERE id=?", {id})[0];
}

json Rag::update(const json &args) {
    int64_t id = args.at("id").get<int64_t>();
    json cur = ctx_.store->query("SELECT * FROM datasets WHERE id=?", {id});
    if (cur.empty()) throw LabError("no dataset " + std::to_string(id));
    json d = cur[0];
    for (const char *k : {"name", "description", "embed_model", "chunk_chars", "overlap_chars"})
        if (args.contains(k)) d[k] = args[k];
    ctx_.store->exec("UPDATE datasets SET name=?, description=?, embed_model=?, chunk_chars=?, overlap_chars=? WHERE id=?",
                     {d["name"], d["description"], d["embed_model"], d["chunk_chars"], d["overlap_chars"], id});
    return d;
}

void Rag::remove(int64_t id) {
    ctx_.store->exec("DELETE FROM chunks WHERE dataset_id=?", {id});
    ctx_.store->exec("DELETE FROM documents WHERE dataset_id=?", {id});
    ctx_.store->exec("DELETE FROM datasets WHERE id=?", {id});
}

json Rag::documents(int64_t dataset) const {
    return ctx_.store->query("SELECT * FROM documents WHERE dataset_id=? ORDER BY id DESC", {dataset});
}

void Rag::remove_document(int64_t id) {
    ctx_.store->exec("DELETE FROM chunks WHERE document_id=?", {id});
    ctx_.store->exec("DELETE FROM documents WHERE id=?", {id});
}

std::vector<std::vector<float>> Rag::embed(const std::string &model, const std::vector<std::string> &texts) {
    std::string rt = runtimes_.find_embedding(model);
    if (rt.empty()) {
        std::string alias = shard_of(fs::path(model).filename().string()).base + "#embed";
        json r = runtimes_.load_and_wait({{"model", model}, {"alias", alias},
                                          {"params", {{"embedding", true}, {"pooling", "mean"}, {"parallel", 1}}}});
        rt = r["id"];
    }
    json rec = runtimes_.get(rt);
    std::vector<std::vector<float>> out;
    const size_t batch = 16;
    for (size_t i = 0; i < texts.size(); i += batch) {
        json input = json::array();
        for (size_t j = i; j < std::min(texts.size(), i + batch); ++j) input.push_back(texts[j]);
        HttpOptions o;
        o.timeout_ms = 300000;
        json r = http_json("POST", rec["url"].get<std::string>() + "/v1/embeddings",
                           {{"input", input}, {"model", rec["alias"]}}, o);
        auto data = r.value("data", json::array());
        std::sort(data.begin(), data.end(), [](const json &a, const json &b) { return a.value("index", 0) < b.value("index", 0); });
        for (const auto &d : data) {
            auto v = d["embedding"].get<std::vector<float>>();
            normalise(v);
            out.push_back(std::move(v));
        }
    }
    if (out.size() != texts.size()) throw LabError("the embedding model returned " + std::to_string(out.size()) +
                                                   " vectors for " + std::to_string(texts.size()) + " texts");
    return out;
}

json Rag::ingest(int64_t dataset, const std::vector<std::string> &paths) {
    json ds = ctx_.store->query("SELECT * FROM datasets WHERE id=?", {dataset});
    if (ds.empty()) throw LabError("no dataset " + std::to_string(dataset));
    std::vector<fs::path> files;
    for (const auto &p : paths) {
        std::error_code ec;
        fs::path path = p;
        if (fs::is_directory(path, ec)) {
            for (auto it = fs::recursive_directory_iterator(path, fs::directory_options::skip_permission_denied, ec);
                 it != fs::recursive_directory_iterator(); it.increment(ec)) {
                if (ec) break;
                std::string ext = lower(it->path().extension().string());
                if (it->is_regular_file(ec) && (TEXT_EXT.count(ext) || ext == ".pdf" || ext == ".html" || ext == ".htm"))
                    files.push_back(it->path());
            }
        } else if (fs::is_regular_file(path, ec)) {
            files.push_back(path);
        } else {
            throw LabError(p + " does not exist");
        }
    }
    json docs = json::array();
    for (const auto &f : files) {
        std::error_code ec;
        int64_t doc = ctx_.store->exec(
            "INSERT INTO documents(dataset_id, path, name, bytes, status, created) VALUES(?,?,?,?, 'queued', ?)",
            {dataset, f.string(), f.filename().string(), static_cast<int64_t>(fs::file_size(f, ec)), now_ms()});
        docs.push_back({{"id", doc}, {"path", f.string()}});
    }
    std::lock_guard<std::mutex> lock(mu_);
    jobs_.emplace_back([this, dataset, docs] {
        for (const auto &d : docs) ingest_one(dataset, d["id"], d["path"].get<std::string>());
        ctx_.emit("dataset.changed", {{"dataset", dataset}});
    });
    return docs;
}

void Rag::ingest_one(int64_t dataset, int64_t doc, const fs::path &path) {
    auto status = [&](const std::string &st, const std::string &err, int64_t chunks) {
        ctx_.store->exec("UPDATE documents SET status=?, error=?, chunks=? WHERE id=?", {st, err, chunks, doc});
        ctx_.emit("ingest.progress", {{"dataset", dataset}, {"document", doc}, {"name", path.filename().string()},
                                      {"status", st}, {"error", err}, {"chunks", chunks}});
    };
    try {
        json ds = ctx_.store->query("SELECT * FROM datasets WHERE id=?", {dataset})[0];
        status("reading", "", 0);
        std::string text = extract_text(path);
        auto pieces = chunk_text(text, ds["chunk_chars"].get<int64_t>(), ds["overlap_chars"].get<int64_t>());
        std::vector<std::vector<float>> vectors;
        std::string model = ds.value("embed_model", "");
        if (!model.empty() && !pieces.empty()) {
            status("embedding", "", static_cast<int64_t>(pieces.size()));
            vectors = embed(model, pieces);
        }
        ctx_.store->transaction([&] {
            ctx_.store->exec("DELETE FROM chunks WHERE document_id=?", {doc});
            for (size_t i = 0; i < pieces.size(); ++i) {
                json blob = vectors.empty() ? json(nullptr) : json{{"$blob", floats_to_blob(vectors[i])}};
                ctx_.store->exec("INSERT INTO chunks(document_id, dataset_id, ord, text, embedding) VALUES(?,?,?,?,?)",
                                 {doc, dataset, static_cast<int64_t>(i), pieces[i], blob});
            }
        });
        status("ready", "", static_cast<int64_t>(pieces.size()));
    } catch (const std::exception &ex) {
        status("failed", ex.what(), 0);
    }
}

json Rag::search(const std::vector<int64_t> &datasets, const std::string &query, int k) {
    struct Hit { double score; json row; };
    std::vector<Hit> hits;
    for (int64_t ds_id : datasets) {
        json ds = ctx_.store->query("SELECT * FROM datasets WHERE id=?", {ds_id});
        if (ds.empty()) continue;
        std::string model = ds[0].value("embed_model", "");
        json rows = ctx_.store->query(
            "SELECT c.id, c.text, c.ord, c.embedding, d.name, d.path FROM chunks c JOIN documents d ON d.id=c.document_id"
            " WHERE c.dataset_id=?", {ds_id});
        std::vector<float> q;
        bool vectors = !model.empty() && !rows.empty() && rows[0]["embedding"].is_object();
        if (vectors) q = embed(model, {query})[0];
        for (auto &r : rows) {
            double s;
            if (vectors && r["embedding"].is_object()) {
                auto v = blob_to_floats(r["embedding"]["$blob"].get<std::string>());
                s = 0;
                for (size_t i = 0; i < std::min(v.size(), q.size()); ++i) s += static_cast<double>(v[i]) * q[i];
            } else {
                s = keyword_score(query, r["text"]);
            }
            r.erase("embedding");
            r["dataset"] = ds_id;
            r["score"] = s;
            hits.push_back({s, r});
        }
    }
    std::sort(hits.begin(), hits.end(), [](const Hit &a, const Hit &b) { return a.score > b.score; });
    json out = json::array();
    for (int i = 0; i < std::min<int>(k, static_cast<int>(hits.size())); ++i)
        if (hits[i].score > 0) out.push_back(hits[i].row);
    return out;
}

}  // namespace hnxlab
