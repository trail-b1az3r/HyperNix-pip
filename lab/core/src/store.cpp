#include "store.hpp"

#include <sqlite3.h>

#include <cstring>

namespace hnxlab {

namespace {

const char *SCHEMA = R"SQL(
CREATE TABLE IF NOT EXISTS conversations (
  id INTEGER PRIMARY KEY, title TEXT NOT NULL, folder TEXT NOT NULL DEFAULT '',
  assistant_id INTEGER, model TEXT NOT NULL DEFAULT '', system_prompt TEXT NOT NULL DEFAULT '',
  params TEXT NOT NULL DEFAULT '{}', pinned INTEGER NOT NULL DEFAULT 0,
  created INTEGER NOT NULL, updated INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS messages (
  id INTEGER PRIMARY KEY, conversation_id INTEGER NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
  role TEXT NOT NULL, content TEXT NOT NULL, meta TEXT NOT NULL DEFAULT '{}', created INTEGER NOT NULL);
CREATE INDEX IF NOT EXISTS messages_by_conversation ON messages(conversation_id, id);
CREATE TABLE IF NOT EXISTS assistants (
  id INTEGER PRIMARY KEY, name TEXT NOT NULL, description TEXT NOT NULL DEFAULT '',
  system_prompt TEXT NOT NULL DEFAULT '', model TEXT NOT NULL DEFAULT '', params TEXT NOT NULL DEFAULT '{}',
  datasets TEXT NOT NULL DEFAULT '[]', top_k INTEGER NOT NULL DEFAULT 4, created INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS datasets (
  id INTEGER PRIMARY KEY, name TEXT NOT NULL, description TEXT NOT NULL DEFAULT '',
  embed_model TEXT NOT NULL DEFAULT '', chunk_chars INTEGER NOT NULL DEFAULT 1200,
  overlap_chars INTEGER NOT NULL DEFAULT 200, created INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS documents (
  id INTEGER PRIMARY KEY, dataset_id INTEGER NOT NULL REFERENCES datasets(id) ON DELETE CASCADE,
  path TEXT NOT NULL, name TEXT NOT NULL, bytes INTEGER NOT NULL, chunks INTEGER NOT NULL DEFAULT 0,
  status TEXT NOT NULL DEFAULT 'pending', error TEXT NOT NULL DEFAULT '', created INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS chunks (
  id INTEGER PRIMARY KEY, document_id INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
  dataset_id INTEGER NOT NULL, ord INTEGER NOT NULL, text TEXT NOT NULL, embedding BLOB);
CREATE INDEX IF NOT EXISTS chunks_by_dataset ON chunks(dataset_id);
CREATE TABLE IF NOT EXISTS api_keys (
  id INTEGER PRIMARY KEY, name TEXT NOT NULL, prefix TEXT NOT NULL, hash TEXT NOT NULL UNIQUE,
  rate_per_minute INTEGER NOT NULL DEFAULT 0, models TEXT NOT NULL DEFAULT '[]',
  revoked INTEGER NOT NULL DEFAULT 0, created INTEGER NOT NULL, last_used INTEGER);
CREATE TABLE IF NOT EXISTS request_log (
  id INTEGER PRIMARY KEY, ts INTEGER NOT NULL, key_name TEXT NOT NULL DEFAULT '', method TEXT NOT NULL,
  path TEXT NOT NULL, model TEXT NOT NULL DEFAULT '', status INTEGER NOT NULL,
  prompt_tokens INTEGER NOT NULL DEFAULT 0, completion_tokens INTEGER NOT NULL DEFAULT 0,
  ms INTEGER NOT NULL DEFAULT 0, client TEXT NOT NULL DEFAULT '');
CREATE TABLE IF NOT EXISTS presets (
  id INTEGER PRIMARY KEY, name TEXT NOT NULL UNIQUE, body TEXT NOT NULL, created INTEGER NOT NULL);
)SQL";

void bind(sqlite3_stmt *st, int i, const json &v) {
    if (v.is_null()) sqlite3_bind_null(st, i);
    else if (v.is_boolean()) sqlite3_bind_int(st, i, v.get<bool>() ? 1 : 0);
    else if (v.is_number_integer() || v.is_number_unsigned()) sqlite3_bind_int64(st, i, v.get<int64_t>());
    else if (v.is_number_float()) sqlite3_bind_double(st, i, v.get<double>());
    else if (v.is_string()) {
        const auto &s = v.get_ref<const std::string &>();
        sqlite3_bind_text(st, i, s.data(), static_cast<int>(s.size()), SQLITE_TRANSIENT);
    } else if (v.is_object() && v.contains("$blob")) {
        const auto &s = v["$blob"].get_ref<const std::string &>();
        sqlite3_bind_blob(st, i, s.data(), static_cast<int>(s.size()), SQLITE_TRANSIENT);
    } else {
        std::string s = v.dump();
        sqlite3_bind_text(st, i, s.data(), static_cast<int>(s.size()), SQLITE_TRANSIENT);
    }
}

}  // namespace

Store::Store(const fs::path &file) {
    fs::create_directories(file.parent_path());
    if (sqlite3_open(file.c_str(), &db_) != SQLITE_OK) throw LabError("cannot open database " + file.string());
    sqlite3_busy_timeout(db_, 5000);
    exec("PRAGMA journal_mode=WAL");
    exec("PRAGMA foreign_keys=ON");
    migrate();
}

Store::~Store() { sqlite3_close(db_); }

void Store::migrate() {
    char *err = nullptr;
    if (sqlite3_exec(db_, SCHEMA, nullptr, nullptr, &err) != SQLITE_OK) {
        std::string msg = err ? err : "schema failed";
        sqlite3_free(err);
        throw LabError(msg);
    }
}

json Store::query(const std::string &sql, const json &params) {
    std::lock_guard<std::recursive_mutex> lock(mu_);
    sqlite3_stmt *st = nullptr;
    if (sqlite3_prepare_v2(db_, sql.c_str(), -1, &st, nullptr) != SQLITE_OK)
        throw LabError(std::string("database: ") + sqlite3_errmsg(db_));
    int i = 1;
    for (const auto &p : params) bind(st, i++, p);
    json rows = json::array();
    int rc;
    while ((rc = sqlite3_step(st)) == SQLITE_ROW) {
        json row = json::object();
        int cols = sqlite3_column_count(st);
        for (int c = 0; c < cols; ++c) {
            const char *name = sqlite3_column_name(st, c);
            switch (sqlite3_column_type(st, c)) {
                case SQLITE_INTEGER: row[name] = sqlite3_column_int64(st, c); break;
                case SQLITE_FLOAT: row[name] = sqlite3_column_double(st, c); break;
                case SQLITE_TEXT:
                    row[name] = std::string(reinterpret_cast<const char *>(sqlite3_column_text(st, c)),
                                            static_cast<size_t>(sqlite3_column_bytes(st, c)));
                    break;
                case SQLITE_BLOB: {
                    const void *b = sqlite3_column_blob(st, c);
                    row[name] = json{{"$blob", std::string(static_cast<const char *>(b),
                                                            static_cast<size_t>(sqlite3_column_bytes(st, c)))}};
                    break;
                }
                default: row[name] = nullptr;
            }
        }
        rows.push_back(std::move(row));
    }
    std::string err = rc == SQLITE_DONE ? "" : sqlite3_errmsg(db_);
    sqlite3_finalize(st);
    if (!err.empty()) throw LabError("database: " + err);
    return rows;
}

int64_t Store::exec(const std::string &sql, const json &params) {
    std::lock_guard<std::recursive_mutex> lock(mu_);
    query(sql, params);
    return sqlite3_last_insert_rowid(db_);
}

void Store::transaction(const std::function<void()> &fn) {
    std::lock_guard<std::recursive_mutex> lock(mu_);
    exec("BEGIN");
    try {
        fn();
        exec("COMMIT");
    } catch (...) {
        exec("ROLLBACK");
        throw;
    }
}

std::string floats_to_blob(const std::vector<float> &v) {
    return std::string(reinterpret_cast<const char *>(v.data()), v.size() * sizeof(float));
}

std::vector<float> blob_to_floats(const std::string &b) {
    std::vector<float> v(b.size() / sizeof(float));
    std::memcpy(v.data(), b.data(), v.size() * sizeof(float));
    return v;
}

}  // namespace hnxlab
