#pragma once
// The SQLite database: chats, assistants, datasets and their chunks, API keys, the request log.

#include "util.hpp"

#include <mutex>

struct sqlite3;

namespace hnxlab {

class Store {
public:
    explicit Store(const fs::path &file);
    ~Store();
    Store(const Store &) = delete;
    Store &operator=(const Store &) = delete;

    // Runs *sql* with positional parameters (?1, ?2...) and returns the rows as JSON
    // objects. Strings, numbers, null and booleans bind as themselves; a json with key
    // "$blob" (a string of bytes) binds as a BLOB, and BLOB columns come back as such.
    json query(const std::string &sql, const json &params = json::array());
    int64_t exec(const std::string &sql, const json &params = json::array());   // last insert id
    void transaction(const std::function<void()> &fn);

private:
    sqlite3 *db_ = nullptr;
    std::recursive_mutex mu_;
    void migrate();
};

std::string floats_to_blob(const std::vector<float> &v);
std::vector<float> blob_to_floats(const std::string &b);

}  // namespace hnxlab
