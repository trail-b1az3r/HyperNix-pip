#pragma once
// What every part of the core shares: where data lives, the event sink, the database, settings.

#include "store.hpp"
#include "util.hpp"

#include <functional>
#include <mutex>

namespace hnxlab {

class Context {
public:
    fs::path data_dir;
    Store *store = nullptr;
    std::function<void(const std::string &kind, const json &payload)> emit_fn;

    void emit(const std::string &kind, const json &payload) const {
        if (emit_fn) emit_fn(kind, payload);
    }

    json settings() const {
        std::lock_guard<std::mutex> lock(mu_);
        return settings_;
    }
    void set_settings(const json &s) {
        std::lock_guard<std::mutex> lock(mu_);
        settings_ = s;
    }
    // Hugging Face token: the setting, else HF_TOKEN in the environment.
    std::string hf_token() const;

    fs::path engines_dir() const { return data_dir / "engines"; }
    fs::path models_dir() const;   // where downloads go

private:
    mutable std::mutex mu_;
    json settings_ = json::object();
};

}  // namespace hnxlab
