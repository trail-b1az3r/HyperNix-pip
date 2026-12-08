#include "hnxlab/lab_api.h"

#include "lab.hpp"

#include <cstdlib>
#include <cstring>

using hnxlab::json;

struct hnxlab_handle {
    std::unique_ptr<::hnxlab::Lab> lab;
};

static char *dup(const std::string &s) {
    char *out = static_cast<char *>(std::malloc(s.size() + 1));
    if (out) std::memcpy(out, s.c_str(), s.size() + 1);
    return out;
}

extern "C" {

hnxlab_handle *hnxlab_open(const char *data_dir) {
    try {
        auto *h = new hnxlab_handle();
        h->lab = std::make_unique<::hnxlab::Lab>(data_dir ? std::filesystem::path(data_dir) : std::filesystem::path());
        return h;
    } catch (...) {
        return nullptr;
    }
}

void hnxlab_close(hnxlab_handle *h) { delete h; }

void hnxlab_set_event_sink(hnxlab_handle *h, hnxlab_event_fn fn, void *ctx) {
    if (!h) return;
    if (!fn) {
        h->lab->set_event_sink(nullptr);
        return;
    }
    h->lab->set_event_sink([fn, ctx](const std::string &kind, const json &payload) {
        std::string body = payload.dump(-1, ' ', false, json::error_handler_t::replace);
        fn(ctx, kind.c_str(), body.c_str());
    });
}

char *hnxlab_call(hnxlab_handle *h, const char *method, const char *json_args) {
    json out;
    try {
        if (!h) throw ::hnxlab::LabError("the core is not open");
        json args = (json_args && *json_args) ? json::parse(json_args) : json::object();
        out = {{"ok", true}, {"result", h->lab->call(method ? method : "", args)}};
    } catch (const std::exception &e) {
        out = {{"ok", false}, {"error", e.what()}};
    }
    return dup(out.dump(-1, ' ', false, json::error_handler_t::replace));
}

void hnxlab_free(char *s) { std::free(s); }

}
