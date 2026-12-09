#pragma once
// The whole backend behind one call: Lab::call(method, args) -> JSON.

#include "chat.hpp"
#include "context.hpp"
#include "engines.hpp"
#include "gateway.hpp"
#include "hub.hpp"
#include "library.hpp"
#include "rag.hpp"
#include "runtime.hpp"

#include <functional>
#include <map>
#include <memory>

namespace hnxlab {

class Lab {
public:
    explicit Lab(const fs::path &data_dir = {});
    ~Lab();

    void set_event_sink(std::function<void(const std::string &, const json &)> fn);
    json call(const std::string &method, const json &args);
    std::vector<std::string> methods() const;

    Context &context() { return ctx_; }

private:
    Context ctx_;
    std::unique_ptr<Store> store_;
    std::unique_ptr<Engines> engines_;
    std::unique_ptr<Hub> hub_;
    std::unique_ptr<Library> library_;
    std::unique_ptr<Runtimes> runtimes_;
    std::unique_ptr<Rag> rag_;
    std::unique_ptr<Mcp> mcp_;          // before chat_: a reply may be calling a tool while chat_ closes
    std::unique_ptr<Chat> chat_;
    std::unique_ptr<Gateway> gateway_;
    std::map<std::string, std::function<json(const json &)>> methods_;
    std::mutex sink_mu_;
    std::function<void(const std::string &, const json &)> sink_;

    void register_methods();
    json settings_view() const;
    void save_settings(const json &patch);
};

json default_settings();

}  // namespace hnxlab
