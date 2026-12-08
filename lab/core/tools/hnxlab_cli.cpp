// hnxlab-cli: HyperNix Lab from a terminal or a script.
//
//   hnxlab-cli [--data DIR] METHOD [JSON]      one call, the result printed as JSON
//   hnxlab-cli [--data DIR] methods            what METHOD can be
//   hnxlab-cli [--data DIR] serve [--port N] [--host H] [--key-required] [--load MODEL]...
//                                              the API server without the window, until Ctrl-C
//
// Long jobs (engines.add, downloads.start) run while the process lives: add --wait to
// keep it alive until they finish, printing their events.

#include "lab.hpp"

#include <csignal>
#include <iostream>
#include <unistd.h>

using namespace hnxlab;

static volatile std::sig_atomic_t stop_now = 0;

int main(int argc, char **argv) {
    std::vector<std::string> args(argv + 1, argv + argc);
    fs::path data;
    bool wait = false;
    for (size_t i = 0; i < args.size();) {
        if (args[i] == "--data" && i + 1 < args.size()) { data = args[i + 1]; args.erase(args.begin() + i, args.begin() + i + 2); }
        else if (args[i] == "--wait") { wait = true; args.erase(args.begin() + i); }
        else ++i;
    }
    if (args.empty() || args[0] == "-h" || args[0] == "--help") {
        std::cerr << "usage: hnxlab-cli [--data DIR] [--wait] METHOD [JSON] | methods | serve [--port N] [--host H] "
                     "[--key-required] [--load MODEL]...\n";
        return args.empty() ? 2 : 0;
    }
    try {
        Lab lab(data);
        std::signal(SIGINT, [](int) { stop_now = 1; });
        std::signal(SIGTERM, [](int) { stop_now = 1; });
        if (args[0] == "methods") {
            for (const auto &m : lab.methods()) std::cout << m << "\n";
            return 0;
        }
        if (args[0] == "serve") {
            json gw = json::object();
            std::vector<std::string> loads;
            for (size_t i = 1; i < args.size(); ++i) {
                if (args[i] == "--port" && i + 1 < args.size()) gw["port"] = std::stoi(args[++i]);
                else if (args[i] == "--host" && i + 1 < args.size()) gw["host"] = args[++i];
                else if (args[i] == "--key-required") gw["require_key"] = true;
                else if (args[i] == "--load" && i + 1 < args.size()) loads.push_back(args[++i]);
            }
            lab.set_event_sink([](const std::string &kind, const json &p) {
                if (kind == "gateway.request" || kind == "runtime.state")
                    std::cerr << kind << " " << p.dump() << "\n";
            });
            for (const auto &m : loads) lab.call("runtime.load", {{"model", m}});
            json st = lab.call("gateway.start", gw);
            std::cerr << "serving " << st.value("url", "") << " (Ctrl-C stops)\n";
            while (!stop_now) ::usleep(200000);
            return 0;
        }
        json in = args.size() > 1 ? json::parse(args[1]) : json::object();
        if (wait) {
            lab.set_event_sink([](const std::string &kind, const json &p) {
                if (kind == "engine.log") std::cerr << p.value("line", "") << "\n";
                else std::cerr << kind << " " << p.dump() << "\n";
            });
        }
        json out = lab.call(args[0], in);
        std::cout << out.dump(2) << "\n";
        if (wait) {
            // Until the engine or download this call started is settled.
            std::string id = out.is_object() ? out.value("id", "") : "";
            while (!stop_now && !id.empty()) {
                json list = lab.call(starts_with(id, "eng_") ? "engines.list" : "downloads.list", {});
                bool done = true;
                for (const auto &x : list)
                    if (x["id"] == id) {
                        std::string st = x.value("state", "");
                        done = st == "ready" || st == "failed" || st == "done" || st == "cancelled";
                    }
                if (done) break;
                ::usleep(500000);
            }
        }
        return 0;
    } catch (const std::exception &e) {
        std::cerr << "hnxlab-cli: " << e.what() << "\n";
        return 1;
    }
}
