#pragma once
// MCP (Model Context Protocol) servers as tools for the model.
//
// The servers are listed in <data>/mcp.json in the notation most MCP hosts use:
//
//   {"mcpServers": {
//      "files": {"command": "npx", "args": ["-y", "@modelcontextprotocol/server-filesystem", "/tmp"],
//                "env": {"KEY": "value"}},
//      "remote": {"url": "https://example.com/mcp", "headers": {"Authorization": "Bearer ..."}}}}
//
// A "command" server is started as a child process and spoken to in JSON-RPC, one message per
// line on its stdin and stdout (its stderr is kept as a log); a "url" server takes JSON-RPC as
// HTTP POSTs (MCP's streamable HTTP transport, answered as JSON or as an event stream).
// "disabled": true keeps a server listed but not started; "trusted": true lets the model use
// its tools without asking each time (see Chat).
//
// MCP servers run code on this machine with your permissions. The Lab starts only what the
// file lists, and asks before each tool call unless the server is trusted.

#include "context.hpp"

#include <atomic>
#include <condition_variable>
#include <deque>
#include <map>
#include <memory>
#include <mutex>
#include <thread>

namespace hnxlab {

// One MCP server connection.
class McpClient {
public:
    virtual ~McpClient() = default;
    // A JSON-RPC request; returns "result" or throws LabError with the server's error.
    virtual json request(const std::string &method, const json &params, int timeout_ms) = 0;
    virtual void notify(const std::string &method, const json &params) = 0;
    virtual bool alive() = 0;
    virtual std::vector<std::string> log() const = 0;
};

// A server spoken to over a child process's stdin and stdout.
class McpStdio : public McpClient {
public:
    McpStdio(const std::vector<std::string> &argv, const std::map<std::string, std::string> &env, const fs::path &cwd);
    ~McpStdio() override;
    json request(const std::string &method, const json &params, int timeout_ms) override;
    void notify(const std::string &method, const json &params) override;
    bool alive() override;
    std::vector<std::string> log() const override;

private:
    int pid_ = -1, in_ = -1, out_ = -1, err_ = -1;
    std::thread out_reader_, err_reader_;
    mutable std::mutex mu_;
    std::condition_variable cv_;
    std::map<int64_t, json> replies_;
    std::deque<std::string> log_;
    int64_t next_id_ = 1;
    std::atomic<bool> closed_{false};
    void write_line(const std::string &s);
};

// A server spoken to over HTTP (streamable HTTP transport).
class McpHttp : public McpClient {
public:
    McpHttp(std::string url, std::map<std::string, std::string> headers);
    json request(const std::string &method, const json &params, int timeout_ms) override;
    void notify(const std::string &method, const json &params) override;
    bool alive() override { return true; }
    std::vector<std::string> log() const override;

private:
    std::string url_;
    std::map<std::string, std::string> headers_;
    std::string session_;
    mutable std::mutex mu_;
    int64_t next_id_ = 1;
    std::deque<std::string> log_;
    json post(const json &message, int64_t id, int timeout_ms);
};

// The function name a tool goes by in a chat request: "<server>__<tool>", [A-Za-z0-9_-], at most 64.
std::string mcp_function_name(const std::string &server, const std::string &tool);

class Mcp {
public:
    explicit Mcp(Context &ctx) : ctx_(ctx) {}
    ~Mcp();

    json config() const;                        // the file's contents ({"mcpServers": {...}})
    json set_config(const json &config);        // validates, saves, restarts; returns status()
    json status();                              // [{name, kind, state, error, tools, trusted, disabled}]
    void reload();                              // (re)starts every enabled server, in the background
    void wait_ready(int timeout_ms);            // until no server is still starting
    // Every tool of every running server, as OpenAI function tools; empty when there are none.
    json openai_tools();
    // The server and tool behind a function name, or {"", ""}.
    std::pair<std::string, std::string> resolve(const std::string &function) const;
    bool trusted(const std::string &server) const;
    // Runs a tool; returns {text, is_error}.
    json call(const std::string &server, const std::string &tool, const json &arguments, int timeout_ms = 120000);
    json server_log(const std::string &server) const;

private:
    struct Server {
        std::string name;
        json spec;
        std::shared_ptr<McpClient> client;   // shared: a tool call keeps it alive through a reload
        json tools = json::array();
        std::string state = "stopped", error;
    };
    Context &ctx_;
    mutable std::mutex mu_;
    std::map<std::string, std::shared_ptr<Server>> servers_;
    std::thread starter_;
    std::atomic<bool> stop_{false};
    fs::path file() const { return ctx_.data_dir / "mcp.json"; }
    void start(const std::shared_ptr<Server> &s);
};

}  // namespace hnxlab
