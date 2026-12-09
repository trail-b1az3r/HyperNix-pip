#pragma once
// Chats: conversations and messages, assistants, streaming replies with retrieval.

#include "context.hpp"
#include "mcp.hpp"
#include "rag.hpp"
#include "runtime.hpp"

#include <map>
#include <memory>
#include <mutex>
#include <thread>

namespace hnxlab {

// The OpenAI chat request for a conversation: system prompt (with retrieved excerpts), history, sampling.
json build_chat_request(const std::string &alias, const std::string &system, const json &history,
                        const json &params);
// The excerpts block appended to the system prompt, numbered [1], [2]...
std::string excerpts_block(const json &hits);

class Chat {
public:
    Chat(Context &ctx, Runtimes &runtimes, Rag &rag, Mcp &mcp) : ctx_(ctx), runtimes_(runtimes), rag_(rag), mcp_(mcp) {}
    ~Chat();

    json conversations(const std::string &search = "") const;
    json create(const json &args);                    // {title?, assistant_id?, model?, system_prompt?, params?}
    json update(const json &args);                    // {id, title?, folder?, pinned?, model?, system_prompt?, params?}
    void remove(int64_t id);
    json messages(int64_t conversation) const;
    // {conversation, text, attachments?: [paths]}: adds the user's message and streams the reply
    // ("chat.token", "chat.tool" for each tool call, then "chat.done").
    json send(const json &args);
    json duplicate(int64_t id);                       // a copy with every message, unpinned
    json truncate(int64_t message);                   // that message and every later one; {conversation, removed}
    // {call, allow}: answers a "chat.tool" event in state "asking" (a tool call waiting for approval).
    void decide_tool(const std::string &call, bool allow);
    void export_preset(int64_t id, const fs::path &path) const;
    json import_preset(const fs::path &path);
    json regenerate(int64_t conversation);
    json edit(const json &args);                      // {message, content}: drops what followed it
    void stop(int64_t conversation);
    std::string export_markdown(int64_t conversation) const;

    json assistants() const;
    json save_assistant(const json &args);
    void remove_assistant(int64_t id);

    json presets() const;
    json save_preset(const json &args);               // {name, body}
    void remove_preset(int64_t id);

private:
    Context &ctx_;
    Runtimes &runtimes_;
    Rag &rag_;
    Mcp &mcp_;
    mutable std::mutex mu_;
    std::condition_variable decided_;
    std::map<std::string, bool> decisions_;          // tool call id -> allowed
    // Waits for decide_tool on *call* (or the chat being stopped); false means declined.
    bool await_decision(const std::string &call, const std::atomic<bool> &cancel);
    std::map<int64_t, std::shared_ptr<std::atomic<bool>>> running_;
    std::vector<std::thread> jobs_;
    void generate(int64_t conversation, int64_t message);
    std::string runtime_for(const std::string &model);
};

}  // namespace hnxlab
