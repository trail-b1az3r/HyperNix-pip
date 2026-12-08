#pragma once
// Chats: conversations and messages, assistants, streaming replies with retrieval.

#include "context.hpp"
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
    Chat(Context &ctx, Runtimes &runtimes, Rag &rag) : ctx_(ctx), runtimes_(runtimes), rag_(rag) {}
    ~Chat();

    json conversations(const std::string &search = "") const;
    json create(const json &args);                    // {title?, assistant_id?, model?, system_prompt?, params?}
    json update(const json &args);                    // {id, title?, folder?, pinned?, model?, system_prompt?, params?}
    void remove(int64_t id);
    json messages(int64_t conversation) const;
    // Adds the user's message and streams the reply ("chat.token", then "chat.done").
    json send(const json &args);
    json duplicate(int64_t id);
    json truncate(int64_t message);                  // that message and every later one; {conversation, removed}                      // a copy with every message, unpinned
    void export_preset(int64_t id, const fs::path &path) const;
    json import_preset(const fs::path &path);                      // {conversation, text, attachments?: [paths]}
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
    mutable std::mutex mu_;
    std::map<int64_t, std::shared_ptr<std::atomic<bool>>> running_;
    std::vector<std::thread> jobs_;
    void generate(int64_t conversation, int64_t message);
    std::string runtime_for(const std::string &model);
};

}  // namespace hnxlab
