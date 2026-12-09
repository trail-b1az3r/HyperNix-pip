#pragma once
// The Anthropic Messages API (POST /v1/messages) on top of an engine that speaks OpenAI's chat
// completions: the request is translated to a chat completion, and the answer (streamed or not)
// back into messages, content blocks and stream events. Any engine works, as nothing of it has
// to know the Anthropic format.

#include "util.hpp"

#include <map>
#include <string>

namespace hnxlab {

// A Messages request as a chat-completions request (stream is always on: the gateway reads the
// engine's stream and gives the client either the events or one message at the end).
json anthropic_to_openai(const json &req);

// The finish reason of a chat completion as a Messages stop reason.
std::string anthropic_stop_reason(const std::string &finish);

// An Anthropic error body: {"type": "error", "error": {"type", "message"}}, the type from the status.
json anthropic_error(int status, const std::string &message);

// Turns chat-completion stream chunks into Messages stream events, and keeps the whole message
// for a client that did not ask to stream.
class AnthropicStream {
public:
    AnthropicStream(std::string id, std::string model, int64_t input_tokens_hint = 0);

    // One chunk of the engine's stream; returns the events it makes, as SSE text.
    std::string feed(const json &chunk);
    // The end of the stream: closes open blocks and sends message_delta and message_stop.
    std::string finish();
    // The whole message, as a non-streaming answer.
    json message() const;

    int64_t input_tokens() const { return input_tokens_; }
    int64_t output_tokens() const { return output_tokens_; }

private:
    std::string id_, model_;
    int64_t input_tokens_ = 0, output_tokens_ = 0;
    bool started_ = false, finished_ = false;
    std::string finish_reason_;
    json blocks_ = json::array();       // the content blocks so far
    int open_ = -1;                     // the index of the block being written, -1 none
    std::string open_kind_;             // "text", "thinking" or "tool_use"
    std::map<int, int> tool_block_;     // the engine's tool call index -> block index
    std::map<int, std::string> tool_args_;

    std::string start_if_needed();
    std::string open_block(const std::string &kind, json block);
    std::string close_block();
};

// SSE text for one event.
std::string sse_event(const std::string &type, const json &data);

}  // namespace hnxlab
