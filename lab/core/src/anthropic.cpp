#include "anthropic.hpp"

#include <stdexcept>

namespace hnxlab {

namespace {

// The text of a block list (or a string): text blocks joined, other blocks left out.
std::string text_of(const json &content) {
    if (content.is_string()) return content.get<std::string>();
    std::string out;
    if (!content.is_array()) return out;
    for (const auto &b : content) {
        if (!b.is_object() || b.value("type", "") != "text") continue;
        if (!out.empty()) out += "\n";
        out += b.value("text", "");
    }
    return out;
}

// An image block as an OpenAI image part, or null for a source it does not know.
json image_part(const json &b) {
    const json src = b.value("source", json::object());
    std::string kind = src.value("type", "");
    std::string url;
    if (kind == "base64") url = "data:" + src.value("media_type", "image/png") + ";base64," + src.value("data", "");
    else if (kind == "url") url = src.value("url", "");
    if (url.empty()) return nullptr;
    return {{"type", "image_url"}, {"image_url", {{"url", url}}}};
}

}  // namespace

json anthropic_to_openai(const json &req) {
    if (!req.is_object()) throw std::invalid_argument("the body is not a JSON object");
    if (!req.contains("messages") || !req["messages"].is_array())
        throw std::invalid_argument("messages: an array of {role, content} is required");
    json out = {{"model", req.value("model", "")}, {"stream", true}, {"stream_options", {{"include_usage", true}}}};
    for (const char *k : {"max_tokens", "temperature", "top_p", "top_k"})
        if (req.contains(k) && req[k].is_number()) out[k] = req[k];
    if (req.contains("stop_sequences") && req["stop_sequences"].is_array() && !req["stop_sequences"].empty())
        out["stop"] = req["stop_sequences"];

    json messages = json::array();
    if (req.contains("system")) {
        std::string system = text_of(req["system"]);
        if (!system.empty()) messages.push_back({{"role", "system"}, {"content", system}});
    }
    for (const auto &m : req["messages"]) {
        if (!m.is_object()) throw std::invalid_argument("each message is an object with role and content");
        std::string role = m.value("role", "");
        if (role != "user" && role != "assistant") throw std::invalid_argument("a message's role is user or assistant, not \"" + role + "\"");
        const json content = m.value("content", json(""));
        if (content.is_string()) {
            messages.push_back({{"role", role}, {"content", content}});
            continue;
        }
        if (!content.is_array()) throw std::invalid_argument("a message's content is a string or a list of blocks");
        if (role == "assistant") {
            std::string text;
            json calls = json::array();
            for (const auto &b : content) {
                std::string type = b.value("type", "");
                if (type == "text") text += b.value("text", "");
                else if (type == "tool_use")
                    calls.push_back({{"id", b.value("id", "")}, {"type", "function"},
                                     {"function", {{"name", b.value("name", "")},
                                                   {"arguments", b.value("input", json::object()).dump()}}}});
                // thinking and redacted_thinking blocks are the model's own; the engine does not take them back.
            }
            json msg = {{"role", "assistant"}, {"content", text}};
            if (!calls.empty()) msg["tool_calls"] = calls;
            messages.push_back(msg);
            continue;
        }
        // A user turn: tool results first (each its own "tool" message, right after the
        // assistant's calls), then what the user wrote.
        json parts = json::array();
        bool images = false;
        for (const auto &b : content) {
            std::string type = b.value("type", "");
            if (type == "tool_result") {
                std::string result = text_of(b.value("content", json("")));
                if (b.value("is_error", false)) result = "Error: " + result;
                messages.push_back({{"role", "tool"}, {"tool_call_id", b.value("tool_use_id", "")}, {"content", result}});
            } else if (type == "text") {
                parts.push_back({{"type", "text"}, {"text", b.value("text", "")}});
            } else if (type == "image") {
                json p = image_part(b);
                if (!p.is_null()) { parts.push_back(p); images = true; }
            } else if (type == "document") {
                const json src = b.value("source", json::object());
                if (src.value("type", "") == "text") parts.push_back({{"type", "text"}, {"text", src.value("data", "")}});
            }
        }
        if (parts.empty()) continue;
        if (images) {
            messages.push_back({{"role", "user"}, {"content", parts}});
        } else {
            std::string text;
            for (const auto &p : parts) text += (text.empty() ? "" : "\n") + p.value("text", "");
            messages.push_back({{"role", "user"}, {"content", text}});
        }
    }
    out["messages"] = messages;

    if (req.contains("tools") && req["tools"].is_array() && !req["tools"].empty()) {
        json tools = json::array();
        for (const auto &t : req["tools"]) {
            if (!t.contains("input_schema")) continue;     // server tools (web search, ...) are not ours to run
            tools.push_back({{"type", "function"},
                             {"function", {{"name", t.value("name", "")}, {"description", t.value("description", "")},
                                           {"parameters", t["input_schema"]}}}});
        }
        if (!tools.empty()) out["tools"] = tools;
    }
    if (req.contains("tool_choice") && req["tool_choice"].is_object() && out.contains("tools")) {
        const json &tc = req["tool_choice"];
        std::string type = tc.value("type", "auto");
        if (type == "any") out["tool_choice"] = "required";
        else if (type == "none") out["tool_choice"] = "none";
        else if (type == "tool") out["tool_choice"] = {{"type", "function"}, {"function", {{"name", tc.value("name", "")}}}};
        else out["tool_choice"] = "auto";
        if (tc.value("disable_parallel_tool_use", false)) out["parallel_tool_calls"] = false;
    }
    return out;
}

std::string anthropic_stop_reason(const std::string &finish) {
    if (finish == "length") return "max_tokens";
    if (finish == "tool_calls" || finish == "function_call") return "tool_use";
    return "end_turn";
}

json anthropic_error(int status, const std::string &message) {
    std::string type = "api_error";
    switch (status) {
        case 400: type = "invalid_request_error"; break;
        case 401: type = "authentication_error"; break;
        case 403: type = "permission_error"; break;
        case 404: type = "not_found_error"; break;
        case 413: type = "request_too_large"; break;
        case 429: type = "rate_limit_error"; break;
        case 503: case 529: type = "overloaded_error"; break;
        default: break;
    }
    return {{"type", "error"}, {"error", {{"type", type}, {"message", message}}}};
}

std::string sse_event(const std::string &type, const json &data) {
    return "event: " + type + "\ndata: " + data.dump() + "\n\n";
}

AnthropicStream::AnthropicStream(std::string id, std::string model, int64_t input_tokens_hint)
    : id_(std::move(id)), model_(std::move(model)), input_tokens_(input_tokens_hint) {}

std::string AnthropicStream::start_if_needed() {
    if (started_) return "";
    started_ = true;
    json msg = {{"id", id_}, {"type", "message"}, {"role", "assistant"}, {"model", model_},
                {"content", json::array()}, {"stop_reason", nullptr}, {"stop_sequence", nullptr},
                {"usage", {{"input_tokens", input_tokens_}, {"output_tokens", 0}}}};
    return sse_event("message_start", {{"type", "message_start"}, {"message", msg}});
}

std::string AnthropicStream::open_block(const std::string &kind, json block) {
    std::string out = close_block();
    blocks_.push_back(block);
    open_ = static_cast<int>(blocks_.size()) - 1;
    open_kind_ = kind;
    if (kind == "tool_use") block["input"] = json::object();   // the start event always has an empty input
    return out + sse_event("content_block_start", {{"type", "content_block_start"}, {"index", open_}, {"content_block", block}});
}

std::string AnthropicStream::close_block() {
    if (open_ < 0) return "";
    int i = open_;
    open_ = -1;
    open_kind_.clear();
    return sse_event("content_block_stop", {{"type", "content_block_stop"}, {"index", i}});
}

std::string AnthropicStream::feed(const json &chunk) {
    if (finished_ || !chunk.is_object()) return "";
    std::string out = start_if_needed();
    if (chunk.contains("usage") && chunk["usage"].is_object()) {
        input_tokens_ = chunk["usage"].value("prompt_tokens", input_tokens_);
        output_tokens_ = chunk["usage"].value("completion_tokens", output_tokens_);
    }
    if (!chunk.contains("choices") || !chunk["choices"].is_array() || chunk["choices"].empty()) return out;
    const json &choice = chunk["choices"][0];
    if (choice.contains("finish_reason") && choice["finish_reason"].is_string())
        finish_reason_ = choice["finish_reason"].get<std::string>();
    const json delta = choice.value("delta", json::object());

    auto str = [&](const char *k) {
        return delta.contains(k) && delta[k].is_string() ? delta[k].get<std::string>() : std::string();
    };
    std::string reasoning = str("reasoning_content");
    if (!reasoning.empty()) {
        if (open_kind_ != "thinking") out += open_block("thinking", {{"type", "thinking"}, {"thinking", ""}, {"signature", ""}});
        blocks_[open_]["thinking"] = blocks_[open_]["thinking"].get<std::string>() + reasoning;
        out += sse_event("content_block_delta", {{"type", "content_block_delta"}, {"index", open_},
                                                 {"delta", {{"type", "thinking_delta"}, {"thinking", reasoning}}}});
    }
    std::string text = str("content");
    if (!text.empty()) {
        if (open_kind_ != "text") out += open_block("text", {{"type", "text"}, {"text", ""}});
        blocks_[open_]["text"] = blocks_[open_]["text"].get<std::string>() + text;
        out += sse_event("content_block_delta", {{"type", "content_block_delta"}, {"index", open_},
                                                 {"delta", {{"type", "text_delta"}, {"text", text}}}});
    }
    if (delta.contains("tool_calls") && delta["tool_calls"].is_array()) {
        for (const auto &tc : delta["tool_calls"]) {
            int idx = tc.value("index", 0);
            const json fn = tc.value("function", json::object());
            if (!tool_block_.count(idx)) {
                std::string id = tc.value("id", "");
                if (id.empty()) id = "toolu_" + id_.substr(id_.size() > 8 ? id_.size() - 8 : 0) + std::to_string(idx);
                out += open_block("tool_use", {{"type", "tool_use"}, {"id", id}, {"name", fn.value("name", "")},
                                               {"input", json::object()}});
                tool_block_[idx] = open_;
            }
            std::string args = fn.contains("arguments") && fn["arguments"].is_string() ? fn["arguments"].get<std::string>() : "";
            if (args.empty()) continue;
            tool_args_[idx] += args;
            if (tool_block_[idx] == open_)
                out += sse_event("content_block_delta", {{"type", "content_block_delta"}, {"index", open_},
                                                         {"delta", {{"type", "input_json_delta"}, {"partial_json", args}}}});
        }
    }
    return out;
}

std::string AnthropicStream::finish() {
    if (finished_) return "";
    std::string out = start_if_needed();
    out += close_block();
    finished_ = true;
    bool tools = false;
    for (const auto &[idx, block] : tool_block_) {
        tools = true;
        json input = json::object();
        try {
            const std::string &a = tool_args_[idx];
            if (!a.empty()) input = json::parse(a);
        } catch (...) {
        }
        blocks_[block]["input"] = input.is_object() ? input : json{{"value", input}};
    }
    if (tools && finish_reason_ != "length") finish_reason_ = "tool_calls";
    out += sse_event("message_delta", {{"type", "message_delta"},
                                       {"delta", {{"stop_reason", anthropic_stop_reason(finish_reason_)}, {"stop_sequence", nullptr}}},
                                       {"usage", {{"output_tokens", output_tokens_}}}});
    out += sse_event("message_stop", {{"type", "message_stop"}});
    return out;
}

json AnthropicStream::message() const {
    return {{"id", id_}, {"type", "message"}, {"role", "assistant"}, {"model", model_}, {"content", blocks_},
            {"stop_reason", anthropic_stop_reason(finish_reason_)}, {"stop_sequence", nullptr},
            {"usage", {{"input_tokens", input_tokens_}, {"output_tokens", output_tokens_}}}};
}

}  // namespace hnxlab
