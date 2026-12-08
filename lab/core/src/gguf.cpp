#include "gguf.hpp"

#include <fstream>

namespace hnxlab {

namespace {

enum : uint32_t {
    T_U8 = 0, T_I8 = 1, T_U16 = 2, T_I16 = 3, T_U32 = 4, T_I32 = 5, T_F32 = 6, T_BOOL = 7,
    T_STRING = 8, T_ARRAY = 9, T_U64 = 10, T_I64 = 11, T_F64 = 12
};

class Reader {
public:
    explicit Reader(const fs::path &p) : in_(p, std::ios::binary) {
        if (!in_) throw LabError("cannot open " + p.string());
    }
    template <typename T> T get() {
        T v{};
        in_.read(reinterpret_cast<char *>(&v), sizeof v);
        if (!in_) throw LabError("truncated GGUF header");
        return v;
    }
    std::string str() {
        uint64_t n = get<uint64_t>();
        if (n > (1u << 26)) throw LabError("implausible string in GGUF header");
        std::string s(n, '\0');
        in_.read(s.data(), static_cast<std::streamsize>(n));
        if (!in_) throw LabError("truncated GGUF header");
        return s;
    }
    void skip(uint64_t n) { in_.seekg(static_cast<std::streamoff>(n), std::ios::cur); }

    json scalar(uint32_t type) {
        switch (type) {
            case T_U8: return get<uint8_t>();
            case T_I8: return get<int8_t>();
            case T_U16: return get<uint16_t>();
            case T_I16: return get<int16_t>();
            case T_U32: return get<uint32_t>();
            case T_I32: return get<int32_t>();
            case T_F32: return get<float>();
            case T_BOOL: return get<uint8_t>() != 0;
            case T_STRING: return str();
            case T_U64: return get<uint64_t>();
            case T_I64: return get<int64_t>();
            case T_F64: return get<double>();
            default: throw LabError("unknown GGUF value type " + std::to_string(type));
        }
    }
    static uint64_t size_of(uint32_t type) {
        switch (type) {
            case T_U8: case T_I8: case T_BOOL: return 1;
            case T_U16: case T_I16: return 2;
            case T_U32: case T_I32: case T_F32: return 4;
            case T_U64: case T_I64: case T_F64: return 8;
            default: return 0;
        }
    }
    json value(uint32_t type) {
        if (type != T_ARRAY) return scalar(type);
        uint32_t item = get<uint32_t>();
        uint64_t n = get<uint64_t>();
        // Arrays (the vocabulary, merges) are counted, not kept; small numeric ones are kept.
        if (item != T_STRING && item != T_ARRAY && n <= 64) {
            json arr = json::array();
            for (uint64_t i = 0; i < n; ++i) arr.push_back(scalar(item));
            return arr;
        }
        if (item == T_STRING) {
            for (uint64_t i = 0; i < n; ++i) skip(get<uint64_t>());
        } else if (item == T_ARRAY) {
            for (uint64_t i = 0; i < n; ++i) value(T_ARRAY);
        } else {
            skip(size_of(item) * n);
        }
        return json{{"array", n}};
    }

private:
    std::ifstream in_;
};

uint64_t as_u64(const json &j) {
    if (j.is_number_unsigned()) return j.get<uint64_t>();
    if (j.is_number_integer()) return static_cast<uint64_t>(std::max<int64_t>(0, j.get<int64_t>()));
    if (j.is_array() && !j.empty()) return as_u64(j.front());   // per-layer head counts: the first
    return 0;
}

}  // namespace

GgufInfo read_gguf(const fs::path &path) {
    Reader r(path);
    char magic[4];
    for (char &c : magic) c = static_cast<char>(r.get<uint8_t>());
    if (std::string(magic, 4) != "GGUF") throw LabError(path.filename().string() + " is not a GGUF file");
    GgufInfo info;
    info.version = r.get<uint32_t>();
    if (info.version < 2) throw LabError("GGUF version " + std::to_string(info.version) + " is too old");
    info.tensor_count = r.get<uint64_t>();
    uint64_t kv_count = r.get<uint64_t>();
    info.metadata = json::object();
    for (uint64_t i = 0; i < kv_count; ++i) {
        std::string key = r.str();
        uint32_t type = r.get<uint32_t>();
        info.metadata[key] = r.value(type);
    }
    const json &m = info.metadata;
    info.architecture = m.value("general.architecture", "");
    info.name = m.value("general.name", "");
    info.file_type = static_cast<uint32_t>(as_u64(m.value("general.file_type", json(0))));
    info.chat_template = m.value("tokenizer.chat_template", "");
    const std::string a = info.architecture + ".";
    auto num = [&](const std::string &k) { return m.contains(a + k) ? as_u64(m[a + k]) : 0; };
    info.context_length = num("context_length");
    info.block_count = num("block_count");
    info.embedding_length = num("embedding_length");
    info.head_count = num("attention.head_count");
    info.head_count_kv = num("attention.head_count_kv");
    info.key_length = num("attention.key_length");
    info.value_length = num("attention.value_length");
    if (m.contains("tokenizer.ggml.tokens") && m["tokenizer.ggml.tokens"].is_object())
        info.vocab_size = m["tokenizer.ggml.tokens"].value("array", 0ull);
    info.has_vision = info.architecture == "clip" || m.contains("clip.has_vision_encoder");
    for (uint64_t t = 0; t < info.tensor_count; ++t) {
        r.str();
        uint32_t dims = r.get<uint32_t>();
        uint64_t elements = 1;
        for (uint32_t d = 0; d < dims; ++d) elements *= r.get<uint64_t>();
        r.get<uint32_t>();   // type
        r.get<uint64_t>();   // offset
        info.parameters += elements;
    }
    return info;
}

json GgufInfo::to_json() const {
    json small = json::object();
    for (auto it = metadata.begin(); it != metadata.end(); ++it) {
        if (it.key() == "tokenizer.chat_template") continue;
        small[it.key()] = it.value();
    }
    return {{"architecture", architecture}, {"name", name}, {"version", version},
            {"tensors", tensor_count}, {"parameters", parameters}, {"context_length", context_length},
            {"layers", block_count}, {"embedding_length", embedding_length}, {"heads", head_count},
            {"kv_heads", head_count_kv}, {"vocab_size", vocab_size}, {"file_type", file_type},
            {"has_chat_template", !chat_template.empty()}, {"vision", has_vision}, {"metadata", small}};
}

MemoryEstimate estimate_memory(const GgufInfo &info, uint64_t file_bytes, uint64_t context) {
    MemoryEstimate e;
    e.weights = file_bytes;
    uint64_t heads = info.head_count ? info.head_count : 1;
    uint64_t kv = info.head_count_kv ? info.head_count_kv : heads;
    uint64_t kdim = info.key_length ? info.key_length : (info.embedding_length / heads);
    uint64_t vdim = info.value_length ? info.value_length : kdim;
    e.kv_cache = info.block_count * context * kv * (kdim + vdim) * 2;   // f16 keys and values
    return e;
}

}  // namespace hnxlab
