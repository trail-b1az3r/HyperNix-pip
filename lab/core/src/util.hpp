#pragma once
// Small shared helpers: JSON, paths, time, strings, ids, hashing.

#include <nlohmann/json.hpp>

#include <cstdint>
#include <filesystem>
#include <functional>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace hnxlab {

using json = nlohmann::json;
namespace fs = std::filesystem;

// An error whose message is shown to the user as it is.
struct LabError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

int64_t now_ms();
std::string iso_time(int64_t ms);
std::string new_id(const std::string &prefix);          // "dl_5f2c9a..."
std::string random_token(size_t bytes);                  // url-safe, for API keys
std::string sha256_hex(const std::string &data);

std::string trim(const std::string &s);
std::string lower(std::string s);
bool starts_with(const std::string &s, const std::string &p);
bool ends_with(const std::string &s, const std::string &p);
std::vector<std::string> split(const std::string &s, char sep);
std::string human_bytes(uint64_t n);

std::string read_file(const fs::path &p);
void write_file_atomic(const fs::path &p, const std::string &data);
json read_json(const fs::path &p, const json &fallback);
void write_json(const fs::path &p, const json &j);

fs::path default_data_dir();
fs::path home_dir();
std::optional<fs::path> which(const std::string &program);

// Quantization label in a GGUF file name ("Q4_K_M", "IQ3_XXS", "F16", ...), or "".
std::string quant_from_name(const std::string &filename);
// "model-00001-of-00003.gguf" -> {"model", 1, 3}; no shard -> {stem, 0, 0}.
struct ShardName { std::string base; int index = 0; int count = 0; };
ShardName shard_of(const std::string &filename);

}  // namespace hnxlab
