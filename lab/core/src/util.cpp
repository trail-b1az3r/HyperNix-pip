#include "util.hpp"

#include <openssl/evp.h>
#include <openssl/rand.h>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstdlib>
#include <ctime>
#include <fstream>
#include <iomanip>
#include <regex>
#include <sstream>
#include <unistd.h>

namespace hnxlab {

int64_t now_ms() {
    using namespace std::chrono;
    return duration_cast<milliseconds>(system_clock::now().time_since_epoch()).count();
}

std::string iso_time(int64_t ms) {
    std::time_t t = static_cast<std::time_t>(ms / 1000);
    std::tm tm{};
    gmtime_r(&t, &tm);
    char buf[32];
    std::strftime(buf, sizeof buf, "%Y-%m-%dT%H:%M:%SZ", &tm);
    return buf;
}

static std::string hex(const unsigned char *data, size_t n) {
    static const char *digits = "0123456789abcdef";
    std::string out;
    out.reserve(n * 2);
    for (size_t i = 0; i < n; ++i) {
        out.push_back(digits[data[i] >> 4]);
        out.push_back(digits[data[i] & 15]);
    }
    return out;
}

std::string new_id(const std::string &prefix) {
    unsigned char buf[8];
    RAND_bytes(buf, sizeof buf);
    return prefix + "_" + hex(buf, sizeof buf);
}

std::string random_token(size_t bytes) {
    static const char *alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789";
    std::vector<unsigned char> buf(bytes);
    RAND_bytes(buf.data(), static_cast<int>(buf.size()));
    std::string out;
    for (unsigned char c : buf) out.push_back(alphabet[c % 62]);
    return out;
}

std::string sha256_hex(const std::string &data) {
    unsigned char md[EVP_MAX_MD_SIZE];
    unsigned int len = 0;
    EVP_Digest(data.data(), data.size(), md, &len, EVP_sha256(), nullptr);
    return hex(md, len);
}

std::string trim(const std::string &s) {
    size_t a = 0, b = s.size();
    while (a < b && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
    while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) --b;
    return s.substr(a, b - a);
}

std::string lower(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return std::tolower(c); });
    return s;
}

bool starts_with(const std::string &s, const std::string &p) { return s.rfind(p, 0) == 0; }
bool ends_with(const std::string &s, const std::string &p) {
    return s.size() >= p.size() && s.compare(s.size() - p.size(), p.size(), p) == 0;
}

std::vector<std::string> split(const std::string &s, char sep) {
    std::vector<std::string> out;
    std::string cur;
    for (char c : s) {
        if (c == sep) { out.push_back(cur); cur.clear(); }
        else cur.push_back(c);
    }
    out.push_back(cur);
    return out;
}

std::string human_bytes(uint64_t n) {
    const char *units[] = {"B", "KB", "MB", "GB", "TB"};
    double v = static_cast<double>(n);
    int u = 0;
    while (v >= 1024.0 && u < 4) { v /= 1024.0; ++u; }
    std::ostringstream os;
    os << std::fixed << std::setprecision(u == 0 ? 0 : (v < 10 ? 2 : 1)) << v << " " << units[u];
    return os.str();
}

std::string read_file(const fs::path &p) {
    std::ifstream in(p, std::ios::binary);
    if (!in) throw LabError("cannot read " + p.string());
    std::ostringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

void write_file_atomic(const fs::path &p, const std::string &data) {
    fs::create_directories(p.parent_path());
    fs::path tmp = p;
    tmp += ".tmp";
    {
        std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
        if (!out) throw LabError("cannot write " + p.string());
        out << data;
    }
    fs::rename(tmp, p);
}

json read_json(const fs::path &p, const json &fallback) {
    std::error_code ec;
    if (!fs::exists(p, ec)) return fallback;
    try {
        return json::parse(read_file(p));
    } catch (...) {
        return fallback;
    }
}

void write_json(const fs::path &p, const json &j) { write_file_atomic(p, j.dump(2)); }

fs::path home_dir() {
    const char *h = std::getenv("HOME");
    return h ? fs::path(h) : fs::current_path();
}

fs::path default_data_dir() {
    if (const char *d = std::getenv("HNXLAB_DATA_DIR")) return d;
    if (const char *x = std::getenv("XDG_DATA_HOME")) return fs::path(x) / "hypernix-lab";
#ifdef __APPLE__
    return home_dir() / "Library" / "Application Support" / "HyperNix Lab";
#else
    return home_dir() / ".local" / "share" / "hypernix-lab";
#endif
}

std::optional<fs::path> which(const std::string &program) {
    const char *path = std::getenv("PATH");
    if (!path) return std::nullopt;
    for (const auto &dir : split(path, ':')) {
        if (dir.empty()) continue;
        fs::path candidate = fs::path(dir) / program;
        if (::access(candidate.c_str(), X_OK) == 0) return candidate;
    }
    return std::nullopt;
}

std::string quant_from_name(const std::string &filename) {
    static const std::regex re(
        R"((?:^|[-_.])((?:IQ[1-4]_(?:XXS|XS|S|M|NL)|IQ4_XS|Q[2-8]_K(?:_[SMLX]{1,2})?|Q[4-8]_[01]|Q8_0|TQ[12]_0|MXFP4|BF16|F16|F32|FP16|FP8|Q[1-8]_K))(?:[-_.]|$))",
        std::regex::icase);
    std::smatch m;
    std::string name = filename;
    if (ends_with(lower(name), ".gguf")) name = name.substr(0, name.size() - 5);
    std::string best;
    auto begin = name.cbegin();
    while (std::regex_search(begin, name.cend(), m, re)) {
        best = m[1].str();
        begin = m[1].second;
    }
    std::transform(best.begin(), best.end(), best.begin(), [](unsigned char c) { return std::toupper(c); });
    return best;
}

ShardName shard_of(const std::string &filename) {
    static const std::regex re(R"(^(.*)-(\d{5})-of-(\d{5})\.gguf$)", std::regex::icase);
    std::smatch m;
    if (std::regex_match(filename, m, re)) return {m[1].str(), std::stoi(m[2].str()), std::stoi(m[3].str())};
    std::string base = filename;
    if (ends_with(lower(base), ".gguf")) base = base.substr(0, base.size() - 5);
    return {base, 0, 0};
}

}  // namespace hnxlab
