#include "hardware.hpp"

#include "process.hpp"

#include <sys/utsname.h>
#include <thread>
#include <unistd.h>

#include <fstream>
#include <set>
#include <sstream>

namespace hnxlab {

static uint64_t meminfo_kb(const std::string &text, const std::string &key) {
    auto pos = text.find(key + ":");
    if (pos == std::string::npos) return 0;
    std::istringstream is(text.substr(pos + key.size() + 1));
    uint64_t kb = 0;
    is >> kb;
    return kb * 1024;
}

Hardware probe_hardware() {
    Hardware hw;
    hw.threads = static_cast<int>(std::thread::hardware_concurrency());
    std::error_code ec;
    if (fs::exists("/proc/cpuinfo", ec)) {
        std::string cpu = read_file("/proc/cpuinfo");
        std::set<std::string> cores;
        std::istringstream is(cpu);
        std::string line, physical;
        for (; std::getline(is, line);) {
            auto colon = line.find(':');
            if (colon == std::string::npos) continue;
            std::string key = trim(line.substr(0, colon)), value = trim(line.substr(colon + 1));
            if (key == "model name" && hw.cpu.empty()) hw.cpu = value;
            if (key == "physical id") physical = value;
            if (key == "core id") cores.insert(physical + ":" + value);
            if ((key == "flags" || key == "Features") && hw.cpu_features.empty()) {
                for (const char *f : {"avx", "avx2", "avx512f", "avx512_vnni", "fma", "f16c", "neon", "asimd", "sve"})
                    if ((" " + value + " ").find(std::string(" ") + f + " ") != std::string::npos)
                        hw.cpu_features.push_back(f);
            }
        }
        hw.cores = cores.empty() ? hw.threads : static_cast<int>(cores.size());
    }
    if (fs::exists("/proc/meminfo", ec)) {
        std::string mem = read_file("/proc/meminfo");
        hw.ram_total = meminfo_kb(mem, "MemTotal");
        hw.ram_available = meminfo_kb(mem, "MemAvailable");
    } else {
        long pages = ::sysconf(_SC_PHYS_PAGES), size = ::sysconf(_SC_PAGE_SIZE);
        if (pages > 0 && size > 0) hw.ram_total = hw.ram_available = static_cast<uint64_t>(pages) * size;
    }
    if (which("nvidia-smi")) {
        auto [rc, out] = run_capture({"nvidia-smi", "--query-gpu=name,memory.total,memory.free",
                                      "--format=csv,noheader,nounits"}, {}, 5000);
        if (rc == 0) {
            std::istringstream is(out);
            std::string line;
            while (std::getline(is, line)) {
                auto parts = split(line, ',');
                if (parts.size() < 3) continue;
                Gpu g{trim(parts[0]), "nvidia", 0, 0};
                try {
                    g.vram_total = std::stoull(trim(parts[1])) * 1024 * 1024;
                    g.vram_free = std::stoull(trim(parts[2])) * 1024 * 1024;
                } catch (...) {
                }
                hw.gpus.push_back(g);
            }
        }
    }
    if (hw.gpus.empty() && fs::exists("/sys/class/drm", ec)) {
        for (const auto &card : fs::directory_iterator("/sys/class/drm", ec)) {
            fs::path total = card.path() / "device" / "mem_info_vram_total";
            if (!fs::exists(total, ec)) continue;
            Gpu g{card.path().filename().string(), "amd", 0, 0};
            try {
                g.vram_total = std::stoull(trim(read_file(total)));
                fs::path used = card.path() / "device" / "mem_info_vram_used";
                uint64_t u = fs::exists(used, ec) ? std::stoull(trim(read_file(used))) : 0;
                g.vram_free = g.vram_total > u ? g.vram_total - u : 0;
            } catch (...) {
            }
            hw.gpus.push_back(g);
        }
    }
    utsname u{};
    if (::uname(&u) == 0) hw.os = std::string(u.sysname) + " " + u.release + " " + u.machine;
    return hw;
}

uint64_t Hardware::vram_free() const {
    uint64_t total = 0;
    for (const auto &g : gpus) total += g.vram_free;
    return total;
}

json Hardware::to_json() const {
    json gj = json::array();
    for (const auto &g : gpus)
        gj.push_back({{"name", g.name}, {"vendor", g.vendor}, {"vram_total", g.vram_total}, {"vram_free", g.vram_free}});
    return {{"cpu", cpu}, {"cores", cores}, {"threads", threads}, {"cpu_features", cpu_features},
            {"ram_total", ram_total}, {"ram_available", ram_available}, {"gpus", gj}, {"os", os}};
}

std::string fit_for(const Hardware &hw, uint64_t bytes) {
    uint64_t vram = hw.vram_free();
    if (vram && bytes <= vram * 9 / 10) return "gpu";
    if (vram && bytes <= vram + hw.ram_available * 8 / 10) return "partial";
    if (bytes <= hw.ram_available * 8 / 10) return "cpu";
    return "too-large";
}

}  // namespace hnxlab
