#pragma once
// Child processes: llama-server instances and build steps, with their output as lines.

#include "util.hpp"

#include <atomic>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace hnxlab {

class Process {
public:
    using LineFn = std::function<void(const std::string &line)>;

    // Starts argv[0] (looked up on PATH if it has no slash) in *cwd* with extra *env*.
    // stdout and stderr arrive merged, a line at a time, on a reader thread.
    Process(const std::vector<std::string> &argv, const fs::path &cwd,
            const std::map<std::string, std::string> &env, LineFn on_line);
    ~Process();
    Process(const Process &) = delete;
    Process &operator=(const Process &) = delete;

    int pid() const { return pid_; }
    bool running();
    // Waits for the exit and returns its status (128 + signal for a signal).
    int wait();
    // SIGTERM, then SIGKILL after *grace_ms*.
    void stop(int grace_ms = 3000);

private:
    int pid_ = -1;
    int fd_ = -1;
    std::atomic<bool> exited_{false};
    int status_ = -1;
    std::mutex mu_;
    std::thread reader_;
    void reap(bool block);
};

// Runs a command to completion, returning (exit status, combined output).
std::pair<int, std::string> run_capture(const std::vector<std::string> &argv, const fs::path &cwd = {},
                                        int timeout_ms = 60000);

// A TCP port nobody listens on right now.
int free_port();

}  // namespace hnxlab
