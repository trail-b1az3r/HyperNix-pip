#include "process.hpp"

#include <arpa/inet.h>
#include <cerrno>
#include <csignal>
#include <cstring>
#include <fcntl.h>
#include <netinet/in.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>

#include <chrono>

extern char **environ;

namespace hnxlab {

Process::Process(const std::vector<std::string> &argv, const fs::path &cwd,
                 const std::map<std::string, std::string> &env, LineFn on_line) {
    if (argv.empty()) throw LabError("no program to run");
    int pipefd[2];
    if (::pipe(pipefd) != 0) throw LabError(std::string("pipe: ") + std::strerror(errno));
    // Build everything the child needs before fork: only async-signal-safe calls after it.
    std::vector<std::string> envs;
    for (char **e = environ; e && *e; ++e) {
        std::string kv(*e);
        auto eq = kv.find('=');
        if (eq != std::string::npos && env.count(kv.substr(0, eq))) continue;
        envs.push_back(kv);
    }
    for (const auto &[k, v] : env) envs.push_back(k + "=" + v);
    std::vector<char *> cargv, cenv;
    for (const auto &a : argv) cargv.push_back(const_cast<char *>(a.c_str()));
    cargv.push_back(nullptr);
    for (const auto &e : envs) cenv.push_back(const_cast<char *>(e.c_str()));
    cenv.push_back(nullptr);
    std::string dir = cwd.empty() ? std::string() : cwd.string();

    pid_t pid = ::fork();
    if (pid < 0) throw LabError(std::string("fork: ") + std::strerror(errno));
    if (pid == 0) {
        ::setpgid(0, 0);
        ::dup2(pipefd[1], 1);
        ::dup2(pipefd[1], 2);
        ::close(pipefd[0]);
        ::close(pipefd[1]);
        int devnull = ::open("/dev/null", O_RDONLY);
        if (devnull >= 0) ::dup2(devnull, 0);
        if (!dir.empty() && ::chdir(dir.c_str()) != 0) _exit(126);
        if (std::strchr(cargv[0], '/')) ::execve(cargv[0], cargv.data(), cenv.data());
        else {
            environ = cenv.data();
            ::execvp(cargv[0], cargv.data());
        }
        _exit(127);
    }
    pid_ = pid;
    ::close(pipefd[1]);
    fd_ = pipefd[0];
    reader_ = std::thread([this, on_line = std::move(on_line)] {
        std::string buf;
        char chunk[4096];
        for (;;) {
            ssize_t n = ::read(fd_, chunk, sizeof chunk);
            if (n < 0 && errno == EINTR) continue;
            if (n <= 0) break;
            buf.append(chunk, static_cast<size_t>(n));
            size_t pos;
            while ((pos = buf.find_first_of("\r\n")) != std::string::npos) {
                std::string line = buf.substr(0, pos);
                buf.erase(0, pos + 1);
                if (!line.empty() && on_line) on_line(line);
            }
        }
        if (!buf.empty() && on_line) on_line(buf);
    });
}

Process::~Process() {
    stop(1500);
    if (reader_.joinable()) reader_.join();
    if (fd_ >= 0) ::close(fd_);
}

void Process::reap(bool block) {
    std::lock_guard<std::mutex> lock(mu_);
    if (exited_) return;
    int st = 0;
    pid_t r = ::waitpid(pid_, &st, block ? 0 : WNOHANG);
    if (r == pid_) {
        status_ = WIFEXITED(st) ? WEXITSTATUS(st) : 128 + WTERMSIG(st);
        exited_ = true;
    }
}

bool Process::running() {
    reap(false);
    return !exited_;
}

int Process::wait() {
    reap(true);
    if (reader_.joinable()) reader_.join();
    return status_;
}

void Process::stop(int grace_ms) {
    if (!running()) return;
    ::kill(-pid_, SIGTERM);
    ::kill(pid_, SIGTERM);
    auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(grace_ms);
    while (std::chrono::steady_clock::now() < deadline) {
        if (!running()) return;
        ::usleep(20000);
    }
    ::kill(-pid_, SIGKILL);
    ::kill(pid_, SIGKILL);
    reap(true);
}

std::pair<int, std::string> run_capture(const std::vector<std::string> &argv, const fs::path &cwd, int timeout_ms) {
    std::string out;
    std::mutex mu;
    Process p(argv, cwd, {}, [&](const std::string &line) {
        std::lock_guard<std::mutex> lock(mu);
        out += line;
        out += '\n';
    });
    auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
    while (p.running()) {
        if (std::chrono::steady_clock::now() > deadline) {
            p.stop(500);
            break;
        }
        ::usleep(10000);
    }
    int status = p.wait();
    std::lock_guard<std::mutex> lock(mu);
    return {status, out};
}

int free_port() {
    int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) throw LabError("socket failed");
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    addr.sin_port = 0;
    if (::bind(fd, reinterpret_cast<sockaddr *>(&addr), sizeof addr) != 0) {
        ::close(fd);
        throw LabError("bind failed");
    }
    socklen_t len = sizeof addr;
    ::getsockname(fd, reinterpret_cast<sockaddr *>(&addr), &len);
    int port = ntohs(addr.sin_port);
    ::close(fd);
    return port;
}

}  // namespace hnxlab
