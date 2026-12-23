// src/rootio/RootIO.cpp — CTPWA 主程序侧 rootio C++ facade（纯 host：无 ROOT / pybind / torch）
//
// 职责（doc/MAIN_PROGRAM_ROOTIO_REDESIGN.md §4.3 / §5.7，CONTRACT §5）：
//   * 进程级单例状态机 {Unbound, Binding, Bound, Failed} + mutex/condvar；
//     并发首次进入只有一个线程做自举，其余等待；Bound 后 backend 终身不变；
//   * 失败节流：Failed 记录 “错误消息 + 触发时的 operation_generation”，同一顶层
//     操作内再次 ensure_bound() 直接重抛缓存错误（不重复 fork/编译）；下一顶层
//     操作代次允许重试一次；CTPWA_ROOTIO_RETRY=0 禁止跨代重试；
//   * 显式 bind(desc)：Unbound/Failed 生效；Binding 时等待；Bound 后按 backend
//     区分的幂等键比较（helper=backend+endpoint+root_version+abi_version，
//     inprocess=backend+so_path+root_version+abi_version），同键幂等、异键拒绝；
//   * 无 Python 回调时：仅显式 CTPWA_ROOTIO_MODE=inprocess 才 fork/exec 独立
//     runtime CLI 拿 in-process 描述符；默认 helper 明确报错（绝不自动改走
//     in-process）；
//   * 所有文件路径在进入 backend 前统一 absolute().lexically_normal()；
//   * Reader / ResultWriter / TGenPhaseSpace 句柄 RAII（pimpl、move-only）。
//
// 本文件不得出现任何 ROOT / pybind / torch 头或符号。

#include <rootio/RootIO.h>
#include "RootIOInternal.h"

#include <rootio/rootio_abi.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#include <fcntl.h>
#include <dirent.h>
#include <poll.h>
#include <signal.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

namespace ctpwa::rootio {

namespace {

// ---------------------------------------------------------------------------
// 小工具
// ---------------------------------------------------------------------------

std::string env_value(const char* name)
{
    const char* v = std::getenv(name);
    return v == nullptr ? std::string() : std::string(v);
}

std::string trim_copy(std::string_view sv)
{
    size_t b = 0;
    size_t e = sv.size();
    while (b < e && std::isspace(static_cast<unsigned char>(sv[b]))) ++b;
    while (e > b && std::isspace(static_cast<unsigned char>(sv[e - 1]))) --e;
    return std::string(sv.substr(b, e - b));
}

std::string lower_copy(std::string s)
{
    for (char& c : s) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    return s;
}

bool has_nul(const std::string& s)
{
    return s.find('\0') != std::string::npos;
}

std::string tail_of(const std::string& s, size_t max_bytes)
{
    if (s.size() <= max_bytes) return s;
    return s.substr(s.size() - max_bytes);
}

// ---------------------------------------------------------------------------
// 顶层操作代次（失败节流）
// ---------------------------------------------------------------------------
//
// 线程局部嵌套深度：只有最外层 RootIOOperationScope 递增全局代次。代次单调递增
// （绝不回退），因此“同一顶层操作内失败只尝试一次、下一顶层操作再试一次”成立。

thread_local int tls_operation_depth = 0;

std::atomic<uint64_t>& operation_generation_counter()
{
    static std::atomic<uint64_t> counter{0};
    return counter;
}

uint64_t current_generation()
{
    return operation_generation_counter().load(std::memory_order_acquire);
}

bool env_retry_enabled()
{
    const std::string v = trim_copy(env_value("CTPWA_ROOTIO_RETRY"));
    // 文档：CTPWA_ROOTIO_RETRY=0 禁止重试（仅显式 0/false 关闭）。
    if (v.empty()) return true;
    std::string l = lower_copy(v);
    return !(l == "0" || l == "false" || l == "off" || l == "no");
}

// ---------------------------------------------------------------------------
// 描述符校验 / 规范化 / 幂等键
// ---------------------------------------------------------------------------

void require_no_nul(const std::string& value, const char* field)
{
    if (has_nul(value)) {
        throw RootIOError(std::string("rootio: BuildDescriptor.") + field +
                          " contains an embedded NUL byte");
    }
}

std::string canonical_fd_endpoint(const std::string& endpoint)
{
    const std::string rest = endpoint.substr(3);
    if (rest.empty()) {
        throw RootIOError("rootio: invalid helper endpoint '" + endpoint +
                          "': missing file descriptor number (expected 'fd:<n>')");
    }
    for (char c : rest) {
        if (!std::isdigit(static_cast<unsigned char>(c))) {
            throw RootIOError("rootio: invalid helper endpoint '" + endpoint +
                              "': descriptor number must be a non-negative integer");
        }
    }
    errno = 0;
    char* end = nullptr;
    const unsigned long long v = std::strtoull(rest.c_str(), &end, 10);
    if (errno != 0 || end == nullptr || *end != '\0' ||
        v > static_cast<unsigned long long>(std::numeric_limits<int>::max())) {
        throw RootIOError("rootio: invalid helper endpoint '" + endpoint +
                          "': file descriptor number out of range");
    }
    return "fd:" + std::to_string(static_cast<int>(v));
}

std::string canonical_uds_endpoint(const std::string& endpoint)
{
    const std::string path = endpoint.substr(4);
    if (path.empty()) {
        throw RootIOError("rootio: invalid helper endpoint '" + endpoint +
                          "': missing socket path (expected 'uds:<path>')");
    }
    require_no_nul(path, "endpoint");
    return "uds:" + detail::normalize_path(path);
}

// 校验并规范化描述符；不触碰 backend / 状态机。
BuildDescriptor validate_descriptor(const BuildDescriptor& in)
{
    BuildDescriptor d = in;

    require_no_nul(d.so_path, "so_path");
    require_no_nul(d.root_prefix, "root_prefix");
    require_no_nul(d.root_libdir, "root_libdir");
    require_no_nul(d.root_version, "root_version");
    require_no_nul(d.abi_version, "abi_version");
    require_no_nul(d.backend, "backend");
    require_no_nul(d.endpoint, "endpoint");
    require_no_nul(d.helper_log, "helper_log");

    d.backend = trim_copy(d.backend);
    if (d.backend.empty()) d.backend = "helper";
    if (d.backend != "helper" && d.backend != "inprocess") {
        throw RootIOError("rootio: invalid BuildDescriptor.backend '" + d.backend +
                          "': expected 'helper' or 'inprocess'");
    }

    if (d.protocol_version != ROOTIO_PROTOCOL_VERSION) {
        throw RootIOError("rootio: BuildDescriptor.protocol_version=" +
                          std::to_string(d.protocol_version) +
                          " is unsupported by this facade (expected " +
                          std::to_string(ROOTIO_PROTOCOL_VERSION) + ")");
    }
    if (d.abi_major != ROOTIO_ABI_MAJOR) {
        throw RootIOError("rootio: BuildDescriptor.abi_major=" +
                          std::to_string(d.abi_major) +
                          " is incompatible with this facade (expected ABI major " +
                          std::to_string(ROOTIO_ABI_MAJOR) + ")");
    }

    if (d.root_version.empty()) {
        throw RootIOError("rootio: BuildDescriptor.root_version is empty; "
                          "the target ROOT version is required");
    }

    if (d.backend == "inprocess") {
        if (d.so_path.empty()) {
            throw RootIOError("rootio: in-process BuildDescriptor.so_path is empty");
        }
        if (d.root_prefix.empty()) {
            throw RootIOError("rootio: in-process BuildDescriptor.root_prefix is empty");
        }
        if (d.root_libdir.empty()) {
            throw RootIOError("rootio: in-process BuildDescriptor.root_libdir is empty");
        }
        d.so_path = detail::normalize_path(d.so_path);
        d.root_prefix = detail::normalize_path(d.root_prefix);
        d.root_libdir = detail::normalize_path(d.root_libdir);
        return d;
    }

    // helper backend：主进程只连端点，不需要加载 .so / 扫描 ROOT maps。
    if (d.endpoint.empty()) {
        throw RootIOError("rootio: helper BuildDescriptor.endpoint is empty; "
                          "expected 'fd:<n>' or 'uds:<path>'");
    }
    if (d.endpoint.rfind("fd:", 0) == 0) {
        d.endpoint = canonical_fd_endpoint(d.endpoint);
    } else if (d.endpoint.rfind("uds:", 0) == 0) {
        d.endpoint = canonical_uds_endpoint(d.endpoint);
    } else {
        throw RootIOError("rootio: invalid helper endpoint '" + d.endpoint +
                          "': expected 'fd:<n>' or 'uds:<path>'");
    }
    if (!d.so_path.empty()) d.so_path = detail::normalize_path(d.so_path);
    if (!d.root_prefix.empty()) d.root_prefix = detail::normalize_path(d.root_prefix);
    if (!d.root_libdir.empty()) d.root_libdir = detail::normalize_path(d.root_libdir);
    if (!d.helper_log.empty()) d.helper_log = detail::normalize_path(d.helper_log);
    return d;
}

// 幂等键：helper 不把 so_path 当会话身份（同一 .so 可对应新旧不同 helper）。
std::string idempotency_key(const BuildDescriptor& d)
{
    std::string key;
    auto add = [&key](const std::string& part) {
        key += part;
        key.push_back('\x1f');
    };
    add(d.backend);
    if (d.backend == "inprocess") {
        add(d.so_path);
    } else {
        add(d.endpoint);
    }
    add(d.root_version);
    add(d.abi_version);
    return key;
}

std::string describe_descriptor(const BuildDescriptor& d)
{
    std::string s = "backend=" + d.backend;
    if (d.backend == "inprocess") {
        s += " so_path=" + d.so_path;
    } else {
        s += " endpoint=" + d.endpoint;
    }
    s += " root_version=" + d.root_version;
    s += " abi_version=" + (d.abi_version.empty() ? "<any>" : d.abi_version);
    return s;
}

// ---------------------------------------------------------------------------
// 全局状态机
// ---------------------------------------------------------------------------

enum class State { Unbound, Binding, Bound, Failed };

struct GlobalState {
    std::mutex mu;
    std::condition_variable cv;
    State state = State::Unbound;
    std::thread::id binding_thread{};
    std::unique_ptr<detail::Backend> backend;
    BuildDescriptor desc;
    std::string key;
    std::string failure_msg;
    uint64_t failure_generation = 0;
};

// 进程级单例，故意不析构：Bound 后 backend/句柄保持到进程退出（不 dlclose、
// 不在静态析构顺序里碰 ROOT/Python）。OS 在进程退出时回收 fd；helper 由 EOF /
// PR_SET_PDEATHSIG 退出。
GlobalState& global_state()
{
    static GlobalState* g = new GlobalState();
    return *g;
}

std::atomic<RootIOBuilderFn>& builder_callback_slot()
{
    static std::atomic<RootIOBuilderFn> slot{nullptr};
    return slot;
}

// 在 state == Binding 时若因意外异常（bad_alloc 等）未能提交结果，保证不会把
// 状态卡死在 Binding（其他等待线程否则会永久挂起）。
struct BindingGuard {
    GlobalState* g = nullptr;
    std::thread::id tid{};
    uint64_t generation = 0;
    bool armed = false;

    BindingGuard(GlobalState& state, uint64_t gen)
        : g(&state), tid(std::this_thread::get_id()), generation(gen), armed(true)
    {
    }
    BindingGuard(const BindingGuard&) = delete;
    BindingGuard& operator=(const BindingGuard&) = delete;

    void disarm() { armed = false; }
    ~BindingGuard()
    {
        if (!armed || g == nullptr) return;
        std::string msg = "rootio: initialization aborted by an unexpected exception";
        {
            std::lock_guard<std::mutex> lk(g->mu);
            if (g->state == State::Binding && g->binding_thread == tid) {
                g->state = State::Failed;
                g->failure_msg = msg;
                g->failure_generation = generation;
                g->backend.reset();
                g->desc = BuildDescriptor{};
                g->key.clear();
            }
        }
        g->cv.notify_all();
    }
};

// 记录失败（调用方不持锁）并唤醒等待者。
void record_failure(GlobalState& g, uint64_t gen, const std::string& msg)
{
    {
        std::lock_guard<std::mutex> lk(g.mu);
        g.state = State::Failed;
        g.failure_msg = msg;
        g.failure_generation = gen;
        g.backend.reset();
        g.desc = BuildDescriptor{};
        g.key.clear();
    }
    g.cv.notify_all();
}

// 基于已构造成功的 backend 提交 Bound（调用方不持锁）。若此处意外抛异常，由
// BindingGuard 兜底转为 Failed。
void commit_bound(GlobalState& g, std::unique_ptr<detail::Backend> backend,
                  const BuildDescriptor& desc, const std::string& key)
{
    {
        std::lock_guard<std::mutex> lk(g.mu);
        // 先复制可能抛异常的字段，最后再切状态：若中途 bad_alloc，BindingGuard
        // 仍能观察到 Binding 并把状态收敛到 Failed。
        g.desc = desc;
        g.key = key;
        g.failure_msg.clear();
        g.failure_generation = 0;
        g.backend = std::move(backend);
        g.state = State::Bound;
    }
    g.cv.notify_all();
}

// ---------------------------------------------------------------------------
// fork/exec 独立 runtime CLI（仅 CTPWA_ROOTIO_MODE=inprocess 的纯 C++ fallback）
// ---------------------------------------------------------------------------

struct CapturedProcess {
    bool spawned = false;
    bool timed_out = false;
    int exit_code = 0;
    bool signaled = false;
    int term_signal = 0;
    std::string out;
    std::string err;
};

void append_bounded(std::string& dst, const char* data, size_t n, size_t cap,
                    bool keep_tail)
{
    if (n == 0) return;
    if (dst.size() + n <= cap) {
        dst.append(data, n);
        return;
    }
    if (!keep_tail) {
        if (dst.size() < cap) dst.append(data, cap - dst.size());
        return;
    }
    dst.append(data, n);
    if (dst.size() > cap) dst.erase(0, dst.size() - cap);
}

// 启动子进程并收集 stdout/stderr（非阻塞 poll + 超时）。argv[0] 通过 execvp 查找。
CapturedProcess run_capture(const std::vector<std::string>& argv, double timeout_sec)
{
    CapturedProcess res;
    if (argv.empty()) throw RootIOError("rootio: internal error: empty command");
    if (timeout_sec <= 0.0) timeout_sec = 300.0;

    int out_pipe[2] = {-1, -1};
    int err_pipe[2] = {-1, -1};
    if (::pipe(out_pipe) != 0) {
        throw RootIOError(std::string("rootio: cannot create stdout pipe: ") +
                          std::strerror(errno));
    }
    if (::pipe(err_pipe) != 0) {
        const int e = errno;
        ::close(out_pipe[0]);
        ::close(out_pipe[1]);
        throw RootIOError(std::string("rootio: cannot create stderr pipe: ") +
                          std::strerror(e));
    }
    for (int fd : {out_pipe[0], out_pipe[1], err_pipe[0], err_pipe[1]}) {
        ::fcntl(fd, F_SETFD, FD_CLOEXEC);
    }

    std::vector<char*> cargv;
    cargv.reserve(argv.size() + 1);
    for (const std::string& s : argv) cargv.push_back(const_cast<char*>(s.c_str()));
    cargv.push_back(nullptr);

    const pid_t pid = ::fork();
    if (pid < 0) {
        const int e = errno;
        for (int fd : {out_pipe[0], out_pipe[1], err_pipe[0], err_pipe[1]}) ::close(fd);
        throw RootIOError(std::string("rootio: fork() failed: ") + std::strerror(e));
    }
    if (pid == 0) {
        // 子进程：立即重定向并 exec（不执行复杂 pre-exec 回调）。
        const int devnull = ::open("/dev/null", O_RDONLY);
        if (devnull >= 0) {
            ::dup2(devnull, STDIN_FILENO);
            if (devnull > STDERR_FILENO) ::close(devnull);
        }
        ::dup2(out_pipe[1], STDOUT_FILENO);
        ::dup2(err_pipe[1], STDERR_FILENO);
        ::close(out_pipe[0]);
        ::close(out_pipe[1]);
        ::close(err_pipe[0]);
        ::close(err_pipe[1]);
        ::execvp(cargv[0], cargv.data());
        const int e = errno;
        char buf[512];
        const int n = std::snprintf(buf, sizeof(buf),
                                    "rootio: exec failed for '%s': %s\n",
                                    cargv[0], std::strerror(e));
        if (n > 0) {
            const ssize_t ignored = ::write(STDERR_FILENO, buf,
                                            static_cast<size_t>(
                                                std::min<int>(n, sizeof(buf) - 1)));
            (void)ignored;
        }
        ::_exit(127);
    }

    // 父进程：关闭写端，非阻塞读两路。
    ::close(out_pipe[1]);
    ::close(err_pipe[1]);
    ::fcntl(out_pipe[0], F_SETFL, ::fcntl(out_pipe[0], F_GETFL) | O_NONBLOCK);
    ::fcntl(err_pipe[0], F_SETFL, ::fcntl(err_pipe[0], F_GETFL) | O_NONBLOCK);

    res.spawned = true;
    int out_fd = out_pipe[0];
    int err_fd = err_pipe[0];

    const uint64_t timeout_ms =
        static_cast<uint64_t>(std::max(0.0, timeout_sec) * 1000.0);
    const auto start = std::chrono::steady_clock::now();
    const auto deadline = start + std::chrono::milliseconds(timeout_ms);

    bool child_reaped = false;
    int wait_status = 0;
    bool child_exited = false;
    auto child_exit_time = start;

    auto reap_nohang = [&]() {
        if (child_reaped) return;
        int st = 0;
        const pid_t r = ::waitpid(pid, &st, WNOHANG);
        if (r == pid) {
            child_reaped = true;
            wait_status = st;
            child_exited = true;
            child_exit_time = std::chrono::steady_clock::now();
        }
    };

    auto drain_fd = [&](int& fd, std::string& dst, size_t cap, bool keep_tail) {
        if (fd < 0) return;
        for (;;) {
            char buf[65536];
            const ssize_t n = ::read(fd, buf, sizeof(buf));
            if (n > 0) {
                append_bounded(dst, buf, static_cast<size_t>(n), cap, keep_tail);
                continue;
            }
            if (n == 0) {
                ::close(fd);
                fd = -1;
                return;
            }
            if (errno == EINTR) continue;
            if (errno == EAGAIN || errno == EWOULDBLOCK) return;
            ::close(fd);
            fd = -1;
            return;
        }
    };

    auto kill_child = [&]() {
        if (!child_reaped) {
            ::kill(pid, SIGKILL);
            int st = 0;
            for (int i = 0; i < 400; ++i) {
                const pid_t r = ::waitpid(pid, &st, WNOHANG);
                if (r == pid || r < 0) {
                    child_reaped = true;
                    wait_status = st;
                    child_exited = true;
                    break;
                }
                ::usleep(5000);
            }
            if (!child_reaped) {
                ::waitpid(pid, &st, 0);
                child_reaped = true;
                wait_status = st;
                child_exited = true;
            }
        }
    };

    while (out_fd >= 0 || err_fd >= 0) {
        const auto now = std::chrono::steady_clock::now();
        if (now >= deadline) {
            res.timed_out = true;
            kill_child();
            // 给管道一点时间吐出最后的诊断信息。
            const auto drain_until = now + std::chrono::milliseconds(300);
            while ((out_fd >= 0 || err_fd >= 0) &&
                   std::chrono::steady_clock::now() < drain_until) {
                struct pollfd pfds[2];
                nfds_t nf = 0;
                int idx_out = -1, idx_err = -1;
                if (out_fd >= 0) {
                    idx_out = static_cast<int>(nf);
                    pfds[nf].fd = out_fd;
                    pfds[nf].events = POLLIN;
                    pfds[nf].revents = 0;
                    ++nf;
                }
                if (err_fd >= 0) {
                    idx_err = static_cast<int>(nf);
                    pfds[nf].fd = err_fd;
                    pfds[nf].events = POLLIN;
                    pfds[nf].revents = 0;
                    ++nf;
                }
                const int pr = ::poll(pfds, nf, 50);
                if (pr <= 0) continue;
                if (idx_out >= 0 && (pfds[idx_out].revents & (POLLIN | POLLHUP | POLLERR))) {
                    drain_fd(out_fd, res.out, 4 * 1024 * 1024, false);
                }
                if (idx_err >= 0 && (pfds[idx_err].revents & (POLLIN | POLLHUP | POLLERR))) {
                    drain_fd(err_fd, res.err, 512 * 1024, true);
                }
            }
            break;
        }

        reap_nohang();
        if (child_exited &&
            std::chrono::steady_clock::now() - child_exit_time > std::chrono::seconds(2)) {
            // 子进程已退出但仍有后代持有管道写端：不再等待，直接收尾。
            break;
        }

        const auto remain = deadline - now;
        const long long remain_ms =
            std::chrono::duration_cast<std::chrono::milliseconds>(remain).count();
        const int poll_ms = static_cast<int>(std::max<long long>(
            1, std::min<long long>(remain_ms, child_exited ? 50 : 200)));

        struct pollfd pfds[2];
        nfds_t nf = 0;
        int idx_out = -1, idx_err = -1;
        if (out_fd >= 0) {
            idx_out = static_cast<int>(nf);
            pfds[nf].fd = out_fd;
            pfds[nf].events = POLLIN;
            pfds[nf].revents = 0;
            ++nf;
        }
        if (err_fd >= 0) {
            idx_err = static_cast<int>(nf);
            pfds[nf].fd = err_fd;
            pfds[nf].events = POLLIN;
            pfds[nf].revents = 0;
            ++nf;
        }
        if (nf == 0) break;

        const int pr = ::poll(pfds, nf, poll_ms);
        if (pr < 0) {
            if (errno == EINTR) continue;
            // poll 出错：不再等待读端，避免死循环。
            if (out_fd >= 0) { ::close(out_fd); out_fd = -1; }
            if (err_fd >= 0) { ::close(err_fd); err_fd = -1; }
            break;
        }
        if (pr == 0) continue;
        if (idx_out >= 0 && (pfds[idx_out].revents & (POLLIN | POLLHUP | POLLERR))) {
            drain_fd(out_fd, res.out, 4 * 1024 * 1024, false);
        }
        if (idx_err >= 0 && (pfds[idx_err].revents & (POLLIN | POLLHUP | POLLERR))) {
            drain_fd(err_fd, res.err, 512 * 1024, true);
        }
    }

    if (out_fd >= 0) { ::close(out_fd); out_fd = -1; }
    if (err_fd >= 0) { ::close(err_fd); err_fd = -1; }

    if (!child_reaped) {
        if (res.timed_out) {
            kill_child();
        } else {
            int st = 0;
            for (;;) {
                const pid_t r = ::waitpid(pid, &st, WNOHANG);
                if (r == pid) {
                    child_reaped = true;
                    wait_status = st;
                    break;
                }
                if (r < 0) {
                    child_reaped = true;
                    wait_status = 0;
                    break;
                }
                if (std::chrono::steady_clock::now() >= deadline) {
                    ::kill(pid, SIGKILL);
                    ::waitpid(pid, &st, 0);
                    child_reaped = true;
                    wait_status = st;
                    res.timed_out = true;
                    break;
                }
                ::usleep(5000);
            }
        }
    }

    if (WIFEXITED(wait_status)) {
        res.exit_code = WEXITSTATUS(wait_status);
    } else if (WIFSIGNALED(wait_status)) {
        res.signaled = true;
        res.term_signal = WTERMSIG(wait_status);
        res.exit_code = 128 + res.term_signal;
    } else {
        res.exit_code = -1;
    }
    return res;
}

std::unordered_map<std::string, std::string> parse_tsv(const std::string& text,
                                                       const char* what)
{
    std::unordered_map<std::string, std::string> kv;
    size_t pos = 0;
    size_t line_no = 0;
    while (pos <= text.size()) {
        const size_t nl = text.find('\n', pos);
        std::string line = (nl == std::string::npos)
                               ? text.substr(pos)
                               : text.substr(pos, nl - pos);
        ++line_no;
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (!line.empty()) {
            const size_t tab = line.find('\t');
            if (tab == std::string::npos) {
                throw RootIOError(std::string("rootio: failed to parse ") + what +
                                  " output: line " + std::to_string(line_no) +
                                  " has no TAB separator: '" +
                                  tail_of(line, 200) + "'");
            }
            kv[line.substr(0, tab)] = line.substr(tab + 1);
        }
        if (nl == std::string::npos) break;
        pos = nl + 1;
    }
    return kv;
}

const std::string& tsv_required(const std::unordered_map<std::string, std::string>& kv,
                                const char* key, const char* what)
{
    const auto it = kv.find(key);
    if (it == kv.end()) {
        throw RootIOError(std::string("rootio: ") + what + " output is missing key '" +
                          key + "'");
    }
    return it->second;
}

int tsv_int(const std::unordered_map<std::string, std::string>& kv, const char* key,
            const char* what)
{
    const std::string& raw = tsv_required(kv, key, what);
    errno = 0;
    char* end = nullptr;
    const long v = std::strtol(raw.c_str(), &end, 10);
    if (errno != 0 || end == raw.c_str() || end == nullptr || *end != '\0' ||
        v < std::numeric_limits<int>::min() || v > std::numeric_limits<int>::max()) {
        throw RootIOError(std::string("rootio: ") + what + " output key '" + key +
                          "' is not an integer: '" + raw + "'");
    }
    return static_cast<int>(v);
}

CapturedProcess run_runtime_cli(const std::vector<std::string>& argv)
{
    double timeout_sec = 300.0;
    const std::string t = trim_copy(env_value("CTPWA_ROOTIO_BUILD_TIMEOUT"));
    if (!t.empty()) {
        errno = 0;
        char* end = nullptr;
        const double v = std::strtod(t.c_str(), &end);
        if (errno == 0 && end != nullptr && *end == '\0' && v > 0.0 &&
            std::isfinite(v)) {
            timeout_sec = v;
        }
    }
    return run_capture(argv, timeout_sec);
}

std::string join_command(const std::vector<std::string>& argv)
{
    std::string s;
    for (size_t i = 0; i < argv.size(); ++i) {
        if (i) s += ' ';
        s += argv[i];
    }
    return s;
}

BuildDescriptor bootstrap_inprocess_via_cli()
{
    // 设计 §4.3：C++ 宿主已初始化 CUDA 或多线程时不得在进程内 fork（fork 后子进程
    // 继承的 CUDA/线程状态不可靠）。纯 C++ 无回调的 in-process 自举必须 fork/exec
    // 独立 runtime CLI，因此这里显式拒绝，并提示改用显式 bind(desc)/helper harness
    // 或在初始化 CUDA/启动线程之前触发自举。
    auto read_maps = [](const char* needle) {
        std::ifstream maps("/proc/self/maps");
        std::string line;
        while (std::getline(maps, line)) {
            if (line.find(needle) != std::string::npos) return true;
        }
        return false;
    };
    for (const char* cuda_lib : {"libcuda.so", "libcudart.so", "libcublas.so",
                                 "libc10_cuda.so"}) {
        if (read_maps(cuda_lib)) {
            throw RootIOError(
                std::string("rootio: refusing to fork/exec the runtime CLI for "
                            "in-process bootstrap while CUDA libraries are mapped "
                            "in this process (") +
                cuda_lib +
                "); fork after CUDA initialization is unsafe. Trigger "
                "ensure_bound()/bind() before initializing CUDA, or use the "
                "default helper backend / explicit helper harness bind(desc).");
        }
    }
    int n_threads = 0;
    if (DIR* dir = ::opendir("/proc/self/task")) {
        while (dirent* ent = ::readdir(dir)) {
            const char* name = ent->d_name;
            if (std::strcmp(name, ".") == 0 || std::strcmp(name, "..") == 0)
                continue;
            ++n_threads;
        }
        ::closedir(dir);
    }
    if (n_threads > 1) {
        throw RootIOError(
            "rootio: refusing to fork/exec the runtime CLI for in-process "
            "bootstrap in a multi-threaded process (" +
            std::to_string(n_threads) +
            " threads); trigger ensure_bound() before starting threads, or use "
            "explicit bind(desc) / the default helper harness.");
    }

    const std::string py = trim_copy(env_value("CTPWA_PYTHON_EXE"));
    const std::string runtime = trim_copy(env_value("CTPWA_ROOTIO_RUNTIME"));
    const std::string pid = std::to_string(static_cast<long long>(::getpid()));

    std::vector<std::string> argv;
    if (!runtime.empty()) {
        argv.push_back(py.empty() ? std::string("python3") : py);
        argv.push_back(runtime);
    } else {
        // PATH 上的独立 console 命令（不能是 python -m ctpwa.*）。
        argv.push_back("ctpwa-rootio-runtime");
    }
    argv.push_back("--ensure");
    argv.push_back("--format");
    argv.push_back("tsv");
    argv.push_back("--mode");
    argv.push_back("inprocess");
    argv.push_back("--parent-pid");
    argv.push_back(pid);

    const std::string cmdline = join_command(argv);
    CapturedProcess cap;
    try {
        cap = run_runtime_cli(argv);
    } catch (const RootIOError& e) {
        throw RootIOError(std::string("rootio: in-process bootstrap failed to start "
                                      "runtime CLI (") +
                          cmdline + "): " + e.what());
    }

    if (cap.timed_out || cap.exit_code != 0) {
        std::string msg = "rootio: in-process bootstrap via runtime CLI failed (";
        msg += cmdline;
        msg += "): ";
        if (cap.timed_out) {
            msg += "timed out";
        } else if (cap.signaled) {
            msg += "terminated by signal " + std::to_string(cap.term_signal);
        } else {
            msg += "exit code " + std::to_string(cap.exit_code);
        }
        if (!cap.err.empty()) {
            msg += "; stderr tail:\n";
            msg += tail_of(cap.err, 8192);
        }
        throw RootIOError(msg);
    }

    const auto kv = parse_tsv(cap.out, "rootio runtime CLI --ensure");
    BuildDescriptor d;
    d.backend = "inprocess";
    d.endpoint.clear();
    d.helper_log.clear();
    d.so_path = tsv_required(kv, "so_path", "runtime CLI --ensure");
    d.root_prefix = tsv_required(kv, "root_prefix", "runtime CLI --ensure");
    d.root_libdir = tsv_required(kv, "root_libdir", "runtime CLI --ensure");
    d.root_version = tsv_required(kv, "root_version", "runtime CLI --ensure");
    d.abi_version = tsv_required(kv, "abi_version", "runtime CLI --ensure");
    d.abi_major = tsv_int(kv, "abi_major", "runtime CLI --ensure");
    d.protocol_version = tsv_int(kv, "protocol_version", "runtime CLI --ensure");
    const auto mode_it = kv.find("mode");
    if (mode_it != kv.end() && mode_it->second != "inprocess") {
        throw RootIOError("rootio: runtime CLI --ensure returned mode='" +
                          mode_it->second + "' for an in-process request");
    }
    return d;
}

// 回调路径 / CLI fallback 路径的入口（不持状态锁）。
BuildDescriptor bootstrap_descriptor()
{
    RootIOBuilderFn cb = builder_callback_slot().load(std::memory_order_acquire);
    if (cb != nullptr) {
        BuildDescriptor d;
        char err[4096];
        err[0] = '\0';
        const int rc = cb(&d, err, sizeof(err));
        if (rc != 0) {
            std::string msg = "rootio: Python builder callback failed";
            const std::string detail = trim_copy(err);
            if (!detail.empty()) {
                msg += ": ";
                msg += detail;
            } else {
                msg += " (no error message provided)";
            }
            throw RootIOError(msg);
        }
        return d;
    }

    const std::string mode = lower_copy(trim_copy(env_value("CTPWA_ROOTIO_MODE")));
    if (mode == "inprocess") {
        return bootstrap_inprocess_via_cli();
    }
    if (mode.empty() || mode == "helper" || mode == "auto") {
        throw RootIOError(
            "rootio: default helper backend cannot be initialized in a plain C++ "
            "process: no Python builder callback is registered. Start "
            "ctpwa-rootio-helper from the harness and inject its endpoint via "
            "ctpwa::rootio::bind(desc), or explicitly opt in to in-process mode by "
            "setting CTPWA_ROOTIO_MODE=inprocess (the default helper backend is "
            "never replaced automatically).");
    }
    throw RootIOError("rootio: invalid CTPWA_ROOTIO_MODE='" + mode +
                      "': expected 'helper' or 'inprocess'");
}

}  // namespace

// ---------------------------------------------------------------------------
// 公共状态机 API
// ---------------------------------------------------------------------------

void register_builder_callback(RootIOBuilderFn fn)
{
    builder_callback_slot().store(fn, std::memory_order_release);
}

RootIOOperationScope::RootIOOperationScope()
{
    ++tls_operation_depth;
    if (tls_operation_depth == 1) {
        operation_generation_counter().fetch_add(1, std::memory_order_acq_rel);
        outermost_ = true;
    }
}

RootIOOperationScope::~RootIOOperationScope()
{
    if (tls_operation_depth > 0) --tls_operation_depth;
}

void ensure_bound()
{
    GlobalState& g = global_state();
    std::unique_lock<std::mutex> lk(g.mu);

    uint64_t gen = 0;
    for (;;) {
        if (g.state == State::Bound) return;
        if (g.state == State::Binding) {
            if (g.binding_thread == std::this_thread::get_id()) {
                throw RootIOError(
                    "rootio: reentrant ensure_bound()/bind() from inside the "
                    "initialization path is not allowed");
            }
            g.cv.wait(lk, [&g] { return g.state != State::Binding; });
            continue;
        }
        if (g.state == State::Failed) {
            const bool throttled = (g.failure_generation == current_generation());
            if (throttled || !env_retry_enabled()) {
                throw RootIOError(g.failure_msg);
            }
            // 新的顶层操作代次：允许重试一次（落到下方重新 Binding）。
        }
        g.state = State::Binding;
        g.binding_thread = std::this_thread::get_id();
        gen = current_generation();
        break;
    }
    lk.unlock();

    BindingGuard guard(g, gen);

    BuildDescriptor desc;
    std::unique_ptr<detail::Backend> new_backend;
    std::string errmsg;
    try {
        desc = validate_descriptor(bootstrap_descriptor());
        if (desc.backend == "inprocess") {
            new_backend = detail::create_inprocess_backend(desc);
        } else {
            new_backend = detail::create_helper_backend(desc);
        }
    } catch (const RootIOError& e) {
        errmsg = e.what();
    } catch (const std::exception& e) {
        errmsg = std::string("rootio: initialization failed: ") + e.what();
    } catch (...) {
        errmsg = "rootio: initialization failed: unknown exception";
    }

    if (!errmsg.empty()) {
        guard.disarm();
        record_failure(g, gen, errmsg);
        throw RootIOError(errmsg);
    }

    const std::string key = idempotency_key(desc);
    commit_bound(g, std::move(new_backend), desc, key);
    guard.disarm();
}

void bind(const BuildDescriptor& desc_in)
{
    const BuildDescriptor desc = validate_descriptor(desc_in);
    const std::string req_key = idempotency_key(desc);

    GlobalState& g = global_state();
    std::unique_lock<std::mutex> lk(g.mu);
    for (;;) {
        if (g.state == State::Bound) {
            if (g.key == req_key) return;  // 同键幂等
            throw RootIOError(
                "rootio: bind() rejected: already bound to a different descriptor; "
                "bound=(" + describe_descriptor(g.desc) + "), requested=(" +
                describe_descriptor(desc) + ")");
        }
        if (g.state == State::Binding) {
            if (g.binding_thread == std::this_thread::get_id()) {
                throw RootIOError(
                    "rootio: reentrant bind()/ensure_bound() from inside the "
                    "initialization path is not allowed");
            }
            g.cv.wait(lk, [&g] { return g.state != State::Binding; });
            continue;
        }
        // Unbound / Failed：显式 bind 可清错自救。
        g.state = State::Binding;
        g.binding_thread = std::this_thread::get_id();
        break;
    }
    const uint64_t gen = current_generation();
    lk.unlock();

    BindingGuard guard(g, gen);

    std::unique_ptr<detail::Backend> new_backend;
    std::string errmsg;
    try {
        if (desc.backend == "inprocess") {
            new_backend = detail::create_inprocess_backend(desc);
        } else {
            new_backend = detail::create_helper_backend(desc);
        }
    } catch (const RootIOError& e) {
        errmsg = e.what();
    } catch (const std::exception& e) {
        errmsg = std::string("rootio: bind failed: ") + e.what();
    } catch (...) {
        errmsg = "rootio: bind failed: unknown exception";
    }

    if (!errmsg.empty()) {
        guard.disarm();
        record_failure(g, gen, errmsg);
        throw RootIOError(errmsg);
    }

    commit_bound(g, std::move(new_backend), desc, req_key);
    guard.disarm();
}

bool is_bound()
{
    GlobalState& g = global_state();
    std::lock_guard<std::mutex> lk(g.mu);
    return g.state == State::Bound;
}

BuildDescriptor bound_descriptor()
{
    GlobalState& g = global_state();
    std::lock_guard<std::mutex> lk(g.mu);
    if (g.state != State::Bound) {
        throw RootIOError("rootio: bound_descriptor() called while not bound");
    }
    return g.desc;
}

RootIOStatus rootio_status(bool connect_if_unbound)
{
    if (connect_if_unbound) ensure_bound();

    GlobalState& g = global_state();
    detail::Backend* backend = nullptr;
    BuildDescriptor desc;
    {
        std::lock_guard<std::mutex> lk(g.mu);
        if (g.state != State::Bound || !g.backend) {
            return RootIOStatus{};
        }
        backend = g.backend.get();
        desc = g.desc;
    }

    detail::BackendStatus bs = backend->status();
    RootIOStatus out;
    out.bound = true;
    out.backend = bs.backend.empty() ? desc.backend : bs.backend;
    out.endpoint = bs.endpoint.empty() ? desc.endpoint : bs.endpoint;
    out.root_version = bs.root_version.empty() ? desc.root_version : bs.root_version;
    out.so_path = bs.so_path.empty() ? desc.so_path : bs.so_path;
    out.helper_log = bs.helper_log.empty() ? desc.helper_log : bs.helper_log;
    return out;
}

// ---------------------------------------------------------------------------
// detail：facade 与 backend 的共享实现
// ---------------------------------------------------------------------------

namespace detail {

Backend& current_backend()
{
    GlobalState& g = global_state();
    std::lock_guard<std::mutex> lk(g.mu);
    if (g.state != State::Bound || !g.backend) {
        throw RootIOError(
            "rootio: internal error: backend is not bound (ensure_bound() must be "
            "called first)");
    }
    return *g.backend;
}

std::string normalize_path(const std::string& path)
{
    if (path.empty()) {
        throw RootIOError("rootio: empty file path");
    }
    if (has_nul(path)) {
        throw RootIOError("rootio: file path contains an embedded NUL byte");
    }
    std::error_code ec;
    const std::filesystem::path absolute =
        std::filesystem::absolute(std::filesystem::path(path), ec);
    if (ec) {
        throw RootIOError("rootio: cannot resolve absolute path for '" + path +
                          "': " + ec.message());
    }
    const std::filesystem::path normalized = absolute.lexically_normal();
    std::string s = normalized.string();
    if (s.empty()) {
        throw RootIOError("rootio: normalized path is empty for '" + path + "'");
    }
    return s;
}

std::string read_log_tail(const std::string& path, size_t max_bytes)
{
    if (path.empty() || max_bytes == 0) return {};
    std::ifstream f(path, std::ios::binary);
    if (!f) return {};
    f.seekg(0, std::ios::end);
    const std::streamoff size = f.tellg();
    if (size > 0) {
        const size_t want = static_cast<size_t>(
            std::min<std::streamoff>(size, static_cast<std::streamoff>(max_bytes)));
        f.seekg(static_cast<std::streamoff>(size - static_cast<std::streamoff>(want)),
                std::ios::beg);
        std::string out(want, '\0');
        f.read(out.data(), static_cast<std::streamsize>(want));
        out.resize(static_cast<size_t>(f.gcount() > 0 ? f.gcount() : 0));
        return out;
    }
    // 非普通文件（如 /dev/fd 之类）或 tellg 失败：从当前位置读最多 max_bytes。
    f.clear();
    f.seekg(0, std::ios::beg);
    std::string out;
    out.resize(max_bytes);
    f.read(out.data(), static_cast<std::streamsize>(max_bytes));
    out.resize(static_cast<size_t>(f.gcount() > 0 ? f.gcount() : 0));
    return out;
}

}  // namespace detail

// ---------------------------------------------------------------------------
// Reader
// ---------------------------------------------------------------------------

struct Reader::Impl {
    uint64_t handle = 0;
};

Reader::Reader() : impl_(std::make_unique<Impl>()) {}

Reader::Reader(const std::string& path, const std::string& tree)
    : impl_(std::make_unique<Impl>())
{
    open(path, tree);
}

Reader::~Reader()
{
    close();
}

Reader::Reader(Reader&& other) noexcept = default;

Reader& Reader::operator=(Reader&& other) noexcept
{
    if (this == &other) return *this;
    close();
    impl_ = std::move(other.impl_);
    return *this;
}

void Reader::open(const std::string& path, const std::string& tree)
{
    if (!impl_) {
        throw RootIOError("rootio reader: open() called on a moved-from Reader");
    }
    if (impl_->handle != 0) {
        throw RootIOError("rootio reader: already open (call close() first)");
    }
    const std::string norm_path = detail::normalize_path(path);
    ensure_bound();
    const uint64_t h = detail::current_backend().reader_open(norm_path, tree);
    if (h == 0) {
        throw RootIOError("rootio reader: backend returned null handle for '" +
                          norm_path + "'");
    }
    impl_->handle = h;
}

void Reader::close() noexcept
{
    if (!impl_ || impl_->handle == 0) return;
    const uint64_t h = impl_->handle;
    impl_->handle = 0;
    try {
        detail::current_backend().reader_close(h);
    } catch (...) {
        // Reader::close 是 noexcept；helper 已死时 backend 会抛错，这里吞掉。
    }
}

bool Reader::is_open() const noexcept
{
    return impl_ && impl_->handle != 0;
}

int64_t Reader::entries()
{
    if (!is_open()) {
        throw RootIOError("rootio reader: entries() called while not open");
    }
    ensure_bound();
    return detail::current_backend().reader_entries(impl_->handle);
}

void Reader::read_tlv_block(const std::vector<std::string>& branches, int64_t offset,
                            int64_t count, double* out)
{
    if (!is_open()) {
        throw RootIOError("rootio reader: read_tlv_block() called while not open");
    }
    if (offset < 0 || count < 0) {
        throw RootIOError("rootio reader: read_tlv_block() invalid range offset=" +
                          std::to_string(offset) + " count=" +
                          std::to_string(count));
    }
    if (branches.size() > static_cast<size_t>(std::numeric_limits<int>::max())) {
        throw RootIOError("rootio reader: read_tlv_block() too many branches (" +
                          std::to_string(branches.size()) + ")");
    }
    const uint64_t per_event = static_cast<uint64_t>(branches.size()) * 4ull;
    if (count > 0 && per_event > 0 &&
        static_cast<uint64_t>(count) >
            std::numeric_limits<uint64_t>::max() / per_event) {
        throw RootIOError("rootio reader: read_tlv_block() output size overflows "
                          "uint64 (count=" + std::to_string(count) + ", branches=" +
                          std::to_string(branches.size()) + ")");
    }
    const uint64_t total =
        static_cast<uint64_t>(count) * per_event;
    if (total > 0 && out == nullptr) {
        throw RootIOError("rootio reader: read_tlv_block() null output buffer for " +
                          std::to_string(count) + " events");
    }
    ensure_bound();
    detail::current_backend().reader_read_tlv_block(impl_->handle, branches, offset,
                                                    count, out);
}

void Reader::read_double(const std::string& branch, int64_t offset, int64_t count,
                         double* out)
{
    if (!is_open()) {
        throw RootIOError("rootio reader: read_double() called while not open");
    }
    if (offset < 0 || count < 0) {
        throw RootIOError("rootio reader: read_double() invalid range offset=" +
                          std::to_string(offset) + " count=" +
                          std::to_string(count));
    }
    if (count > 0 && out == nullptr) {
        throw RootIOError("rootio reader: read_double() null output buffer for " +
                          std::to_string(count) + " values");
    }
    ensure_bound();
    detail::current_backend().reader_read_double(impl_->handle, branch, offset, count,
                                                 out);
}

// ---------------------------------------------------------------------------
// ResultWriter
// ---------------------------------------------------------------------------

struct ResultWriter::Impl {
    uint64_t handle = 0;
};

namespace {

void validate_saved_weight(const SavedWeightData& sw)
{
    const std::string prefix = "rootio result writer write_saved_weight: ";
    if (sw.n_events < 0) {
        throw RootIOError(prefix + "n_events must be >= 0 (got " +
                          std::to_string(sw.n_events) + ")");
    }
    const uint64_t n = static_cast<uint64_t>(sw.n_events);

    if (sw.total_weight.size() != static_cast<size_t>(n)) {
        throw RootIOError(prefix + "total_weight has " +
                          std::to_string(sw.total_weight.size()) +
                          " values, expected n_events=" + std::to_string(n));
    }

    const size_t n_partials = sw.partial_branch_names.size();
    if (n_partials > static_cast<size_t>(std::numeric_limits<int>::max())) {
        throw RootIOError(prefix + "too many partial branches (" +
                          std::to_string(n_partials) + ")");
    }
    if (sw.partials.size() != n_partials * static_cast<size_t>(n)) {
        throw RootIOError(prefix + "partials has " +
                          std::to_string(sw.partials.size()) +
                          " values, expected n_partials*n_events=" +
                          std::to_string(n_partials * static_cast<size_t>(n)));
    }

    const size_t n_pairs = sw.pair_branch_names.size();
    if (n_pairs > static_cast<size_t>(std::numeric_limits<int>::max())) {
        throw RootIOError(prefix + "too many pair branches (" +
                          std::to_string(n_pairs) + ")");
    }
    if (sw.pair_weights.size() != n_pairs * static_cast<size_t>(n)) {
        throw RootIOError(prefix + "pair_weights has " +
                          std::to_string(sw.pair_weights.size()) +
                          " values, expected n_pairs*n_events=" +
                          std::to_string(n_pairs * static_cast<size_t>(n)));
    }

    const size_t n_mom = sw.mom_names.size();
    if (n_mom > static_cast<size_t>(std::numeric_limits<int>::max())) {
        throw RootIOError(prefix + "too many mom_names (" + std::to_string(n_mom) +
                          ")");
    }
    const size_t expected_mom = static_cast<size_t>(n) * n_mom * 4;
    if (sw.momenta.size() != expected_mom) {
        throw RootIOError(prefix + "momenta has " +
                          std::to_string(sw.momenta.size()) +
                          " values, expected n_events*n_mom*4=" +
                          std::to_string(expected_mom));
    }
}

}  // namespace

ResultWriter::ResultWriter() : impl_(std::make_unique<Impl>()) {}

ResultWriter::ResultWriter(const std::string& path, const std::string& mode)
    : impl_(std::make_unique<Impl>())
{
    open(path, mode);
}

ResultWriter::~ResultWriter()
{
    try {
        close();
    } catch (...) {
        // 析构兜底：吞掉异常（正常路径必须显式 close()）。
    }
}

ResultWriter::ResultWriter(ResultWriter&& other) noexcept = default;

ResultWriter& ResultWriter::operator=(ResultWriter&& other) noexcept
{
    if (this == &other) return *this;
    try {
        close();
    } catch (...) {
    }
    impl_ = std::move(other.impl_);
    return *this;
}

void ResultWriter::open(const std::string& path, const std::string& mode)
{
    if (!impl_) {
        throw RootIOError("rootio result writer: open() called on a moved-from "
                          "ResultWriter");
    }
    if (impl_->handle != 0) {
        throw RootIOError("rootio result writer: already open (call close() first)");
    }
    const std::string norm_path = detail::normalize_path(path);
    const std::string norm_mode = mode.empty() ? std::string("RECREATE") : mode;
    ensure_bound();
    const uint64_t h =
        detail::current_backend().result_open(norm_path, norm_mode);
    if (h == 0) {
        throw RootIOError("rootio result writer: backend returned null handle for '" +
                          norm_path + "'");
    }
    impl_->handle = h;
}

void ResultWriter::close()
{
    if (!impl_ || impl_->handle == 0) return;  // 幂等
    const uint64_t h = impl_->handle;
    impl_->handle = 0;  // 无论 backend 成功/失败，语义上句柄已关闭
    detail::current_backend().result_close(h);
}

bool ResultWriter::is_open() const noexcept
{
    return impl_ && impl_->handle != 0;
}

void ResultWriter::write_legends(const std::vector<std::string>& legends)
{
    if (!is_open()) {
        throw RootIOError("rootio result writer: write_legends() called while not "
                          "open");
    }
    ensure_bound();
    detail::current_backend().result_write_legends(impl_->handle, legends);
}

void ResultWriter::write_saved_weight(const SavedWeightData& sw)
{
    if (!is_open()) {
        throw RootIOError("rootio result writer: write_saved_weight() called while "
                          "not open");
    }
    validate_saved_weight(sw);
    ensure_bound();
    detail::current_backend().result_write_saved_weight(impl_->handle, sw);
}

void ResultWriter::write_axis_labels(const std::string& dir,
                                     const std::string& xlabel,
                                     const std::string& ylabel)
{
    if (!is_open()) {
        throw RootIOError("rootio result writer: write_axis_labels() called while "
                          "not open");
    }
    ensure_bound();
    detail::current_backend().result_write_axis_labels(impl_->handle, dir, xlabel,
                                                       ylabel);
}

void ResultWriter::write_hist1(const std::string& dir, const std::string& name,
                               int nbins, double lo, double hi,
                               const double* contents)
{
    if (!is_open()) {
        throw RootIOError("rootio result writer: write_hist1() called while not "
                          "open");
    }
    if (nbins < 0) {
        throw RootIOError("rootio result writer: write_hist1() nbins must be >= 0 "
                          "(got " + std::to_string(nbins) + ")");
    }
    if (nbins > 0 && contents == nullptr) {
        throw RootIOError("rootio result writer: write_hist1() null contents for " +
                          std::to_string(nbins) + " bins");
    }
    ensure_bound();
    detail::current_backend().result_write_hist1(impl_->handle, dir, name, nbins, lo,
                                                 hi, contents);
}

void ResultWriter::write_hist2(const std::string& dir, const std::string& name,
                               int nx, double lox, double hix, int ny, double loy,
                               double hiy, const double* contents_y_fast)
{
    if (!is_open()) {
        throw RootIOError("rootio result writer: write_hist2() called while not "
                          "open");
    }
    if (nx < 0 || ny < 0) {
        throw RootIOError("rootio result writer: write_hist2() nx/ny must be >= 0 "
                          "(got nx=" + std::to_string(nx) + ", ny=" +
                          std::to_string(ny) + ")");
    }
    const uint64_t cells = static_cast<uint64_t>(nx) * static_cast<uint64_t>(ny);
    if (cells > 0 && contents_y_fast == nullptr) {
        throw RootIOError("rootio result writer: write_hist2() null contents for " +
                          std::to_string(cells) + " bins");
    }
    ensure_bound();
    detail::current_backend().result_write_hist2(impl_->handle, dir, name, nx, lox,
                                                 hix, ny, loy, hiy,
                                                 contents_y_fast);
}

void ResultWriter::write_matrix(const std::string& name, int n,
                                const double* values_row_major)
{
    if (!is_open()) {
        throw RootIOError("rootio result writer: write_matrix() called while not "
                          "open");
    }
    if (n < 0) {
        throw RootIOError("rootio result writer: write_matrix() n must be >= 0 (got " +
                          std::to_string(n) + ")");
    }
    const uint64_t cells = static_cast<uint64_t>(n) * static_cast<uint64_t>(n);
    if (cells > 0 && values_row_major == nullptr) {
        throw RootIOError("rootio result writer: write_matrix() null values for " +
                          std::to_string(n) + "x" + std::to_string(n) + " matrix");
    }
    ensure_bound();
    detail::current_backend().result_write_matrix(impl_->handle, name, n,
                                                  values_row_major);
}

void ResultWriter::write_integrals(double N_rec, double W_rec, double N_gen,
                                   double W_gen, int n_partials)
{
    if (!is_open()) {
        throw RootIOError("rootio result writer: write_integrals() called while not "
                          "open");
    }
    if (n_partials < 0) {
        throw RootIOError("rootio result writer: write_integrals() n_partials must "
                          "be >= 0 (got " + std::to_string(n_partials) + ")");
    }
    ensure_bound();
    detail::current_backend().result_write_integrals(impl_->handle, N_rec, W_rec,
                                                     N_gen, W_gen, n_partials);
}

// ---------------------------------------------------------------------------
// write_mc_events
// ---------------------------------------------------------------------------

void write_mc_events(const std::string& path, const std::string& tree_name,
                     const std::string& tree_title,
                     const std::vector<std::string>& branches, int64_t n_events,
                     const double* momenta, const double* weights)
{
    if (n_events < 0) {
        throw RootIOError("rootio write_mc_events: n_events must be >= 0 (got " +
                          std::to_string(n_events) + ")");
    }
    if (branches.size() > static_cast<size_t>(std::numeric_limits<int>::max())) {
        throw RootIOError("rootio write_mc_events: too many branches (" +
                          std::to_string(branches.size()) + ")");
    }
    if (n_events > 0 && momenta == nullptr) {
        throw RootIOError("rootio write_mc_events: null momenta for " +
                          std::to_string(n_events) + " events");
    }
    const std::string norm_path = detail::normalize_path(path);
    ensure_bound();
    detail::current_backend().write_mc_events(norm_path, tree_name, tree_title,
                                              branches, n_events, momenta, weights);
}

// ---------------------------------------------------------------------------
// TGenPhaseSpace
// ---------------------------------------------------------------------------

struct TGenPhaseSpace::Impl {
    uint64_t handle = 0;
    mutable double wtmax = 0.0;
    mutable bool have_wtmax = false;
};

TGenPhaseSpace::TGenPhaseSpace() : impl_(std::make_unique<Impl>()) {}

TGenPhaseSpace::~TGenPhaseSpace()
{
    destroy();
}

TGenPhaseSpace::TGenPhaseSpace(TGenPhaseSpace&& other) noexcept = default;

TGenPhaseSpace& TGenPhaseSpace::operator=(TGenPhaseSpace&& other) noexcept
{
    if (this == &other) return *this;
    destroy();
    impl_ = std::move(other.impl_);
    return *this;
}

void TGenPhaseSpace::create(double mother_mass,
                            const std::vector<double>& daughter_masses,
                            uint64_t seed)
{
    if (!impl_) {
        throw RootIOError("rootio tgen: create() called on a moved-from "
                          "TGenPhaseSpace");
    }
    if (impl_->handle != 0) {
        throw RootIOError("rootio tgen: already created (call destroy() first)");
    }
    ensure_bound();
    const uint64_t h = detail::current_backend().tgen_create(mother_mass,
                                                             daughter_masses, seed);
    if (h == 0) {
        throw RootIOError("rootio tgen: backend returned null handle");
    }
    impl_->handle = h;
    impl_->have_wtmax = false;
    impl_->wtmax = 0.0;
    try {
        // weight_max 在 create 时查询一次并缓存在 facade（与 TGenPhaseSpaceSource
        // 的 weightMax 缓存语义一致）；后续 weight_max() 不再触发 RPC。
        impl_->wtmax = detail::current_backend().tgen_weight_max(h);
        impl_->have_wtmax = true;
    } catch (...) {
        // create 成功但 weight_max 查询失败：尽力释放句柄，不泄漏 helper 侧资源。
        impl_->handle = 0;
        impl_->have_wtmax = false;
        try {
            detail::current_backend().tgen_destroy(h);
        } catch (...) {
        }
        throw;
    }
}

void TGenPhaseSpace::set_seed(uint64_t seed)
{
    if (!is_open()) {
        throw RootIOError("rootio tgen: set_seed() called while not created");
    }
    ensure_bound();
    detail::current_backend().tgen_set_seed(impl_->handle, seed);
}

double TGenPhaseSpace::weight_max() const
{
    if (!impl_ || impl_->handle == 0) {
        throw RootIOError("rootio tgen: weight_max() called while not created");
    }
    if (!impl_->have_wtmax) {
        // 正常路径 create() 已缓存；这里兜底（例如未来新增不查 weight_max 的构造）。
        ensure_bound();
        const double wm = detail::current_backend().tgen_weight_max(impl_->handle);
        impl_->wtmax = wm;
        impl_->have_wtmax = true;
    }
    return impl_->wtmax;
}

void TGenPhaseSpace::generate(int64_t n_events, double* out_momenta,
                              double* out_base_weights, int64_t* out_trials)
{
    if (!is_open()) {
        throw RootIOError("rootio tgen: generate() called while not created");
    }
    if (n_events < 0) {
        throw RootIOError("rootio tgen: generate() n_events must be >= 0 (got " +
                          std::to_string(n_events) + ")");
    }
    if (n_events > 0) {
        if (out_momenta == nullptr) {
            throw RootIOError("rootio tgen: generate() null out_momenta for " +
                              std::to_string(n_events) + " events");
        }
        if (out_base_weights == nullptr) {
            throw RootIOError("rootio tgen: generate() null out_base_weights for " +
                              std::to_string(n_events) + " events");
        }
        if (out_trials == nullptr) {
            throw RootIOError("rootio tgen: generate() null out_trials for " +
                              std::to_string(n_events) + " events");
        }
    }
    ensure_bound();
    // 错误路径不在这里吞掉/改写诊断：调用方（TGenPhaseSpaceSource）在 catch 中
    // 调 diagnostics() 新鲜回读 backend；helper 已死时 diagnostics() 会抛错。
    detail::current_backend().tgen_generate(impl_->handle, n_events, out_momenta,
                                            out_base_weights, out_trials);
}

TGenDiagnostics TGenPhaseSpace::diagnostics() const
{
    if (!impl_ || impl_->handle == 0) {
        throw RootIOError("rootio tgen: diagnostics() called while not created");
    }
    ensure_bound();
    return detail::current_backend().tgen_diagnostics(impl_->handle);
}

void TGenPhaseSpace::destroy() noexcept
{
    if (!impl_ || impl_->handle == 0) return;
    const uint64_t h = impl_->handle;
    impl_->handle = 0;
    impl_->have_wtmax = false;
    impl_->wtmax = 0.0;
    try {
        detail::current_backend().tgen_destroy(h);
    } catch (...) {
        // destroy 是 noexcept；helper 已死时 backend 会抛错，这里吞掉。
    }
}

bool TGenPhaseSpace::is_open() const noexcept
{
    return impl_ && impl_->handle != 0;
}

}  // namespace ctpwa::rootio
