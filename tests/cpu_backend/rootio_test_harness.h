// tests/cpu_backend/rootio_test_harness.h — 纯 C++ 测试 harness：runtime CLI → helper → bind
//
// 用途：让不链接 ROOT / Python / torch 的纯 host C++ 测试（如 test_result_writer）
// 在**默认 helper** 模式下跑通 rootio：
//   1. 调独立 runtime CLI：`<python> ctpwa/rootio_runtime.py --ensure --format tsv
//      --mode helper --parent-pid <getpid()>`，解析 key<TAB>value 得到 so_path /
//      root_prefix / root_libdir / root_version / abi_version / helper_path；
//   2. 用干净环境启动最小 helper：`ctpwa-rootio-helper --rootio-so <so>
//      --parent-pid <getpid()> --uds <short-path> --log-file <log>`；
//   3. 等待 UDS socket 出现后 `ctpwa::rootio::bind(BuildDescriptor)`（backend="helper",
//      endpoint="uds:<path>"）；之后 RootResultWriter / Reader 等 facade 即正常工作；
//   4. 析构时 kill/wait helper 并 unlink socket（进程内创建 + 清理，socket 很短）。
//
// 不 include ROOT/Python/torch；只依赖 POSIX + rootio facade 头。
// 纯 C++ 测试（以及测试失败时的调试）可复用本 header。
//
// 环境变量：
//   CTPWA_PYTHON_EXE    Python 解释器（默认 python3）
//   CTPWA_ROOTIO_RUNTIME  runtime 脚本路径（默认 <repo>/ctpwa/rootio_runtime.py）
//   CTPWA_ROOTIO_CACHE  rootio 缓存目录（默认 <repo>/build/rootio_cache）
//   CTPWA_ROOTIO_TEST_WORKDIR  日志/临时文件目录（默认 $TMPDIR 或 /tmp）
//   CTPWA_ROOTIO_TEST_SOCKDIR  UDS 目录（默认 /tmp；路径需短）
//   CTPWA_ROOTIO_HELPER  helper 二进制（优先传给 runtime，或直接使用）
#pragma once

#include <rootio/RootIO.h>

#include <cerrno>
#include <chrono>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <map>
#include <poll.h>
#include <signal.h>
#include <sstream>
#include <stdexcept>
#include <string>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>
#include <vector>

namespace ctpwa::rootio::test {

inline std::string env_or_empty(const char* name)
{
    const char* v = std::getenv(name);
    return v ? std::string(v) : std::string();
}

inline void set_env_force(const char* name, const std::string& value)
{
    if (value.empty())
        ::unsetenv(name);
    else
        ::setenv(name, value.c_str(), 1);
}

inline std::string devnull_or_tmpdir()
{
    std::string t = env_or_empty("TMPDIR");
    return t.empty() ? std::string("/tmp") : t;
}

inline bool path_exists(const std::string& p)
{
    struct stat st {};
    return ::stat(p.c_str(), &st) == 0;
}

inline bool path_is_file(const std::string& p)
{
    struct stat st {};
    if (::stat(p.c_str(), &st) != 0) return false;
    return S_ISREG(st.st_mode);
}

inline void mkdir_p(const std::string& dir)
{
    if (dir.empty()) return;
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    // 忽略已存在；失败时调用方会在后续 open 时看到具体错误。
}

inline std::string read_file_tail(const std::string& path, size_t max_bytes = 8192)
{
    std::ifstream in(path, std::ios::binary);
    if (!in) return "";
    in.seekg(0, std::ios::end);
    std::streamoff sz = in.tellg();
    if (sz <= 0) return "";
    const size_t want = static_cast<size_t>(sz) < max_bytes ? static_cast<size_t>(sz) : max_bytes;
    in.seekg(static_cast<std::streamoff>(sz - static_cast<std::streamoff>(want)), std::ios::beg);
    std::string out(want, '\0');
    in.read(out.data(), static_cast<std::streamsize>(want));
    out.resize(static_cast<size_t>(in.gcount()));
    return out;
}

inline std::string trim_copy(const std::string& s)
{
    size_t a = 0, b = s.size();
    while (a < b && (s[a] == ' ' || s[a] == '\t' || s[a] == '\r' || s[a] == '\n')) ++a;
    while (b > a && (s[b - 1] == ' ' || s[b - 1] == '\t' || s[b - 1] == '\r' || s[b - 1] == '\n')) --b;
    return s.substr(a, b - a);
}

inline std::string resolve_program(const std::string& name, const std::string& repo_root)
{
    if (name.empty()) return name;
    if (name.find('/') != std::string::npos) {
        std::error_code ec;
        std::filesystem::path p = std::filesystem::absolute(name, ec);
        return ec ? name : p.lexically_normal().string();
    }
    const std::string path = env_or_empty("PATH");
    std::string::size_type start = 0;
    while (start <= path.size()) {
        std::string::size_type end = path.find(':', start);
        if (end == std::string::npos) end = path.size();
        std::string dir = path.substr(start, end - start);
        if (dir.empty()) dir = ".";
        std::string cand = dir + "/" + name;
        if (path_is_file(cand))
            return std::filesystem::absolute(cand).lexically_normal().string();
        if (end == path.size()) break;
        start = end + 1;
    }
    if (!repo_root.empty()) {
        std::string cand = repo_root + "/" + name;
        if (path_is_file(cand))
            return std::filesystem::absolute(cand).lexically_normal().string();
    }
    return name;
}

inline std::string quote_join(const std::vector<std::string>& argv)
{
    std::string s;
    for (size_t i = 0; i < argv.size(); ++i) {
        if (i) s += ' ';
        s += argv[i];
    }
    return s;
}

struct ProcessResult {
    int exit_code = -1;
    int term_signal = 0;
    bool timed_out = false;
    std::string out;
    std::string err;
};

// fork + exec + 捕获 stdout/stderr（带超时；超时 SIGKILL）。envp 为空则继承父环境。
inline ProcessResult run_capture(const std::vector<std::string>& argv,
                                 const std::vector<std::string>& envp,
                                 int timeout_sec)
{
    ProcessResult res;
    if (argv.empty()) throw std::runtime_error("run_capture: empty argv");

    int out_pipe[2] = {-1, -1};
    int err_pipe[2] = {-1, -1};
    if (::pipe(out_pipe) != 0 || ::pipe(err_pipe) != 0) {
        int e = errno;
        if (out_pipe[0] >= 0) { ::close(out_pipe[0]); ::close(out_pipe[1]); }
        throw std::runtime_error(std::string("run_capture: pipe failed: ") + std::strerror(e));
    }

    pid_t pid = ::fork();
    if (pid < 0) {
        int e = errno;
        ::close(out_pipe[0]); ::close(out_pipe[1]);
        ::close(err_pipe[0]); ::close(err_pipe[1]);
        throw std::runtime_error(std::string("run_capture: fork failed: ") + std::strerror(e));
    }
    if (pid == 0) {
        // child
        ::dup2(out_pipe[1], STDOUT_FILENO);
        ::dup2(err_pipe[1], STDERR_FILENO);
        ::close(out_pipe[0]); ::close(out_pipe[1]);
        ::close(err_pipe[0]); ::close(err_pipe[1]);
        std::vector<char*> cargv;
        cargv.reserve(argv.size() + 1);
        for (const auto& a : argv) cargv.push_back(const_cast<char*>(a.c_str()));
        cargv.push_back(nullptr);
        if (envp.empty()) {
            ::execvp(cargv[0], cargv.data());
        } else {
            std::vector<char*> cenv;
            cenv.reserve(envp.size() + 1);
            for (const auto& e : envp) cenv.push_back(const_cast<char*>(e.c_str()));
            cenv.push_back(nullptr);
            // 用 execve：envp 已是完整环境（不再继承父环境）。
            ::execve(cargv[0], cargv.data(), cenv.data());
        }
        std::fprintf(stderr, "exec '%s' failed: %s\n", argv[0].c_str(), std::strerror(errno));
        ::_exit(127);
    }

    ::close(out_pipe[1]);
    ::close(err_pipe[1]);
    ::fcntl(out_pipe[0], F_SETFL, O_NONBLOCK);
    ::fcntl(err_pipe[0], F_SETFL, O_NONBLOCK);

    const auto deadline = std::chrono::steady_clock::now() +
                          std::chrono::seconds(timeout_sec > 0 ? timeout_sec : 300);
    bool out_open = true, err_open = true;
    bool child_done = false;
    int status = 0;
    auto drain = [](int fd, std::string& dst, bool& open) {
        char buf[8192];
        for (;;) {
            ssize_t n = ::read(fd, buf, sizeof(buf));
            if (n > 0) {
                dst.append(buf, static_cast<size_t>(n));
            } else if (n == 0) {
                open = false;
                return;
            } else {
                if (errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR) return;
                open = false;
                return;
            }
        }
    };
    while (out_open || err_open || !child_done) {
        if (out_open) drain(out_pipe[0], res.out, out_open);
        if (err_open) drain(err_pipe[0], res.err, err_open);
        if (!child_done) {
            pid_t w = ::waitpid(pid, &status, WNOHANG);
            if (w == pid) child_done = true;
        }
        if (child_done && !out_open && !err_open) break;
        if (std::chrono::steady_clock::now() >= deadline) {
            res.timed_out = true;
            ::kill(pid, SIGKILL);
            break;
        }
        ::poll(nullptr, 0, 20);
    }
    if (!child_done) {
        if (::waitpid(pid, &status, 0) < 0) status = 0;
    }
    if (out_open) drain(out_pipe[0], res.out, out_open);
    ::close(out_pipe[0]);
    if (err_open) drain(err_pipe[0], res.err, err_open);
    ::close(err_pipe[0]);
    if (WIFEXITED(status)) res.exit_code = WEXITSTATUS(status);
    if (WIFSIGNALED(status)) res.term_signal = WTERMSIG(status);
    return res;
}

struct HarnessOptions {
    std::string repo_root;      // 可选；默认从 runtime 路径推导
    std::string runtime_path;   // 可选；默认 env CTPWA_ROOTIO_RUNTIME 或 <repo>/ctpwa/rootio_runtime.py
    std::string python_exe;     // 可选；默认 env CTPWA_PYTHON_EXE 或 python3
    std::string cache_dir;      // 可选；默认 env CTPWA_ROOTIO_CACHE 或 <repo>/build/rootio_cache
    std::string work_dir;       // 日志目录；默认 env CTPWA_ROOTIO_TEST_WORKDIR 或 $TMPDIR 或 /tmp
    std::string sock_dir;       // UDS 目录；默认 env CTPWA_ROOTIO_TEST_SOCKDIR 或 /tmp
    int ensure_timeout_sec = 600;
    int helper_connect_timeout_sec = 30;
};

// 默认 helper 模式下的一次性 harness：runtime CLI --ensure → 启动 helper → bind(desc)。
class RootIOHarness {
public:
    explicit RootIOHarness(HarnessOptions opts = {}) : opt_(std::move(opts)) {}
    RootIOHarness(const RootIOHarness&) = delete;
    RootIOHarness& operator=(const RootIOHarness&) = delete;

    ~RootIOHarness() { stop(); }

    void start()
    {
        if (started_) return;
        resolve_options();
        mkdir_p(opt_.work_dir);
        mkdir_p(opt_.sock_dir);
        mkdir_p(opt_.cache_dir);
        // 子进程（runtime CLI）默认继承父 env；确保未设置的 cache 指向可写仓库内目录。
        if (env_or_empty("CTPWA_ROOTIO_CACHE").empty())
            set_env_force("CTPWA_ROOTIO_CACHE", opt_.cache_dir);

        log_path_ = opt_.work_dir + "/ctpwa-rio-" + std::to_string(::getpid()) + ".log";
        // UDS 路径需短（sun_path ~108B）；默认 /tmp/ctpwa-rio-<pid>.sock。
        std::string sockdir = opt_.sock_dir;
        if (sockdir.size() > 64) sockdir = devnull_or_tmpdir();
        uds_path_ = sockdir + "/ctpwa-rio-" + std::to_string(::getpid()) + ".sock";
        ::unlink(uds_path_.c_str());
        ::unlink(log_path_.c_str());

        ensure_rootio();
        spawn_helper();
        wait_for_socket();
        bind_descriptor();
        started_ = true;
    }

    void stop() noexcept
    {
        if (helper_pid_ > 0) {
            ::kill(helper_pid_, SIGTERM);
            bool reaped = false;
            for (int i = 0; i < 100; ++i) {
                int st = 0;
                pid_t w = ::waitpid(helper_pid_, &st, WNOHANG);
                if (w == helper_pid_) { reaped = true; break; }
                if (w < 0) { reaped = true; break; }
                ::poll(nullptr, 0, 20);
            }
            if (!reaped) {
                ::kill(helper_pid_, SIGKILL);
                int st = 0;
                ::waitpid(helper_pid_, &st, 0);
            }
            helper_pid_ = -1;
        }
        if (!uds_path_.empty()) {
            ::unlink(uds_path_.c_str());
        }
    }

    const std::string& so_path() const { return desc_.so_path; }
    const std::string& root_prefix() const { return desc_.root_prefix; }
    const std::string& root_libdir() const { return desc_.root_libdir; }
    const std::string& root_version() const { return desc_.root_version; }
    const std::string& abi_version() const { return desc_.abi_version; }
    const std::string& helper_path() const { return helper_path_; }
    const std::string& helper_log() const { return log_path_; }
    const std::string& uds_path() const { return uds_path_; }
    const ctpwa::rootio::BuildDescriptor& descriptor() const { return desc_; }
    bool started() const { return started_; }

private:
    void resolve_options()
    {
        if (opt_.python_exe.empty())
            opt_.python_exe = env_or_empty("CTPWA_PYTHON_EXE");
        if (opt_.python_exe.empty()) opt_.python_exe = "python3";

        if (opt_.runtime_path.empty())
            opt_.runtime_path = env_or_empty("CTPWA_ROOTIO_RUNTIME");
        if (opt_.runtime_path.empty() && !opt_.repo_root.empty())
            opt_.runtime_path = opt_.repo_root + "/ctpwa/rootio_runtime.py";
        if (opt_.runtime_path.empty())
            opt_.runtime_path = "ctpwa/rootio_runtime.py";
        // 规范化为绝对路径，便于 runtime 子进程在任意 cwd 下工作。
        std::error_code ec;
        std::filesystem::path rp = std::filesystem::absolute(opt_.runtime_path, ec);
        if (!ec) opt_.runtime_path = rp.lexically_normal().string();

        if (opt_.repo_root.empty()) {
            std::filesystem::path p(opt_.runtime_path);
            if (p.filename() == "rootio_runtime.py" &&
                p.parent_path().filename() == "ctpwa") {
                opt_.repo_root = p.parent_path().parent_path().string();
            }
        }
        if (opt_.repo_root.empty()) opt_.repo_root = ".";

        if (opt_.cache_dir.empty())
            opt_.cache_dir = env_or_empty("CTPWA_ROOTIO_CACHE");
        if (opt_.cache_dir.empty())
            opt_.cache_dir = opt_.repo_root + "/build/rootio_cache";
        {
            std::error_code ec2;
            std::filesystem::path cp = std::filesystem::absolute(opt_.cache_dir, ec2);
            if (!ec2) opt_.cache_dir = cp.lexically_normal().string();
        }

        if (opt_.work_dir.empty())
            opt_.work_dir = env_or_empty("CTPWA_ROOTIO_TEST_WORKDIR");
        if (opt_.work_dir.empty()) opt_.work_dir = devnull_or_tmpdir();
        if (opt_.sock_dir.empty())
            opt_.sock_dir = env_or_empty("CTPWA_ROOTIO_TEST_SOCKDIR");
        if (opt_.sock_dir.empty()) opt_.sock_dir = devnull_or_tmpdir();
    }

    void ensure_rootio()
    {
        std::vector<std::string> argv = {
            opt_.python_exe, opt_.runtime_path,
            "--ensure", "--format", "tsv", "--mode", "helper",
            "--parent-pid", std::to_string(static_cast<long long>(::getpid())),
        };
        ProcessResult r = run_capture(argv, {}, opt_.ensure_timeout_sec);
        if (r.timed_out) {
            throw std::runtime_error(
                "rootio runtime CLI --ensure timed out after " +
                std::to_string(opt_.ensure_timeout_sec) + "s: " + quote_join(argv));
        }
        if (r.exit_code != 0 || r.term_signal != 0) {
            std::string msg = "rootio runtime CLI --ensure failed (";
            msg += r.term_signal ? ("signal " + std::to_string(r.term_signal))
                                 : ("exit " + std::to_string(r.exit_code));
            msg += "): " + quote_join(argv);
            if (!r.err.empty()) msg += "\nstderr tail:\n" + r.err.substr(r.err.size() > 4096 ? r.err.size() - 4096 : 0);
            throw std::runtime_error(msg);
        }
        std::map<std::string, std::string> kv;
        std::istringstream in(r.out);
        std::string line;
        while (std::getline(in, line)) {
            line = trim_copy(line);
            if (line.empty()) continue;
            size_t tab = line.find('\t');
            if (tab == std::string::npos) continue;
            std::string k = trim_copy(line.substr(0, tab));
            std::string v = trim_copy(line.substr(tab + 1));
            if (!k.empty()) kv[k] = v;
        }
        auto need = [&](const std::string& k) -> std::string {
            auto it = kv.find(k);
            if (it == kv.end() || it->second.empty()) {
                std::string msg = "rootio runtime CLI --ensure TSV missing key '" + k + "'";
                msg += "\nstdout:\n" + r.out;
                if (!r.err.empty()) msg += "\nstderr tail:\n" + r.err.substr(r.err.size() > 4096 ? r.err.size() - 4096 : 0);
                throw std::runtime_error(msg);
            }
            return it->second;
        };
        desc_ = ctpwa::rootio::BuildDescriptor{};
        desc_.so_path = need("so_path");
        if (!desc_.so_path.empty() && desc_.so_path[0] != '/') {
            std::error_code ec;
            auto ap = std::filesystem::absolute(desc_.so_path, ec);
            if (!ec) desc_.so_path = ap.lexically_normal().string();
        }
        desc_.root_prefix = need("root_prefix");
        desc_.root_libdir = need("root_libdir");
        desc_.root_version = need("root_version");
        desc_.abi_version = need("abi_version");
        desc_.backend = "helper";
        desc_.protocol_version = 1;
        desc_.abi_major = 2;
        helper_path_ = resolve_program(need("helper_path"), opt_.repo_root);
        if (!path_is_file(helper_path_)) {
            throw std::runtime_error(
                "rootio runtime CLI returned helper_path that does not exist: '" +
                helper_path_ + "'");
        }
    }

    std::vector<std::string> clean_helper_env() const
    {
        std::vector<std::string> env;
        auto pass = [&](const char* name) {
            const char* v = std::getenv(name);
            if (v && *v) env.push_back(std::string(name) + "=" + v);
        };
        // 只有最小宿主变量 + 目标 ROOT 环境；显式不带 ROOT_INCLUDE_PATH / LD_PRELOAD。
        pass("PATH");
        pass("HOME");
        pass("TMPDIR");
        pass("LANG");
        pass("LC_ALL");
        env.push_back("ROOTSYS=" + desc_.root_prefix);
        env.push_back("LD_LIBRARY_PATH=" + desc_.root_libdir);
        // 允许测试通过环境变量覆盖帧上限/超时（负向测试用）。
        pass("CTPWA_ROOTIO_MAX_FRAME_BYTES");
        pass("CTPWA_ROOTIO_IO_TIMEOUT");
        return env;
    }

    void spawn_helper()
    {
        std::vector<std::string> argv = {
            helper_path_,
            "--rootio-so", desc_.so_path,
            "--parent-pid", std::to_string(static_cast<long long>(::getpid())),
            "--uds", uds_path_,
            "--log-file", log_path_,
        };
        std::vector<std::string> env = clean_helper_env();

        pid_t pid = ::fork();
        if (pid < 0)
            throw std::runtime_error(std::string("harness: fork helper failed: ") + std::strerror(errno));
        if (pid == 0) {
            // 早期启动错误也写入同一日志（helper 后续会 append 自己的 stdout/stderr）。
            int lf = ::open(log_path_.c_str(), O_WRONLY | O_CREAT | O_APPEND, 0644);
            if (lf >= 0) {
                ::dup2(lf, STDOUT_FILENO);
                ::dup2(lf, STDERR_FILENO);
                if (lf > STDERR_FILENO) ::close(lf);
            }
            std::vector<char*> cargv;
            cargv.reserve(argv.size() + 1);
            for (const auto& a : argv) cargv.push_back(const_cast<char*>(a.c_str()));
            cargv.push_back(nullptr);
            std::vector<char*> cenv;
            cenv.reserve(env.size() + 1);
            for (const auto& e : env) cenv.push_back(const_cast<char*>(e.c_str()));
            cenv.push_back(nullptr);
            ::execve(cargv[0], cargv.data(), cenv.data());
            std::fprintf(stderr, "harness: exec helper '%s' failed: %s\n",
                         helper_path_.c_str(), std::strerror(errno));
            ::_exit(127);
        }
        helper_pid_ = pid;
    }

    void wait_for_socket()
    {
        const auto deadline = std::chrono::steady_clock::now() +
                              std::chrono::seconds(opt_.helper_connect_timeout_sec);
        for (;;) {
            if (path_exists(uds_path_)) return;
            int st = 0;
            pid_t w = ::waitpid(helper_pid_, &st, WNOHANG);
            if (w == helper_pid_) {
                helper_pid_ = -1;
                throw std::runtime_error(
                    "helper exited before creating UDS socket '" + uds_path_ +
                    "' (check --log-file)\nlog tail:\n" + read_file_tail(log_path_));
            }
            if (std::chrono::steady_clock::now() >= deadline) {
                throw std::runtime_error(
                    "timed out waiting for helper UDS socket '" + uds_path_ +
                    "'\nlog tail:\n" + read_file_tail(log_path_));
            }
            ::poll(nullptr, 0, 20);
        }
    }

    void bind_descriptor()
    {
        desc_.endpoint = "uds:" + uds_path_;
        desc_.helper_log = log_path_;
        try {
            ctpwa::rootio::bind(desc_);
            ctpwa::rootio::ensure_bound();
        } catch (const std::exception& e) {
            throw std::runtime_error(
                std::string("harness: ctpwa::rootio::bind(helper) failed: ") + e.what() +
                "\nhelper log tail:\n" + read_file_tail(log_path_));
        }
        if (!ctpwa::rootio::is_bound()) {
            throw std::runtime_error("harness: rootio facade still unbound after bind()");
        }
    }

    HarnessOptions opt_;
    ctpwa::rootio::BuildDescriptor desc_;
    std::string helper_path_;
    std::string log_path_;
    std::string uds_path_;
    pid_t helper_pid_ = -1;
    bool started_ = false;
};

}  // namespace ctpwa::rootio::test
