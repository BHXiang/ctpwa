/* src/rootio/helper_main.cpp — ctpwa-rootio-helper：rootio RPC 常驻 helper 进程
 *
 * 设计（doc/MAIN_PROGRAM_ROOTIO_REDESIGN.md §6.1 / §7.4，CONTRACT §3）：
 *   - 最小 C++17 + POSIX 可执行：不链接 ROOT / Python / torch / 编译器，不编译 rootio；
 *     只 dlopen launcher 传入的 --rootio-so，并 dlsym rootio v2 C ABI（rootio_abi.h）。
 *   - 传输：--fd <n>（launcher 已 socketpair 并传入子端 fd）或 --uds <path>
 *     （helper bind()+listen()+accept()；路径已存在必须报错，不静默复用 stale socket）。
 *   - 协议：include/rootio/RootIOProtocol.h（32B header + chunking + payload 编解码）。
 *     首帧必须是 HELLO；HELLO 通过前拒绝一切业务命令；响应 payload 一律 i32 rc + str err。
 *   - 孤儿回收：启动早期 prctl(PR_SET_PDEATHSIG, SIGKILL) + getppid()==expected parent；
 *     主循环同时监听 socket EOF（父进程消失/关闭连接即退出）。
 *   - 句柄：reader/result/tgen 用 uint64 整数 ID（各自从 1 开始）映射到 rootio 原始句柄；
 *     close/destroy 先调用 C ABI，再从表里删除（即使 rc != 0）。
 *   - 日志：--log-file 以 append 方式重定向 stdout+stderr；所有诊断写 stderr。
 *   - 退出：EOF/SIGTERM/SIGINT/SHUTDOWN 时清理全部句柄、关闭连接、unlink UDS 路径；
 *     不 dlclose(rootio)（ROOT/Cling 全局析构顺序不可控，由 OS 回收）。
 *
 * 编译（不需要 ROOT）：
 *   g++ -std=c++17 -O2 -pthread -Iinclude src/rootio/helper_main.cpp -o ctpwa-rootio-helper -ldl
 *
 * CLI：
 *   ctpwa-rootio-helper --rootio-so <abs> --parent-pid <pid>
 *                       (--fd <n> | --uds <path>)
 *                       [--log-file <path>] [--max-frame-bytes <n>] [--io-timeout <sec>]
 *   ctpwa-rootio-helper --self-check --rootio-so <abs> [--expect-version <v>]
 *                       [--root-libdir <dir>]
 *       （一次性干净环境产物自检；不经过宿主 Python，输出单行 JSON；供 runtime
 *        默认 helper 模式 / 外部 rootio.so 准入使用，见 §7.1/§7.6）
 */
#include <rootio/RootIOProtocol.h>
#include <rootio/rootio_abi.h>

#include <dlfcn.h>
#include <fcntl.h>
#include <poll.h>
#include <signal.h>
#include <sys/prctl.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/un.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <limits>
#include <string>
#include <unordered_map>
#include <vector>

namespace proto = ctpwa::rootio::proto;

namespace {

constexpr size_t kErrCap = 4096;
/* 单次请求导致的辅助缓冲区上限（防止不可信 count/n_events 触发巨量分配）。 */
constexpr uint64_t kMaxAllocBytes = 2ULL * 1024ULL * 1024ULL * 1024ULL;

volatile sig_atomic_t g_stop_signal = 0;
int g_wake_fd = -1;

void on_stop_signal(int sig)
{
    g_stop_signal = sig;
    if (g_wake_fd >= 0) {
        ::shutdown(g_wake_fd, SHUT_RDWR);
    }
}

void log_line(const char* fmt, ...)
{
    char msg[2048];
    va_list ap;
    va_start(ap, fmt);
    std::vsnprintf(msg, sizeof(msg), fmt, ap);
    va_end(ap);
    char ts[64];
    const std::time_t now = std::time(nullptr);
    struct tm tmv {};
    if (::localtime_r(&now, &tmv) != nullptr) {
        std::strftime(ts, sizeof(ts), "%Y-%m-%dT%H:%M:%S", &tmv);
    } else {
        std::snprintf(ts, sizeof(ts), "?");
    }
    std::fprintf(stderr, "[ctpwa-rootio-helper %ld %s] %s\n",
                 static_cast<long>(::getpid()), ts, msg);
    std::fflush(stderr);
}

struct Options {
    std::string rootio_so;
    long parent_pid = -1;
    bool use_fd = false;
    int fd = -1;
    bool use_uds = false;
    std::string uds_path;
    std::string log_file;
    uint64_t max_frame_bytes = proto::kDefaultMaxFrameBytes;
    double io_timeout_sec = static_cast<double>(proto::kDefaultIoTimeoutSec);
    /* 一次性自检模式：不启动 RPC 服务、不需要 parent/fd/uds。 */
    bool self_check = false;
    std::string expect_version;
    std::string root_libdir;
};

void print_usage(FILE* out)
{
    std::fprintf(out,
        "usage: ctpwa-rootio-helper --rootio-so <abs> --parent-pid <pid> "
        "(--fd <n> | --uds <path>)\n"
        "                           [--log-file <path>] "
        "[--max-frame-bytes <n>] [--io-timeout <sec>]\n"
        "       ctpwa-rootio-helper --self-check --rootio-so <abs>\n"
        "                           [--expect-version <ver>] "
        "[--root-libdir <dir>]\n"
        "\n"
        "Rootio RPC helper daemon (CTPWA rootio v2). Loads the rootio C ABI shared\n"
        "object given by --rootio-so (built beforehand by ctpwa-rootio-runtime) and\n"
        "serves the binary protocol from include/rootio/RootIOProtocol.h over the\n"
        "inherited fd or a unix domain socket.\n"
        "\n"
        "--self-check runs a one-shot clean-environment artifact admission check\n"
        "(dlopen + ABI/version/libCore checks + rootio_check + minimal TLV/weight\n"
        "roundtrip) and prints a single JSON line; it never loads host Python.\n");
}

bool parse_u64(const char* s, uint64_t* out)
{
    if (s == nullptr || *s == '\0') return false;
    errno = 0;
    char* end = nullptr;
    const unsigned long long v = std::strtoull(s, &end, 10);
    if (errno != 0 || end == s || *end != '\0') return false;
    *out = static_cast<uint64_t>(v);
    return true;
}

bool parse_long(const char* s, long* out)
{
    if (s == nullptr || *s == '\0') return false;
    errno = 0;
    char* end = nullptr;
    const long v = std::strtol(s, &end, 10);
    if (errno != 0 || end == s || *end != '\0') return false;
    *out = v;
    return true;
}

bool parse_double(const char* s, double* out)
{
    if (s == nullptr || *s == '\0') return false;
    errno = 0;
    char* end = nullptr;
    const double v = std::strtod(s, &end);
    if (errno != 0 || end == s || *end != '\0') return false;
    *out = v;
    return true;
}

/* 解析 argv；返回 0 成功，2 用法错误（已打印原因），-1 表示 --help/--version 已处理。 */
int parse_args(int argc, char** argv, Options* opt)
{
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto need_value = [&](const char* name) -> const char* {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "ctpwa-rootio-helper: missing value for %s\n", name);
                return nullptr;
            }
            return argv[++i];
        };
        if (arg == "--help" || arg == "-h") {
            print_usage(stdout);
            return -1;
        }
        if (arg == "--version") {
            std::printf("ctpwa-rootio-helper 2.0 (rootio-abi/2.0 protocol %u)\n",
                        static_cast<unsigned>(proto::kProtocolVersion));
            return -1;
        }
        if (arg == "--rootio-so") {
            const char* v = need_value("--rootio-so");
            if (!v) return 2;
            opt->rootio_so = v;
        } else if (arg == "--parent-pid") {
            const char* v = need_value("--parent-pid");
            if (!v) return 2;
            long pid = 0;
            if (!parse_long(v, &pid) || pid <= 0) {
                std::fprintf(stderr, "ctpwa-rootio-helper: invalid --parent-pid '%s' "
                                     "(must be a positive pid)\n", v);
                return 2;
            }
            opt->parent_pid = pid;
        } else if (arg == "--fd") {
            const char* v = need_value("--fd");
            if (!v) return 2;
            long fd = -1;
            if (!parse_long(v, &fd) || fd < 0 || fd > 1000000) {
                std::fprintf(stderr, "ctpwa-rootio-helper: invalid --fd '%s'\n", v);
                return 2;
            }
            opt->use_fd = true;
            opt->fd = static_cast<int>(fd);
        } else if (arg == "--uds") {
            const char* v = need_value("--uds");
            if (!v) return 2;
            opt->use_uds = true;
            opt->uds_path = v;
        } else if (arg == "--log-file") {
            const char* v = need_value("--log-file");
            if (!v) return 2;
            opt->log_file = v;
        } else if (arg == "--max-frame-bytes") {
            const char* v = need_value("--max-frame-bytes");
            if (!v) return 2;
            uint64_t n = 0;
            if (!parse_u64(v, &n) || n == 0) {
                std::fprintf(stderr, "ctpwa-rootio-helper: invalid --max-frame-bytes '%s'\n", v);
                return 2;
            }
            opt->max_frame_bytes = n;
        } else if (arg == "--io-timeout") {
            const char* v = need_value("--io-timeout");
            if (!v) return 2;
            double t = 0.0;
            if (!parse_double(v, &t)) {
                std::fprintf(stderr, "ctpwa-rootio-helper: invalid --io-timeout '%s'\n", v);
                return 2;
            }
            opt->io_timeout_sec = t;
        } else if (arg == "--self-check") {
            opt->self_check = true;
        } else if (arg == "--expect-version") {
            const char* v = need_value("--expect-version");
            if (!v) return 2;
            opt->expect_version = v;
        } else if (arg == "--root-libdir") {
            const char* v = need_value("--root-libdir");
            if (!v) return 2;
            opt->root_libdir = v;
        } else {
            std::fprintf(stderr, "ctpwa-rootio-helper: unknown argument '%s'\n", arg.c_str());
            return 2;
        }
    }
    if (opt->rootio_so.empty()) {
        std::fprintf(stderr, "ctpwa-rootio-helper: --rootio-so is required\n");
        return 2;
    }
    if (opt->rootio_so[0] != '/') {
        std::fprintf(stderr, "ctpwa-rootio-helper: --rootio-so must be an absolute path: '%s'\n",
                     opt->rootio_so.c_str());
        return 2;
    }
    if (opt->self_check) return 0;
    if (opt->parent_pid <= 0) {
        std::fprintf(stderr, "ctpwa-rootio-helper: --parent-pid is required\n");
        return 2;
    }
    if (opt->use_fd == opt->use_uds) {
        std::fprintf(stderr, "ctpwa-rootio-helper: exactly one of --fd or --uds is required\n");
        return 2;
    }
    return 0;
}

bool redirect_log(const std::string& path, std::string* err, bool include_stdout = true)
{
    if (path.empty()) return true;
    const int fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_APPEND | O_CLOEXEC, 0644);
    if (fd < 0) {
        *err = "cannot open --log-file '" + path + "': " + std::strerror(errno);
        return false;
    }
    if (include_stdout) ::dup2(fd, STDOUT_FILENO);
    ::dup2(fd, STDERR_FILENO);
    if (fd > STDERR_FILENO) ::close(fd);
    return true;
}

/* 从环境变量读取默认值（CLI 优先）。 */
void apply_env_defaults(Options* opt)
{
    const char* mf = std::getenv("CTPWA_ROOTIO_MAX_FRAME_BYTES");
    uint64_t n = 0;
    if (mf != nullptr && parse_u64(mf, &n) && n > 0) opt->max_frame_bytes = n;
    const char* it = std::getenv("CTPWA_ROOTIO_IO_TIMEOUT");
    double t = 0.0;
    if (it != nullptr && parse_double(it, &t)) opt->io_timeout_sec = t;
}

std::string read_fd2_path()
{
    char buf[4096];
    const ssize_t n = ::readlink("/proc/self/fd/2", buf, sizeof(buf) - 1);
    if (n <= 0) return {};
    buf[n] = '\0';
    std::string p(buf, static_cast<size_t>(n));
    if (p.empty() || p[0] != '/' || p.rfind("/dev/", 0) == 0) return {};
    return p;
}

/* ---- rootio C ABI 函数表 ---- */

struct RootIOApi {
    const char* (*abi_version)() = nullptr;
    int (*abi_major)() = nullptr;
    const char* (*root_build_version)() = nullptr;
    const char* (*runtime_root_version)() = nullptr;
    int (*runtime_libcore_path)(char*, size_t, char*, size_t) = nullptr;
    int (*check)(char*, size_t) = nullptr;

    int (*reader_open)(const char*, const char*, rootio_reader**, char*, size_t) = nullptr;
    int (*reader_entries)(rootio_reader*, int64_t*, char*, size_t) = nullptr;
    int (*reader_read_tlv_block)(rootio_reader*, const char* const*, int, int64_t, int64_t,
                                 double*, char*, size_t) = nullptr;
    int (*reader_read_double)(rootio_reader*, const char*, int64_t, int64_t,
                              double*, char*, size_t) = nullptr;
    void (*reader_close)(rootio_reader**) = nullptr;

    int (*write_mc_events)(const char*, const char*, const char*, const char* const*, int,
                           int64_t, const double*, const double*, char*, size_t) = nullptr;

    int (*result_open)(const char*, const char*, rootio_result**, char*, size_t) = nullptr;
    int (*result_close)(rootio_result**, char*, size_t) = nullptr;
    int (*result_write_legends)(rootio_result*, const char* const*, int, char*, size_t) = nullptr;
    int (*result_write_saved_weight)(rootio_result*, const rootio_saved_weight*, char*, size_t) = nullptr;
    int (*result_write_axis_labels)(rootio_result*, const char*, const char*, const char*, char*, size_t) = nullptr;
    int (*result_write_hist1)(rootio_result*, const char*, const char*, int, double, double,
                              const double*, char*, size_t) = nullptr;
    int (*result_write_hist2)(rootio_result*, const char*, const char*, int, double, double,
                              int, double, double, const double*, char*, size_t) = nullptr;
    int (*result_write_matrix)(rootio_result*, const char*, int, const double*, char*, size_t) = nullptr;
    int (*result_write_integrals)(rootio_result*, double, double, double, double, int,
                                  char*, size_t) = nullptr;

    int (*tgen_create)(double, const double*, int, uint64_t, rootio_tgen**, char*, size_t) = nullptr;
    int (*tgen_set_seed)(rootio_tgen*, uint64_t, char*, size_t) = nullptr;
    int (*tgen_weight_max)(rootio_tgen*, double*, char*, size_t) = nullptr;
    int (*tgen_generate)(rootio_tgen*, int64_t, double*, double*, int64_t*, char*, size_t) = nullptr;
    int (*tgen_diagnostics)(const rootio_tgen*, int*, int*, uint64_t*, char*, size_t) = nullptr;
    void (*tgen_destroy)(rootio_tgen**) = nullptr;
};

template <typename Fn>
bool load_sym(void* lib, const char* name, Fn* out, std::string* missing)
{
    static_assert(sizeof(Fn) == sizeof(void*), "function pointer size mismatch");
    void* sym = ::dlsym(lib, name);
    if (sym == nullptr) {
        if (!missing->empty()) missing->append(", ");
        missing->append(name);
        return false;
    }
    std::memcpy(reinterpret_cast<void*>(out), &sym, sizeof(Fn));
    return true;
}

bool load_api(void* lib, RootIOApi* api, std::string* missing)
{
#define LOAD_FIELD(field, symname) load_sym(lib, symname, &api->field, missing)
    bool ok = true;
    ok &= LOAD_FIELD(abi_version, "rootio_abi_version");
    ok &= LOAD_FIELD(abi_major, "rootio_abi_major");
    ok &= LOAD_FIELD(root_build_version, "rootio_root_build_version");
    ok &= LOAD_FIELD(runtime_root_version, "rootio_runtime_root_version");
    ok &= LOAD_FIELD(runtime_libcore_path, "rootio_runtime_libcore_path");
    ok &= LOAD_FIELD(check, "rootio_check");
    ok &= LOAD_FIELD(reader_open, "rootio_reader_open");
    ok &= LOAD_FIELD(reader_entries, "rootio_reader_entries");
    ok &= LOAD_FIELD(reader_read_tlv_block, "rootio_reader_read_tlv_block");
    ok &= LOAD_FIELD(reader_read_double, "rootio_reader_read_double");
    ok &= LOAD_FIELD(reader_close, "rootio_reader_close");
    ok &= LOAD_FIELD(write_mc_events, "rootio_write_mc_events");
    ok &= LOAD_FIELD(result_open, "rootio_result_open");
    ok &= LOAD_FIELD(result_close, "rootio_result_close");
    ok &= LOAD_FIELD(result_write_legends, "rootio_result_write_legends");
    ok &= LOAD_FIELD(result_write_saved_weight, "rootio_result_write_saved_weight");
    ok &= LOAD_FIELD(result_write_axis_labels, "rootio_result_write_axis_labels");
    ok &= LOAD_FIELD(result_write_hist1, "rootio_result_write_hist1");
    ok &= LOAD_FIELD(result_write_hist2, "rootio_result_write_hist2");
    ok &= LOAD_FIELD(result_write_matrix, "rootio_result_write_matrix");
    ok &= LOAD_FIELD(result_write_integrals, "rootio_result_write_integrals");
    ok &= LOAD_FIELD(tgen_create, "rootio_tgen_create");
    ok &= LOAD_FIELD(tgen_set_seed, "rootio_tgen_set_seed");
    ok &= LOAD_FIELD(tgen_weight_max, "rootio_tgen_weight_max");
    ok &= LOAD_FIELD(tgen_generate, "rootio_tgen_generate");
    ok &= LOAD_FIELD(tgen_diagnostics, "rootio_tgen_diagnostics");
    ok &= LOAD_FIELD(tgen_destroy, "rootio_tgen_destroy");
#undef LOAD_FIELD
    return ok;
}

/* ---------------------------------------------------------------------------
 * 一次性干净环境产物自检（--self-check）
 *
 * 为什么放在 helper 里而不是宿主 Python：
 *   conda 的 python3 可执行文件带旧式 DT_RPATH=$ORIGIN/../lib，会传递给间接依赖
 *   并抢在 LD_LIBRARY_PATH / 目标 ROOT 的 RPATH 之前解析 libcrypto 等库；用它做
 *   “干净环境自检”会把“宿主 ROOT 与目标 ROOT 库栈不同”的正确构建误判为坏缓存
 *   （P0）。helper 是纯 C++ 最小进程（无 Python RPATH），与真正运行 rootio 的进程
 *   一致；因此默认 helper 模式的产物准入自检统一由 helper --self-check 完成。
 * ------------------------------------------------------------------------- */

struct SelfCheckReport {
    bool ok = false;
    bool dlopen_ok = false;
    bool minimal_io_checked = false;
    bool minimal_io_ok = false;
    int abi_major = 0;
    std::string abi_version;
    std::string root_build_version;
    std::string root_runtime_version;
    std::string libcore_path;
    std::vector<std::string> failures;
    std::vector<std::string> io_errors;
    std::string error;
    double elapsed_seconds = 0.0;
};

std::string selfcheck_env_or_empty(const char* name)
{
    const char* v = std::getenv(name);
    return v != nullptr ? std::string(v) : std::string();
}

std::string json_escape(const std::string& s)
{
    std::string out;
    out.reserve(s.size() + 16);
    for (unsigned char c : s) {
        switch (c) {
        case '"': out += "\\\""; break;
        case '\\': out += "\\\\"; break;
        case '\b': out += "\\b"; break;
        case '\f': out += "\\f"; break;
        case '\n': out += "\\n"; break;
        case '\r': out += "\\r"; break;
        case '\t': out += "\\t"; break;
        default:
            if (c < 0x20) {
                char buf[8];
                std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
                out += buf;
            } else {
                out.push_back(static_cast<char>(c));
            }
        }
    }
    return out;
}

std::string json_string(const std::string& s)
{
    return "\"" + json_escape(s) + "\"";
}

std::string join_errors(const std::vector<std::string>& items)
{
    std::string s;
    for (size_t i = 0; i < items.size(); ++i) {
        if (i != 0) s += "; ";
        s += items[i];
    }
    return s;
}

bool path_is_under_dir(const std::string& file_path, const std::string& dir_path)
{
    if (file_path.empty() || dir_path.empty()) return false;
    char real_file[PATH_MAX];
    char real_dir[PATH_MAX];
    if (::realpath(file_path.c_str(), real_file) == nullptr) return false;
    if (::realpath(dir_path.c_str(), real_dir) == nullptr) return false;
    std::string parent(real_file);
    const size_t slash = parent.rfind('/');
    if (slash == std::string::npos) return false;
    parent = (slash == 0) ? std::string("/") : parent.substr(0, slash);
    std::string target(real_dir);
    while (target.size() > 1 && target.back() == '/') target.pop_back();
    return parent == target;
}

bool file_is_nonempty(const std::string& path)
{
    struct stat st {};
    return ::stat(path.c_str(), &st) == 0 && S_ISREG(st.st_mode) && st.st_size > 0;
}

/* 与 runtime Python _minimal_io_check 同口径：rootio_check 之后再验证
 * write_mc_events → reader entries/TLV/weight 的最小读写回环。 */
bool run_selfcheck_minimal_io(RootIOApi* api, std::vector<std::string>* errors)
{
    char err[kErrCap];
    err[0] = '\0';
    std::string base = selfcheck_env_or_empty("TMPDIR");
    if (base.empty()) base = "/tmp";
    while (base.size() > 1 && base.back() == '/') base.pop_back();
    std::string tmpl = base + "/ctpwa-rootio-selfcheck-XXXXXX";
    std::vector<char> tbuf(tmpl.begin(), tmpl.end());
    tbuf.push_back('\0');
    char* dir = ::mkdtemp(tbuf.data());
    if (dir == nullptr) {
        errors->push_back(std::string("cannot create self-check temp dir under '") + base +
                          "': " + std::strerror(errno));
        return false;
    }
    const std::string dir_s(dir);
    const std::string path = dir_s + "/rootio_selfcheck_mc.root";

    const char* branches[] = {"pi+", "pi-"};
    const int n_branches = 2;
    const int64_t n_events = 2;
    const double momenta[16] = {
        0.5, 0.1, 0.2, 0.3,
        0.4, -0.1, 0.0, 0.2,
        0.6, 0.2, 0.1, 0.4,
        0.45, -0.2, 0.1, 0.1,
    };
    const double weights[2] = {1.25, 2.5};

    int rc = api->write_mc_events(path.c_str(), "events", "ctpwa selfcheck",
                                  branches, n_branches, n_events, momenta, weights,
                                  err, sizeof(err));
    if (rc != 0) {
        errors->push_back("rootio_write_mc_events failed (rc=" + std::to_string(rc) +
                          "): " + (err[0] ? std::string(err) : std::string("(no message)")));
    } else if (!file_is_nonempty(path)) {
        errors->push_back("write_mc_events did not create a non-empty file: " + path);
    }

    if (!errors->empty()) {
        ::unlink(path.c_str());
        ::rmdir(dir_s.c_str());
        return false;
    }

    rootio_reader* handle = nullptr;
    err[0] = '\0';
    rc = api->reader_open(path.c_str(), "events", &handle, err, sizeof(err));
    if (rc != 0 || handle == nullptr) {
        errors->push_back("rootio_reader_open failed (rc=" + std::to_string(rc) +
                          "): " + (err[0] ? std::string(err) : std::string("(no message)")));
        ::unlink(path.c_str());
        ::rmdir(dir_s.c_str());
        return false;
    }

    constexpr double kTol = 1e-9;
    int64_t entries = 0;
    err[0] = '\0';
    rc = api->reader_entries(handle, &entries, err, sizeof(err));
    if (rc != 0 || entries != n_events) {
        errors->push_back("rootio_reader_entries: rc=" + std::to_string(rc) +
                          " entries=" + std::to_string(static_cast<long long>(entries)) +
                          " expected=" + std::to_string(static_cast<long long>(n_events)) +
                          (err[0] ? std::string(" ") + err : std::string()));
    }

    double out[16] = {0};
    err[0] = '\0';
    rc = api->reader_read_tlv_block(handle, branches, n_branches, 0, n_events,
                                    out, err, sizeof(err));
    if (rc != 0) {
        errors->push_back("rootio_reader_read_tlv_block failed (rc=" + std::to_string(rc) +
                          "): " + (err[0] ? std::string(err) : std::string("(no message)")));
    } else {
        bool mismatch = false;
        for (size_t i = 0; i < 16; ++i) {
            if (std::fabs(out[i] - momenta[i]) > kTol) {
                errors->push_back("TLV readback mismatch at index " + std::to_string(i) +
                                  ": got " + std::to_string(out[i]) +
                                  ", expected " + std::to_string(momenta[i]));
                mismatch = true;
                break;
            }
        }
        (void)mismatch;
    }

    double wout[2] = {0};
    err[0] = '\0';
    rc = api->reader_read_double(handle, "weight", 0, n_events, wout, err, sizeof(err));
    if (rc != 0) {
        errors->push_back("rootio_reader_read_double failed (rc=" + std::to_string(rc) +
                          "): " + (err[0] ? std::string(err) : std::string("(no message)")));
    } else {
        for (size_t i = 0; i < 2; ++i) {
            if (std::fabs(wout[i] - weights[i]) > kTol) {
                errors->push_back("weight readback mismatch at index " + std::to_string(i) +
                                  ": got " + std::to_string(wout[i]) +
                                  ", expected " + std::to_string(weights[i]));
                break;
            }
        }
    }

    api->reader_close(&handle);
    ::unlink(path.c_str());
    ::rmdir(dir_s.c_str());
    return errors->empty();
}

std::string render_selfcheck_json(const Options& opt, const SelfCheckReport& rep)
{
    const std::string root_prefix = selfcheck_env_or_empty("ROOTSYS");
    std::string out;
    out.reserve(1024 + rep.failures.size() * 128);
    out += "{";
    out += "\"ok\":" + std::string(rep.ok ? "true" : "false");
    out += ",\"mode\":\"self-check\",\"runner\":\"helper\"";
    out += ",\"so_path\":" + json_string(opt.rootio_so);
    out += ",\"expect_version\":" + json_string(opt.expect_version);
    out += ",\"expect_abi_version\":" + json_string(ROOTIO_ABI_VERSION);
    out += ",\"root_prefix\":" + json_string(root_prefix);
    out += ",\"root_libdir\":" + json_string(opt.root_libdir);
    out += ",\"dlopen\":" + std::string(rep.dlopen_ok ? "true" : "false");
    out += ",\"abi_version\":" + json_string(rep.abi_version);
    out += ",\"abi_major\":" + std::to_string(rep.abi_major);
    out += ",\"root_build_version\":" + json_string(rep.root_build_version);
    out += ",\"root_runtime_version\":" + json_string(rep.root_runtime_version);
    out += ",\"libcore_path\":" + json_string(rep.libcore_path);
    out += ",\"checks\":{\"minimal_io\":{\"ok\":";
    out += rep.minimal_io_ok ? "true" : "false";
    out += ",\"errors\":[";
    for (size_t i = 0; i < rep.io_errors.size(); ++i) {
        if (i != 0) out += ",";
        out += json_string(rep.io_errors[i]);
    }
    out += "]}}";
    out += ",\"failures\":[";
    for (size_t i = 0; i < rep.failures.size(); ++i) {
        if (i != 0) out += ",";
        out += json_string(rep.failures[i]);
    }
    out += "]";
    out += ",\"error\":" + json_string(rep.error);
    char elapsed[64];
    std::snprintf(elapsed, sizeof(elapsed), "%.3f", rep.elapsed_seconds);
    out += ",\"elapsed_seconds\":";
    out += elapsed;
    out += "}";
    return out;
}

int run_self_check(const Options& opt)
{
    const auto t0 = std::chrono::steady_clock::now();
    SelfCheckReport rep;
    void* lib = ::dlopen(opt.rootio_so.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (lib == nullptr) {
        const char* derr = ::dlerror();
        const std::string msg = "dlopen failed for " + opt.rootio_so + ": " +
                                (derr != nullptr ? std::string(derr) : std::string("(no dlerror)"));
        rep.failures.push_back(msg);
    } else {
        rep.dlopen_ok = true;
        RootIOApi api;
        std::string missing;
        if (!load_api(lib, &api, &missing)) {
            rep.failures.push_back("rootio.so is missing required C ABI symbols: " + missing);
        } else {
            const char* av = api.abi_version();
            const char* bv = api.root_build_version();
            const char* rv = api.runtime_root_version();
            rep.abi_version = av != nullptr ? av : "";
            rep.abi_major = api.abi_major();
            rep.root_build_version = bv != nullptr ? bv : "";
            rep.root_runtime_version = rv != nullptr ? rv : "";

            char pathbuf[4096];
            pathbuf[0] = '\0';
            char err[kErrCap];
            err[0] = '\0';
            const int lrc = api.runtime_libcore_path(pathbuf, sizeof(pathbuf), err, sizeof(err));
            if (lrc != 0) {
                rep.failures.push_back(
                    "runtime_libcore_path failed (rc=" + std::to_string(lrc) + "): " +
                    (err[0] ? std::string(err) : std::string("(no message)")));
            } else {
                rep.libcore_path = pathbuf;
                if (!opt.root_libdir.empty() &&
                    !path_is_under_dir(rep.libcore_path, opt.root_libdir)) {
                    rep.failures.push_back(
                        "runtime libCore path '" + rep.libcore_path +
                        "' is not under target root_libdir '" + opt.root_libdir + "'");
                }
            }

            if (rep.abi_major != ROOTIO_ABI_MAJOR) {
                rep.failures.push_back(
                    "abi_major mismatch: got " + std::to_string(rep.abi_major) +
                    ", expected " + std::to_string(ROOTIO_ABI_MAJOR));
            }
            if (rep.abi_version != std::string(ROOTIO_ABI_VERSION)) {
                rep.failures.push_back(
                    "abi_version mismatch: got '" + rep.abi_version + "', expected '" +
                    std::string(ROOTIO_ABI_VERSION) + "'");
            }
            if (!opt.expect_version.empty()) {
                if (rep.root_build_version != opt.expect_version) {
                    rep.failures.push_back(
                        "root_build_version mismatch: got '" + rep.root_build_version +
                        "', expected '" + opt.expect_version + "'");
                }
                if (rep.root_runtime_version != opt.expect_version) {
                    rep.failures.push_back(
                        "root_runtime_version mismatch: got '" + rep.root_runtime_version +
                        "', expected '" + opt.expect_version + "'");
                }
            }
            if (!rep.root_build_version.empty() &&
                rep.root_build_version != rep.root_runtime_version) {
                rep.failures.push_back(
                    "root build/runtime version mismatch: build='" +
                    rep.root_build_version + "', runtime='" +
                    rep.root_runtime_version + "'");
            }

            if (rep.failures.empty()) {
                err[0] = '\0';
                const int crc = api.check(err, sizeof(err));
                if (crc != 0) {
                    rep.failures.push_back(
                        "rootio_check failed (rc=" + std::to_string(crc) + "): " +
                        (err[0] ? std::string(err) : std::string("(no message)")));
                }
            }
            if (rep.failures.empty()) {
                rep.minimal_io_checked = true;
                rep.minimal_io_ok = run_selfcheck_minimal_io(&api, &rep.io_errors);
                if (!rep.minimal_io_ok) {
                    for (const auto& e : rep.io_errors) rep.failures.push_back(e);
                }
            }
        }
        /* 不 dlclose：与常驻 helper 一样避免 ROOT/Cling 全局析构顺序问题；进程退出回收。 */
    }

    rep.ok = rep.failures.empty();
    if (!rep.ok) {
        rep.error = join_errors(rep.failures);
        if (rep.error.empty()) rep.error = "self-check failed";
    }
    const auto t1 = std::chrono::steady_clock::now();
    rep.elapsed_seconds =
        std::chrono::duration_cast<std::chrono::duration<double>>(t1 - t0).count();

    const std::string json = render_selfcheck_json(opt, rep);
    std::fputs(json.c_str(), stdout);
    std::fputc('\n', stdout);
    std::fflush(stdout);
    return rep.ok ? 0 : 1;
}

/* ---- 请求/响应辅助 ---- */

struct Response {
    int32_t rc = 0;
    std::string err;
    bool protocol_error = false; /* 响应 header 置 kFlagError */
    bool stop_after = false;     /* 发完响应后退出主循环 */
    int exit_code = 0;
    std::vector<uint8_t> extra;  /* rc/err 之后的业务字段 */
};

Response make_ok()
{
    return Response{};
}

Response make_ok(proto::PayloadWriter& body)
{
    Response r;
    r.extra = body.bytes();
    return r;
}

Response make_fail(int32_t rc, std::string err, bool protocol_error = false)
{
    Response r;
    r.rc = rc;
    r.err = std::move(err);
    r.protocol_error = protocol_error;
    return r;
}

bool mul_u64(uint64_t a, uint64_t b, uint64_t* out)
{
    if (a != 0 && b > std::numeric_limits<uint64_t>::max() / a) return false;
    *out = a * b;
    return true;
}

std::vector<const char*> to_cstrs(const std::vector<std::string>& items)
{
    std::vector<const char*> out;
    out.reserve(items.size());
    for (const auto& s : items) out.push_back(s.c_str());
    return out;
}

std::string rc_message(const char* fallback, int32_t rc)
{
    return std::string(fallback) + " (rc=" + std::to_string(rc) + ")";
}

class Server {
public:
    Server(const Options& opt, RootIOApi* api, std::string log_path)
        : opt_(opt), api_(api), log_path_(std::move(log_path))
    {
    }

    ~Server()
    {
        cleanup_handles();
        if (conn_fd_ >= 0) {
            ::close(conn_fd_);
            conn_fd_ = -1;
        }
        if (listen_fd_ >= 0) {
            ::close(listen_fd_);
            listen_fd_ = -1;
        }
        if (uds_bound_ && !opt_.uds_path.empty()) {
            ::unlink(opt_.uds_path.c_str());
            uds_bound_ = false;
        }
        g_wake_fd = -1;
    }

    /* 连接 fd 必须设为非阻塞：RootIOProtocol 的 recv/send 只在 EAGAIN 时走 poll 超时，
     * 阻塞 fd 上部分帧/不排空的大响应会无限阻塞（--io-timeout 失效）。 */
    bool set_conn_nonblocking()
    {
        const int fl = ::fcntl(conn_fd_, F_GETFL);
        if (fl < 0) return false;
        if (::fcntl(conn_fd_, F_SETFL, fl | O_NONBLOCK) < 0) return false;
        return true;
    }

    /* 绑定传输端点（--fd 直接接管；--uds bind/listen/accept）。 */
    bool setup_transport(std::string* err)
    {
        if (opt_.use_fd) {
            conn_fd_ = opt_.fd;
            const int flags = ::fcntl(conn_fd_, F_GETFD);
            if (flags < 0) {
                *err = "invalid --fd " + std::to_string(opt_.fd) + ": " + std::strerror(errno);
                conn_fd_ = -1;
                return false;
            }
            ::fcntl(conn_fd_, F_SETFD, flags | FD_CLOEXEC);
            if (!set_conn_nonblocking()) {
                *err = "cannot set O_NONBLOCK on --fd " + std::to_string(opt_.fd) + ": " +
                       std::strerror(errno);
                conn_fd_ = -1;
                return false;
            }
            return true;
        }

        const std::string& path = opt_.uds_path;
        if (path.size() >= sizeof(sockaddr_un::sun_path)) {
            *err = "uds path too long for sockaddr_un: " + path;
            return false;
        }
        struct stat st {};
        if (::lstat(path.c_str(), &st) == 0) {
            *err = "uds socket path already exists (stale socket refused, not reusing): " + path;
            return false;
        }
        if (errno != ENOENT) {
            *err = "cannot stat uds path '" + path + "': " + std::strerror(errno);
            return false;
        }
        listen_fd_ = ::socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
        if (listen_fd_ < 0) {
            *err = std::string("socket(AF_UNIX) failed: ") + std::strerror(errno);
            return false;
        }
        struct sockaddr_un addr {};
        addr.sun_family = AF_UNIX;
        std::memcpy(addr.sun_path, path.c_str(), path.size() + 1);
        const mode_t old_mask = ::umask(0077);
        const int bind_rc = ::bind(listen_fd_, reinterpret_cast<struct sockaddr*>(&addr),
                                   static_cast<socklen_t>(sizeof(addr)));
        ::umask(old_mask);
        if (bind_rc != 0) {
            *err = "bind('" + path + "') failed: " + std::strerror(errno);
            return false;
        }
        uds_bound_ = true;
        if (::listen(listen_fd_, 1) != 0) {
            *err = "listen('" + path + "') failed: " + std::strerror(errno);
            return false;
        }
        g_wake_fd = listen_fd_;
        for (;;) {
            conn_fd_ = ::accept4(listen_fd_, nullptr, nullptr, SOCK_CLOEXEC);
            if (conn_fd_ >= 0) break;
            if (errno == EINTR) {
                if (g_stop_signal) return false;
                continue;
            }
            if (g_stop_signal) return false;
            *err = std::string("accept('") + path + "') failed: " + std::strerror(errno);
            return false;
        }
        g_wake_fd = conn_fd_;
        ::close(listen_fd_);
        listen_fd_ = -1;
        if (!set_conn_nonblocking()) {
            *err = std::string("cannot set O_NONBLOCK on accepted UDS fd: ") + std::strerror(errno);
            return false;
        }
        log_line("accepted UDS client on %s", path.c_str());
        return true;
    }

    int serve()
    {
        std::string err;
        if (!setup_transport(&err)) {
            if (g_stop_signal) {
                log_line("interrupted before serving; exiting cleanly");
                return 0;
            }
            log_line("transport setup failed: %s", err.c_str());
            return 1;
        }
        g_wake_fd = conn_fd_;
        int exit_code = 0;
        bool shutdown_requested = false;
        bool signal_logged = false;
        for (;;) {
            if (g_stop_signal) {
                log_line("signal %d received; shutting down", static_cast<int>(g_stop_signal));
                signal_logged = true;
                break;
            }
            std::string werr;
            if (!proto::wait_fd(conn_fd_, POLLIN, -1.0, &werr)) {
                log_line("wait for request failed: %s", werr.c_str());
                exit_code = 1;
                break;
            }
            if (g_stop_signal) break;

            uint16_t msg_type = 0;
            uint32_t flags = 0;
            uint64_t request_id = 0;
            std::vector<uint8_t> payload;
            std::string rerr;
            if (!proto::recv_message(conn_fd_, &msg_type, &flags, &request_id, &payload,
                                     opt_.io_timeout_sec, &rerr, opt_.max_frame_bytes)) {
                if (rerr == "connection closed by peer") {
                    log_line("peer closed connection; shutting down");
                    break;
                }
                if (g_stop_signal) break;
                log_line("receive failed: %s", rerr.c_str());
                exit_code = 1;
                break;
            }
            (void)flags;

            Response resp;
            try {
                resp = dispatch(msg_type, payload);
            } catch (const proto::ProtocolError& e) {
                resp = make_fail(ROOTIO_EINVAL,
                                 std::string("malformed request payload for msg_type ") +
                                     std::to_string(msg_type) + ": " + e.what(),
                                 true);
            } catch (const std::exception& e) {
                resp = make_fail(ROOTIO_ERUNTIME,
                                 std::string("helper internal error: ") + e.what());
            } catch (...) {
                resp = make_fail(ROOTIO_ERUNTIME, "helper internal error: unknown exception");
            }

            if (resp.protocol_error) {
                log_line("protocol error (msg_type=%u): %s", static_cast<unsigned>(msg_type),
                         resp.err.c_str());
            }
            proto::PayloadWriter out;
            proto::write_response_head(out, resp.rc, resp.err);
            if (!resp.extra.empty()) out.raw(resp.extra.data(), resp.extra.size());
            const uint32_t resp_flags = resp.protocol_error ? proto::kFlagError : 0u;
            std::string serr;
            if (!proto::send_message(conn_fd_, msg_type, resp_flags, request_id, out.bytes(),
                                     opt_.io_timeout_sec, &serr, proto::kDefaultChunkBytes,
                                     opt_.max_frame_bytes)) {
                log_line("send response failed (msg_type=%u): %s",
                         static_cast<unsigned>(msg_type), serr.c_str());
                exit_code = 1;
                break;
            }
            if (resp.stop_after) {
                shutdown_requested = true;
                exit_code = resp.exit_code;
                if (msg_type == proto::kShutdown) {
                    log_line("shutdown requested by peer");
                }
                break;
            }
        }
        if (g_stop_signal && !signal_logged) {
            log_line("signal %d received; shutting down", static_cast<int>(g_stop_signal));
        }
        cleanup_handles();
        (void)shutdown_requested;
        log_line("exiting (code=%d)", exit_code);
        return exit_code;
    }

private:
    struct TgenEntry {
        rootio_tgen* ptr = nullptr;
        int n_daughters = 0;
    };

    void cleanup_handles()
    {
        if (api_ == nullptr) return;
        char err[kErrCap];
        for (auto& kv : readers_) {
            rootio_reader* h = kv.second;
            if (h != nullptr) api_->reader_close(&h);
        }
        readers_.clear();
        for (auto& kv : results_) {
            rootio_result* h = kv.second;
            if (h != nullptr) {
                err[0] = '\0';
                const int rc = api_->result_close(&h, err, sizeof(err));
                if (rc != 0) {
                    log_line("cleanup result_close failed (rc=%d): %s", rc, err);
                }
            }
        }
        results_.clear();
        for (auto& kv : tgens_) {
            rootio_tgen* h = kv.second.ptr;
            if (h != nullptr) api_->tgen_destroy(&h);
        }
        tgens_.clear();
    }

    Response dispatch(uint16_t msg_type, const std::vector<uint8_t>& payload)
    {
        proto::PayloadReader r(payload);
        if (!hello_done_ && msg_type != proto::kHello) {
            Response resp = make_fail(ROOTIO_EABI,
                                      "HELLO handshake required before msg_type " +
                                          std::to_string(msg_type),
                                      true);
            resp.stop_after = true;
            resp.exit_code = 1;
            return resp;
        }
        switch (msg_type) {
            case proto::kHello: return handle_hello(r);
            case proto::kCheck: return handle_check(r);
            case proto::kReaderOpen: return handle_reader_open(r);
            case proto::kReaderEntries: return handle_reader_entries(r);
            case proto::kReaderReadTlv: return handle_reader_read_tlv(r);
            case proto::kReaderReadDouble: return handle_reader_read_double(r);
            case proto::kReaderClose: return handle_reader_close(r);
            case proto::kResultOpen: return handle_result_open(r);
            case proto::kResultWriteLegends: return handle_result_write_legends(r);
            case proto::kResultWriteSavedWeight: return handle_result_write_saved_weight(r);
            case proto::kResultWriteAxisLabels: return handle_result_write_axis_labels(r);
            case proto::kResultWriteHist1: return handle_result_write_hist1(r);
            case proto::kResultWriteHist2: return handle_result_write_hist2(r);
            case proto::kResultWriteMatrix: return handle_result_write_matrix(r);
            case proto::kResultWriteIntegrals: return handle_result_write_integrals(r);
            case proto::kResultClose: return handle_result_close(r);
            case proto::kWriteMc: return handle_write_mc(r);
            case proto::kTgenCreate: return handle_tgen_create(r);
            case proto::kTgenSetSeed: return handle_tgen_set_seed(r);
            case proto::kTgenWeightMax: return handle_tgen_weight_max(r);
            case proto::kTgenGenerate: return handle_tgen_generate(r);
            case proto::kTgenDiagnostics: return handle_tgen_diagnostics(r);
            case proto::kTgenDestroy: return handle_tgen_destroy(r);
            case proto::kShutdown: {
                Response resp = make_ok();
                resp.stop_after = true;
                resp.exit_code = 0;
                return resp;
            }
            default:
                return make_fail(ROOTIO_EINVAL,
                                 "unsupported msg_type " + std::to_string(msg_type), true);
        }
    }

    /* ---- HELLO / CHECK ---- */

    Response handle_hello(proto::PayloadReader& r)
    {
        const uint32_t req_protocol = r.u32();
        const uint32_t expected_major = r.u32();
        const std::string expected_abi = r.str();
        const std::string expected_root = r.str();

        const char* abi_ver_c = api_->abi_version();
        const std::string abi_ver = abi_ver_c != nullptr ? abi_ver_c : "";
        const int major = api_->abi_major();
        const char* build_c = api_->root_build_version();
        const std::string build_ver = build_c != nullptr ? build_c : "";
        const char* runtime_c = api_->runtime_root_version();
        const std::string runtime_ver = runtime_c != nullptr ? runtime_c : "";

        std::vector<std::string> problems;
        if (req_protocol != static_cast<uint32_t>(proto::kProtocolVersion)) {
            problems.push_back("protocol_version mismatch: client=" +
                               std::to_string(req_protocol) + " helper=" +
                               std::to_string(proto::kProtocolVersion));
        }
        if (expected_major != static_cast<uint32_t>(ROOTIO_ABI_MAJOR) ||
            major != ROOTIO_ABI_MAJOR) {
            problems.push_back("abi_major mismatch: client=" + std::to_string(expected_major) +
                               " helper=" + std::to_string(major) + " expected=" +
                               std::to_string(ROOTIO_ABI_MAJOR));
        }
        if (expected_abi != abi_ver) {
            problems.push_back("abi_version mismatch: client='" + expected_abi +
                               "' helper='" + abi_ver + "'");
        }
        if (expected_root != build_ver) {
            problems.push_back("root build version mismatch: client='" + expected_root +
                               "' helper build='" + build_ver + "'");
        }
        if (expected_root != runtime_ver) {
            problems.push_back("root runtime version mismatch: client='" + expected_root +
                               "' helper runtime='" + runtime_ver + "'");
        }
        if (build_ver != runtime_ver) {
            problems.push_back("helper root build/runtime version mismatch: build='" +
                               build_ver + "' runtime='" + runtime_ver + "'");
        }
        if (!problems.empty()) {
            std::string msg = "HELLO rejected: ";
            for (size_t i = 0; i < problems.size(); ++i) {
                if (i != 0) msg += "; ";
                msg += problems[i];
            }
            log_line("%s", msg.c_str());
            Response resp = make_fail(ROOTIO_EABI, msg, true);
            resp.stop_after = true;
            resp.exit_code = 1;
            return resp;
        }

        hello_done_ = true;
        proto::PayloadWriter b;
        b.u32(static_cast<uint32_t>(proto::kProtocolVersion));
        b.str(abi_ver);
        b.u32(static_cast<uint32_t>(major));
        b.str(build_ver);
        b.str(runtime_ver);
        b.str(log_path_);
        b.str(opt_.rootio_so);
        b.i64(static_cast<int64_t>(::getpid()));
        b.i64(static_cast<int64_t>(opt_.parent_pid));
        log_line("HELLO accepted (client pid=%ld, abi=%s, root_build=%s, root_runtime=%s)",
                 opt_.parent_pid, abi_ver.c_str(), build_ver.c_str(), runtime_ver.c_str());
        return make_ok(b);
    }

    Response handle_check(proto::PayloadReader& /*r*/)
    {
        char err[kErrCap];
        err[0] = '\0';
        const int rc = api_->check(err, sizeof(err));
        if (rc != 0) return make_fail(rc, err[0] ? std::string(err) : rc_message("rootio_check failed", rc));
        return make_ok();
    }

    /* ---- reader ---- */

    Response handle_reader_open(proto::PayloadReader& r)
    {
        const std::string path = r.str();
        const std::string tree = r.str();
        char err[kErrCap];
        err[0] = '\0';
        rootio_reader* h = nullptr;
        const int rc = api_->reader_open(path.c_str(), tree.c_str(), &h, err, sizeof(err));
        if (rc != 0) {
            if (h != nullptr) {
                rootio_reader* tmp = h;
                api_->reader_close(&tmp);
            }
            return make_fail(rc, err[0] ? std::string(err) : rc_message("rootio_reader_open failed", rc));
        }
        if (h == nullptr) {
            return make_fail(ROOTIO_ERUNTIME, "rootio_reader_open succeeded but returned NULL handle");
        }
        const uint64_t id = next_reader_++;
        readers_[id] = h;
        proto::PayloadWriter b;
        b.u64(id);
        return make_ok(b);
    }

    Response handle_reader_entries(proto::PayloadReader& r)
    {
        const uint64_t id = r.u64();
        const auto it = readers_.find(id);
        if (it == readers_.end()) {
            return make_fail(ROOTIO_EINVAL, "unknown reader handle " + std::to_string(id));
        }
        char err[kErrCap];
        err[0] = '\0';
        int64_t entries = 0;
        const int rc = api_->reader_entries(it->second, &entries, err, sizeof(err));
        if (rc != 0) return make_fail(rc, err[0] ? std::string(err) : rc_message("rootio_reader_entries failed", rc));
        proto::PayloadWriter b;
        b.i64(entries);
        return make_ok(b);
    }

    /* 读取 reader 的事件总数并校验 offset/count 范围；成功返回 0。 */
    bool reader_range_ok(rootio_reader* h, int64_t offset, int64_t count,
                         Response* failure)
    {
        if (offset < 0) {
            *failure = make_fail(ROOTIO_EINVAL, "offset must be >= 0 (got " + std::to_string(offset) + ")");
            return false;
        }
        if (count < 0) {
            *failure = make_fail(ROOTIO_EINVAL, "count must be >= 0 (got " + std::to_string(count) + ")");
            return false;
        }
        char err[kErrCap];
        err[0] = '\0';
        int64_t total = 0;
        const int rc = api_->reader_entries(h, &total, err, sizeof(err));
        if (rc != 0) {
            *failure = make_fail(rc, err[0] ? std::string(err) : rc_message("rootio_reader_entries failed", rc));
            return false;
        }
        if (offset > total || count > total - offset) {
            *failure = make_fail(ROOTIO_EINVAL,
                                 "event range out of bounds: offset=" + std::to_string(offset) +
                                     " count=" + std::to_string(count) + " entries=" +
                                     std::to_string(total));
            return false;
        }
        return true;
    }

    Response handle_reader_read_tlv(proto::PayloadReader& r)
    {
        const uint64_t id = r.u64();
        const std::vector<std::string> branches = r.str_list();
        const int64_t offset = r.i64();
        const int64_t count = r.i64();
        const auto it = readers_.find(id);
        if (it == readers_.end()) {
            return make_fail(ROOTIO_EINVAL, "unknown reader handle " + std::to_string(id));
        }
        Response failure;
        if (!reader_range_ok(it->second, offset, count, &failure)) return failure;
        if (branches.size() > static_cast<size_t>(std::numeric_limits<int>::max())) {
            return make_fail(ROOTIO_EINVAL, "too many branches requested");
        }
        const int n_branches = static_cast<int>(branches.size());
        uint64_t elems = 0;
        if (!mul_u64(static_cast<uint64_t>(count), static_cast<uint64_t>(n_branches), &elems) ||
            !mul_u64(elems, 4, &elems)) {
            return make_fail(ROOTIO_EINVAL, "requested TLV block size overflows");
        }
        uint64_t bytes = 0;
        if (!mul_u64(elems, sizeof(double), &bytes) || bytes > kMaxAllocBytes) {
            return make_fail(ROOTIO_EINVAL,
                             "requested TLV block too large (" + std::to_string(bytes) + " bytes)");
        }
        std::vector<double> out(static_cast<size_t>(std::max<uint64_t>(elems, 1)) + 1, 0.0);
        std::vector<const char*> c_branches = to_cstrs(branches);
        char err[kErrCap];
        err[0] = '\0';
        const int rc = api_->reader_read_tlv_block(
            it->second, c_branches.empty() ? nullptr : c_branches.data(), n_branches,
            offset, count, out.data(), err, sizeof(err));
        if (rc != 0) {
            return make_fail(rc, err[0] ? std::string(err) : rc_message("rootio_reader_read_tlv_block failed", rc));
        }
        proto::PayloadWriter b;
        b.f64_list(out.data(), elems);
        return make_ok(b);
    }

    Response handle_reader_read_double(proto::PayloadReader& r)
    {
        const uint64_t id = r.u64();
        const std::string branch = r.str();
        const int64_t offset = r.i64();
        const int64_t count = r.i64();
        const auto it = readers_.find(id);
        if (it == readers_.end()) {
            return make_fail(ROOTIO_EINVAL, "unknown reader handle " + std::to_string(id));
        }
        Response failure;
        if (!reader_range_ok(it->second, offset, count, &failure)) return failure;
        const uint64_t elems = static_cast<uint64_t>(count);
        uint64_t bytes = 0;
        if (!mul_u64(elems, sizeof(double), &bytes) || bytes > kMaxAllocBytes) {
            return make_fail(ROOTIO_EINVAL,
                             "requested double block too large (" + std::to_string(bytes) + " bytes)");
        }
        std::vector<double> out(static_cast<size_t>(std::max<uint64_t>(elems, 1)) + 1, 0.0);
        char err[kErrCap];
        err[0] = '\0';
        const int rc = api_->reader_read_double(it->second, branch.c_str(), offset, count,
                                                out.data(), err, sizeof(err));
        if (rc != 0) {
            return make_fail(rc, err[0] ? std::string(err) : rc_message("rootio_reader_read_double failed", rc));
        }
        proto::PayloadWriter b;
        b.f64_list(out.data(), elems);
        return make_ok(b);
    }

    Response handle_reader_close(proto::PayloadReader& r)
    {
        const uint64_t id = r.u64();
        const auto it = readers_.find(id);
        if (it == readers_.end()) {
            return make_fail(ROOTIO_EINVAL, "unknown reader handle " + std::to_string(id));
        }
        rootio_reader* h = it->second;
        api_->reader_close(&h); /* void；即便内部失败也必须从表里删除 */
        readers_.erase(it);
        return make_ok();
    }

    /* ---- result ---- */

    Response handle_result_open(proto::PayloadReader& r)
    {
        const std::string path = r.str();
        const std::string mode = r.str();
        char err[kErrCap];
        err[0] = '\0';
        rootio_result* h = nullptr;
        const int rc = api_->result_open(path.c_str(), mode.empty() ? nullptr : mode.c_str(),
                                         &h, err, sizeof(err));
        if (rc != 0) {
            if (h != nullptr) {
                rootio_result* tmp = h;
                api_->result_close(&tmp, err, sizeof(err));
            }
            return make_fail(rc, err[0] ? std::string(err) : rc_message("rootio_result_open failed", rc));
        }
        if (h == nullptr) {
            return make_fail(ROOTIO_ERUNTIME, "rootio_result_open succeeded but returned NULL handle");
        }
        const uint64_t id = next_result_++;
        results_[id] = h;
        proto::PayloadWriter b;
        b.u64(id);
        return make_ok(b);
    }

    Response handle_result_write_legends(proto::PayloadReader& r)
    {
        const uint64_t id = r.u64();
        const std::vector<std::string> legends = r.str_list();
        const auto it = results_.find(id);
        if (it == results_.end()) {
            return make_fail(ROOTIO_EINVAL, "unknown result handle " + std::to_string(id));
        }
        if (legends.size() > static_cast<size_t>(std::numeric_limits<int>::max())) {
            return make_fail(ROOTIO_EINVAL, "too many legends");
        }
        std::vector<const char*> c = to_cstrs(legends);
        char err[kErrCap];
        err[0] = '\0';
        const int rc = api_->result_write_legends(
            it->second, c.empty() ? nullptr : c.data(), static_cast<int>(legends.size()),
            err, sizeof(err));
        if (rc != 0) return make_fail(rc, err[0] ? std::string(err) : rc_message("rootio_result_write_legends failed", rc));
        return make_ok();
    }

    Response handle_result_write_saved_weight(proto::PayloadReader& r)
    {
        const uint64_t id = r.u64();
        const std::string tree_title = r.str();
        const int64_t n_events = r.i64();
        const std::vector<double> total_weight = r.f64_list();
        const std::vector<std::string> partial_names = r.str_list();
        const std::vector<double> partials = r.f64_list();
        const std::vector<std::string> pair_names = r.str_list();
        const std::vector<double> pair_weights = r.f64_list();
        const std::vector<std::string> mom_names = r.str_list();
        const std::vector<double> momenta = r.f64_list();

        const auto it = results_.find(id);
        if (it == results_.end()) {
            return make_fail(ROOTIO_EINVAL, "unknown result handle " + std::to_string(id));
        }
        if (n_events < 0) {
            return make_fail(ROOTIO_EINVAL, "n_events must be >= 0 (got " + std::to_string(n_events) + ")");
        }
        const uint64_t ne = static_cast<uint64_t>(n_events);
        if (total_weight.size() != ne) {
            return make_fail(ROOTIO_EINVAL,
                             "saved_weight: total_weight length " + std::to_string(total_weight.size()) +
                                 " != n_events " + std::to_string(ne));
        }
        const size_t n_partials = partial_names.size();
        const size_t n_pairs = pair_names.size();
        const size_t n_mom = mom_names.size();
        uint64_t expect = 0;
        if (!mul_u64(static_cast<uint64_t>(n_partials), ne, &expect) || partials.size() != expect) {
            return make_fail(ROOTIO_EINVAL,
                             "saved_weight: partials length " + std::to_string(partials.size()) +
                                 " != n_partials*n_events " + std::to_string(expect));
        }
        if (!mul_u64(static_cast<uint64_t>(n_pairs), ne, &expect) || pair_weights.size() != expect) {
            return make_fail(ROOTIO_EINVAL,
                             "saved_weight: pair_weights length " + std::to_string(pair_weights.size()) +
                                 " != n_pairs*n_events " + std::to_string(expect));
        }
        uint64_t mom_per_event = 0;
        if (!mul_u64(static_cast<uint64_t>(n_mom), 4, &mom_per_event) ||
            !mul_u64(mom_per_event, ne, &expect) || momenta.size() != expect) {
            return make_fail(ROOTIO_EINVAL,
                             "saved_weight: momenta length " + std::to_string(momenta.size()) +
                                 " != n_events*n_mom*4 " + std::to_string(expect));
        }
        if (n_partials > static_cast<size_t>(std::numeric_limits<int>::max()) ||
            n_pairs > static_cast<size_t>(std::numeric_limits<int>::max()) ||
            n_mom > static_cast<size_t>(std::numeric_limits<int>::max())) {
            return make_fail(ROOTIO_EINVAL, "saved_weight: too many partials/pairs/momenta");
        }

        std::vector<const char*> p_names = to_cstrs(partial_names);
        std::vector<const char*> pr_names = to_cstrs(pair_names);
        std::vector<const char*> m_names = to_cstrs(mom_names);

        rootio_saved_weight sw {};
        sw.struct_size = static_cast<uint32_t>(sizeof(rootio_saved_weight));
        sw.flags = 0;
        sw.tree_title = tree_title.c_str();
        sw.n_events = n_events;
        sw.total_weight = total_weight.empty() ? nullptr : total_weight.data();
        sw.n_partials = static_cast<int>(n_partials);
        sw.partial_branch_names = p_names.empty() ? nullptr : p_names.data();
        sw.partials = partials.empty() ? nullptr : partials.data();
        sw.n_pairs = static_cast<int>(n_pairs);
        sw.pair_branch_names = pr_names.empty() ? nullptr : pr_names.data();
        sw.pair_weights = pair_weights.empty() ? nullptr : pair_weights.data();
        sw.n_mom = static_cast<int>(n_mom);
        sw.mom_names = m_names.empty() ? nullptr : m_names.data();
        sw.momenta = momenta.empty() ? nullptr : momenta.data();

        char err[kErrCap];
        err[0] = '\0';
        const int rc = api_->result_write_saved_weight(it->second, &sw, err, sizeof(err));
        if (rc != 0) {
            return make_fail(rc, err[0] ? std::string(err) : rc_message("rootio_result_write_saved_weight failed", rc));
        }
        return make_ok();
    }

    Response handle_result_write_axis_labels(proto::PayloadReader& r)
    {
        const uint64_t id = r.u64();
        const std::string dir = r.str();
        const std::string xlabel = r.str();
        const std::string ylabel = r.str();
        const auto it = results_.find(id);
        if (it == results_.end()) {
            return make_fail(ROOTIO_EINVAL, "unknown result handle " + std::to_string(id));
        }
        char err[kErrCap];
        err[0] = '\0';
        const int rc = api_->result_write_axis_labels(it->second, dir.c_str(), xlabel.c_str(),
                                                      ylabel.c_str(), err, sizeof(err));
        if (rc != 0) {
            return make_fail(rc, err[0] ? std::string(err) : rc_message("rootio_result_write_axis_labels failed", rc));
        }
        return make_ok();
    }

    Response handle_result_write_hist1(proto::PayloadReader& r)
    {
        const uint64_t id = r.u64();
        const std::string dir = r.str();
        const std::string name = r.str();
        const int nbins = r.i32();
        const double lo = r.f64();
        const double hi = r.f64();
        const std::vector<double> contents = r.f64_list();
        const auto it = results_.find(id);
        if (it == results_.end()) {
            return make_fail(ROOTIO_EINVAL, "unknown result handle " + std::to_string(id));
        }
        if (nbins < 0) {
            return make_fail(ROOTIO_EINVAL, "hist1: nbins must be >= 0 (got " + std::to_string(nbins) + ")");
        }
        if (contents.size() != static_cast<size_t>(nbins)) {
            return make_fail(ROOTIO_EINVAL,
                             "hist1: contents length " + std::to_string(contents.size()) +
                                 " != nbins " + std::to_string(nbins));
        }
        char err[kErrCap];
        err[0] = '\0';
        const int rc = api_->result_write_hist1(it->second, dir.c_str(), name.c_str(), nbins,
                                                lo, hi,
                                                contents.empty() ? nullptr : contents.data(),
                                                err, sizeof(err));
        if (rc != 0) {
            return make_fail(rc, err[0] ? std::string(err) : rc_message("rootio_result_write_hist1 failed", rc));
        }
        return make_ok();
    }

    Response handle_result_write_hist2(proto::PayloadReader& r)
    {
        const uint64_t id = r.u64();
        const std::string dir = r.str();
        const std::string name = r.str();
        const int nx = r.i32();
        const double lox = r.f64();
        const double hix = r.f64();
        const int ny = r.i32();
        const double loy = r.f64();
        const double hiy = r.f64();
        const std::vector<double> contents = r.f64_list();
        const auto it = results_.find(id);
        if (it == results_.end()) {
            return make_fail(ROOTIO_EINVAL, "unknown result handle " + std::to_string(id));
        }
        if (nx < 0 || ny < 0) {
            return make_fail(ROOTIO_EINVAL, "hist2: nx/ny must be >= 0");
        }
        uint64_t expect = 0;
        if (!mul_u64(static_cast<uint64_t>(nx), static_cast<uint64_t>(ny), &expect) ||
            contents.size() != expect) {
            return make_fail(ROOTIO_EINVAL,
                             "hist2: contents length " + std::to_string(contents.size()) +
                                 " != nx*ny " + std::to_string(expect));
        }
        char err[kErrCap];
        err[0] = '\0';
        const int rc = api_->result_write_hist2(it->second, dir.c_str(), name.c_str(), nx,
                                                lox, hix, ny, loy, hiy,
                                                contents.empty() ? nullptr : contents.data(),
                                                err, sizeof(err));
        if (rc != 0) {
            return make_fail(rc, err[0] ? std::string(err) : rc_message("rootio_result_write_hist2 failed", rc));
        }
        return make_ok();
    }

    Response handle_result_write_matrix(proto::PayloadReader& r)
    {
        const uint64_t id = r.u64();
        const std::string name = r.str();
        const int n = r.i32();
        const std::vector<double> values = r.f64_list();
        const auto it = results_.find(id);
        if (it == results_.end()) {
            return make_fail(ROOTIO_EINVAL, "unknown result handle " + std::to_string(id));
        }
        if (n < 0) {
            return make_fail(ROOTIO_EINVAL, "matrix: n must be >= 0 (got " + std::to_string(n) + ")");
        }
        uint64_t expect = 0;
        if (!mul_u64(static_cast<uint64_t>(n), static_cast<uint64_t>(n), &expect) ||
            values.size() != expect) {
            return make_fail(ROOTIO_EINVAL,
                             "matrix: values length " + std::to_string(values.size()) +
                                 " != n*n " + std::to_string(expect));
        }
        char err[kErrCap];
        err[0] = '\0';
        const int rc = api_->result_write_matrix(it->second, name.c_str(), n,
                                                 values.empty() ? nullptr : values.data(),
                                                 err, sizeof(err));
        if (rc != 0) {
            return make_fail(rc, err[0] ? std::string(err) : rc_message("rootio_result_write_matrix failed", rc));
        }
        return make_ok();
    }

    Response handle_result_write_integrals(proto::PayloadReader& r)
    {
        const uint64_t id = r.u64();
        const double n_rec = r.f64();
        const double w_rec = r.f64();
        const double n_gen = r.f64();
        const double w_gen = r.f64();
        const int n_partials = r.i32();
        const auto it = results_.find(id);
        if (it == results_.end()) {
            return make_fail(ROOTIO_EINVAL, "unknown result handle " + std::to_string(id));
        }
        if (n_partials < 0) {
            return make_fail(ROOTIO_EINVAL, "integrals: n_partials must be >= 0");
        }
        char err[kErrCap];
        err[0] = '\0';
        const int rc = api_->result_write_integrals(it->second, n_rec, w_rec, n_gen, w_gen,
                                                    n_partials, err, sizeof(err));
        if (rc != 0) {
            return make_fail(rc, err[0] ? std::string(err) : rc_message("rootio_result_write_integrals failed", rc));
        }
        return make_ok();
    }

    Response handle_result_close(proto::PayloadReader& r)
    {
        const uint64_t id = r.u64();
        const auto it = results_.find(id);
        if (it == results_.end()) {
            return make_fail(ROOTIO_EINVAL, "unknown result handle " + std::to_string(id));
        }
        rootio_result* h = it->second;
        char err[kErrCap];
        err[0] = '\0';
        const int rc = api_->result_close(&h, err, sizeof(err));
        results_.erase(it); /* 无论 rc 如何都必须从表里删除 */
        if (rc != 0) {
            return make_fail(rc, err[0] ? std::string(err) : rc_message("rootio_result_close failed", rc));
        }
        return make_ok();
    }

    /* ---- write_mc ---- */

    Response handle_write_mc(proto::PayloadReader& r)
    {
        const std::string path = r.str();
        const std::string tree_name = r.str();
        const std::string tree_title = r.str();
        const std::vector<std::string> branches = r.str_list();
        const int64_t n_events = r.i64();
        const std::vector<double> momenta = r.f64_list();
        const uint8_t has_weights = r.u8();
        std::vector<double> weights;
        if (has_weights != 0) weights = r.f64_list();

        if (has_weights > 1) {
            return make_fail(ROOTIO_EINVAL, "write_mc: has_weights must be 0 or 1 (got " +
                                                std::to_string(static_cast<int>(has_weights)) + ")");
        }
        if (n_events < 0) {
            return make_fail(ROOTIO_EINVAL, "write_mc: n_events must be >= 0");
        }
        if (branches.size() > static_cast<size_t>(std::numeric_limits<int>::max())) {
            return make_fail(ROOTIO_EINVAL, "write_mc: too many branches");
        }
        const int n_branches = static_cast<int>(branches.size());
        const uint64_t ne = static_cast<uint64_t>(n_events);
        uint64_t expect = 0;
        if (!mul_u64(ne, static_cast<uint64_t>(n_branches), &expect) ||
            !mul_u64(expect, 4, &expect) || momenta.size() != expect) {
            return make_fail(ROOTIO_EINVAL,
                             "write_mc: momenta length " + std::to_string(momenta.size()) +
                                 " != n_events*n_branches*4 " + std::to_string(expect));
        }
        if (has_weights != 0 && weights.size() != ne) {
            return make_fail(ROOTIO_EINVAL,
                             "write_mc: weights length " + std::to_string(weights.size()) +
                                 " != n_events " + std::to_string(ne));
        }
        std::vector<const char*> c_branches = to_cstrs(branches);
        char err[kErrCap];
        err[0] = '\0';
        const int rc = api_->write_mc_events(
            path.c_str(), tree_name.c_str(), tree_title.c_str(),
            c_branches.empty() ? nullptr : c_branches.data(), n_branches, n_events,
            momenta.empty() ? nullptr : momenta.data(),
            (has_weights != 0 && !weights.empty()) ? weights.data() : nullptr,
            err, sizeof(err));
        if (rc != 0) {
            return make_fail(rc, err[0] ? std::string(err) : rc_message("rootio_write_mc_events failed", rc));
        }
        return make_ok();
    }

    /* ---- tgen ---- */

    Response handle_tgen_create(proto::PayloadReader& r)
    {
        const double mother_mass = r.f64();
        const std::vector<double> daughters = r.f64_list();
        const uint64_t seed = r.u64();
        if (daughters.size() > static_cast<size_t>(std::numeric_limits<int>::max())) {
            return make_fail(ROOTIO_EINVAL, "tgen: too many daughters");
        }
        char err[kErrCap];
        err[0] = '\0';
        rootio_tgen* h = nullptr;
        const int rc = api_->tgen_create(mother_mass,
                                         daughters.empty() ? nullptr : daughters.data(),
                                         static_cast<int>(daughters.size()), seed,
                                         &h, err, sizeof(err));
        if (rc != 0) {
            if (h != nullptr) {
                rootio_tgen* tmp = h;
                api_->tgen_destroy(&tmp);
            }
            return make_fail(rc, err[0] ? std::string(err) : rc_message("rootio_tgen_create failed", rc));
        }
        if (h == nullptr) {
            return make_fail(ROOTIO_ERUNTIME, "rootio_tgen_create succeeded but returned NULL handle");
        }
        const uint64_t id = next_tgen_++;
        TgenEntry entry;
        entry.ptr = h;
        entry.n_daughters = static_cast<int>(daughters.size());
        tgens_[id] = entry;
        proto::PayloadWriter b;
        b.u64(id);
        return make_ok(b);
    }

    Response handle_tgen_set_seed(proto::PayloadReader& r)
    {
        const uint64_t id = r.u64();
        const uint64_t seed = r.u64();
        const auto it = tgens_.find(id);
        if (it == tgens_.end()) {
            return make_fail(ROOTIO_EINVAL, "unknown tgen handle " + std::to_string(id));
        }
        char err[kErrCap];
        err[0] = '\0';
        const int rc = api_->tgen_set_seed(it->second.ptr, seed, err, sizeof(err));
        if (rc != 0) return make_fail(rc, err[0] ? std::string(err) : rc_message("rootio_tgen_set_seed failed", rc));
        return make_ok();
    }

    Response handle_tgen_weight_max(proto::PayloadReader& r)
    {
        const uint64_t id = r.u64();
        const auto it = tgens_.find(id);
        if (it == tgens_.end()) {
            return make_fail(ROOTIO_EINVAL, "unknown tgen handle " + std::to_string(id));
        }
        char err[kErrCap];
        err[0] = '\0';
        double wtmax = 0.0;
        const int rc = api_->tgen_weight_max(it->second.ptr, &wtmax, err, sizeof(err));
        if (rc != 0) return make_fail(rc, err[0] ? std::string(err) : rc_message("rootio_tgen_weight_max failed", rc));
        proto::PayloadWriter b;
        b.f64(wtmax);
        return make_ok(b);
    }

    Response handle_tgen_generate(proto::PayloadReader& r)
    {
        const uint64_t id = r.u64();
        const int64_t n_events = r.i64();
        const auto it = tgens_.find(id);
        if (it == tgens_.end()) {
            return make_fail(ROOTIO_EINVAL, "unknown tgen handle " + std::to_string(id));
        }
        if (n_events < 0) {
            return make_fail(ROOTIO_EINVAL, "tgen: n_events must be >= 0");
        }
        const int n_daughters = it->second.n_daughters;
        const uint64_t ne = static_cast<uint64_t>(n_events);
        uint64_t mom_elems = 0;
        if (!mul_u64(ne, static_cast<uint64_t>(n_daughters), &mom_elems) ||
            !mul_u64(mom_elems, 4, &mom_elems)) {
            return make_fail(ROOTIO_EINVAL, "tgen: requested size overflows");
        }
        uint64_t mom_bytes = 0;
        uint64_t total_bytes = 0;
        if (!mul_u64(mom_elems, sizeof(double), &mom_bytes) ||
            !mul_u64(ne, sizeof(double), &total_bytes) || total_bytes > kMaxAllocBytes ||
            mom_bytes > kMaxAllocBytes - total_bytes) {
            return make_fail(ROOTIO_EINVAL,
                             "tgen: requested output too large (" + std::to_string(ne) +
                                 " events x " + std::to_string(n_daughters) + " daughters)");
        }
        std::vector<double> momenta(static_cast<size_t>(std::max<uint64_t>(mom_elems, 1)) + 1, 0.0);
        std::vector<double> base_weights(static_cast<size_t>(std::max<uint64_t>(ne, 1)) + 1, 0.0);
        int64_t trials = 0;
        char err[kErrCap];
        err[0] = '\0';
        const int rc = api_->tgen_generate(it->second.ptr, n_events, momenta.data(),
                                           base_weights.data(), &trials, err, sizeof(err));
        if (rc != 0) {
            return make_fail(rc, err[0] ? std::string(err) : rc_message("rootio_tgen_generate failed", rc));
        }
        proto::PayloadWriter b;
        b.i64(trials);
        b.i64(n_events);
        b.i32(n_daughters);
        b.f64_list(momenta.data(), mom_elems);
        b.f64_list(base_weights.data(), ne);
        return make_ok(b);
    }

    Response handle_tgen_diagnostics(proto::PayloadReader& r)
    {
        const uint64_t id = r.u64();
        const auto it = tgens_.find(id);
        if (it == tgens_.end()) {
            return make_fail(ROOTIO_EINVAL, "unknown tgen handle " + std::to_string(id));
        }
        int last_swapped = 0;
        int last_restored = 0;
        uint64_t restore_count = 0;
        char err[kErrCap];
        err[0] = '\0';
        const int rc = api_->tgen_diagnostics(it->second.ptr, &last_swapped, &last_restored,
                                              &restore_count, err, sizeof(err));
        if (rc != 0) return make_fail(rc, err[0] ? std::string(err) : rc_message("rootio_tgen_diagnostics failed", rc));
        proto::PayloadWriter b;
        b.i32(last_swapped);
        b.i32(last_restored);
        b.u64(restore_count);
        return make_ok(b);
    }

    Response handle_tgen_destroy(proto::PayloadReader& r)
    {
        const uint64_t id = r.u64();
        const auto it = tgens_.find(id);
        if (it == tgens_.end()) {
            return make_fail(ROOTIO_EINVAL, "unknown tgen handle " + std::to_string(id));
        }
        rootio_tgen* h = it->second.ptr;
        api_->tgen_destroy(&h); /* void；无论结果都从表里删除 */
        tgens_.erase(it);
        return make_ok();
    }

    const Options& opt_;
    RootIOApi* api_ = nullptr;
    std::string log_path_;
    int conn_fd_ = -1;
    int listen_fd_ = -1;
    bool uds_bound_ = false;
    bool hello_done_ = false;
    uint64_t next_reader_ = 1;
    uint64_t next_result_ = 1;
    uint64_t next_tgen_ = 1;
    std::unordered_map<uint64_t, rootio_reader*> readers_;
    std::unordered_map<uint64_t, rootio_result*> results_;
    std::unordered_map<uint64_t, TgenEntry> tgens_;
};

}  // namespace

int main(int argc, char** argv)
{
    Options opt;
    apply_env_defaults(&opt);
    const int parse_rc = parse_args(argc, argv, &opt);
    if (parse_rc < 0) return 0; /* --help / --version */
    if (parse_rc != 0) {
        print_usage(stderr);
        return 2;
    }

    if (opt.self_check) {
        log_line("self-check mode: rootio_so=%s expect_version=%s root_libdir=%s",
                 opt.rootio_so.c_str(), opt.expect_version.c_str(),
                 opt.root_libdir.c_str());
        return run_self_check(opt);
    }

    std::string log_err;
    if (!redirect_log(opt.log_file, &log_err)) {
        std::fprintf(stderr, "ctpwa-rootio-helper: %s\n", log_err.c_str());
        return 1;
    }

    /* 早期孤儿保护：父进程死亡 -> SIGKILL；并立即核对 expected parent pid。 */
    if (::prctl(PR_SET_PDEATHSIG, SIGKILL) != 0) {
        log_line("warning: prctl(PR_SET_PDEATHSIG) failed: %s", std::strerror(errno));
    }
    const long actual_ppid = static_cast<long>(::getppid());
    if (actual_ppid != opt.parent_pid) {
        log_line("parent pid mismatch: expected=%ld actual=%ld; exiting", opt.parent_pid, actual_ppid);
        return 2;
    }

    struct sigaction sa {};
    sa.sa_handler = on_stop_signal;
    sigemptyset(&sa.sa_mask);
    sa.sa_flags = 0; /* 不使用 SA_RESTART，让阻塞调用被信号中断 */
    ::sigaction(SIGTERM, &sa, nullptr);
    ::sigaction(SIGINT, &sa, nullptr);
    ::signal(SIGPIPE, SIG_IGN);

    const std::string endpoint_desc = opt.use_fd
        ? ("fd:" + std::to_string(opt.fd))
        : ("uds:" + opt.uds_path);
    log_line("starting pid=%ld ppid=%ld rootio_so=%s endpoint=%s max_frame_bytes=%llu io_timeout=%.3f",
             static_cast<long>(::getpid()), actual_ppid, opt.rootio_so.c_str(),
             endpoint_desc.c_str(), static_cast<unsigned long long>(opt.max_frame_bytes),
             opt.io_timeout_sec);

    /* 加载 rootio.so 并解析 C ABI 函数表（不 dlclose）。 */
    void* lib = ::dlopen(opt.rootio_so.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (lib == nullptr) {
        const char* derr = ::dlerror();
        log_line("dlopen failed for %s: %s", opt.rootio_so.c_str(), derr ? derr : "(no dlerror)");
        return 1;
    }
    RootIOApi api;
    std::string missing;
    if (!load_api(lib, &api, &missing)) {
        log_line("rootio.so is missing required C ABI symbols: %s", missing.c_str());
        return 1;
    }
    const char* abi_ver_c = api.abi_version();
    const int abi_major = api.abi_major();
    const char* build_c = api.root_build_version();
    const char* runtime_c = api.runtime_root_version();
    log_line("rootio loaded: abi_version=%s abi_major=%d build=%s runtime=%s",
             abi_ver_c ? abi_ver_c : "(null)", abi_major, build_c ? build_c : "(null)",
             runtime_c ? runtime_c : "(null)");
    if (abi_major != ROOTIO_ABI_MAJOR) {
        log_line("unsupported rootio abi_major=%d (helper requires %d); refusing to serve",
                 abi_major, ROOTIO_ABI_MAJOR);
        return 1;
    }
    {
        char buf[4096];
        char err[kErrCap];
        buf[0] = '\0';
        err[0] = '\0';
        const int rc = api.runtime_libcore_path(buf, sizeof(buf), err, sizeof(err));
        if (rc != 0) {
            log_line("rootio_runtime_libcore_path failed (rc=%d): %s", rc, err);
        } else {
            log_line("runtime libCore=%s", buf);
        }
    }
    {
        char err[kErrCap];
        err[0] = '\0';
        const int rc = api.check(err, sizeof(err));
        if (rc != 0) {
            log_line("rootio_check failed during startup (rc=%d): %s", rc,
                     err[0] ? err : "(no message)");
            return 1;
        }
        log_line("rootio_check ok");
    }

    std::string helper_log = opt.log_file;
    if (helper_log.empty()) helper_log = read_fd2_path();
    if (!helper_log.empty() && helper_log[0] != '/') {
        char cwd[4096];
        if (::getcwd(cwd, sizeof(cwd)) != nullptr) {
            helper_log = std::string(cwd) + "/" + helper_log;
        }
    }

    Server server(opt, &api, helper_log);
    return server.serve();
}
