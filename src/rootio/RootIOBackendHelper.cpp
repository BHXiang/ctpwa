// src/rootio/RootIOBackendHelper.cpp — rootio helper RPC 客户端（纯 C++17 + POSIX）
//
// 实现 doc/MAIN_PROGRAM_ROOTIO_REDESIGN.md §5.7 / §7.4 与 CONTRACT §3/§5：
//   * 端点：`fd:<n>`（接管 launcher 继承的父端 fd，不 dup）或 `uds:<path>`
//     （主动 connect，带超时重试；stale/缺失 socket 给出明确错误）；
//   * 连接后首帧 HELLO：校验 protocol / ABI major/version / 目标 ROOT 版本 /
//     helper PID / parent PID / 日志路径 / rootio_so；
//   * 所有 RPC 用单个 recursive_mutex 串行化；request_id 递增并校验响应配对；
//   * 响应统一 `i32 rc + str err`：rc != 0 抛 RootIOError（含错误码名，连接保持）；
//   * 发送/接收失败（含超时）：关闭 fd、标记 dead（不重连）、错误附 helper 日志
//     尾部（最多 64KB）；后续调用直接重抛 dead 错误；超时时尽力 SIGKILL helper；
//   * 大数组用 proto::send_message / recv_message 自动分块；
//   * 帧上限/超时由 CTPWA_ROOTIO_MAX_FRAME_BYTES / CTPWA_ROOTIO_IO_TIMEOUT /
//     CTPWA_ROOTIO_BUILD_TIMEOUT / CTPWA_ROOTIO_CONNECT_TIMEOUT 覆盖（供测试）。
//
// 本文件不依赖 Python / pybind / ROOT。

#include "RootIOInternal.h"

#include <rootio/RootIOProtocol.h>
#include <rootio/rootio_abi.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#include <fcntl.h>
#include <signal.h>
#include <sys/socket.h>
#include <sys/types.h>
#include <sys/un.h>
#include <unistd.h>

namespace ctpwa::rootio::detail {

namespace {

std::string env_value(const char* name)
{
    const char* v = std::getenv(name);
    return v == nullptr ? std::string() : std::string(v);
}

double env_positive_double(const char* name, double fallback)
{
    const std::string raw = env_value(name);
    if (raw.empty()) return fallback;
    errno = 0;
    char* end = nullptr;
    const double v = std::strtod(raw.c_str(), &end);
    if (errno != 0 || end == raw.c_str() || end == nullptr || *end != '\0' ||
        !(v > 0.0) || !std::isfinite(v)) {
        return fallback;
    }
    return v;
}

uint64_t env_max_frame_bytes(const char* name, uint64_t fallback)
{
    const std::string raw = env_value(name);
    if (raw.empty()) return fallback;
    errno = 0;
    char* end = nullptr;
    const unsigned long long v = std::strtoull(raw.c_str(), &end, 10);
    if (errno != 0 || end == raw.c_str() || end == nullptr || *end != '\0' || v == 0) {
        return fallback;
    }
    return static_cast<uint64_t>(v);
}

std::string format_rc(int32_t rc)
{
    switch (rc) {
    case ROOTIO_OK: return "ROOTIO_OK";
    case ROOTIO_EINVAL: return "ROOTIO_EINVAL";
    case ROOTIO_EIO: return "ROOTIO_EIO";
    case ROOTIO_ENOTFOUND: return "ROOTIO_ENOTFOUND";
    case ROOTIO_ETYPE: return "ROOTIO_ETYPE";
    case ROOTIO_EWRITE: return "ROOTIO_EWRITE";
    case ROOTIO_ERUNTIME: return "ROOTIO_ERUNTIME";
    case ROOTIO_EABI: return "ROOTIO_EABI";
    default: return "ROOTIO_ERR(" + std::to_string(rc) + ")";
    }
}

bool has_nul(const std::string& s)
{
    return s.find('\0') != std::string::npos;
}

bool same_path(const std::string& a, const std::string& b)
{
    if (a == b) return true;
    std::error_code e1;
    std::error_code e2;
    const auto ca = std::filesystem::weakly_canonical(std::filesystem::path(a), e1);
    const auto cb = std::filesystem::weakly_canonical(std::filesystem::path(b), e2);
    if (!e1 && !e2 && ca == cb) return true;
    return false;
}

void check_fits_u32(size_t n, const char* op, const char* what)
{
    if (n > static_cast<size_t>(std::numeric_limits<uint32_t>::max())) {
        throw RootIOError(std::string("rootio helper ") + op + ": " + what +
                          " count " + std::to_string(n) +
                          " exceeds protocol u32 limit");
    }
}

uint64_t checked_mul_u64(uint64_t a, uint64_t b, const char* op, const char* what)
{
    if (a != 0 && b > std::numeric_limits<uint64_t>::max() / a) {
        throw RootIOError(std::string("rootio helper ") + op + ": " + what +
                          " size overflow");
    }
    return a * b;
}

// 用于结束响应体解析时校验没有多余字节（协议 v1 字段固定）。
void expect_end(const proto::PayloadReader& r, const char* op)
{
    if (r.remaining() != 0) {
        throw RootIOError(std::string("rootio helper ") + op +
                          ": malformed response: " + std::to_string(r.remaining()) +
                          " trailing byte(s)");
    }
}

}  // namespace

class HelperBackend final : public Backend {
public:
    explicit HelperBackend(const BuildDescriptor& desc)
        : desc_(desc),
          endpoint_(desc.endpoint),
          helper_log_(desc.helper_log),
          io_timeout_sec_(env_positive_double("CTPWA_ROOTIO_IO_TIMEOUT",
                                              proto::kDefaultIoTimeoutSec)),
          build_timeout_sec_(env_positive_double("CTPWA_ROOTIO_BUILD_TIMEOUT",
                                                 proto::kBuildTimeoutSec)),
          connect_timeout_sec_(env_positive_double("CTPWA_ROOTIO_CONNECT_TIMEOUT",
                                                   15.0)),
          max_frame_bytes_(env_max_frame_bytes("CTPWA_ROOTIO_MAX_FRAME_BYTES",
                                               proto::kDefaultMaxFrameBytes))
    {
        connect_endpoint();
        try {
            enable_nonblocking();
            handshake();
        } catch (...) {
            close_fd_locked();
            throw;
        }
    }

    ~HelperBackend() override
    {
        std::lock_guard<std::recursive_mutex> lk(mu_);
        close_fd_locked();
    }

    HelperBackend(const HelperBackend&) = delete;
    HelperBackend& operator=(const HelperBackend&) = delete;

    // ---- status ----
    BackendStatus status() const override
    {
        std::lock_guard<std::recursive_mutex> lk(mu_);
        BackendStatus s;
        s.backend = "helper";
        s.endpoint = endpoint_;
        s.root_version =
            !root_runtime_version_.empty() ? root_runtime_version_ : desc_.root_version;
        s.so_path = !rootio_so_.empty() ? rootio_so_ : desc_.so_path;
        s.helper_log = !helper_log_.empty() ? helper_log_ : desc_.helper_log;
        return s;
    }

    // ---- reader ----
    uint64_t reader_open(const std::string& path, const std::string& tree) override
    {
        const char* op = "reader_open";
        std::lock_guard<std::recursive_mutex> lk(mu_);
        proto::PayloadWriter req;
        req.str(path);
        req.str(tree);
        const Reply rep = call(proto::kReaderOpen, req.bytes(), op, io_timeout_sec_, false);
        const uint64_t handle = read_body(rep, op, [&](proto::PayloadReader& r) -> uint64_t {
            const uint64_t h = r.u64();
            expect_end(r, op);
            return h;
        });
        if (handle == 0) {
            throw RootIOError("rootio helper reader_open: helper returned null handle "
                              "(0) for '" + path + "'");
        }
        return handle;
    }

    int64_t reader_entries(uint64_t handle) override
    {
        const char* op = "reader_entries";
        std::lock_guard<std::recursive_mutex> lk(mu_);
        proto::PayloadWriter req;
        req.u64(handle);
        const Reply rep = call(proto::kReaderEntries, req.bytes(), op, io_timeout_sec_, false);
        const int64_t entries = read_body(rep, op, [&](proto::PayloadReader& r) -> int64_t {
            const int64_t e = r.i64();
            expect_end(r, op);
            return e;
        });
        if (entries < 0) {
            throw RootIOError("rootio helper reader_entries: helper returned negative "
                              "entries (" + std::to_string(entries) + ")");
        }
        return entries;
    }

    void reader_read_tlv_block(uint64_t handle,
                               const std::vector<std::string>& branches,
                               int64_t offset, int64_t count, double* out) override
    {
        const char* op = "reader_read_tlv_block";
        std::lock_guard<std::recursive_mutex> lk(mu_);
        if (offset < 0 || count < 0) {
            throw RootIOError(std::string("rootio helper ") + op +
                              ": invalid range offset=" + std::to_string(offset) +
                              " count=" + std::to_string(count));
        }
        check_fits_u32(branches.size(), op, "branch");
        const uint64_t expected =
            checked_mul_u64(checked_mul_u64(static_cast<uint64_t>(count),
                                            static_cast<uint64_t>(branches.size()),
                                            op, "momenta"),
                            4, op, "momenta");
        if (expected > 0 && out == nullptr) {
            throw RootIOError(std::string("rootio helper ") + op +
                              ": null output buffer for " + std::to_string(count) +
                              " events");
        }
        proto::PayloadWriter req;
        req.u64(handle);
        req.str_list(branches);
        req.i64(offset);
        req.i64(count);
        const Reply rep = call(proto::kReaderReadTlv, req.bytes(), op, io_timeout_sec_, false);
        read_body(rep, op, [&](proto::PayloadReader& r) {
            const uint64_t got = r.u64();
            if (got != expected) {
                throw RootIOError(std::string("rootio helper ") + op +
                                  ": response carries " + std::to_string(got) +
                                  " doubles, expected " + std::to_string(expected));
            }
            r.read_doubles(out, got);
            expect_end(r, op);
        });
    }

    void reader_read_double(uint64_t handle, const std::string& branch,
                            int64_t offset, int64_t count, double* out) override
    {
        const char* op = "reader_read_double";
        std::lock_guard<std::recursive_mutex> lk(mu_);
        if (offset < 0 || count < 0) {
            throw RootIOError(std::string("rootio helper ") + op +
                              ": invalid range offset=" + std::to_string(offset) +
                              " count=" + std::to_string(count));
        }
        const uint64_t expected = static_cast<uint64_t>(count);
        if (expected > 0 && out == nullptr) {
            throw RootIOError(std::string("rootio helper ") + op +
                              ": null output buffer for " + std::to_string(count) +
                              " values");
        }
        proto::PayloadWriter req;
        req.u64(handle);
        req.str(branch);
        req.i64(offset);
        req.i64(count);
        const Reply rep = call(proto::kReaderReadDouble, req.bytes(), op, io_timeout_sec_, false);
        read_body(rep, op, [&](proto::PayloadReader& r) {
            const uint64_t got = r.u64();
            if (got != expected) {
                throw RootIOError(std::string("rootio helper ") + op +
                                  ": response carries " + std::to_string(got) +
                                  " doubles, expected " + std::to_string(expected));
            }
            r.read_doubles(out, got);
            expect_end(r, op);
        });
    }

    void reader_close(uint64_t handle) override
    {
        const char* op = "reader_close";
        std::lock_guard<std::recursive_mutex> lk(mu_);
        proto::PayloadWriter req;
        req.u64(handle);
        const Reply rep = call(proto::kReaderClose, req.bytes(), op, io_timeout_sec_, false);
        read_body(rep, op, [&](proto::PayloadReader& r) { expect_end(r, op); });
    }

    // ---- result ----
    uint64_t result_open(const std::string& path, const std::string& mode) override
    {
        const char* op = "result_open";
        std::lock_guard<std::recursive_mutex> lk(mu_);
        proto::PayloadWriter req;
        req.str(path);
        req.str(mode);
        const Reply rep = call(proto::kResultOpen, req.bytes(), op, io_timeout_sec_, false);
        const uint64_t handle = read_body(rep, op, [&](proto::PayloadReader& r) -> uint64_t {
            const uint64_t h = r.u64();
            expect_end(r, op);
            return h;
        });
        if (handle == 0) {
            throw RootIOError("rootio helper result_open: helper returned null handle "
                              "(0) for '" + path + "'");
        }
        return handle;
    }

    void result_write_legends(uint64_t handle,
                              const std::vector<std::string>& legends) override
    {
        const char* op = "result_write_legends";
        std::lock_guard<std::recursive_mutex> lk(mu_);
        check_fits_u32(legends.size(), op, "legend");
        proto::PayloadWriter req;
        req.u64(handle);
        req.str_list(legends);
        const Reply rep = call(proto::kResultWriteLegends, req.bytes(), op, io_timeout_sec_, false);
        read_body(rep, op, [&](proto::PayloadReader& r) { expect_end(r, op); });
    }

    void result_write_saved_weight(uint64_t handle,
                                   const SavedWeightData& sw) override
    {
        const char* op = "result_write_saved_weight";
        std::lock_guard<std::recursive_mutex> lk(mu_);
        if (sw.n_events < 0) {
            throw RootIOError(std::string("rootio helper ") + op +
                              ": invalid n_events " + std::to_string(sw.n_events));
        }
        const uint64_t n = static_cast<uint64_t>(sw.n_events);
        check_fits_u32(sw.partial_branch_names.size(), op, "partial branch");
        check_fits_u32(sw.pair_branch_names.size(), op, "pair branch");
        check_fits_u32(sw.mom_names.size(), op, "momentum name");
        if (sw.total_weight.size() != n) {
            throw RootIOError(std::string("rootio helper ") + op +
                              ": total_weight size " +
                              std::to_string(sw.total_weight.size()) +
                              " != n_events " + std::to_string(n));
        }
        const uint64_t n_partials = sw.partial_branch_names.size();
        const uint64_t n_pairs = sw.pair_branch_names.size();
        const uint64_t n_mom = sw.mom_names.size();
        if (sw.partials.size() != checked_mul_u64(n_partials, n, op, "partials")) {
            throw RootIOError(std::string("rootio helper ") + op +
                              ": partials size " +
                              std::to_string(sw.partials.size()) +
                              " != n_partials*n_events");
        }
        if (sw.pair_weights.size() != checked_mul_u64(n_pairs, n, op, "pair_weights")) {
            throw RootIOError(std::string("rootio helper ") + op +
                              ": pair_weights size " +
                              std::to_string(sw.pair_weights.size()) +
                              " != n_pairs*n_events");
        }
        const uint64_t expected_mom =
            checked_mul_u64(checked_mul_u64(n, n_mom, op, "momenta"), 4, op, "momenta");
        if (sw.momenta.size() != expected_mom) {
            throw RootIOError(std::string("rootio helper ") + op +
                              ": momenta size " + std::to_string(sw.momenta.size()) +
                              " != n_events*n_mom*4");
        }

        proto::PayloadWriter req;
        req.u64(handle);
        req.str(sw.tree_title);
        req.i64(sw.n_events);
        req.f64_list(sw.total_weight.data(), sw.total_weight.size());
        req.str_list(sw.partial_branch_names);
        req.f64_list(sw.partials.data(), sw.partials.size());
        req.str_list(sw.pair_branch_names);
        req.f64_list(sw.pair_weights.data(), sw.pair_weights.size());
        req.str_list(sw.mom_names);
        req.f64_list(sw.momenta.data(), sw.momenta.size());
        const Reply rep = call(proto::kResultWriteSavedWeight, req.bytes(), op,
                               io_timeout_sec_, false);
        read_body(rep, op, [&](proto::PayloadReader& r) { expect_end(r, op); });
    }

    void result_write_axis_labels(uint64_t handle, const std::string& dir,
                                  const std::string& xlabel,
                                  const std::string& ylabel) override
    {
        const char* op = "result_write_axis_labels";
        std::lock_guard<std::recursive_mutex> lk(mu_);
        proto::PayloadWriter req;
        req.u64(handle);
        req.str(dir);
        req.str(xlabel);
        req.str(ylabel);
        const Reply rep = call(proto::kResultWriteAxisLabels, req.bytes(), op,
                               io_timeout_sec_, false);
        read_body(rep, op, [&](proto::PayloadReader& r) { expect_end(r, op); });
    }

    void result_write_hist1(uint64_t handle, const std::string& dir,
                            const std::string& name, int nbins, double lo,
                            double hi, const double* contents) override
    {
        const char* op = "result_write_hist1";
        std::lock_guard<std::recursive_mutex> lk(mu_);
        if (nbins < 0) {
            throw RootIOError(std::string("rootio helper ") + op +
                              ": nbins must be >= 0 (got " + std::to_string(nbins) + ")");
        }
        if (nbins > 0 && contents == nullptr) {
            throw RootIOError(std::string("rootio helper ") + op +
                              ": null contents for " + std::to_string(nbins) + " bins");
        }
        proto::PayloadWriter req;
        req.u64(handle);
        req.str(dir);
        req.str(name);
        req.i32(nbins);
        req.f64(lo);
        req.f64(hi);
        req.f64_list(contents, static_cast<uint64_t>(nbins));
        const Reply rep = call(proto::kResultWriteHist1, req.bytes(), op, io_timeout_sec_, false);
        read_body(rep, op, [&](proto::PayloadReader& r) { expect_end(r, op); });
    }

    void result_write_hist2(uint64_t handle, const std::string& dir,
                            const std::string& name, int nx, double lox, double hix,
                            int ny, double loy, double hiy,
                            const double* contents_y_fast) override
    {
        const char* op = "result_write_hist2";
        std::lock_guard<std::recursive_mutex> lk(mu_);
        if (nx < 0 || ny < 0) {
            throw RootIOError(std::string("rootio helper ") + op +
                              ": nx/ny must be >= 0 (got nx=" + std::to_string(nx) +
                              ", ny=" + std::to_string(ny) + ")");
        }
        const uint64_t cells = checked_mul_u64(static_cast<uint64_t>(nx),
                                               static_cast<uint64_t>(ny), op, "hist2");
        if (cells > 0 && contents_y_fast == nullptr) {
            throw RootIOError(std::string("rootio helper ") + op +
                              ": null contents for " + std::to_string(cells) + " bins");
        }
        proto::PayloadWriter req;
        req.u64(handle);
        req.str(dir);
        req.str(name);
        req.i32(nx);
        req.f64(lox);
        req.f64(hix);
        req.i32(ny);
        req.f64(loy);
        req.f64(hiy);
        req.f64_list(contents_y_fast, cells);
        const Reply rep = call(proto::kResultWriteHist2, req.bytes(), op, io_timeout_sec_, false);
        read_body(rep, op, [&](proto::PayloadReader& r) { expect_end(r, op); });
    }

    void result_write_matrix(uint64_t handle, const std::string& name, int n,
                             const double* values_row_major) override
    {
        const char* op = "result_write_matrix";
        std::lock_guard<std::recursive_mutex> lk(mu_);
        if (n < 0) {
            throw RootIOError(std::string("rootio helper ") + op +
                              ": n must be >= 0 (got " + std::to_string(n) + ")");
        }
        const uint64_t cells = checked_mul_u64(static_cast<uint64_t>(n),
                                               static_cast<uint64_t>(n), op, "matrix");
        if (cells > 0 && values_row_major == nullptr) {
            throw RootIOError(std::string("rootio helper ") + op +
                              ": null values for " + std::to_string(n) + "x" +
                              std::to_string(n) + " matrix");
        }
        proto::PayloadWriter req;
        req.u64(handle);
        req.str(name);
        req.i32(n);
        req.f64_list(values_row_major, cells);
        const Reply rep = call(proto::kResultWriteMatrix, req.bytes(), op, io_timeout_sec_, false);
        read_body(rep, op, [&](proto::PayloadReader& r) { expect_end(r, op); });
    }

    void result_write_integrals(uint64_t handle, double N_rec, double W_rec,
                                double N_gen, double W_gen, int n_partials) override
    {
        const char* op = "result_write_integrals";
        std::lock_guard<std::recursive_mutex> lk(mu_);
        if (n_partials < 0) {
            throw RootIOError(std::string("rootio helper ") + op +
                              ": n_partials must be >= 0 (got " +
                              std::to_string(n_partials) + ")");
        }
        proto::PayloadWriter req;
        req.u64(handle);
        req.f64(N_rec);
        req.f64(W_rec);
        req.f64(N_gen);
        req.f64(W_gen);
        req.i32(n_partials);
        const Reply rep = call(proto::kResultWriteIntegrals, req.bytes(), op,
                               io_timeout_sec_, false);
        read_body(rep, op, [&](proto::PayloadReader& r) { expect_end(r, op); });
    }

    void result_close(uint64_t handle) override
    {
        const char* op = "result_close";
        std::lock_guard<std::recursive_mutex> lk(mu_);
        proto::PayloadWriter req;
        req.u64(handle);
        const Reply rep = call(proto::kResultClose, req.bytes(), op, io_timeout_sec_, false);
        read_body(rep, op, [&](proto::PayloadReader& r) { expect_end(r, op); });
    }

    // ---- write_mc_events ----
    void write_mc_events(const std::string& path, const std::string& tree_name,
                         const std::string& tree_title,
                         const std::vector<std::string>& branches,
                         int64_t n_events, const double* momenta,
                         const double* weights) override
    {
        const char* op = "write_mc_events";
        std::lock_guard<std::recursive_mutex> lk(mu_);
        if (n_events < 0) {
            throw RootIOError(std::string("rootio helper ") + op +
                              ": n_events must be >= 0 (got " +
                              std::to_string(n_events) + ")");
        }
        check_fits_u32(branches.size(), op, "branch");
        const uint64_t n = static_cast<uint64_t>(n_events);
        const uint64_t expected_mom =
            checked_mul_u64(checked_mul_u64(n, static_cast<uint64_t>(branches.size()),
                                            op, "momenta"),
                            4, op, "momenta");
        if (expected_mom > 0 && momenta == nullptr) {
            throw RootIOError(std::string("rootio helper ") + op +
                              ": null momenta for " + std::to_string(n_events) +
                              " events");
        }
        const bool has_weights = (weights != nullptr);
        proto::PayloadWriter req;
        req.str(path);
        req.str(tree_name);
        req.str(tree_title);
        req.str_list(branches);
        req.i64(n_events);
        req.f64_list(momenta, expected_mom);
        req.u8(has_weights ? 1u : 0u);
        if (has_weights) req.f64_list(weights, n);
        const Reply rep = call(proto::kWriteMc, req.bytes(), op, io_timeout_sec_, false);
        read_body(rep, op, [&](proto::PayloadReader& r) { expect_end(r, op); });
    }

    // ---- tgen ----
    uint64_t tgen_create(double mother_mass,
                         const std::vector<double>& daughter_masses,
                         uint64_t seed) override
    {
        const char* op = "tgen_create";
        std::lock_guard<std::recursive_mutex> lk(mu_);
        if (daughter_masses.size() > static_cast<size_t>(std::numeric_limits<int>::max())) {
            throw RootIOError(std::string("rootio helper ") + op +
                              ": too many daughter masses (" +
                              std::to_string(daughter_masses.size()) + ")");
        }
        proto::PayloadWriter req;
        req.f64(mother_mass);
        req.f64_list(daughter_masses.data(), daughter_masses.size());
        req.u64(seed);
        const Reply rep = call(proto::kTgenCreate, req.bytes(), op, io_timeout_sec_, false);
        const uint64_t handle = read_body(rep, op, [&](proto::PayloadReader& r) -> uint64_t {
            const uint64_t h = r.u64();
            expect_end(r, op);
            return h;
        });
        if (handle == 0) {
            throw RootIOError("rootio helper tgen_create: helper returned null handle (0)");
        }
        tgen_nf_[handle] = static_cast<int>(daughter_masses.size());
        return handle;
    }

    void tgen_set_seed(uint64_t handle, uint64_t seed) override
    {
        const char* op = "tgen_set_seed";
        std::lock_guard<std::recursive_mutex> lk(mu_);
        require_tgen_handle(handle, op);
        proto::PayloadWriter req;
        req.u64(handle);
        req.u64(seed);
        const Reply rep = call(proto::kTgenSetSeed, req.bytes(), op, io_timeout_sec_, false);
        read_body(rep, op, [&](proto::PayloadReader& r) { expect_end(r, op); });
    }

    double tgen_weight_max(uint64_t handle) override
    {
        const char* op = "tgen_weight_max";
        std::lock_guard<std::recursive_mutex> lk(mu_);
        require_tgen_handle(handle, op);
        proto::PayloadWriter req;
        req.u64(handle);
        const Reply rep = call(proto::kTgenWeightMax, req.bytes(), op, io_timeout_sec_, false);
        return read_body(rep, op, [&](proto::PayloadReader& r) -> double {
            const double v = r.f64();
            expect_end(r, op);
            return v;
        });
    }

    void tgen_generate(uint64_t handle, int64_t n_events, double* out_momenta,
                       double* out_base_weights, int64_t* out_trials) override
    {
        const char* op = "tgen_generate";
        std::lock_guard<std::recursive_mutex> lk(mu_);
        const int expected_nf = require_tgen_handle(handle, op);
        if (n_events < 0) {
            throw RootIOError(std::string("rootio helper ") + op +
                              ": n_events must be >= 0 (got " +
                              std::to_string(n_events) + ")");
        }
        if (n_events > 0) {
            if (out_momenta == nullptr || out_base_weights == nullptr ||
                out_trials == nullptr) {
                throw RootIOError(std::string("rootio helper ") + op +
                                  ": null output buffer for " +
                                  std::to_string(n_events) + " events");
            }
        }
        proto::PayloadWriter req;
        req.u64(handle);
        req.i64(n_events);
        const Reply rep = call(proto::kTgenGenerate, req.bytes(), op, io_timeout_sec_, false);
        read_body(rep, op, [&](proto::PayloadReader& r) {
            const int64_t trials = r.i64();
            const int64_t resp_n = r.i64();
            const int32_t nf = r.i32();
            const uint64_t nmom = r.u64();
            if (resp_n != n_events) {
                throw RootIOError(std::string("rootio helper ") + op +
                                  ": response n_events=" + std::to_string(resp_n) +
                                  " != requested " + std::to_string(n_events));
            }
            if (static_cast<int>(nf) != expected_nf) {
                throw RootIOError(std::string("rootio helper ") + op +
                                  ": response n_daughters=" + std::to_string(nf) +
                                  " != created " + std::to_string(expected_nf));
            }
            if (trials < 0) {
                throw RootIOError(std::string("rootio helper ") + op +
                                  ": response trials is negative (" +
                                  std::to_string(trials) + ")");
            }
            const uint64_t expected_mom = checked_mul_u64(
                checked_mul_u64(static_cast<uint64_t>(n_events),
                                static_cast<uint64_t>(expected_nf), op, "momenta"),
                4, op, "momenta");
            if (nmom != expected_mom) {
                throw RootIOError(std::string("rootio helper ") + op +
                                  ": response carries " + std::to_string(nmom) +
                                  " momenta doubles, expected " +
                                  std::to_string(expected_mom));
            }
            r.read_doubles(out_momenta, nmom);
            const uint64_t nw = r.u64();
            if (nw != static_cast<uint64_t>(n_events)) {
                throw RootIOError(std::string("rootio helper ") + op +
                                  ": response carries " + std::to_string(nw) +
                                  " base weights, expected " +
                                  std::to_string(n_events));
            }
            r.read_doubles(out_base_weights, nw);
            expect_end(r, op);
            if (out_trials != nullptr) *out_trials = trials;
        });
    }

    TGenDiagnostics tgen_diagnostics(uint64_t handle) override
    {
        const char* op = "tgen_diagnostics";
        std::lock_guard<std::recursive_mutex> lk(mu_);
        require_tgen_handle(handle, op);
        proto::PayloadWriter req;
        req.u64(handle);
        const Reply rep = call(proto::kTgenDiagnostics, req.bytes(), op, io_timeout_sec_, false);
        return read_body(rep, op, [&](proto::PayloadReader& r) -> TGenDiagnostics {
            TGenDiagnostics d;
            d.last_swapped = r.i32() != 0;
            d.last_restored = r.i32() != 0;
            d.restore_count = r.u64();
            expect_end(r, op);
            return d;
        });
    }

    void tgen_destroy(uint64_t handle) override
    {
        const char* op = "tgen_destroy";
        std::lock_guard<std::recursive_mutex> lk(mu_);
        proto::PayloadWriter req;
        req.u64(handle);
        try {
            const Reply rep = call(proto::kTgenDestroy, req.bytes(), op, io_timeout_sec_, false);
            read_body(rep, op, [&](proto::PayloadReader& r) { expect_end(r, op); });
        } catch (...) {
            tgen_nf_.erase(handle);
            throw;
        }
        tgen_nf_.erase(handle);
    }

private:
    struct Reply {
        std::vector<uint8_t> bytes;
        size_t body_off = 0;
        proto::PayloadReader reader() const
        {
            return proto::PayloadReader(bytes.data() + body_off, bytes.size() - body_off);
        }
    };

    template <typename Fn>
    auto read_body(const Reply& rep, const char* op, Fn&& fn)
        -> decltype(fn(std::declval<proto::PayloadReader&>()))
    {
        try {
            proto::PayloadReader r = rep.reader();
            return fn(r);
        } catch (const proto::ProtocolError& e) {
            throw RootIOError(std::string("rootio helper ") + op +
                              ": malformed response: " + e.what());
        }
    }

    int require_tgen_handle(uint64_t handle, const char* op) const
    {
        const auto it = tgen_nf_.find(handle);
        if (it == tgen_nf_.end()) {
            throw RootIOError(std::string("rootio helper ") + op +
                              ": unknown tgen handle " + std::to_string(handle));
        }
        return it->second;
    }

    // ---- 连接建立 ----
    void connect_endpoint()
    {
        const std::string& ep = desc_.endpoint;
        if (ep.rfind("fd:", 0) == 0) {
            const std::string num = ep.substr(3);
            if (num.empty()) {
                throw RootIOError("rootio helper: invalid endpoint '" + ep +
                                  "': missing fd number");
            }
            for (char c : num) {
                if (c < '0' || c > '9') {
                    throw RootIOError("rootio helper: invalid endpoint '" + ep +
                                      "': fd number must be digits");
                }
            }
            errno = 0;
            char* end = nullptr;
            const unsigned long long n = std::strtoull(num.c_str(), &end, 10);
            if (errno != 0 || end == nullptr || *end != '\0' ||
                n > static_cast<unsigned long long>(std::numeric_limits<int>::max())) {
                throw RootIOError("rootio helper: invalid endpoint '" + ep +
                                  "': fd number out of range");
            }
            const int fd = static_cast<int>(n);

            int sock_type = 0;
            socklen_t optlen = sizeof(sock_type);
            if (::getsockopt(fd, SOL_SOCKET, SO_TYPE, &sock_type, &optlen) != 0) {
                throw RootIOError("rootio helper: endpoint '" + ep +
                                  "' is not a valid open socket: " +
                                  std::strerror(errno));
            }
            if (sock_type != SOCK_STREAM) {
                ::close(fd);
                throw RootIOError("rootio helper: endpoint '" + ep +
                                  "' is not a SOCK_STREAM socket (SO_TYPE=" +
                                  std::to_string(sock_type) + ")");
            }
            struct sockaddr_storage peer {};
            socklen_t peer_len = sizeof(peer);
            if (::getpeername(fd, reinterpret_cast<struct sockaddr*>(&peer),
                              &peer_len) != 0) {
                const int e = errno;
                ::close(fd);
                throw RootIOError("rootio helper: endpoint '" + ep +
                                  "' is not a connected socket: " +
                                  std::strerror(e));
            }
            if (::fcntl(fd, F_SETFD, FD_CLOEXEC) != 0) {
                const int e = errno;
                ::close(fd);
                throw RootIOError("rootio helper: cannot set FD_CLOEXEC on endpoint '" +
                                  ep + "': " + std::strerror(e));
            }
            fd_ = fd;
            return;
        }

        if (ep.rfind("uds:", 0) == 0) {
            std::string path = ep.substr(4);
            if (path.empty()) {
                throw RootIOError("rootio helper: invalid endpoint '" + ep +
                                  "': missing UDS path");
            }
            if (!path.empty() && path[0] != '/') {
                std::error_code ec;
                const auto abs = std::filesystem::absolute(path, ec);
                if (ec) {
                    throw RootIOError("rootio helper: cannot resolve UDS path '" +
                                      path + "': " + ec.message());
                }
                path = abs.lexically_normal().string();
            }
            fd_ = connect_uds(path);
            if (::fcntl(fd_, F_SETFD, FD_CLOEXEC) != 0) {
                const int e = errno;
                close_fd_locked();
                throw RootIOError("rootio helper: cannot set FD_CLOEXEC on UDS socket: " +
                                  std::string(std::strerror(e)));
            }
            return;
        }

        throw RootIOError("rootio helper: unsupported endpoint '" + ep +
                          "': expected 'fd:<n>' or 'uds:<path>'");
    }

    int connect_uds(const std::string& path)
    {
        struct sockaddr_un addr {};
        addr.sun_family = AF_UNIX;
        if (path.size() >= sizeof(addr.sun_path)) {
            throw RootIOError("rootio helper connect failed: UDS path too long (" +
                              std::to_string(path.size()) + " bytes; max " +
                              std::to_string(sizeof(addr.sun_path) - 1) + "): " + path);
        }
        std::memcpy(addr.sun_path, path.c_str(), path.size() + 1);

        const auto deadline = std::chrono::steady_clock::now() +
                              std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                                  std::chrono::duration<double>(connect_timeout_sec_));
        int last_errno = 0;
        bool timed_out = false;
        for (;;) {
            const int fd = ::socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
            if (fd < 0) {
                throw RootIOError(std::string("rootio helper connect failed: socket() "
                                              "failed: ") +
                                  std::strerror(errno));
            }
            if (::connect(fd, reinterpret_cast<struct sockaddr*>(&addr),
                          sizeof(addr)) == 0) {
                return fd;
            }
            last_errno = errno;
            ::close(fd);
            // 非瞬时错误直接失败；ENOENT/ECONNREFUSED/EAGAIN 等重试到超时。
            if (last_errno == EACCES || last_errno == ENOTSOCK ||
                last_errno == ENAMETOOLONG || last_errno == EPROTOTYPE ||
                last_errno == EINVAL || last_errno == ELOOP) {
                break;
            }
            if (std::chrono::steady_clock::now() >= deadline) {
                timed_out = true;
                break;
            }
            ::usleep(25000);  // 25ms
        }

        std::string msg = "rootio helper connect failed (endpoint=uds:" + path + "): ";
        if (timed_out) {
            msg += "timed out after " + std::to_string(connect_timeout_sec_) +
                   "s waiting for helper (last error: " +
                   std::strerror(last_errno) + ")";
        } else {
            msg += std::strerror(last_errno);
        }
        msg += "; check that ctpwa-rootio-helper is running and listening on the "
               "UDS path";
        throw RootIOError(msg);
    }

    // ---- HELLO ----
    // 协议层的 send_message/recv_message 只在 EAGAIN/EWOULDBLOCK 时走 poll 超时；
    // 因此必须把连接置于非阻塞模式，per-call 超时（CTPWA_ROOTIO_IO_TIMEOUT /
    // CTPWA_ROOTIO_BUILD_TIMEOUT）才真正生效。
    void enable_nonblocking()
    {
        const int fl = ::fcntl(fd_, F_GETFL, 0);
        if (fl < 0) {
            throw RootIOError("rootio helper: fcntl(F_GETFL) failed on endpoint '" +
                              endpoint_ + "': " + std::strerror(errno));
        }
        if (::fcntl(fd_, F_SETFL, fl | O_NONBLOCK) != 0) {
            throw RootIOError("rootio helper: fcntl(F_SETFL, O_NONBLOCK) failed on "
                              "endpoint '" + endpoint_ + "': " + std::strerror(errno));
        }
    }

    void handshake()
    {
        proto::PayloadWriter req;
        req.u32(static_cast<uint32_t>(ROOTIO_PROTOCOL_VERSION));
        req.u32(static_cast<uint32_t>(desc_.abi_major));
        req.str(desc_.abi_version);
        req.str(desc_.root_version);

        Reply rep;
        try {
            rep = call(proto::kHello, req.bytes(), "HELLO", build_timeout_sec_, true);
        } catch (const RootIOError&) {
            // call() 的 handshake 分支已构造 "rootio helper HELLO failed: ..." 并
            // 关闭 fd / 标记 dead。
            throw;
        }

        struct HelloData {
            uint32_t protocol_version = 0;
            std::string abi_version;
            uint32_t abi_major = 0;
            std::string root_build_version;
            std::string root_runtime_version;
            std::string helper_log;
            std::string rootio_so;
            int64_t helper_pid = 0;
            int64_t parent_pid = 0;
        };

        HelloData hd;
        try {
            hd = read_body(rep, "HELLO", [&](proto::PayloadReader& r) -> HelloData {
                HelloData h;
                h.protocol_version = r.u32();
                h.abi_version = r.str();
                h.abi_major = r.u32();
                h.root_build_version = r.str();
                h.root_runtime_version = r.str();
                h.helper_log = r.str();
                h.rootio_so = r.str();
                h.helper_pid = r.i64();
                h.parent_pid = r.i64();
                expect_end(r, "HELLO");
                return h;
            });
        } catch (const RootIOError& e) {
            helper_log_ = desc_.helper_log;
            std::string msg = "rootio helper HELLO failed: ";
            msg += e.what();
            msg += log_suffix_locked();
            dead_ = true;
            dead_message_ = msg;
            throw RootIOError(msg);
        }

        std::vector<std::string> problems;
        if (hd.protocol_version != static_cast<uint32_t>(ROOTIO_PROTOCOL_VERSION)) {
            problems.push_back("protocol_version=" + std::to_string(hd.protocol_version) +
                               ", expected " +
                               std::to_string(ROOTIO_PROTOCOL_VERSION));
        }
        if (hd.protocol_version != static_cast<uint32_t>(desc_.protocol_version)) {
            problems.push_back("protocol_version=" + std::to_string(hd.protocol_version) +
                               " != descriptor " +
                               std::to_string(desc_.protocol_version));
        }
        if (hd.abi_major != static_cast<uint32_t>(ROOTIO_ABI_MAJOR)) {
            problems.push_back("abi_major=" + std::to_string(hd.abi_major) +
                               ", expected " + std::to_string(ROOTIO_ABI_MAJOR));
        }
        if (hd.abi_major != static_cast<uint32_t>(desc_.abi_major)) {
            problems.push_back("abi_major=" + std::to_string(hd.abi_major) +
                               " != descriptor " + std::to_string(desc_.abi_major));
        }
        if (hd.abi_version.empty()) {
            problems.push_back("empty abi_version in HELLO response");
        } else if (!desc_.abi_version.empty() && hd.abi_version != desc_.abi_version) {
            problems.push_back("abi_version='" + hd.abi_version +
                               "', expected '" + desc_.abi_version + "'");
        }
        if (hd.root_build_version != desc_.root_version) {
            problems.push_back("root_build_version='" + hd.root_build_version +
                               "', expected '" + desc_.root_version + "'");
        }
        if (hd.root_runtime_version != desc_.root_version) {
            problems.push_back("root_runtime_version='" + hd.root_runtime_version +
                               "', expected '" + desc_.root_version + "'");
        }
        if (hd.helper_pid <= 0) {
            problems.push_back("invalid helper_pid=" + std::to_string(hd.helper_pid));
        }
        if (hd.parent_pid != static_cast<int64_t>(::getpid())) {
            problems.push_back("parent_pid=" + std::to_string(hd.parent_pid) +
                               ", expected " +
                               std::to_string(static_cast<long long>(::getpid())));
        }
        if (has_nul(hd.helper_log)) {
            problems.push_back("helper_log contains an embedded NUL byte");
        }
        if (has_nul(hd.rootio_so)) {
            problems.push_back("rootio_so contains an embedded NUL byte");
        }
        if (!hd.rootio_so.empty() && !desc_.so_path.empty() &&
            !same_path(hd.rootio_so, desc_.so_path)) {
            problems.push_back("rootio_so='" + hd.rootio_so + "', expected '" +
                               desc_.so_path + "'");
        }
        if (!problems.empty()) {
            helper_log_ = hd.helper_log.empty() ? desc_.helper_log : hd.helper_log;
            std::string msg = "rootio helper HELLO failed: ";
            for (size_t i = 0; i < problems.size(); ++i) {
                if (i) msg += "; ";
                msg += problems[i];
            }
            msg += log_suffix_locked();
            dead_ = true;
            dead_message_ = msg;
            close_fd_locked();
            throw RootIOError(msg);
        }

        abi_version_ = hd.abi_version;
        abi_major_ = static_cast<int>(hd.abi_major);
        root_build_version_ = hd.root_build_version;
        root_runtime_version_ = hd.root_runtime_version;
        helper_pid_ = static_cast<pid_t>(hd.helper_pid);
        parent_pid_ = static_cast<pid_t>(hd.parent_pid);
        helper_log_ = hd.helper_log.empty() ? desc_.helper_log : hd.helper_log;
        rootio_so_ = hd.rootio_so.empty() ? desc_.so_path : hd.rootio_so;
    }

    // ---- RPC 核心 ----
    void close_fd_locked()
    {
        if (fd_ >= 0) {
            ::close(fd_);
            fd_ = -1;
        }
    }

    std::string log_suffix_locked() const
    {
        const std::string log = !helper_log_.empty() ? helper_log_ : desc_.helper_log;
        std::string msg = "; helper_log=";
        msg += log.empty() ? "<none>" : log;
        const std::string tail = log.empty() ? std::string() : read_log_tail(log, 65536);
        if (tail.empty()) {
            msg += "; log tail: <empty or unavailable>";
        } else {
            msg += "; log tail:\n";
            msg += tail;
        }
        return msg;
    }

    [[noreturn]] void fail_connection_locked(const char* prefix, const char* op,
                                             const std::string& reason, bool timeout)
    {
        if (fd_ >= 0) ::close(fd_);
        fd_ = -1;
        std::string msg(prefix);
        if (std::strcmp(prefix, "rootio helper HELLO failed: ") != 0) {
            msg += "op=";
            msg += op;
            msg += ": ";
        }
        msg += reason;
        if (timeout) {
            msg += "; helper timed out";
            if (helper_pid_ > 0) {
                if (::kill(helper_pid_, SIGKILL) == 0) {
                    msg += " (pid " + std::to_string(static_cast<long long>(helper_pid_)) +
                           " killed)";
                } else {
                    msg += " (failed to kill helper pid " +
                           std::to_string(static_cast<long long>(helper_pid_)) + ": " +
                           std::strerror(errno) + ")";
                }
            }
        }
        msg += log_suffix_locked();
        dead_ = true;
        dead_message_ = msg;
        throw RootIOError(msg);
    }

    [[noreturn]] void fail_handshake_rc_locked(int32_t rc, const std::string& err)
    {
        std::string msg = "rootio helper HELLO failed: ";
        msg += err.empty() ? std::string("helper rejected handshake") : err;
        msg += " [" + format_rc(rc) + "]";
        msg += log_suffix_locked();
        if (fd_ >= 0) ::close(fd_);
        fd_ = -1;
        dead_ = true;
        dead_message_ = msg;
        throw RootIOError(msg);
    }

    void ensure_alive_locked() const
    {
        if (dead_) throw RootIOError(dead_message_);
        if (fd_ < 0) {
            throw RootIOError("rootio helper died/disconnected: connection is closed");
        }
    }

    // 发送一条请求并接收一条响应（校验 msg_type/request_id/响应头）。
    // 成功：返回完整 payload 字节与 body 偏移。
    // 失败：handshake=true 抛 "rootio helper HELLO failed: ..."；否则抛
    //       "rootio helper <op>: <err> [ROOTIO_...]"（业务错误，连接保持）或
    //       "rootio helper died/disconnected: op=...: ..."（连接/协议致命错误，置 dead）。
    Reply call(uint16_t msg_type, const std::vector<uint8_t>& payload, const char* op,
               double timeout_sec, bool handshake)
    {
        std::lock_guard<std::recursive_mutex> lk(mu_);
        if (dead_) throw RootIOError(dead_message_);
        if (fd_ < 0) {
            throw RootIOError("rootio helper died/disconnected: connection is closed");
        }
        const uint64_t request_id = next_request_id_++;

        std::string err;
        if (!proto::send_message(fd_, msg_type, 0, request_id, payload, timeout_sec, &err,
                                 proto::kDefaultChunkBytes, max_frame_bytes_)) {
            const bool timeout = err.find("timeout") != std::string::npos;
            const std::string reason = err.empty() ? std::string("send failed") : err;
            if (handshake) {
                fail_connection_locked("rootio helper HELLO failed: ", op,
                                       reason, timeout);
            }
            fail_connection_locked("rootio helper died/disconnected: ", op,
                                   reason, timeout);
        }

        uint16_t resp_type = 0;
        uint32_t resp_flags = 0;
        uint64_t resp_request_id = 0;
        std::vector<uint8_t> resp_payload;
        err.clear();
        if (!proto::recv_message(fd_, &resp_type, &resp_flags, &resp_request_id,
                                 &resp_payload, timeout_sec, &err, max_frame_bytes_)) {
            const bool timeout = err.find("timeout") != std::string::npos;
            const std::string reason = err.empty() ? std::string("receive failed") : err;
            if (handshake) {
                fail_connection_locked("rootio helper HELLO failed: ", op,
                                       reason, timeout);
            }
            fail_connection_locked("rootio helper died/disconnected: ", op,
                                   reason, timeout);
        }

        if (resp_type != msg_type) {
            const std::string reason =
                "protocol error: response msg_type=" + std::to_string(resp_type) +
                ", expected " + std::to_string(msg_type);
            if (handshake) {
                fail_connection_locked("rootio helper HELLO failed: ", op, reason, false);
            }
            fail_connection_locked("rootio helper died/disconnected: ", op, reason, false);
        }
        if (resp_request_id != request_id) {
            const std::string reason =
                "protocol error: response request_id=" +
                std::to_string(resp_request_id) + ", expected " +
                std::to_string(request_id);
            if (handshake) {
                fail_connection_locked("rootio helper HELLO failed: ", op, reason, false);
            }
            fail_connection_locked("rootio helper died/disconnected: ", op, reason, false);
        }

        // 统一响应头：i32 rc + str err。先在不分配内存的前提下校验长度。
        if (resp_payload.size() < 8) {
            const std::string reason =
                "protocol error: response payload too small for rc/err head (" +
                std::to_string(resp_payload.size()) + " bytes)";
            if (handshake) {
                fail_connection_locked("rootio helper HELLO failed: ", op, reason, false);
            }
            fail_connection_locked("rootio helper died/disconnected: ", op, reason, false);
        }
        const uint32_t err_len = proto::detail::get_u32(resp_payload.data() + 4);
        if (static_cast<size_t>(err_len) > resp_payload.size() - 8) {
            const std::string reason =
                "protocol error: response err string length " +
                std::to_string(err_len) + " exceeds payload";
            if (handshake) {
                fail_connection_locked("rootio helper HELLO failed: ", op, reason, false);
            }
            fail_connection_locked("rootio helper died/disconnected: ", op, reason, false);
        }

        proto::ResponseHead head;
        try {
            proto::PayloadReader pr(resp_payload);
            head = proto::read_response_head(pr);
        } catch (const proto::ProtocolError& e) {
            const std::string reason = std::string("malformed response head: ") + e.what();
            if (handshake) {
                fail_connection_locked("rootio helper HELLO failed: ", op, reason, false);
            }
            fail_connection_locked("rootio helper died/disconnected: ", op, reason, false);
        }

        if (head.rc != 0) {
            if (handshake) {
                fail_handshake_rc_locked(head.rc, head.err);
            }
            throw RootIOError(std::string("rootio helper ") + op + ": " +
                              (head.err.empty() ? std::string("operation failed")
                                                : head.err) +
                              " [" + format_rc(head.rc) + "]");
        }
        if ((resp_flags & proto::kFlagError) != 0) {
            const std::string reason =
                "protocol error: helper set kFlagError with rc=0";
            if (handshake) {
                fail_connection_locked("rootio helper HELLO failed: ", op, reason, false);
            }
            fail_connection_locked("rootio helper died/disconnected: ", op, reason, false);
        }

        Reply rep;
        rep.body_off = 8 + static_cast<size_t>(err_len);
        rep.bytes = std::move(resp_payload);
        return rep;
    }

    BuildDescriptor desc_;
    std::string endpoint_;
    std::string helper_log_;
    std::string rootio_so_;
    std::string abi_version_;
    std::string root_build_version_;
    std::string root_runtime_version_;
    int abi_major_ = 0;
    pid_t helper_pid_ = 0;
    pid_t parent_pid_ = 0;

    double io_timeout_sec_ = proto::kDefaultIoTimeoutSec;
    double build_timeout_sec_ = proto::kBuildTimeoutSec;
    double connect_timeout_sec_ = 15.0;
    uint64_t max_frame_bytes_ = proto::kDefaultMaxFrameBytes;

    mutable std::recursive_mutex mu_;
    int fd_ = -1;
    uint64_t next_request_id_ = 1;
    bool dead_ = false;
    std::string dead_message_;
    std::unordered_map<uint64_t, int> tgen_nf_;
};

std::unique_ptr<Backend> create_helper_backend(const BuildDescriptor& desc)
{
    return std::make_unique<HelperBackend>(desc);
}

}  // namespace ctpwa::rootio::detail
