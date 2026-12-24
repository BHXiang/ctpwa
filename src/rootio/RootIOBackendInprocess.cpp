// src/rootio/RootIOBackendInprocess.cpp — in-process rootio backend（显式 opt-in）
//
// 实现 doc/MAIN_PROGRAM_ROOTIO_REDESIGN.md §5.7 / §7.2 与 CONTRACT §5：
//   * dlopen 之前先做环境收敛：ROOTSYS=root_prefix、LD_LIBRARY_PATH 前置
//     root_libdir（去重）、删除 ROOT_INCLUDE_PATH；
//   * dlopen(so_path, RTLD_NOW | RTLD_LOCAL) + dlsym 完整 ABI 函数表；
//   * ABI/版本门禁：abi_major==2（且等于描述符）、abi_version 若给定须一致、
//     build/runtime ROOT 版本 == 描述符 root_version、runtime libCore 所在目录
//     realpath == 描述符 root_libdir realpath；
//   * /proc/self/maps 扫描：任何已映射 ROOT 库（含 libCore）realpath 不在目标
//     root_libdir 下即拒绝（rootio_check 前后各扫一次，避免在异版 ROOT 上触发
//     TROOT 初始化）；
//   * 句柄表（id -> rootio_reader/result/tgen*）+ recursive_mutex；
//   * 永不 dlclose（避免 ROOT/Cling 全局析构顺序崩溃）。
//
// 本文件不依赖 Python / pybind / torch；仅使用 dlfcn/POSIX。

#include "RootIOInternal.h"

#include <rootio/rootio_abi.h>

#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <filesystem>
#include <fstream>
#include <limits>
#include <limits.h>
#include <mutex>
#include <sstream>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include <unistd.h>

namespace ctpwa::rootio::detail {

namespace {

std::string env_value(const char* name)
{
    const char* v = std::getenv(name);
    return v == nullptr ? std::string() : std::string(v);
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

std::string op_error(const char* op, int rc, const char* err)
{
    std::string msg = std::string("rootio inprocess ") + op + ": ";
    msg += (err != nullptr && err[0] != '\0') ? std::string(err)
                                              : std::string("operation failed");
    msg += " [" + format_rc(rc) + "]";
    return msg;
}

std::string realpath_or_empty(const std::string& path)
{
    if (path.empty()) return {};
    char buf[PATH_MAX];
    if (::realpath(path.c_str(), buf) == nullptr) return {};
    return std::string(buf);
}

bool is_path_under_dir(const std::string& path, const std::string& dir)
{
    if (dir.empty() || path.empty()) return false;
    if (path == dir) return true;
    if (dir == "/") return path[0] == '/' && path.size() > 1;
    if (path.size() <= dir.size()) return false;
    if (path.compare(0, dir.size(), dir) != 0) return false;
    return path[dir.size()] == '/';
}

// 需要来自目标 root_libdir 的 ROOT 库名（basename 前缀匹配）。至少覆盖 libCore；
// 额外覆盖其它关键 ROOT 库以捕捉异 prefix/异版栈混用。
bool is_root_lib_basename(const std::string& base)
{
    static const char* const kPrefixes[] = {
        "libCore.so",      "libRIO.so",       "libTree.so",
        "libHist.so",      "libMatrix.so",    "libPhysics.so",
        "libNet.so",       "libCling.so",     "libMathCore.so",
        "libTreePlayer.so", "libGraf.so",     "libGraf3d.so",
        "libGpad.so",      "libGeom.so",      "libEG.so",
        "libMinuit.so",    "libMinuit2.so",
    };
    for (const char* p : kPrefixes) {
        if (base.rfind(p, 0) == 0) return true;
    }
    return false;
}

BuildDescriptor normalize_descriptor(const BuildDescriptor& in)
{
    BuildDescriptor d = in;
    if (d.backend.empty()) d.backend = "inprocess";
    if (d.backend != "inprocess") {
        throw RootIOError("rootio inprocess: descriptor backend='" + d.backend +
                          "' but in-process backend was requested");
    }
    if (d.protocol_version != ROOTIO_PROTOCOL_VERSION) {
        throw RootIOError("rootio inprocess: unsupported protocol_version=" +
                          std::to_string(d.protocol_version) + " (expected " +
                          std::to_string(ROOTIO_PROTOCOL_VERSION) + ")");
    }
    if (d.abi_major != ROOTIO_ABI_MAJOR) {
        throw RootIOError("rootio inprocess: descriptor abi_major=" +
                          std::to_string(d.abi_major) + " is incompatible (expected " +
                          std::to_string(ROOTIO_ABI_MAJOR) + ")");
    }
    if (d.so_path.empty()) {
        throw RootIOError("rootio inprocess: descriptor so_path is empty");
    }
    if (d.root_prefix.empty()) {
        throw RootIOError("rootio inprocess: descriptor root_prefix is empty");
    }
    if (d.root_libdir.empty()) {
        throw RootIOError("rootio inprocess: descriptor root_libdir is empty");
    }
    if (d.root_version.empty()) {
        throw RootIOError("rootio inprocess: descriptor root_version is empty");
    }
    d.so_path = detail::normalize_path(d.so_path);
    d.root_prefix = detail::normalize_path(d.root_prefix);
    d.root_libdir = detail::normalize_path(d.root_libdir);
    return d;
}

const char* const kNoNames[1] = {""};
const double kZeroDouble = 0.0;

void validate_saved_weight_backend(const SavedWeightData& sw, const char* op)
{
    if (sw.n_events < 0) {
        throw RootIOError(std::string("rootio inprocess ") + op +
                          ": n_events must be >= 0 (got " +
                          std::to_string(sw.n_events) + ")");
    }
    const uint64_t n = static_cast<uint64_t>(sw.n_events);
    const size_t n_partials = sw.partial_branch_names.size();
    const size_t n_pairs = sw.pair_branch_names.size();
    const size_t n_mom = sw.mom_names.size();
    if (sw.total_weight.size() != n || sw.partials.size() != n_partials * n ||
        sw.pair_weights.size() != n_pairs * n || sw.momenta.size() != n * n_mom * 4) {
        throw RootIOError(std::string("rootio inprocess ") + op +
                          ": inconsistent SavedWeightData array sizes "
                          "(n_events=" + std::to_string(sw.n_events) +
                          ", total_weight=" + std::to_string(sw.total_weight.size()) +
                          ", partials=" + std::to_string(sw.partials.size()) +
                          ", pair_weights=" + std::to_string(sw.pair_weights.size()) +
                          ", momenta=" + std::to_string(sw.momenta.size()) + ")");
    }
    if (n_partials > static_cast<size_t>(std::numeric_limits<int>::max()) ||
        n_pairs > static_cast<size_t>(std::numeric_limits<int>::max()) ||
        n_mom > static_cast<size_t>(std::numeric_limits<int>::max())) {
        throw RootIOError(std::string("rootio inprocess ") + op +
                          ": branch/momentum count exceeds int range");
    }
}

}  // namespace

class InprocessBackend final : public Backend {
public:
    explicit InprocessBackend(const BuildDescriptor& desc)
        : desc_(normalize_descriptor(desc))
    {
        converge_environment();
        open_library();
        load_symbols();
        validate_loaded_library();
    }

    ~InprocessBackend() override = default;

    InprocessBackend(const InprocessBackend&) = delete;
    InprocessBackend& operator=(const InprocessBackend&) = delete;

    // ---- status ----
    BackendStatus status() const override
    {
        std::lock_guard<std::recursive_mutex> lk(mu_);
        BackendStatus s;
        s.backend = "inprocess";
        s.endpoint = "";
        s.root_version = desc_.root_version;
        s.so_path = desc_.so_path;
        s.helper_log = "";
        return s;
    }

    // ---- reader ----
    uint64_t reader_open(const std::string& path, const std::string& tree) override
    {
        const char* op = "reader_open";
        std::lock_guard<std::recursive_mutex> lk(mu_);
        rootio_reader* h = nullptr;
        char err[2048];
        err[0] = '\0';
        const int rc =
            api_.reader_open(path.c_str(), tree.c_str(), &h, err, sizeof(err));
        if (rc != 0) throw RootIOError(rc, op_error(op, rc, err));
        if (h == nullptr) {
            throw RootIOError(std::string("rootio inprocess ") + op +
                              ": rootio_reader_open returned OK but null handle");
        }
        const uint64_t id = allocate_id();
        readers_[id] = h;
        return id;
    }

    int64_t reader_entries(uint64_t handle) override
    {
        const char* op = "reader_entries";
        std::lock_guard<std::recursive_mutex> lk(mu_);
        rootio_reader* h = find_reader(handle, op);
        int64_t entries = 0;
        char err[2048];
        err[0] = '\0';
        const int rc = api_.reader_entries(h, &entries, err, sizeof(err));
        if (rc != 0) throw RootIOError(rc, op_error(op, rc, err));
        if (entries < 0) {
            throw RootIOError(std::string("rootio inprocess ") + op +
                              ": negative entries returned (" +
                              std::to_string(entries) + ")");
        }
        return entries;
    }

    void reader_read_tlv_block(uint64_t handle,
                               const std::vector<std::string>& branches,
                               int64_t offset, int64_t count, double* out) override
    {
        const char* op = "reader_read_tlv_block";
        std::lock_guard<std::recursive_mutex> lk(mu_);
        rootio_reader* h = find_reader(handle, op);
        if (offset < 0 || count < 0) {
            throw RootIOError(std::string("rootio inprocess ") + op +
                              ": invalid range offset=" + std::to_string(offset) +
                              " count=" + std::to_string(count));
        }
        if (branches.size() > static_cast<size_t>(std::numeric_limits<int>::max())) {
            throw RootIOError(std::string("rootio inprocess ") + op +
                              ": too many branches (" +
                              std::to_string(branches.size()) + ")");
        }
        const uint64_t per_event = static_cast<uint64_t>(branches.size()) * 4ull;
        if (count > 0 && per_event > 0 &&
            static_cast<uint64_t>(count) >
                std::numeric_limits<uint64_t>::max() / per_event) {
            throw RootIOError(std::string("rootio inprocess ") + op +
                              ": output size overflows uint64");
        }
        const uint64_t expected = static_cast<uint64_t>(count) * per_event;
        if (expected > 0 && out == nullptr) {
            throw RootIOError(std::string("rootio inprocess ") + op +
                              ": null output buffer for " + std::to_string(count) +
                              " events");
        }
        std::vector<const char*> ptrs;
        ptrs.reserve(branches.size());
        for (const std::string& s : branches) ptrs.push_back(s.c_str());
        const char* const* names = ptrs.empty() ? kNoNames : ptrs.data();
        double dummy = 0.0;
        double* out_ptr = out != nullptr ? out : &dummy;
        char err[2048];
        err[0] = '\0';
        const int rc = api_.reader_read_tlv_block(
            h, names, static_cast<int>(branches.size()), offset, count, out_ptr, err,
            sizeof(err));
        if (rc != 0) throw RootIOError(rc, op_error(op, rc, err));
    }

    void reader_read_double(uint64_t handle, const std::string& branch,
                            int64_t offset, int64_t count, double* out) override
    {
        const char* op = "reader_read_double";
        std::lock_guard<std::recursive_mutex> lk(mu_);
        rootio_reader* h = find_reader(handle, op);
        if (offset < 0 || count < 0) {
            throw RootIOError(std::string("rootio inprocess ") + op +
                              ": invalid range offset=" + std::to_string(offset) +
                              " count=" + std::to_string(count));
        }
        if (count > 0 && out == nullptr) {
            throw RootIOError(std::string("rootio inprocess ") + op +
                              ": null output buffer for " + std::to_string(count) +
                              " values");
        }
        double dummy = 0.0;
        double* out_ptr = out != nullptr ? out : &dummy;
        char err[2048];
        err[0] = '\0';
        const int rc = api_.reader_read_double(h, branch.c_str(), offset, count,
                                               out_ptr, err, sizeof(err));
        if (rc != 0) throw RootIOError(rc, op_error(op, rc, err));
    }

    void reader_close(uint64_t handle) override
    {
        const char* op = "reader_close";
        std::lock_guard<std::recursive_mutex> lk(mu_);
        const auto it = readers_.find(handle);
        if (it == readers_.end()) {
            throw RootIOError(std::string("rootio inprocess ") + op +
                              ": unknown reader handle " + std::to_string(handle));
        }
        rootio_reader* h = it->second;
        readers_.erase(it);
        api_.reader_close(&h);  // void；ABI 内部把 *h 置 NULL
    }

    // ---- result ----
    uint64_t result_open(const std::string& path, const std::string& mode) override
    {
        const char* op = "result_open";
        std::lock_guard<std::recursive_mutex> lk(mu_);
        rootio_result* h = nullptr;
        char err[2048];
        err[0] = '\0';
        const int rc = api_.result_open(path.c_str(), mode.c_str(), &h, err, sizeof(err));
        if (rc != 0) throw RootIOError(rc, op_error(op, rc, err));
        if (h == nullptr) {
            throw RootIOError(std::string("rootio inprocess ") + op +
                              ": rootio_result_open returned OK but null handle");
        }
        const uint64_t id = allocate_id();
        results_[id] = h;
        return id;
    }

    void result_write_legends(uint64_t handle,
                              const std::vector<std::string>& legends) override
    {
        const char* op = "result_write_legends";
        std::lock_guard<std::recursive_mutex> lk(mu_);
        rootio_result* h = find_result(handle, op);
        if (legends.size() > static_cast<size_t>(std::numeric_limits<int>::max())) {
            throw RootIOError(std::string("rootio inprocess ") + op +
                              ": too many legends (" +
                              std::to_string(legends.size()) + ")");
        }
        std::vector<const char*> ptrs;
        ptrs.reserve(legends.size());
        for (const std::string& s : legends) ptrs.push_back(s.c_str());
        const char* const* names = ptrs.empty() ? kNoNames : ptrs.data();
        char err[2048];
        err[0] = '\0';
        const int rc = api_.result_write_legends(h, names,
                                                 static_cast<int>(legends.size()), err,
                                                 sizeof(err));
        if (rc != 0) throw RootIOError(rc, op_error(op, rc, err));
    }

    void result_write_saved_weight(uint64_t handle,
                                   const SavedWeightData& sw) override
    {
        const char* op = "result_write_saved_weight";
        std::lock_guard<std::recursive_mutex> lk(mu_);
        rootio_result* h = find_result(handle, op);
        validate_saved_weight_backend(sw, op);

        std::vector<const char*> partial_ptrs;
        partial_ptrs.reserve(sw.partial_branch_names.size());
        for (const std::string& s : sw.partial_branch_names) partial_ptrs.push_back(s.c_str());
        std::vector<const char*> pair_ptrs;
        pair_ptrs.reserve(sw.pair_branch_names.size());
        for (const std::string& s : sw.pair_branch_names) pair_ptrs.push_back(s.c_str());
        std::vector<const char*> mom_ptrs;
        mom_ptrs.reserve(sw.mom_names.size());
        for (const std::string& s : sw.mom_names) mom_ptrs.push_back(s.c_str());

        double dummy = 0.0;
        rootio_saved_weight c{};
        c.struct_size = static_cast<uint32_t>(sizeof(rootio_saved_weight));
        c.flags = 0;
        c.tree_title = sw.tree_title.c_str();
        c.n_events = sw.n_events;
        c.total_weight = sw.total_weight.empty() ? &dummy : sw.total_weight.data();
        c.n_partials = static_cast<int>(sw.partial_branch_names.size());
        c.partial_branch_names = partial_ptrs.empty() ? kNoNames : partial_ptrs.data();
        c.partials = sw.partials.empty() ? &dummy : sw.partials.data();
        c.n_pairs = static_cast<int>(sw.pair_branch_names.size());
        c.pair_branch_names = pair_ptrs.empty() ? kNoNames : pair_ptrs.data();
        c.pair_weights = sw.pair_weights.empty() ? &dummy : sw.pair_weights.data();
        c.n_mom = static_cast<int>(sw.mom_names.size());
        c.mom_names = mom_ptrs.empty() ? kNoNames : mom_ptrs.data();
        c.momenta = sw.momenta.empty() ? &dummy : sw.momenta.data();

        char err[2048];
        err[0] = '\0';
        const int rc = api_.result_write_saved_weight(h, &c, err, sizeof(err));
        if (rc != 0) throw RootIOError(rc, op_error(op, rc, err));
    }

    void result_write_axis_labels(uint64_t handle, const std::string& dir,
                                  const std::string& xlabel,
                                  const std::string& ylabel) override
    {
        const char* op = "result_write_axis_labels";
        std::lock_guard<std::recursive_mutex> lk(mu_);
        rootio_result* h = find_result(handle, op);
        char err[2048];
        err[0] = '\0';
        const int rc = api_.result_write_axis_labels(h, dir.c_str(), xlabel.c_str(),
                                                     ylabel.c_str(), err, sizeof(err));
        if (rc != 0) throw RootIOError(rc, op_error(op, rc, err));
    }

    void result_write_hist1(uint64_t handle, const std::string& dir,
                            const std::string& name, int nbins, double lo,
                            double hi, const double* contents) override
    {
        const char* op = "result_write_hist1";
        std::lock_guard<std::recursive_mutex> lk(mu_);
        rootio_result* h = find_result(handle, op);
        if (nbins < 0) {
            throw RootIOError(std::string("rootio inprocess ") + op +
                              ": nbins must be >= 0 (got " + std::to_string(nbins) +
                              ")");
        }
        if (nbins > 0 && contents == nullptr) {
            throw RootIOError(std::string("rootio inprocess ") + op +
                              ": null contents for " + std::to_string(nbins) + " bins");
        }
        const double* data = contents != nullptr ? contents : &kZeroDouble;
        char err[2048];
        err[0] = '\0';
        const int rc = api_.result_write_hist1(h, dir.c_str(), name.c_str(), nbins, lo,
                                               hi, data, err, sizeof(err));
        if (rc != 0) throw RootIOError(rc, op_error(op, rc, err));
    }

    void result_write_hist2(uint64_t handle, const std::string& dir,
                            const std::string& name, int nx, double lox, double hix,
                            int ny, double loy, double hiy,
                            const double* contents_y_fast) override
    {
        const char* op = "result_write_hist2";
        std::lock_guard<std::recursive_mutex> lk(mu_);
        rootio_result* h = find_result(handle, op);
        if (nx < 0 || ny < 0) {
            throw RootIOError(std::string("rootio inprocess ") + op +
                              ": nx/ny must be >= 0 (got nx=" + std::to_string(nx) +
                              ", ny=" + std::to_string(ny) + ")");
        }
        const uint64_t cells =
            static_cast<uint64_t>(nx) * static_cast<uint64_t>(ny);
        if (cells > 0 && contents_y_fast == nullptr) {
            throw RootIOError(std::string("rootio inprocess ") + op +
                              ": null contents for " + std::to_string(cells) + " bins");
        }
        const double* data =
            contents_y_fast != nullptr ? contents_y_fast : &kZeroDouble;
        char err[2048];
        err[0] = '\0';
        const int rc = api_.result_write_hist2(h, dir.c_str(), name.c_str(), nx, lox,
                                               hix, ny, loy, hiy, data, err,
                                               sizeof(err));
        if (rc != 0) throw RootIOError(rc, op_error(op, rc, err));
    }

    void result_write_matrix(uint64_t handle, const std::string& name, int n,
                             const double* values_row_major) override
    {
        const char* op = "result_write_matrix";
        std::lock_guard<std::recursive_mutex> lk(mu_);
        rootio_result* h = find_result(handle, op);
        if (n < 0) {
            throw RootIOError(std::string("rootio inprocess ") + op +
                              ": n must be >= 0 (got " + std::to_string(n) + ")");
        }
        const uint64_t cells = static_cast<uint64_t>(n) * static_cast<uint64_t>(n);
        if (cells > 0 && values_row_major == nullptr) {
            throw RootIOError(std::string("rootio inprocess ") + op +
                              ": null values for " + std::to_string(n) + "x" +
                              std::to_string(n) + " matrix");
        }
        const double* data = values_row_major != nullptr ? values_row_major : &kZeroDouble;
        char err[2048];
        err[0] = '\0';
        const int rc = api_.result_write_matrix(h, name.c_str(), n, data, err,
                                                sizeof(err));
        if (rc != 0) throw RootIOError(rc, op_error(op, rc, err));
    }

    void result_write_integrals(uint64_t handle, double N_rec, double W_rec,
                                double N_gen, double W_gen, int n_partials) override
    {
        const char* op = "result_write_integrals";
        std::lock_guard<std::recursive_mutex> lk(mu_);
        rootio_result* h = find_result(handle, op);
        if (n_partials < 0) {
            throw RootIOError(std::string("rootio inprocess ") + op +
                              ": n_partials must be >= 0 (got " +
                              std::to_string(n_partials) + ")");
        }
        char err[2048];
        err[0] = '\0';
        const int rc = api_.result_write_integrals(h, N_rec, W_rec, N_gen, W_gen,
                                                   n_partials, err, sizeof(err));
        if (rc != 0) throw RootIOError(rc, op_error(op, rc, err));
    }

    void result_close(uint64_t handle) override
    {
        const char* op = "result_close";
        std::lock_guard<std::recursive_mutex> lk(mu_);
        const auto it = results_.find(handle);
        if (it == results_.end()) {
            throw RootIOError(std::string("rootio inprocess ") + op +
                              ": unknown result handle " + std::to_string(handle));
        }
        rootio_result* h = it->second;
        results_.erase(it);  // 即使 close 报错，句柄也已从表中移除
        char err[2048];
        err[0] = '\0';
        const int rc = api_.result_close(&h, err, sizeof(err));
        if (rc != 0) throw RootIOError(rc, op_error(op, rc, err));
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
            throw RootIOError(std::string("rootio inprocess ") + op +
                              ": n_events must be >= 0 (got " +
                              std::to_string(n_events) + ")");
        }
        if (branches.size() > static_cast<size_t>(std::numeric_limits<int>::max())) {
            throw RootIOError(std::string("rootio inprocess ") + op +
                              ": too many branches (" +
                              std::to_string(branches.size()) + ")");
        }
        if (n_events > 0 && !branches.empty() &&
            static_cast<uint64_t>(n_events) >
                std::numeric_limits<uint64_t>::max() /
                    (static_cast<uint64_t>(branches.size()) * 4ull)) {
            throw RootIOError(std::string("rootio inprocess ") + op +
                              ": output size overflows uint64");
        }
        const uint64_t expected_mom =
            static_cast<uint64_t>(n_events) * static_cast<uint64_t>(branches.size()) * 4;
        if (expected_mom > 0 && momenta == nullptr) {
            throw RootIOError(std::string("rootio inprocess ") + op +
                              ": null momenta for " + std::to_string(n_events) +
                              " events");
        }
        std::vector<const char*> ptrs;
        ptrs.reserve(branches.size());
        for (const std::string& s : branches) ptrs.push_back(s.c_str());
        const char* const* names = ptrs.empty() ? kNoNames : ptrs.data();
        const double* mom = momenta != nullptr ? momenta : &kZeroDouble;
        // weights == nullptr 表示不写 weight 分支（不得用 dummy 替换）。
        char err[2048];
        err[0] = '\0';
        const int rc = api_.write_mc_events(path.c_str(), tree_name.c_str(),
                                            tree_title.c_str(), names,
                                            static_cast<int>(branches.size()), n_events,
                                            mom, weights, err, sizeof(err));
        if (rc != 0) throw RootIOError(rc, op_error(op, rc, err));
    }

    // ---- tgen ----
    uint64_t tgen_create(double mother_mass,
                         const std::vector<double>& daughter_masses,
                         uint64_t seed) override
    {
        const char* op = "tgen_create";
        std::lock_guard<std::recursive_mutex> lk(mu_);
        if (daughter_masses.size() > static_cast<size_t>(std::numeric_limits<int>::max())) {
            throw RootIOError(std::string("rootio inprocess ") + op +
                              ": too many daughter masses (" +
                              std::to_string(daughter_masses.size()) + ")");
        }
        rootio_tgen* h = nullptr;
        char err[2048];
        err[0] = '\0';
        const double* masses = daughter_masses.empty() ? &kZeroDouble
                                                       : daughter_masses.data();
        const int rc = api_.tgen_create(mother_mass, masses,
                                        static_cast<int>(daughter_masses.size()),
                                        seed, &h, err, sizeof(err));
        if (rc != 0) throw RootIOError(rc, op_error(op, rc, err));
        if (h == nullptr) {
            throw RootIOError(std::string("rootio inprocess ") + op +
                              ": rootio_tgen_create returned OK but null handle");
        }
        const uint64_t id = allocate_id();
        tgens_[id] = h;
        return id;
    }

    void tgen_set_seed(uint64_t handle, uint64_t seed) override
    {
        const char* op = "tgen_set_seed";
        std::lock_guard<std::recursive_mutex> lk(mu_);
        rootio_tgen* h = find_tgen(handle, op);
        char err[2048];
        err[0] = '\0';
        const int rc = api_.tgen_set_seed(h, seed, err, sizeof(err));
        if (rc != 0) throw RootIOError(rc, op_error(op, rc, err));
    }

    double tgen_weight_max(uint64_t handle) override
    {
        const char* op = "tgen_weight_max";
        std::lock_guard<std::recursive_mutex> lk(mu_);
        rootio_tgen* h = find_tgen(handle, op);
        double v = 0.0;
        char err[2048];
        err[0] = '\0';
        const int rc = api_.tgen_weight_max(h, &v, err, sizeof(err));
        if (rc != 0) throw RootIOError(rc, op_error(op, rc, err));
        return v;
    }

    void tgen_generate(uint64_t handle, int64_t n_events, double* out_momenta,
                       double* out_base_weights, int64_t* out_trials) override
    {
        const char* op = "tgen_generate";
        std::lock_guard<std::recursive_mutex> lk(mu_);
        rootio_tgen* h = find_tgen(handle, op);
        if (n_events < 0) {
            throw RootIOError(std::string("rootio inprocess ") + op +
                              ": n_events must be >= 0 (got " +
                              std::to_string(n_events) + ")");
        }
        if (n_events > 0) {
            if (out_momenta == nullptr || out_base_weights == nullptr) {
                throw RootIOError(std::string("rootio inprocess ") + op +
                                  ": null output buffer for " +
                                  std::to_string(n_events) + " events");
            }
        }
        double mom_dummy = 0.0;
        double weight_dummy = 0.0;
        int64_t trials_dummy = 0;
        double* mom = out_momenta != nullptr ? out_momenta : &mom_dummy;
        double* bw = out_base_weights != nullptr ? out_base_weights : &weight_dummy;
        int64_t* trials = out_trials != nullptr ? out_trials : &trials_dummy;
        char err[2048];
        err[0] = '\0';
        const int rc = api_.tgen_generate(h, n_events, mom, bw, trials, err,
                                          sizeof(err));
        if (rc != 0) throw RootIOError(rc, op_error(op, rc, err));
    }

    TGenDiagnostics tgen_diagnostics(uint64_t handle) override
    {
        const char* op = "tgen_diagnostics";
        std::lock_guard<std::recursive_mutex> lk(mu_);
        rootio_tgen* h = find_tgen(handle, op);
        int last_swapped = 0;
        int last_restored = 0;
        uint64_t restore_count = 0;
        char err[2048];
        err[0] = '\0';
        const int rc = api_.tgen_diagnostics(h, &last_swapped, &last_restored,
                                             &restore_count, err, sizeof(err));
        if (rc != 0) throw RootIOError(rc, op_error(op, rc, err));
        TGenDiagnostics d;
        d.last_swapped = last_swapped != 0;
        d.last_restored = last_restored != 0;
        d.restore_count = restore_count;
        return d;
    }

    void tgen_destroy(uint64_t handle) override
    {
        const char* op = "tgen_destroy";
        std::lock_guard<std::recursive_mutex> lk(mu_);
        const auto it = tgens_.find(handle);
        if (it == tgens_.end()) {
            throw RootIOError(std::string("rootio inprocess ") + op +
                              ": unknown tgen handle " + std::to_string(handle));
        }
        rootio_tgen* h = it->second;
        tgens_.erase(it);
        api_.tgen_destroy(&h);  // void；ABI 内部把 *h 置 NULL
    }

private:
    // rootio v2 C ABI 函数表（dlsym 得到）
    struct Api {
        const char* (*abi_version)() = nullptr;
        int (*abi_major)() = nullptr;
        const char* (*root_build_version)() = nullptr;
        const char* (*runtime_root_version)() = nullptr;
        int (*runtime_libcore_path)(char*, size_t, char*, size_t) = nullptr;
        int (*check)(char*, size_t) = nullptr;

        int (*reader_open)(const char*, const char*, rootio_reader**, char*, size_t) = nullptr;
        int (*reader_entries)(rootio_reader*, int64_t*, char*, size_t) = nullptr;
        int (*reader_read_tlv_block)(rootio_reader*, const char* const*, int, int64_t,
                                     int64_t, double*, char*, size_t) = nullptr;
        int (*reader_read_double)(rootio_reader*, const char*, int64_t, int64_t,
                                  double*, char*, size_t) = nullptr;
        void (*reader_close)(rootio_reader**) = nullptr;

        int (*write_mc_events)(const char*, const char*, const char*, const char* const*,
                               int, int64_t, const double*, const double*, char*,
                               size_t) = nullptr;

        int (*result_open)(const char*, const char*, rootio_result**, char*, size_t) = nullptr;
        int (*result_close)(rootio_result**, char*, size_t) = nullptr;
        int (*result_write_legends)(rootio_result*, const char* const*, int, char*,
                                    size_t) = nullptr;
        int (*result_write_saved_weight)(rootio_result*, const rootio_saved_weight*,
                                         char*, size_t) = nullptr;
        int (*result_write_axis_labels)(rootio_result*, const char*, const char*,
                                        const char*, char*, size_t) = nullptr;
        int (*result_write_hist1)(rootio_result*, const char*, const char*, int,
                                  double, double, const double*, char*, size_t) = nullptr;
        int (*result_write_hist2)(rootio_result*, const char*, const char*, int,
                                  double, double, int, double, double, const double*,
                                  char*, size_t) = nullptr;
        int (*result_write_matrix)(rootio_result*, const char*, int, const double*,
                                   char*, size_t) = nullptr;
        int (*result_write_integrals)(rootio_result*, double, double, double, double,
                                      int, char*, size_t) = nullptr;

        int (*tgen_create)(double, const double*, int, uint64_t, rootio_tgen**, char*,
                           size_t) = nullptr;
        int (*tgen_set_seed)(rootio_tgen*, uint64_t, char*, size_t) = nullptr;
        int (*tgen_weight_max)(rootio_tgen*, double*, char*, size_t) = nullptr;
        int (*tgen_generate)(rootio_tgen*, int64_t, double*, double*, int64_t*, char*,
                             size_t) = nullptr;
        int (*tgen_diagnostics)(const rootio_tgen*, int*, int*, uint64_t*, char*,
                                size_t) = nullptr;
        void (*tgen_destroy)(rootio_tgen**) = nullptr;
    };

    template <typename Fn>
    Fn load_symbol(const char* name, std::vector<std::string>& missing)
    {
        ::dlerror();
        void* sym = ::dlsym(dl_handle_, name);
        const char* err = ::dlerror();
        if (err != nullptr || sym == nullptr) {
            missing.push_back(name);
            return nullptr;
        }
        Fn fn = nullptr;
        static_assert(sizeof(fn) == sizeof(sym),
                      "function pointer size differs from void*");
        std::memcpy(&fn, &sym, sizeof(fn));
        return fn;
    }

    uint64_t allocate_id()
    {
        const uint64_t id = next_handle_++;
        if (next_handle_ == 0) next_handle_ = 1;
        if (id == 0) {
            throw RootIOError("rootio inprocess: handle id space exhausted");
        }
        return id;
    }

    rootio_reader* find_reader(uint64_t handle, const char* op) const
    {
        const auto it = readers_.find(handle);
        if (it == readers_.end()) {
            throw RootIOError(std::string("rootio inprocess ") + op +
                              ": unknown reader handle " + std::to_string(handle));
        }
        return it->second;
    }

    rootio_result* find_result(uint64_t handle, const char* op) const
    {
        const auto it = results_.find(handle);
        if (it == results_.end()) {
            throw RootIOError(std::string("rootio inprocess ") + op +
                              ": unknown result handle " + std::to_string(handle));
        }
        return it->second;
    }

    rootio_tgen* find_tgen(uint64_t handle, const char* op) const
    {
        const auto it = tgens_.find(handle);
        if (it == tgens_.end()) {
            throw RootIOError(std::string("rootio inprocess ") + op +
                              ": unknown tgen handle " + std::to_string(handle));
        }
        return it->second;
    }

    void converge_environment()
    {
        if (::setenv("ROOTSYS", desc_.root_prefix.c_str(), 1) != 0) {
            throw RootIOError("rootio inprocess: setenv(ROOTSYS) failed: " +
                              std::string(std::strerror(errno)));
        }

        const std::string target_real = realpath_or_empty(desc_.root_libdir);
        const std::string existing = env_value("LD_LIBRARY_PATH");
        std::string joined = desc_.root_libdir;
        std::vector<std::string> seen;
        seen.push_back(target_real.empty() ? desc_.root_libdir : target_real);

        size_t pos = 0;
        while (pos <= existing.size()) {
            const size_t colon = existing.find(':', pos);
            std::string part = (colon == std::string::npos)
                                   ? existing.substr(pos)
                                   : existing.substr(pos, colon - pos);
            if (!part.empty()) {
                const std::string part_real = realpath_or_empty(part);
                const std::string key =
                    part_real.empty() ? part : part_real;
                if (std::find(seen.begin(), seen.end(), key) == seen.end()) {
                    seen.push_back(key);
                    joined += ":";
                    joined += part;
                }
            }
            if (colon == std::string::npos) break;
            pos = colon + 1;
        }
        if (::setenv("LD_LIBRARY_PATH", joined.c_str(), 1) != 0) {
            throw RootIOError("rootio inprocess: setenv(LD_LIBRARY_PATH) failed: " +
                              std::string(std::strerror(errno)));
        }
        if (::unsetenv("ROOT_INCLUDE_PATH") != 0) {
            throw RootIOError("rootio inprocess: unsetenv(ROOT_INCLUDE_PATH) failed: " +
                              std::string(std::strerror(errno)));
        }
    }

    void open_library()
    {
        ::dlerror();
        dl_handle_ = ::dlopen(desc_.so_path.c_str(), RTLD_NOW | RTLD_LOCAL);
        if (dl_handle_ == nullptr) {
            const char* e = ::dlerror();
            std::string msg = "rootio inprocess: dlopen failed for '" + desc_.so_path +
                              "': " + (e != nullptr ? e : "unknown dlerror");
            msg += "; ROOTSYS=" + desc_.root_prefix;
            msg += ", LD_LIBRARY_PATH=" + env_value("LD_LIBRARY_PATH");
            const std::string rinc = env_value("ROOT_INCLUDE_PATH");
            msg += ", ROOT_INCLUDE_PATH=" + (rinc.empty() ? "<unset>" : rinc);
            msg += ". Check that the rootio .so was built for this target ROOT/ABI, "
                   "that target root_libdir is first on LD_LIBRARY_PATH before ROOT "
                   "initialization, and that no foreign LD_PRELOAD/OpenSSL/GLIBCXX "
                   "library is injected into this process.";
            throw RootIOError(msg);
        }
        // 永不 dlclose：即使后续校验失败也保留已映射的 ROOT 库，避免全局析构顺序问题。
    }

    void load_symbols()
    {
        std::vector<std::string> missing;
        Api& a = api_;
        a.abi_version = load_symbol<decltype(a.abi_version)>("rootio_abi_version", missing);
        a.abi_major = load_symbol<decltype(a.abi_major)>("rootio_abi_major", missing);
        a.root_build_version =
            load_symbol<decltype(a.root_build_version)>("rootio_root_build_version", missing);
        a.runtime_root_version = load_symbol<decltype(a.runtime_root_version)>(
            "rootio_runtime_root_version", missing);
        a.runtime_libcore_path = load_symbol<decltype(a.runtime_libcore_path)>(
            "rootio_runtime_libcore_path", missing);
        a.check = load_symbol<decltype(a.check)>("rootio_check", missing);
        a.reader_open =
            load_symbol<decltype(a.reader_open)>("rootio_reader_open", missing);
        a.reader_entries =
            load_symbol<decltype(a.reader_entries)>("rootio_reader_entries", missing);
        a.reader_read_tlv_block = load_symbol<decltype(a.reader_read_tlv_block)>(
            "rootio_reader_read_tlv_block", missing);
        a.reader_read_double = load_symbol<decltype(a.reader_read_double)>(
            "rootio_reader_read_double", missing);
        a.reader_close =
            load_symbol<decltype(a.reader_close)>("rootio_reader_close", missing);
        a.write_mc_events =
            load_symbol<decltype(a.write_mc_events)>("rootio_write_mc_events", missing);
        a.result_open =
            load_symbol<decltype(a.result_open)>("rootio_result_open", missing);
        a.result_close =
            load_symbol<decltype(a.result_close)>("rootio_result_close", missing);
        a.result_write_legends = load_symbol<decltype(a.result_write_legends)>(
            "rootio_result_write_legends", missing);
        a.result_write_saved_weight = load_symbol<decltype(a.result_write_saved_weight)>(
            "rootio_result_write_saved_weight", missing);
        a.result_write_axis_labels = load_symbol<decltype(a.result_write_axis_labels)>(
            "rootio_result_write_axis_labels", missing);
        a.result_write_hist1 = load_symbol<decltype(a.result_write_hist1)>(
            "rootio_result_write_hist1", missing);
        a.result_write_hist2 = load_symbol<decltype(a.result_write_hist2)>(
            "rootio_result_write_hist2", missing);
        a.result_write_matrix = load_symbol<decltype(a.result_write_matrix)>(
            "rootio_result_write_matrix", missing);
        a.result_write_integrals = load_symbol<decltype(a.result_write_integrals)>(
            "rootio_result_write_integrals", missing);
        a.tgen_create =
            load_symbol<decltype(a.tgen_create)>("rootio_tgen_create", missing);
        a.tgen_set_seed =
            load_symbol<decltype(a.tgen_set_seed)>("rootio_tgen_set_seed", missing);
        a.tgen_weight_max =
            load_symbol<decltype(a.tgen_weight_max)>("rootio_tgen_weight_max", missing);
        a.tgen_generate =
            load_symbol<decltype(a.tgen_generate)>("rootio_tgen_generate", missing);
        a.tgen_diagnostics = load_symbol<decltype(a.tgen_diagnostics)>(
            "rootio_tgen_diagnostics", missing);
        a.tgen_destroy =
            load_symbol<decltype(a.tgen_destroy)>("rootio_tgen_destroy", missing);

        if (!missing.empty()) {
            std::string msg = "rootio inprocess: shared object '" + desc_.so_path +
                              "' is missing rootio ABI symbol(s): ";
            for (size_t i = 0; i < missing.size(); ++i) {
                if (i) msg += ", ";
                msg += missing[i];
            }
            msg += " (ABI v2 requires the complete rootio_abi.h function table)";
            throw RootIOError(msg);
        }
    }

    void scan_maps_for_foreign_root(const std::string& target_libdir_real) const
    {
        std::ifstream maps("/proc/self/maps");
        if (!maps) {
            throw RootIOError("rootio inprocess: cannot read /proc/self/maps: " +
                              std::string(std::strerror(errno)) +
                              "; refusing in-process mode");
        }
        std::string line;
        size_t line_no = 0;
        while (std::getline(maps, line)) {
            ++line_no;
            std::istringstream iss(line);
            std::string addr;
            std::string perms;
            std::string offset;
            std::string dev;
            std::string inode;
            if (!(iss >> addr >> perms >> offset >> dev >> inode)) continue;
            std::string path;
            std::getline(iss, path);
            const size_t first = path.find_first_not_of(" \t");
            if (first == std::string::npos) continue;
            path = path.substr(first);
            if (path.empty() || path[0] != '/') continue;

            const std::string deleted_suffix = " (deleted)";
            bool deleted = false;
            if (path.size() > deleted_suffix.size() &&
                path.compare(path.size() - deleted_suffix.size(),
                             deleted_suffix.size(), deleted_suffix) == 0) {
                path.resize(path.size() - deleted_suffix.size());
                deleted = true;
            }
            const std::string base = std::filesystem::path(path).filename().string();
            if (!is_root_lib_basename(base)) continue;

            const std::string real = realpath_or_empty(path);
            if (deleted || real.empty()) {
                throw RootIOError(
                    "rootio inprocess: mapped ROOT library '" + path +
                    "' (/proc/self/maps line " + std::to_string(line_no) +
                    ") cannot be resolved on disk; refusing in-process mode");
            }
            if (!is_path_under_dir(real, target_libdir_real)) {
                throw RootIOError(
                    "rootio inprocess: foreign ROOT library already mapped: '" + path +
                    "' (realpath '" + real + "') is outside target root_libdir "
                    "realpath '" + target_libdir_real +
                    "'; refusing in-process mode (a different ROOT/libCore is loaded "
                    "in this process; use the default helper backend or a clean "
                    "process)");
            }
        }
    }

    void validate_loaded_library()
    {
        const std::string target_libdir_real = realpath_or_empty(desc_.root_libdir);
        if (target_libdir_real.empty()) {
            throw RootIOError("rootio inprocess: target root_libdir '" +
                              desc_.root_libdir +
                              "' cannot be resolved (realpath failed: " +
                              std::strerror(errno) + ")");
        }

        // 1) ABI major / version
        const char* av = api_.abi_version();
        const std::string avs = av != nullptr ? std::string(av) : std::string();
        if (av == nullptr || avs.empty()) {
            throw RootIOError("rootio inprocess: rootio_abi_version() returned "
                              "null/empty");
        }
        const int am = api_.abi_major();
        if (am != ROOTIO_ABI_MAJOR) {
            throw RootIOError("rootio inprocess: ABI major mismatch: shared object "
                              "reports abi_major=" + std::to_string(am) +
                              " ('" + avs + "'), expected " +
                              std::to_string(ROOTIO_ABI_MAJOR));
        }
        if (am != desc_.abi_major) {
            throw RootIOError("rootio inprocess: ABI major mismatch: shared object "
                              "reports abi_major=" + std::to_string(am) +
                              ", descriptor expects " +
                              std::to_string(desc_.abi_major));
        }
        if (!desc_.abi_version.empty() && avs != desc_.abi_version) {
            throw RootIOError("rootio inprocess: ABI version mismatch: shared object "
                              "reports '" + avs + "', descriptor expects '" +
                              desc_.abi_version + "'");
        }

        // 2) build-time ROOT version（rootio.so 是针对哪版 ROOT 编译的）
        const char* bv = api_.root_build_version();
        const std::string bvs = bv != nullptr ? std::string(bv) : std::string();
        if (bv == nullptr || bvs.empty()) {
            throw RootIOError("rootio inprocess: rootio_root_build_version() returned "
                              "null/empty");
        }
        if (bvs != desc_.root_version) {
            throw RootIOError("rootio inprocess: rootio build version mismatch: "
                              "rootio.so was built for ROOT '" + bvs +
                              "', descriptor expects '" + desc_.root_version + "'");
        }

        // 3) runtime ROOT version（进程里实际加载的 ROOT）
        const char* rv = api_.runtime_root_version();
        const std::string rvs = rv != nullptr ? std::string(rv) : std::string();
        if (rv == nullptr || rvs.empty()) {
            throw RootIOError("rootio inprocess: rootio_runtime_root_version() "
                              "returned null/empty");
        }
        if (rvs != desc_.root_version) {
            throw RootIOError(
                "rootio inprocess: runtime ROOT version mismatch: loaded ROOT "
                "reports '" + rvs + "', target root_version is '" + desc_.root_version +
                "'; a foreign ROOT/libCore is already loaded in this process "
                "(check LD_LIBRARY_PATH / LD_PRELOAD / previously imported ROOT)");
        }

        // 4) runtime libCore 所在目录必须就是目标 root_libdir
        char pathbuf[4096];
        pathbuf[0] = '\0';
        char err[2048];
        err[0] = '\0';
        int rc = api_.runtime_libcore_path(pathbuf, sizeof(pathbuf), err, sizeof(err));
        if (rc != 0) {
            throw RootIOError("rootio inprocess: rootio_runtime_libcore_path() failed: " +
                              (err[0] != '\0' ? std::string(err)
                                              : std::string("unknown error")) +
                              " [" + format_rc(rc) + "]");
        }
        if (pathbuf[0] == '\0') {
            throw RootIOError("rootio inprocess: rootio_runtime_libcore_path() "
                              "returned an empty path");
        }
        const std::string libcore_path = pathbuf;
        const std::string libcore_dir =
            std::filesystem::path(libcore_path).parent_path().string();
        const std::string libcore_dir_real = realpath_or_empty(libcore_dir);
        if (libcore_dir_real.empty()) {
            throw RootIOError("rootio inprocess: cannot resolve loaded libCore "
                              "directory '" + libcore_dir + "' (realpath failed: " +
                              std::strerror(errno) + ")");
        }
        if (libcore_dir_real != target_libdir_real) {
            throw RootIOError(
                "rootio inprocess: loaded libCore is '" + libcore_path +
                "' (dir realpath '" + libcore_dir_real +
                "'), but target root_libdir realpath is '" + target_libdir_real +
                "'; a foreign ROOT/libCore is already loaded in this process "
                "(use the default helper backend or start a clean process)");
        }

        // 5) rootio_check 之前先扫 maps：若进程里已有异版 ROOT 库，不触发 TROOT 初始化
        scan_maps_for_foreign_root(target_libdir_real);

        // 6) 显式初始化 + 最小自检
        err[0] = '\0';
        rc = api_.check(err, sizeof(err));
        if (rc != 0) {
            throw RootIOError("rootio inprocess: rootio_check() failed: " +
                              (err[0] != '\0' ? std::string(err)
                                              : std::string("unknown error")) +
                              " [" + format_rc(rc) + "]");
        }

        // 7) rootio_check 之后再扫一次：捕捉 lazy 加载出的异目录 ROOT 库
        scan_maps_for_foreign_root(target_libdir_real);
    }

    BuildDescriptor desc_;
    void* dl_handle_ = nullptr;
    Api api_;

    mutable std::recursive_mutex mu_;
    uint64_t next_handle_ = 1;
    std::unordered_map<uint64_t, rootio_reader*> readers_;
    std::unordered_map<uint64_t, rootio_result*> results_;
    std::unordered_map<uint64_t, rootio_tgen*> tgens_;
};

std::unique_ptr<Backend> create_inprocess_backend(const BuildDescriptor& desc)
{
    return std::make_unique<InprocessBackend>(desc);
}

}  // namespace ctpwa::rootio::detail
