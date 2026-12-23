/* src/rootio/RootIOInternal.h — facade 与 backend 实现的私有接口（不安装/不对外）
 *
 * RootIO.cpp 负责状态机/路径规范化/RAII；backend 负责真正调用 rootio C ABI：
 *   * helper     -> src/rootio/RootIOBackendHelper.cpp（常驻 helper RPC 客户端）
 *   * inprocess  -> src/rootio/RootIOBackendInprocess.cpp（dlopen RTLD_NOW|RTLD_LOCAL）
 *
 * 所有 backend 方法由 facade 串行化调用；backend 内部仍自带互斥锁以防误用。
 * 失败统一抛 ctpwa::rootio::RootIOError（消息含足够上下文）。
 */
#pragma once

#include <rootio/RootIO.h>

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace ctpwa::rootio::detail {

struct BackendStatus {
    std::string backend;
    std::string endpoint;
    std::string root_version;
    std::string so_path;
    std::string helper_log;
};

class Backend {
public:
    virtual ~Backend() = default;

    virtual BackendStatus status() const = 0;

    /* ---- reader ---- */
    virtual uint64_t reader_open(const std::string& path, const std::string& tree) = 0;
    virtual int64_t reader_entries(uint64_t handle) = 0;
    virtual void reader_read_tlv_block(uint64_t handle,
                                       const std::vector<std::string>& branches,
                                       int64_t offset, int64_t count,
                                       double* out) = 0;
    virtual void reader_read_double(uint64_t handle, const std::string& branch,
                                    int64_t offset, int64_t count,
                                    double* out) = 0;
    virtual void reader_close(uint64_t handle) = 0;

    /* ---- result ---- */
    virtual uint64_t result_open(const std::string& path,
                                 const std::string& mode) = 0;
    virtual void result_write_legends(uint64_t handle,
                                      const std::vector<std::string>& legends) = 0;
    virtual void result_write_saved_weight(uint64_t handle,
                                           const SavedWeightData& sw) = 0;
    virtual void result_write_axis_labels(uint64_t handle, const std::string& dir,
                                          const std::string& xlabel,
                                          const std::string& ylabel) = 0;
    virtual void result_write_hist1(uint64_t handle, const std::string& dir,
                                    const std::string& name, int nbins,
                                    double lo, double hi, const double* contents) = 0;
    virtual void result_write_hist2(uint64_t handle, const std::string& dir,
                                    const std::string& name, int nx,
                                    double lox, double hix, int ny,
                                    double loy, double hiy,
                                    const double* contents_y_fast) = 0;
    virtual void result_write_matrix(uint64_t handle, const std::string& name,
                                     int n, const double* values_row_major) = 0;
    virtual void result_write_integrals(uint64_t handle, double N_rec,
                                        double W_rec, double N_gen, double W_gen,
                                        int n_partials) = 0;
    /* 成功返回；写盘/flush 失败抛 RootIOError（句柄在语义上已关闭）。 */
    virtual void result_close(uint64_t handle) = 0;

    /* ---- mc 写出 ---- */
    virtual void write_mc_events(const std::string& path,
                                 const std::string& tree_name,
                                 const std::string& tree_title,
                                 const std::vector<std::string>& branches,
                                 int64_t n_events, const double* momenta,
                                 const double* weights) = 0;

    /* ---- tgen ---- */
    virtual uint64_t tgen_create(double mother_mass,
                                 const std::vector<double>& daughter_masses,
                                 uint64_t seed) = 0;
    virtual void tgen_set_seed(uint64_t handle, uint64_t seed) = 0;
    virtual double tgen_weight_max(uint64_t handle) = 0;
    virtual void tgen_generate(uint64_t handle, int64_t n_events,
                               double* out_momenta, double* out_base_weights,
                               int64_t* out_trials) = 0;
    virtual TGenDiagnostics tgen_diagnostics(uint64_t handle) = 0;
    virtual void tgen_destroy(uint64_t handle) = 0;
};

std::unique_ptr<Backend> create_helper_backend(const BuildDescriptor& desc);
std::unique_ptr<Backend> create_inprocess_backend(const BuildDescriptor& desc);

/* 由 RootIO.cpp 提供：当前已绑定 backend（调用方须已 ensure_bound）。 */
Backend& current_backend();
/* 由 RootIO.cpp 提供：路径 -> 绝对规范路径。 */
std::string normalize_path(const std::string& path);
/* 由 RootIO.cpp 提供：读取文件尾部用于错误消息（helper 崩溃日志）。 */
std::string read_log_tail(const std::string& path, size_t max_bytes = 65536);

}  // namespace ctpwa::rootio::detail
