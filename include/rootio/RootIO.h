/* include/rootio/RootIO.h — CTPWA 主程序侧 rootio C++ facade（纯 host，无 ROOT 头）
 *
 * 职责（doc/MAIN_PROGRAM_ROOTIO_REDESIGN.md §4.3 / §5.7）：
 *   - 惰性自举 ensure_bound()：真正进入 ROOT I/O（.root 读写 / tgen）前才触发；
 *     默认 helper（Python builder 启动常驻 C++ helper），in-process 仅显式 opt-in；
 *   - 对上层提供 Reader / ResultWriter / TGenPhaseSpace / write_mc_events，
 *     纯 C++ STL 类型，不依赖 pybind11 / torch，便于纯 C++ 测试直接链接；
 *   - 所有文件路径统一规范化为绝对路径；
 *   - 句柄 RAII；ResultWriter::close() 显式上报写盘错误、幂等，析构兜底不抛异常。
 *
 * 本头文件不得出现任何 ROOT 类型或 ROOT include。
 */
#pragma once

#include <rootio/rootio_abi.h>   // ROOTIO_E* 错误码 / ABI 常量（纯 C，无 ROOT 依赖）

#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace ctpwa::rootio {

class RootIOError : public std::runtime_error {
public:
    /* code: 0 = 未分类/非 ROOT I/O 错误；否则为 ROOTIO_E*（见 rootio_abi.h）。
     * 上层可用 code() 精确区分 ENOTFOUND/EIO/ETYPE/EWRITE，无需嗅探错误文本。 */
    explicit RootIOError(const std::string& what)
        : std::runtime_error(what), code_(0) {}
    RootIOError(int code, const std::string& what)
        : std::runtime_error(what), code_(code) {}
    int code() const noexcept { return code_; }

private:
    int code_ = 0;
};

/* 由 Python builder 回调或纯 C++ harness（bind）填充的绑定描述符。 */
struct BuildDescriptor {
    std::string so_path;
    std::string root_prefix;
    std::string root_libdir;
    std::string root_version;
    std::string abi_version;
    std::string backend = "helper";  /* "helper"（默认）| "inprocess"（显式 opt-in） */
    std::string endpoint;            /* helper: "fd:<n>" | "uds:<path>"；inprocess: "" */
    std::string helper_log;          /* helper stderr 日志路径（错误时附尾部） */
    int protocol_version = 1;
    int abi_major = 2;
};

/* 纯 C++ C 回调：由 pybind 胶水（src/app/RootIOPyBindGlue.cu）在 import ctpwa 时
 * 注册；回调内部自行获取 GIL。不得在回调内部反向调用 bind()。 */
using RootIOBuilderFn = int (*)(BuildDescriptor* out, char* err, size_t errcap);
void register_builder_callback(RootIOBuilderFn fn);

/* 显式注入描述符（幂等键按 backend 区分；Unbound/Failed 时生效；Binding 时等待）。 */
void bind(const BuildDescriptor& desc);
/* 惰性自举；未 bind 且无 Python 回调时：默认报错（提示 harness bind 或显式 inprocess）。 */
void ensure_bound();
bool is_bound();
BuildDescriptor bound_descriptor();

/* 顶层操作代次：同一顶层操作内初始化失败只尝试一次（不重复 fork/编译）。
 * 只能由 C++ 顶层入口创建（可嵌套，最外层递增代次）。 */
class RootIOOperationScope {
public:
    RootIOOperationScope();
    ~RootIOOperationScope();
    RootIOOperationScope(const RootIOOperationScope&) = delete;
    RootIOOperationScope& operator=(const RootIOOperationScope&) = delete;

private:
    bool outermost_ = false;
};

struct RootIOStatus {
    bool bound = false;
    std::string backend;
    std::string endpoint;
    std::string root_version;
    std::string so_path;
    std::string helper_log;
};

/* 诊断：connect_if_unbound=true 时触发 ensure_bound()（会建立 helper 连接）。 */
RootIOStatus rootio_status(bool connect_if_unbound = true);

/* 读输入 TTree：多分支 TLorentzVector 批量读 / 数值分支读（权重）。
 * 句柄在 open 后保持打开，close 幂等；不得跨顶层调用缓存全局句柄。 */
class Reader {
public:
    Reader();
    Reader(const std::string& path, const std::string& tree);
    ~Reader();
    Reader(Reader&&) noexcept;
    Reader& operator=(Reader&&) noexcept;
    Reader(const Reader&) = delete;
    Reader& operator=(const Reader&) = delete;

    void open(const std::string& path, const std::string& tree);
    void close() noexcept;
    bool is_open() const noexcept;

    int64_t entries();
    /* out 布局 [event][branch][4] (E, px, py, pz)；branches 长度 = n_branches。 */
    void read_tlv_block(const std::vector<std::string>& branches,
                        int64_t offset, int64_t count, double* out);
    void read_double(const std::string& branch, int64_t offset, int64_t count,
                     double* out);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

/* saved_weight / interface saved_weight 的 host 编码载体。
 * 布局：partials [p][event]（p-major）；pair_weights [q][event]（q-major）；
 * momenta [event][mom][4]（event-major，E,px,py,pz）。 */
struct SavedWeightData {
    std::string tree_title = "fitting result weights";
    int64_t n_events = 0;
    std::vector<double> total_weight;
    std::vector<std::string> partial_branch_names;
    std::vector<double> partials;
    std::vector<std::string> pair_branch_names;
    std::vector<double> pair_weights;
    std::vector<std::string> mom_names;
    std::vector<double> momenta;
};

/* 结果文件（legends / saved_weight / 直方图 / 矩阵 / integrals）。 */
class ResultWriter {
public:
    ResultWriter();
    explicit ResultWriter(const std::string& path,
                          const std::string& mode = "RECREATE");
    ~ResultWriter();
    ResultWriter(ResultWriter&&) noexcept;
    ResultWriter& operator=(ResultWriter&&) noexcept;
    ResultWriter(const ResultWriter&) = delete;
    ResultWriter& operator=(const ResultWriter&) = delete;

    void open(const std::string& path, const std::string& mode = "RECREATE");
    /* 显式关闭：幂等；写盘/落盘失败抛 RootIOError（析构兜底会吞掉异常）。 */
    void close();
    bool is_open() const noexcept;

    void write_legends(const std::vector<std::string>& legends);
    void write_saved_weight(const SavedWeightData& sw);
    void write_axis_labels(const std::string& dir,
                           const std::string& xlabel, const std::string& ylabel);
    /* contents 长度 = nbins；2D contents_y_fast 索引 = ix * ny + iy。 */
    void write_hist1(const std::string& dir, const std::string& name,
                     int nbins, double lo, double hi, const double* contents);
    void write_hist2(const std::string& dir, const std::string& name,
                     int nx, double lox, double hix,
                     int ny, double loy, double hiy,
                     const double* contents_y_fast);
    void write_matrix(const std::string& name, int n,
                      const double* values_row_major);
    void write_integrals(double N_rec, double W_rec,
                         double N_gen, double W_gen, int n_partials);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

/* 写 mc TTree：branches 顺序 = 末态顺序；momenta [event][branch][4] (E,px,py,pz)；
 * weights 为 nullptr 时不写 weight 分支。 */
void write_mc_events(const std::string& path,
                     const std::string& tree_name,
                     const std::string& tree_title,
                     const std::vector<std::string>& branches,
                     int64_t n_events,
                     const double* momenta,
                     const double* weights);

struct TGenDiagnostics {
    bool last_swapped = false;
    bool last_restored = false;
    uint64_t restore_count = 0;
};

/* TGenPhaseSpace 句柄：母粒子静止系；seed=0 映射到固定非零种子；
 * 跨批 RNG 持续推进；gRandom 诊断字段与现有 TGenPhaseSpaceSource 契约一致。 */
class TGenPhaseSpace {
public:
    TGenPhaseSpace();
    ~TGenPhaseSpace();
    TGenPhaseSpace(TGenPhaseSpace&&) noexcept;
    TGenPhaseSpace& operator=(TGenPhaseSpace&&) noexcept;
    TGenPhaseSpace(const TGenPhaseSpace&) = delete;
    TGenPhaseSpace& operator=(const TGenPhaseSpace&) = delete;

    void create(double mother_mass, const std::vector<double>& daughter_masses,
                uint64_t seed);
    void set_seed(uint64_t seed);
    double weight_max() const;
    void generate(int64_t n_events, double* out_momenta,
                  double* out_base_weights, int64_t* out_trials);
    TGenDiagnostics diagnostics() const;
    void destroy() noexcept;
    bool is_open() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace ctpwa::rootio
