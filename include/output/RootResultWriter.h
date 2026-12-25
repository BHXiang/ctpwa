// include/output/RootResultWriter.h — 结果文件写入器（rootio facade 版）
//
// 目标（方案 §7.3）：`output/` 里不允许出现 `analysis`。做法是把"算"与"写"分开：
// `analysis` 把结果填进 `FitResult`，本类只吃 `FitResult const&` + 少量写所需输入
// （动量表、观测量配置），**不持有任何 analysis 状态**。
//
// rootio 迁移：本类不再 include/使用任何 ROOT 类型；全部文件写出经
// `ctpwa::rootio::ResultWriter`（默认 helper 进程，或显式 opt-in 的 in-process）。
// host 侧只负责分支命名、归一化、直方图/矩阵的布局编码；rootio 只按请求序列化。
//
// 生命周期约定：
//   * 正常成功路径**必须显式调用 `close()`**：把缓冲落盘并上报写盘/flush 错误；
//     失败时 `close()` 抛异常（不会静默产出残缺文件）。
//   * 析构函数仅在未显式 close / 异常栈展开时兜底调用幂等 close 并吞掉异常，
//     绝不抛异常；`close()` 幂等，显式关闭后析构不会二次关闭/双重释放。
//
// 目前迁入：legends 树、saved_weight 树、观测直方图、干涉矩阵/误差矩阵/integrals、
// writeInterfResult 的逐事件干涉权重。所有写入口都只消费 host `FitResult`（及 host
// 动量输入 `SavedWeightInputs`），不持有/不引用任何拟合状态。
#pragma once

#include <FitResult.h>

#include <Amplitude.cuh>   // LorentzVector（纯 host 结构体）
#include <rootio/RootIO.h> // ctpwa::rootio::ResultWriter / RootIOOperationScope

#include <string>
#include <vector>

namespace ctpwa {

// saved_weight 树需要的动量表（按 phsp 事件展开）
struct SavedWeightInputs {
    std::vector<std::string> mom_names;
    // mom_host[i * n_mom + m]：第 i 个 phsp 事件、第 m 个末态粒子的四动量
    std::vector<LorentzVector> mom_host;
    int n_mom = 0;
};

class RootResultWriter {
public:
    // 打开（或新建）结果文件（RECREATE）；失败抛 std::runtime_error（附 rootio 错误细节）
    explicit RootResultWriter(const std::string& filename);
    // 兜底：仅当调用方未显式 close() 或异常栈展开时调用幂等 close 并吞异常
    ~RootResultWriter();

    RootResultWriter(const RootResultWriter&) = delete;
    RootResultWriter& operator=(const RootResultWriter&) = delete;

    // 分波名清单（legends 树）
    void writeLegends(const std::vector<std::string>& legends);

    // 逐事件的 total/partial 权重（saved_weight 树）：
    //   title="fitting result weights"；分支 totalweight、weight_0..weight_{P-1}、
    //   每个 mom 的 <name>_px/_py/_pz/_E；total = total/phsp_integral*data_integral
    //   （phsp_integral<=0 时为 0），partial 乘 norm_factor；动量布局 (E,px,py,pz)。
    void writeSavedWeight(const FitResult& result, const SavedWeightInputs& in);

    // 逐事件的权重 + 干涉对（writeInterfResult 用；树名同为 saved_weight）。
    // 数据全部来自 FitResult：result.interf_weights（partial_names / pair_names /
    // weights[pair*n_phsp + event]）。
    //   title="interference shapes per event"；分支 totalweight、
    //   weight_<partial_names[i]>（不 sanitize）、pair_names、mom；
    //   total/partial/pair 均乘 norm_factor。
    void writeInterfWeights(const FitResult& result, const SavedWeightInputs& in);

    // 派生结果统一写出（writeResult 用；只消费 host FitResult）：
    //   1) interference_rec / interference_gen（按相干总额 W 归一化）
    //   2) error_matrices（interference_rec_err / interference_gen_err，非空才写）
    //   3) integrals 树（present=true 时）
    // 对象名、写出顺序与数值口径与旧 writeResult 逐项一致。
    void writeDerivedResults(const FitResult& result);

    // 干涉矩阵（对称）：元素 = 矩阵块 / 相干总额。
    //   diag[i]      = M_ii
    //   off[i*n+j]   = M_ij (i<j)，对称写两侧
    // host 侧展开成完整 n×n 行主序矩阵后交给 rootio。
    void writeInterferenceMatrix(const std::string& name,
                                 const std::vector<double>& diag,
                                 const std::vector<double>& off,
                                 int npartials, double scale);

    // 轴标签（xlabel/ylabel）。仅当 display.size() >= 2 时写；plot 目录由直方图
    // 写入时由 rootio 创建（旧实现即使 display.size()<2 也会创建空目录，迁移后
    // 不再保留该空目录副作用）。
    void writePlotTitles(const std::string& dir_name,
                         const std::vector<std::string>& display);

    // 观测直方图：三个来源分别写进同名目录（hdata / hbkg / hfit）。
    // 1D/2D 由 plot.is2d 决定，调用方不用分支。
    void writePlotData(const FitResult::FitPlot& p);
    void writePlotBkg(const FitResult::FitPlot& p);
    void writePlotFit(const FitResult::FitPlot& p);   // 含每分波的 h_<name>

    // 误差矩阵：n×n，行主序（n<=0 或 m.size()<n*n 时不写）
    void writeMatrix(const std::string& name, const std::vector<double>& m, int n);

    // integrals 树：样本量（Σw）与相干总额
    struct IntegralsSummary {
        double N_rec = 0.0, W_rec = 0.0;
        double N_gen = 0.0, W_gen = 0.0;
        int npartials = 0;
    };
    void writeIntegrals(const IntegralsSummary& s);

    // 显式关闭（幂等）：把缓冲落盘并上报写盘/flush 失败（抛 RootIOError /
    // std::runtime_error）。正常路径应在打印成功日志 / 刷新账本之前显式调用；
    // 已关闭时再次调用直接成功。
    void close();

private:
    // 操作代次作用域必须先于 writer_ 构造、后于 writer_ 析构：保证 open/写/close
    // 都在同一顶层 rootio 操作代次内（独立 C++ writer 测试也因此有 generation）。
    ctpwa::rootio::RootIOOperationScope rootio_scope_;
    ctpwa::rootio::ResultWriter writer_;
};

}  // namespace ctpwa
