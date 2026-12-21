// include/output/RootResultWriter.h — ROOT 结果写入器（阶段 4.4）
//
// 目标（方案 §7.3）：`output/` 里不允许出现 `analysis`。做法是把"算"与"写"分开：
// `analysis` 把结果填进 `FitResult`，本类只吃 `FitResult const&` + 少量写所需输入
// （动量表、观测量配置），**不持有任何 analysis 状态**。
//
// 目前迁入：legends 树、saved_weight 树、观测直方图、干涉矩阵/误差矩阵/integrals、
// writeInterfResult 的逐事件干涉权重。所有写入口都只消费 host `FitResult`（及 host
// 动量输入 `SavedWeightInputs`），不持有/不引用任何拟合状态。
#pragma once

#include <FitResult.h>

#include <Amplitude.cuh>   // LorentzVector（纯 host 结构体）

#include <string>
#include <vector>

class TFile;   // 前向声明：头文件不引入 ROOT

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
    // 打开（或新建）ROOT 文件；失败抛 std::runtime_error
    explicit RootResultWriter(const std::string& filename);
    ~RootResultWriter();

    RootResultWriter(const RootResultWriter&) = delete;
    RootResultWriter& operator=(const RootResultWriter&) = delete;

    TFile* file() const { return file_; }

    // 分波名清单（legends 树）
    void writeLegends(const std::vector<std::string>& legends);

    // 逐事件的 total/partial 权重（saved_weight 树）
    void writeSavedWeight(const FitResult& result, const SavedWeightInputs& in);

    // 逐事件的权重 + 干涉对（writeInterfResult 用；树名同为 saved_weight）。
    // 数据全部来自 FitResult：result.interf_weights（partial_names / pair_names /
    // weights[pair*n_phsp + event]）。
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
    void writeInterferenceMatrix(const std::string& name,
                                 const std::vector<double>& diag,
                                 const std::vector<double>& off,
                                 int npartials, double scale);

    // 目录 + 轴标签（xlabel/ylabel）。创建目录是写入职责，不属于计算侧。
    void writePlotTitles(const std::string& dir_name,
                         const std::vector<std::string>& display);

    // 观测直方图：三个来源分别写进同名目录（hdata / hbkg / hfit）。
    // 1D/2D 由 plot.is2d 决定，调用方不用分支。
    void writePlotData(const FitResult::FitPlot& p);
    void writePlotBkg(const FitResult::FitPlot& p);
    void writePlotFit(const FitResult::FitPlot& p);   // 含每分波的 h_<name>

    // 访问误差矩阵：n×n，行主序（空 = 不写）
    void writeMatrix(const std::string& name, const std::vector<double>& m, int n);

    // integrals 树：样本量（Σw）与相干总额
    struct IntegralsSummary {
        double N_rec = 0.0, W_rec = 0.0;
        double N_gen = 0.0, W_gen = 0.0;
        int npartials = 0;
    };
    void writeIntegrals(const IntegralsSummary& s);

    // 显式关闭（幂等）：正常路径在析构里调用；需要"写完立刻落盘"时也可主动调
    void close();

private:
    TFile* file_ = nullptr;
};

}  // namespace ctpwa
