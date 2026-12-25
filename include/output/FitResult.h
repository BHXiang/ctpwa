// include/output/FitResult.h — 写出结果的数据载体（阶段 4.4）
//
// 目标（方案 §7.3）：`output/` 里不允许出现 `analysis`。做法是把"算什么"和"怎么写"
// 分开——`analysis` 负责把结果填进这个结构体，writer 只吃 `FitResult const&`。
//
// 这里刻意**只有 host 数据**：没有 device 指针、没有 analysis、没有 ROOT 类型。
// 这样 writer 可以脱离拟合上下文单独测试（见 tests/ 里的 writeResult 相关用例）。
#pragma once

#include <string>
#include <vector>

namespace ctpwa {

struct FitResult {
    // ---- 样本规模 ----
    int n_partials = 0;        // 分波数（= nSLvectors.size()）
    long n_phsp = 0;           // phsp 事件总数（所有卡加起来）

    // ---- 逐事件结果 ----
    // total[e]              : 该事件的全模型强度（未归一化）
    // partials[p*n_phsp + e]: 第 p 个分波的贡献
    // 布局与 kernel 输出一致（p-major），saved_weight 树直接按这个顺序读。
    std::vector<double> total;
    std::vector<double> partials;

    // ---- 归一化量 ----
    double phsp_integral = 0.0;   // Σ phsp 权重 × 强度
    double data_integral = 0.0;   // 数据侧总量（saved_weight 的 total_weight 用它）
    double norm_factor = 1.0;     // partial → 份额的换算因子

    // ---- 观测直方图（1D/2D）----
    // 计算侧填 bin 内容（host 数组），writer 只负责经 rootio 编码并写结果文件——
    // 这样 output/ 完全不需要设备动量或 analysis 状态。
    struct FitPlot {
        std::string name;              // 目录名（= PlotConfig.name）
        bool is2d = false;
        int nbins = 0, nbins_y = 0;    // is2d 时才有 nbins_y
        double lo = 0.0, hi = 0.0;     // x 轴
        double lo_y = 0.0, hi_y = 0.0; // y 轴（is2d）
        // 1D: 长度 nbins；2D: 长度 nbins_x×nbins_y，行主序（y 变化最快）
        std::vector<double> data;      // hdata
        std::vector<double> bkg;       // hbkg
        std::vector<double> fit;       // hfit（已含 normFactor）
        std::size_t nCells() const
        {
            return is2d ? (std::size_t)nbins * (std::size_t)nbins_y : (std::size_t)nbins;
        }
        std::vector<std::string> partial_names;               // 分波名（sanitize 后）
        std::vector<std::vector<double>> partials;            // [p][bin]，已 Scale
    };
    std::vector<FitPlot> plots;

    // ---- 元信息 ----
    std::vector<std::string> legends;   // 分波名（写 legnds 树）

    // ---- 参数与元信息（P2B.4：FitResult 是完整 host 结果载体）----
    // values: 完整统一参数向量 [Re(v), Im(v), θ] 的 host 拷贝（与 getNParams() 同长）；
    // names : getParamNames()（耦合参数名 + free θ 名；耦合名按 [Re|Im] 共用）；
    // n_vector / n_theta: 与 ParameterPlan 一致的自由耦合参数/θ 个数。
    struct FitParameters {
        std::vector<double> values;
        std::vector<std::string> names;
        int n_vector = 0;
        int n_theta = 0;
    };
    FitParameters parameters;

    // ---- 干涉矩阵（原始积分；writer 按相干总额 W 归一化后经 rootio 写矩阵对象）----
    // diag[i] = Σw|A_i|²；off[i*n+j] = Σw·2Re(A_i A_j*)（i<j；行主序 n×n）；
    // N = 样本 Σw；W = 相干总额 Σ_i diag + Σ_{i<j} off（= Σw|ΣA|²）。
    struct FitInterferenceMatrix {
        int n_partials = 0;
        std::vector<double> diag;
        std::vector<double> off;
        double N = 0.0;
        double W = 0.0;
    };
    FitInterferenceMatrix interference_rec;    // 重建侧（phsp）
    FitInterferenceMatrix interference_gen;    // 产生侧（phsp_truth）
    bool have_rec = false;      // 重建侧产生了矩阵（对应当前 !P_diag.empty()）
    bool have_truth = false;    // 产生侧产生了矩阵（phsp_truth 存在，即便为空文件）

    // ---- 误差矩阵（行主序 n×n；空 = 不写该对象）----
    // name 为输出矩阵对象名（"interference_rec_err" / "interference_gen_err"）。
    struct FitMatrixBlock {
        std::string name;
        int n = 0;
        std::vector<double> values;
    };
    std::vector<FitMatrixBlock> error_matrices;

    // ---- integrals 树（N/W 与 npartials；present=false 不写）----
    struct FitIntegrals {
        double N_rec = 0.0, W_rec = 0.0;
        double N_gen = 0.0, W_gen = 0.0;
        int n_partials = 0;
        bool present = false;
    };
    FitIntegrals integrals;

    // ---- writeInterfResult 的逐事件干涉对（saved_weight 树）----
    // partial_names[q] : 分波分支后缀（weight_<name>）；
    // pair_names[q]    : 干涉对分支名（interf_<i>_<j>）；
    // weights[q*n_phsp + e] : 第 q 对干涉、第 e 个事件的值（pair-major，与 kernel 一致）。
    struct FitInterfWeights {
        std::vector<std::string> partial_names;
        std::vector<std::string> pair_names;
        std::vector<double> weights;
    };
    FitInterfWeights interf_weights;

    bool empty() const { return n_phsp <= 0; }
    void resize(long n_ev, int n_parts)
    {
        n_phsp = n_ev;
        n_partials = n_parts;
        total.assign((size_t)n_ev, 0.0);
        partials.assign((size_t)n_ev * (size_t)n_parts, 0.0);
    }
};

}  // namespace ctpwa
