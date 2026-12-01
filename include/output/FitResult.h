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

    // ---- 观测直方图（1D）----
    // 计算侧填 bin 内容（host 数组），writer 只负责建 TH1F 并写文件——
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
