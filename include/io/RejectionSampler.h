// include/io/RejectionSampler.h — 舍选抽样（阶段 6：从 analysis 里独立出来）
//
// `analysis::generateMC` 里"抽平坦候选 → 算强度 → 舍选 → 汇总统计"这一整套逻辑
// 与分波分析本身无关：它只需要两个可调用对象（生成候选、算强度）。抽出来之后：
//
//   * 可以脱离 analysis 单测（给一个解析强度，验证接受率与无偏性）；
//   * weighted / unweighted、max_weight 自适应抬高、max_trials 截断这些规则
//     集中在一处，不再被 200 行的成员函数埋住。
#pragma once

#include <torch/extension.h>

#include <cstdint>
#include <functional>
#include <optional>

namespace ctpwa {

struct RejectionSamplerCtx {
    // 生成 n 个平坦候选，形状 [n, n_final, 4]（float64 CPU）
    std::function<torch::Tensor(int64_t n, uint64_t seed)> generate_flat;
    // 强度：输入候选事件，返回 [n] float64
    std::function<torch::Tensor(const torch::Tensor&)> intensity;

    int64_t batch = 100000;      // 每批平坦候选数
    int64_t max_trials = -1;     // 平坦候选上限（<0 = 不限）
    std::optional<double> max_weight;   // 已知 Imax；空 = 自动估计（含抬高重判）
    uint64_t seed = 0;
    bool weighted = false;
};

struct RejectionSamplerResult {
    torch::Tensor events;    // [n_events, n_final, 4]
    torch::Tensor weights;   // weighted 模式：[n_events]；否则空
    int64_t n_flat = 0;          // 实际生成的平坦候选数
    int64_t n_genbod_trials = 0; // 相空间生成器内部的尝试数（由调用方补）
    bool truncated = false;
    double max_weight = 0.0;     // 最终用的 Imax
};

RejectionSamplerResult runRejectionSampler(const RejectionSamplerCtx& ctx, int64_t n);

}  // namespace ctpwa
