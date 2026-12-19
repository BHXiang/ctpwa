// include/CouplingHessian.h — 耦合方向的 Hessian（Jacobian 用）
//
// P4：`analysis::computeCouplingHessian`（137 行）。它的六个依赖里有五个已经自由化
// （computeQuadraticForm / computePhspHessian / reduceHessianWithConstraints /
// hessianSegmentContrib / hessianFastPathEnabled），只剩 `freeParamsToAmplitudes`
// 还需要回调——所以这次搬得很干净，也顺带把 FitFractions 里那个
// `coupling_hessian` 回调去掉。
#pragma once

#include "ComplexType.h"

#include <Parameters.cuh>

#include <torch/extension.h>

#include <cstddef>
#include <functional>
#include <vector>

namespace ctpwa {

struct CouplingHessianCtx {
    const std::vector<ctComplex*>* d_all_amplitudes = nullptr;
    const std::vector<std::vector<int>>* events = nullptr;
    const std::vector<std::vector<int>>* amp_offsets = nullptr;
    const std::vector<double*>* data_weights = nullptr;
    const std::vector<double*>* bkg_weights = nullptr;
    const ctComplex* d_phsp_matrix = nullptr;   // B̄
    const Parameters* params = nullptr;         // 耦合矩阵/约束
    int n_amplitudes = 0;
    int n_polar = 0;
    bool float_amps = false;
    int primary_dev = 0;
    double data_total_weight = 0.0;
    double bkg_integral = 0.0;

    std::function<torch::Tensor(const torch::Tensor&)> free_params_to_amplitudes;

    // ---- Phase 2C 复审加固：与 FullHessianCtx 同口径的冻结参数/瞬态报告 ----
    // 由 analysis 从 FitExecutionPlan/ExecutionPolicy 填入（执行路径不再读 env/查显存）：
    //   hessian_segment_chunk  每段/上转窗口事件数（0 → 默认 50000）
    //   hessian_unified_chunk  本函数不使用（保留字段与 FullHessianCtx 对齐）
    //   hessian_fast           true=fast；false=legacy（CPU 实际仍 fast）
    //   hessian_transient_peak 每 GPU 实际瞬态峰值（max 累计；含 vv 累加/peer 缓冲、
    //                          segment 瞬态、约化阶段与累加缓冲并存的 reduced 张量、
    //                          约束表与小缓冲；不含调用方输入；计划 misc 已含
    //                          hessian_output（= (2a+P)²*8）预算）。
    int hessian_segment_chunk = 0;
    int hessian_unified_chunk = 0;
    bool hessian_fast = true;
    std::vector<std::size_t>* hessian_transient_peak = nullptr;
};

// 返回 [2·n_amps, 2·n_amps] 的耦合方向 Hessian（已按 trans 约束约化前）。
torch::Tensor computeCouplingHessian(const CouplingHessianCtx& ctx,
                                     const torch::Tensor& vector);

}  // namespace ctpwa
