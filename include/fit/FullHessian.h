// include/FullHessian.h — 统一 Hessian（耦合 + θ 的 (2n+nt)² 矩阵）
//
// P4：`analysis::getHessian` 是 god class 里最大的单体（685 行）。它的 12 个依赖
// 在这二十轮里已经逐个自由化——`computePhspHessian` / `computeQuadraticForm` /
// `reduceHessianWithConstraints` / `computeFactorNLL(F)` / `hessianSegmentContrib` /
// `computeCouplingHessian` 都不再是成员函数，只剩 `freeParamsToAmplitudes` 一个回调。
//
// 这正是 P4 "先搬底层"策略的终点：最后搬的是最大的那个，而它的接口反而最小。
#pragma once

#include "ComplexType.h"

#include <AmpGen.cuh>    // AmpCalc
#include <Parameters.cuh>

#include <torch/extension.h>

#include <HessianWorkspace.h>

#include <cstddef>
#include <functional>
#include <vector>

namespace ctpwa {

struct NLLPersistentWorkspace;

// M2 / Phase 2B 状态契约（P2B.3、P2B.5）：
//   * getHessian 是数值函数：不再调用 amp_calc->reComputeAmps()，也不再调用
//     rebuildPhspGram()，不修改 θ 记录 / 常驻 A / phsp Gram。
//   * 调用方（analysis::getHessian）必须在进入前通过
//     AnalysisState::ensureAmplitudes(theta) + ensureGram() 使 ctx.d_all_amplitudes
//     （及 ∂A/∂θ 表 / runtime AmpCalc 的 θ 派生参数）与 ctx.d_phsp_matrix 对应
//     params 的 θ；成功后 state 的 θ/A/Gram 均停在该 θ。
//   * phsp 流式模式（ctx.phsp_freed=true，要求无自由 θ）下 Gram 在构造期固定，
//     ensureGram() 为 no-op；本函数直接使用该固定 Gram，不重建。
//   * 若绕过 analysis wrapper 直接调用，调用方需自行满足上述前置条件。
//   * hess_ws/nll_ws 为调用方提供的可复用临时缓冲；amp_calc 仅用于
//     computeUnifiedHessian 与耦合梯度；数值计算/ctx 字段/函数签名不变。
struct FullHessianCtx {
    // ---- 布局/设备 ----
    std::vector<ctComplex*>* d_all_amplitudes = nullptr;   // 调用方 ensure 后的当前 θ 常驻 A 表
    const std::vector<std::vector<int>>* events = nullptr;
    const std::vector<std::vector<int>>* events_offsets = nullptr;   // 兼容保留（2B 不再用于重算）
    const std::vector<std::vector<int>>* amp_offsets = nullptr;
    const std::vector<double*>* data_weights = nullptr;
    const std::vector<double*>* bkg_weights = nullptr;
    const std::vector<double*>* phsp_weights = nullptr;   // 兼容保留（Gram 由 ensureGram 维护）
    ctComplex* d_phsp_matrix = nullptr;   // 调用方 ensure 后的当前 θ Gram（phsp_freed 时为构造期固定值）
    Parameters* params = nullptr;
    int n_amplitudes = 0;
    int n_polar = 0;
    int primary_dev = 0;
    bool float_amps = false;
    bool phsp_freed = false;
    double data_total_weight = 0.0;
    double bkg_integral = 0.0;

    AmpCalc* amp_calc = nullptr;          // 仅用于 computeUnifiedHessian / 耦合梯度（不再重算 A）

    // 调用方的 Hessian 临时缓冲（由 analysis 持有 → 跨调用复用、按对象隔离）。
    // 为 nullptr 时 getHessian 会退回"本次调用新建"的行为，便于测试/一次性调用。
    HessianWorkspace* hess_ws = nullptr;
    // NLL 低层 kernel 的按 GPU scratch（仍由 analysis 持有；getHessian 必须提供）。
    NLLPersistentWorkspace* nll_ws = nullptr;

    // ---- 唯一剩下的算法回调（乘法链映射）----
    std::function<torch::Tensor(const torch::Tensor&)> free_params_to_amplitudes;

    // ---- Phase 2C 复审加固：Hessian chunk 计划化与瞬态峰值报告 ----
    // 以下分块参数由 FitExecutionPlan/ExecutionPolicy 冻结后由 analysis 填入；
    // 默认 0/true 兼容旧调用（但执行路径不再读 env 或按空闲显存决定分块）：
    //   hessian_segment_chunk  每段/每上转窗口事件数（0 → 默认 50000）
    //   hessian_unified_chunk  θ-Hessian 事件窗口（0 → AmpCalc 冻结策略，默认 150000）
    //   hessian_fast           true=fast 路径；false=legacy（CPU 后端仍强制 fast）
    //   hessian_transient_peak 可选输出：每 GPU 本次 getHessian 实际瞬态峰值字节
    //                          （max 累计；含 vv Hessian 缓冲、segment 瞬态、
    //                          unified 窗口/remote/权重等；coupling 模式下同时计入
    //                          非返回的临时总 Hessian `hessian`；**不含**常驻 A/Gram、
    //                          HessianWorkspace 持久缓冲与最终返回的 Hessian/hess_fit
    //                          输出张量；详见 FullHessian.cu 的实现注释）。
    int hessian_segment_chunk = 0;
    int hessian_unified_chunk = 0;
    bool hessian_fast = true;
    std::vector<std::size_t>* hessian_transient_peak = nullptr;
};

// 返回统一 Hessian [2n+nt, 2n+nt]（float64，在主设备上）。
torch::Tensor getHessian(FullHessianCtx& ctx, const torch::Tensor& params);

}  // namespace ctpwa
