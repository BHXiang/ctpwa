// include/HessianContrib.h — 单个 (GPU, 样本段) 的数据/本底 Hessian 贡献
//
// P4：`analysis::hessianSegmentContrib`（58 行）只读 8 个成员，且调用的
// computeDataHessianContrib / computeDataHessianContribFast 本来就是 ComputeHessian.cu
// 里的自由函数——所以它不需要任何回调，纯参数化即可搬走。
//
// 这是 getHessian 那一簇里最先能搬的一块：把它的数据/权重布局从类状态改成参数之后，
// 剩下的 getHessian 依赖面会小一些。
#pragma once

#include "ComplexType.h"

#include <algorithm>
#include <cstddef>
#include <cstdlib>
#include <iostream>
#include <vector>

namespace ctpwa {

// fast / legacy Hessian 路径选择（P4：从 Analysis.h 上移，供抽出的模块共用）
// Phase 2C 复审加固：本函数只在**计划构建期**（executionPolicyFromEnv）用于冻结
// `hess_fast`；getHessian/computeCouplingHessian 的执行路径改用调用方传入的
// `ctx.hessian_fast`（来自 FitExecutionPlan → ExecutionPolicy），不再懒读 env。
inline bool hessianFastPathEnabled()
{
#if defined(CTPWA_BACKEND_CPU)
    // CPU 后端只移植了 fast 路径（gnBlockReduce + 加权 Gram）。legacy 路径
    // （perEventHessian + reduceHessian 的 chunk 循环）在 CPU 上尚未验证，
    // 会读到未初始化的 chunk 缓冲（实测 NaN）→ 这里强制走 fast 并明确告知。
    const char* e = getenv("CTPWA_HESS_FAST");
    if (e != nullptr && atoi(e) == 0) {
        std::cerr << "[ctpwa] CPU 后端不支持 CTPWA_HESS_FAST=0（legacy Hessian 路径"
                     "尚未移植），已改用 fast 路径\n";
    }
    return true;
#else
    const char* e = getenv("CTPWA_HESS_FAST");
    return e == nullptr || atoi(e) != 0;
#endif
}

// 把一次瞬态峰值写入 per-GPU 报告向量（max 累计；向量为 nullptr 时无操作）。
// `out` 尺寸不足时自动 resize（初值 0）。FullHessian/CouplingHessian/AmpCalc 共用。
inline void reportTransientPeak(std::vector<std::size_t>* out, int gpu,
                                std::size_t bytes)
{
    if (out == nullptr || gpu < 0) return;
    const std::size_t g = static_cast<std::size_t>(gpu);
    if (out->size() <= g) out->resize(g + 1, 0);
    if ((*out)[g] < bytes) (*out)[g] = bytes;
}

// data/bkg 段 Hessian 贡献（每 GPU 一段），含 chunk 计划化与瞬态峰值报告。
// Phase 2C 复审加固：
//   * chunk_events：每段/每上转窗口的事件数（0 → 默认 50000，不再读 env/查空闲
//     显存）；上转窗口与 computeDataHessianContrib(Fast/GN) 的 chunk 同步。
//   * transient_peak：可选输出；记录 `base_live_bytes + 本次段内实际峰值`（max
//     累计；base_live_bytes 供 FullHessian/CouplingHessian 把同时存活的 vv
//     Hessian 累加缓冲计入）。
//   * 数值语义不变：chunk 只改变分块/归约顺序；权重取负、float 上转、fast/legacy
//     公式与旧实现逐项一致。
void hessianSegmentContrib(
    const std::vector<ctComplex*>& d_all_amplitudes,
    const std::vector<std::vector<int>>& events,
    const std::vector<std::vector<int>>& amp_offsets,
    const std::vector<double*>& data_weights,
    const std::vector<double*>& bkg_weights,
    bool float_amps,
    int n_amplitudes,
    int n_polar,
    int gpu, int seg,
    const ctComplex* d_v, double* d_hess,
    int n_amp, bool fast,
    int chunk_events = 0,
    std::vector<std::size_t>* transient_peak = nullptr,
    std::size_t base_live_bytes = 0);

}  // namespace ctpwa
