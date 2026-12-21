// include/fit/PhspStreaming.h — phsp 流式模式设备 helper（P1.5 / INV-09）
//
// 这些 kernel/wrapper 原先定义在 include/app 下 analysis 编排头的 helper 区，导致
// PhspGramBuild.cu（以及 NLLFunction.h）为拿到它们而反向依赖上层编排头。
// P1.5 迁到 fit/ 层的独立 support 头：
//   * PhspGramBuild.cu 直接 include 本头（不再 include 上层编排头）；
//   * NLLFunction.h 显式 include 本头（scalePhspSByWeightKernel）；
//   * 上层编排头仍 include 本头，保持既有调用者可见性与行为不变。
//
// 约束：本文件不得 include 上层编排头（INV-09）；只依赖 Backend 宏与复数类型。
#pragma once

#include <Backend.h>   // CTPWA_KERNEL / CTPWA_LAUNCH / CTPWA_TID / ctComplex / cuDoubleComplex

#include <cmath>       // sqrt
#include <cstddef>     // std::ptrdiff_t

// ----------------------------------------------------------------
// phsp 流式模式辅助 kernel（Constraints.free_phsp_amplitudes）
// ----------------------------------------------------------------
// 批振幅 float→double 转换（供 cublasZgemm 累加 double phsp 矩阵）
static CTPWA_KERNEL void castPhspBatchToDoubleKernel(
    const ctComplex* __restrict__ src, cuDoubleComplex* __restrict__ dst, int total)
{
    const int i = CTPWA_TID();
    if (i >= total) return;
    dst[i] = make_cuDoubleComplex((double)src[i].x, (double)src[i].y);
}

// 双精度 phsp Gram 的逐事例权重缩放（与 scalePhspAmpsKernel 同语义）：
//   amp[e,p,a] *= sqrt(w[e] / W_total)
// 流式 double 矩阵必须和 float32 矩阵用同一归一化，否则 double 矩阵少除 W_total，
// 所有读它的消费者（W_rec、writeResult 的 interference_rec、误差矩阵）会大 N 倍。
static CTPWA_KERNEL void scalePhspAmpsDoubleKernel(
    cuDoubleComplex* __restrict__ d_amp, const double* __restrict__ d_weights,
    int nEvents, int nPolar, int nAmp, double inv_W_total)
{
    const std::ptrdiff_t idx = (std::ptrdiff_t)CTPWA_TID();
    const std::ptrdiff_t total = (std::ptrdiff_t)nEvents * nPolar * nAmp;
    if (idx >= total) return;
    const int evt = (int)((idx / nAmp) / nPolar);
    const double scale = (d_weights != nullptr)
        ? sqrt(d_weights[evt] * inv_W_total)
        : sqrt(inv_W_total);
    d_amp[idx].x *= scale;
    d_amp[idx].y *= scale;
}
static void scalePhspAmpsDouble(cuDoubleComplex* d_amp, const double* d_w,
    int nEvents, int nPolar, int nAmp, double inv_W_total)
{
    const std::ptrdiff_t total = (std::ptrdiff_t)nEvents * nPolar * nAmp;
    if (total <= 0) return;
    const int grid = (int)((total + 255) / 256);
    CTPWA_LAUNCH(scalePhspAmpsDoubleKernel, grid, 256, 0, d_amp, d_w,
        nEvents, nPolar, nAmp, inv_W_total);
}

// phsp θ 梯度: S_ev,p ← S_ev,p · (w_ev / W_total)
// （computeResonanceGradient 把 S 当"逐事件权重"消费；先乘 w/W 即得
//  Σ (w/W) ∂f/∂θ，配合 phsp_sign=-N_eff/phsp_factor）
static CTPWA_KERNEL void scalePhspSByWeightKernel(
    ctComplex* __restrict__ d_S, const double* __restrict__ d_w,
    int nEvents, int nPolar, double inv_W)
{
    const int evt = CTPWA_TID();
    if (evt >= nEvents) return;
    const double s = (d_w ? d_w[evt] : 1.0) * inv_W;
    for (int p = 0; p < nPolar; ++p) {
        const int idx = evt * nPolar + p;
        d_S[idx] = ctMake(d_S[idx].x * s, d_S[idx].y * s);
    }
}

// y += x（cuDoubleComplex 版 axpy）
static CTPWA_KERNEL void axpyZComplexKernel(
    cuDoubleComplex* __restrict__ y, const cuDoubleComplex* __restrict__ x,
    std::ptrdiff_t n)
{
    const std::ptrdiff_t i = (std::ptrdiff_t)CTPWA_TID();
    if (i >= n) return;
    y[i].x += x[i].x;
    y[i].y += x[i].y;
}
static void axpyZComplex(cuDoubleComplex* y, const cuDoubleComplex* x, std::ptrdiff_t n)
{
    const int grid = (int)((n + 255) / 256);
    CTPWA_LAUNCH(axpyZComplexKernel, grid, 256, 0, y, x, n);
}
