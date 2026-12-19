// src/HessianContrib.cu — 见 include/HessianContrib.h
//
// Phase 2C 复审加固：
//   * 段内上转窗口 / chunk 由计划（ExecutionPolicy → hessianSegmentChunk）传入，
//     不再在执行路径读 CTPWA_HESS_CHUNK 或按空闲显存决定分块；
//   * bkg 权重缓冲与 float 上转窗口改 DevBuffer RAII（异常/早退不泄漏），分配
//     失败显式抛错；
//   * 实际瞬态峰值（base_live_bytes + 段内峰值）经 transient_peak 回报，供
//     FitExecutionPlan::hessian_transient 对账。
#include <HessianContrib.h>

#include "BackendHelpers.h"
#include "DeviceGuard.h"
#include <DevBuffer.h>

#include <ComputeHessian.cuh>   // computeDataHessianContrib(Fast/GN) / castF2ToDouble2Kernel
                                // + kDefaultHessChunkEvents

#include <algorithm>
#include <cstddef>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

namespace ctpwa {

namespace {

// 带错误检查的 DevBuffer 分配（move-only RAII；在 dev 上分配/释放）。
template <class T>
static DevBuffer<T> allocSegmentBuffer(int dev, std::size_t n, const char* what)
{
    DevBuffer<T> buf(dev, n);
    if (n > 0 && !buf) {
        throw std::runtime_error(
            std::string("[ctpwa] hessianSegmentContrib: ") + what +
            " 分配失败 (" + std::to_string(n * sizeof(T)) + " B, gpu=" +
            std::to_string(dev) + ")");
    }
    return buf;
}

}  // namespace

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
    int chunk_events,
    std::vector<std::size_t>* transient_peak,
    std::size_t base_live_bytes)
{
    int nEv = (seg == 1) ? events[gpu][1]
                         : ((events[gpu].size() > 2) ? events[gpu][2] : 0);
    if (nEv <= 0) {
        // 即使本段无事件，调用方已持有 base_live（如 vv Hessian 累加缓冲），
        // 仍按基座计入峰值（与计划公式中"每卡放置"口径一致）。
        reportTransientPeak(transient_peak, gpu, base_live_bytes);
        return;
    }

    // chunk 计划化：0 → 默认 50000（旧 kHChunk 默认）；不再懒读 env。
    const int chunk_cap = (chunk_events > 0) ? chunk_events : kDefaultHessChunkEvents;
    const int dev = (gpu >= 0) ? gpu : ctpwa::current_device();

    const double* d_w = nullptr;
    DevBuffer<double> d_w_own;   // seg==2：取负后的本底权重（RAII）
    if (seg == 1) {
        d_w = (gpu < (int)data_weights.size()) ? data_weights[gpu] : nullptr;
    } else {
        d_w_own = allocSegmentBuffer<double>(dev, (size_t)nEv,
                                             "bkg_weights_neg");
        if (gpu < (int)bkg_weights.size() && bkg_weights[gpu] != nullptr) {
            std::vector<double> h_w_neg(nEv);
            cudaMemcpy(h_w_neg.data(), bkg_weights[gpu],
                       nEv * sizeof(double), cudaMemcpyDeviceToHost);
            for (int i = 0; i < nEv; ++i) h_w_neg[i] = -h_w_neg[i];
            cudaMemcpy(d_w_own.data(), h_w_neg.data(),
                       nEv * sizeof(double), cudaMemcpyHostToDevice);
        } else {
            std::vector<double> h_w_neg(nEv, -1.0);
            cudaMemcpy(d_w_own.data(), h_w_neg.data(),
                       nEv * sizeof(double), cudaMemcpyHostToDevice);
        }
        d_w = d_w_own.data();
    }

    // 段内瞬态峰值：权重（若本段自有）+（可选）上转窗口 + compute 内部 chunk
    // 缓冲。调用方已持有的 vv Hessian 缓冲通过 base_live_bytes 计入。
    std::size_t peak_local = d_w_own.bytes();

    auto run = [&](const ctComplex* d_amp_seg, int n_ev, const double* d_w_c,
                   std::size_t* child_peak) {
        if (fast) {
            computeDataHessianContribFast(d_amp_seg, d_v, d_w_c, d_hess,
                                          n_ev, n_polar, n_amp, chunk_cap,
                                          child_peak);
        } else {
            computeDataHessianContrib(d_amp_seg, d_v, d_w_c, d_hess,
                                      n_ev, n_polar, n_amp, chunk_cap,
                                      child_peak);
        }
    };

    if (!float_amps || ctIsFloatComplex) {
        // 原生 float .so：A 本身就是 ctComplex（cuComplex），kernel 直接读；
        // 全 double .so：A 是 ctComplex（cuDoubleComplex），也直接读。
        std::size_t child = 0;
        run(d_all_amplitudes[gpu] + amp_offsets[gpu][seg], nEv, d_w, &child);
        peak_local = std::max(peak_local, d_w_own.bytes() + child);
        reportTransientPeak(transient_peak, gpu, base_live_bytes + peak_local);
        return;
    }

    // 窗口化上转：窗口大小 = chunk_cap（与计划 hessian_segment_chunk 同步）。
    // 每个窗口内上转缓冲 dbl 与 compute 的 chunk 缓冲同时存活 → 峰值 = 权重 +
    // 上转窗口 + compute 峰值（与计划公式 upcast + fast/fallback 一致）。
    const float2* fseg = reinterpret_cast<const float2*>(d_all_amplitudes[gpu])
                       + amp_offsets[gpu][seg];
    const int segStride = n_polar * n_amplitudes;
    for (int off = 0; off < nEv; off += chunk_cap) {
        const int nch = std::min(chunk_cap, nEv - off);
        const int nTot = nch * segStride;
        DevBuffer<ctComplex> dbl = allocSegmentBuffer<ctComplex>(
            dev, (size_t)nTot, "upcast_window");
        CTPWA_LAUNCH(castF2ToDouble2Kernel, (nTot + 255) / 256, 256, 0,
                     fseg + (size_t)off * segStride,
                     reinterpret_cast<cuDoubleComplex*>(dbl.data()), nTot);
        std::size_t child = 0;
        run(dbl.data(), nch, d_w ? d_w + off : nullptr, &child);
        peak_local = std::max(peak_local, d_w_own.bytes() + dbl.bytes() + child);
    }
    reportTransientPeak(transient_peak, gpu, base_live_bytes + peak_local);
}

}  // namespace ctpwa
