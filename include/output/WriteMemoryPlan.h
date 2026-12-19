// include/output/WriteMemoryPlan.h — 写出路径「全量设备缓冲」的计划视图（Phase 2C）
//
// 复审背景：ResultBuilder 的最终结果设备缓冲（d_final_result_vec /
// d_partial_result_vec）、writeInterfResult 的全尺寸 total/partial/interference
// 缓冲与 float2→double 全量上转、以及 writeResult 的全量四动量缓冲，原先都不在
// FitExecutionPlan 里（OutputWorkspace 只覆盖分块临时缓冲）。本头文件定义纯 host
// 的 WriteMemoryPlan：AnalysisWrite 从 FitExecutionPlan::per_gpu[g] 的
// output_* 字段填充，ResultBuilder / AnalysisWrite 只消费本结构，**不依赖**
// runtime/ExecutionPlan 头，也**不重复**任何尺寸公式（字节数只来自计划字段）。
//
// 字段口径（每卡，字节；与 ExecutionPlan.cu 的 output_full 公式一一对应）：
//   output_result_final_bytes    ResultBuilder 的 d_final_result_vec[g]  = n_phsp*8
//   output_result_partial_bytes  ResultBuilder 的 d_partial_result_vec[g] = n_phsp*npartials*8
//   output_momenta_bytes         convertToLorentzVectors 的每卡四动量缓冲
//                                 = (nPhsp+nData+nBkg)*n_config_particles*32
//                                   （EventData.momenta 是全部样本合并视图；LorentzVector
//                                    = 4 doubles = 32B；粒子索引空间 = config Particles）
//   output_interf_total_bytes    writeInterfResult 的 d_total[g]          = n_phsp*8
//   output_interf_partial_bytes  writeInterfResult 的 d_partial[g]        = n_phsp*npartials*8
//   output_interf_pairs_bytes    writeInterfResult 的 d_intf[g]           = n_phsp*npairs_max*8
//                                 （npairs_max = npartials*(npartials-1)/2；按计划上限分配）
//   output_interf_upcast_bytes   writeInterfResult 的 d_amp_dbl[g]（全量上转；仅混合精度档）
//                                 = (float_amps && !native_float_so) ? n_phsp*n_polar*n_amp*16 : 0
//   output_misc_bytes            小缓冲保守上界（d_nSLvectors / d_total_integral /
//                                 d_wave_mask / d_selected_integral / d_pair_list /
//                                 2×extended torch 向量等；≥ 本头实际口径）
//   full_bytes                   = max(result_final+result_partial+momenta,
//                                      interf_total+interf_partial+pairs+upcast)
//                                  + output_misc_bytes
//
// writeResult 与 writeInterfResult 不会同时持有各自的全量缓冲，因此 output_full
// 区域按两者的 max 计入计划预算；实际峰值按各自路径分别上报（高水位取 max）。
#pragma once

#include <algorithm>
#include <cstddef>
#include <vector>

namespace ctpwa {

// 与 FitExecutionPlan::GpuMemoryPlan 的 output_* 字段同名镜像；由 AnalysisWrite
// 在每次写出前从 fit_plan_.per_gpu[g] 填充（plan 未落盘字段时编译期即暴露）。
struct WriteMemoryPlan {
    std::size_t output_result_final_bytes = 0;
    std::size_t output_result_partial_bytes = 0;
    std::size_t output_momenta_bytes = 0;
    std::size_t output_interf_total_bytes = 0;
    std::size_t output_interf_partial_bytes = 0;
    std::size_t output_interf_pairs_bytes = 0;
    std::size_t output_interf_upcast_bytes = 0;
    std::size_t output_misc_bytes = 0;
    std::size_t full_bytes = 0;

    // 可选布局元数据（AnalysisWrite 从计划/布局填充；0 = 未提供、不校验）。
    // 用于 ResultBuilder/AnalysisWrite 在分配前做「计划 vs 实际布局」显式交叉校验。
    int n_phsp = 0;         // 本卡 phsp 事件数
    int n_total_events = 0; // 本卡全部样本事件数（phsp+data+bkg；四动量缓冲事件数）
    int n_partials = 0;     // 分波数（= nSLvectors.size()）
    int n_pairs_max = 0;    // 干涉对上限 = n_partials*(n_partials-1)/2
    int n_particles = 0;    // 四动量索引空间粒子数 = config Particles 数（含初态）
    bool upcast = false;    // 是否需要 float2→double 全量上转

    // 依据本计划字段推导的大缓冲（不含 misc）与 full 预算。
    std::size_t result_full_bytes() const
    {
        return output_result_final_bytes + output_result_partial_bytes +
               output_momenta_bytes;
    }
    std::size_t interf_full_bytes() const
    {
        return output_interf_total_bytes + output_interf_partial_bytes +
               output_interf_pairs_bytes + output_interf_upcast_bytes;
    }
    std::size_t biggest_full_bytes() const
    {
        return std::max(result_full_bytes(), interf_full_bytes());
    }
    std::size_t expected_full_bytes() const
    {
        return biggest_full_bytes() + output_misc_bytes;
    }
};

// 每卡四动量索引空间粒子数：ResultBuilder 用 `(*ctx.particles).size()` 建
// particleToIndex（与 convertToLorentzVectors 的 n_particles 相同），计划
// output_momenta_bytes 必须按该计数推导（不是 cas 索引空间 program.n_particles）。
inline std::size_t outputMomentaBytes(std::size_t n_total_events,
                                      std::size_t n_config_particles)
{
    // LorentzVector = {double E, Px, Py, Pz} = 32B。
    return n_total_events * n_config_particles * 32u;
}

// ---- 实际小缓冲口径（与 ResultBuilder / AnalysisWrite 的真实分配一致）----
//
// 计划 output_misc_bytes 是保守上界（含上限波掩码/全部 pair/64B 余量）；
// 实际峰值上报使用下面按调用路径计算的「实际小缓冲和」，因此实际 ≤ 计划。
// 注意：extended torch 向量按 2×n_amp×16 保守计数（原始向量 + 每卡副本；
// coupling-matrix 路径实际为 complex64 8B/元素，legacy 路径 16B/元素）。

// writeResult 每卡实际小缓冲：
//   d_nSLvectors(int[npartials]) + d_total_integral(double)
//   + [has_waves] d_wave_mask(int[npartials]) + d_selected_integral(double)
//   + extended torch 向量（原始 + 每卡副本）
inline std::size_t writeResultObservedMiscBytes(bool has_waves, int n_partials,
                                                int n_amplitude)
{
    const std::size_t np =
        static_cast<std::size_t>(n_partials > 0 ? n_partials : 1);
    const std::size_t na =
        static_cast<std::size_t>(n_amplitude > 0 ? n_amplitude : 0);
    std::size_t total = np * sizeof(int) + sizeof(double);  // nSL + total_integral
    if (has_waves) {
        total += np * sizeof(int) + sizeof(double);          // wave_mask + selected
    }
    total += 2u * na * 16u;                                   // extended 向量上界
    return total;
}

// writeInterfResult resident 每卡实际小缓冲：
//   d_nsl(int[npartials]) + d_pair_list(int[npairs]) + d_total_integral(double)
//   + ev_per_gpu/extended torch 向量（原始 + 每卡副本）
// 注意 d_pair_list 按调用方请求的 npairs 分配（npairs ≤ npairs_max）；d_intf
// 本身按计划上限 npairs_max 分配，已计入 output_interf_pairs_bytes。
inline std::size_t writeInterfObservedMiscBytes(int n_partials, int n_pairs,
                                                int n_amplitude)
{
    const std::size_t np =
        static_cast<std::size_t>(n_partials > 0 ? n_partials : 1);
    const std::size_t npr =
        static_cast<std::size_t>(n_pairs > 0 ? n_pairs : 1);
    const std::size_t na =
        static_cast<std::size_t>(n_amplitude > 0 ? n_amplitude : 0);
    return np * sizeof(int) + npr * sizeof(int) + sizeof(double) +
           2u * na * 16u;
}

// 高水位记账：把本次观察到的峰值写入 `peak[gpu]`（取 max；向量过短则扩展）。
// 纯 host；`peak == nullptr` 时 no-op。
inline void updateObservedPeak(std::vector<std::size_t>* peak,
                               std::size_t gpu_index, std::size_t bytes)
{
    if (peak == nullptr) return;
    if (peak->size() <= gpu_index) peak->resize(gpu_index + 1, 0);
    if ((*peak)[gpu_index] < bytes) (*peak)[gpu_index] = bytes;
}

}  // namespace ctpwa
