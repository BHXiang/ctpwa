// include/app/FitAllocationAdapter.h — Fit/Resident 分配适配器（PHASE 2B TEMPORARY）
//
// ⚠ PHASE 2B TEMPORARY（P2B.7；ARCHITECTURE_REFACTOR_PLAN.md §5 Phase 2B / §3.3.4）
// -----------------------------------------------------------------------------
// Phase 2C 的 Fit/Resident ExecutionPlan / RuntimeSpec 尚未接管实际分配前，本文件
// 是 analysis 侧**唯一**的 Fit/Resident 分配入口：
//   * resident A 表、phsp Gram、batch A 表、事件分卡、流式 phsp 批窗口与
//     MemoryLayout 预检布局都从这里取尺寸/分配；
//   * **不得新增尺寸公式 / 隐藏布局**：本文件只把原先散在
//     Initialize.cu / Analysis.h / ResultBuilder.cu 里的既有公式集中复用；
//   * 不修复/不掩盖 B3（DeviceManager 查询失败回退 total_memory）；
//   * 删除条件：Phase 2C P2C.2/P2C.4 由 ExecutionPlan 接管 Fit/Resident 分配与完整
//     内存账本后整体删除；新代码不得再 include 本头（G2C 静态检查）。
//
// 该头为 header-only（不新增 TU，避免 Phase 2B 改动 setup.py 构建清单）。
#pragma once

#include <AnalysisState.h>   // AmplitudeCache / GramCache
#include <Config.cuh>        // Particle / ResonanceConfig / ConfigParser
#include <ComplexType.h>     // ctComplex / float2
#include <EventCounts.h>     // residentEventsPerGpu
#include <EventData.h>       // EventData / AmplitudeLayout
#include <Info.cuh>          // ChainInfo
#include <MemoryLayout.h>    // ctpwa::MemoryLayout
#include <MultiGpuStorage.h> // MultiGpuStorage

#include <algorithm>
#include <cstddef>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace ctpwa {

// PHASE 2B TEMPORARY：集中 Fit/Resident 分配入口。全部方法为静态、无状态。
class FitAllocationAdapter {
public:
    // A 表每元素字节数（既有口径：float2 档 8B，double 档 sizeof(ctComplex)）。
    static std::size_t amplitudeElementBytes(bool float_amps)
    {
        return float_amps ? sizeof(float2) : sizeof(ctComplex);
    }

    // 既有口径：每卡事件划分（前 remainder 张卡各多 1 个），与旧
    // analysis::initializeMultiGPUs 逐行一致。
    static std::vector<std::vector<int>> gpuEventSplit(
        const std::vector<int>& init_events, int n_gpus)
    {
        std::vector<std::vector<int>> events;
        if (n_gpus <= 0) return events;
        events.assign(static_cast<std::size_t>(n_gpus),
                      std::vector<int>(init_events.size(), 0));
        for (std::size_t j = 0; j < init_events.size(); ++j) {
            const int val = init_events[j];
            const int base = val / n_gpus;
            const int remainder = val % n_gpus;
            for (int g = 0; g < n_gpus; ++g)
                events[static_cast<std::size_t>(g)][j] =
                    base + (g < remainder ? 1 : 0);
        }
        return events;
    }

    // resident A 表元素数（= EventData 已算好的 amp_offsets[g].back()）。
    // 不重新推导布局：EventData::ampOffsets() 是 resident 偏移的唯一来源。
    static std::vector<std::size_t> residentAmpElements(const EventData& events)
    {
        std::vector<std::size_t> out;
        const auto& offs = events.ampOffsets();
        out.reserve(offs.size());
        for (const auto& row : offs)
            out.push_back(row.empty() ? 0 : static_cast<std::size_t>(row.back()));
        return out;
    }

    // 分配 resident A 缓存（state 拥有；runtime 只写入）。按 EventData resident
    // 偏移与 A 元素字节数分配；事件数为 0 的卡也保留 0 长度非空表（DevBuffer 约定）。
    static void allocateResidentAmplitudes(AmplitudeCache& cache,
                                           const EventData& events,
                                           bool float_amps)
    {
        const auto& layout = events.amplitudeLayout();
        const std::vector<std::size_t> elems = residentAmpElements(events);
        cache.n_amplitudes = layout.n_amplitudes;
        cache.n_polar = layout.n_polar;
        cache.float_amps = float_amps;
        cache.phsp_freed = layout.phsp_freed;
        cache.d_all_amplitudes.resize(elems.size());
        const std::size_t elem_bytes = amplitudeElementBytes(float_amps);
        for (std::size_t g = 0; g < elems.size(); ++g) {
            // 与旧 calculateAmplitudes 的分配口径一致：仅 amp_offsets.back()>0 才
            // 分配；0 事件的卡保留空槽（运行时/消费端按 nullptr 跳过）。
            if (elems[g] > 0) {
                cache.d_all_amplitudes.at(g).allocate_bytes(
                    static_cast<int>(g), elems[g] * elem_bytes);
                if (!cache.d_all_amplitudes[g])
                    throw std::runtime_error(
                        "FitAllocationAdapter: resident A allocation failed gpu=" +
                        std::to_string(g) + " bytes=" +
                        std::to_string(elems[g] * elem_bytes));
            }
        }
    }

    // 分配 phsp Gram 缓存（state 拥有）：B̄ = n_amplitudes × n_amplitudes，
    // ctComplex 版恒分配；流式 phsp 模式额外分配 double 版（既有公式）。
    static void allocateGram(GramCache& gram, int primary_dev, int n_amplitudes,
                             bool phsp_freed)
    {
        gram.d_phsp_matrix.allocate_bytes(
            primary_dev,
            static_cast<std::size_t>(n_amplitudes) *
                static_cast<std::size_t>(n_amplitudes) * sizeof(ctComplex));
        if (!gram.d_phsp_matrix)
            throw std::runtime_error("FitAllocationAdapter: phsp Gram allocation failed");
        if (phsp_freed) {
            gram.d_phsp_matrix_double.allocate_bytes(
                primary_dev,
                static_cast<std::size_t>(n_amplitudes) *
                    static_cast<std::size_t>(n_amplitudes) *
                    sizeof(cuDoubleComplex));
            if (!gram.d_phsp_matrix_double)
                throw std::runtime_error(
                    "FitAllocationAdapter: double phsp Gram allocation failed");
        }
    }

    // 分配一批任意 batch 的 A 表（BatchIntegrals / ResultBuilder 流式 /
    // writeInterfResult / Gram 流式构造共用）。amp_offsets[g] 为元素数偏移；
    // 返回的 MultiGpuStorage 拥有这批缓冲，调用方 `.clear()` 释放（与旧
    // calculateAmplitudes 返回值的所有权语义一致）。
    static MultiGpuStorage<ctComplex> allocateBatchAmplitudes(
        const std::vector<std::vector<int>>& amp_offsets, bool float_amps)
    {
        MultiGpuStorage<ctComplex> out;
        out.resize(amp_offsets.size());
        const std::size_t elem_bytes = amplitudeElementBytes(float_amps);
        for (std::size_t g = 0; g < amp_offsets.size(); ++g) {
            const std::size_t elems = amp_offsets[g].empty()
                                          ? 0
                                          : static_cast<std::size_t>(amp_offsets[g].back());
            if (elems > 0) {
                out.at(g).allocate_bytes(static_cast<int>(g), elems * elem_bytes);
                if (!out[g])
                    throw std::runtime_error(
                        "FitAllocationAdapter: batch A allocation failed gpu=" +
                        std::to_string(g) + " bytes=" +
                        std::to_string(elems * elem_bytes));
            }
        }
        return out;
    }

    // 流式 phsp Gram 的批窗口（既有公式，Initialize.cu 原样迁移）：
    //   PHSP_BATCH = 100000；per_ev_bytes = nPolar × nAmp × 8：
    //   cap = 200 MB / per_ev（下限 2000），取 min(PHSP_BATCH, cap)。
    // 注：ResultBuilder.cu 内仍有同公式的本地计算（不在 2B 写域）；2C 统一删除。
    static int phspStreamingBatchEvents(int n_polar, int n_amplitudes)
    {
        const int kPhspBatch = 100000;
        long long per_ev_bytes =
            static_cast<long long>(n_polar) * n_amplitudes * 8;
        int batch_cap = kPhspBatch;
        if (per_ev_bytes > 0) {
            long long cap = 200LL * 1024 * 1024 / per_ev_bytes;
            if (cap < 2000) cap = 2000;
            if (cap < batch_cap) batch_cap = static_cast<int>(cap);
        }
        return batch_cap;
    }

    // 构造期显存预检布局（既有公式，Initialize.cu 原样迁移；不新增估算项）。
    // 读取 config 的 Resonances.free 判定静态/自由 JP 保留量（原逻辑）。
    static MemoryLayout buildMemoryLayout(
        const AmplitudeLayout& geometry,
        const std::vector<ChainInfo>& chains_info,
        const std::map<std::string, ResonanceConfig>& config_res,
        const std::vector<std::vector<int>>& events,
        bool phsp_streamed,
        bool early_sl_release,
        std::size_t amplitude_element_bytes,
        std::size_t complex_element_bytes,
        int n_particles)
    {
        MemoryLayout layout{};
        layout.n_amplitudes = geometry.n_amplitudes;
        layout.n_polar = geometry.n_polar;
        layout.n_particles = n_particles;
        layout.amplitude_element_bytes = amplitude_element_bytes;
        layout.complex_element_bytes = complex_element_bytes;
        layout.resident_events = residentEventsPerGpu(events, phsp_streamed);
        layout.has_double_phsp_matrix = phsp_streamed;

        int n_slcombs_total = 0;
        int n_slcombs_retained = 0;
        for (const auto& chain_info : chains_info) {
            if (chain_info.slcombs_per_jp.size() != chain_info.intermediate_combs.size())
                throw std::runtime_error(
                    "ChainInfo " + chain_info.name +
                    " 的 SL 计数与 JP 组合数不一致");
            const auto& nsigma = chain_info.nsigma_per_jp;
            if (nsigma.size() != chain_info.slcombs_per_jp.size())
                throw std::runtime_error(
                    "ChainInfo " + chain_info.name +
                    " 的 nSigma 计数与 JP 组合数不一致");
            for (std::size_t ci = 0; ci < chain_info.intermediate_combs.size(); ++ci) {
                const int nsl = chain_info.slcombs_per_jp[ci];
                const int nsig = nsigma[ci];
                const int n_sl_rows = nsl * nsig;
                layout.slcombs_per_jp.push_back(nsl);
                layout.nsigma_per_jp.push_back(nsig);
                if (!early_sl_release) {
                    n_slcombs_total += n_sl_rows;
                    continue;
                }
                // 同一 cas 下只要有一个共振态组合含自由参数，整张 SL 表都要保留。
                // fix_var 可能进一步把它固定，因此这里的保留估计只会偏保守。
                bool keep_cas = false;
                for (const auto& particle : chain_info.intermediate_combs[ci]) {
                    const auto key = std::make_pair(
                        particle.name,
                        std::vector<int>{particle.spin, particle.parity});
                    const auto ri = chain_info.intermediate_resonance_map.find(key);
                    if (ri == chain_info.intermediate_resonance_map.end()) continue;
                    for (const auto& res : ri->second) {
                        const auto cfg = config_res.find(res.getName());
                        if (cfg != config_res.end() && !cfg->second.free.empty())
                            keep_cas = true;
                    }
                }
                n_slcombs_total = std::max(n_slcombs_total,
                                           n_slcombs_retained + n_sl_rows);
                if (keep_cas) n_slcombs_retained += n_sl_rows;
            }
        }
        layout.sl_peak_count = n_slcombs_total;
        return layout;
    }
};

}  // namespace ctpwa
