// include/app/FitAllocationAdapter.h — Fit/Resident 分配适配器（PHASE 2B TEMPORARY）
//
// ⚠ PHASE 2B TEMPORARY（P2B.7；ARCHITECTURE_REFACTOR_PLAN.md §5 Phase 2B / §3.3.4）
// -----------------------------------------------------------------------------
// Phase 2C 的 Fit/Resident ExecutionPlan / RuntimeSpec 尚未接管实际分配前，本文件
// 是 analysis 侧**唯一**的 Fit/Resident 分配入口：
//   * resident A 表、phsp Gram、batch A 表、事件分卡、流式 phsp 批窗口与
//     MemoryLayout 预检布局都从这里取尺寸/分配；预检的静态 SL 保留量由
//     ParameterPlan（plan.blocks/theta）推导，不再读原始 config 的 Resonances.free；
//   * **不得新增尺寸公式 / 隐藏布局**：本文件只把原先散在
//     Initialize.cu / Analysis.h / ResultBuilder.cu 里的既有公式集中复用；
//   * 不修复/不掩盖 B3（DeviceManager 查询失败回退 total_memory）；
//   * 删除条件：Phase 2C P2C.2/P2C.4 由 ExecutionPlan 接管 Fit/Resident 分配与完整
//     内存账本后整体删除；新代码不得再 include 本头（G2C 静态检查）。
//
// 该头为 header-only（不新增 TU，避免 Phase 2B 改动 setup.py 构建清单）。
#pragma once

#include <AnalysisState.h>   // AmplitudeCache / GramCache
#include <ComplexType.h>     // ctComplex / float2
#include <EventCounts.h>     // residentEventsPerGpu
#include <EventData.h>       // EventData / AmplitudeLayout
#include <Info.cuh>          // ChainInfo
#include <MemoryLayout.h>    // ctpwa::MemoryLayout
#include <MultiGpuStorage.h> // MultiGpuStorage
#include <ParameterPlan.cuh> // ParameterPlan / BlockBinding / ThetaBindings

#include <algorithm>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <utility>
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

    // early static SL release 时，由 ParameterPlan 推导每个 chain×JP 是否保留
    // 静态 SL 表（返回顺序 = chains_info 的 chain 顺序 × 每链 intermediate_combs
    // 的 JP 顺序，与 buildMemoryLayout 的遍历顺序一致）。
    //
    // 映射依据：ParameterPlan::blocks 按 chain→JP→共振组合顺序排列，BlockBinding
    // 给出 chain_index / block_index_in_chain / site / n_slcombs。这里用 chains_info
    // 的每 JP 共振组合数（Π |intermediate_resonance_map[(name,{J,P})]|）切分
    // plan.blocks，并逐块校验 chain/chain 内序号/site/n_slcombs；任何不一致显式
    // 抛 std::runtime_error（绝不在映射失败时静默低估保留量）。
    //
    // keep 规则（保守 superset，绝不低估）：
    //   * block 内任一 ResonanceBinding.free_params 非空——free / fix_var / free_var
    //     已在 plan 中结算：fix_var 把某共振态全部自由参数固定后 free_params 为空，
    //     该 block 可释放（比旧“config 声明 free 即保留”更准确）；
    //   * block 出现在 theta.slots（owner 槽所在块）；
    //   * block 是 var_equal ghost 的 member（owner 块已由 slots 覆盖）；
    //   * block 出现在 conjugate_broadcasts 的 member/owner（同名共享；trans 折叠
    //     的 skip_slot 伙伴块也记录在这里，运行期 reComputeAmps 需要伙伴块 SL 表）。
    static std::vector<bool> planCasKeep(
        const std::vector<ChainInfo>& chains_info,
        const ctpwa::ParameterPlan& plan)
    {
        // ---- 1) chains_info：每 chain×JP 的共振组合数（= 该 JP 的 block 数）----
        std::vector<std::vector<int>> jp_block_counts(chains_info.size());
        std::size_t expected_blocks = 0;
        for (std::size_t ci = 0; ci < chains_info.size(); ++ci) {
            const ChainInfo& chain_info = chains_info[ci];
            if (chain_info.intermediate_combs.size() !=
                chain_info.slcombs_per_jp.size()) {
                throw std::runtime_error(
                    "ChainInfo " + chain_info.name +
                    " 的 SL 计数与 JP 组合数不一致");
            }
            jp_block_counts[ci].reserve(chain_info.intermediate_combs.size());
            for (std::size_t jp = 0; jp < chain_info.intermediate_combs.size(); ++jp) {
                int n_combos = 1;
                for (const auto& particle : chain_info.intermediate_combs[jp]) {
                    const auto key = std::make_pair(
                        particle.name,
                        std::vector<int>{particle.spin, particle.parity});
                    const auto it =
                        chain_info.intermediate_resonance_map.find(key);
                    const int n_res =
                        (it == chain_info.intermediate_resonance_map.end())
                            ? 0
                            : static_cast<int>(it->second.size());
                    if (n_res == 0) {
                        n_combos = 0;
                        break;
                    }
                    n_combos *= n_res;
                }
                jp_block_counts[ci].push_back(n_combos);
                expected_blocks += static_cast<std::size_t>(n_combos);
            }
        }
        if (expected_blocks != plan.blocks.size()) {
            throw std::runtime_error(
                "FitAllocationAdapter::planCasKeep: ParameterPlan.blocks (" +
                std::to_string(plan.blocks.size()) +
                ") 与 chain×JP 共振组合数不一致（chains_info 期望 " +
                std::to_string(expected_blocks) + " 个 block）");
        }

        // ---- 2) block 级保留标志（计划数据 + 保守 superset）----
        std::vector<bool> block_keep(plan.blocks.size(), false);
        for (std::size_t bi = 0; bi < plan.blocks.size(); ++bi) {
            for (const auto& rb : plan.blocks[bi].resonances) {
                if (!rb.free_params.empty()) {
                    block_keep[bi] = true;
                    break;
                }
            }
        }
        const int n_blocks = static_cast<int>(plan.blocks.size());
        auto mark = [&block_keep, n_blocks](int bi) {
            if (bi >= 0 && bi < n_blocks)
                block_keep[static_cast<std::size_t>(bi)] = true;
        };
        for (const auto& slot : plan.theta.slots) mark(slot.block_index);
        for (const auto& ghost : plan.theta.var_equal_ghosts) {
            mark(ghost.member_block);
        }
        for (const auto& bc : plan.theta.conjugate_broadcasts) {
            mark(bc.member_block);
            mark(bc.owner_block);
        }

        // ---- 3) 逐 chain×JP 对齐并归并 keep ----
        std::vector<bool> cas_keep;
        std::size_t cursor = 0;
        int global_site = 0;
        for (std::size_t ci = 0; ci < chains_info.size(); ++ci) {
            const ChainInfo& chain_info = chains_info[ci];
            int chain_block_idx = 0;
            for (std::size_t jp = 0; jp < jp_block_counts[ci].size(); ++jp) {
                const int n_slcombs = chain_info.slcombs_per_jp[jp];
                bool keep = false;
                for (int k = 0; k < jp_block_counts[ci][jp]; ++k, ++cursor) {
                    const BlockBinding& block = plan.blocks[cursor];
                    if (block.chain_index != static_cast<int>(ci) ||
                        block.block_index_in_chain != chain_block_idx ||
                        block.site != global_site ||
                        block.n_slcombs != n_slcombs ||
                        block.chain_name != chain_info.name) {
                        throw std::runtime_error(
                            "FitAllocationAdapter::planCasKeep: ParameterPlan block[" +
                            std::to_string(cursor) +
                            "] 与 chain×JP 映射不一致（chain=" + chain_info.name +
                            ", jp=" + std::to_string(jp) +
                            ", expected block_index_in_chain=" +
                            std::to_string(chain_block_idx) + ", site=" +
                            std::to_string(global_site) + "）");
                    }
                    keep = keep || block_keep[cursor];
                    global_site += n_slcombs;
                    ++chain_block_idx;
                }
                cas_keep.push_back(keep);
            }
        }
        return cas_keep;
    }

    // 构造期显存预检布局（既有公式，Initialize.cu 原样迁移；不新增估算项）。
    // early_sl_release=true 时的静态 SL 保留量由 ParameterPlan 推导
    // （planCasKeep：与 fit runtime 的 ParameterPlan 同源）；MemoryLayout 尺寸公式
    // 保持不变。early_sl_release=false（存在 trans/var_equal 约束或
    // CTPWA_KEEP_SLAMP）时仍按全表累计。
    static MemoryLayout buildMemoryLayout(
        const AmplitudeLayout& geometry,
        const std::vector<ChainInfo>& chains_info,
        const ctpwa::ParameterPlan& plan,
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

        // 先由 plan 派生每 chain×JP keep（仅 early 释放模式需要）。
        std::vector<bool> cas_keep;
        if (early_sl_release) cas_keep = planCasKeep(chains_info, plan);
        std::size_t cas_idx = 0;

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
                // 同一 chain×JP 下只要有一个 block 需要保留（free 参数/theta 槽/
                // var_equal ghost/conjugate 广播），整张 SL 表都要保留。
                if (cas_idx >= cas_keep.size())
                    throw std::runtime_error(
                        "FitAllocationAdapter::buildMemoryLayout: chain×JP keep 计数不足");
                const bool keep_cas = cas_keep[cas_idx++];
                n_slcombs_total = std::max(n_slcombs_total,
                                           n_slcombs_retained + n_sl_rows);
                if (keep_cas) n_slcombs_retained += n_sl_rows;
            }
        }
        if (early_sl_release && cas_idx != cas_keep.size())
            throw std::runtime_error(
                "FitAllocationAdapter::buildMemoryLayout: chain×JP keep 计数与遍历不一致");
        layout.sl_peak_count = n_slcombs_total;
        return layout;
    }
};

}  // namespace ctpwa
