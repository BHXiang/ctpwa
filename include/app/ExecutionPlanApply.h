// include/app/ExecutionPlanApply.h — Fit/Resident ExecutionPlan 的 app 层消费者
// （M2 / Phase 2C、INV-05；替代 Phase 2B TEMPORARY 的 FitAllocationAdapter）
//
// 契约（ARCHITECTURE_REFACTOR_PLAN.md §5 Phase 2C / G2C、INV-05）：
//   * 本文件只**消费** `ctpwa::FitExecutionPlan`（由 buildFitExecutionPlan 在
//     ExecutionPlan.cu 唯一派生）：A 表 / phsp Gram / batch A 的实际分配字节全部
//     取自 plan.per_gpu[g] 的预算字段，不在这里另算尺寸或布局公式；
//   * `FitAllocationAdapter` / `MemoryLayout` 已在 Phase 2C 删除；gpuEventSplit、
//     phspStreamingBatchEvents、planCasKeep、buildMemoryLayout 等旧公式已迁入
//     ExecutionPlan.cu（splitEventsAcrossGpus / makeRuntimeEventLayout / 计划字段）；
//   * 实际分配与计划不一致时显式抛 std::runtime_error（不静默、不“差不多就行”）；
//   * 另提供 MemoryLedger 记录辅助与 `_fit_plan()` / `_memory_ledger()` 诊断用
//     pybind11 dict 转换（仅内部诊断；不进入内部稳定窄接口）。
//
// 本头为 header-only（不新增 TU，避免改 setup.py 构建清单）。
#pragma once

#include <AnalysisState.h>   // AmplitudeCache / GramCache
#include <ComplexType.h>     // ctComplex / float2
#include <EventData.h>       // EventData
#include <MemoryLedger.h>    // MemoryLedger / MemoryLedgerRow
#include <MultiGpuStorage.h> // MultiGpuStorage
#include <runtime/ExecutionPlan.h> // FitExecutionPlan / GpuMemoryPlan / RegionBudget

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <cstddef>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace ctpwa {

namespace execution_plan_apply_detail {

// A 表每元素字节数：由 plan.resolved.float_amps 决定（与 ExecutionPlan.cu 的
// amp_elem_bytes 口径一致：float2 档 8B，double 档 sizeof(ctComplex)）。
inline std::size_t ampElementBytes(bool float_amps)
{
    return float_amps ? sizeof(float2) : sizeof(ctComplex);
}

// 在账本中查找 (region, device) 行；不存在返回 nullptr。
inline const MemoryLedgerRow* findLedgerRow(const MemoryLedger& ledger,
                                           const std::string& region, int device)
{
    for (const MemoryLedgerRow& row : ledger.rows()) {
        if (row.device == device && row.region == region) return &row;
    }
    return nullptr;
}

inline std::size_t perGpuValue(const std::vector<std::size_t>& values, int gpu)
{
    return (gpu >= 0 && static_cast<std::size_t>(gpu) < values.size())
               ? values[static_cast<std::size_t>(gpu)]
               : 0u;
}

}  // namespace execution_plan_apply_detail

// ===========================================================================
// 计划消费：实际分配（A / Gram / batch A）
// ===========================================================================
class ExecutionPlanApply {
public:
    // 从已分配的 AmplitudeCache 读回每卡 A 表实际字节（供 MemoryLedger 对账）。
    static std::vector<std::size_t> residentAmpBytes(const AmplitudeCache& cache,
                                                     const FitExecutionPlan& plan)
    {
        std::vector<std::size_t> out;
        const std::size_t n = static_cast<std::size_t>(plan.n_gpus);
        out.reserve(n);
        for (std::size_t g = 0; g < n; ++g) {
            out.push_back(g < cache.d_all_amplitudes.size()
                              ? cache.d_all_amplitudes.at(g).bytes()
                              : 0u);
        }
        return out;
    }

    // 分配 resident A 缓存（state 拥有；runtime 只写入）：
    //   * 字节数严格取 plan.per_gpu[g].resident_a_bytes（exact region）；
    //   * 与 EventData::ampOffsets() 推导出的 resident 元素数交叉校验（plan/layout
    //     不一致立即抛错，绝不按旧公式另算）；
    //   * resident_a_bytes==0 的卡保留空槽（运行时/消费端按 nullptr 跳过）。
    static void allocateResidentAmplitudes(AmplitudeCache& cache,
                                           const EventData& events,
                                           const FitExecutionPlan& plan)
    {
        if (plan.n_gpus <= 0 ||
            static_cast<int>(plan.per_gpu.size()) != plan.n_gpus) {
            throw std::runtime_error(
                "ExecutionPlanApply::allocateResidentAmplitudes: invalid FitExecutionPlan "
                "(n_gpus=" + std::to_string(plan.n_gpus) + ", per_gpu=" +
                std::to_string(plan.per_gpu.size()) + ")");
        }
        if (events.nGpus() != plan.n_gpus) {
            throw std::runtime_error(
                "ExecutionPlanApply::allocateResidentAmplitudes: EventData nGpus (" +
                std::to_string(events.nGpus()) + ") != plan.n_gpus (" +
                std::to_string(plan.n_gpus) + ")");
        }
        const auto& layout = events.amplitudeLayout();
        if (layout.n_amplitudes != plan.n_amplitudes ||
            layout.n_polar != plan.n_polar || layout.float_amps != plan.resolved.float_amps ||
            layout.phsp_freed != plan.phsp_freed) {
            throw std::runtime_error(
                "ExecutionPlanApply::allocateResidentAmplitudes: EventData geometry "
                "does not match FitExecutionPlan (n_amplitudes/n_polar/float_amps/phsp_freed)");
        }
        const auto& offs = events.ampOffsets();
        if (offs.size() != static_cast<std::size_t>(plan.n_gpus)) {
            throw std::runtime_error(
                "ExecutionPlanApply::allocateResidentAmplitudes: EventData ampOffsets size "
                "mismatch");
        }
        const std::size_t elem_bytes =
            execution_plan_apply_detail::ampElementBytes(plan.resolved.float_amps);
        std::vector<std::size_t> target(static_cast<std::size_t>(plan.n_gpus), 0);
        for (int g = 0; g < plan.n_gpus; ++g) {
            const std::size_t elems = offs[static_cast<std::size_t>(g)].empty()
                                          ? 0u
                                          : static_cast<std::size_t>(
                                                offs[static_cast<std::size_t>(g)].back());
            const std::size_t expected =
                plan.per_gpu[static_cast<std::size_t>(g)].resident_a_bytes;
            if (elems * elem_bytes != expected) {
                throw std::runtime_error(
                    "ExecutionPlanApply::allocateResidentAmplitudes: plan/EventData resident A "
                    "mismatch on gpu " + std::to_string(g) + " (plan=" +
                    std::to_string(expected) + ", ampOffsets=" +
                    std::to_string(elems * elem_bytes) + ")");
            }
            target[static_cast<std::size_t>(g)] = expected;
        }

        cache.n_amplitudes = plan.n_amplitudes;
        cache.n_polar = plan.n_polar;
        cache.float_amps = plan.resolved.float_amps;
        cache.phsp_freed = plan.phsp_freed;
        cache.d_all_amplitudes.resize(static_cast<std::size_t>(plan.n_gpus));
        for (int g = 0; g < plan.n_gpus; ++g) {
            const std::size_t bytes = target[static_cast<std::size_t>(g)];
            if (bytes == 0) continue;  // 0 事件卡保留空槽（0 长度不占账本字节）
            auto& buf = cache.d_all_amplitudes.at(static_cast<std::size_t>(g));
            buf.allocate_bytes(g, bytes);
            if (!buf || buf.bytes() != bytes) {
                throw std::runtime_error(
                    "ExecutionPlanApply::allocateResidentAmplitudes: resident A allocation "
                    "failed gpu=" + std::to_string(g) + " planned=" +
                    std::to_string(bytes) + " actual=" +
                    std::to_string(buf.bytes()));
            }
        }
    }

    // 分配 phsp Gram 缓存（state 拥有）：
    //   * `gram` 在 plan.gram_device 上分配 plan.per_gpu[gram_device].gram_bytes；
    //   * `gram_double` 仅当计划 gram_double_bytes>0（流式 phsp 模式）时分配；
    //   * 分配后字节必须与计划严格相等（exact 对账在 ledger 中再做一次）。
    static void allocateGram(GramCache& gram, const FitExecutionPlan& plan)
    {
        if (plan.n_gpus <= 0 ||
            static_cast<int>(plan.per_gpu.size()) != plan.n_gpus) {
            throw std::runtime_error(
                "ExecutionPlanApply::allocateGram: invalid FitExecutionPlan");
        }
        const int dev = plan.gram_device;
        if (dev < 0 || dev >= plan.n_gpus) {
            throw std::runtime_error(
                "ExecutionPlanApply::allocateGram: gram_device out of range (" +
                std::to_string(dev) + ", n_gpus=" + std::to_string(plan.n_gpus) + ")");
        }
        const auto& gpu = plan.per_gpu[static_cast<std::size_t>(dev)];
        if (gpu.gram_bytes > 0) {
            gram.d_phsp_matrix.allocate_bytes(dev, gpu.gram_bytes);
            if (!gram.d_phsp_matrix || gram.d_phsp_matrix.bytes() != gpu.gram_bytes) {
                throw std::runtime_error(
                    "ExecutionPlanApply::allocateGram: phsp Gram allocation failed planned=" +
                    std::to_string(gpu.gram_bytes) + " actual=" +
                    std::to_string(gram.d_phsp_matrix.bytes()));
            }
        }
        if (gpu.gram_double_bytes > 0) {
            gram.d_phsp_matrix_double.allocate_bytes(dev, gpu.gram_double_bytes);
            if (!gram.d_phsp_matrix_double ||
                gram.d_phsp_matrix_double.bytes() != gpu.gram_double_bytes) {
                throw std::runtime_error(
                    "ExecutionPlanApply::allocateGram: double phsp Gram allocation failed "
                    "planned=" + std::to_string(gpu.gram_double_bytes) + " actual=" +
                    std::to_string(gram.d_phsp_matrix_double.bytes()));
            }
        }
        if ((plan.phsp_freed && gpu.gram_double_bytes == 0) ||
            (!plan.phsp_freed && gpu.gram_double_bytes != 0)) {
            throw std::runtime_error(
                "ExecutionPlanApply::allocateGram: gram_double_bytes inconsistent with "
                "phsp_freed");
        }
    }

    // 分配一批任意 batch 的 A 表（BatchIntegrals / 流式 phsp Gram / ResultBuilder /
    // writeInterfResult 共用）：
    //   * local_amp_offsets[g] 为本批元素数偏移（调用方只给出 active GPU 的行）；
    //   * 字节数 = offsets.back() * elem_bytes，必须 ≤ plan.per_gpu[g].batch_a_bytes；
    //   * 返回的 MultiGpuStorage 拥有这批缓冲，调用方 `.clear()` 释放。
    static MultiGpuStorage<ctComplex> allocateBatchAmplitudes(
        const FitExecutionPlan& plan,
        const std::vector<std::vector<int>>& local_amp_offsets,
        bool float_amps)
    {
        if (plan.n_gpus <= 0 ||
            static_cast<int>(plan.per_gpu.size()) != plan.n_gpus) {
            throw std::runtime_error(
                "ExecutionPlanApply::allocateBatchAmplitudes: FitExecutionPlan not built");
        }
        if (float_amps != plan.resolved.float_amps) {
            throw std::runtime_error(
                "ExecutionPlanApply::allocateBatchAmplitudes: float_amps (" +
                std::string(float_amps ? "true" : "false") +
                ") != plan.resolved.float_amps (" +
                std::string(plan.resolved.float_amps ? "true" : "false") + ")");
        }
        const std::size_t elem_bytes =
            execution_plan_apply_detail::ampElementBytes(float_amps);
        MultiGpuStorage<ctComplex> out;
        out.resize(local_amp_offsets.size());
        for (std::size_t g = 0; g < local_amp_offsets.size(); ++g) {
            if (g >= static_cast<std::size_t>(plan.n_gpus)) {
                throw std::runtime_error(
                    "ExecutionPlanApply::allocateBatchAmplitudes: gpu " + std::to_string(g) +
                    " out of plan range (n_gpus=" + std::to_string(plan.n_gpus) + ")");
            }
            const std::size_t elems = local_amp_offsets[g].empty()
                                          ? 0u
                                          : static_cast<std::size_t>(
                                                local_amp_offsets[g].back());
            const std::size_t bytes = elems * elem_bytes;
            const std::size_t budget =
                plan.per_gpu[g].batch_a_bytes;
            if (bytes > budget) {
                throw std::runtime_error(
                    "ExecutionPlanApply::allocateBatchAmplitudes: batch A on gpu " +
                    std::to_string(g) + " exceeds plan budget (planned=" +
                    std::to_string(budget) + ", required=" + std::to_string(bytes) +
                    ")");
            }
            if (bytes == 0) continue;
            out.at(g).allocate_bytes(static_cast<int>(g), bytes);
            if (!out[g] || out.at(g).bytes() != bytes) {
                throw std::runtime_error(
                    "ExecutionPlanApply::allocateBatchAmplitudes: batch A allocation failed "
                    "gpu=" + std::to_string(g) + " bytes=" + std::to_string(bytes));
            }
        }
        return out;
    }
};

// ===========================================================================
// MemoryLedger 记录辅助（只记录计划中声明过的 region/device）
// ===========================================================================
inline bool ledgerHasRegion(const MemoryLedger& ledger, const std::string& region,
                            int device)
{
    return execution_plan_apply_detail::findLedgerRow(ledger, region, device) != nullptr;
}

inline void ledgerRecordIfPresent(MemoryLedger& ledger, const std::string& region,
                                  int device, std::size_t actual)
{
    if (ledgerHasRegion(ledger, region, device))
        ledger.record(region, device, actual);
}

// 按 GPU 记录（actuals 可短于 n_gpus；缺失下标按 0 记）；只记录计划中存在的行。
inline void ledgerRecordPerGpu(MemoryLedger& ledger, const std::string& region,
                               const std::vector<std::size_t>& actuals, int n_gpus)
{
    for (int g = 0; g < n_gpus; ++g) {
        if (!ledgerHasRegion(ledger, region, g)) continue;
        ledger.record(region, g,
                      execution_plan_apply_detail::perGpuValue(actuals, g));
    }
}

// ===========================================================================
// 内部诊断绑定辅助：FitExecutionPlan / MemoryLedger → pybind11::dict
// ===========================================================================
// 供 main.cu 的 `_fit_plan()` / `_memory_ledger()`（内部诊断，不稳定接口）使用；
// 字段口径与 ExecutionPlan.h / MemoryLedger.h 一致。
inline pybind11::dict fitPlanDict(const FitExecutionPlan& plan)
{
    pybind11::dict d;
    d["mode"] = std::string(runtimeModeName(plan.spec.mode));
    d["streaming"] = plan.spec.streaming;
    // 逐项赋值而非 kwargs 构造：避免 nvcc + pybind11 模板重载歧义。
    pybind11::dict resolved;
    resolved["isCuda"] = plan.resolved.is_cuda;
    resolved["backend"] = std::string(plan.resolved.is_cuda ? "cuda" : "cpu");
    resolved["device"] = plan.resolved.device;
    resolved["nGpus"] = plan.resolved.n_gpus;
    resolved["floatAmps"] = plan.resolved.float_amps;
    resolved["dFFloat"] = plan.resolved.d_f_float;
    resolved["precision"] = plan.resolved.precision;
    d["resolved"] = resolved;
    d["nGpus"] = plan.n_gpus;
    d["nAmplitudes"] = plan.n_amplitudes;
    d["nPolar"] = plan.n_polar;
    d["nTheta"] = plan.n_theta;
    d["nParticles"] = plan.n_particles;
    d["nConfigParticles"] = plan.n_config_particles;
    d["nPartials"] = plan.n_partials;
    d["nSlFullRows"] = plan.n_sl_full_rows;
    d["nSlPeak"] = plan.n_sl_peak;
    d["phspFreed"] = plan.phsp_freed;
    d["earlySlRelease"] = plan.early_sl_release;
    d["primaryDevice"] = plan.primary_device;
    d["gramDevice"] = plan.gram_device;
    d["batchScanEvents"] = plan.batch_scan_events;
    d["phspGramBatchEvents"] = plan.phsp_gram_batch_events;
    d["phspStreamBatchEvents"] = plan.phsp_stream_batch_events;
    d["writeResultBatchEvents"] = plan.write_result_batch_events;
    // Phase 2C v2.2：batch API 事件分块上限（fit runtime 懒建上下文；固定 device0）。
    d["batchApiMaxEvents"] = plan.batch_api_max_events;
    // Phase 2C 复审加固：冻结的执行策略与 Hessian chunk 镜像（env 构造期一次冻结；
    // 构造后修改 CTPWA_UH_CHUNK/CTPWA_HESS_CHUNK 等不得改变此处）。
    d["hessianSegmentChunkEvents"] = plan.hessian_segment_chunk_events;
    d["hessianUnifiedChunkEvents"] = plan.hessian_unified_chunk_events;
    d["hessianUhSumNt"] = plan.hessian_uh_sum_nt;
    d["hessianUhSumNtPol"] = plan.hessian_uh_sum_nt_pol;
    d["hessianUhSumNslNprNsigma"] = plan.hessian_uh_sum_nsl_npr_nsigma;
    d["hessianUhSumNres"] = plan.hessian_uh_sum_nres;
    {
        pybind11::dict policy;
        policy["jit"] = plan.policy.jit;
        policy["prop6"] = plan.policy.prop6;
        policy["kin"] = plan.policy.kin;
        policy["staticFactors"] = plan.policy.static_factors;
        policy["keepSlamp"] = plan.policy.keep_slamp;
        policy["ad"] = plan.policy.ad;
        policy["lift"] = plan.policy.lift;
        policy["liftGrad"] = plan.policy.lift_grad;
        policy["bwrSpec"] = plan.policy.bwr_spec;
        policy["hessFast"] = plan.policy.hess_fast;
        policy["slBatchBytes"] = plan.policy.sl_batch_bytes;
        policy["hessianSegmentChunkEvents"] =
            plan.policy.hessian_segment_chunk_events;
        policy["hessianUnifiedChunkEvents"] =
            plan.policy.hessian_unified_chunk_events;
        d["policy"] = policy;
    }
    d["totalBytes"] = plan.total_bytes();
    d["floatAmps"] = plan.resolved.float_amps;
    d["dFFloat"] = plan.resolved.d_f_float;
    d["precision"] = plan.resolved.precision;

    pybind11::dict layout;
    // 字段名与 RuntimeEventLayout 的 C++ 字段保持一致（events_offsets/amp_offsets），
    // 避免内部诊断视图与计划结构出现两套命名。
    layout["events"] = plan.event_layout.events;
    layout["events_offsets"] = plan.event_layout.events_offsets;
    layout["amp_offsets"] = plan.event_layout.amp_offsets;
    layout["nGpus"] = plan.event_layout.n_gpus;
    d["eventLayout"] = layout;

    pybind11::list per_gpu;
    for (const GpuMemoryPlan& gpu : plan.per_gpu) {
        pybind11::dict item;
        item["device"] = gpu.device;
        item["nPhsp"] = gpu.n_phsp;
        item["nData"] = gpu.n_data;
        item["nBkg"] = gpu.n_bkg;
        item["nResident"] = gpu.n_resident;
        item["totalBytes"] = gpu.total_bytes();
        item["precheckPeakBytes"] = gpu.precheck_peak_bytes();
        item["precheckInterfPeakBytes"] = gpu.precheck_peak_bytes(true);
        item["residentABytes"] = gpu.resident_a_bytes;
        item["slTablePeakBytes"] = gpu.sl_table_peak_bytes;
        item["slTableAuxBytes"] = gpu.sl_table_aux_bytes;
        item["slScratchPeakBytes"] = gpu.sl_scratch_peak_bytes;
        item["runtimeCacheBytes"] = gpu.runtime_cache_bytes;
        item["nllWorkspaceBytes"] = gpu.nll_workspace_bytes;
        item["hessianWorkspaceBytes"] = gpu.hessian_workspace_bytes;
        item["hessianSegmentChunkEvents"] = gpu.hessian_segment_chunk_events;
        item["hessianUnifiedChunkEvents"] = gpu.hessian_unified_chunk_events;
        item["hessianSegmentTransientBytes"] = gpu.hessian_segment_transient_bytes;
        item["hessianUnifiedTransientBytes"] = gpu.hessian_unified_transient_bytes;
        item["hessianTransientBytes"] = gpu.hessian_transient_bytes;
        item["outputWorkspaceBytes"] = gpu.output_workspace_bytes;
        item["outputParticles"] = gpu.output_particles;
        item["outputResultFinalBytes"] = gpu.output_result_final_bytes;
        item["outputResultPartialBytes"] = gpu.output_result_partial_bytes;
        item["outputMomentaBytes"] = gpu.output_momenta_bytes;
        item["outputInterfTotalBytes"] = gpu.output_interf_total_bytes;
        item["outputInterfPartialBytes"] = gpu.output_interf_partial_bytes;
        item["outputInterfPairsBytes"] = gpu.output_interf_pairs_bytes;
        item["outputInterfUpcastBytes"] = gpu.output_interf_upcast_bytes;
        item["outputMiscBytes"] = gpu.output_misc_bytes;
        item["outputFullBytes"] = gpu.output_full_bytes;
        item["batchABytes"] = gpu.batch_a_bytes;
        item["scanWorkspaceBytes"] = gpu.scan_workspace_bytes;
        item["scanRuntimeCacheBytes"] = gpu.scan_runtime_cache_bytes;
        item["scanAmpcalcCacheBytes"] = gpu.scan_ampcalc_cache_bytes;
        item["scanSlPeakBytes"] = gpu.scan_sl_peak_bytes;
        item["scanSlAuxBytes"] = gpu.scan_sl_aux_bytes;
        item["scanSlScratchBytes"] = gpu.scan_sl_scratch_bytes;
        item["scanReduceScratchBytes"] = gpu.scan_reduce_scratch_bytes;
        item["batchApiMaxEvents"] = gpu.batch_api_max_events;
        item["batchApiAmpcalcCacheBytes"] = gpu.batch_api_ampcalc_cache_bytes;
        item["batchApiSlPeakBytes"] = gpu.batch_api_sl_peak_bytes;
        item["batchApiSlAuxBytes"] = gpu.batch_api_sl_aux_bytes;
        item["batchApiSlScratchBytes"] = gpu.batch_api_sl_scratch_bytes;
        item["batchApiABytes"] = gpu.batch_api_a_bytes;
        item["batchApiWorkspaceBytes"] = gpu.batch_api_workspace_bytes;
        item["batchApiOutputBytes"] = gpu.batch_api_output_bytes;
        item["batchApiCacheBytes"] = gpu.batch_api_cache_bytes;
        item["gramBytes"] = gpu.gram_bytes;
        item["gramDoubleBytes"] = gpu.gram_double_bytes;
        item["gramResidentWorkspaceBytes"] = gpu.gram_resident_workspace_bytes;
        item["gramStreamWorkspaceBytes"] = gpu.gram_stream_workspace_bytes;
        item["gramWorkspaceBytes"] = gpu.gram_workspace_bytes;
        item["inputWeightsBytes"] = gpu.input_weights_bytes;
        item["thetaBytes"] = gpu.theta_bytes;
        pybind11::list regions;
        for (const RegionBudget& r : gpu.regions) {
            pybind11::dict item_r;
            item_r["name"] = r.name;
            item_r["bytes"] = r.bytes;
            item_r["exact"] = r.exact;
            regions.append(item_r);
        }
        item["regions"] = regions;
        per_gpu.append(item);
    }
    d["perGpu"] = per_gpu;
    return d;
}

inline pybind11::dict memoryLedgerDict(const MemoryLedger& ledger)
{
    // 诊断读取即对账：exact 未记录/不等或 budget 超限都显式抛 std::runtime_error，
    // 不静默返回一个“看起来正常”的账本。
    ledger.verify();
    pybind11::dict d;
    pybind11::list rows;
    for (const MemoryLedgerRow& row : ledger.rows()) {
        pybind11::dict item;
        item["device"] = row.device;
        item["region"] = row.region;
        item["planned"] = row.planned;
        item["actual"] = row.actual;
        item["exact"] = row.exact;
        item["recorded"] = row.recorded;
        rows.append(item);
    }
    d["rows"] = rows;
    d["plannedTotal"] = ledger.plannedTotal();
    d["actualTotal"] = ledger.actualTotal();
    d["allRecorded"] = ledger.allRecorded();
    d["verified"] = true;
    return d;
}

}  // namespace ctpwa
