// include/app/ResultBuilder.h — 结果构建（逐事件强度/分波、归一化、观测直方图）
//
// 从 writeResult 的 600 行编排中抽出：输入是 analysis 的上下文和两个回调
// （分块缓冲、流式 phsp 的振幅重建），输出是 FitResult。ROOT 文件写出仍在
// writeResult / RootResultWriter，结果构建不直接碰 ROOT 文件。
//
// Phase 2C：分块大小不再由本层按空闲显存/env 另算——调用方把 FitExecutionPlan
// 的 write_result_batch_events / phsp_stream_batch_events 注入 ops（分块唯一
// 来源）；ResultBuilder 只消费。
// Phase 2C 复审加固：全量设备缓冲（最终结果 / partial / 四动量）的计划字节也从
// ops.write_memory_plan 注入（AnalysisWrite 从 FitExecutionPlan::per_gpu 填充），
// ResultBuilder 不另算尺寸公式；实测 output_full 峰值写回 ops.output_full_peak_bytes。
#pragma once

#include <AnalysisContext.h>
#include <FitResult.h>
#include <MultiGpuStorage.h>
#include <OutputWorkspace.h>
#include <WriteMemoryPlan.h>

#include <torch/extension.h>

#include <functional>
#include <map>
#include <string>
#include <vector>

namespace ctpwa {

struct ResultBuilderOps {
    using Vp4All = std::vector<std::map<std::string, std::vector<LorentzVector>>>;
    std::function<OutputWorkspace&(int)> output_workspace;
    std::function<MultiGpuStorage<ctComplex>(const Vp4All&)> calculate_amplitudes;
    // Phase 2C：分块事件数，来自 FitExecutionPlan（analysis 注入；必须 >0）。
    //   write_result_batch_events  ：phsp 驻留模式的输出分块（原 writeResultWindowEvents）；
    //   phsp_stream_batch_events   ：phsp 流式模式的流式振幅/写出分块。
    int write_result_batch_events = 0;
    int phsp_stream_batch_events = 0;
    // Phase 2C 复审加固：写出全量设备缓冲计划（每卡，来自
    // FitExecutionPlan::per_gpu[g] 的 output_* 字段；必须与 n_gpus 等长）。
    // ResultBuilder 严格按计划字节分配并校验 layout；缺失/不一致显式抛错。
    std::vector<ctpwa::WriteMemoryPlan> write_memory_plan;
    // 每卡实测 output_full 峰值（高水位取 max；analysis 持有时指向其成员并由
    // refreshMemoryLedger 记入 ledger region output_full）。可为 nullptr。
    std::vector<std::size_t>* output_full_peak_bytes = nullptr;
};

FitResult buildFitResult(const AnalysisContext& ctx,
                         const ResultBuilderOps& ops,
                         const torch::Tensor& extended_vector,
                         const std::vector<int>& wave_mask,
                         bool has_waves);

}  // namespace ctpwa
