// include/io/GPUBatchSampler.h — 独立 ToyMC 的内部 GPU 舍选路径
//
// 设计约束（MERGE_TO_MAIN.md PR3）：
//   * host RejectionSampler 仍是默认与独立参考；本路径只在显式内部开关
//     （ToyMC.cpp: CTPWA_TOYMC_SAMPLER=gpu）下用于 unweighted 模式；
//   * 语义逐项对齐 host：mt19937_64 / uniform_real_distribution、Imax margin、
//     历史 chunk 精确重判、max_trials/尾批/统计；weighted 回退 host 路径；
//   * 设备强度来自 AmpEvaluator::intensityForwardOnlyDevice（不 D2H），每批末态
//     四动量只上传一次；mask/count/scan/保序 scatter 在 GPU，host 只做 RNG、
//     Imax/重判、chunk 累积与输出拼装。
//   * 所有采样器缓冲按 ToyMCBatchPlan 分配/持有，生命周期为本次 run 调用。
#pragma once

#include "RejectionSampler.h"

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace ctpwa {

class PhaseSpaceSource;
class AmpEvaluator;

struct RejectionSamplerGpuCtx {
    PhaseSpaceSource* source = nullptr;
    AmpEvaluator* evaluator = nullptr;
    std::vector<double> params;
    std::vector<std::string> expected_final_state_order;
    std::string expected_frame = std::string(kMotherRestFrameName);
    int64_t batch = 100000;
    int64_t max_trials = -1;
    std::optional<double> max_weight;
    uint64_t seed = 0;
};

// GPU sampler 是否可用。CPU 构建或 CUDA 构建但无设备时返回 false；
// GPU 路径调用前必须检查，不可静默当成 host 路径。
bool gpuSamplerAvailable();

// 与 runRejectionSampler 返回同结构的结果（unweighted；weighted 由调用方回退 host）。
// n <= 0 / 回调缺失 / 后端不可用 / 非法 max_weight 均显式抛错。
RejectionSamplerResult runRejectionSamplerGPU(const RejectionSamplerGpuCtx& ctx,
                                              int64_t n);

// 只读诊断（非公共 API）：最近一次成功进入 GPU sampler 的计划/实际/计数。
// planned_sampler_bytes 来自 ToyMCBatchPlan；actual_sampler_bytes 是实际
// DevBuffer 分配字节之和（非计划自证）；live_sampler_bytes 调用结束应回 0；
// peak_sampler_bytes 为进程内 actual 的历史最大值。
struct GPUSamplerDiagnostics {
    int64_t planned_sampler_bytes = 0;
    int64_t actual_sampler_bytes = 0;
    int64_t peak_sampler_bytes = 0;
    int64_t live_sampler_bytes = 0;
    int64_t sampler_buffer_count = 0;
    int64_t last_total_candidates = 0;
    int64_t last_accepted = 0;
    int64_t imax_updates = 0;
    int64_t rejudged_dropped = 0;
    int64_t n_calls = 0;
};

GPUSamplerDiagnostics lastGPUSamplerDiagnostics();

}  // namespace ctpwa
