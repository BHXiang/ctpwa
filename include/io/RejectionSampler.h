// include/io/RejectionSampler.h — 舍选抽样（阶段 6 抽出；Phase 3 / G3 统一权重语义）
//
// `analysis::generateMC` 里"抽候选 → 算强度 → 舍选 → 汇总统计"这一整套逻辑
// 与分波分析本身无关：它只需要两个可调用对象（生成候选、算强度）。抽出来之后：
//
//   * 可以脱离 analysis 单测（给一个解析强度，验证接受率与无偏性）；
//   * weighted / unweighted、max_weight 自适应抬高、max_trials 截断这些规则
//     集中在一处，不再被 200 行的成员函数埋住。
//
// Phase 3（§3.3.6）统一权重语义：
//     w_eff = base_weight * intensity        （base_weights 为空 = 全 1）
//   * weighted   : 输出 weights = w_eff；
//   * unweighted : 接受概率 ∝ w_eff / max_weight（Imax 自适应抬高/重判逻辑不变）。
// 候选来源有两种回调（二选一）：
//   * generate_flat(n, batch_seed)：legacy 平坦候选回调，keep 原有逐位行为；
//   * generate_next(n)：Phase 3 批次来源回调，返回 PhaseSpaceBatch（携带
//     base_weights / final_state_order / frame / trials）；source 自有 RNG 状态推进，
//     sampler 不再为候选派生 per-batch seed。generate_next 设置时优先于 generate_flat。
// 接受/拒绝 RNG：sampler 自有 urng，种子 = ctx.seed ^ 0xD1B54A32D192ED03，跨批次连续
// 推进；同一 seed + 同一候选序列可复现，不同批次不重复使用同一 u。第一版非线程安全。
#pragma once

#include "PhaseSpaceSource.h"

#include <torch/extension.h>

#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <vector>

namespace ctpwa {

struct RejectionSamplerCtx {
    // [legacy] 生成 n 个平坦候选，形状 [n, n_final, 4]（float64 CPU）；batch_seed 保留
    // 旧派生规则（seed + φ*(iter+1)）以保持逐位兼容。
    std::function<torch::Tensor(int64_t n, uint64_t seed)> generate_flat;
    // [Phase 3] 批次来源回调：返回 n 个候选 + 显式 base_weights/order/frame/trials。
    // 设置时优先于 generate_flat；source 的状态推进由 source 自己负责。
    std::function<PhaseSpaceBatch(int64_t n)> generate_next;
    // 强度：输入候选事件，返回 [n] float64
    std::function<torch::Tensor(const torch::Tensor&)> intensity;

    int64_t batch = 100000;      // 每批候选数
    int64_t max_trials = -1;     // 候选上限（<0 = 不限）
    std::optional<double> max_weight;   // 已知 Imax；空 = 自动估计（含抬高重判）
    uint64_t seed = 0;           // 候选(legacy)/接受拒绝 RNG 种子
    bool weighted = false;

    // ---- Phase 3：generate_next 批次的期望元数据（可选；ToyMC 总会设置） ----
    // 设置时：每个 batch 在 PhaseSpaceBatch::validate() 之后、强度求值之前校验：
    //   * batch.final_state_order 必须逐项等于 expected_final_state_order；
    //   * batch.frame.name 必须等于 expected_frame，且当前仅支持 "mother_rest"。
    // 无论是否设置 expected_frame，generate_next 路径都拒绝非 mother_rest 的批次
    // （当前实现只支持母粒子静止系）；错误消息含批次号与期望/实际值。
    // 批次间一致性检查（order/frame 变化）仍然保留。
    // legacy generate_flat 路径没有批次元数据，忽略这两个字段。
    std::optional<FinalStateOrder> expected_final_state_order;
    std::optional<std::string> expected_frame;
};

struct RejectionSamplerResult {
    torch::Tensor events;    // [n_events, n_final, 4]
    torch::Tensor weights;   // weighted 模式：[n_events] (= w_eff)；否则空
    int64_t n_flat = 0;          // 实际生成的候选数（Σ 批次候选数）
    int64_t n_genbod_trials = 0; // 兼容字段：相空间内部试抽数（由调用方补）
    bool truncated = false;
    double max_weight = 0.0;     // 最终用的 Imax（unweighted）；weighted 下为 0 或直方图值由调用方填
    // ---- Phase 3：批次来源与 base weight 追踪 ----
    // 选中/接受事件的 base_weight（与 events 对齐）；空表示来源为平权（base=1）。
    std::vector<double> base_weights;
    int64_t n_source_trials = 0;   // Σ PhaseSpaceBatch::trials（generate_next 路径）
    int64_t n_source_batches = 0;  // generate_next 调用次数
};

RejectionSamplerResult runRejectionSampler(const RejectionSamplerCtx& ctx, int64_t n);

}  // namespace ctpwa
