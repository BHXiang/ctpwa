// include/runtime/ExecutionPolicy.h — 冻结的运行期执行策略（M2 / Phase 2C 复审加固）
//
// 契约（ARCHITECTURE_REFACTOR_PLAN.md §5 Phase 2C / G2C、task-29 v2.1）：
//   * 计划构造期从环境变量读取**一次**并冻结为 ExecutionPolicy；运行期
//     （AmpCalc / AmpCasDecay / FullHessian / PhspGram / 写出 / 扫描）只消费冻结值，
//     不再各自 getenv 或懒缓存 —— 避免“计划构造后 env 被修改”导致账本失真；
//   * 本头纯 host：只依赖标准库；不得 include torch/CUDA/app/AmpGen；
//   * FitExecutionPlan::policy 保存冻结策略；RuntimeContext 在 addBlock 之前调用
//     AmpCalc::applyExecutionPolicy(policy)，cas 构造后调用
//     AmpCasDecay::setSlBatchBytes(policy.sl_batch_bytes)。
//
// 环境变量映射（与既有 AmpGen/ResModel/Hessian 行为逐项一致）：
//   jit              CTPWA_JIT=1 且 CTPWA_NO_JIT!=1（默认 false；fit plan 仍 fail-fast）
//   prop6            !CTPWA_NO_PROP6（变量存在即 false；AmpGen prop6Enabled）
//   kin              !CTPWA_NO_KIN（变量存在即 false）
//   static_factors   !CTPWA_NO_STATIC（变量存在即 false；AmpGen staticEnabled）
//   keep_slamp       CTPWA_KEEP_SLAMP 存在（仅 env；语义 = releaseStaticCasData
//                    是否跳过静态 SL 表释放）。注意：trans/var_equal 的
//                    !AmpProgram::earlyStaticSLReleaseEnabled() **不**置 keep_slamp
//                    （那只表示不做逐 JP 早释放；Initialize 末尾仍会释放固定链）。
//                    early_sl_release = program.earlyStaticSLReleaseEnabled() &&
//                    !policy.keep_slamp（由计划/运行期用 program 属性推导）。
//   ad               !(CTPWA_AD 存在且首字符 '0')（默认 true）
//   lift             !(CTPWA_NO_LIFT 存在且首字符 '1')（默认 true；AmpGen aux2）
//   lift_grad        CTPWA_LIFT_GRAD 存在且首字符 '1'（默认 false）
//   bwr_spec         !CTPWA_NO_BWR_SPEC（变量存在即 false）
//   hess_fast        CPU 构建恒 true；否则 CTPWA_HESS_FAST 未设置或 atoi!=0
//   sl_batch_bytes   CTPWA_SL_BATCH_MB>0 ? MB<<20 : 2 GiB
//   hessian_segment_chunk_events  CTPWA_HESS_CHUNK>0 覆盖；否则
//                    min(50000, max(1, max_known_sample_events))
//   hessian_unified_chunk_events  CTPWA_UH_CHUNK>0 覆盖；否则
//                    min(150000, max(1, max_known_sample_events))
//   其中 max_known_sample_events = max(Σphsp, Σdata, Σbkg)（已知样本总事件数）；
//   未知（-1）时使用默认上限 50000 / 150000。
#pragma once

#include <cstdint>

namespace ctpwa {

struct ExecutionPolicy {
    bool jit = false;
    bool prop6 = true;
    bool kin = true;
    bool static_factors = true;
    bool keep_slamp = false;
    bool ad = true;
    bool lift = true;
    bool lift_grad = false;
    bool bwr_spec = true;
    bool hess_fast = true;
    std::uint64_t sl_batch_bytes = 2ULL << 30;  // 2 GiB（CTPWA_SL_BATCH_MB）
    int hessian_segment_chunk_events = 50000;
    int hessian_unified_chunk_events = 150000;
};

// 从环境变量读取一次并冻结为 ExecutionPolicy（Hessian chunk 用默认上限，不按样本封顶）。
ExecutionPolicy executionPolicyFromEnv();

// 拟合计划构建用重载：Hessian chunk 未由 env 显式覆盖时按已知样本总事件数封顶
// （min(默认上限, max(1, max_known_sample_events))；max_known_sample_events<0 视为未知）。
ExecutionPolicy executionPolicyFromEnv(int max_known_sample_events);

}  // namespace ctpwa
