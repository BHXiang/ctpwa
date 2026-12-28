// src/runtime/Runtime.cu — AmplitudeRuntime / RuntimeBuilder / AmpEvaluator 实现
//
// 契约见 include/runtime/Runtime.h 与 ARCHITECTURE_REFACTOR_PLAN.md §3.3.4 / §5 Phase 2A。
//
// 设计要点：
//   * RuntimeBuilder 只持有不可变 AmpProgram；每次 makeRuntime/makeEvaluator 新建
//     独立 AmplitudeRuntime（独立 AmpCalc / AmpCasDecay / 设备缓冲 / batch 状态），
//     没有进程级 static 缓存、不共享可变 runtime；
//   * AmplitudeRuntime 的 Impl 拥有本 consumer 的全部设备缓冲：A 表、batch workspace
//     （theta / v_ext / float2 上转临时）与 intensity 输出；尺寸/偏移全部来自
//     BatchExecutionPlan（workspace 的 offsets/total 来自 plan.workspace_layouts_per_gpu；
//     intensity 是独立输出预算），不在此另算一套布局公式；
//   * 每次 evaluateAmplitudes 都按当前 MomentaBatch 重新物化 SL 振幅与 A 表（不依赖
//     analysis、数据文件或常驻状态）；theta 通过 AmpCalc::reComputeAmps 应用；
//   * intensity 在 host 按 CouplingMap 重建扩展耦合向量 v_ext（复基/乘法链公式，与
//     multiplicativeCouplingKernel 等价），拷贝到设备后 computeTotalIntensity；
//   * 不可重入 / 非线程安全：同一 runtime 不可并发调用；不同 runtime 互不共享可变状态。
//   * Phase 2C 复审加固（v2.1）：RuntimeContext 接收计划期冻结的 ExecutionPolicy
//     （addBlock 前 applyExecutionPolicy；cas 构造后 setSlBatchBytes），运行期不再
//     各自 getenv；batch-scan 只保留**唯一** scan context（fit runtime: n_gpus；
//     普通 runtime: 1），所有 k≤cap 调用复用；其内存峰值由 fitScan*BytesPerGpu()
//     报告并与 FitExecutionPlan::scan_runtime_cache 同口径。
//   * Phase 2C 复审加固（v2.2）：fit runtime 的 batch API 上下文懒建（首次 batch API
//     调用才建；非 fit 立即建）；fit runtime 的 batch API 在 N > batch_api_max_events
//     时按 cap 顺序分块（evaluate/intensity），状态（lastPlan/amp_ptrs）为最后一块；
//     A 表物化统一走 AmpCalc::computeBlockAmplitudes（持久 metadata + offset cache，
//     零瞬态 cudaMalloc），不再直接调用 AmpCasDecay::getAmps；batch API 缓存峰值由
//     fitBatchApiCachePeakBytesPerGpu() 报告（仅 device 0）并与 plan batch_api_cache
//     对账。
#include <runtime/Runtime.h>

#include <AmpGen.cuh>
#include <ComputeResults.cuh>
#include <DevBuffer.h>
#include <DeviceGuard.h>
#include <Info.cuh>
#include <MixedPrecision.h>
#include <ParameterPlan.cuh>
#include <Parameters.cuh>

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <cstdlib>
#include <exception>
#include <limits>
#include <map>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

void check_cuda(cudaError_t err, const std::string& what)
{
    if (err != cudaSuccess)
        throw std::runtime_error(what + ": " + cudaGetErrorString(err));
}

std::string join_errors(const std::vector<std::string>& errors, std::size_t max_items = 4)
{
    std::string out;
    for (std::size_t i = 0; i < errors.size() && i < max_items; ++i) {
        if (i) out += "; ";
        out += errors[i];
    }
    if (errors.size() > max_items) out += "; ...";
    return out;
}

}  // namespace

namespace ctpwa {

namespace {

// ----------------------------------------------------------------------------
// Phase 2B：可复用运行时上下文（AmpCalc + 每 chain AmpCasDecay）与批次校验辅助
// ----------------------------------------------------------------------------
//
// 一个 AmplitudeRuntime 内可以有互相隔离的 RuntimeContext：
//   * batch API 上下文（n_gpus=1, theta_dev=0）：Phase 2A 的 intensity /
//     evaluateAmplitudes / amplitudeDerivatives（普通 runtime 与 fit runtime 都有）；
//   * fit 上下文（n_gpus=fit_n_gpus, theta_dev=primary_dev）：resident A / ∂A/∂θ /
//     ampCalc()（仅 makeFitRuntime 创建）；
//   * batch-scan 上下文（唯一；fit runtime 固定 n_gpus=fit_n_gpus，普通 runtime=1）：
//     evaluateBatchAmplitudes（任意 batch 的 A；与 fit/resident 与 batch API 状态均隔离；
//     k<cap 的尾批复用同一 context，表仍 cap 张、按 k 提供 momenta/offsets）。
//   每个 context 构造时接收冻结的 ExecutionPolicy：在 addBlock 前调用
//   AmpCalc::applyExecutionPolicy(policy)、cas 构造后调用
//   AmpCasDecay::setSlBatchBytes(policy.sl_batch_bytes)。
// RuntimeContext 只持有模型运行期对象（AmpCalc/AmpCasDecay）；A 表由调用方
// （AnalysisState/batch 扫描）或 Impl 的 batch 缓冲拥有，不在上下文内。

using Vp4Table = std::map<std::string, std::vector<LorentzVector>>;
using Vp4Tables = std::vector<Vp4Table>;
using MomentaTables = std::vector<std::map<std::string, std::vector<LorentzVector>>>;

#if defined(CTPWA_HAS_CUDA)
constexpr bool kCompiledFloatSo = ctIsFloatComplex;
#else
constexpr bool kCompiledFloatSo = false;
#endif

// Phase 2C：Fit runtime 的设备/精度由 ExecutionPlan.cu 的 resolveRuntimeSpec 统一
// 解析（FitResident 允许 n_gpus>=1、device∈[0,n_gpus) 与 double .so 的
// precision=float 全 float 档）。这里只做旧构造参数 → RuntimeSpec 的归一化。
RuntimeSpec normalize_fit_spec(const RuntimeSpec& in, int n_gpus, int primary_dev)
{
    if (n_gpus < 1)
        throw std::runtime_error("makeFitRuntime: n_gpus must be >= 1 (got " +
                                 std::to_string(n_gpus) + ")");
    if (primary_dev < 0 || primary_dev >= n_gpus)
        throw std::runtime_error(
            "makeFitRuntime: primary_dev must be in [0, n_gpus) (got " +
            std::to_string(primary_dev) + ", n_gpus=" +
            std::to_string(n_gpus) + ")");
    if (in.batch_size < 0)
        throw std::runtime_error(
            "makeFitRuntime: batch_size must be >= 0 (got " +
            std::to_string(in.batch_size) + ")");
    RuntimeSpec out = in;
    out.mode = RuntimeMode::FitResident;
    out.device = primary_dev;
    out.n_gpus = n_gpus;
    return out;
}

// fit runtime 的 1-GPU batch API 计划 spec：与 fit 相同的后端/精度存储档位，但按
// Phase 2A 单设备 batch 计划口径（device=0, n_gpus=1，由 buildBatchExecutionPlan
// 的 resolveRuntimeSpec 校验）。唯一需要映射的是 double .so 的 fit 全 float 档：
// 其 A 存储（float2+upcast）与 hybrid 完全相同，计划里用 precision=hybrid 表达；
// d_f_float 只影响 AmpCalc 内部 dF 表（fit/batch 上下文已按 fit resolved 设置）。
RuntimeSpec make_fit_batch_plan_spec(const RuntimeSpec& fit_spec,
                                     const ResolvedRuntimeSpec& fit_resolved)
{
    RuntimeSpec bs = fit_spec;
    bs.mode = RuntimeMode::Batch;
    bs.device = 0;
    bs.n_gpus = 1;
    bs.streaming = false;
    bs.event_layout.reset();
    if (fit_resolved.is_cuda && !kCompiledFloatSo &&
        fit_resolved.precision == "float" &&
        bs.precision == RuntimePrecision::FLOAT) {
        bs.precision = RuntimePrecision::HYBRID;
    }
    return bs;
}

void validate_program_shape(const AmpProgram& program)
{
    if (program.finalStateOrder().empty())
        throw std::runtime_error("AmplitudeRuntime: AmpProgram has empty finalStateOrder");
    if (program.nAmplitudes() <= 0)
        throw std::runtime_error("AmplitudeRuntime: AmpProgram has no amplitudes");
    if (program.nPolarizations() <= 0)
        throw std::runtime_error(
            "AmplitudeRuntime: AmpProgram has non-positive nPolarizations");
    if (program.nPolarizationsTotal() < program.nPolarizations())
        throw std::runtime_error(
            "AmplitudeRuntime: AmpProgram nPolarizationsTotal < nPolarizations");
    if (!program.polarizationMap().empty() &&
        static_cast<int>(program.polarizationMap().size()) != program.nPolarizations())
        throw std::runtime_error(
            "AmplitudeRuntime: AmpProgram polarizationMap size != nPolarizations");
}

// 校验与运行期上下文无关的 program/plan 结构：
//   - block site 连续且 Σ n_slcombs == nAmplitudes（旧 calculateAmplitudes gls_index
//     递增语义；getAmps/reComputeAmps 依赖它写正确列）；
//   - chains() 的 block_indices 覆盖全部 block 且顺序与 program.blocks() 一致（旧
//     chain×JP 物化顺序；resident 逐 chain 物化与 early release 依赖它）；
//   - CouplingMap 的 amp_chain/amp_step_params 下标合法（host 重建 v_ext 不越界）。
void validate_program_plan_layout(const AmpProgram& program)
{
    const auto& blocks = program.blocks();
    const auto& chains = program.chains();
    int expected_site = 0;
    for (std::size_t bi = 0; bi < blocks.size(); ++bi) {
        const AmpProgramBlock& blk = blocks[bi];
        if (blk.site != expected_site)
            throw std::runtime_error(
                "AmplitudeRuntime: block " + std::to_string(bi) + " site " +
                std::to_string(blk.site) + " != expected " + std::to_string(expected_site));
        if (blk.n_slcombs < 0)
            throw std::runtime_error("AmplitudeRuntime: block " + std::to_string(bi) +
                                     " has negative n_slcombs");
        expected_site += blk.n_slcombs;
    }
    if (blocks.empty() || expected_site != program.nAmplitudes())
        throw std::runtime_error(
            "AmplitudeRuntime: block SL columns (" + std::to_string(expected_site) +
            ") != program nAmplitudes (" + std::to_string(program.nAmplitudes()) + ")");

    int expected_bi = 0;
    for (std::size_t ci = 0; ci < chains.size(); ++ci) {
        for (int bi : chains[ci].block_indices) {
            if (bi < 0 || bi >= static_cast<int>(blocks.size()))
                throw std::runtime_error(
                    "AmplitudeRuntime: chain program " + std::to_string(ci) +
                    " references out-of-range block " + std::to_string(bi));
            if (bi != expected_bi)
                throw std::runtime_error(
                    "AmplitudeRuntime: chain program " + std::to_string(ci) +
                    " block order mismatch (block " + std::to_string(bi) +
                    ", expected " + std::to_string(expected_bi) + ")");
            if (blocks[static_cast<std::size_t>(bi)].chain_program_index !=
                static_cast<int>(ci))
                throw std::runtime_error(
                    "AmplitudeRuntime: block " + std::to_string(bi) +
                    " chain_program_index=" +
                    std::to_string(
                        blocks[static_cast<std::size_t>(bi)].chain_program_index) +
                    " != chain program " + std::to_string(ci));
            ++expected_bi;
        }
    }
    if (expected_bi != static_cast<int>(blocks.size()))
        throw std::runtime_error(
            "AmplitudeRuntime: chain programs cover " + std::to_string(expected_bi) +
            " blocks, program has " + std::to_string(blocks.size()));

    const ParameterPlan& plan = program.parameterPlan();
    const CouplingMap& cmap = plan.coupling;
    const CouplingMatrixResult& cm = cmap.matrix;
    if (cm.n_amps != program.nAmplitudes())
        throw std::runtime_error(
            "AmplitudeRuntime: coupling map n_amps (" + std::to_string(cm.n_amps) +
            ") != program nAmplitudes (" + std::to_string(program.nAmplitudes()) + ")");
    if (cm.n_free != program.nVector())
        throw std::runtime_error(
            "AmplitudeRuntime: coupling map n_free (" + std::to_string(cm.n_free) +
            ") != program nVector (" + std::to_string(program.nVector()) + ")");
    if (cm.n_chain_free < 0 || cm.n_step_free < 0 ||
        cm.n_chain_free + cm.n_step_free != cm.n_free)
        throw std::runtime_error(
            "AmplitudeRuntime: inconsistent coupling map (n_chain_free=" +
            std::to_string(cm.n_chain_free) + ", n_step_free=" +
            std::to_string(cm.n_step_free) + ", n_free=" +
            std::to_string(cm.n_free) + ")");
    if (static_cast<int>(cm.amp_chain.size()) != cm.n_amps ||
        static_cast<int>(cm.amp_chain_ratio.size()) != cm.n_amps ||
        static_cast<int>(cm.amp_step_params.size()) != cm.n_amps)
        throw std::runtime_error(
            "AmplitudeRuntime: coupling map per-amplitude arrays size != n_amps");
    for (int a = 0; a < cm.n_amps; ++a) {
        const int ci = cm.amp_chain[static_cast<std::size_t>(a)];
        if (ci < 0 || ci >= cm.n_chain_free)
            throw std::runtime_error(
                "AmplitudeRuntime: coupling map amp_chain[" + std::to_string(a) + "]=" +
                std::to_string(ci) + " out of range [0," +
                std::to_string(cm.n_chain_free) + ")");
        const double ratio = cm.amp_chain_ratio[static_cast<std::size_t>(a)];
        if (!std::isfinite(ratio))
            throw std::runtime_error("AmplitudeRuntime: coupling map amp_chain_ratio[" +
                                     std::to_string(a) + "] is not finite");
        for (int s : cm.amp_step_params[static_cast<std::size_t>(a)]) {
            if (s < 0 || s >= cm.n_step_free)
                throw std::runtime_error(
                    "AmplitudeRuntime: coupling map step param " + std::to_string(s) +
                    " for amp " + std::to_string(a) + " out of range [0," +
                    std::to_string(cm.n_step_free) + ")");
        }
    }
}

void validate_program_layout(const AmpProgram& program)
{
    validate_program_shape(program);
    validate_program_plan_layout(program);
}

// 构造后校验：实际 AmpCalc slots 与 ParameterPlan theta 槽逐项一致。
void validate_context_theta_slots(const AmpProgram& program, const AmpCalc& amp_calc)
{
    const ParameterPlan& plan = program.parameterPlan();
    const auto& slots = amp_calc.slots();
    if (static_cast<int>(slots.size()) != plan.nTheta())
        throw std::runtime_error(
            "AmplitudeRuntime: parameter plan mismatch: AmpCalc has " +
            std::to_string(slots.size()) + " theta slots, ParameterPlan has " +
            std::to_string(plan.nTheta()));
    for (int i = 0; i < plan.nTheta(); ++i) {
        const ThetaSlot& ps = plan.theta.slots[static_cast<std::size_t>(i)];
        const AmpCalc::ParamSlot& as = slots[static_cast<std::size_t>(i)];
        const bool same =
            ps.name == as.name && ps.block_index == as.block_idx &&
            ps.resonance_index == as.res_idx && ps.param_index == as.param_idx &&
            std::abs(ps.init_value - as.init_value) <= 1e-12 &&
            std::abs(ps.lower - as.lower) <= 1e-12 &&
            std::abs(ps.upper - as.upper) <= 1e-12;
        if (!same) {
            throw std::runtime_error(
                "AmplitudeRuntime: ParameterPlan theta slot " + std::to_string(i) +
                " mismatch with AmpCalc slot (plan=" + ps.name +
                " block=" + std::to_string(ps.block_index) +
                " res=" + std::to_string(ps.resonance_index) +
                " param=" + std::to_string(ps.param_index) +
                ", runtime=" + as.name + " block=" + std::to_string(as.block_idx) +
                " res=" + std::to_string(as.res_idx) +
                " param=" + std::to_string(as.param_idx) + ")");
        }
    }
}

// 与 AmpCalc::releaseStaticCasData 的 keep 规则等价（按 plan 派生）：
//   * 自身有 free theta 槽（或 var_equal ghost）的 block 所在 cas 保留；
//   * conjugate/trans partner 块在其 owner 块有 free nFree 时保留（reComputeAmps 会
//     把该块 nFree/free_global_idx 置为 owner 的并重算，需要 SL 表）。
// 仅用于 earlyStaticSLReleaseEnabled 时逐 chain×JP 手动释放当前非 keep cas
// （fit context 的 blocks 在构造期已全部注册，不能直接按 JP 调
// releaseStaticCasData，否则会把尚未物化的后续 JP 固定 cas 提前标记释放）。
std::vector<bool> compute_cas_keep(const AmpProgram& program)
{
    const auto& blocks = program.blocks();
    const auto& chains = program.chains();
    const int n_blocks = static_cast<int>(blocks.size());
    std::vector<bool> keep(static_cast<std::size_t>(n_blocks), false);
    const ParameterPlan& plan = program.parameterPlan();
    for (const ThetaSlot& s : plan.theta.slots) {
        if (s.block_index >= 0 && s.block_index < n_blocks)
            keep[static_cast<std::size_t>(s.block_index)] = true;
    }
    for (const ThetaGhost& g : plan.theta.var_equal_ghosts) {
        if (g.member_block >= 0 && g.member_block < n_blocks)
            keep[static_cast<std::size_t>(g.member_block)] = true;
    }
    bool changed = true;
    while (changed) {
        changed = false;
        for (const ThetaConjugateBroadcast& c : plan.theta.conjugate_broadcasts) {
            if (c.member_block < 0 || c.member_block >= n_blocks ||
                c.owner_block < 0 || c.owner_block >= n_blocks)
                continue;
            if (!keep[static_cast<std::size_t>(c.member_block)] &&
                keep[static_cast<std::size_t>(c.owner_block)]) {
                keep[static_cast<std::size_t>(c.member_block)] = true;
                changed = true;
            }
        }
    }
    std::vector<bool> cas_keep(chains.size(), false);
    for (int bi = 0; bi < n_blocks; ++bi) {
        if (!keep[static_cast<std::size_t>(bi)]) continue;
        const int ci = blocks[static_cast<std::size_t>(bi)].chain_program_index;
        if (ci >= 0 && ci < static_cast<int>(chains.size()))
            cas_keep[static_cast<std::size_t>(ci)] = true;
    }
    return cas_keep;
}

void validate_offsets_for_events(const AmpProgram& program, int expected_ngpus,
                                 const std::vector<int>& events_per_gpu,
                                 const std::vector<std::vector<int>>& events_offsets,
                                 const std::vector<std::vector<int>>& amp_offsets,
                                 const char* who)
{
    if (static_cast<int>(events_per_gpu.size()) != expected_ngpus)
        throw std::runtime_error(std::string(who) + ": internal events_per_gpu size mismatch");
    if (static_cast<int>(events_offsets.size()) != expected_ngpus ||
        static_cast<int>(amp_offsets.size()) != expected_ngpus)
        throw std::runtime_error(
            std::string(who) + ": events_offsets/amp_offsets size (" +
            std::to_string(events_offsets.size()) + "/" +
            std::to_string(amp_offsets.size()) + ") != n_gpus (" +
            std::to_string(expected_ngpus) + ")");
    const long long pa = static_cast<long long>(program.nPolarizations()) *
                         static_cast<long long>(program.nAmplitudes());
    for (int g = 0; g < expected_ngpus; ++g) {
        const int n_ev = events_per_gpu[static_cast<std::size_t>(g)];
        const auto& ev = events_offsets[static_cast<std::size_t>(g)];
        const auto& amp = amp_offsets[static_cast<std::size_t>(g)];
        if (ev.size() < 2 || ev.front() != 0)
            throw std::runtime_error(
                std::string(who) + ": events_offsets[" + std::to_string(g) +
                "] must have >=2 entries starting at 0");
        for (std::size_t i = 0; i + 1 < ev.size(); ++i) {
            if (ev[i + 1] < ev[i])
                throw std::runtime_error(
                    std::string(who) + ": events_offsets[" + std::to_string(g) +
                    "] is not non-decreasing");
        }
        if (ev.back() != n_ev)
            throw std::runtime_error(
                std::string(who) + ": events_offsets[" + std::to_string(g) +
                "].back()=" + std::to_string(ev.back()) +
                " != event count " + std::to_string(n_ev));
        if (amp.size() != ev.size() || amp.front() != 0)
            throw std::runtime_error(
                std::string(who) + ": amp_offsets[" + std::to_string(g) +
                "] must match events_offsets layout (same size, starting at 0)");
        for (std::size_t i = 0; i < ev.size(); ++i) {
            const long long expected = static_cast<long long>(ev[i]) * pa;
            if (static_cast<long long>(amp[i]) != expected)
                throw std::runtime_error(
                    std::string(who) + ": amp_offsets[" + std::to_string(g) + "][" +
                    std::to_string(i) + "]=" + std::to_string(amp[i]) +
                    " != events_offsets[" + std::to_string(g) + "][" +
                    std::to_string(i) + "]*n_polar*n_amplitudes (" +
                    std::to_string(expected) + ")");
        }
    }
}

// 内部非 owning 批次视图：value 重载与 ResidentMomentaBatchView 重载都归一到它，
// 统一校验/求值实现（不复制 momenta/offsets）。
struct BatchInputs {
    const MomentaTables& momenta;
    const std::vector<std::vector<int>>& events_offsets;
    const std::vector<std::vector<int>>& amp_offsets;
};

BatchInputs as_batch_inputs(const ResidentMomentaBatch& batch)
{
    return BatchInputs{batch.momenta, batch.events_offsets, batch.amp_offsets};
}

BatchInputs as_batch_inputs(const ResidentMomentaBatchView& batch, const char* who)
{
    if (batch.momenta == nullptr || batch.events_offsets == nullptr ||
        batch.amp_offsets == nullptr)
        throw std::runtime_error(std::string(who) +
                                 ": ResidentMomentaBatchView has null pointer "
                                 "(momenta/events_offsets/amp_offsets required)");
    return BatchInputs{*batch.momenta, *batch.events_offsets, *batch.amp_offsets};
}

// 校验并返回每卡事件数：要求 momenta 恰好 k 张表、每表包含全部 finalStateOrder
// 粒子且这些键事件数相等（n_ev>=1；computeSLAmps 不接受空 GPU 分片，旧批扫描/
// 流式路径对闲置卡使用 1 事件占位）。
//
// 兼容 readMomentaFromDat 语义：每张表允许包含额外粒子键（初态 Jpsi 等；其动量
// 由末态求和得到，与末态等长）。AmpCasDecay::computeSLAmps/convertToDeviceMomenta
// 会遍历 map 中**全部**键并按 begin() 的事件数索引，因此这里要求 map 内所有键的
// 事件数都等于 n_ev（空 vector 或不等长的额外键会越界/改错 nEvents，显式拒绝）。
std::vector<int> validate_resident_batch(const AmpProgram& program, int expected_ngpus,
                                         const BatchInputs& batch,
                                         const char* who)
{
    const auto& order = program.finalStateOrder();
    const std::size_t n_final = order.size();
    const int k = static_cast<int>(batch.momenta.size());
    if (k < 1)
        throw std::runtime_error(std::string(who) + ": batch.momenta is empty");
    if (k != expected_ngpus)
        throw std::runtime_error(
            std::string(who) + ": batch.momenta.size()=" + std::to_string(k) +
            " != expected n_gpus=" + std::to_string(expected_ngpus));
    std::vector<int> events_per_gpu(static_cast<std::size_t>(k), 0);
    for (int g = 0; g < k; ++g) {
        const auto& table = batch.momenta[static_cast<std::size_t>(g)];
        if (table.empty())
            throw std::runtime_error(std::string(who) + ": momenta[" + std::to_string(g) +
                                     "] is empty (expected final-state particle maps)");
        // 事件数从 finalStateOrder 键派生（不依赖 map 中附加键的字母序）。
        int n_ev = -1;
        for (std::size_t a = 0; a < n_final; ++a) {
            auto it = table.find(order[a]);
            if (it == table.end())
                throw std::runtime_error(
                    std::string(who) + ": momenta[" + std::to_string(g) +
                    "] is missing final-state particle '" + order[a] + "'");
            const int sz = static_cast<int>(it->second.size());
            if (n_ev < 0) {
                n_ev = sz;
            } else if (sz != n_ev) {
                throw std::runtime_error(
                    std::string(who) + ": momenta[" + std::to_string(g) +
                    "] particle '" + order[a] + "' has " + std::to_string(sz) +
                    " events, expected " + std::to_string(n_ev));
            }
        }
        if (n_ev <= 0)
            throw std::runtime_error(
                std::string(who) + ": momenta[" + std::to_string(g) +
                "] has no events; empty GPU shards are not supported (use 1-event "
                "placeholder like legacy streaming paths, or pass fewer GPUs)");
        // 额外键（初态/中间态等）：computeSLAmps 会按 begin() 事件数索引 map 全部
        // 键；只接受与末态等长的附加键（readMomentaFromDat 的初态动量即如此）。
        for (const auto& kv : table) {
            if (static_cast<int>(kv.second.size()) != n_ev)
                throw std::runtime_error(
                    std::string(who) + ": momenta[" + std::to_string(g) +
                    "] particle '" + kv.first + "' has " +
                    std::to_string(kv.second.size()) + " events, expected " +
                    std::to_string(n_ev) +
                    " (all particles in the map, including initial-state/extra keys, "
                    "must have one entry per event; AmpCasDecay indexes every key)");
        }
        events_per_gpu[static_cast<std::size_t>(g)] = n_ev;
    }
    validate_offsets_for_events(program, expected_ngpus, events_per_gpu,
                                batch.events_offsets, batch.amp_offsets, who);
    return events_per_gpu;
}

void validate_amp_ptrs(const std::vector<ctComplex*>& ptrs,
                       const std::vector<int>& events_per_gpu, const char* who)
{
    if (ptrs.size() != events_per_gpu.size())
        throw std::runtime_error(
            std::string(who) + ": amplitude pointer count (" + std::to_string(ptrs.size()) +
            ") != GPU count (" + std::to_string(events_per_gpu.size()) + ")");
    for (std::size_t g = 0; g < ptrs.size(); ++g) {
        if (events_per_gpu[g] > 0 && ptrs[g] == nullptr)
            throw std::runtime_error(
                std::string(who) + ": amplitude buffer for GPU " + std::to_string(g) +
                " is null (" + std::to_string(events_per_gpu[g]) + " events)");
    }
}

// 一个可复用的运行期求值上下文：独占 AmpCalc 与每 chain 的 AmpCasDecay。
// 构造不依赖数据/analysis；仅从不可变 AmpProgram + 精度档位 + GPU 数建立。
struct RuntimeContext {
    const AmpProgram* program = nullptr;
    int n_gpus = 1;    // 本上下文的表/GPU 数（GPU 下标 0..n_gpus-1）
    int theta_dev = 0; // reComputeAmps 的 θ 源设备（主设备；可不在 0..n_gpus-1）
    bool float_amps = false;
    bool d_f_float = false;
    ExecutionPolicy policy;  // 冻结策略（构造期 apply 到 AmpCalc；cas 取 sl_batch_bytes）

    AmpCalc amp_calc;
    std::vector<std::shared_ptr<AmpCasDecay>> cas_per_chain;  // 与 program->chains() 对齐

    RuntimeContext(const AmpProgram& prog, const ResolvedRuntimeSpec& resolved,
                   int n_gpus_in, int theta_dev_in, const ExecutionPolicy& policy_in);
    ~RuntimeContext();

    RuntimeContext(const RuntimeContext&) = delete;
    RuntimeContext& operator=(const RuntimeContext&) = delete;
    RuntimeContext(RuntimeContext&&) = delete;
    RuntimeContext& operator=(RuntimeContext&&) = delete;
};

namespace {

// 释放 AmpCalc 的持久设备缓冲（仅在 CUDA/CPU 后端上下文仍有效时；进程退出期
// 上下文已销毁则交驱动回收）。正常析构与构造中途异常路径共用同一实现。
void release_amp_calc_if_context_ok(AmpCalc& amp_calc) noexcept
{
    bool context_ok = false;
    int saved_dev = 0;
    if (cudaGetDevice(&saved_dev) == cudaSuccess) {
        if (cudaFree(nullptr) == cudaSuccess) {
            context_ok = true;
        } else {
            (void)cudaGetLastError();
        }
    } else {
        (void)cudaGetLastError();
    }
    if (context_ok) {
        amp_calc.release();
        if (saved_dev >= 0) ctpwa::ensure_device(saved_dev);
    }
}

// RuntimeContext 构造异常保护：构造函数体内抛异常时 C++ 不会调用 RuntimeContext
// 析构函数，但 AmpCalc 析构函数按设计不释放设备内存（见 AmpGen.cu ~AmpCalc）；
// 因此在构造作用域用 guard 在异常路径显式 release，成功构造后 disarm。
struct RuntimeContextConstructionGuard {
    AmpCalc* amp_calc = nullptr;
    bool armed = true;

    explicit RuntimeContextConstructionGuard(AmpCalc& a) : amp_calc(&a) {}
    ~RuntimeContextConstructionGuard()
    {
        if (armed && amp_calc != nullptr) release_amp_calc_if_context_ok(*amp_calc);
    }
    RuntimeContextConstructionGuard(const RuntimeContextConstructionGuard&) = delete;
    RuntimeContextConstructionGuard& operator=(const RuntimeContextConstructionGuard&) = delete;
    void disarm() noexcept { armed = false; }
};

}  // namespace

RuntimeContext::RuntimeContext(const AmpProgram& prog, const ResolvedRuntimeSpec& resolved,
                               int n_gpus_in, int theta_dev_in,
                               const ExecutionPolicy& policy_in)
    : program(&prog),
      n_gpus(n_gpus_in),
      theta_dev(theta_dev_in),
      float_amps(resolved.float_amps),
      d_f_float(resolved.d_f_float),
      policy(policy_in)
{
    RuntimeContextConstructionGuard construction_guard(amp_calc);
    if (n_gpus < 1)
        throw std::runtime_error("RuntimeContext: n_gpus must be >= 1 (got " +
                                 std::to_string(n_gpus) + ")");
    if (theta_dev < 0)
        throw std::runtime_error("RuntimeContext: theta_dev must be >= 0 (got " +
                                 std::to_string(theta_dev) + ")");
    amp_calc.setFloatOutput(float_amps);
    amp_calc.setDFloat(d_f_float);
    // 冻结策略在 addBlock 之前应用（AmpCalc 不再自行 getenv/懒缓存环境变量）。
    amp_calc.applyExecutionPolicy(policy);

    // 1) 逐 chain program 重建 AmpCasDecay（在无 momenta 时预先建立权威索引空间，
    //    使 addBlock 的 getParticleIndex/getDaughterMassDep 立即可用）。
    const auto& chains = prog.chains();
    const auto& blocks = prog.blocks();
    const auto& final_order = prog.finalStateOrder();
    cas_per_chain.reserve(chains.size());
    for (std::size_t ci = 0; ci < chains.size(); ++ci) {
        const AmpProgramChain& chain = chains[ci];
        if (chain.nodes.empty())
            throw std::runtime_error("AmplitudeRuntime: chain program " + std::to_string(ci) +
                                     " has no decay nodes");
        auto cas = std::make_shared<AmpCasDecay>(prog.particles());
        // 顺序要求（见 AmpCasDecay::prepareModelIndices 注释）：
        //   setNGpuTables → setChainName/setNPolarizations*/setPolarizationMap/
        //   setIdenticalGroups → addDecay… → setSLCombinations/setPermTopology →
        //   prepareModelIndices(finalStateOrder)
        cas->setNGpuTables(n_gpus);
        cas->setChainName(chain.chain_name);
        cas->setNPolarizations(prog.nPolarizations());
        cas->setNPolarizationsTotal(prog.nPolarizationsTotal());
        cas->setPolarizationMap(prog.polarizationMap());
        cas->setIdenticalGroups(chain.identical_groups);
        for (const DecayNodeHost& node : chain.nodes)
            cas->addDecay(node.amp, node.mother, node.daug1, node.daug2);
        // INV-01：透传 AmpProgramChain 预计算的 SL 组合/置换拓扑；AmpCasDecay
        // 直接消费，不再重做 SL 笛卡尔积或置换拓扑（未设置/不一致时内部回退）。
        cas->setSLCombinations(chain.sl_combinations);
        cas->setPermTopology(chain.perm_index_space, chain.perm_maps,
                             chain.perm_signs, chain.identical_groups);
        cas->prepareModelIndices(final_order);
        // SL 批上限来自冻结策略（cas 不再在 computeSLAmps 里读 CTPWA_SL_BATCH_MB）。
        cas->setSlBatchBytes(policy.sl_batch_bytes);
        cas_per_chain.push_back(std::move(cas));
    }

    // 2) 按 program.blocks() 顺序注册 block；block 下标即 AmpCalc blocks_ 下标。
    for (std::size_t bi = 0; bi < blocks.size(); ++bi) {
        const AmpProgramBlock& blk = blocks[bi];
        if (blk.chain_program_index < 0 ||
            blk.chain_program_index >= static_cast<int>(cas_per_chain.size()))
            throw std::runtime_error(
                "AmplitudeRuntime: block " + std::to_string(bi) +
                " has invalid chain_program_index " +
                std::to_string(blk.chain_program_index));
        auto& cas = cas_per_chain[static_cast<std::size_t>(blk.chain_program_index)];
        amp_calc.addBlock(cas, blk.resonances, blk.site, blk.free_indices, blk.free_ranges,
                          blk.skip_slots_for, blk.conjugate_name_map, blk.var_range_override);
    }

    // 3) var_equal 必须在全部 addBlock 之后应用（与旧 analysis 路径同序）。
    amp_calc.applyVarEqual(prog.varEqualGroups());

    // 仅测试用故障注入：在 block metadata/aux 已分配后、最终校验前触发构造异常，
    // 验证构造作用域 guard 能释放 AmpCalc 持久缓冲（不改变正常路径行为）。
    // 设置环境变量为任意非空且非 "0" 的值即可启用。
    if (const char* inject = std::getenv("CTPWA_TEST_FAIL_RUNTIME_CTX");
        inject != nullptr && inject[0] != '\0' && std::strcmp(inject, "0") != 0) {
        throw std::runtime_error(
            "RuntimeContext: injected construction failure "
            "(CTPWA_TEST_FAIL_RUNTIME_CTX)");
    }

    // 4) 构造后校验：实际 AmpCalc slots 与 ParameterPlan theta 槽逐项一致。
    validate_context_theta_slots(prog, amp_calc);

    construction_guard.disarm();
}

RuntimeContext::~RuntimeContext()
{
    // 上下文析构（含异常路径）：正常上下文下显式释放 AmpCalc 的持久设备缓冲；
    // 进程退出期 CUDA 上下文可能已销毁，探测失败时不 free（交驱动回收）。
    // cas_per_chain / amp_calc 成员随后析构：AmpCasDecay 自带上下文探针。
    release_amp_calc_if_context_ok(amp_calc);
}

// 取 MomentaBatch 的一段连续事件（fit runtime batch API 分块用；data 为
// [n_events, n_final, 4] 连续布局）。不改变调用方批次。
MomentaBatch slice_momenta_batch(const MomentaBatch& m, int offset, int count)
{
    MomentaBatch out;
    out.n_events = count;
    out.n_final = m.n_final;
    const std::size_t stride =
        static_cast<std::size_t>(m.n_final) * 4u;
    const std::size_t begin = static_cast<std::size_t>(offset) * stride;
    const std::size_t len = static_cast<std::size_t>(count) * stride;
    out.data.assign(m.data.begin() + static_cast<std::ptrdiff_t>(begin),
                    m.data.begin() + static_cast<std::ptrdiff_t>(begin + len));
    return out;
}

// 按旧 calculateAmplitudes 的 chain×JP 顺序物化 A：
//   for chain_prog（= 一个 chain×JP 的 cas）：
//       cas.computeSLAmps(momenta)；
//       for block in chain.block_indices：
//           amp_calc.computeBlockAmplitudes(bi, A_ptrs, offsets..., out_float)
//           （复用 AmpCalc 持久 block metadata/offset cache；零瞬态 cudaMalloc）；
//       （early release 时）当前 cas 非 keep → cas.releaseStaticData()。
// v2.2：不再直接调用 AmpCasDecay::getAmps（transient 分配会泄漏/超出计划）。
// release_nonkeep_after_chain 为空 = 不做逐 JP 释放。
// alive_sl_bytes / peak_sl_bytes（可选，Phase 2C 内存报告）：按 cas 已物化的 SL
// 主表字节累计/记录同时峰值（early release 释放后从 alive 扣除）；用于
// AmplitudeRuntime::fitSlTablePeakBytesPerGpu() 与计划 sl_table_peak 对账。
void run_chains_blocks(RuntimeContext& ctx, const BatchInputs& batch,
                       const std::vector<ctComplex*>& A_ptrs,
                       const std::vector<bool>* release_nonkeep_after_chain,
                       std::vector<std::size_t>* alive_sl_bytes = nullptr,
                       std::vector<std::size_t>* peak_sl_bytes = nullptr)
{
    const AmpProgram& program = *ctx.program;
    const auto& chains = program.chains();
    std::vector<ctComplex*> amp_ptrs = A_ptrs;  // computeBlockAmplitudes 为非 const 视图
    for (std::size_t ci = 0; ci < chains.size(); ++ci) {
        auto& cas = ctx.cas_per_chain[ci];
        cas->computeSLAmps(batch.momenta);
        for (int bi : chains[ci].block_indices) {
            // bi 为 program.blocks() 下标 = AmpCalc::addBlock 注册顺序；cas 与
            // block.cas_idx 的链归属在此校验（AmpCalc 不持有 program chain 映射）。
            if (ctx.amp_calc.blockCas(static_cast<std::size_t>(bi)) != cas)
                throw std::runtime_error(
                    "run_chains_blocks: block " + std::to_string(bi) +
                    " cas mismatch with chain " + std::to_string(ci));
            ctx.amp_calc.computeBlockAmplitudes(
                static_cast<std::size_t>(bi), amp_ptrs, batch.events_offsets,
                batch.amp_offsets, program.nAmplitudes(), ctx.float_amps);
        }
        if (alive_sl_bytes != nullptr && peak_sl_bytes != nullptr) {
            const std::vector<std::size_t> sl = cas->slTablePeakBytesPerGpu();
            for (int g = 0; g < ctx.n_gpus; ++g) {
                const std::size_t gi = static_cast<std::size_t>(g);
                if (gi >= alive_sl_bytes->size()) break;
                (*alive_sl_bytes)[gi] += gi < sl.size() ? sl[gi] : 0u;
                if ((*alive_sl_bytes)[gi] > (*peak_sl_bytes)[gi])
                    (*peak_sl_bytes)[gi] = (*alive_sl_bytes)[gi];
            }
        }
        if (release_nonkeep_after_chain != nullptr &&
            !(*release_nonkeep_after_chain)[ci]) {
            std::vector<std::size_t> sl;
            if (alive_sl_bytes != nullptr && peak_sl_bytes != nullptr)
                sl = cas->slTablePeakBytesPerGpu();
            cas->releaseStaticData();
            if (alive_sl_bytes != nullptr && peak_sl_bytes != nullptr) {
                for (int g = 0; g < ctx.n_gpus; ++g) {
                    const std::size_t gi = static_cast<std::size_t>(g);
                    if (gi >= alive_sl_bytes->size()) break;
                    const std::size_t b = gi < sl.size() ? sl[gi] : 0u;
                    (*alive_sl_bytes)[gi] =
                        (*alive_sl_bytes)[gi] > b ? (*alive_sl_bytes)[gi] - b : 0u;
                }
            }
        }
    }
}

}  // namespace

// ============================================================================
// AmplitudeRuntime::Impl
// ============================================================================

struct AmplitudeRuntime::Impl {
    Impl(std::shared_ptr<const AmpProgram> program_in, const RuntimeSpec& spec_in);
    Impl(std::shared_ptr<const AmpProgram> program_in, const FitExecutionPlan& plan_in);
    Impl(std::shared_ptr<const AmpProgram> program_in, int fit_n_gpus, int primary_dev);
    Impl(std::shared_ptr<const AmpProgram> program_in, int fit_n_gpus, int primary_dev,
         const RuntimeSpec& fit_spec);
    ~Impl();

    Impl(const Impl&) = delete;
    Impl& operator=(const Impl&) = delete;
    Impl(Impl&&) = delete;
    Impl& operator=(Impl&&) = delete;

    // ---- 不可变模型/执行档位 ----
    std::shared_ptr<const AmpProgram> program;
    // 公开 spec()/resolvedSpec()：普通 runtime = batch 口径；fit runtime = fit 口径
    // （n_gpus/primary_dev/precision/flags，供 analysis 侧对齐 prec_mode）。
    RuntimeSpec spec;
    ResolvedRuntimeSpec resolved;
    // Phase 2C v2.1：运行期冻结策略（构造时 env 一次读取，或继承 FitExecutionPlan::policy）；
    // 所有 RuntimeContext 只消费该值，不再各自 getenv。
    ExecutionPolicy policy;
    // Phase 2A batch API 的计划口径（1 GPU/device 0；fit runtime 的 intensity/
    // evaluateAmplitudes 仍走它，lastPlan 也是该计划的快照）。普通 runtime 与
    // spec/resolved 相同；fit runtime 在 double .so 的 precision=float 档下用
    // 与 hybrid 相同的 A 存储/upcast 布局（d_f_float 仅归 fit 上下文）。
    RuntimeSpec batch_plan_spec;
    ResolvedRuntimeSpec batch_plan_resolved;
    bool fit_mode = false;    // 由 makeFitRuntime 创建；普通 runtime 为 false
    int fit_n_gpus = 1;       // fit 上下文 GPU 数（非 fit 恒 1）
    int fit_primary_dev = 0;  // fit 上下文 θ 源/主设备
    // Phase 2C：Fit runtime 持有的计划快照（旧 3/4 参 makeFitRuntime 路径为空计划）
    // 与 resident 物化期间跟踪的 SL 主表同时峰值。
    bool has_fit_plan = false;
    FitExecutionPlan fit_plan;
    std::vector<std::size_t> fit_sl_peak_bytes;

    // ---- 互相隔离的运行期上下文（每个独占 AmpCalc + 每 chain AmpCasDecay）----
    // v2.2：fit runtime 的 batch API 上下文懒建（ensure_batch_ctx；首次 batch API
    // 调用才创建，未调用时 batch_ctx==nullptr）；非 fit runtime 在 init_batch_state
    // 立即创建。固定 1 GPU / θ 源 device 0。
    std::unique_ptr<RuntimeContext> batch_ctx;
    std::unique_ptr<RuntimeContext> fit_ctx;    // fit resident/∂A/ampCalc（仅 fit runtime）
    // 唯一 batch-scan 上下文（fit runtime: n_gpus=fit_n_gpus；普通 runtime: 1）；
    // 所有 k≤cap 的 evaluateBatchAmplitudes 复用它（不再按 k 缓存多上下文）。
    std::unique_ptr<RuntimeContext> scan_ctx;

    // 每卡 batch workspace 布局：直接来自 plan.workspace_layouts_per_gpu（唯一来源），
    // 不在 runtime 重算区域公式；theta/v_ext 区与事件数无关，仅 upcast 区随每卡
    // 事件数变化。need_upcast 是精度语义标志（A 存 float2 且需上转为 double）。
    bool need_upcast = false;
    std::vector<WorkspaceLayout> ws_layouts;

    // ---- batch API 上下文拥有的设备缓冲（按 plan 的字节数分配/复用）----
    std::vector<DevBuffer<ctComplex>> amp_tables;        // A 表（float2 档位按字节解释）
    std::vector<DevBuffer<unsigned char>> workspaces;    // theta/v_ext/upcast 临时
    std::vector<DevBuffer<double>> intensity_outs;       // 每卡强度输出 double[n_g]

    // 本次 batch 状态（只在本 runtime 内可见；不暴露给任何公共接口）。
    std::vector<ctComplex*> amp_ptrs;  // 每卡 A 表视图（供 computeBlockAmplitudes/reComputeAmps）
    // v2.2：fit runtime batch API 事件分块上限（0 = 不分块）。plan-backed fit
    // runtime = fit_plan.batch_api_max_events；旧无 plan fit runtime = spec.batch_size
    // (>0 才分块)；非 fit runtime = 0（行为不变：batch_size 超限仍抛错）。
    int batch_api_cap_events_ = 0;
    // batch API 批缓冲（amp_tables+workspaces+intensity_outs）容量高水位（仅
    // allocate_buffers 更新；供 fitBatchApiCachePeakBytesPerGpu 报告 device 0）。
    std::size_t batch_api_buf_peak_bytes_ = 0;
    BatchExecutionPlan base_plan;      // 构造期生成的零事件计划（lastPlan 的初始值）
    BatchExecutionPlan last_plan;      // 最近一次成功 batch 的执行计划
    bool batch_ready = false;

    // fit 上下文 resident 状态（供 recomputeResidentTheta 校验）。
    bool resident_ready = false;
    std::vector<int> resident_events_per_gpu;

    // ---- Phase 2A/通用 batch API ----
    RuntimeContext& ensure_batch_ctx();
    int effective_batch_api_chunk_cap() const;
    void evaluate_single(const MomentaBatch& momenta,
                         const std::vector<double>& params,
                         bool forward_only = false);
    void evaluate_single_device(const DeviceMomentaBatchView& momenta,
                                const std::vector<double>& params,
                                bool forward_only = false);
    void evaluate_single_impl(const MomentaBatch* host_momenta,
                              const DeviceMomentaBatchView* device_view,
                              const std::vector<double>& params,
                              bool forward_only);
    std::vector<double> current_intensity(const std::vector<double>& params);
    double* current_intensity_device(const std::vector<double>& params);
    DeviceIntensityView intensity_forward_only_device_impl(
        const MomentaBatch* host_momenta,
        const DeviceMomentaBatchView* device_view,
        const std::vector<double>& params);
    void evaluate(const MomentaBatch& momenta, const std::vector<double>& params,
                  bool forward_only = false);
    std::vector<double> intensity(const MomentaBatch& momenta,
                                  const std::vector<double>& params);
    std::vector<double> intensityForwardOnly(const MomentaBatch& momenta,
                                             const std::vector<double>& params);
    std::vector<double> intensity_impl(const MomentaBatch& momenta,
                                       const std::vector<double>& params,
                                       bool forward_only);
    std::vector<AmplitudeDerivativeBlock> derivative_blocks() const;

    // ---- Phase 2B Fit/Resident 接口 ----
    void evaluate_resident(const ResidentMomentaBatch& batch,
                           const std::vector<ctComplex*>& d_all_amplitudes);
    void evaluate_resident(const ResidentMomentaBatchView& batch,
                           const std::vector<ctComplex*>& d_all_amplitudes);
    void recompute_resident(const double* theta_dev,
                            const std::vector<ctComplex*>& d_all_amplitudes,
                            const std::vector<std::vector<int>>& events_offsets,
                            const std::vector<std::vector<int>>& amp_offsets);
    void evaluate_batch_amplitudes(const ResidentMomentaBatch& batch,
                                   const double* theta_dev,
                                   const std::vector<ctComplex*>& out_amplitudes);
    void evaluate_batch_amplitudes(const ResidentMomentaBatchView& batch,
                                   const double* theta_dev,
                                   const std::vector<ctComplex*>& out_amplitudes);
    RuntimeContext& scan_context();

    // ---- 内部辅助 ----
    void init_batch_state(const RuntimeSpec& spec_in);
    void init_fit_state(const RuntimeSpec& fit_spec);
    void validate_inputs(const MomentaBatch& momenta,
                         const std::vector<double>& params) const;
    void validate_plan(const BatchExecutionPlan& plan) const;
    void allocate_buffers(const BatchExecutionPlan& plan);
    std::vector<Vp4Table> build_vp4(const MomentaBatch& momenta,
                                    const std::vector<int>& events_per_gpu) const;
    std::vector<ctComplex> build_coupling_vector(const std::vector<double>& params) const;
    void reset_batch_state() noexcept;
    void release_device_state() noexcept;
};

void require_valid_decay_info(const DecayInfo& info, const char* who)
{
    if (info.isValid()) return;
    std::string msg = std::string(who) + ": invalid DecayInfo";
    const auto& errs = info.errors();
    if (!errs.empty()) msg += " (" + join_errors(errs) + ")";
    throw std::runtime_error(msg);
}

AmplitudeRuntime::Impl::Impl(std::shared_ptr<const AmpProgram> program_in,
                             const RuntimeSpec& spec_in)
    : program(std::move(program_in)), spec(spec_in)
{
    if (!program)
        throw std::runtime_error("AmplitudeRuntime: null AmpProgram");
    validate_program_layout(*program);
    // Phase 2C v2.1：env 在 runtime 构造时冻结一次（keep_slamp 仅取 env
    // CTPWA_KEEP_SLAMP；early release 另用 program 静态属性推导，见 evaluate_resident）。
    policy = executionPolicyFromEnv();
    if (spec.mode == RuntimeMode::FitResident)
        init_fit_state(spec);
    else
        init_batch_state(spec);
}

AmplitudeRuntime::Impl::Impl(std::shared_ptr<const AmpProgram> program_in,
                             int fit_n_gpus_in, int primary_dev_in)
    : Impl(std::move(program_in),
           normalize_fit_spec(RuntimeSpec{}, fit_n_gpus_in, primary_dev_in))
{
}

AmplitudeRuntime::Impl::Impl(std::shared_ptr<const AmpProgram> program_in,
                             int fit_n_gpus_in, int primary_dev_in,
                             const RuntimeSpec& fit_spec)
    : Impl(std::move(program_in),
           normalize_fit_spec(fit_spec, fit_n_gpus_in, primary_dev_in))
{
}

// Phase 2C：由 FitExecutionPlan 创建 Fit runtime：保存 plan 快照（fitPlan() 读回），
// 不重读 env/chunk、不修改 plan；上下文/精度/设备全部消费 plan.spec/resolved。
AmplitudeRuntime::Impl::Impl(std::shared_ptr<const AmpProgram> program_in,
                             const FitExecutionPlan& plan_in)
    : program(std::move(program_in)), policy(plan_in.policy), fit_plan(plan_in)
{
    if (!program)
        throw std::runtime_error("AmplitudeRuntime (fit plan): null AmpProgram");
    validate_program_layout(*program);
    fit_plan.validate();
    if (fit_plan.spec.mode != RuntimeMode::FitResident)
        throw std::runtime_error(
            "AmplitudeRuntime (fit plan): plan.spec.mode must be fit_resident");
    if (fit_plan.n_amplitudes != program->nAmplitudes() ||
        fit_plan.n_polar != program->nPolarizations() ||
        fit_plan.n_theta != program->nTheta())
        throw std::runtime_error(
            "AmplitudeRuntime (fit plan): plan model dimensions disagree with "
            "AmpProgram (nAmplitudes/nPolar/nTheta)");
    init_fit_state(fit_plan.spec);
    if (resolved.is_cuda != fit_plan.resolved.is_cuda ||
        resolved.device != fit_plan.resolved.device ||
        resolved.n_gpus != fit_plan.resolved.n_gpus ||
        resolved.float_amps != fit_plan.resolved.float_amps ||
        resolved.d_f_float != fit_plan.resolved.d_f_float ||
        resolved.precision != fit_plan.resolved.precision)
        throw std::runtime_error(
            "AmplitudeRuntime (fit plan): plan.resolved disagrees with "
            "resolveRuntimeSpec(plan.spec)");
    has_fit_plan = true;
}

void AmplitudeRuntime::Impl::init_batch_state(const RuntimeSpec& spec_in)
{
    if (spec_in.mode == RuntimeMode::FitResident)
        throw std::runtime_error(
            "AmplitudeRuntime: mode=fit_resident requires RuntimeBuilder::makeFitRuntime "
            "(batch/toymc runtime only supports mode=batch/toymc)");
    spec = spec_in;
    // 1) 解析运行期档位（不可执行组合 → std::runtime_error，不静默 fallback）。
    resolved = resolveRuntimeSpec(spec);
    // Batch/ToyMC API 仅支持单设备（resolve 已校验，这里再兜一层防御）。
    if (resolved.n_gpus != 1 || resolved.device != 0 ||
        spec.n_gpus != 1 || spec.device != 0)
        throw std::runtime_error(
            "AmplitudeRuntime: batch/toymc mode requires n_gpus=1, device=0");
    if (!resolved.is_cuda && ctIsFloatComplex)
        throw std::runtime_error(
            "AmplitudeRuntime: CPU runtime requires double complex build");

    batch_plan_spec = spec;
    batch_plan_resolved = resolved;
    fit_mode = false;
    fit_n_gpus = 1;
    fit_primary_dev = 0;
    has_fit_plan = false;
    fit_plan = FitExecutionPlan{};
    fit_sl_peak_bytes.clear();
    batch_api_cap_events_ = 0;  // 非 fit runtime：不分块（batch_size 超限仍抛）
    batch_api_buf_peak_bytes_ = 0;

    // 2) 独立 1-GPU batch API 上下文。
    batch_ctx = std::make_unique<RuntimeContext>(*program, batch_plan_resolved, 1, 0,
                                                 policy);

    need_upcast = batch_plan_resolved.float_amps && !ctIsFloatComplex;

    // 3) 初始 lastPlan = 零事件计划（带 spec/resolved；未调用 evaluate 前也可读）。
    base_plan =
        buildBatchExecutionPlan(batch_plan_spec, program->profile(), program->nPolarizations(), 0);
    validate_plan(base_plan);
    last_plan = base_plan;
    ws_layouts = base_plan.workspace_layouts_per_gpu;
}

// Phase 2B/2C Fit runtime：
//   * spec()/resolvedSpec() 反映 fit 口径（device/n_gpus 来自 spec；精度经
//     resolveRuntimeSpec，含 double .so 的 precision=float 全 float 档）；
//   * 仍保留独立 1-GPU batch API 上下文与 lastPlan（batch 计划口径）；
//   * fit 上下文按 n_gpus 建表，供 resident 物化/∂A/ampCalc()；batch-scan 上下文懒建。
void AmplitudeRuntime::Impl::init_fit_state(const RuntimeSpec& fit_spec_ref)
{
    RuntimeSpec norm = fit_spec_ref;
    norm.mode = RuntimeMode::FitResident;
    if (norm.n_gpus < 1)
        throw std::runtime_error(
            "AmplitudeRuntime (fit): n_gpus must be >= 1 (got " +
            std::to_string(norm.n_gpus) + ")");
    if (norm.device < 0 || norm.device >= norm.n_gpus)
        throw std::runtime_error(
            "AmplitudeRuntime (fit): primary_dev must be in [0, n_gpus) (got " +
            std::to_string(norm.device) + ", n_gpus=" +
            std::to_string(norm.n_gpus) + ")");
    if (norm.batch_size < 0)
        throw std::runtime_error(
            "AmplitudeRuntime (fit): batch_size must be >= 0 (got " +
            std::to_string(norm.batch_size) + ")");
    spec = norm;
    resolved = resolveRuntimeSpec(spec);
    fit_mode = true;
    fit_n_gpus = spec.n_gpus;
    fit_primary_dev = spec.device;

    // batch API 计划口径（1 GPU, device 0）：A 存储/upcast 必须与 fit 一致。
    batch_plan_spec = make_fit_batch_plan_spec(spec, resolved);
    batch_plan_resolved = resolveRuntimeSpec(batch_plan_spec);
    if (batch_plan_resolved.is_cuda != resolved.is_cuda ||
        batch_plan_resolved.float_amps != resolved.float_amps)
        throw std::runtime_error(
            "AmplitudeRuntime (fit): internal batch plan precision mismatch with fit spec");

    // 上下文：fit 上下文立即创建（resident/∂A/ampCalc）；batch API 上下文
    // （1 GPU, θ 源 device 0）**懒建**（ensure_batch_ctx；首次 batch API 调用才建，
    // 否则 fit runtime 构造期会多占一份 AmpCalc/cas 持久 metadata/aux）。
    // 懒建时使用 fit resolved 的精度档（含 double .so 全 float 档的 dF_float，
    // 与旧 getIntensity 的临时 AmpCalc 设置一致）；其 A 布局与
    // batch_plan_resolved（hybrid 表达）一致。
    fit_ctx = std::make_unique<RuntimeContext>(*program, resolved, fit_n_gpus,
                                               fit_primary_dev, policy);
    need_upcast = batch_plan_resolved.float_amps && !ctIsFloatComplex;
    fit_sl_peak_bytes.assign(static_cast<std::size_t>(fit_n_gpus), 0);
    batch_api_buf_peak_bytes_ = 0;
    // batch API 事件分块上限：
    //   * plan-backed fit runtime（fit_plan 已构建）：= fit_plan.batch_api_max_events；
    //   * 旧无 plan fit runtime：spec.batch_size > 0 时按它分块，否则 0=不分块。
    if (fit_plan.n_gpus > 0) {
        batch_api_cap_events_ = fit_plan.batch_api_max_events;
    } else if (spec.batch_size > 0) {
        batch_api_cap_events_ = static_cast<int>(
            std::min<int64_t>(spec.batch_size, std::numeric_limits<int>::max()));
    } else {
        batch_api_cap_events_ = 0;
    }

    // 初始 lastPlan = batch API 的零事件计划（fit 口径的 spec/resolved 留在
    // spec()/resolvedSpec()；lastPlan 是 batch API 计划快照）。
    base_plan =
        buildBatchExecutionPlan(batch_plan_spec, program->profile(), program->nPolarizations(), 0);
    validate_plan(base_plan);
    last_plan = base_plan;
    ws_layouts = base_plan.workspace_layouts_per_gpu;
}

AmplitudeRuntime::Impl::~Impl()
{
    release_device_state();
}

void AmplitudeRuntime::Impl::release_device_state() noexcept
{
    // 先探测 CUDA/CPU 上下文是否仍可用：进程退出 GC 阶段 CUDA 上下文可能已销毁，
    // 此时裸 free 会段错误（见 AmpCasDecay::~AmpCasDecay 注释）。这里只负责本 Impl
    // 的 batch API 缓冲；各 RuntimeContext（batch/fit/scan）的 AmpCalc/cas 由成员
    // 析构（RuntimeContext::~RuntimeContext）释放。正常析构（测试/对象销毁）释放
    // 全部设备缓冲，避免多 runtime 反复创建造成泄漏。
    bool context_ok = false;
    int saved_dev = 0;
    if (cudaGetDevice(&saved_dev) == cudaSuccess) {
        if (cudaFree(nullptr) == cudaSuccess) {
            context_ok = true;
        } else {
            (void)cudaGetLastError();
        }
    } else {
        (void)cudaGetLastError();
    }

    if (context_ok) {
        for (auto& b : amp_tables) b.reset();
        for (auto& b : workspaces) b.reset();
        for (auto& b : intensity_outs) b.reset();
        amp_ptrs.clear();
        if (saved_dev >= 0) ctpwa::ensure_device(saved_dev);
    } else {
        // 上下文已销毁：只丢指针，不 free（驱动统一回收）；AmpCalc 内部行为与
        // analysis 的既有析构一致（无显式 release）。
        for (auto& b : amp_tables) b.disarm();
        for (auto& b : workspaces) b.disarm();
        for (auto& b : intensity_outs) b.disarm();
        amp_ptrs.clear();
    }
    batch_ready = false;
    resident_ready = false;
}

void AmplitudeRuntime::Impl::reset_batch_state() noexcept
{
    // 异常后整体失效：释放本次 batch 的设备缓冲（下一轮重新分配/物化），清空
    // amp 视图与 lastPlan（回到零事件基座），不留半新半旧的 A 表。
    for (auto& b : amp_tables) b.reset();
    for (auto& b : workspaces) b.reset();
    for (auto& b : intensity_outs) b.reset();
    amp_ptrs.clear();
    last_plan = base_plan;
    ws_layouts = base_plan.workspace_layouts_per_gpu;
    batch_ready = false;
}

void AmplitudeRuntime::Impl::validate_inputs(const MomentaBatch& momenta,
                                             const std::vector<double>& params) const
{
    if (!momenta.valid())
        throw std::runtime_error(
            "AmplitudeRuntime: invalid MomentaBatch (n_events=" +
            std::to_string(momenta.n_events) + ", n_final=" +
            std::to_string(momenta.n_final) + ", data.size=" +
            std::to_string(momenta.data.size()) + ")");
    const int expected_final = static_cast<int>(program->finalStateOrder().size());
    if (momenta.n_events > 0) {
        if (momenta.n_final != expected_final)
            throw std::runtime_error(
                "AmplitudeRuntime: momenta n_final (" + std::to_string(momenta.n_final) +
                ") != model final-state count (" + std::to_string(expected_final) +
                "; order = " + (program->finalStateOrder().empty()
                                    ? std::string("<empty>")
                                    : program->finalStateOrder()[0]) +
                ", ...)");
    } else if (momenta.n_final != 0 && momenta.n_final != expected_final) {
        // 空 batch 允许 n_final=0（空嵌套 list 经绑定得到）或与模型一致的 n_final。
        throw std::runtime_error(
            "AmplitudeRuntime: empty batch n_final (" + std::to_string(momenta.n_final) +
            ") must be 0 or model final-state count (" + std::to_string(expected_final) + ")");
    }
    const std::size_t expected_params =
        2 * static_cast<std::size_t>(program->nVector()) +
        static_cast<std::size_t>(program->nTheta());
    if (params.size() != expected_params)
        throw std::runtime_error(
            "AmplitudeRuntime: params size (" + std::to_string(params.size()) +
            ") != 2*nVector + nTheta (" + std::to_string(expected_params) + "; nVector=" +
            std::to_string(program->nVector()) + ", nTheta=" +
            std::to_string(program->nTheta()) + ")");
}

void AmplitudeRuntime::Impl::validate_plan(const BatchExecutionPlan& plan) const
{
    const int n_events = plan.n_events;
    // batch API 计划按 batch_plan_resolved 校验；普通 runtime 与 resolved 相同；
    // fit runtime 的 batch 计划为 1 GPU（lastPlan 快照即该口径）。
    const int n_gpus = batch_plan_resolved.n_gpus;
    const int n_amps = program->nAmplitudes();
    const int n_polar = program->nPolarizations();
    const int n_theta = program->nTheta();
    const int expected_elem = batch_plan_resolved.float_amps
                                  ? static_cast<int>(sizeof(float2))
                                  : static_cast<int>(sizeof(ctComplex));

    if (plan.n_gpus != n_gpus)
        throw std::runtime_error(
            "AmplitudeRuntime: plan n_gpus (" + std::to_string(plan.n_gpus) +
            ") != resolved n_gpus (" + std::to_string(n_gpus) + ")");
    if (plan.n_amplitudes != n_amps)
        throw std::runtime_error(
            "AmplitudeRuntime: plan n_amplitudes (" + std::to_string(plan.n_amplitudes) +
            ") != program nAmplitudes (" + std::to_string(n_amps) + ")");
    if (plan.n_polar != n_polar)
        throw std::runtime_error(
            "AmplitudeRuntime: plan n_polar (" + std::to_string(plan.n_polar) +
            ") != program nPolarizations (" + std::to_string(n_polar) + ")");
    if (plan.n_theta != n_theta)
        throw std::runtime_error(
            "AmplitudeRuntime: plan n_theta (" + std::to_string(plan.n_theta) +
            ") != program nTheta (" + std::to_string(n_theta) + ")");
    if (plan.amp_elem_bytes != expected_elem)
        throw std::runtime_error(
            "AmplitudeRuntime: plan amp_elem_bytes (" + std::to_string(plan.amp_elem_bytes) +
            ") != expected (" + std::to_string(expected_elem) + ") for resolved precision '" +
            batch_plan_resolved.precision + "'");
    if (plan.resolved.is_cuda != batch_plan_resolved.is_cuda ||
        plan.resolved.device != batch_plan_resolved.device ||
        plan.resolved.n_gpus != batch_plan_resolved.n_gpus ||
        plan.resolved.float_amps != batch_plan_resolved.float_amps ||
        plan.resolved.d_f_float != batch_plan_resolved.d_f_float ||
        plan.resolved.precision != batch_plan_resolved.precision)
        throw std::runtime_error(
            "AmplitudeRuntime: plan resolved spec mismatch with runtime resolved spec");

    const std::size_t ng = static_cast<std::size_t>(n_gpus);
    if (plan.events_per_gpu.size() != ng || plan.events_offsets.size() != ng ||
        plan.amp_offsets.size() != ng || plan.amp_bytes_per_gpu.size() != ng ||
        plan.intensity_bytes_per_gpu.size() != ng ||
        plan.workspace_layouts_per_gpu.size() != ng ||
        plan.workspace_bytes_per_gpu.size() != ng)
        throw std::runtime_error(
            "AmplitudeRuntime: plan per-GPU vector sizes do not match n_gpus=" +
            std::to_string(n_gpus));

    long long sum_events = 0;
    std::size_t sum_amp_bytes = 0;
    std::size_t sum_intensity_bytes = 0;
    std::size_t sum_workspace_bytes = 0;
    for (int g = 0; g < n_gpus; ++g) {
        const std::size_t gi = static_cast<std::size_t>(g);
        const int n_g = plan.events_per_gpu[gi];
        if (n_g < 0)
            throw std::runtime_error("AmplitudeRuntime: plan events_per_gpu[" +
                                     std::to_string(g) + "] is negative");
        sum_events += n_g;

        const auto& ev_off = plan.events_offsets[gi];
        if (ev_off.size() != 2 || ev_off[0] != 0 || ev_off[1] != n_g)
            throw std::runtime_error(
                "AmplitudeRuntime: plan events_offsets[" + std::to_string(g) +
                "] must be [0, " + std::to_string(n_g) + "]");
        const auto& amp_off = plan.amp_offsets[gi];
        if (n_g > 0) {
            const long long expected_amp_cols =
                static_cast<long long>(n_g) * n_polar * n_amps;
            if (amp_off.size() != 2 || amp_off[0] != 0 ||
                static_cast<long long>(amp_off[1]) != expected_amp_cols)
                throw std::runtime_error(
                    "AmplitudeRuntime: plan amp_offsets[" + std::to_string(g) +
                    "] must be [0, " + std::to_string(expected_amp_cols) + "]");
        } else if (!amp_off.empty() &&
                   (amp_off.size() != 2 || amp_off[0] != 0 || amp_off[1] != 0)) {
            throw std::runtime_error(
                "AmplitudeRuntime: empty-batch plan amp_offsets[" + std::to_string(g) +
                "] must be empty or [0, 0]");
        }

        const std::size_t need_amp_bytes =
            amp_off.empty() ? 0 : static_cast<std::size_t>(amp_off.back()) *
                                     static_cast<std::size_t>(expected_elem);
        if (plan.amp_bytes_per_gpu[gi] < need_amp_bytes)
            throw std::runtime_error(
                "AmplitudeRuntime: plan amp_bytes_per_gpu[" + std::to_string(g) + "]=" +
                std::to_string(plan.amp_bytes_per_gpu[gi]) + " < required " +
                std::to_string(need_amp_bytes));
        const std::size_t need_intensity_bytes =
            static_cast<std::size_t>(n_g) * sizeof(double);
        if (plan.intensity_bytes_per_gpu[gi] < need_intensity_bytes)
            throw std::runtime_error(
                "AmplitudeRuntime: plan intensity_bytes_per_gpu[" + std::to_string(g) + "]=" +
                std::to_string(plan.intensity_bytes_per_gpu[gi]) + " < required " +
                std::to_string(need_intensity_bytes));

        // workspace 布局只校验计划字段自洽（offset 单调且落在 total 内、total 与
        // 预算一致），不重算区域尺寸/offset 公式：唯一计算在 ExecutionPlan.cu，
        // runtime 直接消费 plan.workspace_layouts_per_gpu。
        const WorkspaceLayout& layout = plan.workspace_layouts_per_gpu[gi];
        if (layout.theta_off > layout.v_ext_off ||
            layout.v_ext_off > layout.upcast_off ||
            layout.upcast_off > layout.total)
            throw std::runtime_error(
                "AmplitudeRuntime: plan workspace_layouts_per_gpu[" + std::to_string(g) +
                "] offsets are not monotonic within total (theta_off=" +
                std::to_string(layout.theta_off) + ", v_ext_off=" +
                std::to_string(layout.v_ext_off) + ", upcast_off=" +
                std::to_string(layout.upcast_off) + ", total=" +
                std::to_string(layout.total) + ")");
        if (layout.total != plan.workspace_bytes_per_gpu[gi])
            throw std::runtime_error(
                "AmplitudeRuntime: plan workspace_bytes_per_gpu[" + std::to_string(g) +
                "]=" + std::to_string(plan.workspace_bytes_per_gpu[gi]) +
                " != workspace_layouts_per_gpu[" + std::to_string(g) + "].total=" +
                std::to_string(layout.total));

        sum_amp_bytes += plan.amp_bytes_per_gpu[gi];
        sum_intensity_bytes += plan.intensity_bytes_per_gpu[gi];
        sum_workspace_bytes += plan.workspace_bytes_per_gpu[gi];
    }
    if (sum_events != static_cast<long long>(n_events))
        throw std::runtime_error(
            "AmplitudeRuntime: Σ events_per_gpu (" + std::to_string(sum_events) +
            ") != plan n_events (" + std::to_string(n_events) + ")");
    if (plan.amp_table_bytes != sum_amp_bytes)
        throw std::runtime_error(
            "AmplitudeRuntime: plan amp_table_bytes (" +
            std::to_string(plan.amp_table_bytes) + ") != Σ amp_bytes_per_gpu (" +
            std::to_string(sum_amp_bytes) + ")");
    if (plan.intensity_bytes != sum_intensity_bytes)
        throw std::runtime_error(
            "AmplitudeRuntime: plan intensity_bytes (" +
            std::to_string(plan.intensity_bytes) + ") != Σ intensity_bytes_per_gpu (" +
            std::to_string(sum_intensity_bytes) + ")");
    if (plan.workspace_bytes != sum_workspace_bytes)
        throw std::runtime_error(
            "AmplitudeRuntime: plan workspace_bytes (" +
            std::to_string(plan.workspace_bytes) + ") != Σ workspace_bytes_per_gpu (" +
            std::to_string(sum_workspace_bytes) + ")");
}

void AmplitudeRuntime::Impl::allocate_buffers(const BatchExecutionPlan& plan)
{
    const std::size_t ng = static_cast<std::size_t>(plan.n_gpus);
    if (amp_tables.size() != ng) amp_tables.resize(ng);
    if (workspaces.size() != ng) workspaces.resize(ng);
    if (intensity_outs.size() != ng) intensity_outs.resize(ng);
    // 布局直接取自计划（validate_plan 已校验其自洽）；runtime 不另算区域公式。
    ws_layouts = plan.workspace_layouts_per_gpu;

    for (int g = 0; g < plan.n_gpus; ++g) {
        const std::size_t gi = static_cast<std::size_t>(g);
        ctpwa::ensure_device(g);

        const std::size_t amp_bytes = plan.amp_bytes_per_gpu[gi];
        if (amp_bytes > 0) {
            // 容量足够则复用（不缩小），避免每次 batch 重新 cudaMalloc。
            if (!amp_tables[gi] || amp_tables[gi].device() != g ||
                amp_tables[gi].bytes() < amp_bytes) {
                amp_tables[gi].allocate_bytes(g, amp_bytes);
                if (!amp_tables[gi])
                    throw std::runtime_error(
                        "AmplitudeRuntime: A table allocation failed on gpu " +
                        std::to_string(g) + " (" + std::to_string(amp_bytes) + " bytes)");
            }
        } else {
            amp_tables[gi].reset();
        }

        // 直接按计划给出的 workspace 预算分配（不再用 max 兜底/重算布局）。
        const std::size_t ws_bytes = plan.workspace_bytes_per_gpu[gi];
        if (ws_bytes > 0) {
            if (!workspaces[gi] || workspaces[gi].device() != g ||
                workspaces[gi].bytes() < ws_bytes) {
                workspaces[gi].allocate_bytes(g, ws_bytes);
                if (!workspaces[gi])
                    throw std::runtime_error(
                        "AmplitudeRuntime: workspace allocation failed on gpu " +
                        std::to_string(g) + " (" + std::to_string(ws_bytes) + " bytes)");
            }
        } else {
            workspaces[gi].reset();
        }

        const std::size_t out_bytes = plan.intensity_bytes_per_gpu[gi];
        if (out_bytes > 0) {
            if (!intensity_outs[gi] || intensity_outs[gi].device() != g ||
                intensity_outs[gi].bytes() < out_bytes) {
                intensity_outs[gi].allocate_bytes(g, out_bytes);
                if (!intensity_outs[gi])
                    throw std::runtime_error(
                        "AmplitudeRuntime: intensity output allocation failed on gpu " +
                        std::to_string(g) + " (" + std::to_string(out_bytes) + " bytes)");
            }
        } else {
            intensity_outs[gi].reset();
        }
    }
    // v2.2：记录 batch API 批缓冲（A + workspace + intensity 输出）当前容量高水位，
    // 供 fitBatchApiCachePeakBytesPerGpu() 报告（fit runtime 仅 device 0）。
    std::size_t buf_total = 0;
    for (std::size_t gi = 0; gi < amp_tables.size(); ++gi) {
        buf_total += amp_tables[gi].bytes();
        if (gi < workspaces.size()) buf_total += workspaces[gi].bytes();
        if (gi < intensity_outs.size()) buf_total += intensity_outs[gi].bytes();
    }
    if (buf_total > batch_api_buf_peak_bytes_)
        batch_api_buf_peak_bytes_ = buf_total;
}

std::vector<Vp4Table> AmplitudeRuntime::Impl::build_vp4(
    const MomentaBatch& momenta, const std::vector<int>& events_per_gpu) const
{
    const auto& order = program->finalStateOrder();
    const std::size_t n_final = order.size();
    const std::size_t n_gpus = events_per_gpu.size();
    std::vector<Vp4Table> vp4(n_gpus);
    long long ev_off = 0;
    for (std::size_t g = 0; g < n_gpus; ++g) {
        const int n_g = events_per_gpu[g];
        for (std::size_t a = 0; a < n_final; ++a) {
            auto& vec = vp4[g][order[a]];
            vec.resize(static_cast<std::size_t>(n_g));
            for (int e = 0; e < n_g; ++e) {
                const double* p =
                    momenta.data.data() +
                    ((static_cast<std::size_t>(ev_off + e) * n_final + a) * 4);
                vec[static_cast<std::size_t>(e)] =
                    LorentzVector(p[0], p[1], p[2], p[3]);
            }
        }
        ev_off += n_g;
    }
    return vp4;
}

std::vector<ctComplex>
AmplitudeRuntime::Impl::build_coupling_vector(const std::vector<double>& params) const
{
    // 与 multiplicativeCouplingKernel 完全等价的 host 公式：
    //   nch = n_free - n_step_free (= n_chain_free)
    //   v[a] = ratio[a] * p[chain[a]] * Π_{s ∈ amp_step_params[a]} p[nch + s]
    // 其中 p = [Re(v_free) (n_free), Im(v_free) (n_free), θ...]。
    const CouplingMatrixResult& cm = program->parameterPlan().coupling.matrix;
    const int n_free = cm.n_free;
    const int nch = cm.n_chain_free;
    std::vector<ctComplex> v(static_cast<std::size_t>(cm.n_amps));
    for (int a = 0; a < cm.n_amps; ++a) {
        const int c = cm.amp_chain[static_cast<std::size_t>(a)];
        const double ratio = cm.amp_chain_ratio[static_cast<std::size_t>(a)];
        double re = params[static_cast<std::size_t>(c)] * ratio;
        double im = params[static_cast<std::size_t>(n_free + c)] * ratio;
        for (int s_idx : cm.amp_step_params[static_cast<std::size_t>(a)]) {
            const int s = nch + s_idx;
            const double sr = params[static_cast<std::size_t>(s)];
            const double si = params[static_cast<std::size_t>(n_free + s)];
            const double new_re = re * sr - im * si;
            const double new_im = re * si + im * sr;
            re = new_re;
            im = new_im;
        }
        v[static_cast<std::size_t>(a)] = ctMake(re, im);
    }
    return v;
}

RuntimeContext& AmplitudeRuntime::Impl::ensure_batch_ctx()
{
    // fit runtime：batch API 上下文懒建（首次 batch API 调用才创建；未调用时
    // batch_ctx==nullptr，不占 AmpCalc/cas 持久 metadata/aux）。非 fit runtime 在
    // init_batch_state 已立即创建，这里直接返回。
    if (!batch_ctx)
        batch_ctx = std::make_unique<RuntimeContext>(*program, resolved, 1, 0, policy);
    return *batch_ctx;
}

int AmplitudeRuntime::Impl::effective_batch_api_chunk_cap() const
{
    // 仅 fit runtime 做 batch API 事件分块；非 fit runtime 恒 0（行为不变：
    // batch_plan_spec.batch_size 超限仍由 evaluate_single 显式抛错）。
    if (!fit_mode || batch_api_cap_events_ <= 0) return 0;
    int cap = batch_api_cap_events_;
    // 兼容调用方在 fit RuntimeSpec 显式给的 batch_size：分块不超过它，避免
    // buildBatchExecutionPlan 的 batch_size 上限报错。
    if (batch_plan_spec.batch_size > 0)
        cap = static_cast<int>(
            std::min<int64_t>(cap, batch_plan_spec.batch_size));
    return std::max(0, cap);
}

void AmplitudeRuntime::Impl::evaluate(const MomentaBatch& momenta,
                                      const std::vector<double>& params,
                                      bool forward_only)
{
    const int n_events = momenta.n_events;
    const int cap = effective_batch_api_chunk_cap();
    if (cap > 0 && n_events > cap) {
        // 完整输入先校验（非法输入不触碰任何状态），再按 cap 顺序分块执行。
        validate_inputs(momenta, params);
        try {
            for (int off = 0; off < n_events; off += cap) {
                const int nch = std::min(cap, n_events - off);
                const MomentaBatch sub = slice_momenta_batch(momenta, off, nch);
                evaluate_single(sub, params, forward_only);
            }
            // 状态语义：last_plan / amp_ptrs / amp_tables 为最后一块。
            ctpwa::ensure_device(batch_ctx ? batch_ctx->theta_dev : 0);
            return;
        } catch (...) {
            reset_batch_state();
            throw;
        }
    }
    evaluate_single(momenta, params, forward_only);
}

void AmplitudeRuntime::Impl::evaluate_single(const MomentaBatch& momenta,
                                             const std::vector<double>& params,
                                             bool forward_only)
{
    evaluate_single_impl(&momenta, nullptr, params, forward_only);
}

void AmplitudeRuntime::Impl::evaluate_single_device(
    const DeviceMomentaBatchView& momenta, const std::vector<double>& params,
    bool forward_only)
{
    evaluate_single_impl(nullptr, &momenta, params, forward_only);
}

void AmplitudeRuntime::Impl::evaluate_single_impl(
    const MomentaBatch* host_momenta,
    const DeviceMomentaBatchView* device_view,
    const std::vector<double>& params,
    bool forward_only)
{
    // 输入校验在改任何状态之前完成：非法输入不破坏已有 batch 状态。
    int n_events = 0;
    if (host_momenta) {
        validate_inputs(*host_momenta, params);
        n_events = host_momenta->n_events;
    } else {
        if (!device_view)
            throw std::runtime_error(
                "AmplitudeRuntime: device momenta view is null");
        if (device_view->n_events > 0 && !device_view->data)
            throw std::runtime_error(
                "AmplitudeRuntime: device momenta view has null data");
        if (device_view->device != 0)
            throw std::runtime_error(
                "AmplitudeRuntime: device momenta view only supports device 0 (got " +
                std::to_string(device_view->device) + ")");
        if (device_view->n_events < 0)
            throw std::runtime_error(
                "AmplitudeRuntime: device momenta n_events must be >= 0");
        const int expected_final = static_cast<int>(program->finalStateOrder().size());
        if (device_view->n_events > 0 && device_view->n_final != expected_final)
            throw std::runtime_error(
                "AmplitudeRuntime: device momenta n_final (" +
                std::to_string(device_view->n_final) +
                ") != model final-state count (" + std::to_string(expected_final) + ")");
        if (device_view->n_events == 0 &&
            device_view->n_final != 0 && device_view->n_final != expected_final)
            throw std::runtime_error(
                "AmplitudeRuntime: empty device batch n_final (" +
                std::to_string(device_view->n_final) +
                ") must be 0 or model final-state count (" +
                std::to_string(expected_final) + ")");
        const std::size_t expected_params =
            2 * static_cast<std::size_t>(program->nVector()) +
            static_cast<std::size_t>(program->nTheta());
        if (params.size() != expected_params)
            throw std::runtime_error(
                "AmplitudeRuntime: params size (" + std::to_string(params.size()) +
                ") != 2*nVector + nTheta (" + std::to_string(expected_params) + ")");
        n_events = device_view->n_events;
    }
    if (batch_plan_spec.batch_size > 0 &&
        static_cast<int64_t>(n_events) > batch_plan_spec.batch_size)
        throw std::runtime_error(
            "AmplitudeRuntime: batch has " + std::to_string(n_events) +
            " events, exceeding RuntimeSpec.batch_size=" +
            std::to_string(batch_plan_spec.batch_size) +
            " (Phase 2A does not split batches internally)");

    BatchExecutionPlan plan = buildBatchExecutionPlan(
        batch_plan_spec, program->profile(), program->nPolarizations(), n_events);
    validate_plan(plan);
    if (!host_momenta && plan.n_gpus != 1)
        throw std::runtime_error(
            "AmplitudeRuntime: device momenta path requires single GPU batch context");

    if (n_events == 0) {
        // 空 batch：不启动任何 kernel（0 事件下 computeSLAmps/getAmps 的边界不可靠）；
        // 仅提交零事件计划，intensity 返回空 vector。
        last_plan = std::move(plan);
        ws_layouts = last_plan.workspace_layouts_per_gpu;
        amp_ptrs.clear();
        batch_ready = false;
        return;
    }

    try {
        // fit runtime 懒建 batch API 上下文；非 fit runtime 恒已有。
        (void)ensure_batch_ctx();
        // 本次 batch 的 momenta / 事件数与上一轮无关：先清掉 AmpCalc 中按“首批 batch”
        // 懒分配的批次相关表（d_dF / d_prop6 / d_kin / d_static 及 ready 标志），
        // 保留 block/slot/模板/cas/JIT 计划；否则第二次 evaluate 的 reComputeAmps
        // 会复用陈旧运动学表或按旧 nEv 分配的缓冲（越界/数值错误）。
        batch_ctx->amp_calc.invalidateBatchCaches();
        allocate_buffers(plan);

        amp_ptrs.assign(static_cast<std::size_t>(plan.n_gpus), nullptr);
        for (int g = 0; g < plan.n_gpus; ++g)
            amp_ptrs[static_cast<std::size_t>(g)] =
                amp_tables[static_cast<std::size_t>(g)].data();

        // 1) host 输入时组装 per-GPU 四动量表（键集合 = finalStateOrder；列序即
        //    MomentaBatch 列序）。device 输入已由调用方上传，不重复 H2D。
        std::vector<Vp4Table> vp4;
        if (host_momenta)
            vp4 = build_vp4(*host_momenta, plan.events_per_gpu);

        // 2) 逐 chain program 物化 SL 振幅（computeSLAmps 会按本次事件数重建表；
        //    同一 cas 可被多次 evaluate 复用）。device 输入走设备端展开。
        if (host_momenta) {
            for (auto& cas : batch_ctx->cas_per_chain)
                cas->computeSLAmps(vp4);
        } else {
            DeviceFinalMomentaView dv;
            dv.data = device_view->data;
            dv.n_events = device_view->n_events;
            dv.n_final = device_view->n_final;
            dv.device = device_view->device;
            dv.final_state_order = program->finalStateOrder();
            for (auto& cas : batch_ctx->cas_per_chain)
                cas->computeSLAmpsFromDevice(dv);
        }

        // 3) 校验 block↔chain cas 一致（forward-only 也做，避免静默错块）
        const auto& blocks = program->blocks();
        for (std::size_t bi = 0; bi < blocks.size(); ++bi) {
            const AmpProgramBlock& blk = blocks[bi];
            const int cpi = blk.chain_program_index;
            if (cpi < 0 ||
                cpi >= static_cast<int>(batch_ctx->cas_per_chain.size()) ||
                batch_ctx->amp_calc.blockCas(bi) !=
                    batch_ctx->cas_per_chain[static_cast<std::size_t>(cpi)])
                throw std::runtime_error(
                    "AmplitudeRuntime::evaluate: block " + std::to_string(bi) +
                    " cas mismatch with chain program " + std::to_string(cpi));
        }
        auto compute_initial_blocks = [&]() {
            for (std::size_t bi = 0; bi < blocks.size(); ++bi)
                batch_ctx->amp_calc.computeBlockAmplitudes(
                    bi, amp_ptrs, plan.events_offsets, plan.amp_offsets,
                    plan.n_amplitudes, batch_ctx->float_amps);
        };
        auto upload_theta = [&]() -> double* {
            const int primary = batch_ctx->theta_dev;
            const int g = primary;  // batch API 上下文恒 1 GPU（device 0）
            const double* host_theta =
                params.data() + static_cast<std::size_t>(2 * program->nVector());
            unsigned char* ws = workspaces[static_cast<std::size_t>(g)].data();
            if (!ws)
                throw std::runtime_error("AmplitudeRuntime: workspace not allocated");
            double* d_theta = reinterpret_cast<double*>(
                ws + ws_layouts[static_cast<std::size_t>(g)].theta_off);
            ctpwa::ensure_device(g);
            check_cuda(cudaMemcpy(d_theta, host_theta,
                                  static_cast<std::size_t>(plan.n_theta) * sizeof(double),
                                  cudaMemcpyHostToDevice),
                       "AmplitudeRuntime: copy theta H2D");
            return d_theta;
        };

        if (forward_only) {
            if (plan.n_theta > 0) {
                // 任意 θ 的 forward-only：先更新参数，再用 value kernel 只算 A 值；
                // 不分配/不写 d_dF、不跑 AD kernel（ToyMC 默认路径）。
                double* d_theta = upload_theta();
                batch_ctx->amp_calc.reComputeAmpsValueOnly(
                    amp_ptrs, d_theta, plan.n_amplitudes,
                    plan.events_offsets, plan.amp_offsets,
                    batch_ctx->theta_dev, batch_ctx->float_amps);
            } else {
                compute_initial_blocks();
            }
        } else {
            // 3) 初值 A（fit/NLL/Hessian 参考路径保持原顺序）。
            compute_initial_blocks();
            // 4) 有自由 theta：重算 A 并生成 ∂A/∂θ 表（原路径不变）。
            if (plan.n_theta > 0) {
                double* d_theta = upload_theta();
                batch_ctx->amp_calc.reComputeAmps(amp_ptrs, d_theta, plan.n_amplitudes,
                                                  plan.events_offsets, plan.amp_offsets,
                                                  static_cast<std::size_t>(plan.n_polar),
                                                  batch_ctx->theta_dev);
            }
        }

        ctpwa::ensure_device(batch_ctx->theta_dev);
        last_plan = std::move(plan);
        batch_ready = true;
    } catch (...) {
        // 任一步失败：不保留半新半旧的 A/workspace/lastPlan，重置后重抛。
        reset_batch_state();
        throw;
    }
}

std::vector<double> AmplitudeRuntime::Impl::current_intensity(
    const std::vector<double>& params)
{
    if (!batch_ready)
        throw std::runtime_error(
            "AmplitudeRuntime: internal error: batch not ready after evaluate");
    // 1) host 重建扩展耦合向量 v_ext（与 multiplicativeCouplingKernel 等价）。
    const std::vector<ctComplex> v_host = build_coupling_vector(params);
    const BatchExecutionPlan& plan = last_plan;
    std::vector<double> out(static_cast<std::size_t>(plan.n_events), 0.0);
    int ev_off = 0;
    for (int g = 0; g < plan.n_gpus; ++g) {
        const std::size_t gi = static_cast<std::size_t>(g);
        const int n_g = plan.events_per_gpu[gi];
        ctpwa::ensure_device(g);

        unsigned char* ws = workspaces[gi].data();
        if (!ws)
            throw std::runtime_error("AmplitudeRuntime: workspace not allocated");
        const WorkspaceLayout& lay = plan.workspace_layouts_per_gpu[gi];

        // 2) v_ext → 设备。
        ctComplex* d_v = reinterpret_cast<ctComplex*>(ws + lay.v_ext_off);
        check_cuda(cudaMemcpy(d_v, v_host.data(),
                              v_host.size() * sizeof(ctComplex),
                              cudaMemcpyHostToDevice),
                   "AmplitudeRuntime: copy v_ext H2D");

        // 3) A 表（混合精度档位 float2 → 上转 double；原生 float .so 直接读）。
        const ctComplex* a_base = amp_tables[gi].data();
        if (!a_base)
            throw std::runtime_error("AmplitudeRuntime: A table not allocated");
        ctComplex* a_use = const_cast<ctComplex*>(a_base);
        if (need_upcast) {
            const std::size_t n_el = static_cast<std::size_t>(n_g) *
                                     static_cast<std::size_t>(plan.n_polar) *
                                     static_cast<std::size_t>(plan.n_amplitudes);
            ctComplex* up_buf =
                reinterpret_cast<ctComplex*>(ws + lay.upcast_off);
            a_use = upcastAmpSegToDouble(a_base, n_el, up_buf);
            if (!a_use && n_el > 0)
                throw std::runtime_error("AmplitudeRuntime: float2 A upcast failed");
        }

        // 4) 逐事件总强度 Σ_pol |Σ_i A_{e,p,i} v_i|²（不物化 partial/干涉矩阵）。
        double* d_out = intensity_outs[gi].data();
        if (!d_out)
            throw std::runtime_error("AmplitudeRuntime: intensity output not allocated");
        computeTotalIntensity(a_use, d_v, d_out, n_g, plan.n_amplitudes,
                              plan.n_polar);

        // 5) D2H → CPU double[N]。
        check_cuda(cudaMemcpy(out.data() + ev_off, d_out,
                              static_cast<std::size_t>(n_g) * sizeof(double),
                              cudaMemcpyDeviceToHost),
                   "AmplitudeRuntime: copy intensity D2H");
        ev_off += n_g;
    }
    ctpwa::ensure_device(batch_ctx ? batch_ctx->theta_dev : 0);
    return out;
}

double* AmplitudeRuntime::Impl::current_intensity_device(
    const std::vector<double>& params)
{
    if (!batch_ready)
        throw std::runtime_error(
            "AmplitudeRuntime: internal error: batch not ready after evaluate");
    const BatchExecutionPlan& plan = last_plan;
    if (plan.n_gpus != 1)
        throw std::runtime_error(
            "AmplitudeRuntime: device intensity view requires single GPU batch");
    const int n_g = plan.events_per_gpu[0];
    if (n_g <= 0) return nullptr;
    const std::vector<ctComplex> v_host = build_coupling_vector(params);
    ctpwa::ensure_device(0);
    unsigned char* ws = workspaces[0].data();
    if (!ws)
        throw std::runtime_error("AmplitudeRuntime: workspace not allocated");
    const WorkspaceLayout& lay = plan.workspace_layouts_per_gpu[0];
    ctComplex* d_v = reinterpret_cast<ctComplex*>(ws + lay.v_ext_off);
    check_cuda(cudaMemcpy(d_v, v_host.data(),
                          v_host.size() * sizeof(ctComplex),
                          cudaMemcpyHostToDevice),
               "AmplitudeRuntime: copy v_ext H2D");
    const ctComplex* a_base = amp_tables[0].data();
    if (!a_base)
        throw std::runtime_error("AmplitudeRuntime: A table not allocated");
    ctComplex* a_use = const_cast<ctComplex*>(a_base);
    if (need_upcast) {
        const std::size_t n_el = static_cast<std::size_t>(n_g) *
                                 static_cast<std::size_t>(plan.n_polar) *
                                 static_cast<std::size_t>(plan.n_amplitudes);
        ctComplex* up_buf = reinterpret_cast<ctComplex*>(ws + lay.upcast_off);
        a_use = upcastAmpSegToDouble(a_base, n_el, up_buf);
        if (!a_use && n_el > 0)
            throw std::runtime_error("AmplitudeRuntime: float2 A upcast failed");
    }
    double* d_out = intensity_outs[0].data();
    if (!d_out)
        throw std::runtime_error("AmplitudeRuntime: intensity output not allocated");
    computeTotalIntensity(a_use, d_v, d_out, n_g, plan.n_amplitudes,
                          plan.n_polar);
    ctpwa::ensure_device(batch_ctx ? batch_ctx->theta_dev : 0);
    return d_out;
}

DeviceIntensityView AmplitudeRuntime::Impl::intensity_forward_only_device_impl(
    const MomentaBatch* host_momenta,
    const DeviceMomentaBatchView* device_view,
    const std::vector<double>& params)
{
    const int cap = effective_batch_api_chunk_cap();
    const int n_events = host_momenta ? host_momenta->n_events
                                      : (device_view ? device_view->n_events : 0);
    if (cap > 0 && n_events > cap)
        throw std::runtime_error(
            "AmplitudeRuntime: device intensity view requires a single batch "
            "(n_events=" + std::to_string(n_events) + " > batch cap " +
            std::to_string(cap) + ")");
    if (host_momenta)
        evaluate_single(*host_momenta, params, /*forward_only=*/true);
    else
        evaluate_single_device(*device_view, params, /*forward_only=*/true);
    if (n_events == 0) return DeviceIntensityView{};
    try {
        double* d = current_intensity_device(params);
        return DeviceIntensityView{d, n_events, 0};
    } catch (...) {
        reset_batch_state();
        throw;
    }
}

std::vector<double> AmplitudeRuntime::Impl::intensity_impl(
    const MomentaBatch& momenta, const std::vector<double>& params,
    bool forward_only)
{
    const int n_events = momenta.n_events;
    const int cap = effective_batch_api_chunk_cap();
    if (cap > 0 && n_events > cap) {
        // v2.2：fit runtime 按 cap 分块：每块 evaluate（单块路径）→ 计算强度 →
        // 拼接；逐事件结果与分块调用一致；lastPlan/amp_ptrs 保留最后一块。
        validate_inputs(momenta, params);
        std::vector<double> out;
        out.reserve(static_cast<std::size_t>(n_events));
        try {
            for (int off = 0; off < n_events; off += cap) {
                const int nch = std::min(cap, n_events - off);
                const MomentaBatch sub = slice_momenta_batch(momenta, off, nch);
                evaluate(sub, params, forward_only);
                const std::vector<double> part = current_intensity(params);
                out.insert(out.end(), part.begin(), part.end());
            }
            ctpwa::ensure_device(batch_ctx ? batch_ctx->theta_dev : 0);
            return out;
        } catch (...) {
            reset_batch_state();
            throw;
        }
    }
    evaluate(momenta, params, forward_only);
    if (n_events == 0) return {};
    try {
        return current_intensity(params);
    } catch (...) {
        reset_batch_state();
        throw;
    }
}

std::vector<double> AmplitudeRuntime::Impl::intensity(
    const MomentaBatch& momenta, const std::vector<double>& params)
{
    return intensity_impl(momenta, params, /*forward_only=*/false);
}

std::vector<double> AmplitudeRuntime::Impl::intensityForwardOnly(
    const MomentaBatch& momenta, const std::vector<double>& params)
{
    return intensity_impl(momenta, params, /*forward_only=*/true);
}

// ============================================================================
// Phase 2B Fit/Resident 与任意 batch 求值
// ============================================================================

RuntimeContext& AmplitudeRuntime::Impl::scan_context()
{
    if (scan_ctx) return *scan_ctx;
    // 唯一 batch-scan 上下文：fit runtime 固定 n_gpus=fit_n_gpus，普通 runtime=1。
    // 尾批可能 k < cap（BatchIntegrals active_gpus）：tables 仍 cap 张，按 k 提供
    // momenta/offsets；theta 源设备保持主设备（可不在 0..k-1 内，reComputeAmps 支持
    // 从源设备广播到 0..k-1 各卡）。
    const int cap = fit_mode ? fit_n_gpus : 1;
    const int theta_dev = fit_mode ? fit_primary_dev : batch_plan_resolved.device;
    scan_ctx = std::make_unique<RuntimeContext>(*program, resolved, cap, theta_dev,
                                                policy);
    return *scan_ctx;
}

void AmplitudeRuntime::Impl::evaluate_resident(const ResidentMomentaBatch& batch,
                                               const std::vector<ctComplex*>& d_all_amplitudes)
{
    ResidentMomentaBatchView view;
    view.momenta = &batch.momenta;
    view.events_offsets = &batch.events_offsets;
    view.amp_offsets = &batch.amp_offsets;
    evaluate_resident(view, d_all_amplitudes);
}

void AmplitudeRuntime::Impl::evaluate_resident(const ResidentMomentaBatchView& batch_view,
                                               const std::vector<ctComplex*>& d_all_amplitudes)
{
    if (!fit_mode || !fit_ctx)
        throw std::runtime_error(
            "AmplitudeRuntime::evaluateResidentAmplitudes: requires fit runtime "
            "(create with RuntimeBuilder::makeFitRuntime)");
    const BatchInputs batch =
        as_batch_inputs(batch_view, "evaluateResidentAmplitudes");
    const std::vector<int> events_per_gpu = validate_resident_batch(
        *program, fit_n_gpus, batch, "evaluateResidentAmplitudes");
    validate_amp_ptrs(d_all_amplitudes, events_per_gpu, "evaluateResidentAmplitudes");

    // 与冻结策略一致：逐 JP 早释放 = program 静态早释放属性 && !env-only keep_slamp
    // （不再二次 getenv；trans/var_equal 仍会在末尾 releaseStaticCasData 释放固定链）。
    const bool early =
        program->earlyStaticSLReleaseEnabled() && !policy.keep_slamp;
    std::vector<bool> cas_keep;
    if (early) cas_keep = compute_cas_keep(*program);
    // Phase 2C：跟踪 SL 主表同时峰值（供 fitSlTablePeakBytesPerGpu 对账）。
    std::vector<std::size_t> alive_sl(static_cast<std::size_t>(fit_n_gpus), 0);
    std::vector<std::size_t> peak_sl(static_cast<std::size_t>(fit_n_gpus), 0);

    resident_ready = false;
    resident_events_per_gpu.clear();
    try {
        // 重新物化 resident A 时不保留上一轮批次缓存（首次调用无缓存；若此前跑过
        // recompute，则清掉 d_dF/d_kin/d_static 等，避免在可能不同的 resident
        // 数据上复用旧运动学/静态表；dF 待后续 recomputeResidentTheta 重建）。
        fit_ctx->amp_calc.invalidateBatchCaches();
        // 与旧 calculateAmplitudes 的 chain×JP 顺序一致：computeSLAmps → 逐 block
        // getAmps；early 开启时每 JP 完成后释放当前非 keep cas 静态 SL 表（旧时机）。
        run_chains_blocks(*fit_ctx, batch, d_all_amplitudes,
                          early ? &cas_keep : nullptr, &alive_sl, &peak_sl);
        // 全部完成后统一 release：early 模式兜底；非 early 模式等价旧 Initialize
        // 末尾的 amp_calc_.releaseStaticCasData()（fit 上下文不参与 batch 扫描，故
        // 在 resident A 物化后立即释放安全；保留 free/conj cas 的表供 ∂A/∂θ 重算）。
        fit_ctx->amp_calc.releaseStaticCasData();
        ctpwa::ensure_device(fit_primary_dev);
        resident_events_per_gpu = events_per_gpu;
        fit_sl_peak_bytes = peak_sl;
        resident_ready = true;
    } catch (...) {
        ctpwa::ensure_device(fit_primary_dev);
        resident_ready = false;
        resident_events_per_gpu.clear();
        throw;
    }
}

void AmplitudeRuntime::Impl::recompute_resident(
    const double* theta_dev, const std::vector<ctComplex*>& d_all_amplitudes,
    const std::vector<std::vector<int>>& events_offsets,
    const std::vector<std::vector<int>>& amp_offsets)
{
    if (!fit_mode || !fit_ctx)
        throw std::runtime_error(
            "AmplitudeRuntime::recomputeResidentTheta: requires fit runtime "
            "(create with RuntimeBuilder::makeFitRuntime)");
    if (program->nTheta() == 0) return;  // 无自由 theta：no-op（theta_dev 可空）
    if (theta_dev == nullptr)
        throw std::runtime_error(
            "AmplitudeRuntime::recomputeResidentTheta: theta_dev is null (nTheta>0)");
    if (!resident_ready)
        throw std::runtime_error(
            "AmplitudeRuntime::recomputeResidentTheta: resident amplitudes not materialized "
            "(call evaluateResidentAmplitudes first)");
    validate_offsets_for_events(*program, fit_n_gpus, resident_events_per_gpu,
                                events_offsets, amp_offsets, "recomputeResidentTheta");
    validate_amp_ptrs(d_all_amplitudes, resident_events_per_gpu, "recomputeResidentTheta");

    // 直接由设备 θ 指针重算 A + ∂A/∂θ：不做 D2H、不重建 SL 表；θ 必须位于
    // fit primary_dev（由调用方保证；reComputeAmps 按 params_dev 广播）。
    std::vector<ctComplex*> ptrs = d_all_amplitudes;
    try {
        fit_ctx->amp_calc.reComputeAmps(
            ptrs, theta_dev, program->nAmplitudes(), events_offsets, amp_offsets,
            static_cast<std::size_t>(program->nPolarizations()), fit_primary_dev);
        ctpwa::ensure_device(fit_primary_dev);
    } catch (...) {
        // 不销毁 SL 表（reComputeAmps 不触碰 cas SL 表）：调用方失效后可直接重试
        // recomputeResidentTheta，或按状态层协议重新 evaluateResidentAmplitudes。
        ctpwa::ensure_device(fit_primary_dev);
        throw;
    }
}

void AmplitudeRuntime::Impl::evaluate_batch_amplitudes(
    const ResidentMomentaBatch& batch, const double* theta_dev,
    const std::vector<ctComplex*>& out_amplitudes)
{
    ResidentMomentaBatchView view;
    view.momenta = &batch.momenta;
    view.events_offsets = &batch.events_offsets;
    view.amp_offsets = &batch.amp_offsets;
    evaluate_batch_amplitudes(view, theta_dev, out_amplitudes);
}

void AmplitudeRuntime::Impl::evaluate_batch_amplitudes(
    const ResidentMomentaBatchView& batch_view, const double* theta_dev,
    const std::vector<ctComplex*>& out_amplitudes)
{
    const BatchInputs batch =
        as_batch_inputs(batch_view, "evaluateBatchAmplitudes");
    const int cap = fit_mode ? fit_n_gpus : 1;
    const int k = static_cast<int>(batch.momenta.size());
    if (k < 1)
        throw std::runtime_error(
            "AmplitudeRuntime::evaluateBatchAmplitudes: batch.momenta is empty");
    if (k > cap)
        throw std::runtime_error(
            "AmplitudeRuntime::evaluateBatchAmplitudes: batch.momenta.size() (" +
            std::to_string(k) + ") exceeds batch GPU cap (" + std::to_string(cap) + ")");
    const std::vector<int> events_per_gpu = validate_resident_batch(
        *program, k, batch, "evaluateBatchAmplitudes");
    validate_amp_ptrs(out_amplitudes, events_per_gpu, "evaluateBatchAmplitudes");

    const int fallback_dev = fit_mode ? fit_primary_dev : batch_plan_resolved.device;
    RuntimeContext* ctx = nullptr;
    try {
        // 唯一 batch-scan 上下文（懒建一次；与 fit/resident 及 batch API 状态隔离）。
        ctx = &scan_context();
        // 每批先失效批次相关缓存（d_dF/d_prop6/d_kin/d_static），再物化 SL+A。
        ctx->amp_calc.invalidateBatchCaches();
        run_chains_blocks(*ctx, batch, out_amplitudes, nullptr);
        if (theta_dev != nullptr && program->nTheta() > 0) {
            // 用设备 θ 重算 A（等价旧 calculateAmplitudes 的 theta_override 路径；
            // 不 D2H；θ 必须位于 ctx->theta_dev/主设备）。
            ctpwa::ensure_device(ctx->theta_dev);
            std::vector<ctComplex*> ptrs = out_amplitudes;
            ctx->amp_calc.reComputeAmps(
                ptrs, theta_dev, program->nAmplitudes(), batch.events_offsets,
                batch.amp_offsets, static_cast<std::size_t>(program->nPolarizations()),
                ctx->theta_dev);
        }
        ctpwa::ensure_device(ctx->theta_dev);
    } catch (...) {
        // 异常恢复：reset 本批扫描上下文的批次缓存（不保留半新半旧）；不触碰 fit/
        // resident/batch API 状态；恢复主设备后重抛。
        if (ctx != nullptr) {
            ctx->amp_calc.invalidateBatchCaches();
            ctpwa::ensure_device(ctx->theta_dev);
        } else {
            ctpwa::ensure_device(fallback_dev);
        }
        throw;
    }
}

// 矩阵误差：θ 交叉导数矩阵。batch 版本消费最近一次 evaluateBatchAmplitudes 在
// scan_ctx 留下的 A/∂A/∂θ 表；resident 版本消费 fit_ctx 的 phsp 段（不重扫样本）。
void AmplitudeRuntime::accumulateBatchThetaDI(
    const std::vector<ctComplex*>& amps_per_gpu,
    const std::vector<int>& n_events_per_gpu,
    int active_gpus,
    const std::vector<double*>& weights_per_gpu,
    const std::vector<std::vector<int>>& events_offsets,
    const std::vector<std::vector<int>>& amp_offsets,
    const std::vector<int>& n_slvectors,
    const std::vector<std::complex<double>>& v_host,
    std::vector<double>& out_dI)
{
    if (!impl_ || !impl_->scan_ctx)
        throw std::runtime_error(
            "AmplitudeRuntime::accumulateBatchThetaDI: no batch scan context");
    const int n_theta = impl_->program->nTheta();
    if (n_theta <= 0) return;
    const int n_amp = impl_->program->nAmplitudes();
    const int n_polar = impl_->program->nPolarizations();
    const int ng = std::min(active_gpus,
                            (int)std::min(amps_per_gpu.size(), n_events_per_gpu.size()));
    for (int g = 0; g < ng; ++g) {
        if (amps_per_gpu[g] == nullptr || n_events_per_gpu[g] <= 0) continue;
        if (g >= (int)events_offsets.size() || g >= (int)amp_offsets.size()) continue;
        if (events_offsets[g].size() < 2 || amp_offsets[g].empty()) continue;
        const int ev_begin = events_offsets[g][0];
        if (ev_begin != 0) continue;  // 当前 batch/resident 的 phsp 段从 0 开始
        const int n_ev = std::min(n_events_per_gpu[g],
                                  events_offsets[g][1] - ev_begin);
        if (n_ev <= 0) continue;
        const double* w = (g < (int)weights_per_gpu.size())
                              ? weights_per_gpu[g] : nullptr;
        const int amp_ev0 = amp_offsets[g][0];
        ctpwa::ensure_device(g);
        impl_->scan_ctx->amp_calc.accumulateThetaDerivativeMatricesOnGpu(
            g, amps_per_gpu[g], ev_begin, n_ev, amp_ev0, n_amp, n_polar, w,
            n_slvectors, v_host, n_theta, out_dI);
    }
    ctpwa::ensure_device(impl_->scan_ctx->theta_dev);
}

void AmplitudeRuntime::accumulateResidentPhspThetaDI(
    const std::vector<ctComplex*>& amps_per_gpu,
    const std::vector<double*>& phsp_weights_per_gpu,
    const std::vector<std::vector<int>>& events_offsets,
    const std::vector<std::vector<int>>& amp_offsets,
    const std::vector<int>& n_slvectors,
    const std::vector<std::complex<double>>& v_host,
    std::vector<double>& out_dI)
{
    if (!impl_ || !impl_->fit_mode || !impl_->fit_ctx)
        throw std::runtime_error(
            "AmplitudeRuntime::accumulateResidentPhspThetaDI: requires fit runtime");
    const int n_theta = impl_->program->nTheta();
    if (n_theta <= 0) return;
    const int n_amp = impl_->program->nAmplitudes();
    const int n_polar = impl_->program->nPolarizations();
    const int ng = std::min(impl_->fit_n_gpus, (int)amps_per_gpu.size());
    for (int g = 0; g < ng; ++g) {
        if (amps_per_gpu[g] == nullptr) continue;
        if (g >= (int)events_offsets.size() || g >= (int)amp_offsets.size()) continue;
        if (events_offsets[g].size() < 2 || amp_offsets[g].size() < 2) continue;
        const int ev_begin = events_offsets[g][0];
        if (ev_begin != 0) continue;
        const int nP = events_offsets[g][1] - ev_begin;
        if (nP <= 0) continue;
        const size_t amp_elems =
            (size_t)(amp_offsets[g][1] - amp_offsets[g][0]);
        // streaming phsp_freed：残差 A 表不含 phsp 段（或长度不匹配）→ 不伪造 θ 项。
        if (amp_elems < (size_t)nP * (size_t)n_amp * (size_t)n_polar) continue;
        const double* w = (g < (int)phsp_weights_per_gpu.size())
                              ? phsp_weights_per_gpu[g] : nullptr;
        const int amp_ev0 = amp_offsets[g][0];
        ctpwa::ensure_device(g);
        impl_->fit_ctx->amp_calc.accumulateThetaDerivativeMatricesOnGpu(
            g, amps_per_gpu[g], ev_begin, nP, amp_ev0, n_amp, n_polar, w,
            n_slvectors, v_host, n_theta, out_dI);
    }
    ctpwa::ensure_device(impl_->fit_primary_dev);
}

std::vector<AmplitudeDerivativeBlock>
AmplitudeRuntime::Impl::derivative_blocks() const
{
    // 布局按 program/plan 派生（不读 device 数值；数值留在 AmpCalc 的 d_dF workspace）：
    //   * block 下标 = AmpProgram::blocks() / AmpCalc block 顺序；
    //   * free_global_indices 对应 d_dF 局部自由参数下标 → 全局 theta 槽（与
    //     AmpCalc 的 ResBlock::free_global_idx 一致）：
    //       - 自身槽：plan.theta.slots 中 block_index==bi 的槽（升序）；
    //       - var_equal ghost：member_block==bi 的 ghost 映射到 owner_slot（追加在
    //         自身槽之后，与 applyVarEqual 的 block 重建顺序一致）；
    //       - trans/conjugate 块：reComputeAmps 把该 block 的自由参数列表覆盖为 owner
    //         块列表（owner 槽 + owner 的 var_equal ghost），故取 owner 块列表；
    //         同一 block 有多个 conjugate 条目时取 map 顺序（member_res 升序）最后一个。
    const auto& plan = program->parameterPlan();
    const auto& theta = plan.theta;
    const auto& blocks = program->blocks();
    const int n_blocks = static_cast<int>(blocks.size());

    std::vector<std::vector<int>> own_slots(static_cast<std::size_t>(n_blocks));
    for (int s = 0; s < static_cast<int>(theta.slots.size()); ++s) {
        const int bi = theta.slots[static_cast<std::size_t>(s)].block_index;
        if (bi < 0 || bi >= n_blocks)
            throw std::runtime_error(
                "AmplitudeRuntime: ParameterPlan theta slot " + std::to_string(s) +
                " references invalid block " + std::to_string(bi));
        own_slots[static_cast<std::size_t>(bi)].push_back(s);
    }
    std::vector<std::vector<int>> ghosts(static_cast<std::size_t>(n_blocks));
    for (const ThetaGhost& g : theta.var_equal_ghosts) {
        if (g.member_block < 0 || g.member_block >= n_blocks)
            throw std::runtime_error(
                "AmplitudeRuntime: ParameterPlan var_equal ghost references invalid block " +
                std::to_string(g.member_block));
        if (g.owner_slot < 0 || g.owner_slot >= static_cast<int>(theta.slots.size()))
            throw std::runtime_error(
                "AmplitudeRuntime: ParameterPlan var_equal ghost has invalid owner_slot " +
                std::to_string(g.owner_slot));
        ghosts[static_cast<std::size_t>(g.member_block)].push_back(g.owner_slot);
    }

    // member_block → owner_block（按 (member_block, member_resonance) 升序取最后一个，
    // 与 reComputeAmps 遍历 std::map<pair<int,int>, ...> 的顺序一致）。
    std::vector<int> conj_owner(static_cast<std::size_t>(n_blocks), -1);
    std::vector<const ThetaConjugateBroadcast*> ordered;
    ordered.reserve(theta.conjugate_broadcasts.size());
    for (const auto& c : theta.conjugate_broadcasts) ordered.push_back(&c);
    std::sort(ordered.begin(), ordered.end(),
              [](const ThetaConjugateBroadcast* a, const ThetaConjugateBroadcast* b) {
                  if (a->member_block != b->member_block)
                      return a->member_block < b->member_block;
                  return a->member_resonance < b->member_resonance;
              });
    for (const ThetaConjugateBroadcast* c : ordered) {
        if (c->member_block < 0 || c->member_block >= n_blocks ||
            c->owner_block < 0 || c->owner_block >= n_blocks)
            throw std::runtime_error(
                "AmplitudeRuntime: ParameterPlan conjugate broadcast references invalid block");
        conj_owner[static_cast<std::size_t>(c->member_block)] = c->owner_block;
    }

    auto build_list = [&](int bi) {
        std::vector<int> list;
        if (conj_owner[static_cast<std::size_t>(bi)] >= 0) {
            const int ow = conj_owner[static_cast<std::size_t>(bi)];
            list = own_slots[static_cast<std::size_t>(ow)];
            list.insert(list.end(), ghosts[static_cast<std::size_t>(ow)].begin(),
                        ghosts[static_cast<std::size_t>(ow)].end());
        } else {
            list = own_slots[static_cast<std::size_t>(bi)];
            list.insert(list.end(), ghosts[static_cast<std::size_t>(bi)].begin(),
                        ghosts[static_cast<std::size_t>(bi)].end());
        }
        return list;
    };

    std::vector<AmplitudeDerivativeBlock> out;
    out.reserve(static_cast<std::size_t>(n_blocks));
    for (int bi = 0; bi < n_blocks; ++bi) {
        const AmpProgramBlock& blk = blocks[static_cast<std::size_t>(bi)];
        AmplitudeDerivativeBlock d;
        d.block_index = bi;
        d.site = blk.site;
        d.n_sl = blk.n_slcombs;
        d.free_global_indices = build_list(bi);
        d.n_free = static_cast<int>(d.free_global_indices.size());
        out.push_back(std::move(d));
    }
    return out;
}

// ============================================================================
// AmplitudeRuntime（公共薄封装）
// ============================================================================

AmplitudeRuntime::AmplitudeRuntime(std::shared_ptr<const AmpProgram> program,
                                   const RuntimeSpec& spec)
    : impl_(std::make_unique<Impl>(std::move(program), spec))
{
}

AmplitudeRuntime::AmplitudeRuntime(std::shared_ptr<const AmpProgram> program,
                                   const FitExecutionPlan& plan)
    : impl_(std::make_unique<Impl>(std::move(program), plan))
{
}

AmplitudeRuntime::AmplitudeRuntime(std::shared_ptr<const AmpProgram> program,
                                   int fit_n_gpus, int primary_dev)
    : impl_(std::make_unique<Impl>(std::move(program), fit_n_gpus, primary_dev))
{
}

AmplitudeRuntime::AmplitudeRuntime(std::shared_ptr<const AmpProgram> program,
                                   int fit_n_gpus, int primary_dev,
                                   const RuntimeSpec& fit_spec)
    : impl_(std::make_unique<Impl>(std::move(program), fit_n_gpus, primary_dev, fit_spec))
{
}

AmplitudeRuntime::~AmplitudeRuntime() = default;

std::vector<double> AmplitudeRuntime::intensity(const MomentaBatch& momenta,
                                                const std::vector<double>& params)
{
    return impl_->intensity(momenta, params);
}

std::vector<double> AmplitudeRuntime::intensityForwardOnly(
    const MomentaBatch& momenta, const std::vector<double>& params)
{
    return impl_->intensityForwardOnly(momenta, params);
}

DeviceIntensityView AmplitudeRuntime::intensityForwardOnlyDevice(
    const MomentaBatch& momenta, const std::vector<double>& params)
{
    return impl_->intensity_forward_only_device_impl(&momenta, nullptr, params);
}

DeviceIntensityView AmplitudeRuntime::intensityForwardOnlyDevice(
    const DeviceMomentaBatchView& momenta, const std::vector<double>& params)
{
    return impl_->intensity_forward_only_device_impl(nullptr, &momenta, params);
}

std::vector<std::size_t> AmplitudeRuntime::batchDfPeakBytesPerGpu() const
{
    // 诊断的是 batch API 的 forward-only；fit runtime 的 fit_ctx 是 resident
    // 路径，不能拿它当 batch 诊断（fit runtime 的 batch_ctx 可能尚未懒建）。
    if (!impl_->batch_ctx) return {};
    const auto bd = impl_->batch_ctx->amp_calc.persistentCacheBreakdownPerGpu();
    std::vector<std::size_t> out;
    out.reserve(bd.size());
    for (const auto& b : bd) out.push_back(b.dF);
    return out;
}

void AmplitudeRuntime::evaluateAmplitudes(const MomentaBatch& momenta,
                                          const std::vector<double>& params)
{
    impl_->evaluate(momenta, params);
}

std::vector<AmplitudeDerivativeBlock>
AmplitudeRuntime::amplitudeDerivatives(const MomentaBatch& momenta,
                                       const std::vector<double>& params)
{
    // 触发 d_dF 生成（theta 路径）→ 返回布局；数值留在 runtime/AmpCalc workspace。
    impl_->evaluate(momenta, params);
    return impl_->derivative_blocks();
}

void AmplitudeRuntime::evaluateResidentAmplitudes(
    const ResidentMomentaBatch& batch, const std::vector<ctComplex*>& d_all_amplitudes)
{
    impl_->evaluate_resident(batch, d_all_amplitudes);
}

void AmplitudeRuntime::evaluateResidentAmplitudes(
    const ResidentMomentaBatchView& batch, const std::vector<ctComplex*>& d_all_amplitudes)
{
    impl_->evaluate_resident(batch, d_all_amplitudes);
}

void AmplitudeRuntime::recomputeResidentTheta(
    const double* theta_dev, const std::vector<ctComplex*>& d_all_amplitudes,
    const std::vector<std::vector<int>>& events_offsets,
    const std::vector<std::vector<int>>& amp_offsets)
{
    impl_->recompute_resident(theta_dev, d_all_amplitudes, events_offsets, amp_offsets);
}

void AmplitudeRuntime::evaluateBatchAmplitudes(
    const ResidentMomentaBatch& batch, const double* theta_dev,
    const std::vector<ctComplex*>& out_amplitudes)
{
    impl_->evaluate_batch_amplitudes(batch, theta_dev, out_amplitudes);
}

void AmplitudeRuntime::evaluateBatchAmplitudes(
    const ResidentMomentaBatchView& batch, const double* theta_dev,
    const std::vector<ctComplex*>& out_amplitudes)
{
    impl_->evaluate_batch_amplitudes(batch, theta_dev, out_amplitudes);
}

bool AmplitudeRuntime::fitMode() const { return impl_->fit_mode; }
int AmplitudeRuntime::fitNGpus() const { return impl_->fit_n_gpus; }

bool AmplitudeRuntime::hasFitPlan() const { return impl_->has_fit_plan; }

const FitExecutionPlan& AmplitudeRuntime::fitPlan() const { return impl_->fit_plan; }

std::vector<std::size_t> AmplitudeRuntime::fitSlTablePeakBytesPerGpu() const
{
    if (!impl_->fit_mode) return {};
    std::vector<std::size_t> out = impl_->fit_sl_peak_bytes;
    out.resize(static_cast<std::size_t>(impl_->fit_n_gpus), 0);
    return out;
}

std::vector<std::size_t> AmplitudeRuntime::fitSlScratchPeakBytesPerGpu() const
{
    if (!impl_->fit_mode || !impl_->fit_ctx) return {};
    const std::size_t ng = static_cast<std::size_t>(impl_->fit_n_gpus);
    std::vector<std::size_t> out(ng, 0);
    for (const auto& cas : impl_->fit_ctx->cas_per_chain) {
        const std::vector<std::size_t> v = cas->slScratchPeakBytesPerGpu();
        for (std::size_t g = 0; g < ng && g < v.size(); ++g)
            if (v[g] > out[g]) out[g] = v[g];
    }
    return out;
}

std::vector<std::size_t> AmplitudeRuntime::fitCasAuxPeakBytesPerGpu() const
{
    if (!impl_->fit_mode || !impl_->fit_ctx) return {};
    const std::size_t ng = static_cast<std::size_t>(impl_->fit_n_gpus);
    std::vector<std::size_t> out(ng, 0);
    for (const auto& cas : impl_->fit_ctx->cas_per_chain) {
        const std::vector<std::size_t> v = cas->slTableAuxPeakBytesPerGpu();
        for (std::size_t g = 0; g < ng && g < v.size(); ++g) out[g] += v[g];
    }
    return out;
}

std::vector<std::size_t> AmplitudeRuntime::fitAmpCalcCacheBytesPerGpu() const
{
    if (!impl_->fit_mode || !impl_->fit_ctx) return {};
    std::vector<std::size_t> out =
        impl_->fit_ctx->amp_calc.persistentCachePeakBytesPerGpu();
    out.resize(static_cast<std::size_t>(impl_->fit_n_gpus), 0);
    return out;
}

std::vector<std::size_t> AmplitudeRuntime::fitRuntimeCacheBytesPerGpu() const
{
    if (!impl_->fit_mode || !impl_->fit_ctx) return {};
    std::vector<std::size_t> amp = fitAmpCalcCacheBytesPerGpu();
    std::vector<std::size_t> aux = fitCasAuxPeakBytesPerGpu();
    for (std::size_t g = 0; g < amp.size() && g < aux.size(); ++g) amp[g] += aux[g];
    return amp;
}

// ---- Phase 2C v2.1：唯一 batch-scan 上下文内存报告（无 scan context 返回空）----

std::vector<std::size_t> AmplitudeRuntime::fitScanSlTablePeakBytesPerGpu() const
{
    if (!impl_->fit_mode || !impl_->scan_ctx) return {};
    const std::size_t ng = static_cast<std::size_t>(impl_->fit_n_gpus);
    std::vector<std::size_t> out(ng, 0);
    // scan 上下文全链 SL 主表同时存在（每链各自持有表），峰值按链求和。
    for (const auto& cas : impl_->scan_ctx->cas_per_chain) {
        const std::vector<std::size_t> v = cas->slTablePeakBytesPerGpu();
        for (std::size_t g = 0; g < ng && g < v.size(); ++g) out[g] += v[g];
    }
    return out;
}

std::vector<std::size_t> AmplitudeRuntime::fitScanSlAuxPeakBytesPerGpu() const
{
    if (!impl_->fit_mode || !impl_->scan_ctx) return {};
    const std::size_t ng = static_cast<std::size_t>(impl_->fit_n_gpus);
    std::vector<std::size_t> out(ng, 0);
    for (const auto& cas : impl_->scan_ctx->cas_per_chain) {
        const std::vector<std::size_t> v = cas->slTableAuxPeakBytesPerGpu();
        for (std::size_t g = 0; g < ng && g < v.size(); ++g) out[g] += v[g];
    }
    return out;
}

std::vector<std::size_t> AmplitudeRuntime::fitScanSlScratchPeakBytesPerGpu() const
{
    if (!impl_->fit_mode || !impl_->scan_ctx) return {};
    const std::size_t ng = static_cast<std::size_t>(impl_->fit_n_gpus);
    std::vector<std::size_t> out(ng, 0);
    // computeSLAmps 瞬时 scratch 逐链串行，取各链最大值。
    for (const auto& cas : impl_->scan_ctx->cas_per_chain) {
        const std::vector<std::size_t> v = cas->slScratchPeakBytesPerGpu();
        for (std::size_t g = 0; g < ng && g < v.size(); ++g)
            if (v[g] > out[g]) out[g] = v[g];
    }
    return out;
}

std::vector<std::size_t> AmplitudeRuntime::fitScanAmpCalcCacheBytesPerGpu() const
{
    if (!impl_->fit_mode || !impl_->scan_ctx) return {};
    std::vector<std::size_t> out =
        impl_->scan_ctx->amp_calc.persistentCachePeakBytesPerGpu();
    out.resize(static_cast<std::size_t>(impl_->fit_n_gpus), 0);
    return out;
}

std::vector<std::size_t> AmplitudeRuntime::fitScanReduceScratchBytesPerGpu() const
{
    if (!impl_->fit_mode || !impl_->scan_ctx) return {};
    const std::size_t ng = static_cast<std::size_t>(impl_->fit_n_gpus);
    std::vector<std::size_t> out(ng, 0);
    // d_grad_per_gpu_ reduce scratch 位于 primary（n_theta doubles）；它是
    // fitScanAmpCalcCacheBytesPerGpu 的子集（AmpCalc 持久缓存报告已包含），不是加项。
    const int n_theta = impl_->program->nTheta();
    if (impl_->fit_n_gpus > 1 && n_theta > 0 && impl_->fit_primary_dev >= 0 &&
        impl_->fit_primary_dev < impl_->fit_n_gpus)
        out[static_cast<std::size_t>(impl_->fit_primary_dev)] =
            static_cast<std::size_t>(n_theta) * sizeof(double);
    return out;
}

std::vector<std::size_t> AmplitudeRuntime::fitScanRuntimeCacheBytesPerGpu() const
{
    if (!impl_->fit_mode || !impl_->scan_ctx) return {};
    const std::size_t ng = static_cast<std::size_t>(impl_->fit_n_gpus);
    std::vector<std::size_t> out = fitScanAmpCalcCacheBytesPerGpu();
    out.resize(ng, 0);
    const std::vector<std::size_t> sl = fitScanSlTablePeakBytesPerGpu();
    const std::vector<std::size_t> aux = fitScanSlAuxPeakBytesPerGpu();
    const std::vector<std::size_t> scratch = fitScanSlScratchPeakBytesPerGpu();
    for (std::size_t g = 0; g < ng; ++g) {
        if (g < sl.size()) out[g] += sl[g];
        if (g < aux.size()) out[g] += aux[g];
        if (g < scratch.size()) out[g] += scratch[g];
    }
    return out;
}

// ---- Phase 2C v2.2：batch API 上下文（fit runtime 懒建；固定 device 0）----

std::vector<std::size_t> AmplitudeRuntime::fitBatchApiCachePeakBytesPerGpu() const
{
    if (!impl_->fit_mode) return {};
    const std::size_t ng = static_cast<std::size_t>(impl_->fit_n_gpus);
    std::vector<std::size_t> out(ng, 0);
    // 懒建尚未触发（未调用 batch API 或只调用过空 batch）：device0 记 0。
    if (!impl_->batch_ctx) return out;
    std::size_t total = 0;
    // batch API 上下文恒 1 GPU/device 0：取 [0] 分量。
    const std::vector<std::size_t> amp =
        impl_->batch_ctx->amp_calc.persistentCachePeakBytesPerGpu();
    if (!amp.empty()) total += amp[0];
    std::size_t sl_peak = 0, sl_aux = 0, sl_scratch = 0;
    for (const auto& cas : impl_->batch_ctx->cas_per_chain) {
        const std::vector<std::size_t> v_sl = cas->slTablePeakBytesPerGpu();
        if (!v_sl.empty()) sl_peak += v_sl[0];
        const std::vector<std::size_t> v_aux = cas->slTableAuxPeakBytesPerGpu();
        if (!v_aux.empty()) sl_aux += v_aux[0];
        const std::vector<std::size_t> v_scr = cas->slScratchPeakBytesPerGpu();
        if (!v_scr.empty() && v_scr[0] > sl_scratch) sl_scratch = v_scr[0];
    }
    total += sl_peak + sl_aux + sl_scratch + impl_->batch_api_buf_peak_bytes_;
    if (ng > 0) out[0] = total;
    return out;
}

const RuntimeSpec& AmplitudeRuntime::spec() const { return impl_->spec; }
const ResolvedRuntimeSpec& AmplitudeRuntime::resolvedSpec() const { return impl_->resolved; }
const BatchExecutionPlan& AmplitudeRuntime::lastPlan() const { return impl_->last_plan; }
const AmpProgram& AmplitudeRuntime::program() const { return *impl_->program; }
int AmplitudeRuntime::nVector() const { return impl_->program->nVector(); }
int AmplitudeRuntime::nTheta() const { return impl_->program->nTheta(); }
AmpCalc& AmplitudeRuntime::ampCalc()
{
    // fit runtime 的 ampCalc() 归 fit 上下文（resident A/∂A 的 AmpCalc）；普通 runtime
    // 归其 batch API 上下文。
    return (impl_->fit_mode ? impl_->fit_ctx : impl_->batch_ctx)->amp_calc;
}
const AmpCalc& AmplitudeRuntime::ampCalc() const
{
    return (impl_->fit_mode ? impl_->fit_ctx : impl_->batch_ctx)->amp_calc;
}

// ============================================================================
// AmpEvaluator（move-only owning facade；PImpl 独占一个 AmplitudeRuntime）
// ============================================================================

struct AmpEvaluator::Impl {
    std::unique_ptr<AmplitudeRuntime> runtime;

    explicit Impl(std::unique_ptr<AmplitudeRuntime> rt) : runtime(std::move(rt)) {}
};

AmpEvaluator::AmpEvaluator(std::unique_ptr<AmplitudeRuntime> runtime)
    : impl_(std::make_unique<Impl>(std::move(runtime)))
{
}

AmpEvaluator::~AmpEvaluator() = default;
AmpEvaluator::AmpEvaluator(AmpEvaluator&&) noexcept = default;
AmpEvaluator& AmpEvaluator::operator=(AmpEvaluator&&) noexcept = default;

std::vector<double> AmpEvaluator::intensity(const MomentaBatch& momenta,
                                            const std::vector<double>& params)
{
    if (!impl_ || !impl_->runtime)
        throw std::runtime_error("AmpEvaluator: moved-from or empty evaluator");
    return impl_->runtime->intensity(momenta, params);
}

std::vector<double> AmpEvaluator::intensityForwardOnly(
    const MomentaBatch& momenta, const std::vector<double>& params)
{
    if (!impl_ || !impl_->runtime)
        throw std::runtime_error("AmpEvaluator: moved-from or empty evaluator");
    return impl_->runtime->intensityForwardOnly(momenta, params);
}

DeviceIntensityView AmpEvaluator::intensityForwardOnlyDevice(
    const MomentaBatch& momenta, const std::vector<double>& params)
{
    if (!impl_ || !impl_->runtime)
        throw std::runtime_error("AmpEvaluator: moved-from or empty evaluator");
    return impl_->runtime->intensityForwardOnlyDevice(momenta, params);
}

DeviceIntensityView AmpEvaluator::intensityForwardOnlyDevice(
    const DeviceMomentaBatchView& momenta, const std::vector<double>& params)
{
    if (!impl_ || !impl_->runtime)
        throw std::runtime_error("AmpEvaluator: moved-from or empty evaluator");
    return impl_->runtime->intensityForwardOnlyDevice(momenta, params);
}

std::vector<std::size_t> AmpEvaluator::batchDfPeakBytesPerGpu() const
{
    if (!impl_ || !impl_->runtime)
        throw std::runtime_error("AmpEvaluator: moved-from or empty evaluator");
    return impl_->runtime->batchDfPeakBytesPerGpu();
}

int AmpEvaluator::nVector() const
{
    if (!impl_ || !impl_->runtime)
        throw std::runtime_error("AmpEvaluator: moved-from or empty evaluator");
    return impl_->runtime->nVector();
}

int AmpEvaluator::nTheta() const
{
    if (!impl_ || !impl_->runtime)
        throw std::runtime_error("AmpEvaluator: moved-from or empty evaluator");
    return impl_->runtime->nTheta();
}

const RuntimeSpec& AmpEvaluator::spec() const
{
    if (!impl_ || !impl_->runtime)
        throw std::runtime_error("AmpEvaluator: moved-from or empty evaluator");
    return impl_->runtime->spec();
}

const ResolvedRuntimeSpec& AmpEvaluator::resolvedSpec() const
{
    if (!impl_ || !impl_->runtime)
        throw std::runtime_error("AmpEvaluator: moved-from or empty evaluator");
    return impl_->runtime->resolvedSpec();
}

const BatchExecutionPlan& AmpEvaluator::lastPlan() const
{
    if (!impl_ || !impl_->runtime)
        throw std::runtime_error("AmpEvaluator: moved-from or empty evaluator");
    return impl_->runtime->lastPlan();
}

const AmpProgram& AmpEvaluator::program() const
{
    if (!impl_ || !impl_->runtime)
        throw std::runtime_error("AmpEvaluator: moved-from or empty evaluator");
    return impl_->runtime->program();
}

// ============================================================================
// RuntimeBuilder
// ============================================================================

RuntimeBuilder::RuntimeBuilder(const DecayInfo& info, const ParameterPlan& plan)
{
    require_valid_decay_info(info, "RuntimeBuilder");
    program_ = AmpProgram::build(info, plan);
    if (!program_)
        throw std::runtime_error("RuntimeBuilder: AmpProgram::build returned null program");
}

RuntimeBuilder::RuntimeBuilder(const DecayInfo& info, ParameterizationSpec spec)
{
    require_valid_decay_info(info, "RuntimeBuilder");
    program_ = AmpProgram::build(info, info.parameterPlan(spec));
    if (!program_)
        throw std::runtime_error("RuntimeBuilder: AmpProgram::build returned null program");
}

RuntimeBuilder::RuntimeBuilder(const DecayInfo& info, int fit_mode)
{
    if (fit_mode == static_cast<int>(ParameterizationSpec::FREEPARAMS))
        *this = RuntimeBuilder(info, ParameterizationSpec::FREEPARAMS);
    else if (fit_mode == static_cast<int>(ParameterizationSpec::VSPACE))
        *this = RuntimeBuilder(info, ParameterizationSpec::VSPACE);
    else
        throw std::invalid_argument(
            "RuntimeBuilder: fit_mode must be 0 (FREEPARAMS) or 1 (VSPACE); got " +
            std::to_string(fit_mode));
}

RuntimeBuilder::RuntimeBuilder(const DecayInfo& info, std::nullptr_t)
    : RuntimeBuilder(info)
{
}

RuntimeBuilder::RuntimeBuilder(const DecayInfo& info)
{
    require_valid_decay_info(info, "RuntimeBuilder");
    program_ = AmpProgram::build(info, info.defaultParameterPlan());
    if (!program_)
        throw std::runtime_error("RuntimeBuilder: AmpProgram::build returned null program");
}

std::unique_ptr<AmplitudeRuntime> RuntimeBuilder::makeRuntime(
    const RuntimeSpec& spec) const
{
    if (!program_)
        throw std::runtime_error("RuntimeBuilder: no AmpProgram");
    if (spec.mode == RuntimeMode::FitResident)
        throw std::runtime_error(
            "RuntimeBuilder::makeRuntime: mode=fit_resident requires "
            "RuntimeBuilder::makeFitRuntime(FitExecutionPlan) (C++ internal API); "
            "batch/toymc runtimes are created via makeRuntime/makeEvaluator");
    // 每次调用新建独立 runtime/workspace（不缓存、不共享可变状态）。
    return std::unique_ptr<AmplitudeRuntime>(
        new AmplitudeRuntime(program_, spec));
}

AmpEvaluator RuntimeBuilder::makeEvaluator(const RuntimeSpec& spec) const
{
    // AmpEvaluator 独占 makeRuntime 新建的 runtime（PImpl unique_ptr），无共享。
    return AmpEvaluator(makeRuntime(spec));
}

std::unique_ptr<AmplitudeRuntime> RuntimeBuilder::makeFitRuntime(
    int n_gpus, int primary_dev, const std::string& precision) const
{
    if (!program_)
        throw std::runtime_error("RuntimeBuilder: no AmpProgram");
    RuntimeSpec fit_spec;
    fit_spec.backend = RuntimeBackend::AUTO;
    fit_spec.mode = RuntimeMode::FitResident;
    if (!runtimePrecisionFromString(precision, &fit_spec.precision))
        throw std::invalid_argument(
            "RuntimeBuilder::makeFitRuntime: invalid precision '" + precision +
            "' (auto|hybrid|float|double)");
    fit_spec.device = primary_dev;
    fit_spec.n_gpus = n_gpus;
    fit_spec.batch_size = 0;
    // 每次调用新建独立 runtime（fit 上下文 + 独立 batch API/batch-scan 上下文）。
    return std::unique_ptr<AmplitudeRuntime>(
        new AmplitudeRuntime(program_, n_gpus, primary_dev, fit_spec));
}

std::unique_ptr<AmplitudeRuntime> RuntimeBuilder::makeFitRuntime(
    const FitExecutionPlan& plan) const
{
    if (!program_)
        throw std::runtime_error("RuntimeBuilder: no AmpProgram");
    // 每次调用新建独立 runtime；plan 原样保存（fitPlan() 可读回），不重读 env。
    return std::unique_ptr<AmplitudeRuntime>(
        new AmplitudeRuntime(program_, plan));
}

const AmpProgram& RuntimeBuilder::program() const
{
    if (!program_)
        throw std::runtime_error("RuntimeBuilder: no AmpProgram");
    return *program_;
}

}  // namespace ctpwa
