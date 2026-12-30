// src/runtime/ExecutionPlan.cu — 运行期策略解析、batch 执行计划与 Fit/Resident 计划
// （M2 / Phase 2A + Phase 2C）
//
// 本文件是运行期尺寸/偏移/字节预算/workspace 布局的**唯一来源**：
//   * resolveRuntimeSpec：把 RuntimeSpec 映射到当前 .so 实际可执行的档位；
//     不可执行组合显式抛 std::runtime_error（不静默 fallback）；Phase 2C 合并了
//     旧 Runtime.cu 的 resolve_fit_runtime_spec（FitResident 允许 n_gpus>=1 与
//     double .so 的 precision=float 全 float 档）；
//   * buildBatchExecutionPlan：由 Profile + n_polar + n_events 派生 Batch/ToyMC
//     计划（events_per_gpu / offsets / A 表字节 / 强度输出字节 / workspace 布局）；
//   * buildFitExecutionPlan：由 RuntimeSpec + AmpProgram + RuntimeEventLayout 派生
//     Fit/Resident 完整内存账本（resident A / SL 峰值 / cas 辅助 / runtime cache /
//     NLL / Hessian 持久+瞬态 / Output 分块+全量 / 批扫描 A 与 workspace / 单 scan
//     上下文 cache / Gram 持久+构建工作区 / 分块 / 放置）；MemoryLedger 按 region
//     对账实际分配；
//   * splitEventsAcrossGpus / makeRuntimeEventLayout：原 FitAllocationAdapter 中的
//     事件分卡与 resident 布局构造规则迁入计划层（task-32 删除适配器后仍可用）。
//   * Phase 2C 复审加固（v2.1）：env 在计划构建入口**一次**冻结为 ExecutionPolicy
//     （include/runtime/ExecutionPolicy.h）；analyze_static_model 与各预算公式只消费
//     冻结值，不再二次 getenv；18 个 region 固定顺序见 buildFitExecutionPlan()；
//     hessian_transient / output_full / gram_workspace 把写出、Gram、Hessian 的
//     全部临时分配纳入账本；多卡 reduce scratch 在 runtime_cache / nll_workspace /
//     scan_runtime_cache 中显式计入；scan_runtime_cache 按唯一 scan context 计。
//
// 口径说明（与 M2/2A 交接及 analysis 旧路径对齐）：
//   * Batch 偏移表与旧 `getIntensity` / `EventLayout` 一致：
//       events_offsets[g] = {0, n_g}
//       amp_offsets[g]    = {0, n_g * n_polar * n_amplitudes}   （元素数）
//   * amp_elem_bytes = resolved.float_amps ? 8 : (native float .so ? 8 : 16)：
//       CPU 构建恒 double → 16B；CUDA double .so + hybrid/float → float2(8B)；
//       CUDA double .so + double → 16B；CUDA float .so → 8B。
//   * 强度输出恒为 double[n_g]（公共接口返回 CPU float64 [N]），独立输出预算。
//   * workspace = theta + v_ext + upcast 三区，每区 256B 对齐（唯一布局来源）。
//   * Fit/Resident 计划公式（全部只在本文件计算；runtime/analysis 只消费）：
//       resident_a        = amp_offsets[g].back() * amp_elem_bytes（exact）
//       sl_table_peak     = n_resident[g] * n_polar * sl_peak_rows * 16
//                           sl_peak_rows 由 chain×JP SL 行数（nSL*nSigma）与
//                           early_sl_release + plan keep 规则（等价旧 planCasKeep）
//                           的峰值累计得到；early = program.earlyStaticSLReleaseEnabled()
//                           && !policy.keep_slamp，early=false（trans/var_equal
//                           关闭逐 JP 早释放，或 env CTPWA_KEEP_SLAMP）时为全表
//                           Σ nSL*nSigma（计划预算取全表保守上界）。
//       sl_table_aux      = Σ_cas（σ 动量数组 nSigma*nEv*n_particles*32 +
//                           d_mom_structs/d_mom_tab/d_sign_tab/d_decayNodes/
//                           d_slCombination/d_polarization_map）上界；cas 释放后
//                           仅保留 σ=0 动量，本预算取全量上界（安全）。
//       sl_scratch_peak   = max_cas( min(nEv, SL 批上限) * fast_slamp_scratch_per_sl
//                           * 16 + fast_slamp_table_bytes )（FastSLAmp 单核瞬时
//                           per-batch scratch + 每次调用的 Wigner-D/CG/球谐表；
//                           CTPWA_SL_BATCH_MB 控制单批 scratch 上限；预算公式与
//                           include/amplitude/SLAmpBudget.h 共享）。
//       runtime_cache     = Σ_blocks [d_resonances + d_all_params + d_all_channels
//                           （channels + AST aux 上界）] + **offset caches**
//                           （d_ev_off_cache_/d_amp_off_cache_ 始终计入：getAmps/
//                           computeBlockAmplitudes 在 n_theta==0 也上传 offsets，
//                           字节 = (max(1,ev_off_size)+max(1,amp_off_size))*4）
//                           + θ>0 时 Σ_blocks maps + ad_desc + params/grad_per_gpu +
//                           nEv*Σ_blocks(n_free>0)(dF + d_T + prop6 + kin + static)
//                           （dF/prop6/kin/static 的开关与 AmpCalc::reComputeAmps
//                           逐项一致：CTPWA_NO_PROP6/NO_KIN/NO_STATIC）。
//                           模型 AST aux 的保守上界见 blockAuxUpperDoubles()：
//                           BWR≈78k doubles、Flatte≈O(P³)、GS≈0.9M doubles（实测）；
//                           计划按类型给足上界（实际报告 ≤ 计划）。
//       nll_workspace     = NLLPersistentWorkspace 持久/scratch 缓冲公式（按
//                           float/double 精度路径 + primary 专属 d_grad_global/
//                           d_grad_res/FitWorkspace/扩展向量等上界；实际报告 ≤ 计划）。
//       hessian_workspace = HessianWorkspace 公式（P=n_theta，nAmp；hess/mixed/
//                           phsp/cons/quad/grad；仅 primary）。
//       output_workspace  = 写出分块上界（chunk=min(write_result_batch_events,nPhsp)；
//                           OutputWorkspace：amp upcast + total + partial + interf）。
//       output_full       = 全量写出缓冲上界：max(result_final+result_partial+momenta,
//                           interf_total+interf_partial+pairs+upcast)+misc；
//                           momenta=n_total[g]*n_config_particles*32（全部样本事件，
//                           config Particles 全量）；misc=npart*8+npairs*4+nAmp*32+80。
//       batch_a           = max(ceil(batch_scan_events/n_gpus), stream_events_gpu, 1)
//                           * n_polar * n_amp * amp_elem_bytes（每卡上限）。
//       scan_workspace    = batch_scan_events*(n_polar*16 + n_polar*n_amp*16
//                           + upcast?n_polar*n_amp*16:0 + 8)
//                           + (primary? n_theta*8 : 0)（BatchIntegrals/MatrixErrors
//                           每卡瞬态 ws_* + AtTheta theta_dev）。
//       scan_runtime_cache= 唯一 batch-scan 上下文（n_gpus 全量）上界：
//                           ampcalc_cache_for_gpu(nEv=batch_a_events_gpu,n_gpus)
//                           + batch_a_events_gpu*n_polar*full_sl_rows*16
//                           + cas_aux_for_gpu(nEv=batch_a_events_gpu)
//                           + sl_scratch_peak_for_gpu(model,batch_a_events_gpu)
//                           （primary&&n_gpus>1 的 reduce scratch 已含在 ampcalc 项内，
//                           并单独以 scan_reduce_scratch_bytes 暴露为子集）。
//       batch_api_cache   = batch API 上下文（fit runtime 懒建；固定 1 GPU/device 0）
//                           上界；N=fit.batch_api_max_events=max_g(batch_a_events_gpu)：
//                           ampcalc_cache_for_gpu(model,N,...,n_gpus=1,primary=true)
//                           + N*n_polar*full_sl_rows*16
//                           + cas_aux_for_gpu(model,N)
//                           + sl_scratch_peak_for_gpu(model,N)
//                           + N*n_polar*n_amp*amp_elem_bytes(resolved)
//                           + workspace（与 BatchExecutionPlan 1-GPU 布局同口径：
//                             align256(n_theta*8)+align256(n_amp*16)
//                             +upcast?align256(N*n_polar*n_amp*16):0）
//                           + N*8；仅 device 0 非零，其余卡 0。
//       gram / gram_double= nAmp²*16（primary；streaming 另加 double 版）。
//       gram_workspace    = max(resident_ws, stream_ws)（Gram 构建/重建工作区包络；
//                           resident: chunk*nP*nA*16+nA²*16+(nA==1?4096:0)+peer；
//                           stream: upcast+scaled+m_c+batch_d+m_d+peer）。
//       hessian_transient = Hessian 调用期瞬态（vv/segment + unified + remote +
//                           peer scratch + db weights + 返回张量；详见
//                           hessian_transient_for_gpu() 注释）。
//       input_weights     = Σ_all_samples events[g][*] * 8（EventData 原始权重上界）。
//       theta             = n_theta*8（primary）。
//     分块策略（不查空闲显存；env 在计划构建期一次冻结；Hessian chunks 来自 policy）：
//       write_result_batch_events：CTPWA_WR_BATCH>0 优先；否则 100000 与
//           200MB/per_ev（per_ev=nPolar*nAmp*8+npartials*8+8）取小，下限 2000；
//       phsp_gram_batch_events：min(150000, 512MB/(nPolar*nAmp*16))，下限 1；
//       phsp_stream_batch_events：min(100000, 200MB/(nPolar*nAmp*8))，下限 2000；
//       batch_scan_events：CTPWA_TRUTH_BATCH>0 优先；否则
//           min(100000, max(已知样本事件数))（data/phsp/bkg 各自的总事件数取最大；
//           外部 truth 文件更大时由 BatchIntegrals 按该 chunk 分批，仍受计划约束，
//           小样本不再按 100000 虚高预算）。
//       hessian_segment/unified_chunk_events：CTPWA_HESS_CHUNK / CTPWA_UH_CHUNK>0
//           覆盖；否则 min(50000/150000, max(1, 已知样本总事件数最大值))。
//   * CTPWA_JIT=1（policy.jit=true）的 JIT 物化缓存未纳入上述公式：
//     buildFitExecutionPlan 显式抛错（默认 JIT 关闭；需 JIT 时请先扩展预算公式）。
//   * 多卡 reduce scratch：runtime_cache 的 ampcalc_cache_for_gpu 在 primary 且
//     n_gpus>1 且 n_theta>0 时 + n_theta*8（d_grad_per_gpu_）；nll_workspace 在
//     primary 且 n_gpus>1 时 + 3*n_amp*kComplexElemBytes（d_P_part/d_grad_per_gpu/
//     d_grad_bkg_per_gpu）。
//   * v2.2：offset cache 项移出 θ>0 分支，始终计入 runtime_cache / scan_ampcalc_cache /
//     batch_api_ampcalc_cache；fit runtime 的 batch API 上下文懒建，其全部驻留
//     metadata/SL/aux/scratch/A/workspace/output 归入 `batch_api_cache`。
//   * 空 batch（Batch 计划 N=0）合法：保留结构；Fit 计划要求每卡 n_resident[g]>0
//     （空 GPU 分片显式 fail-fast，见 buildFitExecutionPlan 注释）。

#include <runtime/ExecutionPlan.h>

#include <CudaCompat.h>   // 非 CUDA 构建的 float2/cuDoubleComplex + CTPWA_HAS_CUDA
#include <Resonance.cuh>  // DeviceResonance / ResModelType（纯 host）
#include <SymbolicDiff.cuh>  // buildModelAST / Q0MassDep（aux 预算与实际构造同源）
#include <amplitude/SLAmpBudget.h>
#include <config/ThetaLayout.h>
#include <runtime/AmpProgram.h>

#include <algorithm>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace ctpwa {

namespace {

// ---- 编译期后端/精度事实（与 ComplexType.h 的 ctIsFloatComplex 同口径；
//      不 include ComplexType.h，保证本 TU 可脱离 torch 纯 host 编译）----
#if defined(CTPWA_HAS_CUDA)
constexpr bool kCompiledCuda = true;
#  if defined(CTPWA_DOUBLE_COMPLEX)
constexpr bool kCompiledFloatSo = false;
#  else
constexpr bool kCompiledFloatSo = true;
#  endif
#else
constexpr bool kCompiledCuda = false;
constexpr bool kCompiledFloatSo = false;
#endif

constexpr std::size_t kFloatAmpElemBytes = 8;    // float2
constexpr std::size_t kComplexElemBytes = kCompiledFloatSo ? 8 : 16;  // ctComplex
constexpr std::size_t kSlElemBytes = 16;         // thrust::complex<double>（SL 表恒 16B）
constexpr std::size_t kDoubleBytes = 8;
constexpr std::size_t kLorentzBytes = 32;        // LorentzVector(E,Px,Py,Pz)
constexpr std::size_t kDeviceMomentaBytes = 16;  // DeviceMomenta(ptr + 2 ints)
constexpr std::size_t kDecayNodeBytes = 64;      // DecayNode(sizeof≈64；保守)
constexpr std::size_t kSlStructBytes = 8;        // SL(2 ints)
constexpr std::size_t kAdBlockDescBytes = 512;   // ADBlockDesc(sizeof≈272；保守)
constexpr std::size_t kSlBatchCapBytes = 2ULL << 30;
constexpr std::size_t kPhspGramCapBytes = 512ULL * 1024ULL * 1024ULL;
constexpr std::size_t kWriteResultBudgetBytes = 200ULL * 1024ULL * 1024ULL;
constexpr std::size_t kPhspStreamBudgetBytes = 200ULL * 1024ULL * 1024ULL;

std::string normalizedToken(const std::string& s)
{
    std::size_t b = 0;
    std::size_t e = s.size();
    while (b < e && std::isspace(static_cast<unsigned char>(s[b]))) ++b;
    while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1]))) --e;
    std::string out;
    out.reserve(e - b);
    for (std::size_t i = b; i < e; ++i)
        out.push_back(static_cast<char>(
            std::tolower(static_cast<unsigned char>(s[i]))));
    return out;
}

std::size_t align256(std::size_t bytes)
{
    return (bytes + 255u) & ~static_cast<std::size_t>(255u);
}

bool env_present(const char* name)
{
    return std::getenv(name) != nullptr;
}

int env_positive_int(const char* name, int fallback)
{
    if (const char* e = std::getenv(name)) {
        const int v = std::atoi(e);
        if (v > 0) return v;
    }
    return fallback;
}

// 与 src/model/JITCustom.cu::jitEnabled 同口径：默认关；CTPWA_JIT=1 且
// CTPWA_NO_JIT!=1 时开启。
bool jit_enabled_by_env()
{
    if (const char* off = std::getenv("CTPWA_NO_JIT")) {
        if (off[0] == '1') return false;
    }
    if (const char* on = std::getenv("CTPWA_JIT")) return on[0] == '1';
    return false;
}

std::size_t amp_elem_bytes(const ResolvedRuntimeSpec& r)
{
    return r.float_amps ? kFloatAmpElemBytes : kComplexElemBytes;
}

std::size_t df_elem_bytes(const ResolvedRuntimeSpec& r)
{
    return r.d_f_float ? kFloatAmpElemBytes : kComplexElemBytes;
}

// ---- 布局校验与计数 ----

struct LayoutCounts {
    std::vector<int> n_phsp;
    std::vector<int> n_data;
    std::vector<int> n_bkg;
    std::vector<int> n_resident;
    std::vector<int> n_total;  // 每卡全部样本事件数（events_offsets.back()）
    std::size_t total_events = 0;
};

// 校验 RuntimeEventLayout 结构/偏移自洽；不合法抛 std::runtime_error。
// 口径与 EventData::build_resident_layout 完全一致（见 EventData.h 文件头）。
LayoutCounts validate_layout(const RuntimeEventLayout& layout, int n_polar,
                             int n_amplitudes, bool streaming, const char* who)
{
    const std::string prefix = std::string(who) + ": ";
    if (n_polar <= 0)
        throw std::runtime_error(prefix + "n_polar must be >= 1 (got " +
                                 std::to_string(n_polar) + ")");
    if (n_amplitudes <= 0)
        throw std::runtime_error(prefix + "n_amplitudes must be >= 1 (got " +
                                 std::to_string(n_amplitudes) + ")");
    if (layout.n_gpus < 1)
        throw std::runtime_error(prefix + "layout.n_gpus must be >= 1 (got " +
                                 std::to_string(layout.n_gpus) + ")");
    const int ng = layout.n_gpus;
    if (static_cast<int>(layout.events.size()) != ng)
        throw std::runtime_error(
            prefix + "layout.events size (" + std::to_string(layout.events.size()) +
            ") != n_gpus (" + std::to_string(ng) + ")");
    if (static_cast<int>(layout.events_offsets.size()) != ng)
        throw std::runtime_error(
            prefix + "layout.events_offsets size (" +
            std::to_string(layout.events_offsets.size()) + ") != n_gpus (" +
            std::to_string(ng) + ")");
    if (static_cast<int>(layout.amp_offsets.size()) != ng)
        throw std::runtime_error(
            prefix + "layout.amp_offsets size (" +
            std::to_string(layout.amp_offsets.size()) + ") != n_gpus (" +
            std::to_string(ng) + ")");

    LayoutCounts out;
    out.n_phsp.assign(static_cast<std::size_t>(ng), 0);
    out.n_data.assign(static_cast<std::size_t>(ng), 0);
    out.n_bkg.assign(static_cast<std::size_t>(ng), 0);
    out.n_resident.assign(static_cast<std::size_t>(ng), 0);
    out.n_total.assign(static_cast<std::size_t>(ng), 0);
    const long long pa = static_cast<long long>(n_polar) *
                         static_cast<long long>(n_amplitudes);

    for (int g = 0; g < ng; ++g) {
        const std::size_t gi = static_cast<std::size_t>(g);
        const std::string gctx = prefix + "gpu " + std::to_string(g);
        const auto& ev = layout.events[gi];
        if (ev.empty())
            throw std::runtime_error(gctx + ": events row is empty (expected {nPhsp,nData,nBkg,...})");
        for (std::size_t j = 0; j < ev.size(); ++j) {
            if (ev[j] < 0)
                throw std::runtime_error(gctx + ": events[" + std::to_string(j) +
                                         "] is negative (" + std::to_string(ev[j]) + ")");
        }
        out.n_phsp[gi] = ev.size() > 0 ? ev[0] : 0;
        out.n_data[gi] = ev.size() > 1 ? ev[1] : 0;
        out.n_bkg[gi] = ev.size() > 2 ? ev[2] : 0;

        long long ev_sum = 0;
        for (std::size_t j = 0; j < ev.size(); ++j) ev_sum += ev[j];
        {
            long long res = 0;
            for (std::size_t j = streaming ? 1u : 0u; j < ev.size(); ++j)
                res += ev[j];
            out.n_resident[gi] = static_cast<int>(res);
        }
        out.n_total[gi] = static_cast<int>(ev_sum);
        out.total_events += static_cast<std::size_t>(ev_sum);

        // events_offsets：{0, N_phsp, N_phsp+N_data, ...}
        const auto& eoff = layout.events_offsets[gi];
        if (eoff.size() != ev.size() + 1)
            throw std::runtime_error(
                gctx + ": events_offsets size (" + std::to_string(eoff.size()) +
                ") != events size + 1 (" + std::to_string(ev.size() + 1) + ")");
        if (eoff[0] != 0)
            throw std::runtime_error(gctx + ": events_offsets[0] must be 0 (got " +
                                     std::to_string(eoff[0]) + ")");
        long long acc = 0;
        for (std::size_t j = 0; j < ev.size(); ++j) {
            if (eoff[j + 1] < eoff[j])
                throw std::runtime_error(gctx + ": events_offsets is not non-decreasing");
            acc += ev[j];
            if (static_cast<long long>(eoff[j + 1]) != acc)
                throw std::runtime_error(
                    gctx + ": events_offsets[" + std::to_string(j + 1) + "]=" +
                    std::to_string(eoff[j + 1]) + " != cumulative events (" +
                    std::to_string(acc) + ")");
        }

        // amp_offsets：常驻 A 表元素偏移（元素数）
        const auto& aoff = layout.amp_offsets[gi];
        if (aoff.size() != ev.size() + 1)
            throw std::runtime_error(
                gctx + ": amp_offsets size (" + std::to_string(aoff.size()) +
                ") != events size + 1 (" + std::to_string(ev.size() + 1) + ")");
        if (aoff[0] != 0)
            throw std::runtime_error(gctx + ": amp_offsets[0] must be 0 (got " +
                                     std::to_string(aoff[0]) + ")");
        long long aacc = 0;
        if (streaming) {
            // 流式：amp_offsets = {0, 0, N_data*PA, (N_data+N_bkg)*PA, ...}
            if (static_cast<long long>(aoff[1]) != 0)
                throw std::runtime_error(
                    gctx + ": streaming amp_offsets[1] must be 0 (got " +
                    std::to_string(aoff[1]) + ")");
            for (std::size_t j = 1; j < ev.size(); ++j) {
                aacc += static_cast<long long>(ev[j]) * pa;
                if (static_cast<long long>(aoff[j + 1]) != aacc)
                    throw std::runtime_error(
                        gctx + ": streaming amp_offsets[" + std::to_string(j + 1) +
                        "]=" + std::to_string(aoff[j + 1]) +
                        " != resident A cumulative (" + std::to_string(aacc) + ")");
            }
        } else {
            for (std::size_t j = 0; j < ev.size(); ++j) {
                aacc += static_cast<long long>(ev[j]) * pa;
                if (static_cast<long long>(aoff[j + 1]) != aacc)
                    throw std::runtime_error(
                        gctx + ": amp_offsets[" + std::to_string(j + 1) + "]=" +
                        std::to_string(aoff[j + 1]) + " != N_j*PA (" +
                        std::to_string(aacc) + ")");
            }
        }
        if (aacc > static_cast<long long>(std::numeric_limits<int>::max()))
            throw std::runtime_error(gctx + ": resident A elements overflow int (" +
                                     std::to_string(aacc) + ")");
    }
    return out;
}

bool layout_equals(const RuntimeEventLayout& a, const RuntimeEventLayout& b)
{
    return a.n_gpus == b.n_gpus && a.events == b.events &&
           a.events_offsets == b.events_offsets && a.amp_offsets == b.amp_offsets;
}

// ---- 分块策略（与现有 ResultBuilder/PhspGram/OutputWorkspace/BatchIntegrals 对齐；
//      不查空闲显存）----

int compute_write_result_batch_events(int n_polar, int n_amp, int n_partials)
{
    int cap = 100000;
    if (const char* e = std::getenv("CTPWA_WR_BATCH")) {
        const int v = std::atoi(e);
        if (v > 0) return v;
        return cap;  // 与旧实现一致：env 存在但非法值时不走 200MB 预算分支
    }
    const long long per_ev_bytes =
        static_cast<long long>(n_polar) * n_amp * 8;
    if (per_ev_bytes > 0) {
        const long long per_ev = per_ev_bytes +
                                 static_cast<long long>(n_partials) * 8 + 8;
        const long long budget = static_cast<long long>(kWriteResultBudgetBytes);
        long long n = per_ev > 0 ? budget / per_ev : cap;
        if (n < 2000) n = 2000;
        if (n < cap) cap = static_cast<int>(n);
    }
    return cap;
}

int compute_phsp_gram_batch_events(int n_polar, int n_amp)
{
    const long long per_event = static_cast<long long>(n_polar) * n_amp * 16;
    const long long budget = static_cast<long long>(kPhspGramCapBytes);
    long long n = per_event > 0 ? budget / per_event : 150000;
    n = std::min<long long>(150000, std::max<long long>(1, n));
    return static_cast<int>(n);
}

int compute_phsp_stream_batch_events(int n_polar, int n_amp)
{
    const int kPhspBatch = 100000;
    const long long per_ev_bytes =
        static_cast<long long>(n_polar) * n_amp * 8;
    int batch_cap = kPhspBatch;
    if (per_ev_bytes > 0) {
        long long cap = static_cast<long long>(kPhspStreamBudgetBytes) / per_ev_bytes;
        if (cap < 2000) cap = 2000;
        if (cap < batch_cap) batch_cap = static_cast<int>(cap);
    }
    return batch_cap;
}

// config 自带 aux（Custom/Hist/Interp）之外预留的保守 doubles 余量。
constexpr std::size_t kConfigAuxReserveDoubles = 1024;

// 内置模型的符号微分 aux 大小取决于 Lmin（BWR 宽度 Bf(Lmin) 展开）；高自旋
// (J>=4) 时远大于旧的固定上界 120000。计划与实际 addBlock 必须以同一套参数
// 构建 AST 才能对账：这里复刻 AmpCalc::addBlock 的 L/Lmin/d/has_bf/q0 质量
// 依赖解析，并直接调用 buildModelAST 取 actual 大小。非内置模型（Hist/Custom/
// Interp）仍沿用 config aux + 保守余量。
std::size_t resonance_aux_doubles(const Resonance& res,
                                  const AmpProgramChain& chain,
                                  const std::vector<Particle>& particles,
                                  bool lift)
{
    const ResModelType t = res.getModelType();
    const bool builtin = (t == ResModelType::BWR || t == ResModelType::BW ||
                          t == ResModelType::ONE || t == ResModelType::Flatte ||
                          t == ResModelType::GS);
    const std::size_t pre = res.getAuxData().size();
    if (!builtin || pre > 0)
        return pre + (builtin ? 0 : kConfigAuxReserveDoubles);

    const auto& opts = res.getOptions();
    int L = (t == ResModelType::BWR) ? 1 : 2;
    auto it = opts.find("L");
    if (it != opts.end()) L = std::stoi(it->second);
    double dd = 3.0;
    it = opts.find("d");
    if (it != opts.end()) dd = std::stod(it->second);
    bool has_bf = true;
    it = opts.find("has_bf");
    if (it != opts.end())
        has_bf = (it->second == "1" || it->second == "true");

    const DecayNodeHost* own_node = nullptr;
    for (const auto& node : chain.nodes) {
        if (node.mother == res.getTag()) {
            own_node = &node;
            break;
        }
    }
    int Lmin = -1;
    if (own_node != nullptr) {
        for (const SL& sl : own_node->amp.getSL())
            if (Lmin < 0 || sl.L < Lmin) Lmin = sl.L;
        if (Lmin < 0) Lmin = 0;
    } else {
        Lmin = L;
    }

    // 与 AmpCasDecay::getDaughterMassDep 同规则：固定质量 → FixedMass；
    // 子粒子 = 目标共振态 → M0Param；其余 → EventMass。
    Q0MassDep md1 = Q0MassDep::EventMass, md2 = Q0MassDep::EventMass;
    double m1f = 0.0, m2f = 0.0;
    if (own_node != nullptr) {
        auto dep = [&](const std::string& name) {
            double mass = -1.0;
            for (const Particle& p : particles)
                if (p.name == name) { mass = p.mass; break; }
            if (mass > 0.0) return std::pair<Q0MassDep, double>{
                Q0MassDep::FixedMass, mass};
            if (name == res.getTag()) return std::pair<Q0MassDep, double>{
                Q0MassDep::M0Param, 0.0};
            return std::pair<Q0MassDep, double>{Q0MassDep::EventMass, 0.0};
        };
        auto p1 = dep(own_node->daug1);
        auto p2 = dep(own_node->daug2);
        md1 = p1.first; m1f = p1.second;
        md2 = p2.first; m2f = p2.second;
    }

    std::vector<double> cf;
    for (const auto& ch : res.getChannels()) {
        cf.push_back(ch.first);
        cf.push_back(ch.second);
    }
    const int P = static_cast<int>(res.getOrderedParams().size());
    const int nch = static_cast<int>(res.getChannels().size());
    std::size_t doubles = 0;
    {
        const auto aux = buildModelAST(t, L, Lmin, dd, P, nch, cf,
                                       md1, m1f, md2, m2f, has_bf, false);
        doubles += aux.size();
    }
    if (lift) {
        const auto aux2 = buildModelAST(t, L, Lmin, dd, P, nch, cf,
                                        md1, m1f, md2, m2f, has_bf, true);
        doubles += aux2.size();
    }
    return doubles;
}

// ---- 计划构建内部结构 ----

struct ChainBudgetInfo {
    int n_sigma = 1;
    int n_slcombs = 0;
    int n_nodes = 0;
    int n_particles = 0;            // 该 chain 的 cas 索引空间粒子数（节点 ∪ 末态）
    std::size_t sl_slots = 0;       // Σ len(sl_combinations)
    ctpwa::FastSLAmpBudget fast_sl; // 唯一 FastSLAmp 路径的 scratch/table 预算
};

struct BlockBudgetInfo {
    int chain_program_index = -1;
    int n_free = 0;   // 本地导数布局条目数（own ∪ ghost ∪ 广播 owner 槽）
    int n_local = 0;  // 参数更新 map 条目数（own ∪ ghost）
    int n_res = 0;
    int n_sl = 0;
    int n_sigma = 1;
    int n_nodes = 0;
    bool has_bwr = false;
    std::size_t meta_always = 0;  // d_resonances + d_all_params + d_all_channels（每块每卡）
    std::size_t meta_maps = 0;    // res_idx/param_idx/global_offset + param_map/global_idx
    std::size_t d_t_per_ev = 0;
    std::size_t df_per_ev = 0;
    std::size_t prop6_per_ev = 0;
    std::size_t kin_per_ev = 0;
    std::size_t static_per_ev = 0;
};

struct FitStaticModel {
    std::vector<ChainBudgetInfo> chains;
    std::vector<BlockBudgetInfo> blocks;
    std::size_t full_sl_rows = 0;   // Σ_chain nSL*nSigma
    std::size_t sl_peak_rows = 0;   // early release 峰值 / 全表
    int n_particles = 0;
    int n_blocks_with_free = 0;
    // unified Hessian 瞬态预算的静态模型系数（见 hessian_transient_for_gpu）：
    //   uh_sum_nt             = Σ_{n_free>0} n_free * max(1, n_res)（NT 上界）
    //   uh_sum_nt_pol         = uh_sum_nt * n_polar
    //   uh_sum_nsl_npr_nsigma = Σ_{n_free>0} nSL * n_free * nSigma
    //   uh_sum_nres           = Σ_{n_free>0} n_res
    std::size_t uh_sum_nt = 0;
    std::size_t uh_sum_nt_pol = 0;
    std::size_t uh_sum_nsl_npr_nsigma = 0;
    std::size_t uh_sum_nres = 0;
};

FitStaticModel analyze_static_model(const AmpProgram& program, std::size_t dF_elem,
                                    const ExecutionPolicy& policy)
{
    const auto& chains = program.chains();
    const auto& blocks = program.blocks();
    const ParameterPlan& plan = program.parameterPlan();
    const int n_polar = program.nPolarizations();
    const int n_blocks = static_cast<int>(blocks.size());
    const int n_chains = static_cast<int>(chains.size());

    FitStaticModel out;
    out.chains.resize(static_cast<std::size_t>(n_chains));
    std::set<std::string> all_particles;
    std::set<std::string> final_particles(program.finalStateOrder().begin(),
                                          program.finalStateOrder().end());
    for (std::size_t ci = 0; ci < chains.size(); ++ci) {
        const AmpProgramChain& chain = chains[ci];
        if (chain.nodes.empty())
            throw std::runtime_error(
                "buildFitExecutionPlan: chain program " + std::to_string(ci) +
                " ('" + chain.chain_name + "') has no decay nodes");
        if (chain.n_slcombs < 0)
            throw std::runtime_error(
                "buildFitExecutionPlan: chain program " + std::to_string(ci) +
                " has negative n_slcombs");
        if (chain.n_sigma < 1)
            throw std::runtime_error(
                "buildFitExecutionPlan: chain program " + std::to_string(ci) +
                " n_sigma must be >= 1 (got " + std::to_string(chain.n_sigma) + ")");
        if (static_cast<int>(chain.sl_combinations.size()) != chain.n_slcombs)
            throw std::runtime_error(
                "buildFitExecutionPlan: chain program " + std::to_string(ci) +
                " sl_combinations size (" +
                std::to_string(chain.sl_combinations.size()) +
                ") != n_slcombs (" + std::to_string(chain.n_slcombs) + ")");
        ChainBudgetInfo cb;
        cb.n_sigma = chain.n_sigma;
        cb.n_slcombs = chain.n_slcombs;
        cb.n_nodes = static_cast<int>(chain.nodes.size());
        for (const auto& combo : chain.sl_combinations) {
            if (combo.size() != chain.nodes.size())
                throw std::runtime_error(
                    "buildFitExecutionPlan: chain program " + std::to_string(ci) +
                    " sl_combinations entry length != node count");
            cb.sl_slots += combo.size();
        }
        cb.fast_sl = ctpwa::fast_slamp_budget_for_chain(chain);
        if (cb.n_slcombs > 0 && cb.fast_sl.scratch_per_sl == 0) {
            throw std::runtime_error(
                "buildFitExecutionPlan: chain program " + std::to_string(ci) +
                " ('" + chain.chain_name +
                "') has invalid FastSLAmp budget (empty SL table or node graph)");
        }
        out.full_sl_rows +=
            static_cast<std::size_t>(cb.n_slcombs) * static_cast<std::size_t>(cb.n_sigma);
        std::set<std::string> chain_particles = final_particles;
        for (const DecayNodeHost& node : chain.nodes) {
            all_particles.insert(node.mother);
            all_particles.insert(node.daug1);
            all_particles.insert(node.daug2);
            chain_particles.insert(node.mother);
            chain_particles.insert(node.daug1);
            chain_particles.insert(node.daug2);
        }
        cb.n_particles = static_cast<int>(chain_particles.size());
        out.chains[static_cast<std::size_t>(ci)] = cb;
    }
    for (const std::string& name : program.finalStateOrder()) all_particles.insert(name);
    out.n_particles = static_cast<int>(all_particles.size());

    // ---- block 级 free/local/conjugate 映射：统一由 buildBlockThetaLayouts 派生
    //      （与 AmpCalc::rebuildBlockThetaLayouts / Runtime::derivative_blocks 同源；
    //      既是 owner 又是广播成员的 block 取"自己的槽 ∪ 广播 owner 槽"并集）----
    std::vector<ctpwa::ThetaLayoutSlot> layout_slots;
    layout_slots.reserve(plan.theta.slots.size());
    for (const ThetaSlot& s : plan.theta.slots) {
        if (s.block_index < 0 || s.block_index >= n_blocks)
            throw std::runtime_error(
                "buildFitExecutionPlan: ParameterPlan theta slot references invalid block " +
                std::to_string(s.block_index));
        layout_slots.push_back({s.block_index, s.resonance_index, s.param_index});
    }
    std::vector<ctpwa::ThetaLayoutGhost> layout_ghosts;
    layout_ghosts.reserve(plan.theta.var_equal_ghosts.size());
    for (const ThetaGhost& g : plan.theta.var_equal_ghosts) {
        if (g.member_block < 0 || g.member_block >= n_blocks)
            throw std::runtime_error(
                "buildFitExecutionPlan: var_equal ghost references invalid block " +
                std::to_string(g.member_block));
        layout_ghosts.push_back(
            {g.member_block, g.member_resonance, g.member_param, g.owner_slot});
    }
    std::vector<ctpwa::ThetaLayoutBroadcast> layout_broadcasts;
    layout_broadcasts.reserve(plan.theta.conjugate_broadcasts.size());
    for (const ThetaConjugateBroadcast& c : plan.theta.conjugate_broadcasts) {
        if (c.member_block < 0 || c.member_block >= n_blocks ||
            c.owner_block < 0 || c.owner_block >= n_blocks)
            throw std::runtime_error(
                "buildFitExecutionPlan: conjugate broadcast references invalid block");
        layout_broadcasts.push_back(
            {c.member_block, c.member_resonance, c.owner_block, c.owner_resonance});
    }
    std::vector<int> block_n_res(static_cast<std::size_t>(n_blocks), 0);
    for (int bi = 0; bi < n_blocks; ++bi)
        block_n_res[static_cast<std::size_t>(bi)] =
            static_cast<int>(blocks[static_cast<std::size_t>(bi)].resonances.size());
    const auto block_layouts = ctpwa::buildBlockThetaLayouts(
        n_blocks, block_n_res, layout_slots, layout_ghosts, layout_broadcasts);

    // ---- early SL keep（等价 FitAllocationAdapter::planCasKeep 的保守 superset）----
    std::vector<bool> block_keep(static_cast<std::size_t>(n_blocks), false);
    // 高自旋 BWR 的 AST 构造较贵；同一 chain 内同一共振态在多个组合 block 中
    // 只计算一次 aux 大小（名字/中间态 tag 唯一确定其模型选项与 Lmin）。
    std::map<std::string, std::size_t> aux_doubles_cache;
    for (int bi = 0; bi < n_blocks; ++bi) {
        for (const ResonanceBinding& rb : blocks[static_cast<std::size_t>(bi)].plan.resonances) {
            if (!rb.free_params.empty()) {
                block_keep[static_cast<std::size_t>(bi)] = true;
                break;
            }
        }
    }
    auto mark_keep = [&block_keep, n_blocks](int bi) {
        if (bi >= 0 && bi < n_blocks) block_keep[static_cast<std::size_t>(bi)] = true;
    };
    for (const ThetaSlot& s : plan.theta.slots) mark_keep(s.block_index);
    for (const ThetaGhost& g : plan.theta.var_equal_ghosts) mark_keep(g.member_block);
    for (const ThetaConjugateBroadcast& c : plan.theta.conjugate_broadcasts) {
        mark_keep(c.member_block);
        mark_keep(c.owner_block);
    }
    std::vector<bool> cas_keep(static_cast<std::size_t>(n_chains), false);
    for (int bi = 0; bi < n_blocks; ++bi) {
        if (!block_keep[static_cast<std::size_t>(bi)]) continue;
        const int ci = blocks[static_cast<std::size_t>(bi)].chain_program_index;
        if (ci < 0 || ci >= n_chains)
            throw std::runtime_error(
                "buildFitExecutionPlan: block " + std::to_string(bi) +
                " has invalid chain_program_index " + std::to_string(ci));
        cas_keep[static_cast<std::size_t>(ci)] = true;
    }
    std::size_t peak = 0;
    std::size_t retained = 0;
    // Phase 2C v2.1：early 由 program 静态属性与冻结的 env-only policy.keep_slamp
    // 推导（不再二次 getenv）。trans/var_equal 使 program.early=false，仅关闭逐 JP
    // 早释放；keep_slamp 只表示 CTPWA_KEEP_SLAMP（releaseStaticCasData 跳过释放）。
    const bool early =
        program.earlyStaticSLReleaseEnabled() && !policy.keep_slamp;
    for (int ci = 0; ci < n_chains; ++ci) {
        const std::size_t rows =
            static_cast<std::size_t>(out.chains[static_cast<std::size_t>(ci)].n_slcombs) *
            static_cast<std::size_t>(out.chains[static_cast<std::size_t>(ci)].n_sigma);
        if (!early) {
            retained += rows;
            peak = retained;
            continue;
        }
        peak = std::max(peak, retained + rows);
        if (cas_keep[static_cast<std::size_t>(ci)]) retained += rows;
    }
    out.sl_peak_rows = early ? peak : out.full_sl_rows;

    // ---- block 预算 ----
    out.blocks.resize(static_cast<std::size_t>(n_blocks));
    const bool no_prop6 = !policy.prop6;
    const bool no_kin = !policy.kin;
    const bool no_static = !policy.static_factors;
    for (int bi = 0; bi < n_blocks; ++bi) {
        const AmpProgramBlock& blk = blocks[static_cast<std::size_t>(bi)];
        const int ci = blk.chain_program_index;
        if (ci < 0 || ci >= n_chains)
            throw std::runtime_error(
                "buildFitExecutionPlan: block " + std::to_string(bi) +
                " has invalid chain_program_index " + std::to_string(ci));
        const ChainBudgetInfo& cb = out.chains[static_cast<std::size_t>(ci)];
        BlockBudgetInfo b;
        b.chain_program_index = ci;
        b.n_sl = blk.n_slcombs;
        b.n_sigma = cb.n_sigma;
        b.n_nodes = cb.n_nodes;
        b.n_res = static_cast<int>(blk.resonances.size());
        b.n_local = block_layouts[static_cast<std::size_t>(bi)].n_update;
        b.n_free = block_layouts[static_cast<std::size_t>(bi)].n_free;
        if (b.n_free < 0 || b.n_sl < 0)
            throw std::runtime_error(
                "buildFitExecutionPlan: block " + std::to_string(bi) +
                " has negative n_free/n_sl");
        if (b.n_free > 0) {
            out.n_blocks_with_free++;
            const std::size_t nt_upper =
                static_cast<std::size_t>(b.n_free) *
                static_cast<std::size_t>(std::max(1, b.n_res));
            out.uh_sum_nt += nt_upper;
            out.uh_sum_nt_pol += nt_upper * static_cast<std::size_t>(n_polar);
            out.uh_sum_nsl_npr_nsigma +=
                static_cast<std::size_t>(std::max(0, b.n_sl)) *
                static_cast<std::size_t>(b.n_free) *
                static_cast<std::size_t>(b.n_sigma);
            out.uh_sum_nres += static_cast<std::size_t>(std::max(0, b.n_res));
        }

        // metadata：d_resonances + d_all_params + d_all_channels（channels+aux+aux2）
        std::size_t params_doubles = 0;
        std::size_t channel_doubles = 0;
        std::size_t aux_doubles = 0;
        const AmpProgramChain& chain = program.chains()[
            static_cast<std::size_t>(ci)];
        for (const Resonance& r : blk.resonances) {
            params_doubles += r.getOrderedParams().size();
            channel_doubles += 2 * r.getChannels().size();
            const std::string aux_key = std::to_string(ci) + "\n" +
                                        r.getName() + "\n" + r.getTag();
            auto aux_it = aux_doubles_cache.find(aux_key);
            if (aux_it == aux_doubles_cache.end()) {
                aux_it = aux_doubles_cache.emplace(
                    aux_key,
                    resonance_aux_doubles(r, chain, program.particles(),
                                          policy.lift)).first;
            }
            aux_doubles += aux_it->second;
            if (r.getModelType() == ResModelType::BWR &&
                r.getOrderedParams().size() == 2) {
                b.has_bwr = true;
            }
        }
        b.meta_always =
            static_cast<std::size_t>(b.n_res) * sizeof(DeviceResonance) +
            params_doubles * kDoubleBytes +
            (channel_doubles + aux_doubles) * kDoubleBytes;
        // mapping：res_idx/param_idx/global_offset（n_local>0）+
        //          param_map/global_idx（n_free>0）；仅 θ>0 的 reComputeAmps 分配
        if (b.n_local > 0)
            b.meta_maps += 3 * static_cast<std::size_t>(b.n_local) * sizeof(int);
        if (b.n_free > 0)
            b.meta_maps += 2 * static_cast<std::size_t>(std::max(1, b.n_free)) *
                           sizeof(int);
        // batch 相关缓存（每事件系数）
        if (b.n_free > 0) {
            b.d_t_per_ev = static_cast<std::size_t>(n_polar) * kComplexElemBytes;
            b.df_per_ev = static_cast<std::size_t>(b.n_sl) *
                          static_cast<std::size_t>(b.n_free) *
                          static_cast<std::size_t>(b.n_sigma) *
                          dF_elem;
            if (b.has_bwr && !no_prop6)
                b.prop6_per_ev = static_cast<std::size_t>(std::max(1, b.n_res)) *
                                 static_cast<std::size_t>(b.n_sigma) * 8 * 8;
            if (!no_kin)
                b.kin_per_ev = static_cast<std::size_t>(b.n_sigma) *
                               static_cast<std::size_t>(b.n_nodes) * 4 * 8;
            if (!no_static && n_polar >= 2 && b.n_nodes <= 32)
                b.static_per_ev = static_cast<std::size_t>(b.n_sigma) *
                                  static_cast<std::size_t>(b.n_sl) * 2 * 8;
        }
        out.blocks[static_cast<std::size_t>(bi)] = b;
    }
    return out;
}

// AmpCalc 持久缓存上界（每卡）：
//   metadata_always（所有块）+ **offset caches**（始终计入：getAmps/
//   computeBlockAmplitudes 在 n_theta==0 也上传 offsets 到持久 d_ev_off_cache_/
//   d_amp_off_cache_；字节 = (max(1,ev_off_size)+max(1,amp_off_size))*4）+
//   θ>0 时的 maps/ad_desc/params+grad +
//   nEv * Σ_{n_free>0}(dF + d_T + prop6 + kin + static)；
//   多卡 reduce scratch：primary 且 n_gpus>1 且 n_theta>0 时 + n_theta*8
//   （d_grad_per_gpu_ 的 MultiGpuStorage reduce 中转缓冲，随 persistent 报告口径）。
std::size_t ampcalc_cache_for_gpu(const FitStaticModel& model, int n_ev,
                                  int n_theta, std::size_t ev_off_size,
                                  std::size_t amp_off_size, int n_gpus,
                                  bool is_primary)
{
    std::size_t total = 0;
    for (const BlockBudgetInfo& b : model.blocks) total += b.meta_always;
    const int n_custom = model.n_blocks_with_free;
    // d_ev_off_cache_ + d_amp_off_cache_（max(1,size)*4 each）：**始终计入**
    // （n_theta==0 时 computeBlockAmplitudes/getAmps 也会上传并复用 offset cache；
    // p2c-cache2 的 persistentCacheBreakdownPerGpu().offset_cache 同口径）。
    total += (std::max<std::size_t>(1, ev_off_size) +
              std::max<std::size_t>(1, amp_off_size)) * sizeof(int);
    if (n_theta > 0) {
        for (const BlockBudgetInfo& b : model.blocks) total += b.meta_maps;
        if (n_custom > 0)
            total += static_cast<std::size_t>(n_custom) * kAdBlockDescBytes;
        // d_params_per_gpu_ + d_grad_per_gpu_（每卡 n_theta doubles）
        total += 2 * static_cast<std::size_t>(n_theta) * kDoubleBytes;
        // 多卡归约 scratch：d_grad_per_gpu_.reduce_sum_to(primary, ...) 在 primary
        // 上惰性分配 n_theta*8（AmpCalc::persistentCacheBreakdownPerGpu 把它计入
        // params_per_gpu；计划在此显式预算，避免 multi-GPU 实际 > 计划）。
        if (is_primary && n_gpus > 1)
            total += static_cast<std::size_t>(n_theta) * kDoubleBytes;
    }
    for (const BlockBudgetInfo& b : model.blocks) {
        if (b.n_free <= 0) continue;
        total += static_cast<std::size_t>(n_ev) * b.d_t_per_ev;
        total += static_cast<std::size_t>(n_ev) * b.df_per_ev;
        total += static_cast<std::size_t>(n_ev) * b.prop6_per_ev;
        total += static_cast<std::size_t>(n_ev) * b.kin_per_ev;
        total += static_cast<std::size_t>(n_ev) * b.static_per_ev;
    }
    return total;
}

// cas 辅助表上界（每卡）：momenta 数组（σ=0..nSigma-1 全量）+ sign/mom_tab/
// decayNodes/slCombination/polarization_map。不含 SL 主表（见 sl_table_peak）。
std::size_t cas_aux_for_gpu(const FitStaticModel& model, int n_ev,
                            int n_polar_total, std::size_t pol_map_size)
{
    std::size_t aux = 0;
    for (const ChainBudgetInfo& c : model.chains) {
        if (n_ev > 0) {
            aux += static_cast<std::size_t>(c.n_sigma) *
                   static_cast<std::size_t>(n_ev) *
                   static_cast<std::size_t>(c.n_particles) * kLorentzBytes;
            aux += static_cast<std::size_t>(c.n_sigma) * kDeviceMomentaBytes;
        }
        aux += static_cast<std::size_t>(c.n_nodes) * kDecayNodeBytes;
        aux += c.sl_slots * kSlStructBytes;
        if (pol_map_size > 0)
            aux += pol_map_size * sizeof(int);
        else if (n_polar_total > 1)
            aux += static_cast<std::size_t>(n_polar_total) * sizeof(int);
        if (c.n_sigma > 1) {
            aux += static_cast<std::size_t>(c.n_sigma) * kDoubleBytes;
            aux += static_cast<std::size_t>(c.n_sigma) * kDeviceMomentaBytes;
        }
    }
    return aux;
}

// FastSLAmp 瞬时 scratch + per-call 表峰值上界（每卡；max over chains）。
// 公式与 computeSLAmpsImpl / SLAmpBudget.h 逐项一致：
//   n_events_batch = min(nEv, cap / (fast_scratch_per_sl * 16))
//   peak = n_events_batch * fast_scratch_per_sl * 16 + fast_table_bytes
// sl_batch_bytes 来自冻结的 ExecutionPolicy（CTPWA_SL_BATCH_MB 在计划期一次读取；
// 不再在此二次 getenv）。cas 构造后将收到同一 setSlBatchBytes 值。
std::size_t sl_scratch_peak_for_gpu(const FitStaticModel& model, int n_ev,
                                    std::uint64_t sl_batch_bytes)
{
    if (n_ev <= 0) return 0;
    int batch_size = 1000000;
    const std::size_t cap = static_cast<std::size_t>(sl_batch_bytes);
    std::size_t peak = 0;
    for (const ChainBudgetInfo& c : model.chains) {
        if (c.fast_sl.scratch_per_sl == 0) continue;  // no SL table / empty chain
        int bs = batch_size;
        const std::size_t per_batch =
            static_cast<std::size_t>(bs) * c.fast_sl.scratch_per_sl *
            kSlElemBytes;
        if (per_batch > cap) {
            const std::size_t denom = c.fast_sl.scratch_per_sl * kSlElemBytes;
            bs = static_cast<int>(std::max<std::size_t>(1, cap / denom));
        }
        const int nb = std::min(n_ev, bs);
        const std::size_t bytes =
            static_cast<std::size_t>(nb) * c.fast_sl.scratch_per_sl *
                kSlElemBytes +
            c.fast_sl.table_bytes;
        peak = std::max(peak, bytes);
    }
    return peak;
}

// batch API 上下文（fit runtime 懒建；固定 1 GPU/device 0）计划上界。
// N = fit.batch_api_max_events（= max_g(batch_a_events_gpu)）：
//   ampcalc    = ampcalc_cache_for_gpu(model,N,n_theta,ev_off_size,amp_off_size,
//                                      /*n_gpus=*/1,/*is_primary=*/true)
//   sl_peak    = N*n_polar*full_sl_rows*16
//   sl_aux     = cas_aux_for_gpu(model,N,n_polar_total,pol_map_size)
//   sl_scratch = sl_scratch_peak_for_gpu(model,N,policy.sl_batch_bytes)
//   a          = N*n_polar*n_amp*amp_elem_bytes(resolved)
//   workspace  = align256(n_theta*8) + align256(n_amp*kComplexElemBytes)
//                + (upcast ? align256(N*n_polar*n_amp*kComplexElemBytes) : 0)
//                （upcast = resolved.float_amps && !kCompiledFloatSo；与
//                 BatchExecutionPlan 1-GPU workspace 布局逐项一致）
//   output     = N*8
//   total      = ampcalc+sl_peak+sl_aux+sl_scratch+a+workspace+output
// 说明：ev_off_size/amp_off_size 传 g==0 的 layout offsets 尺寸（样本数+1，≥2），
// 而 batch API 实际 BatchExecutionPlan 单样本 offsets 为 {0,n}（size=2）→ 实际
// offset cache ≤ 计划（保守）；scan/batch 实际 offset cache 同理 ≤ 计划。
struct BatchApiCacheBudget {
    int max_events = 0;
    std::size_t ampcalc = 0;
    std::size_t sl_peak = 0;
    std::size_t sl_aux = 0;
    std::size_t sl_scratch = 0;
    std::size_t a = 0;
    std::size_t workspace = 0;
    std::size_t output = 0;
    std::size_t total = 0;
};

BatchApiCacheBudget batch_api_cache_for_device0(
    const FitStaticModel& model, int n_events, int n_amp, int n_polar,
    int n_theta, std::size_t elem, std::size_t ev_off_size,
    std::size_t amp_off_size, int n_polar_total, std::size_t pol_map_size,
    const ExecutionPolicy& policy, const ResolvedRuntimeSpec& resolved)
{
    BatchApiCacheBudget b;
    b.max_events = n_events;
    const std::size_t n = static_cast<std::size_t>(std::max(0, n_events));
    const std::size_t na = static_cast<std::size_t>(std::max(0, n_amp));
    const std::size_t np = static_cast<std::size_t>(std::max(0, n_polar));
    b.ampcalc = ampcalc_cache_for_gpu(model, n_events, n_theta, ev_off_size,
                                      amp_off_size, /*n_gpus=*/1,
                                      /*is_primary=*/true);
    b.sl_peak = n * np * model.full_sl_rows * kSlElemBytes;
    b.sl_aux = cas_aux_for_gpu(model, n_events, n_polar_total, pol_map_size);
    b.sl_scratch =
        sl_scratch_peak_for_gpu(model, n_events, policy.sl_batch_bytes);
    b.a = n * np * na * elem;
    const std::size_t theta_region = align256(
        static_cast<std::size_t>(std::max(0, n_theta)) * kDoubleBytes);
    const std::size_t vector_region = align256(na * kComplexElemBytes);
    const std::size_t upcast_region =
        (resolved.float_amps && !kCompiledFloatSo)
            ? align256(n * np * na * kComplexElemBytes)
            : 0u;
    b.workspace = theta_region + vector_region + upcast_region;
    b.output = n * kDoubleBytes;
    b.total = b.ampcalc + b.sl_peak + b.sl_aux + b.sl_scratch + b.a +
              b.workspace + b.output;
    return b;
}

// NLL 持久+scratch workspace 上界（每卡；含 primary 专属缓冲 + 多卡 reduce scratch）。
// 多卡：primary 且 n_gpus>1 时 + 3*n_amp*kComplexElemBytes（d_P_part /
// d_grad_per_gpu / d_grad_bkg_per_gpu 的 MultiGpuStorage reduce 中转缓冲）。
std::size_t nll_workspace_for_gpu(int n_phsp, int n_data, int n_bkg, int n_amp,
                                  int n_polar, int n_theta, bool float_amps,
                                  bool streaming, bool is_primary,
                                  int n_gpus)
{
    const std::size_t na = static_cast<std::size_t>(std::max(0, n_amp));
    const std::size_t np = static_cast<std::size_t>(std::max(0, n_polar));
    const std::size_t nd = static_cast<std::size_t>(std::max(0, n_data));
    const std::size_t nb = static_cast<std::size_t>(std::max(0, n_bkg));
    const std::size_t nphsp = static_cast<std::size_t>(std::max(0, n_phsp));
    const std::size_t nphsp_res = streaming ? 0 : nphsp;
    const std::size_t max_db = std::max(nd, nb);
    const std::size_t cpx = kComplexElemBytes;
    std::size_t total = 0;

    // --- per-GPU 持久缓冲（NLL forward / Hessian 梯度共用）---
    total += na * cpx;    // d_grad_per_gpu
    total += na * cpx;    // d_grad_bkg_per_gpu
    total += na * 16;     // 每卡 extended_vector（torch complex）
    if (is_primary) {
        total += na * cpx;     // d_grad_global
        total += na * 16;      // extended_vector_conj（fixed-θ 二次型）
        total += na * cpx;     // FitWorkspace::d_P_vec
        total += 16;           // FitWorkspace::d_phsp_r + d_phsp_i（2×double）
        if (n_theta > 0)
            total += static_cast<std::size_t>(n_theta) * kDoubleBytes;  // d_grad_res
        if (n_gpus > 1)
            total += 3 * na * cpx;  // 多卡 reduce scratch（三个 MultiGpuStorage）
    }
    if (n_theta > 0 && !streaming) {
        total += na * cpx;          // d_P_part
        total += nd * np * cpx;     // d_w_bufs
        total += nb * np * cpx;     // d_w_bkg_bufs
        total += nphsp_res * np * cpx;  // d_S_bufs
    }

    // --- NLLDeviceScratch（按 float/double 路径；只算该档位实际路径）---
    if (float_amps) {
        // factorf_{s,v,g,nll}
        total += max_db * np * 8 + 8 + na * 8 * 2;
        if (!streaming) {
            // fixed-θ 非流式走 computePhspMeanSumF：phspf_s + phspf_v + sum
            total += nphsp_res * np * 8 + 8;
            total += na * 8;
        }
        if (n_theta > 0 && !streaming) {
            total += nphsp_res * np * 8;      // gradpf_s
            total += na * 8 * 2 + 8;          // gradpf_v/p + sum
        }
    } else {
        // factor_{s,nll}
        total += max_db * np * cpx + 8;
        if (!streaming) {
            // fixed-θ 非流式走 computePhspMeanSum：phsp_s + phsp_sum
            total += nphsp_res * np * cpx + 8;
        }
        if (n_theta > 0 && !streaming) {
            total += nphsp_res * np * cpx + 8;  // gradp_s + gradp_sum
        }
    }
    // computeDoublePhspSum（streaming / fixed-θ）与杂项标量
    total += na * kDoubleBytes * 2 + 8;
    return total;
}

// HessianWorkspace 上界（仅 primary；P=n_theta，nAmp）：
//   hess(P²) + mixed(2·nAmp·P) + phsp_mixed_sum(2·nAmp·P) + phsp_mixed_t3(2·nAmp)
//   + phsp_I(1) + phsp_grad(P) + phsp_hess(P²) + quad_vec(nAmp) + quad_r/i(2)
//   + grad_vec(2·nAmp) + cons 上界(24B·nAmp)
std::size_t hessian_workspace_bytes(int n_amp, int n_theta)
{
    const std::size_t na = static_cast<std::size_t>(std::max(0, n_amp));
    const std::size_t P = static_cast<std::size_t>(n_theta);
    // 固定部分：即使 n_theta==0，FullHessian 的 vv 块仍分配 quad_vec/quad_pr/
    // quad_pi/grad_vec（实测 free_phsp nAmp=2 → 80B），必须先计入。
    std::size_t total = na * kComplexElemBytes + 16 + 2 * na * 8;
    if (n_theta <= 0) return total;
    total += P * P * 8;            // hess_
    total += 2 * na * P * 8;       // mixed_
    total += 2 * na * P * 8;       // phsp_mixed_sum_
    total += 2 * na * 8;           // phsp_mixed_t3_
    total += 8;                    // phsp_I_
    total += P * 8;                // phsp_grad_
    total += P * P * 8;            // phsp_hess_
    total += 24 * na;              // cons_*（保守上界 ncons<=nAmp）
    return total;
}

// OutputWorkspace 上界（每卡）：chunk=min(write_result_batch_events, nPhsp_g)。
std::size_t output_workspace_for_gpu(int n_phsp_g, int chunk_global,
                                     int n_polar, int n_amp, int n_partials,
                                     bool float_amps)
{
    const int chunk = std::min(chunk_global, std::max(0, n_phsp_g));
    if (chunk <= 0) return 0;
    const std::size_t ch = static_cast<std::size_t>(chunk);
    const std::size_t np = static_cast<std::size_t>(std::max(0, n_polar));
    const std::size_t na = static_cast<std::size_t>(std::max(0, n_amp));
    std::size_t total = 0;
    if (float_amps && !kCompiledFloatSo)
        total += ch * np * na * 16;  // amp_dbl_（float2→double 上转）
    total += ch * 8;                 // chunk_t_
    total += ch * static_cast<std::size_t>(std::max(1, n_partials)) * 8;  // chunk_p_
    const std::size_t npairs =
        n_partials > 1
            ? static_cast<std::size_t>(n_partials) *
                  static_cast<std::size_t>(n_partials - 1) / 2
            : 0;
    total += ch * npairs * 8;        // chunk_i_（最坏全部 pair）
    return total;
}

// BatchIntegrals/MatrixErrors 每卡瞬态 workspace（与 chunk 对齐）：
//   ws_complex(batch*nPolar*ctComplex) + ws_matrix(batch*nPolar*nAmp*ctComplex)
//   + upcast? batch*nPolar*nAmp*16 + ws_weights(batch*8)
//   + primary 的 computeFileBatchIntegralsAtTheta theta_dev（n_theta*8）
std::size_t scan_workspace_for_gpu(int batch_scan_events, int n_polar, int n_amp,
                                   bool float_amps, bool is_primary, int n_theta)
{
    if (batch_scan_events <= 0) return 0;
    const std::size_t nb = static_cast<std::size_t>(batch_scan_events);
    const std::size_t np = static_cast<std::size_t>(std::max(0, n_polar));
    const std::size_t na = static_cast<std::size_t>(std::max(0, n_amp));
    std::size_t total = 0;
    total += nb * np * kComplexElemBytes;           // ws_complex
    total += nb * np * na * kComplexElemBytes;      // ws_matrix
    if (float_amps && !kCompiledFloatSo)
        total += nb * np * na * 16;                 // ws_upcast
    total += nb * kDoubleBytes;                     // ws_weights（保守，可能无权重）
    if (is_primary && n_theta > 0)
        total += static_cast<std::size_t>(n_theta) * kDoubleBytes;  // theta_dev
    return total;
}

// ---- output_full（写出全量缓冲）----
// 每卡：ResultBuilder/writeInterfResult 的 full-size 设备输出 + momenta + 小缓冲：
//   result_final   = n_phsp*8（d_final_result_vec）
//   result_partial = n_phsp*npartials*8（d_partial_result_vec）
//   momenta        = n_total[g] * n_config_particles * 32（convertToLorentzVectors；
//                    n_total = nPhsp+nData+nBkg，config Particles 全量）
//   interf_total/partial/pairs = n_phsp*8 / n_phsp*npartials*8 /
//                    n_phsp*npairs*8（writeInterfResult resident 缓冲）
//   interf_upcast  = hybrid && double .so ? n_phsp*n_polar*n_amp*16 : 0
//   misc           = npartials*8 + npairs*4 + n_amp*32 + 80（p2c-write 同口径上界）
//   full           = max(result_final+result_partial+momenta,
//                        interf_total+interf_partial+pairs+upcast) + misc
struct OutputFullBudget {
    int n_particles = 0;
    std::size_t result_final = 0;
    std::size_t result_partial = 0;
    std::size_t momenta = 0;
    std::size_t interf_total = 0;
    std::size_t interf_partial = 0;
    std::size_t interf_pairs = 0;
    std::size_t interf_upcast = 0;
    std::size_t misc = 0;
    std::size_t full = 0;
};

OutputFullBudget output_full_for_gpu(int n_phsp, int n_total, int n_cfg_particles,
                                     int n_polar, int n_amp, int n_partials,
                                     bool float_amps)
{
    OutputFullBudget b;
    const std::size_t ph = static_cast<std::size_t>(std::max(0, n_phsp));
    const std::size_t tot = static_cast<std::size_t>(std::max(0, n_total));
    const std::size_t np = static_cast<std::size_t>(std::max(0, n_polar));
    const std::size_t na = static_cast<std::size_t>(std::max(0, n_amp));
    const std::size_t npart = static_cast<std::size_t>(std::max(1, n_partials));
    const std::size_t npairs = npart > 1 ? npart * (npart - 1) / 2 : 0u;
    b.n_particles = std::max(0, n_cfg_particles);
    b.result_final = ph * kDoubleBytes;
    b.result_partial = ph * npart * kDoubleBytes;
    b.momenta = tot * static_cast<std::size_t>(b.n_particles) * kLorentzBytes;
    b.interf_total = ph * kDoubleBytes;
    b.interf_partial = ph * npart * kDoubleBytes;
    b.interf_pairs = ph * npairs * kDoubleBytes;
    b.interf_upcast = (float_amps && !kCompiledFloatSo) ? ph * np * na * 16 : 0u;
    // misc 覆盖：ResultBuilder nSL(npart*4)+total(8)+has_waves(wave_mask npart*4+
    // selected 8)；writeInterf nsl(npart*4)+pair_list(npairs*4)+total(8)；
    // 2×extended torch vector(2*nAmp*16)；+64B 余量 → npart*8+npairs*4+nAmp*32+80。
    b.misc = npart * 8 + npairs * 4 + na * 32 + 80;
    const std::size_t result_branch =
        b.result_final + b.result_partial + b.momenta;
    const std::size_t interf_branch =
        b.interf_total + b.interf_partial + b.interf_pairs + b.interf_upcast;
    b.full = std::max(result_branch, interf_branch) + b.misc;
    return b;
}

// ---- gram_workspace（Gram 构建/重建工作区）----
// resident/rebuild:
//   chunk=min(phsp_gram_batch_events,n_phsp[g]); scaled=chunk*nPolar*nAmp*16;
//   matrix=nAmp²*16; part=(nAmp==1 ? 2*256*8 : 0); peer=(g==gram_device?matrix:0)
// streaming:
//   chunk=min(phsp_stream_batch_events,n_phsp[g]); upcast=(hybrid?chunk*nP*nA*16:0);
//   scaled=chunk*nP*nA*16; m_c=nAmp²*16; batch_d=chunk*nP*nA*16; m_d=nAmp²*16;
//   peer=(g==gram_device ? 2*nAmp²*16 : 0)
// gram_workspace_bytes = max(resident, stream)（模式包络）。
struct GramWorkspaceBudget {
    std::size_t resident = 0;
    std::size_t stream = 0;
    std::size_t total = 0;
};

GramWorkspaceBudget gram_workspace_for_gpu(int n_phsp, int n_polar, int n_amp,
                                           bool float_amps, bool is_gram_device,
                                           int gram_batch_events,
                                           int stream_batch_events)
{
    GramWorkspaceBudget b;
    const std::size_t na = static_cast<std::size_t>(std::max(0, n_amp));
    const std::size_t np = static_cast<std::size_t>(std::max(0, n_polar));
    const std::size_t matrix_bytes = na * na * kSlElemBytes;
    const int nphsp = std::max(0, n_phsp);

    const int chunk_res = std::min(std::max(0, gram_batch_events), nphsp);
    const std::size_t scaled_res =
        static_cast<std::size_t>(chunk_res) * np * na * 16;
    const std::size_t part = (na == 1) ? 2u * 256u * kDoubleBytes : 0u;
    const std::size_t peer_res = is_gram_device ? matrix_bytes : 0u;
    b.resident = scaled_res + matrix_bytes + part + peer_res;

    const int chunk_str = std::min(std::max(0, stream_batch_events), nphsp);
    const std::size_t upcast =
        (float_amps && !kCompiledFloatSo)
            ? static_cast<std::size_t>(chunk_str) * np * na * 16
            : 0u;
    const std::size_t scaled_str =
        static_cast<std::size_t>(chunk_str) * np * na * 16;
    const std::size_t batch_d =
        static_cast<std::size_t>(chunk_str) * np * na * 16;
    const std::size_t peer_str = is_gram_device ? 2u * matrix_bytes : 0u;
    b.stream = upcast + scaled_str + matrix_bytes + batch_d + matrix_bytes +
               peer_str;
    b.total = std::max(b.resident, b.stream);
    return b;
}

// ---- hessian_transient（Hessian 调用期瞬态；budget；持久 workspace 另归 hessian_workspace）----
// 记 P=n_theta, a=n_amp, p=n_polar, ext=a+P（保守：实际 extended_vector ≤ a）。
//   hessian_output = (2a+P)²*8（返回的 hessian / hess_fit 张量；coupling reduced ≤ 此）
//   uh_res_hess    = P²*8（UH θθ 段的 res_hess 返回张量；FullHessian 报告峰值含此项；
//                    与 hessian_output 同时存活，故并入 uh_misc）
//   vv_hess = (2*ext)²*8；vv_total=(primary?2:1)*vv_hess
//       （FullHessian: hess_ext + hess_peer_buf；remote: hess_gpu_buf；
//        primary direct-write 优化后为 2 份，p2c-cache2 保证实际 ≤ 此）
//   seg: nSeg=max(n_data,n_bkg); sc=min(seg_chunk,nSeg)
//        fast     = 2*sc*p*a*16 + sc*p*16 + sc*8 + 2*a²*16
//        fallback = sc*a²*16 + sc*4*a²*8（legacy chunk 由 policy 封顶）
//        实际路径：hess_fast && 2<=p<=10 走 fast；否则 fallback
//        （computeDataHessianContribFast 对 n_polar 不支持时内部回退到 legacy）
//        upcast   = hybrid ? sc*p*a*16 : 0
//        weights  = nSeg*8（bkg HessianContrib 的 d_w_own）
//        misc     = 4096 + 2*ext*16 + hessian_output
//        seg_total= vv_total + upcast + (fast_ok ? fast : fallback) + weights + misc
//   unified（P>0；静态系数来自 FitStaticModel::uh_sum_*）：
//     对 db(nEv=n_data+n_bkg) 与 phsp(nEv=n_phsp) 分别 ch=min(uh_chunk,nEv)；
//     ch>0 时：
//       upcast   = hybrid ? ch*p*a*16 : 0
//       si       = ch*(2p+1)*8（d_S_re+d_S_im+d_I_full）
//       block_temps = ch*(sum_NT*8 + sum_NT_pol*16 + sum_nSL_Npr_nSigma*16)
//                     + 4*sum_NT + 8*sum_Nres
//       remote   = (g!=primary) ? 2*P²*8 + (4*a*P + P + 2*a)*8 + 16 : 0
//     db_call = call_db + (n_data+n_bkg)*8（db_bufs 权重）
//     phsp_call = call_phsp
//     peer_scratch = (primary && n_gpus>1) ? max(P²,2aP,2a,P,1)*8 : 0
//     uh_misc = 4096 + ext*40 + hessian_output + P²*8(res_hess) + peer_scratch
//     uh_total = max(db_call, phsp_call) + uh_misc
//   hessian_transient_bytes = max(seg_total, uh_total)（P==0 时 uh_total=0）。
struct HessianTransientBudget {
    std::size_t segment = 0;
    std::size_t unified = 0;
    std::size_t total = 0;
};

HessianTransientBudget hessian_transient_for_gpu(
    const FitStaticModel& model, int n_data, int n_bkg, int n_phsp, int n_amp,
    int n_polar, int n_theta, bool float_amps, bool is_primary, int n_gpus,
    int seg_chunk, int uh_chunk, bool hess_fast)
{
    HessianTransientBudget out;
    const std::size_t a = static_cast<std::size_t>(std::max(0, n_amp));
    const std::size_t p = static_cast<std::size_t>(std::max(0, n_polar));
    const std::size_t P = static_cast<std::size_t>(std::max(0, n_theta));
    const std::size_t ext = a + P;
    const bool hybrid_upcast = float_amps && !kCompiledFloatSo;

    const std::size_t vv_hess = (2 * ext) * (2 * ext) * kDoubleBytes;
    const std::size_t vv_total = (is_primary ? 2u : 1u) * vv_hess;
    const std::size_t hessian_output =
        (2 * a + P) * (2 * a + P) * kDoubleBytes;

    const int n_seg = std::max(0, std::max(n_data, n_bkg));
    const std::size_t sc = static_cast<std::size_t>(
        std::min(std::max(0, seg_chunk), n_seg));
    const std::size_t fast =
        2 * sc * p * a * 16 + sc * p * 16 + sc * 8 + 2 * a * a * 16;
    const std::size_t fallback = sc * a * a * 16 + sc * 4 * a * a * 8;
    const std::size_t seg_upcast = hybrid_upcast ? sc * p * a * 16 : 0u;
    const std::size_t seg_weights =
        static_cast<std::size_t>(n_seg) * kDoubleBytes;
    const std::size_t seg_misc = 4096 + 2 * ext * 16 + hessian_output;
    // 与 computeDataHessianContribFast 的实际路径一致：n_polar 不在 [2,10] 时
    // 即使 hess_fast=true 也会内部回退到 legacy 路径，不能按 fast 低估。
    const bool fast_ok = hess_fast && n_polar >= 2 && n_polar <= 10;
    const std::size_t seg_ws =
        seg_upcast + (fast_ok ? fast : fallback) + seg_weights + seg_misc;
    out.segment = vv_total + seg_ws;

    std::size_t uh_total = 0;
    if (n_theta > 0) {
        auto call_bytes = [&](int n_ev, bool db) -> std::size_t {
            const int ch_i =
                std::min(std::max(0, uh_chunk), std::max(0, n_ev));
            if (ch_i <= 0) return 0;
            const std::size_t ch = static_cast<std::size_t>(ch_i);
            const std::size_t upcast = hybrid_upcast ? ch * p * a * 16 : 0u;
            const std::size_t si = ch * (2 * p + 1) * kDoubleBytes;
            const std::size_t block_temps =
                ch * (model.uh_sum_nt * kDoubleBytes +
                      model.uh_sum_nt_pol * 16 +
                      model.uh_sum_nsl_npr_nsigma * 16) +
                4 * model.uh_sum_nt + 8 * model.uh_sum_nres;
            std::size_t remote = 0;
            if (!is_primary) {
                remote = 2 * P * P * kDoubleBytes +
                         (2 * a * P * 2 + P + 2 * a) * kDoubleBytes + 16;
            }
            std::size_t bytes = upcast + si + block_temps + remote;
            if (db)
                bytes += static_cast<std::size_t>(std::max(0, n_ev)) *
                         kDoubleBytes;
            return bytes;
        };
        const std::size_t db_call = call_bytes(n_data + n_bkg, true);
        const std::size_t phsp_call = call_bytes(n_phsp, false);
        std::size_t peer_scratch = 0;
        if (is_primary && n_gpus > 1) {
            peer_scratch =
                std::max({P * P, 2 * a * P, 2 * a, P, std::size_t{1}}) *
                kDoubleBytes;
        }
        const std::size_t uh_misc =
            4096 + ext * 40 + hessian_output + P * P * kDoubleBytes +
            peer_scratch;
        uh_total = std::max(db_call, phsp_call) + uh_misc;
    }
    out.unified = uh_total;
    out.total = std::max(out.segment, out.unified);
    return out;
}

}  // namespace

// ============================================================================
// Phase 2C 复审加固（v2.1）：ExecutionPolicy（env 只读一次并冻结）
// ============================================================================

ExecutionPolicy executionPolicyFromEnv()
{
    return executionPolicyFromEnv(-1);
}

ExecutionPolicy executionPolicyFromEnv(int max_known_sample_events)
{
    ExecutionPolicy p;
    // jit：与 JITCustom.cu::jitEnabled / 旧 jit_enabled_by_env 同口径。
    p.jit = jit_enabled_by_env();
    // prop6/kin/static：与 AmpGen prop6Enabled/staticEnabled/NO_KIN 同口径
    // （环境变量存在即关闭）。
    p.prop6 = !env_present("CTPWA_NO_PROP6");
    p.kin = !env_present("CTPWA_NO_KIN");
    p.static_factors = !env_present("CTPWA_NO_STATIC");
    p.keep_slamp = env_present("CTPWA_KEEP_SLAMP");
    {
        const char* e = std::getenv("CTPWA_AD");
        p.ad = !(e != nullptr && e[0] == '0');
    }
    {
        const char* e = std::getenv("CTPWA_NO_LIFT");
        p.lift = !(e != nullptr && e[0] == '1');
    }
    {
        const char* e = std::getenv("CTPWA_LIFT_GRAD");
        p.lift_grad = (e != nullptr && e[0] == '1');
    }
    p.bwr_spec = !env_present("CTPWA_NO_BWR_SPEC");
#if defined(CTPWA_BACKEND_CPU)
    // CPU 后端只实现了 fast 路径（hessianFastPathEnabled 恒 true）。
    p.hess_fast = true;
#else
    {
        const char* e = std::getenv("CTPWA_HESS_FAST");
        p.hess_fast = (e == nullptr || std::atoi(e) != 0);
    }
#endif
    {
        std::uint64_t cap = static_cast<std::uint64_t>(kSlBatchCapBytes);
        if (const char* e = std::getenv("CTPWA_SL_BATCH_MB")) {
            const int mb = std::atoi(e);
            if (mb > 0) cap = static_cast<std::uint64_t>(mb) << 20;
        }
        p.sl_batch_bytes = cap;
    }
    // Hessian chunk：env 覆盖优先；否则按已知样本总事件数封顶（未知用默认上限）。
    const int capped =
        max_known_sample_events >= 0 ? std::max(1, max_known_sample_events) : -1;
    auto resolve_chunk = [capped](const char* env_name, int def) {
        if (const char* e = std::getenv(env_name)) {
            const int v = std::atoi(e);
            if (v > 0) return v;
        }
        return capped >= 0 ? std::min(def, capped) : def;
    };
    p.hessian_segment_chunk_events = resolve_chunk("CTPWA_HESS_CHUNK", 50000);
    p.hessian_unified_chunk_events = resolve_chunk("CTPWA_UH_CHUNK", 150000);
    return p;
}

const char* runtimeBackendName(RuntimeBackend backend)
{
    switch (backend) {
        case RuntimeBackend::AUTO: return "auto";
        case RuntimeBackend::CPU: return "cpu";
        case RuntimeBackend::CUDA: return "cuda";
    }
    return "unknown";
}

const char* runtimePrecisionName(RuntimePrecision precision)
{
    switch (precision) {
        case RuntimePrecision::AUTO: return "auto";
        case RuntimePrecision::FLOAT: return "float";
        case RuntimePrecision::DOUBLE: return "double";
        case RuntimePrecision::HYBRID: return "hybrid";
    }
    return "unknown";
}

const char* runtimeModeName(RuntimeMode mode)
{
    switch (mode) {
        case RuntimeMode::Batch: return "batch";
        case RuntimeMode::FitResident: return "fit_resident";
        case RuntimeMode::ToyMC: return "toymc";
    }
    return "unknown";
}

bool runtimeBackendFromString(const std::string& s, RuntimeBackend* out)
{
    if (out == nullptr) return false;
    const std::string t = normalizedToken(s);
    if (t == "auto") { *out = RuntimeBackend::AUTO; return true; }
    if (t == "cpu") { *out = RuntimeBackend::CPU; return true; }
    if (t == "cuda") { *out = RuntimeBackend::CUDA; return true; }
    return false;
}

bool runtimePrecisionFromString(const std::string& s, RuntimePrecision* out)
{
    if (out == nullptr) return false;
    const std::string t = normalizedToken(s);
    if (t == "auto") { *out = RuntimePrecision::AUTO; return true; }
    if (t == "float") { *out = RuntimePrecision::FLOAT; return true; }
    if (t == "double") { *out = RuntimePrecision::DOUBLE; return true; }
    if (t == "hybrid") { *out = RuntimePrecision::HYBRID; return true; }
    return false;
}

bool runtimeModeFromString(const std::string& s, RuntimeMode* out)
{
    if (out == nullptr) return false;
    const std::string t = normalizedToken(s);
    if (t == "batch" || t == "batch_mode") { *out = RuntimeMode::Batch; return true; }
    if (t == "fit_resident" || t == "fit-resident" || t == "fitresident" ||
        t == "fit" || t == "resident") {
        *out = RuntimeMode::FitResident;
        return true;
    }
    if (t == "toymc" || t == "toy_mc" || t == "toy-mc" || t == "toy") {
        *out = RuntimeMode::ToyMC;
        return true;
    }
    return false;
}

RuntimeSpec::RuntimeSpec(const std::string& backend_name, int device_,
                         const std::string& precision_name,
                         int64_t batch_size_, int n_gpus_,
                         const std::string& mode_name, bool streaming_)
{
    if (!runtimeBackendFromString(backend_name, &backend))
        throw std::invalid_argument(
            "RuntimeSpec: invalid backend '" + backend_name +
            "' (auto|cpu|cuda)");
    if (!runtimePrecisionFromString(precision_name, &precision))
        throw std::invalid_argument(
            "RuntimeSpec: invalid precision '" + precision_name +
            "' (auto|float|double|hybrid)");
    if (!runtimeModeFromString(mode_name, &mode))
        throw std::invalid_argument(
            "RuntimeSpec: invalid mode '" + mode_name +
            "' (batch|fit_resident|toymc)");
    if (device_ < 0)
        throw std::invalid_argument("RuntimeSpec: device must be >= 0");
    if (n_gpus_ < 1)
        throw std::invalid_argument("RuntimeSpec: n_gpus must be >= 1");
    if (batch_size_ < 0)
        throw std::invalid_argument("RuntimeSpec: batch_size must be >= 0");
    device = device_;
    n_gpus = n_gpus_;
    batch_size = batch_size_;
    streaming = streaming_;
    event_layout.reset();
}

ResolvedRuntimeSpec resolveRuntimeSpec(const RuntimeSpec& spec)
{
    // ---- 0) 模式合法性 ----
    if (spec.mode != RuntimeMode::Batch && spec.mode != RuntimeMode::FitResident &&
        spec.mode != RuntimeMode::ToyMC) {
        throw std::runtime_error(
            "resolveRuntimeSpec: unknown mode enum value " +
            std::to_string(static_cast<int>(spec.mode)));
    }

    // ---- 1) 后端：AUTO → 当前编译后端；显式请求与编译后端不符 → 显式失败 ----
    RuntimeBackend backend = spec.backend;
    if (backend == RuntimeBackend::AUTO)
        backend = kCompiledCuda ? RuntimeBackend::CUDA : RuntimeBackend::CPU;
    if (backend != RuntimeBackend::CPU && backend != RuntimeBackend::CUDA) {
        throw std::runtime_error(
            "resolveRuntimeSpec: unknown backend enum value " +
            std::to_string(static_cast<int>(spec.backend)));
    }
    if (backend == RuntimeBackend::CUDA && !kCompiledCuda) {
        throw std::runtime_error(
            "resolveRuntimeSpec: backend=cuda requested but this build is "
            "CPU-only (CTPWA_BACKEND_CPU); rebuild with CUDA backend or use "
            "backend=auto/cpu");
    }
    if (backend == RuntimeBackend::CPU && kCompiledCuda) {
        throw std::runtime_error(
            "resolveRuntimeSpec: backend=cpu requested but this build only "
            "contains the CUDA backend (CTPWA_BACKEND_CUDA); use backend=auto/cuda");
    }

    // ---- 2) 设备范围：Batch/ToyMC 单设备；FitResident 允许 n_gpus>=1 ----
    if (spec.batch_size < 0) {
        throw std::runtime_error(
            "resolveRuntimeSpec: batch_size must be >= 0 (0 = per-call batch, "
            ">0 = fixed batch cap; got " + std::to_string(spec.batch_size) + ")");
    }
    if (spec.mode == RuntimeMode::FitResident) {
        if (spec.n_gpus < 1)
            throw std::runtime_error(
                "resolveRuntimeSpec: FitResident requires n_gpus >= 1 (got " +
                std::to_string(spec.n_gpus) + ")");
        if (spec.device < 0 || spec.device >= spec.n_gpus)
            throw std::runtime_error(
                "resolveRuntimeSpec: FitResident requires device in [0, n_gpus) "
                "(got device=" + std::to_string(spec.device) + ", n_gpus=" +
                std::to_string(spec.n_gpus) + ")");
    } else {
        if (spec.device != 0)
            throw std::runtime_error(
                "resolveRuntimeSpec: " + std::string(runtimeModeName(spec.mode)) +
                " mode supports only device=0 (got device=" +
                std::to_string(spec.device) + ")");
        if (spec.n_gpus != 1)
            throw std::runtime_error(
                "resolveRuntimeSpec: " + std::string(runtimeModeName(spec.mode)) +
                " mode supports only n_gpus=1 (got n_gpus=" +
                std::to_string(spec.n_gpus) +
                "); multi-GPU requires mode=fit_resident");
    }

    // ---- 3) 精度：与 analysis Initialize.cu / 旧 resolve_fit_runtime_spec 对齐 ----
    const RuntimePrecision req = spec.precision;
    if (req != RuntimePrecision::AUTO && req != RuntimePrecision::FLOAT &&
        req != RuntimePrecision::DOUBLE && req != RuntimePrecision::HYBRID) {
        throw std::runtime_error(
            "resolveRuntimeSpec: unknown precision enum value " +
            std::to_string(static_cast<int>(spec.precision)));
    }
    const bool allow_full_float = (spec.mode == RuntimeMode::FitResident);

    ResolvedRuntimeSpec out;
    out.is_cuda = (backend == RuntimeBackend::CUDA);
    out.device = spec.device;
    out.n_gpus = spec.n_gpus;

    if (!out.is_cuda) {
        // CPU 后端固定全 double：float 档位只为省显存，CPU 不需要；
        // 配置里的 auto/hybrid/float/double 都照收并映射到 double（同 Initialize.cu）。
        out.float_amps = false;
        out.d_f_float = false;
        out.precision = "double";
        return out;
    }

    if (!kCompiledFloatSo) {
        // CUDA double .so（默认产物）
        if (req == RuntimePrecision::DOUBLE) {
            out.float_amps = false;
            out.d_f_float = false;
            out.precision = "double";
        } else if (req == RuntimePrecision::FLOAT) {
            if (allow_full_float) {
                // FitResident 允许旧 analysis 的"全 float 档"（A/dF 均 float2）
                out.float_amps = true;
                out.d_f_float = true;
                out.precision = "float";
            } else {
                // 全 float 档需要模板化双实例的完整接线；Phase 2A public 档尚未
                // 接入；显式失败，不静默降级成 hybrid。
                throw std::runtime_error(
                    "resolveRuntimeSpec: precision=float (full-float mode) is not "
                    "supported for " + std::string(runtimeModeName(spec.mode)) +
                    " on a double build; use precision=auto, hybrid or double "
                    "(or use mode=fit_resident / build a native float .so)");
            }
        } else {
            // auto / hybrid：A 存 float2(8B) + 核心/dF double（混合精度）
            out.float_amps = true;
            out.d_f_float = false;
            out.precision = "hybrid";
        }
        return out;
    }

    // CUDA 原生 float .so：auto/hybrid/float 均原生 float；double 无法提精度
    if (req == RuntimePrecision::DOUBLE) {
        throw std::runtime_error(
            "resolveRuntimeSpec: precision=double requested but this build is a "
            "native float build (CTPWA_COMPLEX=float); rebuild the default double "
            ".so to use double precision");
    }
    out.float_amps = true;
    out.d_f_float = true;
    out.precision = "float";
    return out;
}

BatchExecutionPlan buildBatchExecutionPlan(const RuntimeSpec& spec,
                                           const Profile& profile,
                                           int n_polar,
                                           int n_events)
{
    if (spec.mode == RuntimeMode::FitResident)
        throw std::runtime_error(
            "buildBatchExecutionPlan: mode=fit_resident requires "
            "buildFitExecutionPlan(spec, program, layout); batch plan is only "
            "for mode=batch/toymc");
    if (spec.mode != RuntimeMode::Batch && spec.mode != RuntimeMode::ToyMC)
        throw std::runtime_error(
            "buildBatchExecutionPlan: unsupported mode enum value " +
            std::to_string(static_cast<int>(spec.mode)));
    if (n_events < 0) {
        throw std::runtime_error(
            "buildBatchExecutionPlan: n_events must be >= 0 (got " +
            std::to_string(n_events) + ")");
    }
    if (n_polar <= 0) {
        throw std::runtime_error(
            "buildBatchExecutionPlan: n_polar must be >= 1 (got " +
            std::to_string(n_polar) + ")");
    }
    if (profile.n_amplitudes <= 0) {
        throw std::runtime_error(
            "buildBatchExecutionPlan: Profile.n_amplitudes must be > 0 (got " +
            std::to_string(profile.n_amplitudes) + "); build the model/AmpProgram first");
    }
    if (profile.n_theta < 0 || profile.n_blocks < 0 || profile.n_chains < 0) {
        throw std::runtime_error(
            "buildBatchExecutionPlan: invalid Profile counts (n_theta=" +
            std::to_string(profile.n_theta) + ", n_blocks=" +
            std::to_string(profile.n_blocks) + ", n_chains=" +
            std::to_string(profile.n_chains) + ")");
    }

    BatchExecutionPlan plan;
    plan.spec = spec;
    plan.resolved = resolveRuntimeSpec(spec);

    if (spec.batch_size > 0 &&
        static_cast<std::int64_t>(n_events) > spec.batch_size) {
        throw std::runtime_error(
            "buildBatchExecutionPlan: n_events (" + std::to_string(n_events) +
            ") exceeds RuntimeSpec.batch_size (" + std::to_string(spec.batch_size) +
            "); Phase 2A builds one plan per call and does not chunk internally");
    }

    // 可选 event_layout：Batch/ToyMC 计划仍按调用时 n_events 单样本构建；若
    // 同时给了 layout，必须单卡且总事件数与 n_events 一致（防止策略/数据打架）。
    if (spec.event_layout.has_value()) {
        const RuntimeEventLayout& lay = *spec.event_layout;
        if (lay.n_gpus != 1 || plan.resolved.n_gpus != 1 ||
            lay.events_offsets.size() != 1 || lay.events_offsets[0].empty())
            throw std::runtime_error(
                "buildBatchExecutionPlan: event_layout is only meaningful for "
                "single-GPU batch/toymc plans (n_gpus=1); use mode=fit_resident "
                "for multi-GPU layouts");
        const LayoutCounts lc =
            validate_layout(lay, n_polar, profile.n_amplitudes,
                            spec.streaming, "buildBatchExecutionPlan");
        if (lc.total_events != static_cast<std::size_t>(n_events))
            throw std::runtime_error(
                "buildBatchExecutionPlan: event_layout total events (" +
                std::to_string(lc.total_events) + ") != n_events (" +
                std::to_string(n_events) + ")");
    }

    plan.n_events = n_events;
    plan.n_gpus = plan.resolved.n_gpus;  // Batch/ToyMC 恒为 1
    plan.n_amplitudes = profile.n_amplitudes;
    plan.n_polar = n_polar;
    plan.n_theta = profile.n_theta;

    // A 元素存储宽度：hybrid/原生 float 为 float2(8B)；全 double 为 ctComplex。
    plan.amp_elem_bytes = static_cast<int>(
        plan.resolved.float_amps ? kFloatAmpElemBytes : kComplexElemBytes);

    const int n_gpus = plan.n_gpus;
    plan.events_per_gpu.assign(static_cast<std::size_t>(n_gpus), 0);
    plan.events_offsets.resize(static_cast<std::size_t>(n_gpus));
    plan.amp_offsets.resize(static_cast<std::size_t>(n_gpus));
    plan.amp_bytes_per_gpu.assign(static_cast<std::size_t>(n_gpus), 0);
    plan.intensity_bytes_per_gpu.assign(static_cast<std::size_t>(n_gpus), 0);
    plan.workspace_layouts_per_gpu.assign(static_cast<std::size_t>(n_gpus),
                                          WorkspaceLayout{});
    plan.workspace_bytes_per_gpu.assign(static_cast<std::size_t>(n_gpus), 0);

    // 每卡事件数：Batch/ToyMC 只有 1 张卡（全部事件落在 GPU 0）；按余数分配写法
    // 保持多卡扩展时口径不变（n_gpus=1 时 events_per_gpu[0] == n_events）。
    const int base_events = n_events / n_gpus;
    const int remainder = n_events % n_gpus;

    const bool needs_amp_upcast =
        plan.resolved.float_amps && !kCompiledFloatSo;  // double .so 的 hybrid/auto

    // workspace 仅含 theta + v_ext + upcast 三区（各 256B 对齐）；theta/v_ext 与
    // 每卡事件数无关，这里先算好。intensity 输出是独立预算，不进入 workspace。
    const std::size_t theta_region = align256(
        static_cast<std::size_t>(plan.n_theta) * sizeof(double));
    const std::size_t vector_region = align256(
        static_cast<std::size_t>(plan.n_amplitudes) * kComplexElemBytes);

    for (int g = 0; g < n_gpus; ++g) {
        const int n_g = base_events + (g < remainder ? 1 : 0);
        plan.events_per_gpu[static_cast<std::size_t>(g)] = n_g;

        // 单样本偏移表：与旧 Analysis::getIntensity 的临时布局逐项一致。
        plan.events_offsets[static_cast<std::size_t>(g)] = {0, n_g};

        const std::int64_t amp_elems_64 =
            static_cast<std::int64_t>(n_g) *
            static_cast<std::int64_t>(plan.n_polar) *
            static_cast<std::int64_t>(plan.n_amplitudes);
        if (amp_elems_64 > std::numeric_limits<int>::max()) {
            throw std::runtime_error(
                "buildBatchExecutionPlan: amplitude table elements (" +
                std::to_string(amp_elems_64) + ") overflow int offsets; "
                "reduce n_events / n_polar / n_amplitudes");
        }
        const int amp_elems = static_cast<int>(amp_elems_64);
        plan.amp_offsets[static_cast<std::size_t>(g)] = {0, amp_elems};
        plan.amp_bytes_per_gpu[static_cast<std::size_t>(g)] =
            static_cast<std::size_t>(amp_elems) *
            static_cast<std::size_t>(plan.amp_elem_bytes);
        plan.intensity_bytes_per_gpu[static_cast<std::size_t>(g)] =
            static_cast<std::size_t>(n_g) * sizeof(double);

        // workspace 布局（每区 256B 对齐，口径见文件头注释）：offsets 与 total 是
        // AmplitudeRuntime 分配/消费 workspace 的唯一依据。
        const std::size_t upcast_region = needs_amp_upcast
            ? align256(static_cast<std::size_t>(n_g) *
                       static_cast<std::size_t>(plan.n_polar) *
                       static_cast<std::size_t>(plan.n_amplitudes) *
                       kComplexElemBytes)
            : 0u;
        WorkspaceLayout layout;
        layout.theta_off = 0;
        layout.v_ext_off = layout.theta_off + theta_region;
        layout.upcast_off = layout.v_ext_off + vector_region;
        layout.total = layout.upcast_off + upcast_region;
        plan.workspace_layouts_per_gpu[static_cast<std::size_t>(g)] = layout;
        plan.workspace_bytes_per_gpu[static_cast<std::size_t>(g)] = layout.total;
        plan.amp_table_bytes += plan.amp_bytes_per_gpu[static_cast<std::size_t>(g)];
        plan.intensity_bytes += plan.intensity_bytes_per_gpu[static_cast<std::size_t>(g)];
        plan.workspace_bytes += layout.total;
    }

    return plan;
}

// ============================================================================
// Phase 2C：Fit/Resident 计划与迁移辅助
// ============================================================================

std::vector<std::vector<int>> splitEventsAcrossGpus(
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

RuntimeEventLayout makeRuntimeEventLayout(
    const std::vector<std::vector<int>>& events, int n_polar, int n_amplitudes,
    bool streaming)
{
    if (n_polar <= 0)
        throw std::runtime_error(
            "makeRuntimeEventLayout: n_polar must be >= 1 (got " +
            std::to_string(n_polar) + ")");
    if (n_amplitudes <= 0)
        throw std::runtime_error(
            "makeRuntimeEventLayout: n_amplitudes must be >= 1 (got " +
            std::to_string(n_amplitudes) + ")");
    if (events.empty())
        throw std::runtime_error("makeRuntimeEventLayout: events is empty");
    RuntimeEventLayout layout;
    layout.n_gpus = static_cast<int>(events.size());
    layout.events = events;
    const long long pa = static_cast<long long>(n_polar) *
                         static_cast<long long>(n_amplitudes);
    for (std::size_t g = 0; g < events.size(); ++g) {
        const std::vector<int>& row = events[g];
        if (row.empty())
            throw std::runtime_error(
                "makeRuntimeEventLayout: events[" + std::to_string(g) +
                "] is empty (expected {nPhsp,nData,nBkg,...})");
        std::vector<int> ev_off;
        ev_off.reserve(row.size() + 1);
        ev_off.push_back(0);
        long long ev_sum = 0;
        for (int n : row) {
            if (n < 0)
                throw std::runtime_error(
                    "makeRuntimeEventLayout: negative event count on gpu " +
                    std::to_string(g));
            ev_sum += n;
            if (ev_sum > std::numeric_limits<int>::max())
                throw std::runtime_error(
                    "makeRuntimeEventLayout: event offsets overflow int on gpu " +
                    std::to_string(g));
            ev_off.push_back(static_cast<int>(ev_sum));
        }
        layout.events_offsets.push_back(std::move(ev_off));

        std::vector<int> amp_off;
        amp_off.reserve(row.size() + 1);
        amp_off.push_back(0);
        long long a_sum = 0;
        if (streaming) {
            amp_off.push_back(0);
            for (std::size_t j = 1; j < row.size(); ++j) {
                a_sum += static_cast<long long>(row[j]) * pa;
                if (a_sum > std::numeric_limits<int>::max())
                    throw std::runtime_error(
                        "makeRuntimeEventLayout: amp offsets overflow int on gpu " +
                        std::to_string(g));
                amp_off.push_back(static_cast<int>(a_sum));
            }
        } else {
            for (std::size_t j = 0; j < row.size(); ++j) {
                a_sum += static_cast<long long>(row[j]) * pa;
                if (a_sum > std::numeric_limits<int>::max())
                    throw std::runtime_error(
                        "makeRuntimeEventLayout: amp offsets overflow int on gpu " +
                        std::to_string(g));
                amp_off.push_back(static_cast<int>(a_sum));
            }
        }
        layout.amp_offsets.push_back(std::move(amp_off));
    }
    return layout;
}

std::size_t GpuMemoryPlan::total_bytes() const
{
    std::size_t total = 0;
    for (const RegionBudget& r : regions) total += r.bytes;
    return total;
}

std::size_t GpuMemoryPlan::precheck_peak_bytes(bool include_write_interf) const
{
    // 预检用并发峰值上界（不是 region 总和）：常驻区 + 各执行阶段的瞬态区峰值。
    // 这些阶段不会同时发生（初始化/ Gram、NLL/Hessian、scan、写出、batch API），
    // 因此取阶段内之和、阶段之间取 max。所有区域仍按 total_bytes() 与
    // MemoryLedger 对账；本方法只用于 admission（避免把互斥的 19 个预算相加）。
    // nll_workspace / hessian_workspace 在首次 NLL/Hessian 后常驻，后续 scan/write/
    // batch API 阶段仍占用，因此统一计入常驻上界（不再只在 fit_hessian 里计一次）。
    const std::size_t persistent =
        resident_a_bytes + sl_table_peak_bytes + sl_table_aux_bytes +
        runtime_cache_bytes + nll_workspace_bytes + hessian_workspace_bytes +
        gram_bytes + gram_double_bytes + input_weights_bytes + theta_bytes;
    // 实测 iter-239 的 getHessian 阶段在 NLL 的 runtime cache 之外还会再持有
    // 一份同量级的缓存（MemoryLedger 的 19-region 明细未单列它；2026-12-25
    // 3×A100 实测 Hessian 后 used 31,160 MiB，按单份 runtime_cache 计仅
    // 20,595 MiB）。
    // 这里把这份 Hessian 侧缓存计入常驻上界，使预检覆盖 Hessian 阶段；否则
    // 预检会低于真实峰值。3×V100-32GB 总显存约 32.47 GiB（34.07 GB），
    // 预检约 30.45 GiB：可通过，但余量较小（WARN）。
    const std::size_t hessian_runtime_cache = runtime_cache_bytes;
    const std::size_t init_scratch =
        sl_scratch_peak_bytes + gram_workspace_bytes;
    const std::size_t fit_hessian = hessian_transient_bytes;
    const std::size_t scan = scan_workspace_bytes + scan_runtime_cache_bytes +
                             batch_a_bytes;
    // writeResult 会在 buildFitResult 中同时持有全量 result/partial/momenta 缓冲
    // （output_full 的 result 分支）与 output_workspace；writeInterfResult 才使用
    // output_full 的 interf 分支（pairs/upcast，通常更大）。默认按 writeResult 的
    // result 分支计；include_write_interf=true 时按完整 output_full 上界计。
    // 流式 writeResult 还会经 evaluateBatchStorage 使用 batch_a，非流式虽不用但
    // 量级较小，统一计入以覆盖流式路径。
    const std::size_t write_result_full =
        output_result_final_bytes + output_result_partial_bytes +
        output_momenta_bytes + output_misc_bytes;
    const std::size_t write =
        output_workspace_bytes + batch_a_bytes +
        (include_write_interf ? output_full_bytes : write_result_full);
    const std::size_t batch_api = batch_api_cache_bytes + batch_a_bytes;
    const std::size_t transient = std::max(
        {init_scratch, fit_hessian, scan, write, batch_api});
    return persistent + hessian_runtime_cache + transient;
}

std::size_t FitExecutionPlan::total_bytes() const
{
    std::size_t total = 0;
    for (const GpuMemoryPlan& g : per_gpu) total += g.total_bytes();
    return total;
}

FitExecutionPlan buildFitExecutionPlan(const RuntimeSpec& spec,
                                       const AmpProgram& program,
                                       const RuntimeEventLayout& layout)
{
    if (spec.mode != RuntimeMode::FitResident)
        throw std::runtime_error(
            "buildFitExecutionPlan: requires RuntimeSpec.mode=fit_resident (got " +
            std::string(runtimeModeName(spec.mode)) +
            "); use buildBatchExecutionPlan for batch/toymc");
    if (spec.event_layout.has_value() && !layout_equals(*spec.event_layout, layout))
        throw std::runtime_error(
            "buildFitExecutionPlan: RuntimeSpec.event_layout differs from the "
            "explicit layout argument");

    const ResolvedRuntimeSpec resolved = resolveRuntimeSpec(spec);
    const Profile& profile = program.profile();
    const ParameterPlan& plan = program.parameterPlan();
    const int n_amp = program.nAmplitudes();
    const int n_polar = program.nPolarizations();
    const int n_theta = program.nTheta();
    if (n_amp <= 0 || n_amp != profile.n_amplitudes)
        throw std::runtime_error(
            "buildFitExecutionPlan: invalid program amplitude count");
    if (n_polar <= 0)
        throw std::runtime_error(
            "buildFitExecutionPlan: program nPolarizations must be >= 1");
    if (n_theta != plan.nTheta() || n_theta != profile.n_theta)
        throw std::runtime_error(
            "buildFitExecutionPlan: program nTheta disagrees with ParameterPlan/Profile");
    if (layout.n_gpus != resolved.n_gpus)
        throw std::runtime_error(
            "buildFitExecutionPlan: layout.n_gpus (" +
            std::to_string(layout.n_gpus) + ") != spec.n_gpus (" +
            std::to_string(resolved.n_gpus) + ")");

    const bool streaming = spec.streaming;
    const LayoutCounts counts =
        validate_layout(layout, n_polar, n_amp, streaming, "buildFitExecutionPlan");
    // 空 GPU 分片不受 runtime 支持（validate_resident_batch 明确要求每卡 momenta
    // 非空）；同时 0 长度 DevBuffer 的 1 元素占位会让 sl_table_peak/aux/scratch/
    // runtime_cache 的按事件公式低估。这里显式 fail-fast，要求每卡 resident > 0。
    for (int g = 0; g < resolved.n_gpus; ++g) {
        const std::size_t gi = static_cast<std::size_t>(g);
        if (counts.n_resident[gi] <= 0)
            throw std::runtime_error(
                "buildFitExecutionPlan: gpu " + std::to_string(g) +
                " has 0 resident events (events=" +
                (gi < layout.events.size() ? "set" : "missing") +
                "); runtime does not support empty GPU shards and the "
                "per-event memory budget would underestimate DevBuffer's "
                "1-element placeholder; reduce n_gpus or move events");
    }

    // 已知样本（Data.phsp / Data.data / Data.bkg）各自总事件数的最大值。BatchIntegrals
    // 每次只扫一个文件，并在 ctx.batch_size 处分块；用已知样本规模给默认 chunk 封顶，
    // 避免小样本的 scan_workspace/scan_runtime_cache/batch_a 仍按 100000 虚高，
    // 从而让预检反映真实规模；外部 phsp_truth 更大时由 BatchIntegrals 按此 chunk 分批，
    // 每批 A/workspace 仍不超过本计划预算（budget 按 batch_scan_events 计）。
    int max_known_sample_events = 0;
    {
        long long sum_phsp = 0, sum_data = 0, sum_bkg = 0;
        for (int g = 0; g < resolved.n_gpus; ++g) {
            const std::size_t gi = static_cast<std::size_t>(g);
            sum_phsp += counts.n_phsp[gi];
            sum_data += counts.n_data[gi];
            sum_bkg += counts.n_bkg[gi];
        }
        max_known_sample_events = static_cast<int>(
            std::max({sum_phsp, sum_data, sum_bkg}));
    }

    // Phase 2C 复审加固（v2.1）：env 在此**一次**冻结为 ExecutionPolicy（Hessian
    // chunks 按已知样本总事件数封顶；keep_slamp 为 env-only CTPWA_KEEP_SLAMP）。
    const ExecutionPolicy policy =
        executionPolicyFromEnv(max_known_sample_events);
    if (policy.jit)
        throw std::runtime_error(
            "buildFitExecutionPlan: CTPWA_JIT=1 enables JIT materialization buffers "
            "that are not yet accounted in FitExecutionPlan; unset CTPWA_JIT (or "
            "set CTPWA_NO_JIT=1) to use the plan budget");

    const FitStaticModel model =
        analyze_static_model(program, df_elem_bytes(resolved), policy);

    // 分块策略（与冻结 policy 对齐）
    const int n_partials = profile.n_sl_groups > 0
                               ? profile.n_sl_groups
                               : std::max(1, profile.n_waves);
    const int write_result_batch_events =
        compute_write_result_batch_events(n_polar, n_amp, n_partials);
    const int phsp_gram_batch_events =
        compute_phsp_gram_batch_events(n_polar, n_amp);
    const int phsp_stream_batch_events =
        compute_phsp_stream_batch_events(n_polar, n_amp);
    const int default_batch_scan_events =
        std::min(100000, std::max(1, max_known_sample_events));
    const int batch_scan_events =
        env_positive_int("CTPWA_TRUTH_BATCH", default_batch_scan_events);

    FitExecutionPlan fit;
    fit.spec = spec;
    fit.resolved = resolved;
    fit.event_layout = layout;
    fit.policy = policy;
    fit.n_gpus = resolved.n_gpus;
    fit.n_amplitudes = n_amp;
    fit.n_polar = n_polar;
    fit.n_theta = n_theta;
    fit.n_particles = model.n_particles;
    fit.n_config_particles = static_cast<int>(program.particles().size());
    fit.n_partials = n_partials;
    fit.n_sl_peak = static_cast<int>(model.sl_peak_rows);
    fit.n_sl_full_rows = model.full_sl_rows;
    fit.phsp_freed = streaming;
    // early_sl_release = program 静态早释放属性 && !冻结的 env-only keep_slamp
    // （trans/var_equal 关闭逐 JP 早释放；Initialize 末尾仍按 keep_slamp 释放固定链）。
    fit.early_sl_release =
        program.earlyStaticSLReleaseEnabled() && !policy.keep_slamp;
    fit.primary_device = spec.device;
    fit.gram_device = spec.device;
    fit.batch_scan_events = batch_scan_events;
    fit.phsp_gram_batch_events = phsp_gram_batch_events;
    fit.phsp_stream_batch_events = phsp_stream_batch_events;
    fit.write_result_batch_events = write_result_batch_events;
    fit.hessian_segment_chunk_events = policy.hessian_segment_chunk_events;
    fit.hessian_unified_chunk_events = policy.hessian_unified_chunk_events;
    fit.hessian_uh_sum_nt = model.uh_sum_nt;
    fit.hessian_uh_sum_nt_pol = model.uh_sum_nt_pol;
    fit.hessian_uh_sum_nsl_npr_nsigma = model.uh_sum_nsl_npr_nsigma;
    fit.hessian_uh_sum_nres = model.uh_sum_nres;

    const std::size_t elem = amp_elem_bytes(resolved);
    const std::size_t gram_bytes =
        static_cast<std::size_t>(n_amp) * static_cast<std::size_t>(n_amp) * 16;
    const int n_gpus = fit.n_gpus;
    // BatchIntegrals 每卡 A 表上限：n_batch 均分给 active_gpus ≤ n_gpus；
    // 另外 writeResult/writeInterfResult 的流式分支按 phsp_stream_batch_events
    // 重建 chunk A（每卡 ≤ min(phsp_stream_batch_events, nPhsp_g)），两者取大。
    const int batch_scan_events_per_gpu =
        batch_scan_events > 0
            ? std::max(1, (batch_scan_events + n_gpus - 1) / n_gpus)
            : 0;
    const std::size_t pol_map_size = program.polarizationMap().size();
    const int n_polar_total = program.nPolarizationsTotal();
    // 各卡 batch A/scan 事件上限与 batch API 全局分块上限：
    //   batch_a_events_gpu = max({ceil(batch_scan_events/n_gpus),
    //                             stream_events_gpu, 1})
    //   fit.batch_api_max_events = max_g(batch_a_events_gpu)
    std::vector<int> batch_a_events_per_gpu(static_cast<std::size_t>(n_gpus), 0);
    int batch_api_max_events = 0;
    for (int g = 0; g < n_gpus; ++g) {
        const std::size_t gi = static_cast<std::size_t>(g);
        const int n_phsp_g = counts.n_phsp[gi];
        const int stream_g =
            (n_phsp_g > 0 && phsp_stream_batch_events > 0)
                ? std::min(phsp_stream_batch_events, n_phsp_g)
                : 0;
        const int ev_g = std::max({batch_scan_events_per_gpu, stream_g, 1});
        batch_a_events_per_gpu[gi] = ev_g;
        if (ev_g > batch_api_max_events) batch_api_max_events = ev_g;
    }
    fit.batch_api_max_events = batch_api_max_events;

    fit.per_gpu.resize(static_cast<std::size_t>(n_gpus));
    for (int g = 0; g < n_gpus; ++g) {
        const std::size_t gi = static_cast<std::size_t>(g);
        const int n_phsp = counts.n_phsp[gi];
        const int n_data = counts.n_data[gi];
        const int n_bkg = counts.n_bkg[gi];
        const int n_resident = counts.n_resident[gi];
        const std::size_t ev_off_size = layout.events_offsets[gi].size();
        const std::size_t amp_off_size = layout.amp_offsets[gi].size();

        GpuMemoryPlan gpu;
        gpu.device = g;
        gpu.n_phsp = n_phsp;
        gpu.n_data = n_data;
        gpu.n_bkg = n_bkg;
        gpu.n_resident = n_resident;
        // 全局 batch API cap 镜像（所有卡同值；仅 bytes 字段按 device0 放置）。
        gpu.batch_api_max_events = batch_api_max_events;

        // resident A（exact）
        const int a_elems = layout.amp_offsets[gi].empty()
                                ? 0
                                : layout.amp_offsets[gi].back();
        gpu.resident_a_bytes = static_cast<std::size_t>(a_elems) * elem;
        // SL 主表峰值
        gpu.sl_table_peak_bytes =
            static_cast<std::size_t>(n_resident) *
            static_cast<std::size_t>(n_polar) *
            static_cast<std::size_t>(model.sl_peak_rows) * kSlElemBytes;
        // cas 辅助表
        gpu.sl_table_aux_bytes =
            cas_aux_for_gpu(model, n_resident, n_polar_total, pol_map_size);
        // computeSLAmps 瞬时 scratch
        gpu.sl_scratch_peak_bytes =
            sl_scratch_peak_for_gpu(model, n_resident, policy.sl_batch_bytes);
        // AmpCalc 持久缓存
        gpu.runtime_cache_bytes =
            ampcalc_cache_for_gpu(model, n_resident, n_theta, ev_off_size,
                                  amp_off_size, n_gpus,
                                  g == fit.primary_device);
        // NLL / Hessian / Output
        gpu.nll_workspace_bytes =
            nll_workspace_for_gpu(n_phsp, n_data, n_bkg, n_amp, n_polar, n_theta,
                                  resolved.float_amps, streaming,
                                  g == fit.primary_device, n_gpus);
        gpu.hessian_workspace_bytes =
            (g == fit.primary_device)
                ? hessian_workspace_bytes(n_amp, n_theta)
                : 0u;
        // Hessian 瞬态（vv/segment + unified + remote + peer + db weights + 返回张量）
        {
            const HessianTransientBudget hb = hessian_transient_for_gpu(
                model, n_data, n_bkg, n_phsp, n_amp, n_polar, n_theta,
                resolved.float_amps, g == fit.primary_device, n_gpus,
                policy.hessian_segment_chunk_events,
                policy.hessian_unified_chunk_events, policy.hess_fast);
            gpu.hessian_segment_chunk_events = policy.hessian_segment_chunk_events;
            gpu.hessian_unified_chunk_events = policy.hessian_unified_chunk_events;
            gpu.hessian_segment_transient_bytes = hb.segment;
            gpu.hessian_unified_transient_bytes = hb.unified;
            gpu.hessian_transient_bytes = hb.total;
        }
        gpu.output_workspace_bytes =
            output_workspace_for_gpu(
                n_phsp,
                // writeResult 非流式用 write_result_batch_events；流式分支/
                // writeInterfResult 用 phsp_stream_batch_events；取大者作上界
                // （两者公式相近，且 planning 阶段无法区分调用路径）。
                std::max(write_result_batch_events, phsp_stream_batch_events),
                n_polar, n_amp, n_partials, resolved.float_amps);
        // 写出全量缓冲（full-size 输出 + momenta + misc）
        {
            const OutputFullBudget ob = output_full_for_gpu(
                n_phsp, counts.n_total[gi], fit.n_config_particles, n_polar,
                n_amp, n_partials, resolved.float_amps);
            gpu.output_particles = ob.n_particles;
            gpu.output_result_final_bytes = ob.result_final;
            gpu.output_result_partial_bytes = ob.result_partial;
            gpu.output_momenta_bytes = ob.momenta;
            gpu.output_interf_total_bytes = ob.interf_total;
            gpu.output_interf_partial_bytes = ob.interf_partial;
            gpu.output_interf_pairs_bytes = ob.interf_pairs;
            gpu.output_interf_upcast_bytes = ob.interf_upcast;
            gpu.output_misc_bytes = ob.misc;
            gpu.output_full_bytes = ob.full;
        }
        // 内部 batch scan / 流式写出 chunk（A / workspace / 懒建 runtime context）
        const int batch_a_events_gpu = batch_a_events_per_gpu[gi];
        gpu.batch_a_bytes =
            static_cast<std::size_t>(batch_a_events_gpu) *
            static_cast<std::size_t>(n_polar) *
            static_cast<std::size_t>(n_amp) * elem;
        gpu.scan_workspace_bytes =
            scan_workspace_for_gpu(batch_scan_events, n_polar, n_amp,
                                   resolved.float_amps, g == fit.primary_device,
                                   n_theta);
        // 唯一 scan context（n_gpus 全量）的 runtime cache 上界与 breakdown：
        // primary && n_gpus>1 的 d_grad_per_gpu_ reduce scratch 已含在 ampcalc 项内，
        // 并单独暴露为 scan_reduce_scratch_bytes（子集，不是加项）。
        {
            const std::size_t scan_ampcalc = ampcalc_cache_for_gpu(
                model, batch_a_events_gpu, n_theta, ev_off_size, amp_off_size,
                n_gpus, g == fit.primary_device);
            const std::size_t scan_sl_peak =
                static_cast<std::size_t>(batch_a_events_gpu) *
                static_cast<std::size_t>(n_polar) * model.full_sl_rows *
                kSlElemBytes;
            const std::size_t scan_sl_aux =
                cas_aux_for_gpu(model, batch_a_events_gpu, n_polar_total,
                                pol_map_size);
            const std::size_t scan_sl_scratch = sl_scratch_peak_for_gpu(
                model, batch_a_events_gpu, policy.sl_batch_bytes);
            const std::size_t scan_reduce =
                (g == fit.primary_device && n_gpus > 1)
                    ? static_cast<std::size_t>(n_theta) * kDoubleBytes
                    : 0u;
            gpu.scan_ampcalc_cache_bytes = scan_ampcalc;
            gpu.scan_sl_peak_bytes = scan_sl_peak;
            gpu.scan_sl_aux_bytes = scan_sl_aux;
            gpu.scan_sl_scratch_bytes = scan_sl_scratch;
            gpu.scan_reduce_scratch_bytes = scan_reduce;
            gpu.scan_runtime_cache_bytes =
                scan_ampcalc + scan_sl_peak + scan_sl_aux + scan_sl_scratch;
        }
        // batch API 上下文（fit runtime 懒建；固定 1 GPU/device 0）：仅 g==0 非零。
        if (g == 0) {
            const BatchApiCacheBudget bb = batch_api_cache_for_device0(
                model, batch_api_max_events, n_amp, n_polar, n_theta, elem,
                ev_off_size, amp_off_size, n_polar_total, pol_map_size, policy,
                resolved);
            gpu.batch_api_ampcalc_cache_bytes = bb.ampcalc;
            gpu.batch_api_sl_peak_bytes = bb.sl_peak;
            gpu.batch_api_sl_aux_bytes = bb.sl_aux;
            gpu.batch_api_sl_scratch_bytes = bb.sl_scratch;
            gpu.batch_api_a_bytes = bb.a;
            gpu.batch_api_workspace_bytes = bb.workspace;
            gpu.batch_api_output_bytes = bb.output;
            gpu.batch_api_cache_bytes = bb.total;
        }
        // Gram（仅 gram_device）
        gpu.gram_bytes = (g == fit.gram_device) ? gram_bytes : 0u;
        gpu.gram_double_bytes =
            (g == fit.gram_device && streaming) ? gram_bytes : 0u;
        // Gram 构建/重建工作区（resident 与 streaming 包络）
        {
            const GramWorkspaceBudget gb = gram_workspace_for_gpu(
                n_phsp, n_polar, n_amp, resolved.float_amps,
                g == fit.gram_device, phsp_gram_batch_events,
                phsp_stream_batch_events);
            gpu.gram_resident_workspace_bytes = gb.resident;
            gpu.gram_stream_workspace_bytes = gb.stream;
            gpu.gram_workspace_bytes = gb.total;
        }
        // 数据侧权重（保守：仍按全部样本事件计；无权重时实际更小）
        gpu.input_weights_bytes =
            static_cast<std::size_t>(counts.n_total[gi]) * kDoubleBytes;
        // θ 缓冲（仅 primary）
        gpu.theta_bytes =
            (g == fit.primary_device)
                ? static_cast<std::size_t>(n_theta) * kDoubleBytes
                : 0u;

        // regions：顺序固定，供 MemoryLedger / 诊断直接遍历。
        auto add_region = [&gpu](const char* name, std::size_t bytes, bool exact) {
            gpu.regions.push_back(RegionBudget{name, bytes, exact});
        };
        add_region("resident_a", gpu.resident_a_bytes, true);
        add_region("sl_table_peak", gpu.sl_table_peak_bytes, false);
        add_region("sl_table_aux", gpu.sl_table_aux_bytes, false);
        add_region("sl_scratch_peak", gpu.sl_scratch_peak_bytes, false);
        add_region("runtime_cache", gpu.runtime_cache_bytes, false);
        add_region("nll_workspace", gpu.nll_workspace_bytes, false);
        add_region("hessian_workspace", gpu.hessian_workspace_bytes, false);
        add_region("hessian_transient", gpu.hessian_transient_bytes, false);
        add_region("output_workspace", gpu.output_workspace_bytes, false);
        add_region("output_full", gpu.output_full_bytes, false);
        add_region("batch_a", gpu.batch_a_bytes, false);
        add_region("scan_workspace", gpu.scan_workspace_bytes, false);
        add_region("scan_runtime_cache", gpu.scan_runtime_cache_bytes, false);
        add_region("batch_api_cache", gpu.batch_api_cache_bytes, false);
        add_region("gram", gpu.gram_bytes, false);
        add_region("gram_double", gpu.gram_double_bytes, false);
        add_region("gram_workspace", gpu.gram_workspace_bytes, false);
        add_region("input_weights", gpu.input_weights_bytes, false);
        add_region("theta", gpu.theta_bytes, false);

        fit.per_gpu[gi] = std::move(gpu);
    }

    // 防溢出/自洽校验（并由 validate 复核）。
    fit.validate();
    return fit;
}

void FitExecutionPlan::validate() const
{
    auto fail = [](const std::string& msg) {
        throw std::runtime_error("FitExecutionPlan::validate: " + msg);
    };
    if (spec.mode != RuntimeMode::FitResident)
        fail("spec.mode must be fit_resident (got " +
             std::string(runtimeModeName(spec.mode)) + ")");
    if (policy.jit)
        fail("policy.jit must be false (JIT materialization buffers are not budgeted)");
    if (policy.keep_slamp && early_sl_release)
        fail("early_sl_release must be false when policy.keep_slamp is true");
    if (hessian_segment_chunk_events != policy.hessian_segment_chunk_events ||
        hessian_unified_chunk_events != policy.hessian_unified_chunk_events)
        fail("hessian chunk fields must mirror policy");
    if (hessian_segment_chunk_events <= 0 ||
        hessian_unified_chunk_events <= 0)
        fail("hessian chunk events must be > 0");
    if (n_config_particles < 0 || n_partials <= 0)
        fail("invalid n_config_particles/n_partials");
    if (hessian_uh_sum_nt_pol !=
        hessian_uh_sum_nt * static_cast<std::size_t>(n_polar))
        fail("hessian_uh_sum_nt_pol != hessian_uh_sum_nt * n_polar");
    if (batch_api_max_events <= 0)
        fail("batch_api_max_events must be > 0");
    const ResolvedRuntimeSpec expect = resolveRuntimeSpec(spec);
    if (resolved.is_cuda != expect.is_cuda || resolved.device != expect.device ||
        resolved.n_gpus != expect.n_gpus ||
        resolved.float_amps != expect.float_amps ||
        resolved.d_f_float != expect.d_f_float ||
        resolved.precision != expect.precision)
        fail("resolved spec disagrees with resolveRuntimeSpec(spec)");
    if (n_gpus < 1 || n_gpus != resolved.n_gpus)
        fail("n_gpus must equal resolved.n_gpus (>=1)");
    if (event_layout.n_gpus != n_gpus)
        fail("event_layout.n_gpus != n_gpus");
    if (static_cast<int>(per_gpu.size()) != n_gpus)
        fail("per_gpu size != n_gpus");
    if (primary_device < 0 || primary_device >= n_gpus)
        fail("primary_device out of range");
    if (gram_device != primary_device || gram_device < 0 || gram_device >= n_gpus)
        fail("gram_device must equal primary_device and be in range");
    if (n_amplitudes <= 0 || n_polar <= 0 || n_theta < 0 || n_particles <= 0)
        fail("invalid model dimensions (n_amplitudes/n_polar/n_theta/n_particles)");
    if (n_sl_peak < 0)
        fail("n_sl_peak must be >= 0");
    if (batch_scan_events < 0 || phsp_gram_batch_events < 0 ||
        phsp_stream_batch_events < 0 || write_result_batch_events < 0)
        fail("negative chunk sizes");

    const LayoutCounts counts =
        validate_layout(event_layout, n_polar, n_amplitudes, phsp_freed,
                        "FitExecutionPlan::validate");
    for (int g = 0; g < n_gpus; ++g) {
        if (counts.n_resident[static_cast<std::size_t>(g)] <= 0)
            fail("gpu " + std::to_string(g) +
                 " has 0 resident events (empty GPU shards unsupported)");
    }
    const std::size_t elem = amp_elem_bytes(resolved);
    const std::size_t gram_bytes =
        static_cast<std::size_t>(n_amplitudes) *
        static_cast<std::size_t>(n_amplitudes) * 16;
    // 复核 batch_a_events_gpu / batch_api_max_events（与 buildFitExecutionPlan 同口径）。
    {
        const int scan_per_gpu =
            batch_scan_events > 0
                ? std::max(1, (batch_scan_events + n_gpus - 1) / n_gpus)
                : 0;
        int expect_max = 0;
        for (int g = 0; g < n_gpus; ++g) {
            const std::size_t gi = static_cast<std::size_t>(g);
            const int n_phsp_g = counts.n_phsp[gi];
            const int stream_g =
                (n_phsp_g > 0 && phsp_stream_batch_events > 0)
                    ? std::min(phsp_stream_batch_events, n_phsp_g)
                    : 0;
            const int ev_g = std::max({scan_per_gpu, stream_g, 1});
            expect_max = std::max(expect_max, ev_g);
        }
        if (batch_api_max_events != expect_max)
            fail("batch_api_max_events != max_g(batch_a_events_gpu) (got " +
                 std::to_string(batch_api_max_events) + ", expected " +
                 std::to_string(expect_max) + ")");
    }
    // 校验用静态模型投影（仅含 formula 所需的全局系数/行数）。
    FitStaticModel model_proj;
    model_proj.full_sl_rows = n_sl_full_rows;
    model_proj.uh_sum_nt = hessian_uh_sum_nt;
    model_proj.uh_sum_nt_pol = hessian_uh_sum_nt_pol;
    model_proj.uh_sum_nsl_npr_nsigma = hessian_uh_sum_nsl_npr_nsigma;
    model_proj.uh_sum_nres = hessian_uh_sum_nres;
    static const char* const kRegionOrder[19] = {
        "resident_a",       "sl_table_peak",      "sl_table_aux",
        "sl_scratch_peak",  "runtime_cache",      "nll_workspace",
        "hessian_workspace", "hessian_transient", "output_workspace",
        "output_full",      "batch_a",            "scan_workspace",
        "scan_runtime_cache", "batch_api_cache",  "gram",
        "gram_double",      "gram_workspace",     "input_weights",
        "theta"};

    for (int g = 0; g < n_gpus; ++g) {
        const std::size_t gi = static_cast<std::size_t>(g);
        const GpuMemoryPlan& gpu = per_gpu[gi];
        const std::string ctx = "gpu " + std::to_string(g) + ": ";
        if (gpu.device != g) fail(ctx + "per_gpu.device != index");
        if (gpu.n_phsp != counts.n_phsp[gi] || gpu.n_data != counts.n_data[gi] ||
            gpu.n_bkg != counts.n_bkg[gi] ||
            gpu.n_resident != counts.n_resident[gi])
            fail(ctx + "per-sample event counts disagree with event_layout");
        const std::size_t expect_a =
            event_layout.amp_offsets[gi].empty()
                ? 0
                : static_cast<std::size_t>(event_layout.amp_offsets[gi].back()) * elem;
        if (gpu.resident_a_bytes != expect_a)
            fail(ctx + "resident_a_bytes != amp_offsets.back()*amp_elem_bytes");
        const std::size_t expect_sl =
            static_cast<std::size_t>(gpu.n_resident) *
            static_cast<std::size_t>(n_polar) *
            static_cast<std::size_t>(n_sl_peak) * kSlElemBytes;
        if (gpu.sl_table_peak_bytes != expect_sl)
            fail(ctx + "sl_table_peak_bytes != n_resident*n_polar*n_sl_peak*16");
        if ((g == gram_device) != (gpu.gram_bytes == gram_bytes))
            fail(ctx + "gram placement/bytes mismatch");
        if ((g == gram_device && phsp_freed) != (gpu.gram_double_bytes == gram_bytes))
            fail(ctx + "gram_double placement/bytes mismatch");
        if (gpu.theta_bytes != 0 && g != primary_device)
            fail(ctx + "theta_bytes placed on non-primary device");
        if (gpu.hessian_workspace_bytes != 0 && g != primary_device)
            fail(ctx + "hessian_workspace_bytes placed on non-primary device");
        if (gpu.hessian_segment_chunk_events != hessian_segment_chunk_events ||
            gpu.hessian_unified_chunk_events != hessian_unified_chunk_events)
            fail(ctx + "hessian chunk fields disagree with FitExecutionPlan");
        if (gpu.batch_api_max_events != batch_api_max_events)
            fail(ctx + "batch_api_max_events != FitExecutionPlan.batch_api_max_events");
        {
            const int scan_per_gpu =
                batch_scan_events > 0
                    ? std::max(1, (batch_scan_events + n_gpus - 1) / n_gpus)
                    : 0;
            const int stream_g =
                (gpu.n_phsp > 0 && phsp_stream_batch_events > 0)
                    ? std::min(phsp_stream_batch_events, gpu.n_phsp)
                    : 0;
            const int expect_ba = std::max({scan_per_gpu, stream_g, 1});
            const std::size_t expect_batch_a =
                static_cast<std::size_t>(expect_ba) *
                static_cast<std::size_t>(n_polar) *
                static_cast<std::size_t>(n_amplitudes) * elem;
            if (gpu.batch_a_bytes != expect_batch_a)
                fail(ctx + "batch_a_bytes != batch_a_events_gpu*n_polar*n_amp*elem");
        }
        // 新 region 公式自洽（output_full / gram_workspace / hessian_transient）。
        {
            const OutputFullBudget ob = output_full_for_gpu(
                gpu.n_phsp, counts.n_total[gi], n_config_particles, n_polar,
                n_amplitudes, n_partials, resolved.float_amps);
            if (gpu.output_particles != n_config_particles ||
                gpu.output_result_final_bytes != ob.result_final ||
                gpu.output_result_partial_bytes != ob.result_partial ||
                gpu.output_momenta_bytes != ob.momenta ||
                gpu.output_interf_total_bytes != ob.interf_total ||
                gpu.output_interf_partial_bytes != ob.interf_partial ||
                gpu.output_interf_pairs_bytes != ob.interf_pairs ||
                gpu.output_interf_upcast_bytes != ob.interf_upcast ||
                gpu.output_misc_bytes != ob.misc ||
                gpu.output_full_bytes != ob.full)
                fail(ctx + "output_full fields disagree with formula");
            const GramWorkspaceBudget gb = gram_workspace_for_gpu(
                gpu.n_phsp, n_polar, n_amplitudes, resolved.float_amps,
                g == gram_device, phsp_gram_batch_events,
                phsp_stream_batch_events);
            if (gpu.gram_resident_workspace_bytes != gb.resident ||
                gpu.gram_stream_workspace_bytes != gb.stream ||
                gpu.gram_workspace_bytes != gb.total)
                fail(ctx + "gram_workspace fields disagree with formula");
            const HessianTransientBudget hb = hessian_transient_for_gpu(
                model_proj, gpu.n_data, gpu.n_bkg, gpu.n_phsp, n_amplitudes,
                n_polar, n_theta, resolved.float_amps, g == primary_device,
                n_gpus, hessian_segment_chunk_events,
                hessian_unified_chunk_events, policy.hess_fast);
            if (gpu.hessian_segment_transient_bytes != hb.segment ||
                gpu.hessian_unified_transient_bytes != hb.unified ||
                gpu.hessian_transient_bytes != hb.total)
                fail(ctx + "hessian_transient fields disagree with formula");
            if (gpu.scan_runtime_cache_bytes !=
                    gpu.scan_ampcalc_cache_bytes + gpu.scan_sl_peak_bytes +
                        gpu.scan_sl_aux_bytes + gpu.scan_sl_scratch_bytes)
                fail(ctx + "scan_runtime_cache_bytes != breakdown sum");
            const std::size_t expect_reduce =
                (g == primary_device && n_gpus > 1)
                    ? static_cast<std::size_t>(n_theta) * kDoubleBytes
                    : 0u;
            if (gpu.scan_reduce_scratch_bytes != expect_reduce)
                fail(ctx + "scan_reduce_scratch_bytes mismatch");
            if (gpu.scan_reduce_scratch_bytes > gpu.scan_ampcalc_cache_bytes)
                fail(ctx + "scan_reduce_scratch_bytes must be a subset of scan_ampcalc_cache_bytes");
        }
        // batch API 上下文（固定 device 0）：公式自洽 + placement。
        {
            const std::size_t N =
                static_cast<std::size_t>(std::max(0, batch_api_max_events));
            const std::size_t theta_region = align256(
                static_cast<std::size_t>(std::max(0, n_theta)) * kDoubleBytes);
            const std::size_t vector_region =
                align256(static_cast<std::size_t>(std::max(0, n_amplitudes)) *
                         kComplexElemBytes);
            const std::size_t upcast_region =
                (resolved.float_amps && !kCompiledFloatSo)
                    ? align256(N * static_cast<std::size_t>(n_polar) *
                               static_cast<std::size_t>(n_amplitudes) *
                               kComplexElemBytes)
                    : 0u;
            if (g == 0) {
                if (gpu.batch_api_a_bytes !=
                        N * static_cast<std::size_t>(n_polar) *
                            static_cast<std::size_t>(n_amplitudes) * elem ||
                    gpu.batch_api_output_bytes != N * kDoubleBytes ||
                    gpu.batch_api_workspace_bytes !=
                        theta_region + vector_region + upcast_region ||
                    gpu.batch_api_sl_peak_bytes !=
                        N * static_cast<std::size_t>(n_polar) *
                            n_sl_full_rows * kSlElemBytes ||
                    gpu.batch_api_cache_bytes !=
                        gpu.batch_api_ampcalc_cache_bytes +
                            gpu.batch_api_sl_peak_bytes +
                            gpu.batch_api_sl_aux_bytes +
                            gpu.batch_api_sl_scratch_bytes +
                            gpu.batch_api_a_bytes +
                            gpu.batch_api_workspace_bytes +
                            gpu.batch_api_output_bytes)
                    fail(ctx + "batch_api_cache fields disagree with formula");
            } else {
                if (gpu.batch_api_ampcalc_cache_bytes != 0 ||
                    gpu.batch_api_sl_peak_bytes != 0 ||
                    gpu.batch_api_sl_aux_bytes != 0 ||
                    gpu.batch_api_sl_scratch_bytes != 0 ||
                    gpu.batch_api_a_bytes != 0 ||
                    gpu.batch_api_workspace_bytes != 0 ||
                    gpu.batch_api_output_bytes != 0 ||
                    gpu.batch_api_cache_bytes != 0)
                    fail(ctx + "batch_api_cache must be placed on device 0 only");
            }
        }

        // regions：固定 19 个、顺序/名称/exact 标志固定。
        if (gpu.regions.size() != 19)
            fail(ctx + "regions size (" +
                 std::to_string(gpu.regions.size()) + ") != 19");
        for (std::size_t ri = 0; ri < gpu.regions.size(); ++ri) {
            if (gpu.regions[ri].name != kRegionOrder[ri])
                fail(ctx + "region[" + std::to_string(ri) + "] name '" +
                     gpu.regions[ri].name + "' != expected '" +
                     kRegionOrder[ri] + "'");
            if (gpu.regions[ri].exact != (ri == 0))
                fail(ctx + "region '" + gpu.regions[ri].name +
                     "' exact flag mismatch (only resident_a is exact)");
        }

        // 字段与 regions 一致性
        std::size_t region_sum = 0;
        auto find_region = [&gpu, &ctx, &fail](const char* name) -> std::size_t {
            for (const RegionBudget& r : gpu.regions) {
                if (r.name == name) return r.bytes;
            }
            fail(ctx + std::string("missing region '") + name + "'");
            return 0;
        };
        for (const RegionBudget& r : gpu.regions) region_sum += r.bytes;
        if (region_sum != gpu.total_bytes()) fail(ctx + "region sum mismatch");
        if (find_region("resident_a") != gpu.resident_a_bytes ||
            find_region("sl_table_peak") != gpu.sl_table_peak_bytes ||
            find_region("sl_table_aux") != gpu.sl_table_aux_bytes ||
            find_region("sl_scratch_peak") != gpu.sl_scratch_peak_bytes ||
            find_region("runtime_cache") != gpu.runtime_cache_bytes ||
            find_region("nll_workspace") != gpu.nll_workspace_bytes ||
            find_region("hessian_workspace") != gpu.hessian_workspace_bytes ||
            find_region("hessian_transient") != gpu.hessian_transient_bytes ||
            find_region("output_workspace") != gpu.output_workspace_bytes ||
            find_region("output_full") != gpu.output_full_bytes ||
            find_region("batch_a") != gpu.batch_a_bytes ||
            find_region("scan_workspace") != gpu.scan_workspace_bytes ||
            find_region("scan_runtime_cache") != gpu.scan_runtime_cache_bytes ||
            find_region("batch_api_cache") != gpu.batch_api_cache_bytes ||
            find_region("gram") != gpu.gram_bytes ||
            find_region("gram_double") != gpu.gram_double_bytes ||
            find_region("gram_workspace") != gpu.gram_workspace_bytes ||
            find_region("input_weights") != gpu.input_weights_bytes ||
            find_region("theta") != gpu.theta_bytes)
            fail(ctx + "region bytes disagree with GpuMemoryPlan fields");
    }
    if (per_gpu.empty()) fail("per_gpu empty");
}

}  // namespace ctpwa
