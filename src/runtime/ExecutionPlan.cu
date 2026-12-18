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
//     NLL / Hessian / Output workspace / 批扫描 A 与 workspace / Gram / 分块 /
//     放置）；MemoryLedger 按 region 对账实际分配；
//   * splitEventsAcrossGpus / makeRuntimeEventLayout：原 FitAllocationAdapter 中的
//     事件分卡与 resident 布局构造规则迁入计划层（task-32 删除适配器后仍可用）。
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
//                           的峰值累计得到；early=false（含 CTPWA_KEEP_SLAMP）时
//                           为全表 Σ nSL*nSigma。
//       sl_table_aux      = Σ_cas（σ 动量数组 nSigma*nEv*n_particles*32 +
//                           d_mom_structs/d_mom_tab/d_sign_tab/d_decayNodes/
//                           d_slCombination/d_polarization_map）上界；cas 释放后
//                           仅保留 σ=0 动量，本预算取全量上界（安全）。
//       sl_scratch_peak   = max_cas( min(nEv, SL 批上限) * scratch_per_sl * 16 +
//                           3*nNodes*4 )（computeSLAmps 瞬时 d_amp_buffer/
//                           d_dimj 峰值；CTPWA_SL_BATCH_MB 控制单批上限）。
//       runtime_cache     = Σ_blocks [d_resonances + d_all_params + d_all_channels
//                           （channels + AST aux 上界）] + θ>0 时 Σ_blocks maps +
//                           ad_desc + off caches + params/grad_per_gpu +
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
//                           amp upcast + total + partial + interf 最坏 pair 数）。
//       batch_a           = ceil(batch_scan_events / n_gpus) * n_polar * n_amp *
//                           amp_elem_bytes（内部 BatchIntegrals 批 A 每卡上限）。
//       scan_workspace    = batch_scan_events*(n_polar*16 + n_polar*n_amp*16
//                           + upcast?n_polar*n_amp*16:0 + 8)（BatchIntegrals/
//                           MatrixErrors 每卡瞬态 ws_* 上界）。
//       scan_runtime_cache= 懒建 batch-scan 上下文（AmpCalc+cas）上界：同一
//                           runtime_cache 公式以 nEv=ceil(batch_scan_events/n_gpus)
//                           + 全表 SL + 全量 cas aux（保守；实际常 < 计划）。
//       gram / gram_double= nAmp²*16（primary；streaming 另加 double 版）。
//       input_weights     = Σ_all_samples events[g][*] * 8（EventData 原始权重上界）。
//       theta             = n_theta*8（primary）。
//     分块策略（不查空闲显存；env 覆盖保留）：
//       write_result_batch_events：CTPWA_WR_BATCH>0 优先；否则 100000 与
//           200MB/per_ev（per_ev=nPolar*nAmp*8+npartials*8+8）取小，下限 2000；
//       phsp_gram_batch_events：min(150000, 512MB/(nPolar*nAmp*16))，下限 1；
//       phsp_stream_batch_events：min(100000, 200MB/(nPolar*nAmp*8))，下限 2000；
//       batch_scan_events：CTPWA_TRUTH_BATCH>0 优先；否则
//           min(100000, max(已知样本事件数))（data/phsp/bkg 各自的总事件数取最大；
//           外部 truth 文件更大时由 BatchIntegrals 按该 chunk 分批，仍受计划约束，
//           小样本不再按 100000 虚高预算）。
//   * CTPWA_JIT=1 的 JIT 物化缓存未纳入上述公式：buildFitExecutionPlan 显式抛错
//     （默认 JIT 关闭；需 JIT 时请先扩展预算公式）。
//   * 空 batch（Batch 计划 N=0）合法：保留结构；Fit 计划允许 n_resident[g]=0。

#include <runtime/ExecutionPlan.h>

#include <CudaCompat.h>   // 非 CUDA 构建的 float2/cuDoubleComplex + CTPWA_HAS_CUDA
#include <Resonance.cuh>  // DeviceResonance / ResModelType（纯 host）
#include <runtime/AmpProgram.h>

#include <algorithm>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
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

// ---- 模型 AST aux 上界（实测：BWR aux+aux2≈78k doubles、BW≈3.1k、ONE≈46、
//      Flatte≈0.094M/0.51M/1.6M/3.5M doubles (P=3/5/7/9)、GS≈0.90M doubles）----
// 返回该共振态在 d_all_channels 中 aux+aux2 的保守 doubles 上界。config 自带的
// aux（Custom/Hist/Interp）另计入 res.getAuxData().size()（见 block 预算）。
std::size_t model_aux_upper_doubles(const Resonance& res)
{
    const ResModelType t = res.getModelType();
    const std::size_t P = std::max<std::size_t>(1, res.getOrderedParams().size());
    const std::size_t nch = res.getChannels().size();
    switch (t) {
        case ResModelType::BWR:
            // has_bf=true 实测 78,311；给 ~1.5× 上界
            return 120000;
        case ResModelType::BW:
            return 10000;
        case ResModelType::ONE:
            return 1000;
        case ResModelType::Flatte: {
            // 6000*P^3：P=3→162k、5→750k、7→2.058M、9→4.374M（实测 94k/511k/1.6M/3.52M）
            if (P > 1000) return std::numeric_limits<std::size_t>::max() / 16;
            return 6000ULL * P * P * P + 2 * nch + 64;
        }
        case ResModelType::GS:
            // 实测 aux+aux2 = 898,126 doubles；给 ~1.7× 上界
            return 1500000;
        default:
            // Hist / Custom / Interp：使用 config 自带 aux（另加实际值）
            return 1024;
    }
}

// ---- 计划构建内部结构 ----

struct ChainBudgetInfo {
    int n_sigma = 1;
    int n_slcombs = 0;
    int n_nodes = 0;
    int n_particles = 0;            // 该 chain 的 cas 索引空间粒子数（节点 ∪ 末态）
    std::size_t sl_slots = 0;       // Σ len(sl_combinations)
    std::size_t scratch_per_sl = 0; // computeSLAmps 每 SL 每事件 scratch 元素数
};

struct BlockBudgetInfo {
    int chain_program_index = -1;
    int n_free = 0;
    int n_local = 0;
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
};

std::size_t compute_scratch_per_sl(const AmpProgramChain& chain)
{
    std::vector<std::string> labels;
    std::vector<std::size_t> shapes;
    std::size_t scratch = 0;
    for (std::size_t ni = 0; ni < chain.nodes.size(); ++ni) {
        const DecayNodeHost& node = chain.nodes[ni];
        const auto& jv = node.amp.getJValues();
        const int dj = std::max(1, jv[0]);
        const int dj1 = std::max(1, jv[1]);
        const int dj2 = std::max(1, jv[2]);
        const std::size_t amp_size =
            static_cast<std::size_t>(dj) * dj1 * dj2;
        const int max_dim = std::max(dj1, dj2);
        const std::size_t transient =
            2 * amp_size + static_cast<std::size_t>(dj1) * dj1 +
            static_cast<std::size_t>(dj2) * dj2 +
            2 * static_cast<std::size_t>(max_dim) * max_dim;
        scratch += amp_size + transient;
        if (ni == 0) {
            labels = {node.mother, node.daug1, node.daug2};
            shapes = {static_cast<std::size_t>(dj),
                      static_cast<std::size_t>(dj1),
                      static_cast<std::size_t>(dj2)};
            continue;
        }
        std::size_t contract_index = labels.size();
        for (std::size_t j = 0; j < labels.size(); ++j) {
            if (labels[j] == node.mother) {
                contract_index = j;
                break;
            }
        }
        if (contract_index == labels.size())
            throw std::runtime_error(
                "buildFitExecutionPlan: chain '" + chain.chain_name +
                "' node " + std::to_string(ni) + " mother '" + node.mother +
                "' not found in previous node labels (cannot size SL scratch)");
        std::size_t out = 1;
        for (std::size_t j = 0; j < shapes.size(); ++j)
            if (j != contract_index) out *= shapes[j];
        out *= static_cast<std::size_t>(dj1) * dj2;
        scratch += out;
        labels.erase(labels.begin() + static_cast<std::ptrdiff_t>(contract_index));
        shapes.erase(shapes.begin() + static_cast<std::ptrdiff_t>(contract_index));
        labels.push_back(node.daug1);
        shapes.push_back(static_cast<std::size_t>(dj1));
        labels.push_back(node.daug2);
        shapes.push_back(static_cast<std::size_t>(dj2));
    }
    return scratch;
}

FitStaticModel analyze_static_model(const AmpProgram& program, std::size_t dF_elem)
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
        cb.scratch_per_sl = compute_scratch_per_sl(chain);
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

    // ---- block 级 free/local/conjugate 映射（与 AmpCalc::addBlock + applyVarEqual
    //      + reComputeAmps 逐项一致；见 Runtime.cu derivative_blocks 的同构实现）----
    std::vector<int> own_slots(static_cast<std::size_t>(n_blocks), 0);
    std::vector<int> ghosts(static_cast<std::size_t>(n_blocks), 0);
    for (const ThetaSlot& s : plan.theta.slots) {
        if (s.block_index < 0 || s.block_index >= n_blocks)
            throw std::runtime_error(
                "buildFitExecutionPlan: ParameterPlan theta slot references invalid block " +
                std::to_string(s.block_index));
        own_slots[static_cast<std::size_t>(s.block_index)]++;
    }
    for (const ThetaGhost& g : plan.theta.var_equal_ghosts) {
        if (g.member_block < 0 || g.member_block >= n_blocks)
            throw std::runtime_error(
                "buildFitExecutionPlan: var_equal ghost references invalid block " +
                std::to_string(g.member_block));
        ghosts[static_cast<std::size_t>(g.member_block)]++;
    }
    std::vector<int> conj_owner(static_cast<std::size_t>(n_blocks), -1);
    std::vector<const ThetaConjugateBroadcast*> ordered_conj;
    ordered_conj.reserve(plan.theta.conjugate_broadcasts.size());
    for (const auto& c : plan.theta.conjugate_broadcasts) ordered_conj.push_back(&c);
    std::sort(ordered_conj.begin(), ordered_conj.end(),
              [](const ThetaConjugateBroadcast* a,
                 const ThetaConjugateBroadcast* b) {
                  if (a->member_block != b->member_block)
                      return a->member_block < b->member_block;
                  return a->member_resonance < b->member_resonance;
              });
    for (const ThetaConjugateBroadcast* c : ordered_conj) {
        if (c->member_block < 0 || c->member_block >= n_blocks ||
            c->owner_block < 0 || c->owner_block >= n_blocks)
            throw std::runtime_error(
                "buildFitExecutionPlan: conjugate broadcast references invalid block");
        conj_owner[static_cast<std::size_t>(c->member_block)] = c->owner_block;
    }

    // ---- early SL keep（等价 FitAllocationAdapter::planCasKeep 的保守 superset）----
    std::vector<bool> block_keep(static_cast<std::size_t>(n_blocks), false);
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
    const bool early = program.earlyStaticSLReleaseEnabled() &&
                       !env_present("CTPWA_KEEP_SLAMP");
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
    const bool no_prop6 = env_present("CTPWA_NO_PROP6");
    const bool no_kin = env_present("CTPWA_NO_KIN");
    const bool no_static = env_present("CTPWA_NO_STATIC");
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
        b.n_local = own_slots[static_cast<std::size_t>(bi)] +
                    ghosts[static_cast<std::size_t>(bi)];
        const int ow = conj_owner[static_cast<std::size_t>(bi)];
        if (ow >= 0) {
            b.n_free = own_slots[static_cast<std::size_t>(ow)] +
                       ghosts[static_cast<std::size_t>(ow)];
        } else {
            b.n_free = b.n_local;
        }
        if (b.n_free < 0 || b.n_sl < 0)
            throw std::runtime_error(
                "buildFitExecutionPlan: block " + std::to_string(bi) +
                " has negative n_free/n_sl");
        if (b.n_free > 0) out.n_blocks_with_free++;

        // metadata：d_resonances + d_all_params + d_all_channels（channels+aux+aux2）
        std::size_t params_doubles = 0;
        std::size_t channel_doubles = 0;
        std::size_t aux_doubles = 0;
        for (const Resonance& r : blk.resonances) {
            params_doubles += r.getOrderedParams().size();
            channel_doubles += 2 * r.getChannels().size();
            aux_doubles += r.getAuxData().size() + model_aux_upper_doubles(r);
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
//   metadata_always（所有块）+ θ>0 时的 maps/ad_desc/off caches/params+grad +
//   nEv * Σ_{n_free>0}(dF + d_T + prop6 + kin + static)
std::size_t ampcalc_cache_for_gpu(const FitStaticModel& model, int n_ev,
                                  int n_theta, std::size_t ev_off_size,
                                  std::size_t amp_off_size)
{
    std::size_t total = 0;
    for (const BlockBudgetInfo& b : model.blocks) total += b.meta_always;
    const int n_custom = model.n_blocks_with_free;
    if (n_theta > 0) {
        for (const BlockBudgetInfo& b : model.blocks) total += b.meta_maps;
        if (n_custom > 0)
            total += static_cast<std::size_t>(n_custom) * kAdBlockDescBytes;
        // d_ev_off_cache_ + d_amp_off_cache_（max(1,size)*4 each）
        total += (std::max<std::size_t>(1, ev_off_size) +
                  std::max<std::size_t>(1, amp_off_size)) * sizeof(int);
        // d_params_per_gpu_ + d_grad_per_gpu_（每卡 n_theta doubles）
        total += 2 * static_cast<std::size_t>(n_theta) * kDoubleBytes;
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

// computeSLAmps 瞬时 scratch 峰值上界（每卡；max over chains）。
std::size_t sl_scratch_peak_for_gpu(const FitStaticModel& model, int n_ev)
{
    if (n_ev <= 0) return 0;
    int batch_size = 1000000;
    std::size_t cap = kSlBatchCapBytes;
    if (const char* e = std::getenv("CTPWA_SL_BATCH_MB")) {
        const int mb = std::atoi(e);
        if (mb > 0) cap = static_cast<std::size_t>(mb) << 20;
    }
    std::size_t peak = 0;
    for (const ChainBudgetInfo& c : model.chains) {
        int bs = batch_size;
        if (c.scratch_per_sl > 0) {
            const std::size_t per_batch =
                static_cast<std::size_t>(bs) * c.scratch_per_sl * kSlElemBytes;
            if (per_batch > cap) {
                const std::size_t denom = c.scratch_per_sl * kSlElemBytes;
                bs = static_cast<int>(std::max<std::size_t>(1, cap / denom));
            }
        }
        const int nb = std::min(n_ev, bs);
        const std::size_t bytes =
            static_cast<std::size_t>(nb) * c.scratch_per_sl * kSlElemBytes +
            3 * static_cast<std::size_t>(c.n_nodes) * sizeof(int);
        peak = std::max(peak, bytes);
    }
    return peak;
}

// NLL 持久+scratch workspace 上界（每卡；含 primary 专属缓冲）。
std::size_t nll_workspace_for_gpu(int n_phsp, int n_data, int n_bkg, int n_amp,
                                  int n_polar, int n_theta, bool float_amps,
                                  bool streaming, bool is_primary)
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
std::size_t scan_workspace_for_gpu(int batch_scan_events, int n_polar, int n_amp,
                                   bool float_amps)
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
    return total;
}

}  // namespace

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
    if (jit_enabled_by_env())
        throw std::runtime_error(
            "buildFitExecutionPlan: CTPWA_JIT=1 enables JIT materialization buffers "
            "that are not yet accounted in FitExecutionPlan; unset CTPWA_JIT (or "
            "set CTPWA_NO_JIT=1) to use the plan budget");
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
    const FitStaticModel model = analyze_static_model(program, df_elem_bytes(resolved));

    // 分块策略
    const int n_partials = profile.n_sl_groups > 0
                               ? profile.n_sl_groups
                               : std::max(1, profile.n_waves);
    const int write_result_batch_events =
        compute_write_result_batch_events(n_polar, n_amp, n_partials);
    const int phsp_gram_batch_events =
        compute_phsp_gram_batch_events(n_polar, n_amp);
    const int phsp_stream_batch_events =
        compute_phsp_stream_batch_events(n_polar, n_amp);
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
    const int default_batch_scan_events =
        std::min(100000, std::max(1, max_known_sample_events));
    const int batch_scan_events =
        env_positive_int("CTPWA_TRUTH_BATCH", default_batch_scan_events);

    FitExecutionPlan fit;
    fit.spec = spec;
    fit.resolved = resolved;
    fit.event_layout = layout;
    fit.n_gpus = resolved.n_gpus;
    fit.n_amplitudes = n_amp;
    fit.n_polar = n_polar;
    fit.n_theta = n_theta;
    fit.n_particles = model.n_particles;
    fit.n_sl_peak = static_cast<int>(model.sl_peak_rows);
    fit.phsp_freed = streaming;
    fit.early_sl_release =
        program.earlyStaticSLReleaseEnabled() && !env_present("CTPWA_KEEP_SLAMP");
    fit.primary_device = spec.device;
    fit.gram_device = spec.device;
    fit.batch_scan_events = batch_scan_events;
    fit.phsp_gram_batch_events = phsp_gram_batch_events;
    fit.phsp_stream_batch_events = phsp_stream_batch_events;
    fit.write_result_batch_events = write_result_batch_events;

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
            sl_scratch_peak_for_gpu(model, n_resident);
        // AmpCalc 持久缓存
        gpu.runtime_cache_bytes =
            ampcalc_cache_for_gpu(model, n_resident, n_theta, ev_off_size,
                                  amp_off_size);
        // NLL / Hessian / Output
        gpu.nll_workspace_bytes =
            nll_workspace_for_gpu(n_phsp, n_data, n_bkg, n_amp, n_polar, n_theta,
                                  resolved.float_amps, streaming,
                                  g == fit.primary_device);
        gpu.hessian_workspace_bytes =
            (g == fit.primary_device)
                ? hessian_workspace_bytes(n_amp, n_theta)
                : 0u;
        gpu.output_workspace_bytes =
            output_workspace_for_gpu(
                n_phsp,
                // writeResult 非流式用 write_result_batch_events；流式分支/
                // writeInterfResult 用 phsp_stream_batch_events；取大者作上界
                // （两者公式相近，且 planning 阶段无法区分调用路径）。
                std::max(write_result_batch_events, phsp_stream_batch_events),
                n_polar, n_amp, n_partials, resolved.float_amps);
        // 内部 batch scan / 流式写出 chunk（A / workspace / 懒建 runtime context）
        const int stream_events_gpu =
            (n_phsp > 0 && phsp_stream_batch_events > 0)
                ? std::min(phsp_stream_batch_events, n_phsp)
                : 0;
        const int batch_a_events_gpu =
            std::max(batch_scan_events_per_gpu, stream_events_gpu);
        gpu.batch_a_bytes =
            static_cast<std::size_t>(batch_a_events_gpu) *
            static_cast<std::size_t>(n_polar) *
            static_cast<std::size_t>(n_amp) * elem;
        gpu.scan_workspace_bytes =
            scan_workspace_for_gpu(batch_scan_events, n_polar, n_amp,
                                   resolved.float_amps);
        if (batch_a_events_gpu > 0) {
            const std::size_t scan_cache =
                ampcalc_cache_for_gpu(model, batch_a_events_gpu, n_theta,
                                      ev_off_size, amp_off_size) +
                static_cast<std::size_t>(batch_a_events_gpu) *
                    static_cast<std::size_t>(n_polar) * model.full_sl_rows *
                    kSlElemBytes +
                cas_aux_for_gpu(model, batch_a_events_gpu, n_polar_total,
                                pol_map_size);
            gpu.scan_runtime_cache_bytes = scan_cache;
        }
        // Gram（仅 gram_device）
        gpu.gram_bytes = (g == fit.gram_device) ? gram_bytes : 0u;
        gpu.gram_double_bytes =
            (g == fit.gram_device && streaming) ? gram_bytes : 0u;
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
        add_region("output_workspace", gpu.output_workspace_bytes, false);
        add_region("batch_a", gpu.batch_a_bytes, false);
        add_region("scan_workspace", gpu.scan_workspace_bytes, false);
        add_region("scan_runtime_cache", gpu.scan_runtime_cache_bytes, false);
        add_region("gram", gpu.gram_bytes, false);
        add_region("gram_double", gpu.gram_double_bytes, false);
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
            find_region("output_workspace") != gpu.output_workspace_bytes ||
            find_region("batch_a") != gpu.batch_a_bytes ||
            find_region("scan_workspace") != gpu.scan_workspace_bytes ||
            find_region("scan_runtime_cache") != gpu.scan_runtime_cache_bytes ||
            find_region("gram") != gpu.gram_bytes ||
            find_region("gram_double") != gpu.gram_double_bytes ||
            find_region("input_weights") != gpu.input_weights_bytes ||
            find_region("theta") != gpu.theta_bytes)
            fail(ctx + "region bytes disagree with GpuMemoryPlan fields");
    }
    if (per_gpu.empty()) fail("per_gpu empty");
}

}  // namespace ctpwa
