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
//     BatchExecutionPlan（不在此另算一套布局公式）；
//   * 每次 evaluateAmplitudes 都按当前 MomentaBatch 重新物化 SL 振幅与 A 表（不依赖
//     analysis、数据文件或常驻状态）；theta 通过 AmpCalc::reComputeAmps 应用；
//   * intensity 在 host 按 CouplingMap 重建扩展耦合向量 v_ext（复基/乘法链公式，与
//     multiplicativeCouplingKernel 等价），拷贝到设备后 computeTotalIntensity；
//   * 不可重入 / 非线程安全：同一 runtime 不可并发调用；不同 runtime 互不共享可变状态。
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

// 设备 workspace 内部布局的统一对齐粒度（与 BatchExecutionPlan 的 workspace 预算一致）。
constexpr std::size_t kWorkspaceAlign = 256;

inline std::size_t align_up(std::size_t n, std::size_t align = kWorkspaceAlign)
{
    if (n == 0) return 0;
    return ((n + align - 1) / align) * align;
}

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

// 每卡 workspace 内部布局：theta | v_ext | float2→double 上转临时。
// 前三区与 BatchExecutionPlan::workspace_bytes_per_gpu 的预算（再后接 intensity/
// offsets 区）完全同序、同对齐；runtime 只使用前三区，尾部多出的预算忽略。
struct WorkspaceLayout {
    std::size_t theta_off = 0;
    std::size_t v_ext_off = 0;
    std::size_t upcast_off = 0;
    std::size_t total = 0;
};

WorkspaceLayout make_workspace_layout(int n_theta, int n_amps, int n_polar, int n_gpu_events,
                                      bool need_upcast)
{
    WorkspaceLayout l;
    std::size_t off = 0;
    l.theta_off = off;
    off += align_up(static_cast<std::size_t>(n_theta) * sizeof(double));
    l.v_ext_off = off;
    off += align_up(static_cast<std::size_t>(n_amps) * sizeof(ctComplex));
    l.upcast_off = off;
    if (need_upcast) {
        off += align_up(static_cast<std::size_t>(n_gpu_events) *
                        static_cast<std::size_t>(n_polar) *
                        static_cast<std::size_t>(n_amps) * sizeof(ctComplex));
    }
    l.total = off;
    return l;
}

}  // namespace

namespace ctpwa {

// ============================================================================
// AmplitudeRuntime::Impl
// ============================================================================

struct AmplitudeRuntime::Impl {
    using Vp4Table = std::map<std::string, std::vector<LorentzVector>>;

    Impl(std::shared_ptr<const AmpProgram> program_in, const RuntimeSpec& spec_in);
    ~Impl();

    Impl(const Impl&) = delete;
    Impl& operator=(const Impl&) = delete;
    Impl(Impl&&) = delete;
    Impl& operator=(Impl&&) = delete;

    // ---- 不可变模型/执行档位 ----
    std::shared_ptr<const AmpProgram> program;
    RuntimeSpec spec;
    ResolvedRuntimeSpec resolved;

    // 本 runtime 独占的模型运行期对象（不可与其它 runtime 共享）。
    AmpCalc amp_calc;
    std::vector<std::shared_ptr<AmpCasDecay>> cas_per_chain;  // 与 program->chains() 对齐

    // 每卡 batch workspace 布局；其布局参数在构造期固定（n_theta/n_amps/n_polar
    // 来自 program），仅 total 随每卡事件数（上转区长度）变化，在每次 plan 校验时刷新。
    bool need_upcast = false;
    std::vector<WorkspaceLayout> ws_layouts;

    // ---- 本 runtime 拥有的设备缓冲（按 plan 的字节数分配/复用）----
    std::vector<DevBuffer<ctComplex>> amp_tables;        // A 表（float2 档位按字节解释）
    std::vector<DevBuffer<unsigned char>> workspaces;    // theta/v_ext/upcast 临时
    std::vector<DevBuffer<double>> intensity_outs;       // 每卡强度输出 double[n_g]

    // 本次 batch 状态（只在本 runtime 内可见；不暴露给任何公共接口）。
    std::vector<ctComplex*> amp_ptrs;  // 每卡 A 表视图（供 getAmps/reComputeAmps）
    BatchExecutionPlan base_plan;      // 构造期生成的零事件计划（lastPlan 的初始值）
    BatchExecutionPlan last_plan;      // 最近一次成功 batch 的执行计划
    bool batch_ready = false;

    // ---- 对外方法 ----
    void evaluate(const MomentaBatch& momenta, const std::vector<double>& params);
    std::vector<double> intensity(const MomentaBatch& momenta,
                                  const std::vector<double>& params);
    std::vector<AmplitudeDerivativeBlock> derivative_blocks() const;

    // ---- 内部辅助 ----
    void validate_inputs(const MomentaBatch& momenta,
                         const std::vector<double>& params) const;
    void validate_plan(const BatchExecutionPlan& plan, std::vector<WorkspaceLayout>* layouts) const;
    void allocate_buffers(const BatchExecutionPlan& plan,
                          const std::vector<WorkspaceLayout>& layouts);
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
    if (program->finalStateOrder().empty())
        throw std::runtime_error("AmplitudeRuntime: AmpProgram has empty finalStateOrder");
    if (program->nAmplitudes() <= 0)
        throw std::runtime_error("AmplitudeRuntime: AmpProgram has no amplitudes");
    if (program->nPolarizations() <= 0)
        throw std::runtime_error("AmplitudeRuntime: AmpProgram has non-positive nPolarizations");
    if (program->nPolarizationsTotal() < program->nPolarizations())
        throw std::runtime_error(
            "AmplitudeRuntime: AmpProgram nPolarizationsTotal < nPolarizations");
    if (!program->polarizationMap().empty() &&
        static_cast<int>(program->polarizationMap().size()) != program->nPolarizations())
        throw std::runtime_error(
            "AmplitudeRuntime: AmpProgram polarizationMap size != nPolarizations");

    // 1) 解析运行期档位（不可执行组合 → std::runtime_error，不静默 fallback）。
    resolved = resolveRuntimeSpec(spec);
    // Phase 2A 仅支持单设备 batch 模式；resolve 已校验，这里再兜一层防御
    // （后续 Phase 2C 扩展多卡时移除）。
    if (!spec.batch_mode || resolved.n_gpus != 1 || resolved.device != 0)
        throw std::runtime_error(
            "AmplitudeRuntime: Phase 2A requires batch_mode=true, n_gpus=1, device=0");
    if (!resolved.is_cuda && ctIsFloatComplex)
        throw std::runtime_error(
            "AmplitudeRuntime: CPU runtime requires double complex build");
    amp_calc.setFloatOutput(resolved.float_amps);
    amp_calc.setDFloat(resolved.d_f_float);

    // 2) 逐 chain program 重建 AmpCasDecay（在无 momenta 时预先建立权威索引空间，
    //    使 addBlock 的 getParticleIndex/getDaughterMassDep 立即可用）。
    const auto& chains = program->chains();
    const auto& blocks = program->blocks();
    const auto& final_order = program->finalStateOrder();
    cas_per_chain.reserve(chains.size());
    for (std::size_t ci = 0; ci < chains.size(); ++ci) {
        const AmpProgramChain& chain = chains[ci];
        if (chain.nodes.empty())
            throw std::runtime_error("AmplitudeRuntime: chain program " + std::to_string(ci) +
                                     " has no decay nodes");
        auto cas = std::make_shared<AmpCasDecay>(program->particles());
        // 顺序要求（见 AmpCasDecay::prepareModelIndices 注释）：
        //   setNGpuTables → setChainName/setNPolarizations*/setPolarizationMap/
        //   setIdenticalGroups → addDecay… → prepareModelIndices(finalStateOrder)
        cas->setNGpuTables(resolved.n_gpus);
        cas->setChainName(chain.chain_name);
        cas->setNPolarizations(program->nPolarizations());
        cas->setNPolarizationsTotal(program->nPolarizationsTotal());
        cas->setPolarizationMap(program->polarizationMap());
        cas->setIdenticalGroups(chain.identical_groups);
        for (const DecayNodeHost& node : chain.nodes)
            cas->addDecay(node.amp, node.mother, node.daug1, node.daug2);
        cas->prepareModelIndices(final_order);
        cas_per_chain.push_back(std::move(cas));
    }

    // 3) 按 program.blocks() 顺序注册 block（block 下标必须与 AmpProgram/ParameterPlan
    //    一致；addBlock 之后 AmpCalc::blocks_ 顺序即 program.blocks() 顺序）。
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

    // 4) var_equal 必须在全部 addBlock 之后应用（与旧 analysis 路径同序）。
    amp_calc.applyVarEqual(program->varEqualGroups());

    // 5) 构造后校验：实际 AmpCalc slots 与 ParameterPlan theta 槽逐项一致。
    const ParameterPlan& plan = program->parameterPlan();
    {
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

    // 6) 校验 program/plan 的结构一致性（block/site/SL 列数/耦合映射）。
    //    - block site 连续且 Σ n_slcombs == nAmplitudes（与旧 calculateAmplitudes 的
    //      gls_index 递增语义一致；getAmps/reComputeAmps 依赖它写正确的列）；
    //    - CouplingMap 的 amp_chain/amp_step_params 下标合法，host 重建 v_ext 不会越界。
    {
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
        if (blocks.empty() || expected_site != program->nAmplitudes())
            throw std::runtime_error(
                "AmplitudeRuntime: block SL columns (" + std::to_string(expected_site) +
                ") != program nAmplitudes (" + std::to_string(program->nAmplitudes()) + ")");

        const CouplingMap& cmap = plan.coupling;
        const CouplingMatrixResult& cm = cmap.matrix;
        if (cm.n_amps != program->nAmplitudes())
            throw std::runtime_error(
                "AmplitudeRuntime: coupling map n_amps (" + std::to_string(cm.n_amps) +
                ") != program nAmplitudes (" + std::to_string(program->nAmplitudes()) + ")");
        if (cm.n_free != program->nVector())
            throw std::runtime_error(
                "AmplitudeRuntime: coupling map n_free (" + std::to_string(cm.n_free) +
                ") != program nVector (" + std::to_string(program->nVector()) + ")");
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
                    std::to_string(ci) + " out of range [0," + std::to_string(cm.n_chain_free) +
                    ")");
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

    need_upcast = resolved.float_amps && !ctIsFloatComplex;

    // 7) 初始 lastPlan = 零事件计划（带 spec/resolved；未调用 evaluate 前也可读）。
    base_plan = buildBatchExecutionPlan(spec, program->profile(), program->nPolarizations(), 0);
    std::vector<WorkspaceLayout> tmp_layouts;
    validate_plan(base_plan, &tmp_layouts);
    last_plan = base_plan;
}

AmplitudeRuntime::Impl::~Impl()
{
    release_device_state();
}

void AmplitudeRuntime::Impl::release_device_state() noexcept
{
    // 先探测 CUDA/CPU 上下文是否仍可用：进程退出 GC 阶段 CUDA 上下文可能已销毁，
    // 此时裸 free 会段错误（见 AmpCasDecay::~AmpCasDecay 注释）。正常析构（测试/对象
    // 销毁）走 release 路径释放全部设备缓冲，避免多 runtime 反复创建造成泄漏。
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
        // 释放 addBlock 持久缓冲（d_resonances/d_all_params/…、JIT、d_dF 等）与
        // cas_list_ 引用；本对象的 cas_per_chain 仍持 cas，随后成员析构释放 SL 表。
        amp_calc.release();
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

void AmplitudeRuntime::Impl::validate_plan(const BatchExecutionPlan& plan,
                                           std::vector<WorkspaceLayout>* layouts) const
{
    const int n_events = plan.n_events;
    const int n_gpus = resolved.n_gpus;
    const int n_amps = program->nAmplitudes();
    const int n_polar = program->nPolarizations();
    const int n_theta = program->nTheta();
    const int expected_elem = resolved.float_amps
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
            resolved.precision + "'");
    if (plan.resolved.is_cuda != resolved.is_cuda ||
        plan.resolved.device != resolved.device || plan.resolved.n_gpus != resolved.n_gpus ||
        plan.resolved.float_amps != resolved.float_amps ||
        plan.resolved.d_f_float != resolved.d_f_float ||
        plan.resolved.precision != resolved.precision)
        throw std::runtime_error(
            "AmplitudeRuntime: plan resolved spec mismatch with runtime resolved spec");

    const std::size_t ng = static_cast<std::size_t>(n_gpus);
    if (plan.events_per_gpu.size() != ng || plan.events_offsets.size() != ng ||
        plan.amp_offsets.size() != ng || plan.amp_bytes_per_gpu.size() != ng ||
        plan.intensity_bytes_per_gpu.size() != ng || plan.workspace_bytes_per_gpu.size() != ng)
        throw std::runtime_error(
            "AmplitudeRuntime: plan per-GPU vector sizes do not match n_gpus=" +
            std::to_string(n_gpus));

    if (layouts) layouts->assign(ng, WorkspaceLayout{});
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

        WorkspaceLayout lay =
            make_workspace_layout(n_theta, n_amps, n_polar, n_g, need_upcast);
        if (n_g > 0 && plan.workspace_bytes_per_gpu[gi] < lay.total)
            throw std::runtime_error(
                "AmplitudeRuntime: plan workspace_bytes_per_gpu[" + std::to_string(g) +
                "]=" + std::to_string(plan.workspace_bytes_per_gpu[gi]) +
                " < required " + std::to_string(lay.total) +
                " (theta+v_ext+upcast); check BatchExecutionPlan workspace formula");
        if (layouts) (*layouts)[gi] = lay;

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

void AmplitudeRuntime::Impl::allocate_buffers(const BatchExecutionPlan& plan,
                                              const std::vector<WorkspaceLayout>& layouts)
{
    const std::size_t ng = static_cast<std::size_t>(plan.n_gpus);
    if (amp_tables.size() != ng) amp_tables.resize(ng);
    if (workspaces.size() != ng) workspaces.resize(ng);
    if (intensity_outs.size() != ng) intensity_outs.resize(ng);
    ws_layouts = layouts;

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

        const std::size_t ws_bytes =
            std::max(plan.workspace_bytes_per_gpu[gi], layouts[gi].total);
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
}

std::vector<AmplitudeRuntime::Impl::Vp4Table>
AmplitudeRuntime::Impl::build_vp4(const MomentaBatch& momenta,
                                  const std::vector<int>& events_per_gpu) const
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

void AmplitudeRuntime::Impl::evaluate(const MomentaBatch& momenta,
                                      const std::vector<double>& params)
{
    // 输入校验在改任何状态之前完成：非法输入不破坏已有 batch 状态。
    validate_inputs(momenta, params);
    const int n_events = momenta.n_events;
    if (spec.batch_size > 0 && static_cast<int64_t>(n_events) > spec.batch_size)
        throw std::runtime_error(
            "AmplitudeRuntime: batch has " + std::to_string(n_events) +
            " events, exceeding RuntimeSpec.batch_size=" +
            std::to_string(spec.batch_size) +
            " (Phase 2A does not split batches internally)");

    BatchExecutionPlan plan = buildBatchExecutionPlan(
        spec, program->profile(), program->nPolarizations(), n_events);
    std::vector<WorkspaceLayout> layouts;
    validate_plan(plan, &layouts);

    if (n_events == 0) {
        // 空 batch：不启动任何 kernel（0 事件下 computeSLAmps/getAmps 的边界不可靠）；
        // 仅提交零事件计划，intensity 返回空 vector。
        last_plan = std::move(plan);
        amp_ptrs.clear();
        batch_ready = false;
        return;
    }

    try {
        // 本次 batch 的 momenta / 事件数与上一轮无关：先清掉 AmpCalc 中按“首批 batch”
        // 懒分配的批次相关表（d_dF / d_prop6 / d_kin / d_static 及 ready 标志），
        // 保留 block/slot/模板/cas/JIT 计划；否则第二次 evaluate 的 reComputeAmps
        // 会复用陈旧运动学表或按旧 nEv 分配的缓冲（越界/数值错误）。
        amp_calc.invalidateBatchCaches();
        allocate_buffers(plan, layouts);

        amp_ptrs.assign(static_cast<std::size_t>(plan.n_gpus), nullptr);
        for (int g = 0; g < plan.n_gpus; ++g)
            amp_ptrs[static_cast<std::size_t>(g)] =
                amp_tables[static_cast<std::size_t>(g)].data();

        // 1) 组装 per-GPU 四动量表（键集合 = finalStateOrder；列序即 MomentaBatch 列序）。
        const std::vector<Vp4Table> vp4 = build_vp4(momenta, plan.events_per_gpu);

        // 2) 逐 chain program 物化 SL 振幅（computeSLAmps 会按本次事件数重建表；
        //    同一 cas 可被多次 evaluate 复用）。
        for (auto& cas : cas_per_chain)
            cas->computeSLAmps(vp4);

        // 3) 逐 block 计算振幅（按 program.blocks() 顺序；site 写全局振幅列）。
        const auto& blocks = program->blocks();
        for (std::size_t bi = 0; bi < blocks.size(); ++bi) {
            const AmpProgramBlock& blk = blocks[bi];
            auto& cas = cas_per_chain[static_cast<std::size_t>(blk.chain_program_index)];
            cas->getAmps(amp_ptrs, blk.resonances, blk.site, plan.n_amplitudes,
                         plan.events_offsets, plan.amp_offsets, resolved.float_amps);
        }

        // 4) 若有自由 theta：拷贝到主设备 workspace，由 AmpCalc::reComputeAmps 重算
        //    A（同时按需生成 ∂A/∂θ 表；与旧 getIntensity/NLL 路径同一入口与顺序）。
        if (plan.n_theta > 0) {
            const int primary = resolved.device;
            const int g = primary;  // Phase 2A: n_gpus==1, device==0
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
            amp_calc.reComputeAmps(amp_ptrs, d_theta, plan.n_amplitudes,
                                   plan.events_offsets, plan.amp_offsets,
                                   static_cast<std::size_t>(plan.n_polar), primary);
        }

        ctpwa::ensure_device(resolved.device);
        last_plan = std::move(plan);
        batch_ready = true;
    } catch (...) {
        // 任一步失败：不保留半新半旧的 A/workspace/lastPlan，重置后重抛。
        reset_batch_state();
        throw;
    }
}

std::vector<double> AmplitudeRuntime::Impl::intensity(const MomentaBatch& momenta,
                                                      const std::vector<double>& params)
{
    evaluate(momenta, params);
    if (momenta.n_events == 0) return {};
    if (!batch_ready)
        throw std::runtime_error("AmplitudeRuntime: internal error: batch not ready after evaluate");

    try {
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
            const WorkspaceLayout& lay = ws_layouts[gi];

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
        ctpwa::ensure_device(resolved.device);
        return out;
    } catch (...) {
        reset_batch_state();
        throw;
    }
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

AmplitudeRuntime::~AmplitudeRuntime() = default;

std::vector<double> AmplitudeRuntime::intensity(const MomentaBatch& momenta,
                                                const std::vector<double>& params)
{
    return impl_->intensity(momenta, params);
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

const RuntimeSpec& AmplitudeRuntime::spec() const { return impl_->spec; }
const ResolvedRuntimeSpec& AmplitudeRuntime::resolvedSpec() const { return impl_->resolved; }
const BatchExecutionPlan& AmplitudeRuntime::lastPlan() const { return impl_->last_plan; }
const AmpProgram& AmplitudeRuntime::program() const { return *impl_->program; }
int AmplitudeRuntime::nVector() const { return impl_->program->nVector(); }
int AmplitudeRuntime::nTheta() const { return impl_->program->nTheta(); }
AmpCalc& AmplitudeRuntime::ampCalc() { return impl_->amp_calc; }
const AmpCalc& AmplitudeRuntime::ampCalc() const { return impl_->amp_calc; }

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
    // 每次调用新建独立 runtime/workspace（不缓存、不共享可变状态）。
    return std::unique_ptr<AmplitudeRuntime>(
        new AmplitudeRuntime(program_, spec));
}

AmpEvaluator RuntimeBuilder::makeEvaluator(const RuntimeSpec& spec) const
{
    // AmpEvaluator 独占 makeRuntime 新建的 runtime（PImpl unique_ptr），无共享。
    return AmpEvaluator(makeRuntime(spec));
}

const AmpProgram& RuntimeBuilder::program() const
{
    if (!program_)
        throw std::runtime_error("RuntimeBuilder: no AmpProgram");
    return *program_;
}

}  // namespace ctpwa
