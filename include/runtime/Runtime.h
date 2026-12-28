// include/runtime/Runtime.h — 振幅运行时、RuntimeBuilder 与 owning AmpEvaluator
//
// 契约（M2 / Phase 2A；ARCHITECTURE_REFACTOR_PLAN.md §1.3/§3.3.4/§5 Phase 2A）：
//   * RuntimeBuilder 持有一份不可变 AmpProgram；makeRuntime/makeEvaluator 每次创建
//     新的独立 runtime/workspace，不设进程级单例、不共享可变 runtime；
//   * AmplitudeRuntime 拥有本消费者的设备缓冲、batch offsets、振幅输出与求导 workspace；
//     不可拷贝、不与其他消费者共享；workspace 布局/字节全部来自 BatchExecutionPlan
//     （workspace_layouts_per_gpu），不在 runtime 另算一套布局公式；
//   * AmpEvaluator 是内部稳定 move-only owning facade（PImpl，unique_ptr 独占一个
//     AmplitudeRuntime）；内部稳定窄接口是 AmpEvaluator::intensity；workspace 不暴露；
//   * AmplitudeRuntime 是**内部/不稳定测试 API（非稳定公共接口）**（保留供 M2 2C
//     fit/ToyMC 内部接线与 G2A/M2 测试；接口可能随 M2 2C 及后续调整），另提供内部
//     拟合接口 evaluateAmplitudes/amplitudeDerivatives/ampCalc()（C++ 内部使用；
//     Phase 2B 接入 NLL/Hessian，不进入公共 Python 窄接口）；
//   * 运行时只依赖 DecayInfo + ParameterPlan，不依赖 analysis、数据文件或 phsp/bkg。
#pragma once

#include "AmpProgram.h"
#include "ExecutionPlan.h"

#include <Amplitude.cuh>   // LorentzVector
#include <ComplexType.h>   // ctComplex

#include <complex>
#include <cstddef>
#include <map>
#include <memory>
#include <string>
#include <vector>

class AmpCalc;    // 全局命名空间（include/amplitude/AmpGen.cuh）
class DecayInfo;  // 全局命名空间（include/config/Info.cuh）

namespace ctpwa {

// 内部拟合接口：∂A/∂θ 表的布局描述（Phase 2A 提供布局/触发；数值留在 runtime
// workspace，由 2B/2C fit 层消费）。不暴露给公共 Python 窄接口。
struct AmplitudeDerivativeBlock {
    int block_index = -1;   // AmpProgram::blocks() / AmpCalc block 下标
    int site = 0;           // 全局振幅起始列
    int n_sl = 0;           // 该 block 的 SL 组合数
    int n_free = 0;         // 该 block 的自由 theta 条目数
    std::vector<int> free_global_indices;  // 对应的全局 theta 槽下标
};

// Phase 2B 内部 Fit/Resident 物化输入（不进入 Python 公共 API）：
//   * momenta[g] = 该卡全部常驻事件（data/phsp/bkg 拼接）的 host 四动量表；
//   * events_offsets[g]/amp_offsets[g] 与 EventData resident 布局一致；
//   * A 缓存由调用方（AnalysisState）拥有，runtime 只写不持有。
struct ResidentMomentaBatch {
    std::vector<std::map<std::string, std::vector<LorentzVector>>> momenta;
    std::vector<std::vector<int>> events_offsets;
    std::vector<std::vector<int>> amp_offsets;
};

// 零拷贝视图：指向调用方已持有的 momenta/offsets（EventData 或批扫描局部变量）。
// 生命周期由调用方保证覆盖 runtime 调用；不拥有/不复制大数组。
struct ResidentMomentaBatchView {
    const std::vector<std::map<std::string, std::vector<LorentzVector>>>* momenta = nullptr;
    const std::vector<std::vector<int>>* events_offsets = nullptr;
    const std::vector<std::vector<int>>* amp_offsets = nullptr;
};

// 非 owning 设备视图（内部/不稳定）：调用方已上传到 device 0 的末态四动量。
// data 布局 [n_events, n_final, 4]（E,px,py,pz），列序 = AmpProgram::finalStateOrder()。
// 生命周期由调用方保证覆盖 runtime 调用；runtime 不释放/不复制。
// 仅支持单 GPU/device 0（ToyMC 与 GPU 批路径）。
struct DeviceMomentaBatchView {
    const double* data = nullptr;
    int n_events = 0;
    int n_final = 0;
    int device = 0;
};

// 非 owning 设备强度视图：由 runtime 拥有，指向 batch_ctx 的 intensity_outs。
// 有效窗口 = 本次求值结束后、下一次 evaluate/reset_batch_state/析构/扩容之前；
// 下一次求值会覆写同一缓冲（调用方必须同步消费，不能跨 batch 持有）。
struct DeviceIntensityView {
    const double* data = nullptr;
    int n_events = 0;
    int device = 0;
};

// 内部/不稳定测试 API（非稳定公共接口）：内部稳定窄接口是 AmpEvaluator::intensity。
// AmplitudeRuntime 保留用于 M2 2C 内部接线（fit/ToyMC）与 G2A/M2 测试；接口、字段
// 与行为可能随 M2 2C 及后续演进调整，外部代码不应依赖。
class AmplitudeRuntime {
public:
    ~AmplitudeRuntime();
    AmplitudeRuntime(const AmplitudeRuntime&) = delete;
    AmplitudeRuntime& operator=(const AmplitudeRuntime&) = delete;
    AmplitudeRuntime(AmplitudeRuntime&&) = delete;
    AmplitudeRuntime& operator=(AmplitudeRuntime&&) = delete;

    // 内部/不稳定测试 API（非稳定公共接口；内部稳定窄接口是 AmpEvaluator::intensity）：
    // 一批四动量 + 统一参数 [2*nVector + nTheta]（CPU float64）→ 逐事件强度
    // （CPU float64 [N]）。不写任何外部/全局状态。
    // Phase 2C v2.2：fit runtime 若 N > batch_api_max_events（计划冻结点），自动按该
    // cap 顺序分块求值并拼接结果（逐事件结果与分块调用一致）；非 fit runtime 不分块。
    std::vector<double> intensity(const MomentaBatch& momenta,
                                  const std::vector<double>& params);
    // 内部 forward-only：任意 θ 只重算 A 值（value kernel），不生成 dF 表/导数路径。
    // 语义与 intensity 相同；供 ToyMC 使用与独立 parity 测试。
    std::vector<double> intensityForwardOnly(const MomentaBatch& momenta,
                                             const std::vector<double>& params);
    // 设备强度输出（单 GPU；不 D2H）：host 输入或 device 末态输入。
    DeviceIntensityView intensityForwardOnlyDevice(const MomentaBatch& momenta,
                                                   const std::vector<double>& params);
    DeviceIntensityView intensityForwardOnlyDevice(const DeviceMomentaBatchView& momenta,
                                                   const std::vector<double>& params);
    // 内部诊断：最近 batch 的 AmpCalc dF 表峰值字节（逐 GPU）；forward-only 应为 0。
    std::vector<std::size_t> batchDfPeakBytesPerGpu() const;

    // 内部拟合接口（内部/不稳定测试 API；内部稳定窄接口是 AmpEvaluator::intensity）：
    // 计算并保留本 batch 的 A 表（写入本 runtime 自己的 workspace）。
    // Phase 2C v2.2：fit runtime 分块语义同 intensity（顺序执行各 chunk；lastPlan /
    // amp_ptrs 为最后一块；任一块异常则 reset 后重抛）；非 fit runtime 不分块。
    void evaluateAmplitudes(const MomentaBatch& momenta,
                            const std::vector<double>& params);
    // 内部/不稳定测试 API：触发 ∂A/∂θ 计算并返回各 block 的布局描述；数值留在
    // runtime 内部（内部稳定窄接口是 AmpEvaluator::intensity）。
    std::vector<AmplitudeDerivativeBlock> amplitudeDerivatives(
        const MomentaBatch& momenta, const std::vector<double>& params);

    // ---- Phase 2B 内部 Fit/Resident 接口（不进入 Python 公共 API）----
    // 用 runtime 自己的 Fit AmpCalc/AmpCasDecay 把常驻 A 物化到调用方缓冲
    // （d_all_amplitudes[g] 为 EventData resident 布局的 A 表指针；runtime 不拥有 A）。
    // 语义与旧 analysis::calculateAmplitudes 初始物化一致：getAmps 使用配置/计划初值，
    // 不调用 reComputeAmps（∂A/∂θ 表的就绪由后续 ensureAmplitudes 触发）。
    // 若 program.earlyStaticSLReleaseEnabled()，按每个 chain×JP 完成后释放静态 SL 表。
    void evaluateResidentAmplitudes(const ResidentMomentaBatch& batch,
                                    const std::vector<ctComplex*>& d_all_amplitudes);
    void evaluateResidentAmplitudes(const ResidentMomentaBatchView& batch,
                                    const std::vector<ctComplex*>& d_all_amplitudes);
    // 仅按当前 θ（主设备上的 device 指针 [n_theta]）重算常驻 A 与 runtime 内部
    // ∂A/∂θ 表；不重建 SL 表。用于 free-θ NLL 热路径的 ensureAmplitudes。
    // n_theta==0 时为 no-op；theta_dev 必须位于 runtime 的 primary/fit 设备。
    void recomputeResidentTheta(const double* theta_dev,
                                const std::vector<ctComplex*>& d_all_amplitudes,
                                const std::vector<std::vector<int>>& events_offsets,
                                const std::vector<std::vector<int>>& amp_offsets);
    // 任意 batch 的四动量 → A 表（写入调用方缓冲；不触碰 resident A/dF/state；
    // 用独立的 batch 上下文，供 BatchIntegrals/ResultBuilder/MatrixErrors 的显式批扫描）。
    // theta_dev 非空时用该设备 θ（主设备）重算 A；为空则用模板初值。
    // batch.momenta.size() 可 ≤ runtime 的 batch GPU 上限（fit runtime 按 n_gpus 建；
    // 普通 batch runtime 仅 1）。
    // Phase 2C 复审加固（v2.1）：**唯一** scan context（fit runtime: n_gpus=fit_n_gpus；
    // 普通 runtime: 1），所有 k≤cap 的调用复用它；首次调用后其内存峰值可由
    // fitScan*BytesPerGpu() 报告。
    void evaluateBatchAmplitudes(const ResidentMomentaBatch& batch,
                                 const double* theta_dev,
                                 const std::vector<ctComplex*>& out_amplitudes);
    void evaluateBatchAmplitudes(const ResidentMomentaBatchView& batch,
                                 const double* theta_dev,
                                 const std::vector<ctComplex*>& out_amplitudes);
    // 矩阵误差：θ 交叉导数矩阵（原始 dI，[n_theta][npartials²]）累加到 host out_dI。
    // 必须在最近一次 evaluateBatchAmplitudes 的 batch 状态仍有效时调用（同一批 A）。
    // A 表按 [event][polar][amp] 布局，weights 按样本事件 local 下标；仅 double .so
    // 的矩阵误差路径使用。buffer 生命周期由调用方保证。
    void accumulateBatchThetaDI(
        const std::vector<ctComplex*>& amps_per_gpu,
        const std::vector<int>& n_events_per_gpu,
        int active_gpus,
        const std::vector<double*>& weights_per_gpu,
        const std::vector<std::vector<int>>& events_offsets,
        const std::vector<std::vector<int>>& amp_offsets,
        const std::vector<int>& n_slvectors,
        const std::vector<std::complex<double>>& v_host,
        std::vector<double>& out_dI);
    // 矩阵误差：fit/resident 上下文 phsp 段的 θ 交叉导数（不重扫样本，直接消费
    // ensureAmplitudes/recomputeResidentTheta 已生成的 A 与 d_dF 表）。
    void accumulateResidentPhspThetaDI(
        const std::vector<ctComplex*>& amps_per_gpu,
        const std::vector<double*>& phsp_weights_per_gpu,
        const std::vector<std::vector<int>>& events_offsets,
        const std::vector<std::vector<int>>& amp_offsets,
        const std::vector<int>& n_slvectors,
        const std::vector<std::complex<double>>& v_host,
        std::vector<double>& out_dI);

    bool fitMode() const;
    int fitNGpus() const;

    // ---- Phase 2C 内部/不稳定接口：FitExecutionPlan 与内存报告 ----
    // 由 RuntimeBuilder::makeFitRuntime(const FitExecutionPlan&) 构建的 fit runtime
    // 持有该计划并可通过 fitPlan() 读回（旧 makeFitRuntime(n_gpus, primary_dev,
    // precision) 路径 hasFitPlan()=false，fitPlan() 返回空计划）。普通 batch/
    // ToyMC runtime 的 hasFitPlan()=false，fit* 报告返回空 vector。
    bool hasFitPlan() const;
    const FitExecutionPlan& fitPlan() const;
    // 逐卡 Fit/Resident 实际/峰值报告（与 FitExecutionPlan::regions 对账用）：
    //   fitSlTablePeakBytesPerGpu()       resident 物化期间跟踪的 SL 主表同时峰值
    //   fitSlScratchPeakBytesPerGpu()     computeSLAmps 瞬时 scratch 峰值（max cas）
    //   fitCasAuxPeakBytesPerGpu()        cas 辅助表峰值之和（momenta 等）
    //   fitAmpCalcCacheBytesPerGpu()      AmpCalc 持久缓存峰值
    //   fitRuntimeCacheBytesPerGpu()      = fitAmpCalcCacheBytesPerGpu() +
    //                                       fitCasAuxPeakBytesPerGpu()
    // 非 fit runtime 返回空 vector；fit runtime 在构造后即可读（物化前为 0/当前值），
    // 随 resident 物化 / reComputeAmps / Hessian 调用更新峰值。
    std::vector<std::size_t> fitSlTablePeakBytesPerGpu() const;
    std::vector<std::size_t> fitSlScratchPeakBytesPerGpu() const;
    std::vector<std::size_t> fitCasAuxPeakBytesPerGpu() const;
    std::vector<std::size_t> fitAmpCalcCacheBytesPerGpu() const;
    std::vector<std::size_t> fitRuntimeCacheBytesPerGpu() const;
    // Phase 2C 复审加固（v2.1）：**唯一** batch-scan 上下文的内存报告。
    // 仅 fit runtime 创建过 scan context 后返回 size=n_gpus 向量；未调用过
    // evaluateBatchAmplitudes / 普通 batch runtime 返回空 vector（调用方按 0 处理）。
    //   fitScanSlTablePeakBytesPerGpu     scan 上下文全链 SL 主表峰值之和（逐卡）
    //   fitScanSlAuxPeakBytesPerGpu       scan 上下文 cas 辅助表峰值之和（逐卡）
    //   fitScanSlScratchPeakBytesPerGpu   scan 上下文 SL scratch 峰值（各链 max）
    //   fitScanAmpCalcCacheBytesPerGpu    scan 上下文 AmpCalc 持久缓存峰值（含
    //                                     primary 多卡 d_grad_per_gpu_ reduce scratch）
    //   fitScanReduceScratchBytesPerGpu   (primary && n_gpus>1) ? n_theta*8 : 0；
    //                                     它是 fitScanAmpCalcCacheBytes 的子集，不是加项
    //   fitScanRuntimeCacheBytesPerGpu    = ampcalc + sl_table_peak + sl_aux + sl_scratch
    //                                     （与 FitExecutionPlan scan_runtime_cache 同口径）
    std::vector<std::size_t> fitScanRuntimeCacheBytesPerGpu() const;
    std::vector<std::size_t> fitScanSlTablePeakBytesPerGpu() const;
    std::vector<std::size_t> fitScanSlAuxPeakBytesPerGpu() const;
    std::vector<std::size_t> fitScanSlScratchPeakBytesPerGpu() const;
    std::vector<std::size_t> fitScanAmpCalcCacheBytesPerGpu() const;
    std::vector<std::size_t> fitScanReduceScratchBytesPerGpu() const;
    // Phase 2C 复审加固（v2.2）：batch API 上下文内存报告（fit runtime 懒建；固定
    // 1 GPU/device 0）。非 fit runtime 返回空 vector；fit runtime 返回
    // size=fit_n_gpus 的零向量，仅当 batch_ctx 已创建时在 device 0 上累加：
    //   batch_ctx->amp_calc.persistentCachePeakBytesPerGpu()[0]
    //   + 各链 slTablePeakBytesPerGpu()[0] 之和
    //   + 各链 slTableAuxPeakBytesPerGpu()[0] 之和
    //   + max_链 slScratchPeakBytesPerGpu()[0]
    //   + Impl 批缓冲（amp_tables + workspaces + intensity_outs）当前容量高水位
    // 与 FitExecutionPlan `batch_api_cache` 同口径（计划略保守）；只读、可多次调用。
    std::vector<std::size_t> fitBatchApiCachePeakBytesPerGpu() const;

    const RuntimeSpec& spec() const;
    const ResolvedRuntimeSpec& resolvedSpec() const;
    const BatchExecutionPlan& lastPlan() const;
    const AmpProgram& program() const;
    int nVector() const;
    int nTheta() const;

    // 内部拟合接口：analysis/Objective 在 2B/2C 通过它取得 AmpCalc（不受 Python
    // 绑定暴露；workspace 仍归 runtime）。
    AmpCalc& ampCalc();
    const AmpCalc& ampCalc() const;

private:
    friend class RuntimeBuilder;
    friend class AmpEvaluator;
    struct Impl;
    explicit AmplitudeRuntime(std::shared_ptr<const AmpProgram> program,
                              const RuntimeSpec& spec);
    // Phase 2C internal：由已构建的 FitExecutionPlan 创建 Fit runtime（存计划快照）。
    AmplitudeRuntime(std::shared_ptr<const AmpProgram> program,
                     const FitExecutionPlan& plan);
    // Phase 2B/2C internal：Fit runtime（fit 上下文 n_gpus/primary_dev；batch API
    // 上下文（1-GPU/device 0）与唯一 batch-scan 上下文均懒建：前者首次 batch API
    // 调用时创建，后者首次 evaluateBatchAmplitudes 时创建，其 tables 固定 n_gpus，
    // k<n_gpus 的尾批复用）。
    AmplitudeRuntime(std::shared_ptr<const AmpProgram> program,
                     int fit_n_gpus, int primary_dev);
    AmplitudeRuntime(std::shared_ptr<const AmpProgram> program,
                     int fit_n_gpus, int primary_dev, const RuntimeSpec& fit_spec);
    std::unique_ptr<Impl> impl_;
};

// 内部稳定 move-only owning facade（内部稳定窄接口 AmpEvaluator::intensity）：
// 一个 evaluator 独占一个 AmplitudeRuntime；workspace 不暴露。
class AmpEvaluator {
public:
    ~AmpEvaluator();
    AmpEvaluator(AmpEvaluator&&) noexcept;
    AmpEvaluator& operator=(AmpEvaluator&&) noexcept;
    AmpEvaluator(const AmpEvaluator&) = delete;
    AmpEvaluator& operator=(const AmpEvaluator&) = delete;

    std::vector<double> intensity(const MomentaBatch& momenta,
                                  const std::vector<double>& params);
    // 内部 forward-only（见 AmplitudeRuntime 同名接口）。
    std::vector<double> intensityForwardOnly(const MomentaBatch& momenta,
                                             const std::vector<double>& params);
    DeviceIntensityView intensityForwardOnlyDevice(const MomentaBatch& momenta,
                                                   const std::vector<double>& params);
    DeviceIntensityView intensityForwardOnlyDevice(const DeviceMomentaBatchView& momenta,
                                                   const std::vector<double>& params);
    std::vector<std::size_t> batchDfPeakBytesPerGpu() const;

    int nVector() const;
    int nTheta() const;
    const RuntimeSpec& spec() const;
    const ResolvedRuntimeSpec& resolvedSpec() const;
    const BatchExecutionPlan& lastPlan() const;
    const AmpProgram& program() const;

private:
    friend class RuntimeBuilder;
    struct Impl;
    explicit AmpEvaluator(std::unique_ptr<AmplitudeRuntime> runtime);
    std::unique_ptr<Impl> impl_;
};

// 模型 + 参数计划 → 不可变 AmpProgram；每次 makeRuntime/makeEvaluator 创建独立 runtime。
class RuntimeBuilder {
public:
    RuntimeBuilder(const DecayInfo& info, const ParameterPlan& plan);
    RuntimeBuilder(const DecayInfo& info, ParameterizationSpec spec);
    // fit_mode 整数构造（0=FREEPARAMS, 1=VSPACE；其他值抛 std::invalid_argument）；
    // 供 Python 绑定与旧 fit_mode 调用形式复用，避免 pybind11::init(factory) 在
    // nvcc 编译 TU 下的模板二义性。
    RuntimeBuilder(const DecayInfo& info, int fit_mode);
    // Python None plan 的绑定适配构造（等价于默认 FREEPARAMS）。
    RuntimeBuilder(const DecayInfo& info, std::nullptr_t);
    explicit RuntimeBuilder(const DecayInfo& info);

    // **内部/不稳定测试 API（非稳定公共接口）**：创建独立 AmplitudeRuntime（每次调用
    // 新实例、不共享可变状态）；内部稳定窄接口是 AmpEvaluator::intensity，可能随
    // M2 2C 及后续调整。新代码请用 makeEvaluator。
    std::unique_ptr<AmplitudeRuntime> makeRuntime(
        const RuntimeSpec& spec = RuntimeSpec{}) const;
    AmpEvaluator makeEvaluator(const RuntimeSpec& spec = RuntimeSpec{}) const;
    // Phase 2B internal：为 analysis 创建 Fit runtime（允许 n_gpus>=1 与 primary_dev）。
    // 它同时保留独立 batch 求值上下文：getIntensity 走 batch 上下文，不触碰 resident
    // A/dF/θ；ampCalc() 返回 Fit 上下文。不绑定 Python。
    // precision 取 config 精度字符串（auto|hybrid|float|double），与旧 Initialize
    // 的档位映射一致（double .so 的 float 档在 fit runtime 中允许；CPU 全 double）。
    std::unique_ptr<AmplitudeRuntime> makeFitRuntime(
        int n_gpus, int primary_dev = 0,
        const std::string& precision = "auto") const;
    // Phase 2C internal：先建 AmpProgram/FitExecutionPlan，再建 Fit runtime。
    // 保存 plan 快照（fitPlan() 可读）；不重读 env/chunk、不修改 plan。
    std::unique_ptr<AmplitudeRuntime> makeFitRuntime(
        const FitExecutionPlan& plan) const;

    const AmpProgram& program() const;

private:
    std::shared_ptr<const AmpProgram> program_;
};

}  // namespace ctpwa
