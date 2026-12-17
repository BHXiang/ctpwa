// include/runtime/Runtime.h — 振幅运行时、RuntimeBuilder 与 owning AmpEvaluator
//
// 契约（M2 / Phase 2A；ARCHITECTURE_REFACTOR_PLAN.md §1.3/§3.3.4/§5 Phase 2A）：
//   * RuntimeBuilder 持有一份不可变 AmpProgram；makeRuntime/makeEvaluator 每次创建
//     新的独立 runtime/workspace，不设进程级单例、不共享可变 runtime；
//   * AmplitudeRuntime 拥有本消费者的设备缓冲、batch offsets、振幅输出与求导 workspace；
//     不可拷贝、不与其他消费者共享；
//   * AmpEvaluator 是公共 move-only owning facade（PImpl，unique_ptr 独占一个
//     AmplitudeRuntime）；公共窄接口只有 intensity；workspace 不暴露；
//   * AmplitudeRuntime 另提供内部拟合接口 evaluateAmplitudes/amplitudeDerivatives/
//     ampCalc()（C++ 内部使用；Phase 2B 接入 NLL/Hessian，不进入公共 Python 窄接口）；
//   * 运行时只依赖 DecayInfo + ParameterPlan，不依赖 analysis、数据文件或 phsp/bkg。
#pragma once

#include "AmpProgram.h"
#include "ExecutionPlan.h"

#include <cstddef>
#include <memory>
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

class AmplitudeRuntime {
public:
    ~AmplitudeRuntime();
    AmplitudeRuntime(const AmplitudeRuntime&) = delete;
    AmplitudeRuntime& operator=(const AmplitudeRuntime&) = delete;
    AmplitudeRuntime(AmplitudeRuntime&&) = delete;
    AmplitudeRuntime& operator=(AmplitudeRuntime&&) = delete;

    // 公共窄接口：一批四动量 + 统一参数 [2*nVector + nTheta]（CPU float64）→
    // 逐事件强度（CPU float64 [N]）。不写任何外部/全局状态。
    std::vector<double> intensity(const MomentaBatch& momenta,
                                  const std::vector<double>& params);

    // 内部拟合接口（Phase 2A/2B；不进入公共 Python 窄接口）：
    // 计算并保留本 batch 的 A 表（写入本 runtime 自己的 workspace）。
    void evaluateAmplitudes(const MomentaBatch& momenta,
                            const std::vector<double>& params);
    // 触发 ∂A/∂θ 计算并返回各 block 的布局描述；数值留在 runtime 内部。
    std::vector<AmplitudeDerivativeBlock> amplitudeDerivatives(
        const MomentaBatch& momenta, const std::vector<double>& params);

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
    std::unique_ptr<Impl> impl_;
};

// 公共 move-only owning facade：一个 evaluator 独占一个 AmplitudeRuntime。
class AmpEvaluator {
public:
    ~AmpEvaluator();
    AmpEvaluator(AmpEvaluator&&) noexcept;
    AmpEvaluator& operator=(AmpEvaluator&&) noexcept;
    AmpEvaluator(const AmpEvaluator&) = delete;
    AmpEvaluator& operator=(const AmpEvaluator&) = delete;

    std::vector<double> intensity(const MomentaBatch& momenta,
                                  const std::vector<double>& params);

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

    std::unique_ptr<AmplitudeRuntime> makeRuntime(
        const RuntimeSpec& spec = RuntimeSpec{}) const;
    AmpEvaluator makeEvaluator(const RuntimeSpec& spec = RuntimeSpec{}) const;

    const AmpProgram& program() const;

private:
    std::shared_ptr<const AmpProgram> program_;
};

}  // namespace ctpwa
