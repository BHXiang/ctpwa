// include/io/ToyMC.h — Phase 3 / G3：独立 ToyMC 与兼容编排
//
// 目标（ARCHITECTURE_REFACTOR_PLAN.md §1.3 决定 3/5/16、§3.3.6、§5 Phase 3）：
//   * 独立 ToyMC 不构造 analysis、不读 data/phsp/bkg、不建 Gram；持有自己的 owning
//     AmpEvaluator（独占 runtime），从 DecayInfo + ParameterPlan 构建；
//   * 相空间由 PhaseSpaceSource 提供（默认内建 GENBOD flat；可注入 GENBOD weighted
//     proposal 或 ROOT TGenPhaseSpace 适配器）；统一权重语义 w_eff = base_weight × I；
//   * 参数向量必须显式匹配所持 plan 的 2*nVector+nTheta；跨 fit/ToyMC 复用参数时
//     调用方需显式使用同一 ParameterizationSpec/ParameterPlan（P3.2）；
//   * 保留旧 `analysis.generateMC` 兼容编排：ctpwa::generateMC(ToyMCContext) 使用相同
//     的 GenbodPhaseSpaceSource + RejectionSampler 编排与 intensity 回调；
//   * writeMC / ToyMC.write 只依赖最终态信息与 EventWriter（include/io/EventWriter.h）。
//
// RNG/seed 语义：
//   * ToyMC 构造 seed：默认 GENBOD source 的初始种子；未提供 source 时使用；
//   * ToyMC.generate(..., seed=k)：重置 source RNG 到 k，并把接受/拒绝 RNG 重置到 k
//     （同一 seed 可逐事件复现）；
//   * ToyMC.generate(..., seed=None)：不重置 source，继续其 RNG 状态，接受/拒绝 RNG
//     使用自增的 continuation seed（连续调用不重复；由构造 seed 与调用序列确定）；
//   * 同一 source 的连续 next() 持续推进 RNG，不重设同一 seed；不同 batch 不重复候选；
//   * TGenPhaseSpaceSource 在批次内接管 gRandom 并在结束/异常时恢复调用方状态。
// 第一版 PhaseSpaceSource/RejectionSampler/ToyMC 均非线程安全。
#pragma once

#include "EventWriter.h"
#include "PhaseSpaceSource.h"

#include <Info.cuh>
#include <ParameterPlan.cuh>
#include <runtime/Runtime.h>

#include <torch/extension.h>

#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace ctpwa {

// 兼容旧调用的上下文（analysis.generateMC 使用；不持有 evaluator）。
struct ToyMCContext {
    const ConfigParser* config = nullptr;
    int n_params = 0;
    bool initialized = false;
    std::function<torch::Tensor(const torch::Tensor&)> intensity;
    // Phase 3 可选元信息（analysis::generateMC 填充；仅用于 stats 与独立 ToyMC 对齐）。
    std::string plan_spec_name;
    int n_vector = -1;
    int n_theta = -1;
};

// 兼容包装：与独立 ToyMC 共用 GenbodPhaseSpaceSource + RejectionSampler 编排；
// 按旧签名/stats 键/事件语义返回 {"events", "weights", "stats"}。
pybind11::dict generateMC(const ToyMCContext& ctx, int64_t n,
    torch::Tensor params, uint64_t seed = 0, std::string mode = "unweighted",
    int64_t batch = 100000, pybind11::object max_weight = pybind11::none(),
    pybind11::object max_trials = pybind11::none());

// 兼容包装：把事件写成 DAT/ROOT（末态顺序 = config Data.order；委托 EventWriter）。
void writeMC(const ConfigParser& config, torch::Tensor events,
    const std::string& filename, pybind11::object weights = pybind11::none());

// 独立 ToyMC（PImpl/move-only owning facade）。
//
// 一个 ToyMC 独占一个 AmpEvaluator（从而独占 AmplitudeRuntime/workspace），共享
// 不可变 DecayInfo + ParameterPlan；不构造 analysis、不读数据文件。source 的
// final_state_order 必须等于 evaluator.finalStateOrder()，否则构造期显式抛错。
class ToyMC {
public:
    // 主构造：显式模型 + 参数计划 + 可选 source + RuntimeSpec + seed。
    // source == nullptr 时使用默认 GenbodPhaseSpaceSource（flat proposal, seed）。
    ToyMC(const DecayInfo& info, const ParameterPlan& plan,
          std::shared_ptr<PhaseSpaceSource> source = nullptr,
          const RuntimeSpec& spec = RuntimeSpec(), uint64_t seed = 0);
    // 便捷计划指定（FREEPARAMS / VSPACE）。
    ToyMC(const DecayInfo& info, ParameterizationSpec plan_spec,
          std::shared_ptr<PhaseSpaceSource> source = nullptr,
          const RuntimeSpec& spec = RuntimeSpec(), uint64_t seed = 0);
    // 旧 fit_mode 整数（0=FREEPARAMS, 1=VSPACE；其他值抛 std::invalid_argument）。
    ToyMC(const DecayInfo& info, int fit_mode,
          std::shared_ptr<PhaseSpaceSource> source = nullptr,
          const RuntimeSpec& spec = RuntimeSpec(), uint64_t seed = 0);
    // plan=None 等价于 FREEPARAMS。
    ToyMC(const DecayInfo& info, std::nullptr_t,
          std::shared_ptr<PhaseSpaceSource> source = nullptr,
          const RuntimeSpec& spec = RuntimeSpec(), uint64_t seed = 0);
    // 默认 FREEPARAMS。
    explicit ToyMC(const DecayInfo& info,
                   std::shared_ptr<PhaseSpaceSource> source = nullptr,
                   const RuntimeSpec& spec = RuntimeSpec(), uint64_t seed = 0);
    // config path 便捷构造（DecayInfo + 默认 FREEPARAMS + 默认 GENBOD source）。
    explicit ToyMC(const std::string& config_file,
                   std::shared_ptr<PhaseSpaceSource> source = nullptr,
                   const RuntimeSpec& spec = RuntimeSpec(), uint64_t seed = 0);
    // Python 面向的灵活构造：decay_or_config = DecayInfo | str；plan = None | int |
    // ParameterizationSpec | ParameterPlan；spec = None | dict | RuntimeSpec。
    ToyMC(pybind11::object decay_or_config,
          pybind11::object plan = pybind11::none(),
          std::shared_ptr<PhaseSpaceSource> source = nullptr,
          uint64_t seed = 0,
          pybind11::object spec = pybind11::none());
    // 公共简化入口：source_kind 字符串选择内建相空间来源（隐藏 PhaseSpaceSource 类）：
    //   "genbod"（默认平坦 GENBOD）、"genbod-weighted"（GENBOD proposal 权重作
    //   base_weights）、"tgen"（ROOT TGenPhaseSpace，≤18 末态）。
    // 其余构造参数语义同上；未知 source_kind 显式抛 std::invalid_argument。
    ToyMC(pybind11::object decay_or_config,
          pybind11::object plan,
          const std::string& source_kind,
          uint64_t seed = 0,
          pybind11::object spec = pybind11::none());

    ~ToyMC();
    ToyMC(ToyMC&&) noexcept;
    ToyMC& operator=(ToyMC&&) noexcept;
    ToyMC(const ToyMC&) = delete;
    ToyMC& operator=(const ToyMC&) = delete;

    // 窄接口：任意四动量 [N, n_final, 4]（CPU float64，顺序=finalStateOrder）在显式
    // params（长度必须 = 2*nVector+nTheta，对应本对象持有的 plan）下的逐事件强度。
    // 返回 CPU float64 [N]。params 不匹配本 plan 时显式抛错。
    torch::Tensor intensity(const MomentaBatch& momenta,
                            const std::vector<double>& params);

    // 生成 MC。返回 {"events": [N,n_final,4], "weights": [N] 或空, "stats": {...}}。
    // mode: "unweighted" | "weighted"；w_eff = base_weight * intensity。
    // seed：有值 → 重置 source + 接受拒绝 RNG；空 → 继续当前 source RNG 状态。
    // batch/max_weight/max_trials 语义同 RejectionSampler。
    // 内部测试开关（非公共 API）：CTPWA_TOYMC_SAMPLER=host|gpu，默认 host；
    // gpu 仅启用 unweighted 的 GPU mask/compaction（weighted 仍走 host 参考路径）。
    pybind11::dict generate(int64_t n, const std::vector<double>& params,
                            std::optional<uint64_t> seed = std::nullopt,
                            const std::string& mode = "unweighted",
                            int64_t batch = 100000,
                            std::optional<double> max_weight = std::nullopt,
                            std::optional<int64_t> max_trials = std::nullopt);

    // 写出事件（.dat/.root；weights 可空）；只依赖 final_state_order + EventWriter。
    void write(const torch::Tensor& events, const std::string& filename,
               pybind11::object weights = pybind11::none()) const;

    // ---- 只读视图 ----
    int nVector() const;
    int nTheta() const;
    int nParams() const;
    const std::vector<std::string>& finalStateOrder() const;
    std::string sourceName() const;
    std::string frame() const;
    std::string parameterization() const;  // "FREEPARAMS" / "VSPACE"
    std::vector<std::string> paramNames() const;
    const RuntimeSpec& spec() const;
    const ResolvedRuntimeSpec& resolvedSpec() const;
    std::shared_ptr<PhaseSpaceSource> source() const;
    // 最近一次 generate 的 seed（显式 seed 或 continuation seed）。
    uint64_t lastSeed() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;

    void initialize(const DecayInfo& info, const ParameterPlan& plan,
                    std::shared_ptr<PhaseSpaceSource> source,
                    const RuntimeSpec& spec, uint64_t seed);
};

}  // namespace ctpwa
