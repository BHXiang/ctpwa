// include/io/PhaseSpaceSource.h — Phase 3 / P3.1：显式批次相空间来源
//
// 契约（ARCHITECTURE_REFACTOR_PLAN.md §1.3 决定 16、§3.3.6、§5 Phase 3）：
//   * 相空间来源按批次返回 PhaseSpaceBatch：四动量 [N, n_final, 4]（E, px, py, pz；
//     CPU float64）、可选 base_weights（空 = 全部为 1）、显式 final_state_order 与
//     ReferenceFrame（默认 mother_rest）以及 source 内部 trials 计数；
//   * 统一权重语义由 RejectionSampler 负责：
//       weighted   : w_eff = base_weight * intensity（输出 weights = w_eff）；
//       unweighted : 接受概率 ∝ base_weight * intensity / max_weight；
//   * PhaseSpaceSource 自己管理 RNG 状态：setSeed 重置，连续 next 在既有 RNG 状态上
//     继续推进，不能每批重设同一 seed；第一版非线程安全，不要跨线程共享一个 source；
//   * 内建 GENBOD 有两种 proposal：
//       - 默认 flat：next(n) 内部做 GENBOD 平坦拒绝采样，base_weights 为空；
//       - weighted_proposal=true：每个候选只做一次 GENBOD 抽样，base_weights = GENBOD
//         权重（非空、≤ weightMax()），供统一 w_eff 语义使用；
//   * PhaseSpaceSource 与 RejectionSampler 分离；TGenPhaseSpace 适配器见
//     include/io/TGenPhaseSpaceSource.h。
//
// 四动量约定固定为 (E, px, py, pz)，CPU float64；末态顺序必须显式给出。
#pragma once

#include <runtime/AmpProgram.h>  // ctpwa::MomentaBatch

#include <cmath>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

class ConfigParser;  // include/config/Config.cuh（仅构造参数；本头保持 host-only）
class DecayInfo;     // include/config/Info.cuh

namespace ctpwa {

// 末态粒子顺序（与 config Data.order / AmpProgram::finalStateOrder() 同序）。
using FinalStateOrder = std::vector<std::string>;

// 参考系：第一版只生成母粒子静止系动量（mother_rest）；字段显式记录，避免隐式约定。
struct ReferenceFrame {
    std::string name = "mother_rest";

    bool operator==(const ReferenceFrame& other) const { return name == other.name; }
    bool operator!=(const ReferenceFrame& other) const { return !(*this == other); }
};

// 当前实现唯一支持的参考系（母粒子静止系）；显式常量供 helper / ToyMC / sampler 共用。
inline constexpr const char* kMotherRestFrameName = "mother_rest";

// 诊断用末态顺序文本（"[Kp,Km,eta]"）。
inline std::string formatFinalStateOrder(const FinalStateOrder& order)
{
    std::string s = "[";
    for (std::size_t i = 0; i < order.size(); ++i) {
        if (i != 0) s += ",";
        s += order[i];
    }
    s += "]";
    return s;
}

// 校验显式参考系元数据（纯 host inline；ToyMC/sampler/C++ 单测共用）：
//   * expected_frame 必须显式且为 "mother_rest"（当前只支持母粒子静止系）；
//   * source/batch frame 必须显式、为 mother_rest 且等于 expected_frame；
//   * 其它参考系（如 "lab"）显式拒绝，错误消息说明仅支持 mother_rest。
inline void validatePhaseSpaceReferenceFrame(const ReferenceFrame& frame,
                                            const std::string& expected_frame,
                                            const char* where)
{
    const std::string w = where ? std::string(where) : std::string("PhaseSpaceSource");
    if (expected_frame.empty())
        throw std::runtime_error(
            w + ": expected frame must be explicit; only '" +
            kMotherRestFrameName + "' is currently supported");
    if (expected_frame != kMotherRestFrameName)
        throw std::runtime_error(
            w + ": expected frame '" + expected_frame +
            "' is not supported; only '" + kMotherRestFrameName +
            "' is currently supported");
    if (frame.name.empty())
        throw std::runtime_error(
            w + ": frame.name must be explicit (expected '" + expected_frame +
            "'; only '" + kMotherRestFrameName + "' is currently supported)");
    if (frame.name != expected_frame)
        throw std::runtime_error(
            w + ": frame '" + frame.name + "' != expected '" + expected_frame +
            "'; only '" + kMotherRestFrameName + "' is currently supported");
}

// 校验 PhaseSpaceSource 元数据（纯 host inline；ToyMC 构造与 runToyMCGenerate 共用）：
//   * expected_order 必须显式非空、无空名/重名；
//   * source_n_final 必须等于 expected_order.size()；
//   * source_order 必须逐项等于 expected_order（顺序即末态列序）；
//   * 参考系校验见 validatePhaseSpaceReferenceFrame（仅支持 mother_rest）；
//   * source_weight_max 必须为正有限值。
// 任一项不满足显式抛 std::runtime_error（含 where 与期望/实际信息）。
inline void validatePhaseSpaceSourceMetadata(
    const FinalStateOrder& source_order,
    int64_t source_n_final,
    const ReferenceFrame& source_frame,
    double source_weight_max,
    const FinalStateOrder& expected_order,
    const std::string& expected_frame,
    const char* where)
{
    const std::string w = where ? std::string(where) : std::string("PhaseSpaceSource");
    if (expected_order.empty())
        throw std::runtime_error(
            w + ": expected final_state_order must be explicit/non-empty");
    for (std::size_t i = 0; i < expected_order.size(); ++i) {
        if (expected_order[i].empty())
            throw std::runtime_error(
                w + ": expected final_state_order contains an empty name");
        for (std::size_t j = 0; j < i; ++j)
            if (expected_order[j] == expected_order[i])
                throw std::runtime_error(
                    w + ": expected final_state_order contains duplicate name '" +
                    expected_order[i] + "'");
    }
    if (source_n_final < 0)
        throw std::runtime_error(
            w + ": source nFinal() must be >= 0 (got " +
            std::to_string(source_n_final) + ")");
    const int64_t expected_n_final =
        static_cast<int64_t>(expected_order.size());
    if (source_n_final != expected_n_final)
        throw std::runtime_error(
            w + ": source nFinal() (" + std::to_string(source_n_final) +
            ") != expected final_state_order size (" +
            std::to_string(expected_n_final) + ")");
    if (source_order != expected_order)
        throw std::runtime_error(
            w + ": source final_state_order " +
            formatFinalStateOrder(source_order) + " != expected " +
            formatFinalStateOrder(expected_order));
    validatePhaseSpaceReferenceFrame(source_frame, expected_frame, where);
    if (!std::isfinite(source_weight_max) || !(source_weight_max > 0.0))
        throw std::runtime_error(
            w + ": source weightMax() must be positive finite (got " +
            std::to_string(source_weight_max) + ")");
}

// 便捷重载：source_n_final 取 source_order.size()（无法单独检查 source nFinal()）。
inline void validatePhaseSpaceSourceMetadata(
    const FinalStateOrder& source_order,
    const ReferenceFrame& source_frame,
    double source_weight_max,
    const FinalStateOrder& expected_order,
    const std::string& expected_frame,
    const char* where)
{
    validatePhaseSpaceSourceMetadata(source_order,
        static_cast<int64_t>(source_order.size()), source_frame,
        source_weight_max, expected_order, expected_frame, where);
}

// 一次 source.next(n) 的结果。momenta 列序必须等于 final_state_order。
struct PhaseSpaceBatch {
    MomentaBatch momenta;               // [N, n_final, 4]，CPU float64（E, px, py, pz）
    std::vector<double> base_weights;   // 空 = 全部为 1；非空时长度必须 == N
    FinalStateOrder final_state_order;  // 显式末态顺序
    ReferenceFrame frame;               // 显式参考系（默认 mother_rest）
    int64_t trials = 0;                 // source 内部本次生成消耗的 proposal/试抽次数

    int64_t nEvents() const { return static_cast<int64_t>(momenta.n_events); }
    int64_t nFinal() const { return static_cast<int64_t>(momenta.n_final); }
    bool hasBaseWeights() const { return !base_weights.empty(); }

    // 结构自检：momenta 形状/有限性、base_weights 长度与非负有限、末态顺序非空、
    // trials >= 0。失败抛 std::runtime_error（显式失败，不静默忽略坏批次）。
    // 内联实现（纯 host；RejectionSampler 的 C++ 单测可只链接 sampler TU）。
    void validate() const
    {
        if (!momenta.valid())
            throw std::runtime_error(
                "PhaseSpaceBatch: invalid momenta (n_events=" +
                std::to_string(momenta.n_events) + ", n_final=" +
                std::to_string(momenta.n_final) + ", data.size=" +
                std::to_string(momenta.data.size()) + ")");
        if (momenta.n_events < 0 || momenta.n_final < 0)
            throw std::runtime_error("PhaseSpaceBatch: negative event/final count");
        if (momenta.n_events > 0 && momenta.n_final <= 0)
            throw std::runtime_error(
                "PhaseSpaceBatch: non-empty batch must have n_final > 0");
        if (final_state_order.empty())
            throw std::runtime_error(
                "PhaseSpaceBatch: final_state_order must be explicit/non-empty");
        if (momenta.n_events > 0 &&
            static_cast<int64_t>(final_state_order.size()) != momenta.n_final)
            throw std::runtime_error(
                "PhaseSpaceBatch: final_state_order size " +
                std::to_string(final_state_order.size()) +
                " != n_final " + std::to_string(momenta.n_final));
        for (std::size_t i = 0; i < final_state_order.size(); ++i) {
            if (final_state_order[i].empty())
                throw std::runtime_error(
                    "PhaseSpaceBatch: empty name in final_state_order");
            for (std::size_t j = 0; j < i; ++j)
                if (final_state_order[j] == final_state_order[i])
                    throw std::runtime_error(
                        "PhaseSpaceBatch: duplicate final-state name '" +
                        final_state_order[i] + "'");
        }
        if (frame.name.empty())
            throw std::runtime_error("PhaseSpaceBatch: frame.name must be explicit");
        if (trials < 0)
            throw std::runtime_error("PhaseSpaceBatch: trials must be >= 0");
        if (!base_weights.empty()) {
            if (static_cast<int64_t>(base_weights.size()) != momenta.n_events)
                throw std::runtime_error(
                    "PhaseSpaceBatch: base_weights size " +
                    std::to_string(base_weights.size()) + " != n_events " +
                    std::to_string(momenta.n_events));
            for (std::size_t i = 0; i < base_weights.size(); ++i) {
                const double b = base_weights[i];
                if (!std::isfinite(b) || b < 0.0)
                    throw std::runtime_error(
                        "PhaseSpaceBatch: base_weights[" + std::to_string(i) +
                        "] is not a finite non-negative weight");
            }
        }
        for (std::size_t i = 0; i < momenta.data.size(); ++i) {
            if (!std::isfinite(momenta.data[i]))
                throw std::runtime_error(
                    "PhaseSpaceBatch: non-finite four-momentum component at "
                    "index " + std::to_string(i));
        }
    }
};

// 有状态批次相空间来源（stateful RNG；第一版非线程安全）。
class PhaseSpaceSource {
public:
    virtual ~PhaseSpaceSource() = default;

    // 诊断名（例如 "genbod" / "genbod-weighted" / "tgenphasespace"）。
    virtual std::string name() const { return "phase_space_source"; }
    // 显式末态顺序（每批的 PhaseSpaceBatch::final_state_order 必须与之一致）。
    virtual FinalStateOrder finalStateOrder() const = 0;
    // 显式参考系；默认 mother_rest。
    virtual ReferenceFrame frame() const { return ReferenceFrame{}; }
    virtual int64_t nFinal() const
    {
        return static_cast<int64_t>(finalStateOrder().size());
    }
    // 生成 n 个候选（n >= 0；n==0 返回空批次）；提前推进内部 RNG 状态。
    virtual PhaseSpaceBatch next(int64_t n) = 0;
    // 重置确定性 RNG 状态（相同的 seed 重放同一批候选序列）。
    virtual void setSeed(uint64_t seed) = 0;
    // proposal 权重上界（flat GENBOD 为 GENBOD weightMax；TGenPhaseSpace 为 GetWtMax()）。
    virtual double weightMax() const { return 1.0; }
};

// 内建 GENBOD 相空间来源（native GENBOD / PhaseSpaceGenerator）。
//   * 只读取 ConfigParser 的 Particles / Data.order / DecayChains；不读 data/phsp/bkg；
//   * 构造参数可以是 DecayInfo、config path 或已解析 ConfigParser；
//   * 默认 flat proposal：next(n) 返回 n 个平坦 dPhi 候选，base_weights 为空，
//     trials = 本次内部 GENBOD 试抽次数；
//   * weighted_proposal=true：next(n) 做 n 次 GENBOD 抽样，base_weights 为对应能量
//     权重（非空、≤ weightMax()；两体相空间权重恒定，属物理退化），trials = n。
class GenbodPhaseSpaceSource : public PhaseSpaceSource {
public:
    explicit GenbodPhaseSpaceSource(const DecayInfo& info,
                                    std::string mother = "",
                                    uint64_t seed = 0,
                                    bool weighted_proposal = false);
    explicit GenbodPhaseSpaceSource(const std::string& config_file,
                                    std::string mother = "",
                                    uint64_t seed = 0,
                                    bool weighted_proposal = false);
    explicit GenbodPhaseSpaceSource(const ConfigParser& parser,
                                    std::string mother = "",
                                    uint64_t seed = 0,
                                    bool weighted_proposal = false);
    ~GenbodPhaseSpaceSource() override;

    GenbodPhaseSpaceSource(GenbodPhaseSpaceSource&&) noexcept;
    GenbodPhaseSpaceSource& operator=(GenbodPhaseSpaceSource&&) noexcept;
    GenbodPhaseSpaceSource(const GenbodPhaseSpaceSource&) = delete;
    GenbodPhaseSpaceSource& operator=(const GenbodPhaseSpaceSource&) = delete;

    std::string name() const override;
    FinalStateOrder finalStateOrder() const override;
    ReferenceFrame frame() const override;
    int64_t nFinal() const override;
    PhaseSpaceBatch next(int64_t n) override;
    void setSeed(uint64_t seed) override;
    double weightMax() const override;

    // ---- 配置/诊断视图 ----
    bool weightedProposal() const;
    const std::string& mother() const;
    double motherMass() const;
    // 最近一次 next() 消耗的 GENBOD 试抽次数（flat: >= n；weighted: == n）。
    int64_t lastTrials() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace ctpwa
