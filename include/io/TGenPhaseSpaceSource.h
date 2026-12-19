// include/io/TGenPhaseSpaceSource.h — Phase 3 / P3.3：ROOT TGenPhaseSpace 适配器
//
// 契约（ARCHITECTURE_REFACTOR_PLAN.md §1.3 决定 16、§3.3.6、§5 Phase 3）：
//   * 通过 ROOT TGenPhaseSpace 生成母粒子静止系（ReferenceFrame{"mother_rest"}）
//     的 n 体相空间候选；末态顺序 = Data.order；
//   * TGenPhaseSpace::Generate() 返回的 proposal/phase-space 权重必须保留到
//     PhaseSpaceBatch::base_weights（不可丢弃）；base_weights 非空且 ≤ weightMax()；
//   * weightMax() = TGenPhaseSpace::GetWtMax()；trials = n（每个候选一次 Generate）；
//   * 接管 ROOT 全局 gRandom 时保存调用方状态并在批次结束（含异常）恢复：
//       - 保存调用方 gRandom 指针与该 RNG 的 GetSeed()（不触碰调用方 RNG 对象）；
//       - 批次内把 gRandom 指向 source 自有的 TRandom3，并让它在批次间持续推进；
//       - 结束时恢复 gRandom 指针并校验调用方状态未被改变；
//     source 自有 RNG 在 setSeed 时重置；seed=0 映射到固定非零种子（ROOT TRandom3
//     的 SetSeed(0) 非确定），保证同 seed 可复现；
//   * TGenPhaseSpace 固定数组上限 18 个末态，超过 18 时显式抛错；
//   * 第一版非线程安全（gRandom 是进程级全局；不要并发/多线程共享 source）。
#pragma once

#include "PhaseSpaceSource.h"

#include <cstdint>
#include <memory>
#include <string>

namespace ctpwa {

class TGenPhaseSpaceSource : public PhaseSpaceSource {
public:
    static constexpr int kMaxFinalStates = 18;

    explicit TGenPhaseSpaceSource(const DecayInfo& info,
                                  std::string mother = "",
                                  uint64_t seed = 0);
    explicit TGenPhaseSpaceSource(const std::string& config_file,
                                  std::string mother = "",
                                  uint64_t seed = 0);
    explicit TGenPhaseSpaceSource(const ConfigParser& parser,
                                  std::string mother = "",
                                  uint64_t seed = 0);
    ~TGenPhaseSpaceSource() override;

    TGenPhaseSpaceSource(TGenPhaseSpaceSource&&) noexcept;
    TGenPhaseSpaceSource& operator=(TGenPhaseSpaceSource&&) noexcept;
    TGenPhaseSpaceSource(const TGenPhaseSpaceSource&) = delete;
    TGenPhaseSpaceSource& operator=(const TGenPhaseSpaceSource&) = delete;

    std::string name() const override;
    FinalStateOrder finalStateOrder() const override;
    ReferenceFrame frame() const override;
    int64_t nFinal() const override;
    PhaseSpaceBatch next(int64_t n) override;
    void setSeed(uint64_t seed) override;
    double weightMax() const override;

    // ---- 配置/诊断视图 ----
    const std::string& mother() const;
    double motherMass() const;
    // 最近一次 next() 后：是否确实把 gRandom 临时切到 source 自有 RNG 且随后恢复
    // （调用方 gRandom 指针恢复、调用方 TRandom::GetSeed() 未变化）。
    bool lastGRandomSwapped() const;
    bool lastGRandomRestored() const;
    uint64_t gRandomRestoreCount() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace ctpwa
