// include/io/TGenPhaseSpaceSource.h — Phase 3 / P3.3：rootio TGenPhaseSpace 适配器
//
// 契约（ARCHITECTURE_REFACTOR_PLAN.md §1.3 决定 16、§3.3.6、§5 Phase 3）：
//   * 通过 rootio::TGenPhaseSpace 句柄生成母粒子静止系（ReferenceFrame{"mother_rest"}）
//     的 n 体相空间候选；末态顺序 = Data.order；
//   * 采样返回的 proposal/phase-space 权重必须保留到 PhaseSpaceBatch::base_weights
//     （不可丢弃）；base_weights 非空且 ≤ weightMax()；
//   * weightMax() = 创建时由 rootio 计算并缓存的 weight_max()（对应旧 GetWtMax）；
//     trials = n（每个候选一次 Generate）；
//   * gRandom 临时切换/恢复、调用方状态校验、跨批 RNG 推进与 seed=0 固定非零映射
//     由 rootio TGenPhaseSpace 句柄/后端在其进程内执行（默认 helper 模式下发生在
//     helper 进程，主进程 gRandom 不被触碰）；本类透传 rootio 诊断字段：
//     lastGRandomSwapped / lastGRandomRestored / gRandomRestoreCount；
//     source 自有 RNG 在 setSeed 时重置，保证同 seed 可复现；
//   * 最多 18 个末态，超过 18 时显式抛错；
//   * 第一版非线程安全（gRandom 是 rootio 进程级全局；不要并发/多线程共享 source）。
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
    // 最近一次 next() 后（由 rootio 诊断字段透传）：是否执行了 gRandom 临时切换/恢复
    // （调用方 gRandom 指针恢复、调用方 RNG seed 未变化）。helper 模式下描述的是
    // helper 进程内的 gRandom；主进程 gRandom 天然不受影响。
    bool lastGRandomSwapped() const;
    bool lastGRandomRestored() const;
    uint64_t gRandomRestoreCount() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace ctpwa
