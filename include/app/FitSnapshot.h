// include/app/FitSnapshot.h — 调用作用域内的只读状态版本视图（M2 / Phase 2B）
//
// 定位（doc/architecture-m2-phase2b-design.md §3.4；ARCHITECTURE_REFACTOR_PLAN.md
// §3.3.5 / §5 P2B.4）：
//   * 由 AnalysisState::snapshot(events) 创建；非 owning（只存指针 + 弱令牌），
//     不复制 A/Gram/EventData 等大型缓存；
//   * 携带创建时的 epoch 与 θ/A/Gram 版本；任何状态变更（ensureAmplitudes /
//     ensureGram / invalidateAll / release）都会推进 epoch，旧 snapshot 的访问器
//     立即抛 std::logic_error（错误信息指出 epoch 与具体版本变化）；
//   * 弱令牌（weak_ptr<StateEpoch>）只用于让“state 已销毁”也能报错而不是 UAF；
//     它不延长 AnalysisState 生命周期；
//   * 不可拷贝/不可移动/不可默认构造：只能存在于同步调用栈中，不允许存入容器、
//     长期对象、异步任务或 std::function；调用方必须保证 EventData 比 snapshot 长寿；
//   * 不进入公共 Python API（不绑定 pybind）；Writer / include/output 只消费 host
//     FitResult，不持有/包含 FitSnapshot；
//   * 非线程安全。
//
// 访问器校验顺序：
//   1) token 未过期（state 仍存活）且 epoch 匹配；
//   2) 对应 ready 标志与版本匹配：theta()/thetaHost() 需 theta_valid && theta_version；
//      amplitudes() 需 amp_ready && amp_version；gram() 需 gram_ready && gram_version；
//      events() 需 EventData 未 release；版本 getter 校验对应版本未被推进。
//   valid() 是 noexcept 的轻量检查（token + epoch），仅供日志/断言。
#pragma once

#include <torch/types.h>

#include <cstdint>
#include <memory>
#include <vector>

namespace ctpwa {

class AnalysisState;
class EventData;
struct AmplitudeCache;
struct GramCache;
struct StateEpoch;

class FitSnapshot {
public:
    FitSnapshot(const FitSnapshot&) = delete;
    FitSnapshot& operator=(const FitSnapshot&) = delete;
    FitSnapshot(FitSnapshot&&) = delete;              // 不允许存入容器/长期对象
    FitSnapshot& operator=(FitSnapshot&&) = delete;
    ~FitSnapshot() = default;

    // 全部访问器先检查 token/epoch/版本；不一致抛 std::logic_error。
    // EventData 自身不可变，但 state 销毁/失效后 snapshot 也不可用。
    const EventData& events() const;

    uint64_t thetaVersion() const;
    uint64_t amplitudeVersion() const;
    uint64_t gramVersion() const;
    uint64_t epoch() const;

    const torch::Tensor& theta() const;
    const std::vector<double>& thetaHost() const;
    const AmplitudeCache& amplitudes() const;   // 要求 amp_ready && amp_version 匹配
    const GramCache& gram() const;              // 要求 gram_ready && gram_version 匹配

    bool valid() const noexcept;                // 仅查 token/epoch；供日志/断言

private:
    friend class AnalysisState;
    FitSnapshot(const AnalysisState& state, const EventData& events);
    void requireEpoch(const char* what) const;

    // 非 owning 弱令牌：state 拥有 shared_ptr<StateEpoch>，snapshot 持 weak_ptr。
    // 它不延长 AnalysisState 生命周期，只让“state 已销毁”也能报错而不是 UAF。
    std::weak_ptr<const StateEpoch> token_;
    const AnalysisState* state_ = nullptr;
    const EventData* events_ = nullptr;
    uint64_t theta_version_ = 0;
    uint64_t amp_version_ = 0;
    uint64_t gram_version_ = 0;
    uint64_t epoch_ = 0;
};

}  // namespace ctpwa
