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
//   * EventData 生命周期令牌：除非 owning 裸指针外还记录 EventData 的弱令牌
//     （weak_ptr<const EventDataEpoch>）与创建时的 generation；events() 在 state
//     校验之后、解引用之前校验该令牌——EventData 先析构（令牌过期）抛
//     std::logic_error（"EventData has been destroyed"），release()/move（generation
//     推进）也抛错；因此不再仅靠“EventData 比 snapshot 长寿”的调用约定规避 UAF。
//     弱令牌同样不延长 EventData 生命周期；
//   * 不可拷贝/不可移动/不可默认构造：只能存在于同步调用栈中，不允许存入容器、
//     长期对象、异步任务或 std::function；snapshot 不延长 state/EventData 生命周期，
//     仅保证被访问对象失效后报错而非悬空访问；
//   * 不进入公共 Python API（不绑定 pybind）；Writer / include/output 只消费 host
//     FitResult，不持有/包含 FitSnapshot；
//   * 非线程安全。
//
// 访问器校验顺序：
//   1) state token 未过期（state 仍存活）且 epoch 匹配；
//   2) events() 额外校验 EventData 生命周期（全部在解引用 events_ 之前完成）：
//      弱令牌未过期（否则 "EventData has been destroyed"）→ generation 与创建时
//      一致（release()/move 后报错）→ EventData 未 released（保留原 released 检查）；
//   3) 对应 ready 标志与版本匹配：theta()/thetaHost() 需 theta_valid && theta_version；
//      amplitudes() 需 amp_ready && amp_version；gram() 需 gram_ready && gram_version；
//      版本 getter 校验对应版本未被推进。
//   valid() 是 noexcept 的轻量检查（仅 state token + epoch），仅供日志/断言；它不
//   检查 EventData 生命周期（EventData release 后仍为 true，保持既有语义），需要
//   确认事件可访问请直接调用 events()。
#pragma once

#include <torch/types.h>

#include <cstdint>
#include <memory>
#include <vector>

namespace ctpwa {

class AnalysisState;
class EventData;
struct AmplitudeCache;
struct EventDataEpoch;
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
    // EventData 自身不可变，但 state 销毁/失效后 snapshot 也不可用；events() 还会
    // 校验 EventData 生命周期令牌：EventData 已析构则抛 std::logic_error
    // （"EventData has been destroyed"）而非解引用悬空指针，release()/move 后同样报错。
    const EventData& events() const;

    uint64_t thetaVersion() const;
    uint64_t amplitudeVersion() const;
    uint64_t gramVersion() const;
    uint64_t epoch() const;

    const torch::Tensor& theta() const;
    const std::vector<double>& thetaHost() const;
    const AmplitudeCache& amplitudes() const;   // 要求 amp_ready && amp_version 匹配
    const GramCache& gram() const;              // 要求 gram_ready && gram_version 匹配

    bool valid() const noexcept;                // 仅查 state token/epoch（不查 EventData 生命周期）；供日志/断言

private:
    friend class AnalysisState;
    FitSnapshot(const AnalysisState& state, const EventData& events);
    void requireEpoch(const char* what) const;

    // 非 owning 弱令牌：state 拥有 shared_ptr<StateEpoch>，snapshot 持 weak_ptr。
    // 它不延长 AnalysisState 生命周期，只让“state 已销毁”也能报错而不是 UAF。
    std::weak_ptr<const StateEpoch> token_;
    const AnalysisState* state_ = nullptr;
    const EventData* events_ = nullptr;
    // EventData 生命周期弱令牌 + 创建时 generation：非 owning，不延长 EventData
    // 生命周期；events() 在解引用 events_ 之前校验（见类注释校验顺序）。
    std::weak_ptr<const EventDataEpoch> event_token_;
    uint64_t event_generation_ = 0;
    uint64_t theta_version_ = 0;
    uint64_t amp_version_ = 0;
    uint64_t gram_version_ = 0;
    uint64_t epoch_ = 0;
};

}  // namespace ctpwa
