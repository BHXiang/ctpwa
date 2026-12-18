// include/app/EventData.h — 不可变数据侧状态（M2 / Phase 2B）
//
// 职责（doc/architecture-m2-phase2b-design.md §3.2）：
//   * 拥有不可变的数据侧状态：data/phsp/bkg 四动量（host）、设备权重及 Σw、
//     事件数、resident 布局（EventLayout：events/events_offsets/amp_offsets/
//     n_gpus）、数据侧几何（AmplitudeLayout）与 data order/particles/data files
//     的只读副本；
//   * **不**拥有常驻振幅 A、Gram、当前 θ、拟合 workspace 或模型；
//   * 不暴露任何 setter；构造完成后所有访问器只读；
//   * EventDataBuilder 是唯一构造入口：接管权重设备指针所有权，`build()` 计算
//     resident offsets 与 Σw、校验维度；成功后对象不可变。
//
// 权重所有权与释放语义：
//   * `dataWeights()/phspWeights()/bkgWeights()` 返回的 `double*` 归 EventData 所有；
//     下游 kernel 只可把它们当非 owning 视图使用，不得释放或改写指针本身；
//   * `release()` 幂等；CUDA 上下文已销毁时只 disarm（丢弃指针、不调用 cudaFree），
//     与 DevBuffer::disarm / analysis::release 的退出期约定一致；
//   * 正常路径下 release()/析构在各自权重所在设备上释放（遵守设备纪律）。
//
// 生命周期令牌与 FitSnapshot 悬空防护：
//   * 本对象拥有生命周期令牌（`EventDataEpoch`，shared_ptr 放在 Impl）；FitSnapshot
//     在构造时记录该令牌的 weak_ptr 与 generation，并在 events() 解引用前校验
//     （见 FitSnapshot.h）。因此即使 EventData 先析构而 AnalysisState 仍存活，
//     `snapshot.events()` 也会抛 std::logic_error 而不是悬空访问（不再仅靠
//     “EventData 比 snapshot 长寿”的调用约定规避）；
//   * 正常析构（或 move 赋值覆盖旧 Impl）→ 令牌 shared_ptr 销毁 → weak_ptr 过期；
//   * `release()` 与 move 构造/赋值 → 推进令牌 generation，使旧 FitSnapshot 失效；
//     move 后目标对象持有效令牌（新 snapshot 正常），moved-from 对象的旧 snapshot
//     立即失效；
//   * 令牌只供 FitSnapshot 使用，不进入公共 API（不绑定 Python）；不改变只读/
//     所有权/release 语义。
//
// resident offsets 约定（与 Initialize.cu 原规则逐项一致）：
//   * 非流式：`events_offsets[g] = {0, N_phsp, N_phsp+N_data, ...}`（全样本累积），
//     `amp_offsets[g] = {0, N_phsp·PA, (N_phsp+N_data)·PA, ...}`，PA=n_polar·n_amplitudes；
//   * 流式（phsp_freed）：`events_offsets[g]` 仍是全样本累积（四动量索引），
//     `amp_offsets[g] = {0, 0, N_data·PA, (N_data+N_bkg)·PA}`（主表相对 data=0 约定）。
//   * batch 布局应使用局部 EventLayout 值；不要改写 EventData 持有的 resident layout。
//
// 本头只被 app/fit 层内部消费，不进入公共 Python API（D5）。
#pragma once

#include <Amplitude.cuh>   // LorentzVector
#include <Config.cuh>      // ConfigParser / Particle
#include <EventCounts.h>   // EventCounts
#include <EventLayout.h>

#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace ctpwa {

// EventData 生命周期令牌（与 AnalysisState 的 StateEpoch/weak token 同模式）。
// EventData::Impl 拥有 shared_ptr<EventDataEpoch>；FitSnapshot 只持
// weak_ptr<const EventDataEpoch> 并记录 generation，不延长 EventData 生命周期：
//   * 正常析构 / move 赋值销毁旧 Impl：shared_ptr 销毁 → weak_ptr 过期（"destroyed"）；
//   * release()：generation++ 且 state=released（旧 snapshot 报 released）；
//   * move 构造/赋值：令牌随 Impl 转移并 generation++、state=moved_from，使绑定到
//     moved-from 对象的旧 snapshot 立即失效（不 deref 源对象）；目标对象持有效令牌。
struct EventDataEpoch {
    enum class State : unsigned char { alive = 0, released = 1, moved_from = 2 };
    uint64_t generation = 0;
    State state = State::alive;
};

// 构造期确定的只读几何/存储特性（设计 §3.2）。
// 2C 会把精度相关项（float_amps 等）迁入 RuntimeSpec/ExecutionPlan；2B 先随
// EventData 只读保存，避免 AnalysisState 携带几何。
struct AmplitudeLayout {
    int n_amplitudes = 0;
    int n_polar = 1;
    int n_polar_total = 1;
    std::vector<int> polarization_map;   // output_idx -> tensor_idx（空 = 未 mask）
    std::vector<int> nSLvectors;         // 每个分波（block）的 SL 振幅数（分块边界）
    bool float_amps = false;             // A 存储档位（混合精度）
    bool phsp_freed = false;             // phsp 流式（不驻留）
};

class EventData {
public:
    using MomentaTable = std::map<std::string, std::vector<LorentzVector>>;
    using Vp4All = std::vector<MomentaTable>;

    EventData();
    ~EventData();
    EventData(const EventData&) = delete;
    EventData& operator=(const EventData&) = delete;
    EventData(EventData&&) noexcept;
    EventData& operator=(EventData&&) noexcept;

    // ---- resident 布局与数据（只读视图）----
    int nGpus() const;
    const std::vector<std::vector<int>>& events() const;         // events[gpu] = {nPhsp,nData,nBkg,...}
    const std::vector<std::vector<int>>& eventsOffsets() const;
    const std::vector<std::vector<int>>& ampOffsets() const;
    const EventLayout& layout() const;                           // resident layout，只读
    const AmplitudeLayout& amplitudeLayout() const;
    EventCounts counts() const;

    // ---- host 四动量（只读；大数组不复制）----
    const Vp4All& momenta() const;
    const std::vector<std::string>& dataOrder() const;
    const std::vector<Particle>& particles() const;
    const std::map<std::string, std::vector<std::string>>& dataFiles() const;

    // ---- 权重：所有权在本对象；返回裸指针视图（供既有 kernel 接口使用）----
    // 约定：build() 后这三个向量的长度恒等于 nGpus()；某卡无权重时该槽为 nullptr
    // （Σw 按事件数计，与 EventCounts 的既有语义一致）。
    const std::vector<double*>& dataWeights() const;
    const std::vector<double*>& phspWeights() const;
    const std::vector<double*>& bkgWeights() const;

    // ---- 样本侧积分常量（构造时按原归属顺序算好）----
    // dataTotalWeight = Σ data 权重（无权重卡按事件数计）；
    // bkgIntegral     = Σ bkg 权重（无权重卡按事件数计）；
    // phspTotalWeight = phsp 原始 Σw（**不做** W_total<=0 → 1 的 legacy 截断；
    //                   需要该归一化的调用方按原逻辑 `if (W <= 0) W = 1`）。
    double dataTotalWeight() const;
    double phspTotalWeight() const;
    double bkgIntegral() const;

    // 生命周期：由 analysis::release() 调用；幂等；遵守“上下文已销毁则只 disarm”。
    // 成功后所有只读访问器返回空/0，released() 为 true；同时推进生命周期令牌
    // generation，使已绑定的 FitSnapshot::events() 立即失效（报 released）。
    void release();
    bool released() const;

private:
    friend class EventDataBuilder;
    friend class FitSnapshot;
    struct Impl;

    // 生命周期令牌视图（仅 FitSnapshot 使用；不进入公共 API）：返回 Impl 所持令牌
    // 的弱引用；对象已 move 走/已释放后令牌按 EventDataEpoch 规则过期或推进。
    std::weak_ptr<const EventDataEpoch> lifecycleToken() const noexcept;

    std::unique_ptr<Impl> impl_;
};

// 唯一构造入口：把读取/分卡/权重接管/offset 计算/Σw 计算收在一处，
// analysis::initialize 只负责传入已读好的 momenta 与权重指针。
// 约定：
//   * setLayout()/setMomenta() 必须调用；setWeights() 可选（空 = 无权重）；
//   * setWeights() 调用即接管所有权；build() 成功后所有权转移给 EventData；
//   * build() 失败或 builder 析构时，已接管但未转移的权重指针由 builder 释放；
//   * build() 只能成功调用一次（之后 builder 不再拥有可复用输入）。
class EventDataBuilder {
public:
    explicit EventDataBuilder(const ConfigParser& config);
    ~EventDataBuilder();
    EventDataBuilder(const EventDataBuilder&) = delete;
    EventDataBuilder& operator=(const EventDataBuilder&) = delete;
    EventDataBuilder(EventDataBuilder&&) noexcept;
    EventDataBuilder& operator=(EventDataBuilder&&) noexcept;

    // geometry + 每卡各类事件数（events[gpu] = {nPhsp, nData, nBkg, ...}）。
    EventDataBuilder& setLayout(AmplitudeLayout geometry,
                                std::vector<std::vector<int>> events);
    // 每卡四动量（含 phsp 全样本；流式模式下仍保留完整表供四动量索引/流式 Gram）。
    EventDataBuilder& setMomenta(EventData::Vp4All momenta);
    // 接管设备权重指针所有权；传入空 vector 表示该类无权重（Σw 按事件数计）。
    // 三个 vector 若非空，长度必须等于 n_gpus（在 build() 校验）。
    EventDataBuilder& setWeights(std::vector<double*> data,
                                 std::vector<double*> phsp,
                                 std::vector<double*> bkg);
    // 校验维度/布局、计算 offsets 与 Σw，转移权重所有权；失败抛
    // std::invalid_argument（输入不一致）或分配失败的原异常，且不泄漏已接管权重。
    EventData build();

private:
    void releaseOwnedWeights() noexcept;

    std::vector<std::string> data_order_;
    std::vector<Particle> particles_;
    std::map<std::string, std::vector<std::string>> data_files_;

    AmplitudeLayout geometry_;
    std::vector<std::vector<int>> events_;
    bool has_layout_ = false;
    EventData::Vp4All momenta_;
    bool has_momenta_ = false;

    std::vector<double*> data_weights_;
    std::vector<double*> phsp_weights_;
    std::vector<double*> bkg_weights_;
    bool built_ = false;
};

}  // namespace ctpwa
