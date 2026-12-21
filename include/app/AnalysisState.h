// include/app/AnalysisState.h — 拟合运行期状态（θ / 常驻 A / Gram + 两级同步）
//
// 职责（doc/architecture-m2-phase2b-design.md §3.3；ARCHITECTURE_REFACTOR_PLAN.md
// §3.3.5 / §5 Phase 2B）：
//   * 只拥有当前 θ、常驻振幅缓存（AmplitudeCache）、phsp Gram 缓存（GramCache）以及
//     版本/就绪标志；不拥有数据、权重、四动量、模型、workspace 或 Gram 尺寸公式；
//   * 通过注入的 FitAmplitudeOps 调用 runtime/Gram 构建器，自身不直接启动 CUDA
//     kernel、不分配设备缓冲（便于 host-only 单测，也避免状态层变成第二个设备管理层）；
//   * 同步分两级：ensureAmplitudes() 是 A（及 nθ>0 时的 ∂A/∂θ 表）的唯一更新入口；
//     ensureGram() 是 Gram 的唯一更新入口。free-θ NLL 走 ensureAmplitudes 而不触发
//     Gram 重建，保留现有 NLL 热路径工作量；
//   * FitSnapshot 是调用作用域内的只读版本视图，由 snapshot() 产生；state 本身
//     不被 Writer/公共 API 持有；本头不绑定 pybind（D5）。
//
// 版本/失效规则（与设计 §3.3 表逐项一致）：
//   事件                                   theta_ver  amp_ver  gram_ver  epoch  ready
//   ---------------------------------------------------------------------------------
//   adoptCaches（A/Gram 已物化，初始 θ）        1         1        1        1    θ/A/G ready; df=(nθ==0)
//   ensureAmplitudes(nθ>0, 成功)               +1        +1        不变      +1    amp/df ready; gram_ready=false
//   ensureAmplitudes(nθ==0, 已就绪)            不变      不变      不变      不变   不变（返回 false）
//   ensureAmplitudes(nθ==0, 失效后重算成功)     不变      +1        不变      +1    amp/df ready; gram_ready=false
//   ensureAmplitudes 输入校验失败               不变      不变      不变      不变   不变（抛 invalid_argument）
//   ensureAmplitudes ops 抛错                   不变      +1        +1       +1    全部 false；后续可重新 ensure
//   ensureGram（已就绪）                        不变      不变      不变      不变   不变
//   ensureGram（重建成功）                      不变      不变      +1       +1    gram_ready=true
//   ensureGram 抛错 / 前置 A 无效               不变      不变*      +1       +1    gram_ready=false（A 无效则清全部）
//   invalidateAll / release                    +1        +1        +1       +1    全部 false
//   ---------------------------------------------------------------------------------
//   （* 前置 A 无效时 amp_version 不变；仅清标志，版本号按上表推进）
//
// 异常与恢复语义：
//   * 输入校验（dtype/dim/numel）在调用 ops 之前完成；失败时旧状态完全不变；
//     设备位置由 analysis wrapper / ops 校验（本层只校验 dtype/dim/numel）；
//   * ops 抛错后不尝试回滚旧的大型缓存：state 立即标记失效（epoch++、对应版本++、
//     ready 标志清 false 并清 θ host 缓存），异常原样 rethrow；下一次 ensure 可在
//     原缓存存储上重建；
//   * invalidateAll() 使全部内容失效并推进 epoch/版本，但保留 ops 与已分配缓存，
//     以便后续 ensureAmplitudes()/ensureGram() 原地恢复；彻底释放请用 release()；
//   * release() 幂等；设备上下文已销毁时对缓存只 disarm（不 cudaFree），与
//     DevBuffer::disarm / analysis::release 约定一致；
//   * 非线程安全；不跨异步任务；FitSnapshot 不得保存到长期对象或 std::function。
#pragma once

#include <ComplexType.h>
#include <DevBuffer.h>
#include <MultiGpuStorage.h>
#include <torch/types.h>

#include <cstdint>
#include <functional>
#include <memory>
#include <stdexcept>
#include <vector>

namespace ctpwa {

class EventData;
class FitSnapshot;
struct StateEpoch;   // opaque token：state 拥有 shared_ptr，FitSnapshot 持 weak_ptr

// 常驻 A 缓存：state 拥有存储；runtime 通过 ops 写入，不共享给其它消费者。
struct AmplitudeCache {
    MultiGpuStorage<ctComplex> d_all_amplitudes;   // 每卡 A 表（float2 时按字节解释）
    int n_amplitudes = 0;
    int n_polar = 0;
    bool float_amps = false;
    bool phsp_freed = false;
};

// phsp Gram 缓存：state 拥有；d_phsp_matrix_double 仅流式模式非空。
struct GramCache {
    DevBuffer<ctComplex> d_phsp_matrix;
    DevBuffer<cuDoubleComplex> d_phsp_matrix_double;
};

// 2B 注入点（runtime/Gram 构建器在 analysis 装配；state 不反射/不直接调 CUDA API）。
struct FitAmplitudeOps {
    // theta_dev: [n_theta] float64；n_theta==0 时可传空/undefined 张量（state 会传
    // 已定义的空 float64 张量）。写 state 拥有的 AmplitudeCache（A 与运行时内部
    // ∂A/∂θ 表须对应同一 θ）。不得修改 AnalysisState 的版本/标志；抛异常由 state
    // 统一做失效处理。允许在 out 缓存为空时按几何重新分配其存储。
    std::function<void(const torch::Tensor& theta_dev, AmplitudeCache& out)> recompute_resident;
    // 用当前 AmplitudeCache 重建 Gram；写 state 拥有的 GramCache。数据侧样本权重
    // 由注入实现自行持有（state 不接触数据/权重）。抛异常由 state 统一失效处理。
    // phsp_freed 模式下流式 Gram 不能在运行期从常驻 A 重建，可留空（ensureGram
    // 会在调用前按 phsp_freed 规则报错）；非流式模式必须提供。
    std::function<void(const AmplitudeCache& amps, GramCache& out)> rebuild_gram;
    // 自由 θ 个数（= 参数计划 theta 槽数）；n_theta==0 时不调用设备重算即可就绪。
    int n_theta = 0;
};

class AnalysisState {
public:
    AnalysisState();
    ~AnalysisState();
    AnalysisState(const AnalysisState&) = delete;
    AnalysisState& operator=(const AnalysisState&) = delete;
    AnalysisState(AnalysisState&&) = delete;
    AnalysisState& operator=(AnalysisState&&) = delete;

    // analysis::initialize 在 A/Gram 已经物化完成后调用，接管缓存并登记初始 θ。
    // 初始：theta_version=amp_version=gram_version=epoch=1；
    //       theta_valid=amp_ready=gram_ready=true；df_ready=(n_theta==0)。
    // 输入校验失败抛 std::invalid_argument（状态不变）；已 adopt 或已 release 抛
    // std::logic_error。initial_theta_dev：n_theta>0 时必须为 float64[1,n_theta]；
    // n_theta==0 时可为 undefined 或空 float64 张量。ops.recompute_resident 必须非空；
    // ops.rebuild_gram 在非流式模式下必须非空（phsp_freed 模式可留空，见上）。
    void adoptCaches(AmplitudeCache amps, GramCache gram,
                     torch::Tensor initial_theta_dev, FitAmplitudeOps ops);

    bool initialized() const;    // 已 adopt 且未 release（失效后仍可 ensure 恢复）
    // nTheta()/hasFreeTheta() 反映 adopt 时的 ops.n_theta 静态规格；release 后仍保留
    // 该值（但 initialized()==false，其余访问器均抛 std::logic_error）。
    bool hasFreeTheta() const;
    int nTheta() const;

    // ---------- 两级同步 ----------
    // n_theta==0：若 amp_ready/df_ready 则 no-op（返回 false）；失效时调用 ops 以空 θ
    //             重新物化 A。
    // n_theta>0 ：输入校验通过后保守地调用 ops.recompute_resident（不在 NLL 热路径做
    //             逐轮 D2H 比较；工作量与现状一致）。成功后更新记录 θ/θ_host 缓存、
    //             theta_version++/amp_version++/epoch++、gram_ready=false、
    //             amp_ready=df_ready=true。失败则缓存标记不可用、amp_version++/
    //             gram_version++/epoch++、清全部 ready、rethrow。
    // 返回 true 表示 A 被重算。输入校验失败抛 std::invalid_argument 且状态不变。
    // theta_dev 是自由 θ 尾段 [n_theta]（不是完整 params 向量）；完整参数向量的
    // 长度/dtype/设备校验由 analysis wrapper 在调用本函数前完成。
    bool ensureAmplitudes(const torch::Tensor& theta_dev);

    // 仅当 gram_ready==false 才重建；成功后 gram_version++/epoch++/gram_ready=true。
    //   * 前置 A 无效：清全部 ready/θ 缓存、gram_version++/epoch++，抛 std::logic_error；
    //   * phsp_freed 且 gram 不 ready：流式 Gram 只能在构造期从 phsp 批重建，不能从
    //     常驻 A 重建；保留 A/θ 有效，gram_version++/epoch++，抛 std::logic_error。
    //   已就绪时为 no-op（不推进版本/epoch）。
    void ensureGram();

    // ---------- 只读访问（检查 ready/valid；不满足抛 std::logic_error） ----------
    const torch::Tensor& theta() const;
    const std::vector<double>& thetaHost() const;   // lazy D2H；禁止在 NLL 热路径调用
    const AmplitudeCache& amplitudes() const;
    const GramCache& gram() const;
    bool thetaValid() const;
    bool amplitudesValid() const;
    bool derivativesValid() const;
    bool gramValid() const;

    // 版本号：用于 FitSnapshot 检查与状态测试。版本号/epoch 单调递增、不清零；
    // release/invalidateAll 也各推进 +1（旧 FitSnapshot 因此失效）。
    uint64_t epoch() const;
    uint64_t thetaVersion() const;
    uint64_t amplitudeVersion() const;
    uint64_t gramVersion() const;

    // 调用作用域只读视图；不拥有/不复制 A/Gram/EventData；仅 analysis 同步调用栈使用。
    // 前置：state 已 adopt 且未 release、存在有效 θ、events 未 release；否则抛
    // std::logic_error（events 已 release 抛 std::invalid_argument）。允许 gram 尚未
    // 就绪（如带显式 Hessian 的份额快速路径），此时 snapshot.gram() 访问器报错。
    FitSnapshot snapshot(const EventData& events) const;

    // 显式失效/释放：invalidateAll 推进 epoch/全部版本并清标志/θ 缓存，但保留 ops 与
    // 已分配缓存以便原地 recovery；release 额外释放缓存与 ops 且幂等（退出期上下文
    // 失效时只 disarm）。两者都使旧 FitSnapshot 失效。
    void invalidateAll();
    void release();

private:
    friend class FitSnapshot;
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace ctpwa
