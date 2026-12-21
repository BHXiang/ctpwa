// include/app/FitState.h — 运行期拟合状态（阶段 4.1 分组；M2/2B 收敛）
//
// M2 / Phase 2B 后，本结构只保留**只读/兼容显示**的拟合状态字段：
//   * 当前 θ / 常驻 A / phsp Gram / 版本与就绪标志 → AnalysisState（唯一同步协议）；
//   * 四动量 / 权重 / Σw / resident 布局 → EventData；
//   * 精度/存储档位是构造期冻结的不可变 traits（EventData::AmplitudeLayout /
//     运行期 RuntimeSpec），`prec_mode` 仅作兼容显示/诊断保留；
//   * `theta` 字段已删除：不再存在第二份 θ 真相（旧 fit_state_.theta 的职责归
//     AnalysisState::theta()/thetaHost()）。
#pragma once

#include <PrecCpx.h>      // PrecMode

namespace ctpwa {

struct FitState {
    // 运行期精度档：Float=全 float，Hybrid=A 存 float2，Double=全 double。
    // 构造期由 config 决定，运行期只读（兼容显示字段；权威档位在 runtime 的
    // ResolvedRuntimeSpec / EventData 的 AmplitudeLayout::float_amps）。
    PrecMode prec_mode = PrecMode::Double;

    bool initialized = false;

    // 0 = 耦合(vspace)，1 = 直接振幅。frozen 版记录构造期的值，用来拒绝运行期改参数化。
    int fit_mode = 0;
    int frozen_fit_mode = 0;
};

}  // namespace ctpwa
