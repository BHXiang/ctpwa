// include/app/FitState.h — 运行期拟合状态（阶段 4.1 分组）
//
// 与"模型的常驻数据"（EventLayout / AmplitudeStore）不同，这里是**这次拟合处于什么状态**：
// θ、参数化模式、精度档、是否初始化完成。它们会被 writeResult / matrixErrors 临时改，
// 出函数必须还原——所以集中在一个对象里，快照/恢复才有一处可依。
#pragma once

#include <PrecCpx.h>      // PrecMode

#include <torch/extension.h>

namespace ctpwa {

struct FitState {
    // 当前自由共振态参数（设备张量）。真值积分（份额/效率/矩阵/writeResult 原始矩阵）
    // 从这里取 θ —— 那条路径重建振幅不读驻留表，必须显式带上。
    torch::Tensor theta;

    // 运行期精度档：Float=全 float，Hybrid=A 存 float2，Double=全 double。
    // 构造期由 config 决定，运行期只读。
    PrecMode prec_mode = PrecMode::Double;

    bool initialized = false;

    // 0 = 耦合(vspace)，1 = 直接振幅。frozen 版记录构造期的值，用来拒绝运行期改参数化。
    int fit_mode = 0;
    int frozen_fit_mode = 0;
};

}  // namespace ctpwa
