// include/fit/PhspGramBuild.h — 构造期的 B̄ 构建（阶段 4.3 收尾）
//
// `analysis::initialize` 里有两段几乎重复的代码：phsp 流式模式下按块重建、以及
// phsp 常驻模式下按块重建。两者都是"每卡取一段振幅 → 上转/缩放 → CGEMM → 跨卡
// axpy 到主卡的 B̄"，只是数据来源不同。
//
// 把它们收进本模块之后：`analysis` 只负责准备输入并调用，per-GPU 循环不再出现在 app 层。
//
// ⚠ **仅单卡验证**：本机只有 1 张卡，P2P 归并（gpu != primary 的分支）在这里跑不到。
#pragma once

#include <ComplexType.h>
#include <DevBuffer.h>
#include <MultiGpuStorage.h>

#include <functional>
#include <map>
#include <string>
#include <vector>

namespace ctpwa {

struct PhspGramBuildCtx {
    // 每卡的 phsp 事件数（= layout.events[gpu][0]）与维度
    const std::vector<std::vector<int>>* events = nullptr;
    int n_amplitudes = 0;
    int n_polar = 0;
    int primary_dev = 0;
    bool float_amps = false;
    double W_total = 1.0;

    const std::vector<double*>* phsp_weights = nullptr;

    // 驻留模式：常驻振幅表（每卡一块）；流式模式：留空
    const MultiGpuStorage<ctComplex>* d_all_amplitudes = nullptr;

    // 输出：B̄（ctComplex 版）在主卡累加
    DevBuffer<ctComplex>* d_phsp_matrix = nullptr;

    // 每卡每批需要多少事件（依赖空闲显存，由调用方提供）
    std::function<int()> batch_events;
};

// 常驻模式：从 d_all_amplitudes 的 phsp 段按块重建 B̄。
void buildPhspGramResident(const PhspGramBuildCtx& ctx);

}  // namespace ctpwa
