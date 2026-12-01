// include/fit/EventCounts.h — 跨卡事件计数（纯 host，阶段 4.3）
//
// "所有卡的 phsp/data/bkg 各多少事件"原来散在 `analysis` 的多个方法里，每处都写
// 一遍 per-GPU 循环。抽成自由函数后，`analysis` 只调一次，多卡循环不再出现在 app 层。
//
// 注意：本文件的实现**不碰设备**（只读事件布局），可以脱离 GPU 单测。
#pragma once

#include <vector>

namespace ctpwa {

struct EventCounts {
    int phsp = 0;
    int data = 0;
    int bkg = 0;
    int n_gpus = 0;
    int total() const { return phsp + data + bkg; }
};

// events[gpu] = {nPhsp, nData, nBkg, ...}
EventCounts countEvents(const std::vector<std::vector<int>>& events);

// phsp 总权重（Σ_w）：有 per-GPU 权重时逐卡 reduce，否则用事件数。
// 这是**跨卡归约**，原来写在 analysis 里；下沉后 app 层不再出现该 per-GPU 循环。
double totalPhspWeight(const std::vector<std::vector<int>>& events,
                       const std::vector<double*>& phsp_weights);

// 任意一类样本（slot: 0=phsp, 1=data, 2=bkg）的 Σw。
// 某卡没有权重时按该卡事件数计——与原实现一致（无权重 = 每条 1.0）。
double totalWeightSum(const std::vector<std::vector<int>>& events,
                      const std::vector<double*>& weights, int slot);

// 各卡都没有权重数组时的占位（全 nullptr）+ 对应的 Σw（= 事件数之和）。
std::vector<double*> absentWeights(std::size_t n_gpus);

// 每卡"常驻事件数"：phsp 流式模式下 phsp 不驻留，只统计 data/bkg。
// 显存预检与临时 buffer 上界都用它（原来写在 Initialize 里）。
std::vector<int> residentEventsPerGpu(const std::vector<std::vector<int>>& events,
                                      bool phsp_streamed);

}  // namespace ctpwa
