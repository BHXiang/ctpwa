// include/app/EventLayout.h — 事件划分与每卡偏移（阶段 4.1 分组）
//
// 这三样东西总是一起用：`events[gpu] = {nPhsp, nData, nBkg}` 定义每类事件的个数，
// 而 `events_offsets_` 与 `amp_offsets_` 是它们在各卡驻留表里的起点/终点。
// 以前它们散在 `analysis` 里，改一处忘了另一处就会读到错位的数据。
//
// 现在它们同属一个结构体：想拿到"某卡的数据段起点"只需一个对象。
#pragma once

#include <vector>

namespace ctpwa {

struct EventLayout {
    // 每卡的事件数：events[gpu] = {nPhsp, nData, nBkg, ...}
    std::vector<std::vector<int>> events;
    // 每卡的事件偏移：events_offsets[gpu] = {phsp 起点, data 个数, data+bkg 个数}
    std::vector<std::vector<int>> events_offsets;
    // 每卡的振幅偏移（元素数，不是事件数）
    std::vector<std::vector<int>> amp_offsets;
    // GPU 张数（= events.size()，单列出来是为了避免到处 .size() 强转）
    int n_gpus = 1;

    // 快照/恢复：writeResult 的流式分支与 Initialize 的临时改段都需要，
    // 以前是手写 saved_ev/saved_amp 两行——漏一个就是错位（见 §5.3 约束 3）。
    struct Snapshot {
        std::vector<std::vector<int>> events_offsets;
        std::vector<std::vector<int>> amp_offsets;
    };
    Snapshot save() const { return Snapshot{events_offsets, amp_offsets}; }
    void restore(const Snapshot& s) { events_offsets = s.events_offsets; amp_offsets = s.amp_offsets; }
};

}  // namespace ctpwa
