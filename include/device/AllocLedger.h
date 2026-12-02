// include/device/AllocLedger.h — 设备分配的运行时台账（泄漏监测）
//
// 为什么需要它：
//   小统计量的测试根本查不出"每次调用漏几个小分配"这类问题——一次只漏 8 字节，
//   而 `cudaMemGetInfo` 的噪声是 MB 级。但 CTPWA 面向大统计量分波：一次 Hessian
//   要跑成百上千个事件窗口 × block × GPU，漏一处就乘以这些倍数，几次调用后就是
//   持续的显存碎片与 OOM。
//
// 做法：在**链接期**把本 .so 内所有 `cudaMalloc`/`cudaFree` 引用重定向到
// `__wrap_*`（setup.py 的 `-Wl,--wrap=`），不管调用散在多少文件里（当前 179/198 处）
// 都会记账。测试只比较"调用前后的存活分配数"，**与泄漏字节数无关**，
// 所以 8 字节的泄漏也能稳定抓住。
//
// 开销：关闭时是一次原子读 + 分支（纳秒级）。
#pragma once

#include <cstdint>

namespace ctpwa {
namespace ledger {

struct Snapshot {
    int64_t live_count = 0;    // 未释放的分配个数 ← 泄漏判据
    int64_t alloc_bytes = 0;   // 累计分配字节（诊断用，不参与判据）
    int64_t total_allocs = 0;
    int64_t total_frees = 0;
};

void setEnabled(bool on);
bool enabled();
Snapshot snapshot();
void reset();

// 供 __wrap_* 使用（内部接口）
void noteAlloc(int64_t bytes);
void noteFree();

}  // namespace ledger
}  // namespace ctpwa
