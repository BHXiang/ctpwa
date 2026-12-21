// include/device/AllocLedger.h — 设备分配的运行时台账（泄漏监测 + 真实存活字节观测）
//
// 为什么需要它：
//   小统计量的测试根本查不出"每次调用漏几个小分配"这类问题——一次只漏 8 字节，
//   而 `cudaMemGetInfo` 的噪声是 MB 级。但 CTPWA 面向大统计量分波：一次 Hessian
//   要跑成百上千个事件窗口 × block × GPU，漏一处就乘以这些倍数，几次调用后就是
//   持续的显存碎片与 OOM。
//
// 做法（两条记账入口，共用同一份实现）：
//   * CPU 后端：`src/device/Backend.cpp` 的 `ctpwa::alloc`/`dealloc` 是所有设备缓冲
//     的唯一出口（`cudaMalloc` 的 CPU shim 也转发到它）。分配成功后按指针登记字节，
//     释放前注销——所以**没有 GPU 的 CPU 构建上也是真实分配台账**，可直接独立观测
//     实际峰值与泄漏（含 getAmps/scan/Hessian/写出/batch API 等）。
//   * CUDA 后端：仅在 `CTPWA_ALLOC_LEDGER=1` 构建时，`include/device/AllocWrap.h`
//     把 `cudaMalloc`/`cudaFree` 编译期改名为带记账的包装（见 setup.py），覆盖所有
//     TU（含 nvcc 编的 TU）。**默认 CUDA 构建不开**：此时本台账不跟踪任何 cudaMalloc，
//     `live_count`/`live_bytes`/`peak_live_bytes` 恒为 0（见 setup.py 的说明）。
//
// 记账内容（按指针 map 记账，才能算存活字节）：
//   * `live_count` / `live_bytes`：当前尚未释放的分配个数 / 字节数；
//   * `peak_live_bytes`：自上次 reset 以来 `live_bytes` 的最大值（真实同时存活峰值）；
//   * `alloc_bytes` / `total_allocs` / `total_frees`：累计分配字节 / 分配次数 /
//     已登记的释放次数（保持旧语义，供诊断与既有泄漏测试使用）。
//
// 语义约定：
//   * `noteAlloc(ptr, bytes)` 登记指针→字节；`noteFree(ptr)` 只注销已登记指针。
//     `reset()` 之后才释放 reset 前分配的指针、或释放从未登记过的指针，都属于
//     "未知 free"：直接忽略，**不会**把 `live_count`/`live_bytes` 减成负值。
//   * 线程安全：内部 mutex 保护存活指针 map 与计数器；`snapshot()` 返回一致快照。
//   * 关闭时快路径：`setEnabled(false)` 后 `noteAlloc`/`noteFree` 只做一次原子读 + 分支
//     （不取锁、不触碰 map）。
//   * 进程级单例状态（所有 analysis 实例共享同一台账）；`reset()` 清空 map、全部计数与峰值。
//   * 注意：torch 张量不走 `ctpwa::alloc`，故不计入本台账；这里只统计 CTPWA 自己
//     分配的设备缓冲（DevBuffer / MultiGpuStorage / 裸 cudaMalloc 等）。
#pragma once

#include <cstdint>

namespace ctpwa {
namespace ledger {

struct Snapshot {
    int64_t live_count = 0;       // 未释放的分配个数 ← 泄漏判据
    int64_t live_bytes = 0;       // 未释放分配的字节数（存活指针 map 之和）
    int64_t peak_live_bytes = 0;  // 自上次 reset 起 live_bytes 的峰值
    int64_t alloc_bytes = 0;      // 累计分配字节（诊断用，不参与判据）
    int64_t total_allocs = 0;
    int64_t total_frees = 0;
};

void setEnabled(bool on);
bool enabled();
Snapshot snapshot();
void reset();

// 供分配/释放出口使用（内部接口：CPU Backend 的 alloc/dealloc 与 CUDA wrapper）。
// `ptr == nullptr` 不记；未知指针的 free 忽略；字节数统一按实参登记。
void noteAlloc(void* ptr, int64_t bytes);
void noteFree(void* ptr);

}  // namespace ledger
}  // namespace ctpwa
