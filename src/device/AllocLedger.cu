// src/device/AllocLedger.cu — 见 include/device/AllocLedger.h
//
// 为什么用**编译期改名**而不是链接期 `--wrap=`：
// 实测 `-Wl,--wrap=cudaMalloc` 对本扩展里 nvcc 编出来的 TU 无效
// （getIntensity 里每卡都有 cudaMalloc，台账却一次都没记到），
// 于是改成在 setup.py 里给 CUDA 扩展统一加
//   -DcudaMalloc=ctpwa_wrapped_cudaMalloc -DcudaFree=ctpwa_wrapped_cudaFree
// 这样所有 TU（gcc / nvcc）都走同一个记账入口。
#include <AllocLedger.h>

#include <atomic>

#ifdef CTPWA_BACKEND_CUDA
// 本文件是**记账实现**，必须在包含 CUDA 头之前把改名宏撤掉，否则
// cuda_device_runtime_api.h 里的 device 版 cudaMalloc 也会被改名，
// 与我们这里的 host 定义撞车（实测 error: has already been defined）。
#undef cudaMalloc
#undef cudaFree
// nvcc 会在源文件前自动包含 cuda_runtime.h（那时宏还在，声明已被改名），
// 因此这里自己声明**真身**，供“记账后转发”使用。
extern "C" cudaError_t cudaMalloc(void** devPtr, size_t size);
extern "C" cudaError_t cudaFree(void* devPtr);
#endif

namespace ctpwa {
namespace ledger {

namespace {
std::atomic<bool> g_on{false};
std::atomic<int64_t> g_live{0};
std::atomic<int64_t> g_bytes{0};
std::atomic<int64_t> g_allocs{0};
std::atomic<int64_t> g_frees{0};
}  // namespace

void setEnabled(bool on) { g_on.store(on, std::memory_order_relaxed); }
bool enabled() { return g_on.load(std::memory_order_relaxed); }

Snapshot snapshot()
{
    Snapshot s;
    s.live_count = g_live.load(std::memory_order_relaxed);
    s.alloc_bytes = g_bytes.load(std::memory_order_relaxed);
    s.total_allocs = g_allocs.load(std::memory_order_relaxed);
    s.total_frees = g_frees.load(std::memory_order_relaxed);
    return s;
}

void reset()
{
    g_live.store(0);
    g_bytes.store(0);
    g_allocs.store(0);
    g_frees.store(0);
}

void noteAlloc(int64_t bytes)
{
    g_live.fetch_add(1, std::memory_order_relaxed);
    g_bytes.fetch_add(bytes, std::memory_order_relaxed);
    g_allocs.fetch_add(1, std::memory_order_relaxed);
}

void noteFree()
{
    g_live.fetch_sub(1, std::memory_order_relaxed);
    g_frees.fetch_add(1, std::memory_order_relaxed);
}

}  // namespace ledger
}  // namespace ctpwa

#ifdef CTPWA_BACKEND_CUDA
extern "C" cudaError_t ctpwa_wrapped_cudaMalloc_raw(void** devPtr, size_t size)
{
    const cudaError_t e = cudaMalloc(devPtr, size);
    if (e == cudaSuccess && ctpwa::ledger::enabled())
        ctpwa::ledger::noteAlloc(static_cast<int64_t>(size));
    return e;
}

extern "C" cudaError_t ctpwa_wrapped_cudaFree_raw(void* devPtr)
{
    const cudaError_t e = cudaFree(devPtr);
    if (e == cudaSuccess && devPtr != nullptr && ctpwa::ledger::enabled())
        ctpwa::ledger::noteFree();
    return e;
}
#endif
