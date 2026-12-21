// src/device/AllocLedger.cu — 见 include/device/AllocLedger.h
//
// 两条记账入口共用本文件的实现：
//   * CPU 后端：Backend.cpp 的 ctpwa::alloc/dealloc 直接调用 noteAlloc/noteFree；
//   * CUDA 后端：CTPWA_ALLOC_LEDGER=1 时，AllocWrap.h 在编译期把 cudaMalloc/
//     cudaFree 改名为 ctpwa_wrapped_cudaMalloc/cudaFree（见 setup.py），由本文件
//     底部的 raw 包装转发真身并按指针记账。
//
// 为什么 CUDA 用**编译期改名**而不是链接期 `--wrap=`：
// 实测 `-Wl,--wrap=cudaMalloc` 对本扩展里 nvcc 编出来的 TU 无效
// （getIntensity 里每卡都有 cudaMalloc，台账却一次都没记到），
// 于是改成在 setup.py 里给 CUDA 扩展统一加
//   -DcudaMalloc=ctpwa_wrapped_cudaMalloc -DcudaFree=ctpwa_wrapped_cudaFree
// 这样所有 TU（gcc / nvcc）都走同一个记账入口。
#include <AllocLedger.h>

#include <atomic>
#include <mutex>
#include <unordered_map>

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

// 关闭时快路径：单次原子读 + 分支（不取锁、不触碰 map）。
std::atomic<bool> g_on{false};

struct State {
    std::mutex mu;
    std::unordered_map<void*, int64_t> live;  // 存活指针 → 分配字节
    int64_t live_count = 0;
    int64_t live_bytes = 0;
    int64_t peak_live_bytes = 0;
    int64_t alloc_bytes = 0;
    int64_t total_allocs = 0;
    int64_t total_frees = 0;
};

// 故意用不析构的进程级单例：设备缓冲可能在其它静态对象析构期间才释放，
// 不能让台账先于它们销毁（避免 static destruction order fiasco）。
State& state()
{
    static State* s = new State();
    return *s;
}

}  // namespace

void setEnabled(bool on) { g_on.store(on, std::memory_order_relaxed); }
bool enabled() { return g_on.load(std::memory_order_relaxed); }

Snapshot snapshot()
{
    State& st = state();
    std::lock_guard<std::mutex> lock(st.mu);
    Snapshot s;
    s.live_count = st.live_count;
    s.live_bytes = st.live_bytes;
    s.peak_live_bytes = st.peak_live_bytes;
    s.alloc_bytes = st.alloc_bytes;
    s.total_allocs = st.total_allocs;
    s.total_frees = st.total_frees;
    return s;
}

void reset()
{
    State& st = state();
    std::lock_guard<std::mutex> lock(st.mu);
    st.live.clear();
    st.live_count = 0;
    st.live_bytes = 0;
    st.peak_live_bytes = 0;
    st.alloc_bytes = 0;
    st.total_allocs = 0;
    st.total_frees = 0;
}

void noteAlloc(void* ptr, int64_t bytes)
{
    if (!g_on.load(std::memory_order_relaxed))
        return;  // 关闭时零开销快路径
    if (ptr == nullptr)
        return;
    if (bytes < 0)
        bytes = 0;
    State& st = state();
    std::lock_guard<std::mutex> lock(st.mu);
    try {
        auto it = st.live.find(ptr);
        if (it == st.live.end()) {
            st.live.emplace(ptr, bytes);
            st.live_count += 1;
            st.live_bytes += bytes;
        } else {
            // 同一地址未注销即再次登记（如分配器复用 / 调用方重复记账）：
            // 以新字节替换旧值，保持 live_count == map.size()、live_bytes == map 字节和。
            st.live_bytes += bytes - it->second;
            it->second = bytes;
        }
    } catch (...) {
        // 记账 map 扩容失败不应破坏分配本身：忽略本次登记（分配仍返回给调用方）。
        return;
    }
    if (st.live_bytes > st.peak_live_bytes)
        st.peak_live_bytes = st.live_bytes;
    st.alloc_bytes += bytes;
    st.total_allocs += 1;
}

void noteFree(void* ptr)
{
    if (!g_on.load(std::memory_order_relaxed))
        return;  // 关闭时零开销快路径
    if (ptr == nullptr)
        return;
    State& st = state();
    std::lock_guard<std::mutex> lock(st.mu);
    auto it = st.live.find(ptr);
    if (it == st.live.end())
        return;  // 未知/重置前的分配：忽略，不减少任何计数（避免负值）
    st.live_bytes -= it->second;
    if (st.live_bytes < 0)
        st.live_bytes = 0;  // 防御不变量：live_bytes 永不为负
    st.live.erase(it);
    st.live_count -= 1;
    if (st.live_count < 0)
        st.live_count = 0;  // 防御不变量：live_count 永不为负
    st.total_frees += 1;
}

}  // namespace ledger
}  // namespace ctpwa

#ifdef CTPWA_BACKEND_CUDA
extern "C" cudaError_t ctpwa_wrapped_cudaMalloc_raw(void** devPtr, size_t size)
{
    const cudaError_t e = cudaMalloc(devPtr, size);
    // 成功且返回非空指针才记（与 CPU 后端 alloc 语义一致）；enabled 判定在 noteAlloc 内。
    if (e == cudaSuccess && devPtr != nullptr && *devPtr != nullptr)
        ctpwa::ledger::noteAlloc(*devPtr, static_cast<int64_t>(size));
    return e;
}

extern "C" cudaError_t ctpwa_wrapped_cudaFree_raw(void* devPtr)
{
    const cudaError_t e = cudaFree(devPtr);
    // 保持原语义：仅在 cudaFree 成功且非空时注销（失败不记账）。
    if (e == cudaSuccess && devPtr != nullptr)
        ctpwa::ledger::noteFree(devPtr);
    return e;
}
#endif
