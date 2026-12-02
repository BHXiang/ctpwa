// include/device/AllocWrap.h — 分配台账的编译期改名入口（仅 CUDA 扩展使用）
//
// 通过编译器 `-include`（nvcc 用 `--pre-include`）**强制**加在每个 TU 的最前面，
// 于是所有 `cudaMalloc`/`cudaFree` 调用都变成记账版本 —— 不管它写在 gcc 还是
// nvcc 编的 TU 里（链接期 `-Wl,--wrap=` 对 nvcc 编出来的 TU 无效，实测过）。
//
// 为什么不用 `-DcudaMalloc=...`：nvcc 会在源文件前自动包含 cuda_runtime.h，
// 那时 `-D` 宏已经生效，`cuda_device_runtime_api.h` 里的 device 版 cudaMalloc
// 会被一起改名，与记账实现撞车（error: has already been defined）。
// 强制包含发生在自动包含**之后**，正好避开这个坑。
#pragma once

#ifdef CTPWA_ALLOC_LEDGER
#include <cuda_runtime.h>

// 记账实现（src/device/AllocLedger.cu）
extern "C" cudaError_t ctpwa_wrapped_cudaMalloc_raw(void** devPtr, size_t size);
extern "C" cudaError_t ctpwa_wrapped_cudaFree_raw(void* devPtr);

// 保持 cudaMalloc 的“模板 + 任意指针类型”语义，否则 `cudaMalloc(&int_ptr, n)`
// 这类现有调用会编不过（实测 AmpGen.cu 有 3 处 int**、1 处 complex<double>**）。
template <typename T>
inline cudaError_t ctpwa_wrapped_cudaMalloc(T** devPtr, size_t size)
{
    return ctpwa_wrapped_cudaMalloc_raw(reinterpret_cast<void**>(devPtr), size);
}

inline cudaError_t ctpwa_wrapped_cudaFree(void* devPtr)
{
    return ctpwa_wrapped_cudaFree_raw(devPtr);
}

#define cudaMalloc ctpwa_wrapped_cudaMalloc
#define cudaFree ctpwa_wrapped_cudaFree
#endif
