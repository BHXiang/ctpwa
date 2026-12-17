// include/MultiGpuStorage.h — 每卡一份的 DeviceBuffer 集合及裸指针视图
//
// 所有权仍由 DevBuffer 持有；本类只负责：
//   * 多卡 buffer 的整体 resize/clear；
//   * 为既有 kernel 接口提供 std::vector<T*> 裸指针视图；
//   * move 后刷新视图，防止指针指向 moved-from 的旧存储。
#pragma once

#include "DevBuffer.h"
#include <cuda_runtime.h>

#include <cstddef>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

namespace ctpwa {

template <class T>
class MultiGpuStorage {
public:
    MultiGpuStorage() = default;

    MultiGpuStorage(MultiGpuStorage&& other) noexcept
        : bufs_(std::move(other.bufs_)),
          reduce_scratch_(std::move(other.reduce_scratch_))
    {
        refreshViews();
        other.clearViews();
    }

    MultiGpuStorage& operator=(MultiGpuStorage&& other) noexcept
    {
        if (this != &other) {
            bufs_ = std::move(other.bufs_);
            reduce_scratch_ = std::move(other.reduce_scratch_);
            refreshViews();
            other.clearViews();
        }
        return *this;
    }

    MultiGpuStorage(const MultiGpuStorage&) = delete;
    MultiGpuStorage& operator=(const MultiGpuStorage&) = delete;

    void resize(std::size_t n)
    {
        bufs_.resize(n);
        refreshViews();
    }

    // 非 owning 视图：包装外部每卡指针（不分配、不释放）。供 Phase 2B
    // AnalysisContext 把 AnalysisState 拥有的 A 缓存暴露为 AmplitudeStore 视图。
    // counts 可选；未给出的卡按 0 元素记。
    void set_views(const std::vector<T*>& ptrs,
                   const std::vector<std::size_t>& counts = {})
    {
        bufs_.clear();
        bufs_.reserve(ptrs.size());
        for (std::size_t g = 0; g < ptrs.size(); ++g) {
            const std::size_t n = g < counts.size() ? counts[g] : 0;
            bufs_.push_back(DevBuffer<T>::view(static_cast<int>(g), ptrs[g], n));
        }
        refreshViews();
    }

    void clear()
    {
        bufs_.clear();       // 每个 DevBuffer 在自己的设备上 reset
        reduce_scratch_.reset();
        views_.clear();
    }

    void reset() { clear(); }

    std::size_t size() const { return bufs_.size(); }
    bool empty() const { return bufs_.empty(); }

    T* operator[](std::size_t i) { return bufs_[i].data(); }
    T* operator[](std::size_t i) const { return bufs_[i].data(); }

    DevBuffer<T>& at(std::size_t i) { refreshViews(); return bufs_[i]; }
    const DevBuffer<T>& at(std::size_t i) const { refreshViews(); return bufs_[i]; }

    // 保证每张卡都有至少 n 个元素；容量足够时复用（不缩小也不重建）。
    void allocate_each(std::size_t n)
    {
        for (std::size_t g = 0; g < bufs_.size(); ++g) {
            if (!bufs_[g] || bufs_[g].device() != static_cast<int>(g)
                || bufs_[g].size() < n)
                bufs_[g].allocate(static_cast<int>(g), n);
        }
        refreshViews();
    }

    // 从 src_dev 上的 src 指针向每张卡广播 n 个元素。
    // src 不得指向本对象内部的 buffer（扩容可能使其失效）；n == 0 时仍会
    // 为每张卡保留空表（DevBuffer 的 0 长度非空约定）。
    void broadcast_from_pointer(int src_dev, const T* src, std::size_t n)
    {
        if (src_dev < 0)
            throw std::invalid_argument("MultiGpuStorage::broadcast_from_pointer: bad src device");
        if (n > 0 && src == nullptr)
            throw std::invalid_argument("MultiGpuStorage::broadcast_from_pointer: null src");
        for (std::size_t g = 0; g < bufs_.size(); ++g) {
            if (!bufs_[g] || bufs_[g].device() != static_cast<int>(g)
                || bufs_[g].size() < n)
                bufs_[g].allocate(static_cast<int>(g), n);
        }
        if (n > 0) {
            const std::size_t bytes = n * sizeof(T);
            for (std::size_t g = 0; g < bufs_.size(); ++g) {
                DeviceGuard guard(static_cast<int>(g));
                if (static_cast<int>(g) == src_dev) {
                    cudaMemcpy(bufs_[g].data(), src, bytes, cudaMemcpyDeviceToDevice);
                } else {
                    cudaMemcpyPeer(bufs_[g].data(), static_cast<int>(g),
                                   src, src_dev, bytes);
                }
            }
        }
        refreshViews();
    }

    // 把本对象每张卡上的 n 元素缓冲全部累加到 dst（dst 可在任意 dst_dev 上，
    // 原有内容保留）。缺失或长度不足 n 的卡视为 0。内部用一块惰性复用的
    // 中转 buffer 做 P2P→dst 累加，避免每张卡 malloc 临时缓冲。
    // 目前支持的 T：double / ctComplex。
    void reduce_sum_to(int dst_dev, T* dst, std::size_t n)
    {
        reduce_scaled_to(dst_dev, dst, n, one_value());
    }

    // 同上，但每张卡贡献先乘 alpha（如 bkg 梯度取 -1）。
    void reduce_scaled_to(int dst_dev, T* dst, std::size_t n, T alpha)
    {
        if (n == 0) return;
        if (dst_dev < 0)
            throw std::invalid_argument("MultiGpuStorage::reduce_sum_to: bad dst device");
        if (dst == nullptr)
            throw std::invalid_argument("MultiGpuStorage::reduce_sum_to: null dst");

        bool need_scratch = false;
        for (std::size_t g = 0; g < bufs_.size(); ++g) {
            if (static_cast<int>(g) != dst_dev && bufs_[g] && bufs_[g].size() >= n) {
                need_scratch = true;
                break;
            }
        }
        if (need_scratch && (!reduce_scratch_
                             || reduce_scratch_.device() != dst_dev
                             || reduce_scratch_.size() < n))
            reduce_scratch_.allocate(dst_dev, n);

        for (std::size_t g = 0; g < bufs_.size(); ++g) {
            if (!bufs_[g] || bufs_[g].size() < n) continue;
            DeviceGuard guard(dst_dev);
            if (static_cast<int>(g) == dst_dev) {
                add_scaled_inplace(dst, bufs_[g].data(), n, alpha);
            } else {
                cudaMemcpyPeer(reduce_scratch_.data(), dst_dev, bufs_[g].data(),
                               static_cast<int>(g), n * sizeof(T));
                add_scaled_inplace(dst, reduce_scratch_.data(), n, alpha);
            }
        }
    }

    // 显存台账：只统计每卡数据本身；reduce 中转 buffer 单独给出。
    std::size_t bytes() const
    {
        std::size_t total = 0;
        for (const auto& b : bufs_) total += b.bytes();
        return total;
    }

    std::vector<std::size_t> bytesPerDevice() const
    {
        std::vector<std::size_t> out;
        out.reserve(bufs_.size());
        for (const auto& b : bufs_) out.push_back(b.bytes());
        return out;
    }

    std::size_t scratchBytes() const { return reduce_scratch_.bytes(); }

    // 既有 kernel 的只读视图：不转移所有权；本对象 clear/resize/move 后需重新获取。
    std::vector<T*>& data() { refreshViews(); return views_; }
    const std::vector<T*>& data() const { refreshViews(); return views_; }

    // 对单块数组做 y += alpha*x（供外部归并 helper 复用；仍需由调用方保证
    // 当前设备正确，本函数不切设备）。
    static void add_scaled_inplace(T* y, const T* x, std::size_t n, T alpha)
    {
        if constexpr (std::is_same_v<T, double>) {
            hw::daxpy(static_cast<hw::idx_t>(n), alpha, x, y);
        } else if constexpr (std::is_same_v<T, ctComplex>) {
            hw::axpy(static_cast<hw::idx_t>(n), alpha, x, y);
        } else if constexpr (std::is_same_v<T, cuDoubleComplex>) {
            hw::axpy_z(static_cast<hw::idx_t>(n), alpha, x, y);
        } else {
            static_assert(!std::is_same_v<T, T>,
                "MultiGpuStorage::add_scaled_inplace supports only double / ctComplex / cuDoubleComplex");
        }
    }

private:
    void refreshViews() const
    {
        views_.clear();
        views_.reserve(bufs_.size());
        for (const auto& b : bufs_) views_.push_back(b.data());
    }

    void clearViews() { views_.clear(); }

    static T one_value()
    {
        if constexpr (std::is_same_v<T, double>) {
            return 1.0;
        } else if constexpr (std::is_same_v<T, ctComplex>) {
            return ctMake(1.0, 0.0);
        } else if constexpr (std::is_same_v<T, cuDoubleComplex>) {
            return make_cuDoubleComplex(1.0, 0.0);
        } else {
            static_assert(!std::is_same_v<T, T>,
                "MultiGpuStorage::one_value supports only double / ctComplex / cuDoubleComplex");
        }
    }

    std::vector<DevBuffer<T>> bufs_;
    mutable std::vector<T*> views_;
    DevBuffer<T> reduce_scratch_;
};

// 单块远端数据归并：dst(on dst_dev) += alpha * src(on src_dev)。
// 用调用方持有的 scratch 中转（通常放在 workspace/调用外，反复复用），
// 避免每次归并 cudaMalloc/cudaFree；src_dev == dst_dev 时直接本地加。
template <class T>
void multi_gpu_add_peer(int src_dev, const T* src, int dst_dev, T* dst,
                        std::size_t n, T alpha, DevBuffer<T>& scratch)
{
    if (n == 0) return;
    if (dst == nullptr || src == nullptr)
        throw std::invalid_argument("multi_gpu_add_peer: null buffer");
    if (src_dev == dst_dev) {
        DeviceGuard guard(dst_dev);
        MultiGpuStorage<T>::add_scaled_inplace(dst, src, n, alpha);
        return;
    }
    if (!scratch || scratch.device() != dst_dev || scratch.size() < n)
        scratch.allocate(dst_dev, n);
    DeviceGuard guard(dst_dev);
    cudaMemcpyPeer(scratch.data(), dst_dev, src, src_dev, n * sizeof(T));
    MultiGpuStorage<T>::add_scaled_inplace(dst, scratch.data(), n, alpha);
}

}  // namespace ctpwa
