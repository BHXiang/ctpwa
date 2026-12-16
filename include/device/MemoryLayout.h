// include/MemoryLayout.h — 事件分布与模型相关的显存布局（无 GPU 依赖）
#pragma once

#include <cstddef>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace ctpwa {

struct MemoryLayout {
    int n_amplitudes = 0;
    int n_polar = 1;
    int n_particles = 0;

    // A 与 B̄ 的字节宽度分别记录，避免 double .so + auto/hybrid 的误算。
    std::size_t amplitude_element_bytes = 16;
    std::size_t complex_element_bytes = 16;

    // 每卡实际常驻事件数；流式 phsp 时调用方只放 data+bkg。
    std::vector<int> resident_events;
    // 流式 phsp 模式会额外分配一份 double phsp 矩阵（d_phsp_matrix_double）。
    bool has_double_phsp_matrix = false;

    // 独立 chain×JP/cas 的 SL 组合数；同一 JP 下的共振组合不重复展开。
    std::vector<int> slcombs_per_jp;
    // 与 slcombs_per_jp 对应的全同粒子置换项数；空表示全部 1。
    std::vector<int> nsigma_per_jp;

    // 提前释放/自由 SL 保留等策略给出的构造期峰值；<0 = 使用全表求和。
    int sl_peak_count = -1;

    std::size_t gpuCount() const { return resident_events.size(); }

    int residentEvents(std::size_t gpu) const
    {
        return gpu < resident_events.size() ? resident_events[gpu] : 0;
    }

    int slFullCount() const
    {
        if (nsigma_per_jp.empty()) {
            return std::accumulate(slcombs_per_jp.begin(), slcombs_per_jp.end(), 0);
        }
        if (nsigma_per_jp.size() != slcombs_per_jp.size())
            throw std::invalid_argument("MemoryLayout: nsigma/slcombs size mismatch");
        int total = 0;
        for (std::size_t i = 0; i < slcombs_per_jp.size(); ++i)
            total += slcombs_per_jp[i] * nsigma_per_jp[i];
        return total;
    }

    int slPeakCount() const
    {
        return sl_peak_count >= 0 ? sl_peak_count : slFullCount();
    }

    std::size_t amplitudeBytes(std::size_t gpu) const
    {
        return (std::size_t)residentEvents(gpu) * n_amplitudes * n_polar
               * amplitude_element_bytes;
    }

    std::size_t slTableBytes(std::size_t gpu) const
    {
        return (std::size_t)residentEvents(gpu) * n_polar * slPeakCount()
               * sizeof(double) * 2;  // thrust::complex<double> = 16 B
    }

    std::size_t residentBytes(std::size_t gpu) const
    {
        return amplitudeBytes(gpu) + slTableBytes(gpu);
    }

    // 其余预检项也由布局统一给出；DeviceManager 只负责收集/显示。
    std::size_t momentaBytes(std::size_t gpu) const
    {
        return (std::size_t)residentEvents(gpu) * n_particles * 4 * sizeof(double);
    }

    std::size_t TBytes(std::size_t gpu) const
    {
        return (std::size_t)residentEvents(gpu) * n_polar * complex_element_bytes;
    }

    std::size_t weightBufferBytes(std::size_t gpu, bool has_bkg) const
    {
        const std::size_t one = (std::size_t)residentEvents(gpu) * n_polar
                              * complex_element_bytes;
        return has_bkg ? 2 * one : one;
    }

    std::size_t weightsBytes(std::size_t gpu) const
    {
        return (std::size_t)residentEvents(gpu) * 3 * sizeof(double);
    }

    std::size_t gradientBytes(int n_theta) const
    {
        return (std::size_t)n_amplitudes * complex_element_bytes
             + (std::size_t)n_theta * sizeof(double);
    }

    std::size_t phspMatrixBytes() const
    {
        return (std::size_t)n_amplitudes * n_amplitudes * complex_element_bytes;
    }

    std::size_t phspMatrixDoubleBytes() const
    {
        return has_double_phsp_matrix
            ? (std::size_t)n_amplitudes * n_amplitudes * sizeof(double) * 2
            : 0;
    }

    // 事件相关临时 buffer 的总上界（不含 A/SL 与跨 GPU 的 phsp 矩阵）。
    std::size_t workspaceBytes(std::size_t gpu, bool has_bkg, int n_theta) const
    {
        return momentaBytes(gpu) + TBytes(gpu) + weightBufferBytes(gpu, has_bkg)
             + weightsBytes(gpu) + gradientBytes(n_theta);
    }
};

}  // namespace ctpwa
