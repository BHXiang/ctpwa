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
};

}  // namespace ctpwa
