// src/fit/EventCounts.cu — 见 include/fit/EventCounts.h
#include <EventCounts.h>

#include <DeviceGuard.h>

#include <thrust/device_ptr.h>
#include <thrust/reduce.h>

namespace ctpwa {

EventCounts countEvents(const std::vector<std::vector<int>>& events)
{
    EventCounts c;
    c.n_gpus = static_cast<int>(events.size());
    for (const auto& ev : events) {
        c.phsp += ev.size() > 0 ? ev[0] : 0;
        c.data += ev.size() > 1 ? ev[1] : 0;
        c.bkg  += ev.size() > 2 ? ev[2] : 0;
    }
    return c;
}

double totalPhspWeight(const std::vector<std::vector<int>>& events,
                       const std::vector<double*>& phsp_weights)
{
    double W = 0.0;
    for (std::size_t gpu = 0; gpu < events.size(); ++gpu) {
        const int nP = events[gpu].empty() ? 0 : events[gpu][0];
        if (nP <= 0) continue;
        if (gpu < phsp_weights.size() && phsp_weights[gpu] != nullptr) {
            ctpwa::ensure_device(static_cast<int>(gpu));
            thrust::device_ptr<double> dp(phsp_weights[gpu]);
            W += thrust::reduce(dp, dp + nP);
        } else {
            W += static_cast<double>(nP);
        }
    }
    return W;
}

double totalWeightSum(const std::vector<std::vector<int>>& events,
                      const std::vector<double*>& weights, int slot)
{
    double W = 0.0;
    for (std::size_t gpu = 0; gpu < events.size(); ++gpu) {
        const int n = (slot >= 0 && slot < (int)events[gpu].size()) ? events[gpu][(std::size_t)slot] : 0;
        if (n <= 0) continue;
        if (gpu < weights.size() && weights[gpu] != nullptr) {
            ctpwa::ensure_device(static_cast<int>(gpu));
            thrust::device_ptr<double> dp(weights[gpu]);
            W += thrust::reduce(dp, dp + n);
        } else {
            W += static_cast<double>(n);   // 无权重：每条 1.0
        }
    }
    return W;
}

std::vector<double*> absentWeights(std::size_t n_gpus)
{
    return std::vector<double*>(n_gpus, nullptr);
}

std::vector<int> residentEventsPerGpu(const std::vector<std::vector<int>>& events,
                                      bool phsp_streamed)
{
    std::vector<int> out(events.size(), 0);
    for (std::size_t gpu = 0; gpu < events.size(); ++gpu) {
        // 流式模式跳过 events[gpu][0]（= phsp 数），其余三类（data/bkg/...）都常驻
        for (std::size_t j = phsp_streamed ? 1 : 0; j < events[gpu].size(); ++j)
            out[gpu] += events[gpu][j];
    }
    return out;
}

}  // namespace ctpwa
