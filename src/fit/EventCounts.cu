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

}  // namespace ctpwa
