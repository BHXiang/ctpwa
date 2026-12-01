// src/output/OutputWorkspace.cu — 见 include/output/OutputWorkspace.h
#include <OutputWorkspace.h>

#include <cuda_runtime.h>

#include <DeviceGuard.h>

#include <cstdlib>
#include <cstdio>

namespace ctpwa {

int writeResultWindowEvents(int dev, long long per_ev_bytes, int npartials,
                            long long static_cap_bytes)
{
    int cap = 100000;   // 静态上限（事件数），与旧行为一致
    const char* src = "static";

    if (const char* e = getenv("CTPWA_WR_BATCH")) {
        const int v = atoi(e);
        if (v > 0) { cap = v; src = "env:CTPWA_WR_BATCH"; }
    } else if (per_ev_bytes > 0) {
        // 每事件还要为 chunk_p（npartials 个 double）留一份，简单起见按
        // (振幅 + partial + 结果) 三项估
        const long long per_ev = per_ev_bytes
                               + (long long)npartials * (long long)sizeof(double)
                               + (long long)sizeof(double);
        long long budget = static_cap_bytes;
        {
            DeviceGuard guard(dev);
            size_t free_b = 0, tot_b = 0;
            if (cudaMemGetInfo(&free_b, &tot_b) == cudaSuccess && free_b > 0) {
                const long long quarter = (long long)(free_b / 4);
                if (quarter < budget) { budget = quarter; src = "free/4"; }
            }
        }
        long long n = per_ev > 0 ? budget / per_ev : cap;
        if (n < 2000) n = 2000;
        if (n < cap) cap = (int)n;
    }

    if (getenv("CTPWA_PROF")) {
        std::printf("[PROF] writeResult window: %d events (source=%s, per_ev=%lld B, npartials=%d)\n",
                    cap, src, per_ev_bytes, npartials);
    }
    return cap;
}

}  // namespace ctpwa
