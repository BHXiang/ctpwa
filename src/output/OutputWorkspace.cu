// src/output/OutputWorkspace.cu — 见 include/output/OutputWorkspace.h
#include <OutputWorkspace.h>

#include <Backend.h>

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
            size_t free_b = 0, tot_b = 0;
            // Phase 2C（P2C.3）：统一走后端查询原语；查询失败时明确降级到静态
            // 上限（绝不回退 total_memory，也不把未知当成 0 显存）。
            if (ctpwa::query_device_memory(dev, &free_b, &tot_b) && free_b > 0) {
                const long long quarter = (long long)(free_b / 4);
                if (quarter < budget) { budget = quarter; src = "free/4"; }
            } else {
                // 查询失败/不可用：明确告警并降级到静态上限（绝不回退 total_memory）。
                static bool warned = false;
                if (!warned) {
                    warned = true;
                    std::fprintf(stderr,
                                 "[ctpwa] writeResultWindowEvents: query_device_memory "
                                 "失败/不可用（dev=%d），降级使用静态上限 %lld B"
                                 "（不回退 total_memory）\n",
                                 dev, (long long)static_cap_bytes);
                }
                if (getenv("CTPWA_PROF")) {
                    std::printf("[PROF] writeResult window: query_device_memory 失败/不可用"
                                "（dev=%d），降级使用静态上限 %lld B\n", dev,
                                (long long)static_cap_bytes);
                }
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
