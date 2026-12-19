// src/output/OutputWorkspace.cu — 见 include/output/OutputWorkspace.h
//
// Phase 2C 复审加固：writeResultWindowEvents 改为纯静态/环境变量兼容 helper，
// 不再查询空闲显存、不参与任何运行期 chunk 决策（analysis 的写出 chunk 唯一
// 来源是 FitExecutionPlan）。保留旧单元测试依赖的算术：
//   默认 100000；static_cap 预算→事件数（1MB→14563）；下限 2000；
//   CTPWA_WR_BATCH 覆盖优先。
#include <OutputWorkspace.h>

#include <cstdlib>
#include <cstdio>

namespace ctpwa {

int writeResultWindowEvents(int dev, long long per_ev_bytes, int npartials,
                            long long static_cap_bytes)
{
    (void)dev;  // 仅签名兼容保留；本 helper 不做任何设备查询。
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
        const long long budget = static_cap_bytes;
        long long n = per_ev > 0 ? budget / per_ev : cap;
        if (n < 2000) n = 2000;
        if (n < cap) cap = (int)n;
        if (cap != 100000) src = "static_budget";
    }

    if (getenv("CTPWA_PROF")) {
        std::printf("[PROF] writeResult window (legacy helper): %d events "
                    "(source=%s, per_ev=%lld B, npartials=%d)\n",
                    cap, src, per_ev_bytes, npartials);
    }
    return cap;
}

}  // namespace ctpwa
