// tests/cpu_backend/test_output_window.cpp — writeResult 分块窗口的算术（纯 host）
//
// writeResultWindowEvents() 的三个来源（静态上限 / 空闲显存 / 环境变量）里，
// 空闲显存那条在 8GB 卡上永远被 200MB 静态上限压住，CI 里测不到。这里用
// static_cap_bytes 参数把"预算→事件数"的算术单独钉住。
#include <OutputWorkspace.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>

static int failures = 0;

static void check(bool ok, const char* what)
{
    if (!ok) { std::printf("  ❌ %s\n", what); ++failures; }
    else     { std::printf("  ✅ %s\n", what); }
}

int main()
{
    std::printf("[test_output_window]\n");

    // 1) 默认：小样本 → 静态上限 100000
    check(ctpwa::writeResultWindowEvents(0, 48, 2) == 100000,
          "默认窗口 = 100000（静态上限）");

    // 2) 预算给 1MB、每事件 48B + 2×8B partial + 8B total = 72B → 14563 事件
    {
        const int n = ctpwa::writeResultWindowEvents(0, 48, 2, 1024LL * 1024);
        check(n == 14563, "1MB 预算 → 14563 事件");
    }

    // 3) 预算极小 → 落到下限 2000
    {
        const int n = ctpwa::writeResultWindowEvents(0, 48, 2, 1024LL);
        check(n == 2000, "极小预算 → 下限 2000");
    }

    // 4) npartials 越大，窗口越小
    {
        const int a = ctpwa::writeResultWindowEvents(0, 48, 2, 8LL * 1024 * 1024);
        const int b = ctpwa::writeResultWindowEvents(0, 48, 64, 8LL * 1024 * 1024);
        check(b < a, "npartials 增大 → 窗口缩小");
    }

    // 5) 环境变量覆盖优先
    {
        setenv("CTPWA_WR_BATCH", "777", 1);
        check(ctpwa::writeResultWindowEvents(0, 48, 2, 1024LL) == 777,
              "CTPWA_WR_BATCH 覆盖");
        unsetenv("CTPWA_WR_BATCH");
    }

    if (failures) { std::printf("[test_output_window] %d 项失败\n", failures); return 1; }
    std::printf("[test_output_window] all checks passed\n");
    return 0;
}
