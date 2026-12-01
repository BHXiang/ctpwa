// tests/cpu_backend/test_phsp_chunk.cpp — phsp Gram 分块窗口的算术（纯 host）
//
// 目标的硬约束之一："chunk 大小由空闲显存决定且在 CTPWA_PROF 下可诊断"。
// 空闲/4 那条在 CI 的小样本上不会绑定，所以用 free_bytes 参数单独钉住算术。
#include <PhspChunk.h>

#include <cstdio>

static int failures = 0;
static void check(bool ok, const char* what)
{
    if (!ok) { std::printf("  ❌ %s\n", what); ++failures; }
    else     { std::printf("  ✅ %s\n", what); }
}

int main()
{
    std::printf("[test_phsp_chunk]\n");
    const long long per_ev = 2LL * 3 * 1 * 16;   // nPolar=3, nA=1, 两份 16B

    // 空闲未知 → 用调用方上限
    check(ctpwa::phspGramChunkEvents(150000, per_ev, 0) == 150000, "未知空闲 → caller cap");

    // 充裕显存 → 仍是上限
    check(ctpwa::phspGramChunkEvents(150000, per_ev, 8ULL * 1024 * 1024 * 1024) == 150000,
          "8 GiB 空闲 → 仍是上限");

    // 紧张显存 → 被收窄：free/4 = 24 MiB，除 96B/事件 = 262144，仍 > cap → 上限
    check(ctpwa::phspGramChunkEvents(150000, per_ev, 96ULL * 1024 * 1024) == 150000,
          "96 MiB 空闲 → cap 仍生效");

    // 更紧张：free/4 = 6 MiB → 65536 事件
    {
        const int n = ctpwa::phspGramChunkEvents(150000, per_ev, 24ULL * 1024 * 1024);
        check(n == 65536, "24 MiB 空闲 → 65536 事件");
    }

    // 极紧张 → 落到下限 2000
    check(ctpwa::phspGramChunkEvents(150000, per_ev, 64ULL * 1024) == 2000, "极小空闲 → 下限 2000");

    // per_ev 非法 → 不收窄
    check(ctpwa::phspGramChunkEvents(150000, 0, 1024) == 150000, "per_ev=0 → 不收窄");

    if (failures) { std::printf("[test_phsp_chunk] %d 项失败\n", failures); return 1; }
    std::printf("[test_phsp_chunk] all checks passed\n");
    return 0;
}
