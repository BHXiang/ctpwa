// tests/cpu_backend/test_phsp_chunk.cpp — phsp Gram 计划分块校验与峰值报告口径（纯 host）
//
// Phase 2C 复审加固（task-31）：Gram 构建/重建的 chunk 只来自 FitExecutionPlan，
// 运行期不再查询空闲显存收窄。本测试钉住：
//   * 计划 chunk 校验（必须 > 0，0/负值显式抛错）；
//   * resident/rebuild 与 streaming 的峰值口径（与 ExecutionPlan.cu 的
//     gram_resident_workspace_bytes / gram_stream_workspace_bytes 公式逐项对应）；
//   * 报告向量的逐卡 max 合并语义（空向量初始化、短向量扩展、长向量不截断）。
#include <PhspChunk.h>

#include <cstdio>
#include <exception>
#include <vector>

static int failures = 0;
static void check(bool ok, const char* what)
{
    if (!ok) { std::printf("  ❌ %s\n", what); ++failures; }
    else     { std::printf("  ✅ %s\n", what); }
}

template <class F>
static bool throws_any(F&& f)
{
    try { f(); } catch (const std::exception&) { return true; }
    return false;
}

int main()
{
    std::printf("[test_phsp_chunk] Phase 2C: planned chunk + workspace peak accounting\n");

    // ---- 1) 计划 chunk 校验：来自计划的 chunk 必须 > 0，不提供回退/收窄 ----
    check(!throws_any([] { (void)ctpwa::validatePhspGramChunkEvents(150000, "test"); }) &&
              ctpwa::validatePhspGramChunkEvents(150000, "test") == 150000,
          "chunk=150000 合法并原样返回");
    check(throws_any([] { ctpwa::validatePhspGramChunkEvents(0, "test"); }),
          "chunk=0 显式抛错（不静默回退）");
    check(throws_any([] { ctpwa::validatePhspGramChunkEvents(-1, "test"); }),
          "chunk=-1 显式抛错");
    check(ctpwa::kPhspGramThreads == 256, "kPhspGramThreads == 256（两段式 kernel 行切分）");

    // ---- 2) peer scratch 字节 ----
    check(ctpwa::phspGramPeerScratchBytes(1, false) == 16u, "peer resident nA=1 → 16B");
    check(ctpwa::phspGramPeerScratchBytes(1, true) == 32u, "peer streaming nA=1 → 32B");
    check(ctpwa::phspGramPeerScratchBytes(3, false) == 3u * 3u * 16u,
          "peer resident nA=3 → 9*16B");
    check(ctpwa::phspGramPeerScratchBytes(3, true) == 2u * 3u * 3u * 16u,
          "peer streaming nA=3 → 2*9*16B");
    check(throws_any([] { ctpwa::phspGramPeerScratchBytes(-1, false); }),
          "peer 负 nA 抛错");

    // ---- 3) resident/rebuild 峰值口径：scaled + matrix + part + peer ----
    // nA=1, nP=3, chunk=150000, gram_device:
    //   scaled=150000*3*1*16=7200000; matrix=16; part=2*256*8=4096; peer=16
    check(ctpwa::phspGramResidentPeakBytes(150000, 3, 1, true) == 7204128u,
          "resident nA=1 gram: 7200000+16+4096+16 = 7204128");
    // 同一组参数、非 gram 设备：无 peer
    check(ctpwa::phspGramResidentPeakBytes(150000, 3, 1, false) == 7204112u,
          "resident nA=1 non-gram: 无 peer = 7204112");
    // nA=2, nP=5, chunk=100：scaled=16000; matrix=64; part=0; peer=0/64
    check(ctpwa::phspGramResidentPeakBytes(100, 5, 2, false) == 16064u,
          "resident nA=2 non-gram: 16000+64 = 16064");
    check(ctpwa::phspGramResidentPeakBytes(100, 5, 2, true) == 16128u,
          "resident nA=2 gram: 16000+64+64 = 16128");
    // chunk=0 时仍含 matrix+part(+peer)：计划公式对空事件卡的包络
    check(ctpwa::phspGramResidentPeakBytes(0, 5, 2, true) == 128u,
          "resident chunk=0 gram: matrix+peer = 128 (idle envelope)");
    check(throws_any([] { ctpwa::phspGramResidentPeakBytes(-1, 3, 1, true); }),
          "resident 负 chunk 抛错");

    // ---- 4) streaming 峰值口径：upcast + scaled + m_c + batch_d + m_d + peer ----
    // nA=2, nP=3, chunk=1000, hybrid (float_amps && !native):
    //   batch_bytes=96000; upcast=96000; scaled=96000; m_c=64; batch_d=96000;
    //   m_d=64; peer=2*64=128 → 288256
    check(ctpwa::phspGramStreamPeakBytes(1000, 3, 2, true, false, true) == 288256u,
          "stream hybrid gram: 3*96000+64+64+128 = 288256");
    check(ctpwa::phspGramStreamPeakBytes(1000, 3, 2, true, false, false) == 288128u,
          "stream hybrid non-gram: 无 peer = 288128");
    // native float .so：upcast=0 → 192000+256=192256
    check(ctpwa::phspGramStreamPeakBytes(1000, 3, 2, true, true, true) == 192256u,
          "stream native-float gram: 无 upcast = 192256");
    // 纯 double：upcast=0；nA=4,nP=2,chunk=37 → batch=4736; m=256; peer=512
    check(ctpwa::phspGramStreamPeakBytes(37, 2, 4, false, true, true) == 10496u,
          "stream double nA=4: 4736*2+256*2+512 = 10496");
    check(!throws_any([] { (void)ctpwa::phspGramStreamPeakBytes(1, 2, 4, true, false, true); }),
          "stream 正参数不抛");
    check(throws_any([] { ctpwa::phspGramStreamPeakBytes(-1, 2, 4, true, false, true); }),
          "stream 负 chunk 抛错");

    // ---- 5) 报告向量合并：空/短向量补 0 扩展、逐卡 max、不截断长向量 ----
    ctpwa::mergePhspGramWorkspacePeak(nullptr, std::vector<std::size_t>{1u, 2u});
    check(true, "merge(nullptr, ...) 安全 no-op");

    std::vector<std::size_t> dst;
    ctpwa::mergePhspGramWorkspacePeak(&dst, {0u, 128u, 4096u});
    check(dst.size() == 3 && dst[0] == 0u && dst[1] == 128u && dst[2] == 4096u,
          "空向量初始化为本次 per-GPU 峰值");

    std::vector<std::size_t> dst2{500u, 10u};
    ctpwa::mergePhspGramWorkspacePeak(&dst2, {100u, 200u, 300u});
    check(dst2.size() == 3 && dst2[0] == 500u && dst2[1] == 200u && dst2[2] == 300u,
          "短向量扩展并逐卡取 max（保留更大旧值）");

    std::vector<std::size_t> dst3{1u, 2u, 3u, 4u};
    ctpwa::mergePhspGramWorkspacePeak(&dst3, {5u, 6u});
    check(dst3.size() == 4 && dst3[0] == 5u && dst3[1] == 6u &&
              dst3[2] == 3u && dst3[3] == 4u,
          "长向量不截断，只逐卡 max 前 n_gpus 项");

    ctpwa::mergePhspGramWorkspacePeak(&dst2, {999u, 1u, 1u});
    check(dst2[0] == 999u && dst2[1] == 200u && dst2[2] == 300u,
          "多次调用累积逐卡 max（模拟 rebuild 后峰值上调）");

    if (failures) {
        std::printf("[test_phsp_chunk] %d 项失败\n", failures);
        return 1;
    }
    std::printf("[test_phsp_chunk] all checks passed\n");
    return 0;
}
