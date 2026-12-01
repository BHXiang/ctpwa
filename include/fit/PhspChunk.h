// include/fit/PhspChunk.h — phsp Gram 的分块窗口算术（纯 host，无 GPU/ROOT/torch 依赖）
//
// 单独成头的原因是它可以脱离整个 CTPWA 依赖树单测：目标的硬约束之一是
// "chunk 大小由空闲显存决定且在 CTPWA_PROF 下可诊断"，而 `空闲/4` 这条在 CI 的
// 小样本上不会绑定，只能靠参数化单测钉住（见 tests/cpu_backend/test_phsp_chunk.cpp）。
#pragma once

namespace ctpwa {

// 返回一次处理的事件数。
//   cap          : 调用方给的上限（事件数）
//   per_ev_bytes : 每事件需要多少字节（一块通常要两份：scratch + 可能的 float2 上转）
//   free_bytes   : 当前空闲显存；0 表示未知（此时不按显存收窄）
// 判据：预算 = 空闲/4；窗口 = 预算 ÷ 每事件字节；下限 2000；不超过 cap。
inline int phspGramChunkEvents(int cap, long long per_ev_bytes, unsigned long long free_bytes)
{
    if (per_ev_bytes <= 0 || free_bytes == 0) return cap;
    const long long budget = (long long)(free_bytes / 4);
    long long n = budget / per_ev_bytes;
    if (n < 2000) n = 2000;
    if (n < (long long)cap) return (int)n;
    return cap;
}

}  // namespace ctpwa
