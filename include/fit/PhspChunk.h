// include/fit/PhspChunk.h — phsp Gram 的计划分块校验与工作区峰值口径（纯 host，无 GPU/torch 依赖）
//
// Phase 2C 复审加固（task-31）：Gram 构建/重建的 chunk 唯一来源是 FitExecutionPlan
// （phsp_gram_batch_events / phsp_stream_batch_events），运行期不再查询空闲显存来
// 收窄窗口，也不再有第二套 chunk 决策。本头只保留纯 host 的校验与峰值报告口径
// 辅助函数，可脱离设备/torch 单测（tests/cpu_backend/test_phsp_chunk.cpp）。
#pragma once

#include <cstddef>
#include <stdexcept>
#include <string>
#include <vector>

namespace ctpwa {

// 两段式 Gram 累加 kernel 的行切分数（与 src/fit/PhspGram.cu 的
// phspGramPartKernel / phspGramSumKernel 共享；nA==1 融合路径的 part_r/part_i
// 各 nPair × kPhspGramThreads 个 double）。
inline constexpr int kPhspGramThreads = 256;

// 计划 chunk 校验：必须 > 0，并原样返回该值。0/负值说明 FitExecutionPlan 未正确
// 派生（或旧调用方漏传计划值）——显式报错，不回退也不按空闲显存收窄。
inline int validatePhspGramChunkEvents(int chunk_events, const char* who)
{
    if (chunk_events <= 0) {
        throw std::runtime_error(
            std::string(who) +
            ": planned chunk events must be > 0 (got " +
            std::to_string(chunk_events) +
            "); chunk must come from FitExecutionPlan");
    }
    return chunk_events;
}

// 常驻 peer scratch 字节数（multi_gpu_add_peer 用；分配在 primary/gram 设备上）：
//   resident/rebuild : 1 × nAmp² × 16（ctComplex 版）
//   streaming        : 2 × nAmp² × 16（ctComplex 版 + cuDoubleComplex 版）
inline std::size_t phspGramPeerScratchBytes(int n_amplitudes, bool streaming)
{
    if (n_amplitudes < 0) {
        throw std::invalid_argument("phspGramPeerScratchBytes: negative n_amplitudes");
    }
    const std::size_t nA = static_cast<std::size_t>(n_amplitudes);
    return (streaming ? 2u : 1u) * nA * nA * 16u;
}

// 常驻构建 / 重建的 Gram 工作区峰值口径（与 ExecutionPlan.cu 的
// GpuMemoryPlan::gram_resident_workspace_bytes 逐项对应；单位字节）：
//   chunk        = min(phsp_gram_batch_events, n_phsp[g])
//   scaled       = chunk * n_polar * n_amp * 16   // 单块 A 副本/缩放段
//   batch_matrix = n_amp² * 16                    // 单块 Gram 矩阵
//   part         = (n_amp == 1 ? 2 * kPhspGramThreads * 8 : 0)
//                  // 两段式部分和 part_r/part_i（rebuild 的 nA==1 融合路径）
//   peer         = (g == gram_device ? n_amp² * 16 : 0)
// 这是该模式的**工作区包络**（顺序子步骤不抵扣；resident 未用到的 part 也按计划
// 口径计入），保证报告值 ≤ 计划 gram_workspace_bytes；active GPU 上通常相等。
inline std::size_t phspGramResidentPeakBytes(int chunk_events, int n_polar,
                                             int n_amplitudes, bool on_gram_device)
{
    if (chunk_events < 0 || n_polar < 0 || n_amplitudes < 0) {
        throw std::invalid_argument("phspGramResidentPeakBytes: negative input");
    }
    const std::size_t chunk = static_cast<std::size_t>(chunk_events);
    const std::size_t nP = static_cast<std::size_t>(n_polar);
    const std::size_t nA = static_cast<std::size_t>(n_amplitudes);
    const std::size_t scaled = chunk * nP * nA * 16u;
    const std::size_t batch_matrix = nA * nA * 16u;
    const std::size_t part = (nA == 1u)
        ? (2u * static_cast<std::size_t>(kPhspGramThreads) * 8u)
        : 0u;
    const std::size_t peer = on_gram_device
        ? phspGramPeerScratchBytes(n_amplitudes, false)
        : 0u;
    return scaled + batch_matrix + part + peer;
}

// 流式构建（free_phsp_amplitudes）的 Gram 工作区峰值口径（与 ExecutionPlan.cu 的
// GpuMemoryPlan::gram_stream_workspace_bytes 逐项对应；单位字节）：
//   chunk   = min(phsp_stream_batch_events, n_phsp[g])
//   upcast  = (float_amps && !native_float_so ? chunk * n_polar * n_amp * 16 : 0)
//             // float2 A 批上转为 double 的共享段（hybrid 档）
//   scaled  = chunk * n_polar * n_amp * 16   // float32 累加分支的缩放批
//   m_c     = n_amp² * 16                    // float32 累加分支的 Gram 矩阵
//   batch_d = chunk * n_polar * n_amp * 16   // double 累加分支的批
//   m_d     = n_amp² * 16                    // double 累加分支的 Gram 矩阵
//   peer    = (g == gram_device ? 2 * n_amp² * 16 : 0)
//             // ctComplex + cuDoubleComplex 两份 peer scratch
// 注：批 A 表（d_batch）归计划 batch_a region，不计入本口径；float32/double 两个
// 累加分支在实现里顺序执行，但计划按两支同时存活给预算，本报告与计划同口径
// （包络，保守），因此报告值 ≤ 计划 gram_workspace_bytes。
inline std::size_t phspGramStreamPeakBytes(int chunk_events, int n_polar,
                                           int n_amplitudes, bool float_amps,
                                           bool native_float_so,
                                           bool on_gram_device)
{
    if (chunk_events < 0 || n_polar < 0 || n_amplitudes < 0) {
        throw std::invalid_argument("phspGramStreamPeakBytes: negative input");
    }
    const std::size_t chunk = static_cast<std::size_t>(chunk_events);
    const std::size_t nP = static_cast<std::size_t>(n_polar);
    const std::size_t nA = static_cast<std::size_t>(n_amplitudes);
    const std::size_t batch_bytes = chunk * nP * nA * 16u;
    const std::size_t upcast = (float_amps && !native_float_so) ? batch_bytes : 0u;
    const std::size_t scaled = batch_bytes;
    const std::size_t m_c = nA * nA * 16u;
    const std::size_t batch_d = batch_bytes;
    const std::size_t m_d = nA * nA * 16u;
    const std::size_t peer = on_gram_device
        ? phspGramPeerScratchBytes(n_amplitudes, true)
        : 0u;
    return upcast + scaled + m_c + batch_d + m_d + peer;
}

// 把本次 per-GPU 峰值并入调用方报告向量：
//   * 空/过短向量扩展到 peak.size()（新增项置 0）；
//   * 逐卡取 max（不清零已有值；支持初始化/rebuild/reCalcAmp 后多次调用累积）；
//   * 不缩短调用方已有的更长向量（多出的项保持不动）。
inline void mergePhspGramWorkspacePeak(std::vector<std::size_t>* dst,
                                       const std::vector<std::size_t>& peak)
{
    if (dst == nullptr) return;
    if (dst->size() < peak.size()) dst->resize(peak.size(), 0u);
    for (std::size_t g = 0; g < peak.size(); ++g) {
        if ((*dst)[g] < peak[g]) (*dst)[g] = peak[g];
    }
}

}  // namespace ctpwa
