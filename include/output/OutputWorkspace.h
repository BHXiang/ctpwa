// include/output/OutputWorkspace.h — 结果写出时的分块临时缓冲
//
// writeResult 要在 phsp 驻留表上逐批跑 computeResults。每批需要三块临时内存：
//   amp_dbl  float2 振幅段上转成 double（仅混合精度档）
//   chunk_t  本批的 total 结果（nch）
//   chunk_p  本批的 partial 结果（nch × npartials）
//
// 原来是"每批 malloc 三块 → 用完 free 三块"。两个问题：
//   1. 批很多时反复 malloc/free（分配器抖动，峰值附近还会失败）；
//   2. 分配失败的分支里抛异常，已分配的那几块就漏了。
//
// 这里改成按"够用就复用、不够才扩"的 workspace：批大小在一轮内恒定，所以实际只会
// 分配一次；异常路径由析构兜底。
//
// 尺寸预算（Phase 2C 起）：批大小唯一来源 = FitExecutionPlan 的
// write_result_batch_events / phsp_stream_batch_events（由 analysis 注入
// ResultBuilderOps / 直接读取）；本类只负责缓冲生命周期与峰值/明细报告
// （breakdown()/peakBytes() 供 ledger region output_workspace 对账），不再参与
// 任何 chunk 决策，也不查询空闲显存。
#pragma once

#include <DevBuffer.h>
#include <ComplexType.h>

#include <cstddef>

namespace ctpwa {

class OutputWorkspace {
public:
    explicit OutputWorkspace(int dev = 0) : dev_(dev) {}

    OutputWorkspace(const OutputWorkspace&) = delete;
    OutputWorkspace& operator=(const OutputWorkspace&) = delete;

    int device() const { return dev_; }

    // 上转缓冲（ctComplex 个元素；float2 段按 2×float 解释，仍是 8B/元素）
    ctComplex* ampUpcast(std::size_t n)
    {
        if (amp_dbl_.size() < n) amp_dbl_.allocate(dev_, n);
        return amp_dbl_.data();
    }

    double* chunkTotal(std::size_t n)
    {
        if (chunk_t_.size() < n) chunk_t_.allocate(dev_, n);
        return chunk_t_.data();
    }

    double* chunkPartial(std::size_t n)
    {
        if (chunk_p_.size() < n) chunk_p_.allocate(dev_, n);
        return chunk_p_.data();
    }

    // 干涉矩阵结果（writeInterfResult 用：nch × npairs）
    double* chunkInterf(std::size_t n)
    {
        if (chunk_i_.size() < n) chunk_i_.allocate(dev_, n);
        return chunk_i_.data();
    }

    std::size_t bytes() const
    {
        return amp_dbl_.bytes() + chunk_t_.bytes() + chunk_p_.bytes() + chunk_i_.bytes();
    }

    // Phase 2C（P2C.2）：分类明细（各分类之和 == bytes()；含 0 长度按 DevBuffer
    // 约定分配的 1 元素占位）。供 FitExecutionPlan output_workspace 对账。
    struct Breakdown {
        std::size_t amp_upcast = 0;   // amp_dbl_（混合精度档的上转缓冲）
        std::size_t chunk_total = 0;  // chunk_t_
        std::size_t chunk_partial = 0;  // chunk_p_
        std::size_t chunk_interf = 0;   // chunk_i_
        std::size_t total() const
        {
            return amp_upcast + chunk_total + chunk_partial + chunk_interf;
        }
    };
    Breakdown breakdown() const
    {
        Breakdown b;
        b.amp_upcast = amp_dbl_.bytes();
        b.chunk_total = chunk_t_.bytes();
        b.chunk_partial = chunk_p_.bytes();
        b.chunk_interf = chunk_i_.bytes();
        return b;
    }
    // 峰值口径：容量够就复用、只扩不缩，bytes() 即预留高水位（无 clear API）。
    std::size_t peakBytes() const { return bytes(); }

private:
    int dev_ = 0;
    DevBuffer<ctComplex> amp_dbl_;
    DevBuffer<double> chunk_t_;
    DevBuffer<double> chunk_p_;
    DevBuffer<double> chunk_i_;
};

// 一次写出批次的窗口大小（事件数）——**legacy/deprecated 兼容 helper**。
//
// Phase 2C 后 analysis 的写出 chunk 唯一来源是 FitExecutionPlan
// （write_result_batch_events / phsp_stream_batch_events）；本函数不再被任何
// 运行期路径调用，也不再查询空闲显存，只保留静态预算→事件数算术与
// CTPWA_WR_BATCH 覆盖供旧单元测试/兼容诊断使用：
//   * CTPWA_WR_BATCH>0 优先；
//   * 否则 cap = min(100000, static_cap_bytes / per_ev)，per_ev = per_ev_bytes
//     + npartials*8 + 8，下限 2000 事件；
//   * dev 参数仅为签名兼容保留（不再参与任何计算/查询）。
// 结果来源在 CTPWA_PROF 下打印（纯诊断）。
int writeResultWindowEvents(int dev, long long per_ev_bytes, int npartials,
                            long long static_cap_bytes = 200LL * 1024 * 1024);

}  // namespace ctpwa
