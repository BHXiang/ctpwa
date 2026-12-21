// include/io/ToyMCBatchPlan.h — 独立 ToyMC GPU 舍选的 host-only 批次计划
//
// 计划只由“单批候选上限（batch_cap）”与末态数决定，不依赖 target、seed 或
// 运行结果；因此同一 batch 下重复调用/不同 target 的采样器缓冲预算不变。
// 该头只含 host 元数据与字节公式，不包含任何 CUDA 句柄或分配代码。
#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

namespace ctpwa {

// GPU sampler 的 block 大小（kernel 的 block max / mask / scatter 以此为粒度）；
// 实际 kernel 的 grid 按本次 got 计算，但缓冲容量按 batch_cap 预算。
inline constexpr int kToyMCGPUSamplerBlockSize = 256;

struct ToyMCBatchPlan {
    int n_final = 0;
    int64_t batch_cap = 0;
    int block_size = kToyMCGPUSamplerBlockSize;
    int64_t n_blocks = 0;
    int device = 0;

    // 采样器自有设备缓冲（按区域列字节；实际分配必须逐项 ≤ 这里预算）。
    std::size_t momenta_bytes = 0;
    std::size_t base_weights_bytes = 0;
    std::size_t u_bytes = 0;
    std::size_t w_eff_bytes = 0;
    std::size_t block_max_bytes = 0;
    std::size_t mask_bytes = 0;
    std::size_t block_counts_bytes = 0;
    std::size_t block_offsets_bytes = 0;
    std::size_t total_count_bytes = 0;
    std::size_t bad_flag_bytes = 0;
    std::size_t accepted_events_bytes = 0;
    std::size_t accepted_weights_bytes = 0;
    std::size_t accepted_u_bytes = 0;
    std::size_t accepted_base_weights_bytes = 0;

    std::size_t total_sampler_bytes = 0;
};

namespace toymc_batch_plan_detail {

inline std::size_t mul_checked(std::size_t a, std::size_t b, const char* what)
{
    if (a != 0 && b > std::numeric_limits<std::size_t>::max() / a)
        throw std::overflow_error(
            std::string("buildToyMCBatchPlan: size overflow in ") + what);
    return a * b;
}

inline void add_region(std::size_t& total, std::size_t bytes, const char* what)
{
    if (bytes > std::numeric_limits<std::size_t>::max() - total)
        throw std::overflow_error(
            std::string("buildToyMCBatchPlan: total overflow at ") + what);
    total += bytes;
}

}  // namespace toymc_batch_plan_detail

// 以 batch 上限（不是 target）构建采样器计划。n_final 必须 >0，batch_cap 必须
// 在 (0, INT_MAX]（CUDA 事件索引与 runtime batch API 都用 int 事件数）。
inline ToyMCBatchPlan buildToyMCBatchPlan(int n_final, int64_t batch_cap,
                                          int block_size = kToyMCGPUSamplerBlockSize)
{
    using namespace toymc_batch_plan_detail;
    if (n_final <= 0)
        throw std::invalid_argument(
            "buildToyMCBatchPlan: n_final must be positive (got " +
            std::to_string(n_final) + ")");
    if (batch_cap <= 0)
        throw std::invalid_argument(
            "buildToyMCBatchPlan: batch_cap must be positive (got " +
            std::to_string(batch_cap) + ")");
    if (batch_cap > static_cast<int64_t>(std::numeric_limits<int>::max()))
        throw std::invalid_argument(
            "buildToyMCBatchPlan: batch_cap exceeds INT_MAX (" +
            std::to_string(batch_cap) + ")");
    if (block_size <= 0)
        throw std::invalid_argument(
            "buildToyMCBatchPlan: block_size must be positive (got " +
            std::to_string(block_size) + ")");
    if (n_final > std::numeric_limits<int>::max() / 4)
        throw std::invalid_argument(
            "buildToyMCBatchPlan: n_final*4 exceeds INT_MAX (n_final=" +
            std::to_string(n_final) + ")");

    ToyMCBatchPlan p;
    p.n_final = n_final;
    p.batch_cap = batch_cap;
    p.block_size = block_size;
    p.device = 0;
    p.n_blocks = (batch_cap + block_size - 1) / block_size;

    const std::size_t cap = static_cast<std::size_t>(batch_cap);
    const std::size_t nf = static_cast<std::size_t>(n_final);
    const std::size_t n_blocks = static_cast<std::size_t>(p.n_blocks);
    const std::size_t coords = mul_checked(nf, 4, "n_final*4");

    p.momenta_bytes = mul_checked(mul_checked(cap, coords, "batch_cap*n_final*4"),
                                  sizeof(double), "momenta");
    p.base_weights_bytes = mul_checked(cap, sizeof(double), "base_weights");
    p.u_bytes = mul_checked(cap, sizeof(double), "u");
    p.w_eff_bytes = mul_checked(cap, sizeof(double), "w_eff");
    p.block_max_bytes = mul_checked(n_blocks, sizeof(double), "block_max");
    p.mask_bytes = cap * sizeof(unsigned char);
    p.block_counts_bytes = mul_checked(n_blocks, sizeof(int), "block_counts");
    p.block_offsets_bytes = mul_checked(n_blocks, sizeof(int), "block_offsets");
    p.total_count_bytes = sizeof(int);
    p.bad_flag_bytes = sizeof(int);
    p.accepted_events_bytes =
        mul_checked(mul_checked(cap, coords, "accepted_events"), sizeof(double),
                    "accepted_events");
    p.accepted_weights_bytes = mul_checked(cap, sizeof(double), "accepted_weights");
    p.accepted_u_bytes = mul_checked(cap, sizeof(double), "accepted_u");
    p.accepted_base_weights_bytes =
        mul_checked(cap, sizeof(double), "accepted_base_weights");

    std::size_t total = 0;
    add_region(total, p.momenta_bytes, "momenta");
    add_region(total, p.base_weights_bytes, "base_weights");
    add_region(total, p.u_bytes, "u");
    add_region(total, p.w_eff_bytes, "w_eff");
    add_region(total, p.block_max_bytes, "block_max");
    add_region(total, p.mask_bytes, "mask");
    add_region(total, p.block_counts_bytes, "block_counts");
    add_region(total, p.block_offsets_bytes, "block_offsets");
    add_region(total, p.total_count_bytes, "total_count");
    add_region(total, p.bad_flag_bytes, "bad_flag");
    add_region(total, p.accepted_events_bytes, "accepted_events");
    add_region(total, p.accepted_weights_bytes, "accepted_weights");
    add_region(total, p.accepted_u_bytes, "accepted_u");
    add_region(total, p.accepted_base_weights_bytes, "accepted_base_weights");
    p.total_sampler_bytes = total;
    return p;
}

}  // namespace ctpwa
