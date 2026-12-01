// include/app/AmplitudeStore.h — 常驻振幅表与它的维度（阶段 4.1 分组）
//
// 这些东西一起变：`d_all_amplitudes` 的长度由 `n_amplitudes × n_polar × nSL` 决定，
// `d_phsp_matrix` 是它 phsp 段的 Gram，`float_amps`/`phsp_freed` 决定它的存储与生命周期。
// 以前散在 `analysis` 里，扩容或换精度档时要同时改好几处。
//
// 分组之后，"这张振幅表是什么形状、存在哪、是不是流式"看一个对象就够。
#pragma once

#include <ComplexType.h>
#include <DevBuffer.h>
#include <MultiGpuStorage.h>

#include <cstdint>
#include <vector>

namespace ctpwa {

struct AmplitudeStore {
    // 每卡的常驻振幅表（float2 档时按 float2 解释，见 float_amps）
    MultiGpuStorage<ctComplex> d_all_amplitudes;

    // phsp 段的 Gram：B̄ = Σ A A†（ctComplex 版用于 Hessian，double 版用于 phsp_sum）
    DevBuffer<ctComplex> d_phsp_matrix;
    DevBuffer<cuDoubleComplex> d_phsp_matrix_double;

    // 每个中间态/链的 SL 组合数
    std::vector<int> nSLvectors;

    // 振幅维度
    int n_amplitudes = 0;
    int n_polar = 0;
    int n_polar_total = 1;          // 未做 mask 的张量极化总数
    std::vector<int> polarization_map;   // output_idx → tensor_idx（空 = 未 mask）

    // 存储与生命周期开关
    bool float_amps = false;   // true = 驻留矩阵存 float（double .so 上的混合精度档）
    bool phsp_freed = false;   // true = phsp 振幅不驻留（流式模式）
};

}  // namespace ctpwa
