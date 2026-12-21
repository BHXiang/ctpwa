#ifndef COMPUTERESULTS_CUH
#define COMPUTERESULTS_CUH

#include "ComplexType.h"
#include <cuda_runtime.h>

void computeWeightResult(const ctComplex *d_matrix, const ctComplex *d_vector,
                         double *d_total_result, double *d_total_integral,
                         double *d_partial_result, int *d_nSLvectors,
                         int npartials, int nEvents, int ngls, int npolar);
// void computeWeightResult(const ctComplex *d_matrix, const ctComplex
// *d_vector, double *d_total_result, double *d_total_integral, double
// *d_partial_result, double *d_partial_sums, int *d_nSLvectors, int npartials,
// int nEvents, int ngls, int npolar); void computeResults(
//     const ctComplex *d_matrix,
//     const ctComplex *d_vector,
//     double *d_total_result,
//     double *d_total_integral,
//     double *d_partial_result,
//     double *d_interference_matrix,
//     double *d_event_interference,
//     int *d_nSLvectors,
//     int npartials, int nEvents, int ngls, int npolar);
void computeResults(const ctComplex *d_matrix, const ctComplex *d_vector,
                    double *d_total_result, double *d_total_integral,
                    double *d_partial_result, double *d_interference_matrix,
                    double *d_event_interference,  // 可空; [nEvents × ninterf]
                    const int *d_wave_mask,        // 可空; 选中子集(0/1)
                    double *d_selected_integral,   // 可空; 子集积分
                    double *d_total_out,           // 可空; = d_total_result, 子集时覆盖
                    const int *d_pair_list,        // 可空; [npairs] 只导出这些对
                                                   // （上三角线性索引; ≤2048）
                    int npairs_exported,           // 0 = 不导出逐事件干涉项,
                                                   // 此时每线程局部内存最小
                    int *d_nSLvectors, int npartials, int nEvents, int ngls,
                    int npolar);

// 只算逐事件总强度 Σ_pol |Σ_i A_{e,p,i} v_i|²：内部自动在 direct kernel 与
// 旧 cuBLAS（cgemv + computeModTotalWeight）路径之间分发（内部 A/B 可用
// CTPWA_TOTAL_INTENSITY_PATH 强制），不物化 partial/干涉矩阵（DIYMC 的振幅加权舍选用）。
void computeTotalIntensity(const ctComplex *d_matrix, const ctComplex *d_vector,
                           double *d_total_result, int nEvents, int ngls,
                           int npolar);

// 与 computeTotalIntensity 同语义、同 A 表布局的直接实现：每事件一线程，
// 逐极化 S_{e,p}=Σ_a A_{e,p,a}v_a 后取 |S|² 再对极化求和；不经 cuBLAS、
// 不分配临时 S 数组。CPU/CUDA 双后端（CTPWA_KERNEL/CTPWA_LAUNCH）。
void computeTotalIntensityDirect(const ctComplex *d_matrix, const ctComplex *d_vector,
                                 double *d_total_result, int nEvents, int ngls,
                                 int npolar);
// 原 cuBLAS 实现（独立参考与不适合 direct 的规模的回退）。布局/语义与旧
// computeTotalIntensity 完全一致；仅供内部 A/B 与回退使用。
void computeTotalIntensityCublas(const ctComplex *d_matrix, const ctComplex *d_vector,
                                 double *d_total_result, int nEvents, int ngls,
                                 int npolar);

// void computeInterference(
//     const ctComplex *d_M,          // 矩阵 M [ngls][nEvents*npolar]
//     const ctComplex *d_v,          // 参数向量 v [ngls]
//     const ctComplex *d_Cov_v,      // v的协方差矩阵 [ngls][ngls]
//     double *d_interference_matrix, // 输出干涉矩阵 [ninterference]
//     double *d_interference_errors, // 输出干涉矩阵标准差 [ninterference]
//     int *d_nSLvectors,
//     int npartials, int nEvents, int ngls, int npolar);

#endif
