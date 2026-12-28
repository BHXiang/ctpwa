// include/BatchIntegrals.h — 分批全样本积分（分波/散射矩阵 + 雅可比扰动）
//
// P4：`analysis::computeFileBatchIntegrals` 有 247 行，是份额/效率/误差矩阵/写结果
// 共同的底层。它读 9 个成员、调 2 个成员函数，并且会**临时改写**
// `events_offsets_/amp_offsets_`（批扫描后还原）。按 P4 模板：
//   读的状态 → 只读字段；要改的状态 → 指针；算法 → 回调。
#pragma once

#include "ComplexType.h"

#include <Amplitude.cuh>   // LorentzVector
#include <Config.cuh>      // Particle
#include <MultiGpuStorage.h>

#include <torch/extension.h>

#include <functional>
#include <map>
#include <string>
#include <vector>

namespace ctpwa {

struct BatchIntegralCtx {
    // ---- 只读配置 ----
    const std::map<std::string, std::vector<std::string>>* data_files = nullptr;
    const std::vector<std::string>* data_order = nullptr;
    const std::vector<Particle>* particles = nullptr;
    // ---- 布局/设备 ----
    std::vector<std::vector<int>>* events_offsets = nullptr;  // 批扫描会临时改写后还原
    std::vector<std::vector<int>>* amp_offsets = nullptr;
    const std::vector<int>* n_slvectors = nullptr;
    int n_amplitudes = 0;
    int n_polar = 0;
    int n_gpus = 0;
    int primary_dev = 0;
    bool float_amps = false;
    // Phase 2C：批扫描 chunk 大小，由调用方从 FitExecutionPlan::batch_scan_events
    // 传入（CTPWA_TRUTH_BATCH 已在计划构建期读取；本层不再读 env / 查空闲显存）。
    // 0 = 未提供（兼容非 analysis 调用方）→ 使用 100000。
    int batch_size = 0;
    // Phase 2C 复审加固：批扫描 workspace（ws_complex/ws_matrix/ws_upcast/
    // ws_weights）实际分配字节的每卡峰值输出（可选；不拥有）。
    //   * 非空时按 GPU 计算本次实际同时存活的 workspace 字节，并与
    //     (*workspace_peak_bytes)[g] 取 max（向量不足 n_gpus 时自动 resize 补 0）；
    //   * analysis 传入自己的 scan_workspace_peak_bytes_（primary 另加 theta_dev
    //     字节，见 computeFileBatchIntegralsAtTheta），refreshMemoryLedger 记入
    //     ledger region scan_workspace；
    //   * 不参与任何分配/分块决策（chunk 仍只来自 batch_size）。
    std::vector<std::size_t>* workspace_peak_bytes = nullptr;
    // 可选：Gram 模式（矩阵误差用）。两个 host 缓冲长度必须 == n_amplitudes²
    // 且预零；非空时只做“批振幅 + B = Σw A A^H”累加，跳过 computeTruthIntegrals
    // 的 BF 收缩（中心/扰动矩阵改由调用方在 host 上用 B 做小矩阵收缩）。
    // 仅 double 精度 .so 支持，且要求 n_amp² 放得进 ws_matrix（调用方先判断）。
    // 置位时 computeFileBatchIntegrals 不写 out_*（调用方传 nullptr）。
    // CUDA 下 nA<=31 且 ws_matrix 尾部能放下 partial 时优先用 FastGram 融合核
    // （无需 float2→double 上转表；partial 复用 ws_matrix，不增加持久分配）；
    // 否则回退原有 cuBLAS ZGEMM 路径（CTPWA_FAST_GRAM=0 可强制回退做 A/B）。
    std::vector<double>* gram_re = nullptr;
    std::vector<double>* gram_im = nullptr;
    // 可选：θ 交叉导数矩阵（矩阵误差用）。非空时每个 batch 在振幅求值后、任何
    // 权重缩放/Gram/BF 收缩前调用 theta_cross；回调把本批的原始 dI_θ 累加到
    // theta_dI（host, [n_theta][npartials²]，调用方预零）。当前仅 double .so
    // 的矩阵误差路径提供。
    std::vector<double>* theta_dI = nullptr;
    std::function<void(const MultiGpuStorage<ctComplex>&,
                       const std::vector<int>&, int,
                       const std::vector<double*>&)> theta_cross;
    // ---- 算法回调 ----
    std::function<std::vector<double>()> current_theta_host;
    // 用显式 θ 覆盖算振幅（Vp4 → 每 GPU 的振幅缓冲）
    std::function<MultiGpuStorage<ctComplex>(
        const std::vector<std::map<std::string, std::vector<LorentzVector>>>&,
        int, const double*)> calculate_amplitudes;
};

// 返回该文件 key 的总权重（Σw）；积分结果写进 out_*（见调用点的块布局说明）。
double computeFileBatchIntegrals(const BatchIntegralCtx& ctx,
                                 const std::string& file_key,
                                 const torch::Tensor& ev_center,
                                 const std::vector<torch::Tensor>& ev_perturbed_p,
                                 const std::vector<torch::Tensor>& ev_perturbed_m,
                                 double* out_partial,
                                 double* out_scattering,
                                 double* out_square,
                                 double* out_p_partial,
                                 double* out_p_scattering,
                                 double* out_m_partial,
                                 double* out_m_scattering,
                                 int npartials);

}  // namespace ctpwa
