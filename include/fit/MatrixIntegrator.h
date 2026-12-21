// include/fit/MatrixIntegrator.h — 干涉矩阵积分（重建侧 Gram / 产生侧 truth）
//
// 从 writeResult 抽出的全样本矩阵积分。它不再直接读 analysis 状态：数据文件
// 是否存在由调用方给布尔量，两个积分路径由回调提供（便于单测/复用）。
#pragma once

#include <torch/extension.h>

#include <functional>
#include <string>
#include <vector>

namespace ctpwa {

struct MatrixIntegratorCtx {
    int npartials = 0;
    bool want_raw = true;
    bool has_phsp = false;
    bool has_phsp_truth = false;
};

struct MatrixIntegratorOps {
    // (vector, W_out, N_out) → Gram 矩阵（或调用方实现的等价物）
    std::function<torch::Tensor(const torch::Tensor&, double*, double*)> phsp_matrix;
    // (sample_key, vector, diag, off, npartials) → Σw
    std::function<double(const std::string&, const torch::Tensor&,
                         double*, double*, int)> file_integrals;
};

struct InterferenceMatrixResult {
    std::vector<double> P_diag, P_off, T_diag, T_off;
    double N_rec = 0.0, N_gen = 0.0;
    double W_rec = 0.0, W_gen = 0.0;
    bool have_truth = false;
};

InterferenceMatrixResult integrateInterferenceMatrices(
    const MatrixIntegratorCtx& ctx, const MatrixIntegratorOps& ops,
    const torch::Tensor& extended_vector);

}  // namespace ctpwa
