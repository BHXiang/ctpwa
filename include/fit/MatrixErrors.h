// include/MatrixErrors.h — 干涉矩阵的统计误差传播（显式输入 + 少量回调）
//
// P4：`analysis::computeMatrixErrors` 原来很重，且会临时改写 θ 做中心差分。
// 当前实现把输入显式化（状态走结构体字段，行为走回调），同时把矩阵误差改为
// 解析耦合导数 + θ 交叉 Gram + 联合 Hessian 全协方差的线性化传播；旧的 ±ε 差分
// 仅作为 float / 无回调 / 非 Gram 的兼容回退保留。
//
// 这也是 P4 反复用的模板：字段 = 它真正读的状态，回调 = 它真正调用的算法。
// 编译器会逐个字段检查调用方有没有漏；漏了直接编译错，而不是运行时错。
#pragma once

#include <torch/extension.h>

#include <complex>
#include <functional>
#include <string>
#include <vector>

namespace ctpwa {

struct MatrixErrorCtx {
    // ---- 只读状态（指向 analysis 持有的数据）----
    const std::vector<std::vector<int>>* events = nullptr;       // 每 GPU 的 phsp 事件数
    const std::vector<double*>* phsp_weights = nullptr;          // 每 GPU phsp 权重（可空 = 等权）
    const std::vector<int>* n_slvectors = nullptr;               // 每分波的振幅数（分块边界）
    const void* d_phsp_matrix = nullptr;                         // B̄：ctComplex*（float 档）
    const void* d_phsp_matrix_double = nullptr;                  // B̄：cuDoubleComplex*（优先）
    int n_amplitudes = 0;
    int n_theta = 0;          // 自由共振态参数个数
    int primary_dev = 0;
    bool has_gen = false;     // 是否有 phsp_truth（除重建侧外的产生侧样本）

    // ---- 行为回调（这些确实属于 analysis 的算法，本轮不搬）----
    std::function<int()> n_vector;                                        // getNVector()
    std::function<torch::Tensor(const torch::Tensor&)> free_params_to_amplitudes;
    // 可选：解析耦合导数。给出统一参数 params（device float64）与方向 g
    // （[0,2n) 的 unified 布局；调用方只对自由方向请求），返回 CPU complex
    // 向量 ∂v/∂p_g（长度 n_amplitudes）。仅 double .so 且调用方提供时启用；
    // 否则 MatrixErrors 退回旧的 ±ε 中心差分。
    std::function<torch::Tensor(const torch::Tensor&, int64_t)> coupling_derivative;
    std::function<torch::Tensor(const torch::Tensor&)> hessian;           // getHessian(params)
    std::function<void(const torch::Tensor&)> set_theta;                  // 中心差分时改 theta
    std::function<torch::Tensor()> get_theta;                             // 还原用
    // 一趟全样本积分：样本名 + 振幅向量 → 对角/散射矩阵（npartials×npartials）
    std::function<void(const std::string&, const torch::Tensor&,
                       double*, double*, int)> batch_integrals;
    // 耦合方向 FD 回退需要扰动振幅（每方向一对 ±）与更多输出块；
    // 形状与 analysis::computeFileBatchIntegrals 一致，便于直接转发。
    std::function<double(const std::string&, const torch::Tensor&,
                         const std::vector<torch::Tensor>&,
                         const std::vector<torch::Tensor>&,
                         double*, double*, double*,
                         double*, double*, double*, double*, int,
                         std::vector<double>*)> batch_integrals_full;
    // 可选：一趟全样本 Gram（B = Σw A A^H，host 长度 n_amp² 的 re/im，预零）。
    // 提供时跳过 batch_integrals_full 的 2·n_free 趟 BF 收缩，改在 host 用 B
    // 收缩出中心与所有扰动方向的矩阵。不支持时（float .so / 批容量不足）留空，
    // 调用方退回 batch_integrals_full。
    std::function<double(const std::string&, const torch::Tensor&,
                         std::vector<double>&, std::vector<double>&,
                         std::vector<double>*)> batch_gram;
    // 可选：重建侧 θ 交叉导数（resident phsp 段直接消费已有 A/d_dF 表，不再扫
    // 样本）。给出统一 params 与 host 耦合向量 v，返回 [n_theta][np²] 原始 dI；
    // 返回空表示当前环境不支持（调用方把 θ 列留 0，协方差仍用完整自由块，
    // 此时与旧的"耦合边际协方差"行为等价）。
    std::function<std::vector<double>(const torch::Tensor&,
                                      const std::vector<std::complex<double>>&)>
        resident_theta_dI;
};

// 产生侧中心积分（与误差扫描同一趟得到）。writeResult 需要 interference_gen 时
// 可以请 computeMatrixErrors 顺手带出，避免对 phsp_truth 再扫一遍全样本。
struct MatrixErrorTruthCenter {
    std::vector<double> diag;   // [npartials] Σw|A_i|²
    std::vector<double> off;    // [npartials²] 完整散射矩阵（对角 = 2Σw|A_i|²）
    double N = 0.0;             // Σw
    double W = 0.0;             // gramTotal(diag, off)
    bool valid = false;         // 本次调用确实对 phsp_truth 跑了扫描
};

// 返回 {rec 误差矩阵, gen 误差矩阵}；任一侧不可用时返回空张量 [0,0]。
// truth_center 非空且配置了 phsp_truth 时，把中心积分填进去（即使没有自由方向/
// 协方差不可用，也会用同一趟扫描给出中心积分，供 writeResult 复用）。
std::vector<torch::Tensor> computeMatrixErrors(const MatrixErrorCtx& ctx,
                                               const torch::Tensor& params,
                                               const torch::Tensor& hessian_in,
                                               MatrixErrorTruthCenter* truth_center = nullptr);

}  // namespace ctpwa
