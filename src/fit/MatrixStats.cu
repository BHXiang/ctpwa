// src/MatrixStats.cu — 矩阵统计实现（纯张量数学，见 include/MatrixStats.h）
#include <MatrixStats.h>

#include <algorithm>
#include <cmath>
#include <vector>

namespace ctpwa {

namespace {

// 对给定自由方向集合求 H[free,free] 的逆；失败/非正定返回空并把 ok=false。
torch::Tensor freeBlockCovariance(const torch::Tensor& H,
                                  const std::vector<int64_t>& free_all,
                                  bool& ok)
{
    ok = false;
    auto empty = torch::empty({0, 0},
        torch::TensorOptions().dtype(torch::kFloat64));
    if (H.numel() == 0) return empty;
    TORCH_CHECK(H.dim() == 2 && H.size(0) == H.size(1),
        "hessian 必须是方阵，收到 dim=", H.dim(),
        " size0=", H.dim() > 0 ? H.size(0) : -1);
    if (free_all.empty()) { ok = true; return empty; }
    TORCH_CHECK(H.size(0) > *std::max_element(free_all.begin(), free_all.end()),
        "hessian 维度 ", H.size(0), " 小于自由参数最大下标 ",
        *std::max_element(free_all.begin(), free_all.end()));

    auto idx = torch::tensor(free_all, torch::kInt64).to(H.device());
    torch::Tensor Hf = H.index_select(0, idx).index_select(1, idx)
                           .to(torch::kCPU).contiguous();
    Hf = 0.5 * (Hf + Hf.transpose(0, 1));

    double scale = Hf.diagonal().abs().max().item<double>();
    if (!(scale > 0.0) || !std::isfinite(scale)) return empty;
    double emin = 0.0;
    try {
        auto eigs = torch::linalg_eigvalsh(Hf);
        emin = eigs[0].item<double>();
    } catch (const std::exception& e) {
        std::cerr << "[ctpwa] Hessian 特征分解失败（" << e.what()
                  << "），按非正定处理" << std::endl;
        return empty;
    }
    // 联合自由块必须正定；阈值按联合块量级缩放（耦合曲率可能远大于 θ）。
    if (!(emin > 1e-12 * scale)) return empty;
    try {
        torch::Tensor cov_full = torch::linalg_inv(Hf);
        ok = true;
        return cov_full;
    } catch (const std::exception& e) {
        std::cerr << "[ctpwa] Hessian 求逆失败（" << e.what()
                  << "），跳过参数误差" << std::endl;
        return empty;
    }
}

}  // namespace

torch::Tensor couplingCovariance(const torch::Tensor& H, int n,
                                 int& nf_out, bool& ok)
{
    ok = false;
    nf_out = 0;
    const int n2 = 2 * n;
    std::vector<int64_t> free_c;
    for (int j = 0; j < n2; ++j)
        if (j != 0 && j != n) free_c.push_back(j);
    nf_out = (int)free_c.size();
    TORCH_CHECK(H.size(0) >= n2,
        "hessian 维度 ", H.size(0), " 小于耦合参数维度 ", n2);
    auto empty = torch::empty({0, 0},
        torch::TensorOptions().dtype(torch::kFloat64));
    if (nf_out == 0) { ok = true; return empty; }

    std::vector<int64_t> free_all = free_c;
    for (int t = n2; t < (int)H.size(0); ++t) free_all.push_back(t);
    torch::Tensor cov_full = freeBlockCovariance(H, free_all, ok);
    if (!ok) return empty;
    return cov_full.slice(0, 0, nf_out).slice(1, 0, nf_out).contiguous();
}

torch::Tensor matrixErrorCovariance(const torch::Tensor& H, int n, int ntheta,
                                    std::vector<int64_t>& free_all, bool& ok)
{
    ok = false;
    free_all.clear();
    auto empty = torch::empty({0, 0},
        torch::TensorOptions().dtype(torch::kFloat64));
    const int n2 = 2 * n;
    TORCH_CHECK(ntheta >= 0, "ntheta 不能为负: ", ntheta);
    TORCH_CHECK(H.dim() == 2 && H.size(0) == H.size(1),
        "hessian 必须是方阵，收到 dim=", H.dim(),
        " size0=", H.dim() > 0 ? H.size(0) : -1);
    TORCH_CHECK(H.size(0) == n2 + ntheta,
        "hessian 维度 ", H.size(0), " != 2*n_coupling + n_theta = ",
        n2 + ntheta);
    for (int j = 0; j < n2; ++j)
        if (j != 0 && j != n) free_all.push_back(j);
    for (int k = 0; k < ntheta; ++k) free_all.push_back(n2 + k);
    if (free_all.empty()) { ok = true; return empty; }
    return freeBlockCovariance(H, free_all, ok);
}

}  // namespace ctpwa
