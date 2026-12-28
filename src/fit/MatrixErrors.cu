// src/MatrixErrors.cu — 见 include/MatrixErrors.h
#include <MatrixErrors.h>

#include "ComplexType.h"
#include "BackendHelpers.h"
#include "MatrixStats.h"
#include "PrecCpx.h"

#include <cuda_runtime.h>
#include "DeviceGuard.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <iostream>
#include <vector>

namespace ctpwa {

namespace {

// 与 MatrixIntegrator::gramTotal 同序（先全部对角、再上三角），保证同一趟扫描
// 产出的 W 与之前 MatrixIntegrator 单独扫描时逐位一致。
double gramTotal(const double* diag, const double* off, int npartials)
{
    double w = 0.0;
    for (int i = 0; i < npartials; ++i) w += diag[(size_t)i];
    for (int i = 0; i < npartials; ++i)
        for (int j = i + 1; j < npartials; ++j)
            w += off[(size_t)i * npartials + (size_t)j];
    return w;
}

}  // namespace

std::vector<torch::Tensor> computeMatrixErrors(const MatrixErrorCtx& ctx,
                                               const torch::Tensor& params,
                                               const torch::Tensor& hessian_in,
                                               MatrixErrorTruthCenter* truth_center)
{
        ctpwa::ensure_device(ctx.primary_dev);
        TORCH_CHECK(ctpwa_is_cuda_like(params) && params.dtype() == torch::kFloat64,
            "params 必须是当前后端设备上的 float64 统一参数 [Re p, Im p, θ]");
        const int n = ctx.n_vector();
        const int ntheta = ctx.n_theta;
        TORCH_CHECK(params.numel() == 2 * n + ntheta,
            "params 长度 ", params.numel(), " != 2*n_coupling + n_theta = ",
            2 * n + ntheta);
        const int npartials = (*ctx.n_slvectors).size();
        auto opts2d = torch::TensorOptions().dtype(torch::kFloat64);
        // 缺 phsp_truth（只有重建侧样本）时仍给 rec 侧误差，gen 侧返回空。
        // 空样本/零相干总额在中心扫描后也会把 has_gen 降为 false。
        const bool has_truth_sample = ctx.has_gen;
        bool has_gen = ctx.has_gen;
        // 误差扫描会在内部反复改 theta 镜像（每个 θ 方向的 ±ε）。出函数必须还原，
        // 否则后续 getFitFractionMatrix / getFitFractions / writeResult 会拿扰动过的
        // θ 算振幅（实测残留会让份额第 5 位就偏）。
        const torch::Tensor theta_saved = ctx.get_theta();
        auto restoreTheta = [&]() { ctx.set_theta(theta_saved); };
        // 异常路径也必须还原 θ：逐方向扫描会改 theta 镜像。
        auto theta_guard = makeScopeExit([&]() { ctx.set_theta(theta_saved); });
        // 读 B̄ 权重时按 GPU 循环会把 current device 留在最后一张卡。
        auto dev_guard = makeScopeExit([&]() { ctpwa::ensure_device(ctx.primary_dev); });

        // ---- 统一 Hessian → Cov（全部自由方向：耦合 + θ）----
        torch::Tensor H = hessian_in;
        if (H.numel() == 0) H = ctx.hessian(params);
        TORCH_CHECK(H.dtype() == torch::kFloat64, "hessian 必须是 float64");
        TORCH_CHECK(H.size(0) == 2 * n + ntheta, "hessian 维度与 params 不一致: ",
            H.size(0), " vs ", 2 * n + ntheta);

        // 完整误差传播：J 的列 = 耦合自由方向 + 全部 θ 方向；协方差取联合
        // Hessian 自由块 [inv(H_joint)] 的全块（不是只取耦合子块，也不是
        // inv(H_cc) 条件协方差）。若某侧 θ 交叉导数不可用（float/fallback），
        // 该侧 J 的 θ 列为 0；用全块协方差时等价于旧的耦合边际协方差口径。
        std::vector<int64_t> free_idx;
        for (int j = 0; j < 2 * n; ++j)
            if (j != 0 && j != n) free_idx.push_back(j);      // 参考方向固定
        const int nf = (int)free_idx.size();
        bool cov_ok = false;
        std::vector<int64_t> free_all;
        torch::Tensor cov = matrixErrorCovariance(H, n, ntheta, free_all, cov_ok);
        TORCH_CHECK((int)free_all.size() == nf + ntheta,
            "computeMatrixErrors: 自由方向计数不一致");
        const int ncol = nf + ntheta;
        const bool want_errors = ncol > 0 && cov_ok;

        // 没有误差可写、也不需要顺手带出中心积分：保持旧的早退语义。
        if (!want_errors && truth_center == nullptr) {
            if (ncol == 0) {
                // 全固定配置（常见：只画图不拟合、或参数全被 fix_var 锁死）——
                // 没有参数误差可言，返回空让调用方跳过，绝不能把 writeResult 弄挂。
                std::cout << "[ctpwa] 参数误差矩阵: 无自由参数方向，跳过" << std::endl;
            } else {
                std::cerr << "[ctpwa] 参数误差矩阵: 联合 Hessian 自由块非正定或求逆失败"
                             "（min eig / 数值问题），不写误差矩阵" << std::endl;
            }
            restoreTheta();
            return { torch::empty({0, 0}, opts2d), torch::empty({0, 0}, opts2d) };
        }
        const double* h_cov = want_errors ? cov.data_ptr<double>() : nullptr;

        // ---- 中心振幅向量（误差/中心积分共用；自由耦合 p → 扩展振幅 v）----
        auto cpl_from = [&](const torch::Tensor& pu) {
            return torch::complex(pu.slice(0, 0, n).to(TORCH_FLOAT),
                                  pu.slice(0, n, 2 * n).to(TORCH_FLOAT)).contiguous();
        };
        const torch::Tensor ev_center = ctx.free_params_to_amplitudes(cpl_from(params));

        // ---- 耦合方向：解析（rec 由常驻 B̄、gen 一趟扫描）；θ 用 dA/dθ 交叉核 ----
        // 成本：rec 耦合 = 0 趟；gen 耦合 = 1 趟（与中心同批，不再 2·n_free 趟）；
        // θ 交叉核搭在 gen 同趟扫描 + resident 已有 d_dF 上，也不增加全样本扫描。
        const int np = npartials;          // 分波数（矩阵维度）
        const int namp = ctx.n_amplitudes;    // 振幅数（B̄ 的维度；多 LS 时 > np）
        // Gram 模式：double .so 且调用方提供了 batch_gram（B 复用批扫描 ws_matrix）。
        const bool use_gram = !ctIsFloatComplex && static_cast<bool>(ctx.batch_gram);

        // 用 host 上的 Gram B（row-major namp×namp，re/im 分开）收缩出分波矩阵：
        //   M_ii = Σw|A_i|²，M_ij = Σw·2Re(A_iA_j*)（scale=1 时是原始积分；
        //   phsp 的 B̄ 已按 W_total 归一，scale=W_total_rec 还原原始积分）。
        auto contractHostGram = [&](const torch::Tensor& vec, const double* Br,
                                    const double* Bi, double scale,
                                    std::vector<double>& Mout, double& Wsum) {
            auto vc = vec.detach().to(torch::kCPU).contiguous();
            TORCH_CHECK(vc.scalar_type() == TORCH_COMPLEX,
                "contractHostGram: vector dtype 与 .so 复数精度不一致");
            const ctC10Complex* v =
                reinterpret_cast<const ctC10Complex*>(vc.data_ptr());
            const int npart = (int)(*ctx.n_slvectors).size();
            std::vector<int> pst(npart + 1, 0);
            for (int p = 0; p < npart; ++p) pst[p + 1] = pst[p] + (*ctx.n_slvectors)[p];
            Mout.assign((size_t)npart * npart, 0.0);
            Wsum = 0.0;
            for (int p = 0; p < npart; ++p)
                for (int q = 0; q < npart; ++q) {
                    std::complex<double> acc(0.0, 0.0);
                    for (int k = pst[p]; k < pst[p + 1]; ++k)
                        for (int l = pst[q]; l < pst[q + 1]; ++l) {
                            std::complex<double> b(Br[(size_t)k * namp + l],
                                                   Bi[(size_t)k * namp + l]);
                            const std::complex<double> vk(v[k].real(), v[k].imag());
                            const std::complex<double> vl(v[l].real(), v[l].imag());
                            acc += vk * std::conj(vl) * std::conj(b);
                        }
                    double val = (p == q ? 1.0 : 2.0) * acc.real() * scale;
                    Mout[(size_t)p * npart + q] = val;
                    if (p == q || q > p) Wsum += val;
                }
        };

        using cd = std::complex<double>;
        auto toHostVec = [&](const torch::Tensor& vec) {
            auto vc = vec.detach().to(torch::kCPU).contiguous();
            TORCH_CHECK(vc.scalar_type() == TORCH_COMPLEX,
                "toHostVec: vector dtype 与 .so 复数精度不一致");
            const ctC10Complex* p =
                reinterpret_cast<const ctC10Complex*>(vc.data_ptr());
            std::vector<cd> out((size_t)vc.numel());
            for (int64_t i = 0; i < vc.numel(); ++i)
                out[(size_t)i] = cd(p[i].real(), p[i].imag());
            return out;
        };
        // Host 版（std::complex<double>）二次型收缩：与 contractHostGram 同公式；
        // Re(v^H B v) 与旧实现的共轭写法实部一致。
        auto contractGramHost = [&](const std::vector<cd>& v, const double* Br,
                                    const double* Bi, double scale,
                                    std::vector<double>& Mout, double& Wsum) {
            const int npart = (int)(*ctx.n_slvectors).size();
            std::vector<int> pst(npart + 1, 0);
            for (int p = 0; p < npart; ++p) pst[p + 1] = pst[p] + (*ctx.n_slvectors)[p];
            TORCH_CHECK((int)v.size() == namp, "contractGramHost: vector size ",
                        v.size(), " != n_amp ", namp);
            Mout.assign((size_t)npart * npart, 0.0);
            Wsum = 0.0;
            for (int p = 0; p < npart; ++p)
                for (int q = 0; q < npart; ++q) {
                    cd acc(0.0, 0.0);
                    for (int k = pst[p]; k < pst[p + 1]; ++k)
                        for (int l = pst[q]; l < pst[q + 1]; ++l) {
                            const cd b(Br[(size_t)k * namp + l],
                                       Bi[(size_t)k * namp + l]);
                            acc += std::conj(v[(size_t)k]) * b * v[(size_t)l];
                        }
                    double val = (p == q ? 1.0 : 2.0) * acc.real() * scale;
                    Mout[(size_t)p * npart + q] = val;
                    if (p == q || q > p) Wsum += val;
                }
        };
        // 解析耦合导数：dI = c Re(dv^H B v + v^H B dv)，dW = gramTotal(dI)。
        // 与 contractGramHost 使用同一 B 存储约定/同一 scale，故 dF 公式
        // (W dI - I dW)/W² 可直接与中心矩阵 I/W 配套。
        auto contractGramDerivHost = [&](const std::vector<cd>& v,
                                         const std::vector<cd>& dv,
                                         const double* Br, const double* Bi,
                                         double scale,
                                         std::vector<double>& dMout,
                                         double& dWsum) {
            const int npart = (int)(*ctx.n_slvectors).size();
            std::vector<int> pst(npart + 1, 0);
            for (int p = 0; p < npart; ++p) pst[p + 1] = pst[p] + (*ctx.n_slvectors)[p];
            TORCH_CHECK((int)v.size() == namp && (int)dv.size() == namp,
                        "contractGramDerivHost: vector size mismatch");
            dMout.assign((size_t)npart * npart, 0.0);
            for (int p = 0; p < npart; ++p)
                for (int q = 0; q < npart; ++q) {
                    cd acc(0.0, 0.0);
                    for (int k = pst[p]; k < pst[p + 1]; ++k)
                        for (int l = pst[q]; l < pst[q + 1]; ++l) {
                            const cd b(Br[(size_t)k * namp + l],
                                       Bi[(size_t)k * namp + l]);
                            acc += std::conj(dv[(size_t)k]) * b * v[(size_t)l]
                                 + std::conj(v[(size_t)k]) * b * dv[(size_t)l];
                        }
                    dMout[(size_t)p * npart + q] =
                        (p == q ? 1.0 : 2.0) * acc.real() * scale;
                }
            dWsum = 0.0;
            for (int p = 0; p < npart; ++p) {
                dWsum += dMout[(size_t)p * npart + p];
                for (int q = p + 1; q < npart; ++q)
                    dWsum += dMout[(size_t)p * npart + q];
            }
        };
        const bool analytic_coupling =
            !ctIsFloatComplex && static_cast<bool>(ctx.coupling_derivative);

        // 自由耦合方向（参考方向 Re v0 / Im v0 固定）
        std::vector<int64_t> dir_idx;
        std::vector<double> eps_d;
        std::vector<torch::Tensor> ev_p, ev_m;
        if (want_errors) {
            auto p_cpu = params.detach().to(torch::kCPU).contiguous();
            const double* h_p = p_cpu.data_ptr<double>();
            for (int j = 0; j < 2 * n; ++j)
                if (j != 0 && j != n) dir_idx.push_back(j);
            const int nd = (int)dir_idx.size();
            // FD 扰动只在仍需中心差分的分支构造：
            //   * rec：无解析导数回调时；
            //   * gen：非 Gram 路径，或 Gram 路径但无解析导数回调时。
            const bool use_gram_scan = !ctIsFloatComplex &&
                                       static_cast<bool>(ctx.batch_gram);
            const bool gen_fd_needed =
                has_truth_sample && (!use_gram_scan || !analytic_coupling);
            const bool rec_fd_needed = !analytic_coupling;
            if (gen_fd_needed || rec_fd_needed) {
                eps_d.assign(nd, 1e-6);
                ev_p.resize(nd);
                ev_m.resize(nd);
                for (int d = 0; d < nd; ++d) {
                    const int64_t g = dir_idx[d];
                    eps_d[d] = 5e-6 * std::max(std::abs(h_p[g]), 1.0);
                    torch::Tensor pp = params.clone(), pm = params.clone();
                    pp[g] += eps_d[d];
                    pm[g] -= eps_d[d];
                    ev_p[d] = ctx.free_params_to_amplitudes(cpl_from(pp));
                    ev_m[d] = ctx.free_params_to_amplitudes(cpl_from(pm));
                }
            }
        }
        const int nd = (int)dir_idx.size();

        // ---- 产生侧：一趟扫描，同时给出中心与所有方向的 ± ----
        // 即使没有自由方向/协方差不可用，只要调用方要中心积分，也走同一趟扫描。
        std::vector<double> C_diag(np, 0.0), C_off((size_t)np * np, 0.0);
        std::vector<double> P_diag((size_t)nd * np, 0.0), P_off((size_t)nd * np * np, 0.0);
        std::vector<double> M_diag((size_t)nd * np, 0.0), M_off((size_t)nd * np * np, 0.0);
        std::vector<double> gram_re, gram_im;
        // 产生侧 θ 交叉导数（原始 dI，[ntheta][np²]）：与中心/扰动同一趟扫描。
        std::vector<double> theta_dI_gen;
        const bool theta_gen_wanted =
            want_errors && ntheta > 0 && has_truth_sample && !ctIsFloatComplex;
        if (theta_gen_wanted)
            theta_dI_gen.assign((size_t)ntheta * np * np, 0.0);
        std::vector<double>* theta_gen_ptr =
            theta_gen_wanted ? &theta_dI_gen : nullptr;
        bool gen_from_gram = false;
        double Wg = 0.0, Ngen = 0.0;
        if (has_truth_sample) {
            if (use_gram) {
                // 一趟扫描：只累加 B = Σw A A^H（host, n_amp²）。中心与所有扰动
                // 矩阵随后用同一 B 收缩；不再跑 2·n_free 趟 BF 收缩。
                const size_t n2 = (size_t)namp * namp;
                gram_re.assign(n2, 0.0);
                gram_im.assign(n2, 0.0);
                Ngen = ctx.batch_gram("phsp_truth", ev_center, gram_re, gram_im,
                                      theta_gen_ptr);
                std::vector<double> centerM;
                double Wsum_center = 0.0;
                contractHostGram(ev_center, gram_re.data(), gram_im.data(), 1.0,
                                 centerM, Wsum_center);
                C_diag.assign(np, 0.0);
                C_off.assign((size_t)np * np, 0.0);
                for (int i = 0; i < np; ++i) {
                    C_diag[i] = centerM[(size_t)i * np + i];
                    for (int j = 0; j < np; ++j)
                        C_off[(size_t)i * np + j] = (i == j)
                            ? 2.0 * C_diag[i] : centerM[(size_t)i * np + j];
                }
                gen_from_gram = true;
            } else if (want_errors) {
                Ngen = ctx.batch_integrals_full("phsp_truth", ev_center, ev_p, ev_m,
                    C_diag.data(), C_off.data(), nullptr,
                    P_diag.data(), P_off.data(), M_diag.data(), M_off.data(), np,
                    theta_gen_ptr);
            } else {
                Ngen = ctx.batch_integrals_full("phsp_truth", ev_center,
                    std::vector<torch::Tensor>{}, std::vector<torch::Tensor>{},
                    C_diag.data(), C_off.data(), nullptr,
                    nullptr, nullptr, nullptr, nullptr, np, nullptr);
            }
            Wg = gramTotal(C_diag.data(), C_off.data(), np);
            if (truth_center != nullptr) {
                truth_center->diag = C_diag;
                truth_center->off = C_off;
                truth_center->N = Ngen;
                truth_center->W = Wg;
                truth_center->valid = true;
            }
            if (want_errors && (!(Wg > 0.0) || !std::isfinite(Wg))) {
                // 空 phsp_truth（或退化权重/耦合）不应抹掉有效的 rec 结果。
                // 中心 writeResult 本来就不会写 W=0 的 gen 表；这里同样只
                // 跳过 gen_err，不抛出异常打断整个文件。
                std::cerr << "[ctpwa] phsp_truth 相干总额非正/非有限，"
                             "跳过 interference_gen_err" << std::endl;
                has_gen = false;
            }
        }

        if (!want_errors) {
            // 只带中心积分：没有误差矩阵可写。
            restoreTheta();
            return { torch::empty({0, 0}, opts2d), torch::empty({0, 0}, opts2d) };
        }

        // 重建侧：常驻 B̄ 拷一次 host，之后每个方向只是 n×n 收缩（0 趟）
        std::vector<double> Br, Bi;
        double W_total_rec = 0.0;
        {
            ctpwa::ensure_device(ctx.primary_dev);
            Br.resize((size_t)namp * namp);
            Bi.resize((size_t)namp * namp);
            if (ctx.d_phsp_matrix_double != nullptr) {
                std::vector<cuDoubleComplex> tmp((size_t)namp * namp);
                cudaMemcpy(tmp.data(), ctx.d_phsp_matrix_double,
                           tmp.size() * sizeof(cuDoubleComplex), cudaMemcpyDeviceToHost);
                for (size_t k = 0; k < tmp.size(); ++k) { Br[k] = tmp[k].x; Bi[k] = tmp[k].y; }
            } else {
                std::vector<ctComplex> tmp((size_t)namp * namp);
                cudaMemcpy(tmp.data(), ctx.d_phsp_matrix, tmp.size() * sizeof(ctComplex),
                           cudaMemcpyDeviceToHost);
                for (size_t k = 0; k < tmp.size(); ++k) { Br[k] = (double)tmp[k].x; Bi[k] = (double)tmp[k].y; }
            }
            for (size_t g = 0; g < (*ctx.events).size(); ++g) {
                int nP = (*ctx.events)[g][0];
                if (nP == 0) continue;
                if (g < (*ctx.phsp_weights).size() && (*ctx.phsp_weights)[g] != nullptr) {
                    ctpwa::DeviceGuard dev_guard((int)g);
                    std::vector<double> hw(nP);
                    cudaMemcpy(hw.data(), (*ctx.phsp_weights)[g], nP * sizeof(double),
                               cudaMemcpyDeviceToHost);
                    for (double x : hw) W_total_rec += x;
                } else {
                    W_total_rec += (double)nP;
                }
            }
        }
        // 空 phsp / 权重和为 0：没有重建侧矩阵，也就不该写 rec_err。
        const bool has_rec = W_total_rec > 0.0;

        // ---- Jacobian：[ncol][np][np]，列顺序 = 耦合自由方向 + θ 槽 ----
        std::vector<double> Jrec((size_t)ncol * np * np, 0.0);
        std::vector<double> Jgen((size_t)ncol * np * np, 0.0);
        // 解析耦合导数 / θ 交叉导数共用：中心 v host + 原始中心 I/W（与 B/weights
        // 同 scale）。参考方向 Re v0 / Im v0 固定，不进 J，但 v 仍是完整向量。
        std::vector<cd> v_center_host;
        std::vector<double> Irec_center, Igen_center;
        double Wrec_center = 0.0, Wgen_center = 0.0;
        const bool rec_analytic = analytic_coupling && has_rec;
        const bool gen_analytic = analytic_coupling && has_gen && gen_from_gram;
        const bool theta_rec_possible =
            want_errors && ntheta > 0 && !ctIsFloatComplex && has_rec &&
            static_cast<bool>(ctx.resident_theta_dI);
        const bool theta_gen_possible = theta_gen_wanted && has_gen;
        if (rec_analytic || gen_analytic || theta_rec_possible || theta_gen_possible)
            v_center_host = toHostVec(ev_center);
        if ((rec_analytic || theta_rec_possible) && has_rec) {
            TORCH_CHECK((int)v_center_host.size() == namp,
                "MatrixErrors: analytic v size != n_amplitudes");
            contractGramHost(v_center_host, Br.data(), Bi.data(), W_total_rec,
                             Irec_center, Wrec_center);
        }
        if ((gen_analytic || theta_gen_possible) && has_gen) {
            Igen_center.assign((size_t)np * np, 0.0);
            for (int i = 0; i < np; ++i)
                for (int j = 0; j < np; ++j)
                    Igen_center[(size_t)i * np + j] = (i == j)
                        ? C_diag[(size_t)i]
                        : C_off[(size_t)i * np + j];
            Wgen_center = Wg;
        }
        // 重建侧 θ 交叉导数：直接消费 resident A/d_dF，不再扫样本。
        std::vector<double> theta_dI_rec;
        if (theta_rec_possible) {
            theta_dI_rec = ctx.resident_theta_dI(params, v_center_host);
            if (!theta_dI_rec.empty() &&
                theta_dI_rec.size() != (size_t)ntheta * np * np) {
                std::cerr << "[ctpwa] resident θ 交叉导数长度不一致，忽略 θ 项"
                          << std::endl;
                theta_dI_rec.clear();
            }
        }
        // θ 交叉核按 (p,q) 线程只累加 2·c·Re(conj(dψ_p)ψ_q)（每个方向写两份）；
        // 正确 dI_pq = c·[Re(conj(dψ_p)ψ_q)+Re(conj(ψ_p)dψ_q)]，第二项恰为
        // 反向线程的 T_qp。因此把 (p,q)/(q,p) 取平均即得对称 dI；对角不变。
        auto symmetrizeThetaDI = [&](std::vector<double>& dI) {
            if (dI.empty()) return;
            for (int t = 0; t < ntheta; ++t) {
                double* M = dI.data() + (size_t)t * np * np;
                for (int p = 0; p < np; ++p)
                    for (int q = p + 1; q < np; ++q) {
                        const double m = 0.5 * (M[(size_t)p * np + q] +
                                                M[(size_t)q * np + p]);
                        M[(size_t)p * np + q] = m;
                        M[(size_t)q * np + p] = m;
                    }
            }
        };
        symmetrizeThetaDI(theta_dI_rec);
        symmetrizeThetaDI(theta_dI_gen);
        // 每个方向 ± 的相干总额（gen FD 非 Gram 路径）先算好，避免内层重复求和。
        std::vector<double> Wp_gen(nd, 0.0), Wm_gen(nd, 0.0);
        if (has_gen && !gen_from_gram) {
            for (int d = 0; d < nd; ++d) {
                Wp_gen[d] = gramTotal(P_diag.data() + (size_t)d * np,
                    P_off.data() + (size_t)d * np * np, np);
                Wm_gen[d] = gramTotal(M_diag.data() + (size_t)d * np,
                    M_off.data() + (size_t)d * np * np, np);
            }
        }
        std::vector<double> Mp, Mm;
        double Wp = 0.0, Wm = 0.0;
        for (int d = 0; d < nd; ++d) {
            const size_t f = (size_t)d;
            std::vector<cd> dv;
            std::vector<double> dM_rec, dM_gen;
            double dW_rec = 0.0, dW_gen = 0.0;
            if (rec_analytic || gen_analytic) {
                torch::Tensor dvt = ctx.coupling_derivative(params, dir_idx[d]);
                dv = toHostVec(dvt);
                TORCH_CHECK((int)dv.size() == namp,
                    "MatrixErrors: coupling_derivative size ", dv.size(),
                    " != n_amplitudes ", namp);
                if (rec_analytic)
                    contractGramDerivHost(v_center_host, dv, Br.data(), Bi.data(),
                                          W_total_rec, dM_rec, dW_rec);
                if (gen_analytic)
                    contractGramDerivHost(v_center_host, dv, gram_re.data(),
                                          gram_im.data(), 1.0, dM_gen, dW_gen);
            }
            // FD 回退：rec 无解析导数；gen 非 Gram 或无解析导数时的 Gram FD。
            if (has_rec && !rec_analytic) {
                contractHostGram(ev_p[d], Br.data(), Bi.data(), W_total_rec, Mp, Wp);
                contractHostGram(ev_m[d], Br.data(), Bi.data(), W_total_rec, Mm, Wm);
            }
            const double wp = (Wp > 0.0) ? Wp : 1e-30;
            const double wm = (Wm > 0.0) ? Wm : 1e-30;
            std::vector<double> Mgp, Mgm;
            double Wp_g = 0.0, Wm_g = 0.0;
            if (has_gen && gen_from_gram && !gen_analytic) {
                contractHostGram(ev_p[d], gram_re.data(), gram_im.data(), 1.0,
                                 Mgp, Wp_g);
                contractHostGram(ev_m[d], gram_re.data(), gram_im.data(), 1.0,
                                 Mgm, Wm_g);
            } else if (has_gen && !gen_from_gram) {
                Wp_g = Wp_gen[d];
                Wm_g = Wm_gen[d];
            }
            Wp_g = (Wp_g > 0.0) ? Wp_g : 1e-30;
            Wm_g = (Wm_g > 0.0) ? Wm_g : 1e-30;
            for (int i = 0; i < np; ++i)
                for (int j = 0; j < np; ++j) {
                    const size_t o = (f * np + i) * np + j;
                    if (has_rec) {
                        if (rec_analytic) {
                            if (Wrec_center > 0.0 && std::isfinite(Wrec_center)) {
                                Jrec[o] = (dM_rec[(size_t)i * np + j] * Wrec_center
                                           - Irec_center[(size_t)i * np + j] * dW_rec)
                                          / (Wrec_center * Wrec_center);
                            }
                        } else {
                            Jrec[o] = (Mp[(size_t)i * np + j] / wp
                                       - Mm[(size_t)i * np + j] / wm)
                                      / (2.0 * eps_d[d]);
                        }
                    }
                    if (has_gen) {
                        if (gen_analytic) {
                            if (Wgen_center > 0.0 && std::isfinite(Wgen_center)) {
                                Jgen[o] = (dM_gen[(size_t)i * np + j] * Wgen_center
                                           - Igen_center[(size_t)i * np + j] * dW_gen)
                                          / (Wgen_center * Wgen_center);
                            }
                        } else if (gen_from_gram) {
                            Jgen[o] = (Mgp[(size_t)i * np + j] / Wp_g
                                       - Mgm[(size_t)i * np + j] / Wm_g)
                                      / (2.0 * eps_d[d]);
                        } else {
                            const size_t dbase = (size_t)d * np * np;
                            const double Pij = (i == j)
                                ? P_diag[(size_t)d * np + j]
                                : P_off[dbase + (size_t)i * np + j];
                            const double Mij = (i == j)
                                ? M_diag[(size_t)d * np + j]
                                : M_off[dbase + (size_t)i * np + j];
                            Jgen[o] = (Pij / Wp_g - Mij / Wm_g) / (2.0 * eps_d[d]);
                        }
                    }
                }
        }

        // ---- θ 列：dF/dθ = (dIθ·W - I·dWθ)/W² ----
        auto gramTotalFull = [&](const double* I) {
            double w = 0.0;
            for (int p = 0; p < np; ++p) {
                w += I[(size_t)p * np + p];
                for (int q = p + 1; q < np; ++q)
                    w += I[(size_t)p * np + q];
            }
            return w;
        };
        const int theta_col0 = nf;
        if (!theta_dI_rec.empty() && Wrec_center > 0.0 &&
            std::isfinite(Wrec_center)) {
            for (int t = 0; t < ntheta; ++t) {
                const double* dI = theta_dI_rec.data() + (size_t)t * np * np;
                const double dW = gramTotalFull(dI);
                for (int i = 0; i < np; ++i)
                    for (int j = 0; j < np; ++j)
                        Jrec[((size_t)(theta_col0 + t) * np + i) * np + j] =
                            (dI[(size_t)i * np + j] * Wrec_center
                             - Irec_center[(size_t)i * np + j] * dW) /
                            (Wrec_center * Wrec_center);
            }
        }
        if (!theta_dI_gen.empty() && has_gen && Wgen_center > 0.0 &&
            std::isfinite(Wgen_center)) {
            for (int t = 0; t < ntheta; ++t) {
                const double* dI = theta_dI_gen.data() + (size_t)t * np * np;
                const double dW = gramTotalFull(dI);
                for (int i = 0; i < np; ++i)
                    for (int j = 0; j < np; ++j)
                        Jgen[((size_t)(theta_col0 + t) * np + i) * np + j] =
                            (dI[(size_t)i * np + j] * Wgen_center
                             - Igen_center[(size_t)i * np + j] * dW) /
                            (Wgen_center * Wgen_center);
            }
        }

        // ---- σ = sqrt(J^T cov J)（逐元素；J 含耦合+θ 全列）----
        auto sigma = [&](const std::vector<double>& J, torch::Tensor& out) {
            out = torch::zeros({ npartials, npartials }, opts2d);
            std::vector<double> v(ncol);
            for (int i = 0; i < npartials; ++i)
                for (int j = 0; j < npartials; ++j) {
                    for (int a = 0; a < ncol; ++a)
                        v[a] = J[((size_t)a * npartials + i) * npartials + j];
                    double acc = 0.0;
                    for (int a = 0; a < ncol; ++a) {
                        if (v[a] == 0.0) continue;
                        double inner = 0.0;
                        for (int b = 0; b < ncol; ++b)
                            inner += h_cov[(size_t)a * ncol + b] * v[b];
                        acc += v[a] * inner;
                    }
                    out[i][j] = std::sqrt(std::max(0.0, acc));
                    out[j][i] = out[i][j];
                }
        };
        torch::Tensor err_rec, err_gen;
        if (has_rec) sigma(Jrec, err_rec);
        else err_rec = torch::empty({0, 0}, opts2d);
        if (has_gen) sigma(Jgen, err_gen);
        else err_gen = torch::empty({0, 0}, opts2d);
        restoreTheta();
        return { err_rec, err_gen };
    
}

}  // namespace ctpwa
