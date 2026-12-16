// src/fit/MatrixIntegrator.cu — 见 include/fit/MatrixIntegrator.h
#include <MatrixIntegrator.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>

namespace ctpwa {

InterferenceMatrixResult integrateInterferenceMatrices(
    const MatrixIntegratorCtx& ctx, const MatrixIntegratorOps& ops,
    const torch::Tensor& extended_vector)
{
    InterferenceMatrixResult out;
    const int npartials = ctx.npartials;
    if (npartials <= 0) return out;

    auto gramTotal = [npartials](const std::vector<double>& diag,
                                 const std::vector<double>& off) {
        double w = 0.0;
        for (int i = 0; i < npartials; ++i) w += diag[(size_t)i];
        for (int i = 0; i < npartials; ++i)
            for (int j = i + 1; j < npartials; ++j)
                w += off[(size_t)i * npartials + (size_t)j];
        return w;
    };

    if (ctx.want_raw && ctx.has_phsp) {
        if (!ops.phsp_matrix)
            throw std::invalid_argument("MatrixIntegrator: missing phsp_matrix callback");
        // 重建侧：常驻 B̄ 收缩，Mg 只有 n×n，取完 diag/off 立即析构。
        double Wg = 0.0;
        torch::Tensor Mg = ops.phsp_matrix(extended_vector, &Wg, &out.N_rec);
        out.P_diag.assign((size_t)npartials, 0.0);
        out.P_off.assign((size_t)npartials * npartials, 0.0);
        for (int i = 0; i < npartials; ++i) {
            out.P_diag[(size_t)i] = Mg[i][i].item<double>();
            for (int j = i + 1; j < npartials; ++j)
                out.P_off[(size_t)i * npartials + (size_t)j] =
                    Mg[i][j].item<double>();
        }
        out.W_rec = gramTotal(out.P_diag, out.P_off);
    }

    if (ctx.want_raw && ctx.has_phsp_truth) {
        if (!ops.file_integrals)
            throw std::invalid_argument("MatrixIntegrator: missing file_integrals callback");
        out.T_diag.assign((size_t)npartials, 0.0);
        out.T_off.assign((size_t)npartials * npartials, 0.0);
        auto t0 = std::chrono::high_resolution_clock::now();
        out.N_gen = ops.file_integrals("phsp_truth", extended_vector,
            out.T_diag.data(), out.T_off.data(), npartials);
        auto t1 = std::chrono::high_resolution_clock::now();
        if (std::getenv("CTPWA_VERBOSE"))
            std::printf("phsp_truth 积分矩阵: %.1f ms\n",
                std::chrono::duration<double, std::milli>(t1 - t0).count());
        out.W_gen = gramTotal(out.T_diag, out.T_off);
        out.have_truth = true;
    }

    return out;
}

}  // namespace ctpwa
