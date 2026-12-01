// src/fit/PhspGramBuild.cu — 见 include/fit/PhspGramBuild.h
#include <PhspGramBuild.h>

#include <ComputeHessian.cuh>   // scalePhspAmpsKernel / castF2ToDouble2Kernel
#include <ComputeNLL.cuh>       // axpyComplex

#include <BackendHelpers.h>
#include <DeviceGuard.h>
#include <MixedPrecision.h>

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>

namespace ctpwa {

void buildPhspGramResident(const PhspGramBuildCtx& ctx)
{
    if (ctx.events == nullptr || ctx.d_phsp_matrix == nullptr ||
        ctx.d_all_amplitudes == nullptr) return;
    const auto& events = *ctx.events;
    const auto& amps = ctx.d_all_amplitudes->data();
    const auto& weights = ctx.phsp_weights ? *ctx.phsp_weights : std::vector<double*>{};
    const int nA = ctx.n_amplitudes;
    const int nP = ctx.n_polar;

    const auto& amp_ptrs = ctx.d_all_amplitudes->data();
    for (std::size_t gpu = 0; gpu < amp_ptrs.size(); ++gpu) {
        const int nPhsp = events[gpu].empty() ? 0 : events[gpu][0];
        if (nPhsp == 0) continue;
        ctpwa::ensure_device(static_cast<int>(gpu));

        // 浮点档：A 是 float2（8B/元素），B̄ 保持 double → 按块上转再 scale+CGEMM。
        const int kPhspBatch = ctx.batch_events ? ctx.batch_events() : 150000;
        for (int c0 = 0; c0 < nPhsp; c0 += kPhspBatch) {
            const int nch = std::min(kPhspBatch, nPhsp - c0);
            const int nch_tot = nch * nP * nA;
            const double* d_w = (gpu < weights.size()) ? weights[gpu] : nullptr;
            ctComplex* d_phsp_scaled = nullptr;
            ctpwaCheckedMalloc((void**)&d_phsp_scaled,
                (size_t)nch_tot * sizeof(ctComplex), "phsp Gram scaled batch");
            if (ctx.float_amps && !ctIsFloatComplex) {
                const float2* srcF = reinterpret_cast<const float2*>(amp_ptrs[gpu])
                    + (size_t)c0 * nP * nA;
                CTPWA_LAUNCH(castF2ToDouble2Kernel, (nch_tot + 255) / 256, 256, 0,
                    srcF, reinterpret_cast<cuDoubleComplex*>(d_phsp_scaled), nch_tot);
            } else {
                cudaMemcpy(d_phsp_scaled, amp_ptrs[gpu] + (size_t)c0 * nP * nA,
                           nch_tot * sizeof(ctComplex), cudaMemcpyDeviceToDevice);
            }
            const int grid = (nch_tot + 255) / 256;
            CTPWA_LAUNCH(scalePhspAmpsKernel, grid, 256, 0, d_phsp_scaled,
                d_w ? d_w + c0 : nullptr, nch, nP, nA, 1.0 / ctx.W_total, 0);

            ctComplex* d_phsp_gpu = nullptr;
            ctpwaCheckedMalloc((void**)&d_phsp_gpu,
                (size_t)nA * nA * sizeof(ctComplex), "phsp Gram batch matrix");
            cublasHandle_t h;
            cublasCreate(&h);
            ctComplex alpha = ctMake(1.0f, 0.0f);
            ctComplex beta = ctMake(0.0f, 0.0f);
            CUBLAS_CGEMM(h, CUBLAS_OP_N, CUBLAS_OP_C, nA, nA, nch * nP,
                &alpha, d_phsp_scaled, nA, d_phsp_scaled, nA, &beta, d_phsp_gpu, nA);
            cublasDestroy(h);
            cudaFree(d_phsp_scaled);

            if (gpu == (std::size_t)ctx.primary_dev) {
                axpyComplex(ctx.d_phsp_matrix->data(), d_phsp_gpu, ctMake(1.0f, 0.0f), nA * nA);
                cudaFree(d_phsp_gpu);
            } else {
                // ⚠ 仅单卡验证：这条 P2P 分支在本机跑不到
                ctpwa::ensure_device(ctx.primary_dev);
                ctComplex* d_temp = nullptr;
                cudaMalloc(&d_temp, nA * nA * sizeof(ctComplex));
                cudaMemcpyPeer(d_temp, ctx.primary_dev, d_phsp_gpu, (int)gpu,
                               nA * nA * sizeof(ctComplex));
                ctpwa::ensure_device((int)gpu);
                cudaFree(d_phsp_gpu);
                ctpwa::ensure_device(ctx.primary_dev);
                axpyComplex(ctx.d_phsp_matrix->data(), d_temp, ctMake(1.0f, 0.0f), nA * nA);
                cudaFree(d_temp);
                ctpwa::ensure_device((int)gpu);
            }
        }
    }
    ctpwa::ensure_device(ctx.primary_dev);
}

}  // namespace ctpwa
