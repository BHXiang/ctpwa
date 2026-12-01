// src/fit/PhspGramBuild.cu — 见 include/fit/PhspGramBuild.h
#include <PhspGramBuild.h>

#include <Analysis.h>   // castPhspBatchToDoubleKernel / scalePhspAmpsDouble（static 工具）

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

void buildPhspGramStreaming(const PhspGramStreamCtx& ctx,
                            int batch_cap,
                            const std::vector<double*>& phsp_weights_vec)
{
    if (ctx.layout == nullptr || ctx.Vp4_all == nullptr ||
        ctx.d_phsp_matrix == nullptr || ctx.d_phsp_matrix_double == nullptr) return;
    auto& layout = *ctx.layout;
            auto saved_ev = ctx.layout->events_offsets, saved_amp = ctx.layout->amp_offsets;
            for (int gpu = 0; gpu < ctx.layout->n_gpus; ++gpu) {
                int nPhsp = ctx.layout->events[gpu][0];
                if (nPhsp == 0) continue;
                ctpwa::ensure_device(gpu);
                cublasHandle_t h;
                cublasCreate(&h);
                for (int c0 = 0; c0 < nPhsp; c0 += batch_cap) {
                    int nch = std::min(batch_cap, nPhsp - c0);
                    // 批四动量（本 GPU 取 [c0, c0+nch)，其他 GPU 放 1 事件占位防空 map）
                    std::vector<std::map<std::string, std::vector<LorentzVector>>> Vp4_batch(ctx.layout->n_gpus);
                    for (int g = 0; g < ctx.layout->n_gpus; ++g) {
                        if (g == gpu) {
                            for (const auto& [k, v] : (*ctx.Vp4_all)[gpu])
                                Vp4_batch[g][k].assign(v.begin() + c0, v.begin() + c0 + nch);
                            ctx.layout->events_offsets[g] = {0, nch};
                            ctx.layout->amp_offsets[g] = {0, nch * ctx.n_polar * ctx.n_amplitudes};
                        } else {
                            for (const auto& [k, v] : (*ctx.Vp4_all)[g])
                                Vp4_batch[g][k].assign(v.begin(), v.begin() + 1);
                            ctx.layout->events_offsets[g] = {0, 1};
                            ctx.layout->amp_offsets[g] = {0, ctx.n_polar * ctx.n_amplitudes};
                        }
                    }
                    ctpwa::MultiGpuStorage<ctComplex> d_batch = ctx.calculate_amplitudes(Vp4_batch);
                    ctpwa::ensure_device(gpu);
                    int nTot = nch * ctx.n_polar * ctx.n_amplitudes;

                    // float 模式（double .so 混合精度）: 批振幅为 float2（8B/元素），
                    // 下方"原生 ctComplex 累加"与"double 累加"都按 ctComplex/cuDoubleComplex
                    // 读——先上转一份 double 段供两处共用（峰值 = 常驻表 + 一批 ×2，
                    // batch_cap ≤ ~200MB/批 → 有界，与 phsp 总量无关）。
                    ctComplex* d_batch_up = nullptr;   // 非空 = d_batch_r 指向它的 double 上转段
                    const ctComplex* d_batch_r = d_batch[gpu];
                    if (ctx.float_amps && !ctIsFloatComplex) {
                        d_batch_up = upcastAmpSegToDouble(d_batch[gpu], (size_t)nTot);
                        d_batch_r = d_batch_up;
                    }

                    // float32 累加（scale 后 CGEMM）
                    {
                        ctComplex* d_scaled;
                        cudaMalloc(&d_scaled, nTot * sizeof(ctComplex));
                        cudaMemcpy(d_scaled, d_batch_r, nTot * sizeof(ctComplex),
                                   cudaMemcpyDeviceToDevice);
                        const double* d_w = (gpu < (int)phsp_weights_vec.size())
                            ? phsp_weights_vec[gpu] : nullptr;
                        int grid = (nTot + 255) / 256;
                        CTPWA_LAUNCH(scalePhspAmpsKernel, grid, 256, 0, d_scaled,
                            d_w ? d_w + c0 : nullptr, nch, ctx.n_polar, ctx.n_amplitudes,
                            1.0 / ctx.W_total, 0);
                        ctComplex* d_m;
                        cudaMalloc(&d_m, (size_t)ctx.n_amplitudes * ctx.n_amplitudes * sizeof(ctComplex));
                        ctComplex alpha = ctMake(1.0f, 0.0f), beta = ctMake(0.0f, 0.0f);
                        CUBLAS_CGEMM(h, CUBLAS_OP_N, CUBLAS_OP_C,
                            ctx.n_amplitudes, ctx.n_amplitudes, nch * ctx.n_polar,
                            &alpha, d_scaled, ctx.n_amplitudes, d_scaled, ctx.n_amplitudes,
                            &beta, d_m, ctx.n_amplitudes);
                        if (gpu == ctx.primary_dev) {
                            axpyComplex(ctx.d_phsp_matrix->data(), d_m, ctMake(1.0f, 0.0f),
                                        ctx.n_amplitudes * ctx.n_amplitudes);
                        } else {
                            ctpwa::ensure_device(ctx.primary_dev);
                            ctComplex* d_temp;
                            cudaMalloc(&d_temp, (size_t)ctx.n_amplitudes * ctx.n_amplitudes * sizeof(ctComplex));
                            cudaMemcpyPeer(d_temp, ctx.primary_dev, d_m, gpu,
                                (size_t)ctx.n_amplitudes * ctx.n_amplitudes * sizeof(ctComplex));
                            axpyComplex(ctx.d_phsp_matrix->data(), d_temp, ctMake(1.0f, 0.0f),
                                        ctx.n_amplitudes * ctx.n_amplitudes);
                            cudaFree(d_temp);
                            ctpwa::ensure_device(gpu);
                        }
                        cudaFree(d_scaled);
                        cudaFree(d_m);
                    }

                    // double 累加（cast → ZGEMM）
                    {
                        cuDoubleComplex* d_batch_d;
                        cudaMalloc(&d_batch_d, (size_t)nTot * sizeof(cuDoubleComplex));
                        if (d_batch_up != nullptr) {
                            // double .so 上 cuDoubleComplex 与 ctComplex 布局相同:
                            // 直接 D2D 拷贝上转段（值=double 原生, 与 cast kernel 等价）
                            cudaMemcpy(d_batch_d, d_batch_up,
                                (size_t)nTot * sizeof(cuDoubleComplex),
                                cudaMemcpyDeviceToDevice);
                        } else {
                            int grid2 = (nTot + 255) / 256;
                            CTPWA_LAUNCH(castPhspBatchToDoubleKernel, grid2, 256, 0, d_batch[gpu], d_batch_d, nTot);
                        }
                        // 与 float32 分支**同一归一化**：A ← A·sqrt(w/ctx.W_total)。
                        // 之前漏了这一步，double 矩阵是 Σ A A^H（未加权/未除 W），
                        // 下游又乘回 ctx.W_total → W_rec 大 N 倍、有 phsp_weights 时整个
                        // interference_rec 变成无权重矩阵。
                        {
                            const double* d_w = (gpu < (int)phsp_weights_vec.size())
                                ? phsp_weights_vec[gpu] : nullptr;
                            scalePhspAmpsDouble(d_batch_d, d_w ? d_w + c0 : nullptr,
                                nch, ctx.n_polar, ctx.n_amplitudes, 1.0 / ctx.W_total);
                        }
                        cuDoubleComplex* d_md;
                        cudaMalloc(&d_md, (size_t)ctx.n_amplitudes * ctx.n_amplitudes * sizeof(cuDoubleComplex));
                        cuDoubleComplex alpha = make_cuDoubleComplex(1.0, 0.0);
                        cuDoubleComplex beta = make_cuDoubleComplex(0.0, 0.0);
                        cublasZgemm(h, CUBLAS_OP_N, CUBLAS_OP_C,
                            ctx.n_amplitudes, ctx.n_amplitudes, nch * ctx.n_polar,
                            &alpha, d_batch_d, ctx.n_amplitudes, d_batch_d, ctx.n_amplitudes,
                            &beta, d_md, ctx.n_amplitudes);
                        if (gpu == ctx.primary_dev) {
                            axpyZComplex(ctx.d_phsp_matrix_double->data(), d_md,
                                         ctx.n_amplitudes * ctx.n_amplitudes);
                        } else {
                            ctpwa::ensure_device(ctx.primary_dev);
                            cuDoubleComplex* d_temp;
                            cudaMalloc(&d_temp, (size_t)ctx.n_amplitudes * ctx.n_amplitudes * sizeof(cuDoubleComplex));
                            cudaMemcpyPeer(d_temp, ctx.primary_dev, d_md, gpu,
                                (size_t)ctx.n_amplitudes * ctx.n_amplitudes * sizeof(cuDoubleComplex));
                            axpyZComplex(ctx.d_phsp_matrix_double->data(), d_temp,
                                         ctx.n_amplitudes * ctx.n_amplitudes);
                            cudaFree(d_temp);
                            ctpwa::ensure_device(gpu);
                        }
                        cudaFree(d_batch_d);
                        cudaFree(d_md);
                    }

                    // 释放上转段（本 GPU）与批振幅（含占位 GPU 的 1 事件缓冲）
                    if (d_batch_up != nullptr) cudaFree(d_batch_up);
                    d_batch.clear();
                    ctpwa::ensure_device(gpu);
                }
                cublasDestroy(h);
            }
            ctx.layout->events_offsets = saved_ev;
            ctx.layout->amp_offsets = saved_amp;
            ctpwa::ensure_device(ctx.primary_dev);
}

}  // namespace ctpwa
