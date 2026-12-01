// src/io/IntensityEvaluator.cu — 见 include/io/IntensityEvaluator.h
//
// 从 analysis::getIntensity 搬出来的部分：四动量 → 每卡振幅 → 逐事件强度。
// 与 analysis 的耦合只剩两个回调（build_amplitudes / recompute_amplitudes）。
#include <IntensityEvaluator.h>

#include <Amplitude.cuh>        // LorentzVector
#include <BackendHelpers.h>
#include <DeviceGuard.h>
#include <MixedPrecision.h>
#include <Parameters.cuh>
#include <PrecCpx.h>

#include <ComputeNLL.cuh>
#include <ComputeResults.cuh>   // computeTotalIntensity

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <vector>

namespace ctpwa {

torch::Tensor evaluateIntensity(const IntensityCtx& ctx,
                                const torch::Tensor& momenta,
                                const torch::Tensor& params)
{
    TORCH_CHECK(ctx.params != nullptr, "evaluateIntensity: params 管理器为空");
    TORCH_CHECK(ctx.build_amplitudes, "evaluateIntensity: build_amplitudes 未设置");
    TORCH_CHECK(momenta.defined() && momenta.dim() == 3 && momenta.size(2) == 4,
        "evaluateIntensity: momenta 必须是 [N, n_final, 4]");
    TORCH_CHECK(momenta.scalar_type() == torch::kFloat64,
        "evaluateIntensity: momenta 必须是 float64");
    TORCH_CHECK(momenta.device().is_cpu(),
        "evaluateIntensity: momenta 必须在 CPU 上（组装后按卡分发）");
    TORCH_CHECK(params.defined() && params.dim() == 1 &&
            params.scalar_type() == torch::kFloat64,
        "evaluateIntensity: params 必须是 1-D float64");

    const int64_t N = momenta.size(0);
    const int64_t n_final = momenta.size(1);
    TORCH_CHECK((int64_t)ctx.data_order.size() == n_final,
        "evaluateIntensity: 末态粒子数 ", n_final,
        " 与 Data.order 长度 ", ctx.data_order.size(), " 不一致");

    auto opts = torch::TensorOptions().dtype(torch::kFloat64);
    if (N == 0) return torch::empty({ 0 }, opts);

    // 分成 n_gpu 份（前面的卡多分一个）
    const int n_gpu = std::max(1, std::min(ctx.n_gpus, (int)N));
    std::vector<int> counts((size_t)n_gpu, 0);
    const int base = (int)(N / n_gpu);
    const int rem = (int)(N % n_gpu);
    for (int g = 0; g < n_gpu; ++g) counts[(size_t)g] = base + (g < rem ? 1 : 0);

    auto acc = momenta.accessor<double, 3>();
    IntensityCtx::Vp4Tables Vp4((size_t)n_gpu);
    {
        int ev_off = 0;
        for (int g = 0; g < n_gpu; ++g) {
            const int ng = counts[(size_t)g];
            for (size_t a = 0; a < ctx.data_order.size(); ++a) {
                auto& v = Vp4[(size_t)g][ctx.data_order[a]];
                v.resize((size_t)ng);
                for (int e = 0; e < ng; ++e) {
                    const int64_t i = ev_off + e;
                    v[(size_t)e] = LorentzVector(acc[i][a][0], acc[i][a][1],
                                                 acc[i][a][2], acc[i][a][3]);
                }
            }
            ev_off += ng;
        }
    }

    std::vector<ctComplex*> amps = ctx.build_amplitudes(Vp4, n_gpu);
    TORCH_CHECK((int)amps.size() == n_gpu,
        "evaluateIntensity: build_amplitudes 返回 ", amps.size(),
        " 张振幅表，期望 ", n_gpu);

    torch::Tensor vector, theta;
    std::tie(vector, theta) = ctx.params->splitParams(params);
    torch::Tensor v_ext;
    if (!ctx.params->hasCouplingMatrix()) {
        v_ext = vector;
    } else {
        const auto& cm = ctx.params->couplingMatrix();
        torch::Device dev = vector.device();
        v_ext = torch::empty({ cm.n_amps },
            torch::TensorOptions().dtype(TORCH_COMPLEX).device(dev));
        torch::Tensor p64 = torch::view_as_real(vector).t().reshape({ -1 })
                                .to(torch::kFloat64).contiguous();
        ctx.params->applyCouplingMatrix(p64.data_ptr<double>(),
            reinterpret_cast<ctComplex*>(v_ext.data_ptr()));
    }
    TORCH_CHECK(v_ext.numel() == ctx.n_amplitudes,
        "evaluateIntensity: 扩展向量长度 ", v_ext.numel(),
        " != n_amplitudes ", ctx.n_amplitudes);

    if (ctx.n_free_res > 0) {
        TORCH_CHECK(ctx.recompute_amplitudes,
            "evaluateIntensity: 有自由共振态参数但没提供 recompute_amplitudes");
        TORCH_CHECK(theta.numel() == ctx.n_free_res,
            "evaluateIntensity: theta 长度 ", theta.numel(),
            " != 自由共振参数数 ", ctx.n_free_res);
        ctx.recompute_amplitudes(theta.data_ptr<double>());
    }

    std::vector<torch::Tensor> v_hold;
    std::vector<ctComplex*> d_vec((size_t)n_gpu, nullptr);
    std::vector<ctComplex*> upcast;
    std::vector<double*> d_out((size_t)n_gpu, nullptr);

    auto cleanup = [&]() {
        for (int g = 0; g < (int)upcast.size(); ++g)
            if (upcast[(size_t)g]) { ctpwa::ensure_device(g); cudaFree(upcast[(size_t)g]); }
        upcast.clear();
        for (int g = 0; g < (int)d_out.size(); ++g)
            if (d_out[(size_t)g]) { ctpwa::ensure_device(g); cudaFree(d_out[(size_t)g]); }
        d_out.clear();
        d_vec.clear();
        ctpwa::ensure_device(ctx.primary_dev);
    };

    try {
        v_hold.reserve((size_t)n_gpu);
        for (int g = 0; g < n_gpu; ++g) {
            v_hold.push_back(v_ext.to(ctpwa_dev(g)));
            d_vec[(size_t)g] = reinterpret_cast<ctComplex*>(v_hold.back().data_ptr());
        }

        for (int g = 0; g < n_gpu; ++g) {
            ctpwa::ensure_device(g);
            ctComplex* a = amps[(size_t)g];
            if (ctx.float_amps && !ctIsFloatComplex && a) {
                const size_t n_el = (size_t)counts[(size_t)g] * (size_t)ctx.n_polar * (size_t)ctx.n_amplitudes;
                ctComplex* dbl = upcastAmpSegToDouble(a, n_el);
                upcast.push_back(dbl);
                a = dbl;
            }
            cudaError_t e = cudaMalloc(&d_out[(size_t)g],
                (size_t)counts[(size_t)g] * sizeof(double));
            TORCH_CHECK(e == cudaSuccess, "evaluateIntensity: cudaMalloc(out) 失败: ",
                        cudaGetErrorString(e));
            computeTotalIntensity(a, d_vec[(size_t)g], d_out[(size_t)g], counts[(size_t)g],
                                  ctx.n_amplitudes, ctx.n_polar);
        }

        torch::Tensor out = torch::empty({ N }, opts);
        double* host = out.data_ptr<double>();
        int off = 0;
        for (int g = 0; g < n_gpu; ++g) {
            ctpwa::ensure_device(g);
            cudaError_t e = cudaMemcpy(host + off, d_out[(size_t)g],
                (size_t)counts[(size_t)g] * sizeof(double), cudaMemcpyDeviceToHost);
            TORCH_CHECK(e == cudaSuccess, "evaluateIntensity: cudaMemcpy(D2H) 失败: ",
                        cudaGetErrorString(e));
            off += counts[(size_t)g];
        }
        cleanup();
        ctpwa::ensure_device(ctx.primary_dev);
        return out;
    } catch (...) {
        cleanup();
        throw;
    }
}

}  // namespace ctpwa
