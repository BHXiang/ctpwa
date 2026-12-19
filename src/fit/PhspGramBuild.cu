// src/fit/PhspGramBuild.cu — 见 include/fit/PhspGramBuild.h
// P1.5 / INV-09：phsp 流式设备 helper 来自 PhspStreaming.h，不再反向 include 上层编排头。
//
// Phase 2C 复审加固（task-31）：
//   * chunk 全部来自 FitExecutionPlan（phsp_gram_batch_events / phsp_stream_batch_events；
//     不再查询空闲显存，也没有第二套收窄决策）；
//   * 所有 Gram 临时设备缓冲改为 DevBuffer/RAII（异常路径自动释放）+ 分配/拷贝/cuBLAS
//     失败显式抛错；
//   * 可选输出 `workspace_peak_bytes_per_gpu`：按 GPU 记录本次工作区峰值（与
//     ExecutionPlan.cu 的 gram_resident/gram_stream 公式同口径；见 PhspChunk.h），
//     由 analysis 记入 MemoryLedger region `gram_workspace`。
#include <PhspGramBuild.h>

#include <PhspChunk.h>          // 计划 chunk 校验 + 峰值报告口径（纯 host）
#include <PhspStreaming.h>      // castPhspBatchToDoubleKernel / scalePhspAmpsDouble（static 工具）

#include <ComputeHessian.cuh>   // scalePhspAmpsKernel / castF2ToDouble2Kernel

#include <Backend.h>            // CTPWA_LAUNCH
#include <BackendHelpers.h>
#include <DeviceGuard.h>
#include <MixedPrecision.h>
#include <MultiGpuStorage.h>

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

// cuBLAS handle 的 RAII 所有者：异常/提前返回时也确保 destroy；create 失败显式抛错。
struct GramCublasHandle {
    cublasHandle_t handle = nullptr;

    explicit GramCublasHandle(const char* what)
    {
        cublasStatus_t st = cublasCreate(&handle);
        if (st != CUBLAS_STATUS_SUCCESS || handle == nullptr) {
            handle = nullptr;
            throw std::runtime_error(std::string("cublasCreate failed in ") + what +
                                     " (status=" + std::to_string((int)st) + ")");
        }
    }

    ~GramCublasHandle()
    {
        if (handle != nullptr) (void)cublasDestroy(handle);
    }

    GramCublasHandle(const GramCublasHandle&) = delete;
    GramCublasHandle& operator=(const GramCublasHandle&) = delete;
};

inline void gramCheckCublas(cublasStatus_t st, const char* what)
{
    if (st != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error(std::string(what) +
                                 " failed (cublas status=" +
                                 std::to_string((int)st) + ")");
    }
}

inline void gramCheckCuda(cudaError_t e, const char* what)
{
    if (e != cudaSuccess) {
        throw std::runtime_error(std::string(what) + " failed: " +
                                 cudaGetErrorString(e));
    }
}

// 分配 + 失败检查的 Gram 设备临时缓冲（RAII 所有者；失败显式抛错，不静默 nullptr）。
template <class T>
ctpwa::DevBuffer<T> allocGramTemp(int dev, std::size_t n_elems, const char* what)
{
    ctpwa::DevBuffer<T> buf(dev, n_elems);
    if (!buf) {
        throw std::runtime_error(std::string("Gram allocation failed: ") + what +
                                 " (gpu=" + std::to_string(dev) + ", elems=" +
                                 std::to_string(n_elems) + ")");
    }
    return buf;
}

}  // namespace

namespace ctpwa {

void buildPhspGramResident(const PhspGramBuildCtx& ctx,
                           std::vector<std::size_t>* workspace_peak_bytes_per_gpu)
{
    if (ctx.events == nullptr || ctx.d_phsp_matrix == nullptr ||
        ctx.d_all_amplitudes == nullptr) return;
    if (!ctx.batch_events) {
        throw std::invalid_argument(
            "buildPhspGramResident: batch_events callback is required "
            "(FitExecutionPlan::phsp_gram_batch_events)");
    }
    // chunk 唯一来源 = 计划（phsp_gram_batch_events）；不再有任何运行期收窄。
    const int kPhspBatch = validatePhspGramChunkEvents(
        ctx.batch_events(), "buildPhspGramResident");
    if (ctx.n_amplitudes <= 0 || ctx.n_polar <= 0) {
        throw std::invalid_argument(
            "buildPhspGramResident: n_amplitudes/n_polar must be > 0");
    }
    const auto& events = *ctx.events;
    const auto& amp_ptrs = ctx.d_all_amplitudes->data();
    const auto& weights = ctx.phsp_weights ? *ctx.phsp_weights
                                           : std::vector<double*>{};
    const int nA = ctx.n_amplitudes;
    const int nP = ctx.n_polar;
    const std::size_t n_gpus = amp_ptrs.size();
    if (events.size() != n_gpus || n_gpus == 0 || ctx.primary_dev < 0 ||
        static_cast<std::size_t>(ctx.primary_dev) >= n_gpus) {
        throw std::invalid_argument(
            "buildPhspGramResident: events/d_all_amplitudes size mismatch or "
            "invalid primary_dev");
    }

    // peer scratch 分配在 primary/gram 设备；工作区峰值计入该卡。
    auto peer_scratch = allocGramTemp<ctComplex>(
        ctx.primary_dev, (std::size_t)nA * nA,
        "buildPhspGramResident peer scratch");
    // 每卡工作区峰值（计划口径包络；见 include/fit/PhspChunk.h 注释）。
    std::vector<std::size_t> local_peak(n_gpus, 0u);
    local_peak[static_cast<std::size_t>(ctx.primary_dev)] =
        phspGramPeerScratchBytes(nA, false);
    auto restore_device = makeScopeExit([&ctx]() {
        ctpwa::ensure_device(ctx.primary_dev);
    });

    for (std::size_t gpu = 0; gpu < amp_ptrs.size(); ++gpu) {
        const int nPhsp = (gpu < events.size() && !events[gpu].empty())
                              ? events[gpu][0]
                              : 0;
        if (nPhsp == 0) continue;
        if (amp_ptrs[gpu] == nullptr)
            throw std::runtime_error(
                "buildPhspGramResident: null resident amplitude pointer on GPU " +
                std::to_string(gpu));
        ctpwa::ensure_device(static_cast<int>(gpu));

        // 浮点档：A 是 float2（8B/元素），B̄ 保持 double → 按块上转再 scale+CGEMM。
        for (int c0 = 0; c0 < nPhsp; c0 += kPhspBatch) {
            const int nch = std::min(kPhspBatch, nPhsp - c0);
            const int nch_tot = nch * nP * nA;
            const std::size_t chunk_peak = phspGramResidentPeakBytes(
                nch, nP, nA, static_cast<int>(gpu) == ctx.primary_dev);
            if (local_peak[gpu] < chunk_peak) local_peak[gpu] = chunk_peak;

            const double* d_w = (gpu < weights.size()) ? weights[gpu] : nullptr;
            auto d_phsp_scaled = allocGramTemp<ctComplex>(
                static_cast<int>(gpu), (std::size_t)nch_tot,
                "buildPhspGramResident scaled batch");
            if (ctx.float_amps && !ctIsFloatComplex) {
                const float2* srcF =
                    reinterpret_cast<const float2*>(amp_ptrs[gpu]) +
                    (std::size_t)c0 * nP * nA;
                CTPWA_LAUNCH(castF2ToDouble2Kernel, (nch_tot + 255) / 256, 256, 0,
                             srcF,
                             reinterpret_cast<cuDoubleComplex*>(
                                 d_phsp_scaled.data()),
                             nch_tot);
            } else {
                gramCheckCuda(
                    cudaMemcpy(d_phsp_scaled.data(),
                               amp_ptrs[gpu] + (std::size_t)c0 * nP * nA,
                               (std::size_t)nch_tot * sizeof(ctComplex),
                               cudaMemcpyDeviceToDevice),
                    "buildPhspGramResident cudaMemcpy(scaled)");
            }
            const int grid = (nch_tot + 255) / 256;
            CTPWA_LAUNCH(scalePhspAmpsKernel, grid, 256, 0,
                         d_phsp_scaled.data(), d_w ? d_w + c0 : nullptr,
                         nch, nP, nA, 1.0 / ctx.W_total, 0);

            auto d_phsp_gpu = allocGramTemp<ctComplex>(
                static_cast<int>(gpu), (std::size_t)nA * nA,
                "buildPhspGramResident batch matrix");
            GramCublasHandle cublas("buildPhspGramResident");
            ctComplex alpha = ctMake(1.0f, 0.0f);
            ctComplex beta = ctMake(0.0f, 0.0f);
            gramCheckCublas(
                CUBLAS_CGEMM(cublas.handle, CUBLAS_OP_N, CUBLAS_OP_C, nA, nA,
                             nch * nP, &alpha, d_phsp_scaled.data(), nA,
                             d_phsp_scaled.data(), nA, &beta, d_phsp_gpu.data(),
                             nA),
                "buildPhspGramResident CGEMM");
            // 与旧实现一致：scaled 在跨卡累加前释放（RAII 兜底）。
            d_phsp_scaled.reset();

            ctpwa::multi_gpu_add_peer<ctComplex>(
                static_cast<int>(gpu), d_phsp_gpu.data(), ctx.primary_dev,
                ctx.d_phsp_matrix->data(), (std::size_t)nA * nA,
                ctMake(1.0f, 0.0f), peer_scratch);
            // d_phsp_gpu 由 RAII 在块末释放。
        }
    }
    ctpwa::ensure_device(ctx.primary_dev);
    mergePhspGramWorkspacePeak(workspace_peak_bytes_per_gpu, local_peak);
}

void buildPhspGramStreaming(const PhspGramStreamCtx& ctx,
                            int batch_cap,
                            const std::vector<double*>& phsp_weights_vec,
                            std::vector<std::size_t>* workspace_peak_bytes_per_gpu)
{
    if (ctx.layout == nullptr || ctx.Vp4_all == nullptr ||
        ctx.d_phsp_matrix == nullptr || ctx.d_phsp_matrix_double == nullptr) return;
    // batch_cap 来自计划（phsp_stream_batch_events）；不再有运行期收窄。
    validatePhspGramChunkEvents(batch_cap, "buildPhspGramStreaming");
    if (ctx.n_amplitudes <= 0 || ctx.n_polar <= 0) {
        throw std::invalid_argument(
            "buildPhspGramStreaming: n_amplitudes/n_polar must be > 0");
    }
    auto& layout = *ctx.layout;
    const int n_gpus = layout.n_gpus;
    if (n_gpus <= 0 || ctx.primary_dev < 0 || ctx.primary_dev >= n_gpus ||
        static_cast<int>(layout.events.size()) < n_gpus ||
        static_cast<int>(layout.events_offsets.size()) < n_gpus ||
        static_cast<int>(layout.amp_offsets.size()) < n_gpus ||
        static_cast<int>(ctx.Vp4_all->size()) < n_gpus) {
        throw std::invalid_argument(
            "buildPhspGramStreaming: invalid layout/n_gpus/primary_dev");
    }

    // 两份 peer scratch（ctComplex + cuDoubleComplex）常驻 primary/gram 设备。
    auto peer_scratch = allocGramTemp<ctComplex>(
        ctx.primary_dev, (std::size_t)ctx.n_amplitudes * ctx.n_amplitudes,
        "buildPhspGramStreaming peer scratch");
    auto peer_scratch_d = allocGramTemp<cuDoubleComplex>(
        ctx.primary_dev, (std::size_t)ctx.n_amplitudes * ctx.n_amplitudes,
        "buildPhspGramStreaming peer scratch (double)");
    // 每卡工作区峰值（计划口径包络；见 include/fit/PhspChunk.h 注释）。
    std::vector<std::size_t> local_peak(static_cast<std::size_t>(n_gpus), 0u);
    local_peak[static_cast<std::size_t>(ctx.primary_dev)] =
        phspGramPeerScratchBytes(ctx.n_amplitudes, true);

    // 分块驱动会临时改写 layout offsets；异常路径也必须恢复原值（RAII）。
    auto saved_ev = layout.events_offsets;
    auto saved_amp = layout.amp_offsets;
    auto restore_offsets = makeScopeExit([&]() {
        layout.events_offsets = saved_ev;
        layout.amp_offsets = saved_amp;
    });
    auto restore_device = makeScopeExit([&]() {
        ctpwa::ensure_device(ctx.primary_dev);
    });

    for (int gpu = 0; gpu < n_gpus; ++gpu) {
        const int nPhsp = layout.events[gpu].empty() ? 0 : layout.events[gpu][0];
        if (nPhsp == 0) continue;
        ctpwa::ensure_device(gpu);
        GramCublasHandle cublas("buildPhspGramStreaming");
        for (int c0 = 0; c0 < nPhsp; c0 += batch_cap) {
            const int nch = std::min(batch_cap, nPhsp - c0);
            const std::size_t chunk_peak = phspGramStreamPeakBytes(
                nch, ctx.n_polar, ctx.n_amplitudes, ctx.float_amps,
                ctIsFloatComplex, gpu == ctx.primary_dev);
            if (local_peak[static_cast<std::size_t>(gpu)] < chunk_peak)
                local_peak[static_cast<std::size_t>(gpu)] = chunk_peak;

            // 批四动量（本 GPU 取 [c0, c0+nch)，其他 GPU 放 1 事件占位防空 map）
            std::vector<std::map<std::string, std::vector<LorentzVector>>> Vp4_batch(
                static_cast<std::size_t>(n_gpus));
            for (int g = 0; g < n_gpus; ++g) {
                if (g == gpu) {
                    for (const auto& [k, v] : (*ctx.Vp4_all)[gpu])
                        Vp4_batch[g][k].assign(v.begin() + c0, v.begin() + c0 + nch);
                    layout.events_offsets[g] = {0, nch};
                    layout.amp_offsets[g] = {0, nch * ctx.n_polar * ctx.n_amplitudes};
                } else {
                    for (const auto& [k, v] : (*ctx.Vp4_all)[g])
                        Vp4_batch[g][k].assign(v.begin(), v.begin() + 1);
                    layout.events_offsets[g] = {0, 1};
                    layout.amp_offsets[g] = {0, ctx.n_polar * ctx.n_amplitudes};
                }
            }
            ctpwa::MultiGpuStorage<ctComplex> d_batch =
                ctx.calculate_amplitudes(Vp4_batch);
            if (d_batch.size() <= static_cast<std::size_t>(gpu) ||
                d_batch[static_cast<std::size_t>(gpu)] == nullptr) {
                throw std::runtime_error(
                    "buildPhspGramStreaming: calculate_amplitudes did not fill "
                    "batch A for GPU " + std::to_string(gpu));
            }
            ctpwa::ensure_device(gpu);
            const int nTot = nch * ctx.n_polar * ctx.n_amplitudes;

            // float 模式（double .so 混合精度）: 批振幅为 float2（8B/元素），
            // 下方"原生 ctComplex 累加"与"double 累加"都按 ctComplex/cuDoubleComplex
            // 读——先上转一份 double 段供两处共用（峰值 = 常驻表 + 一批 ×2）。
            ctpwa::DevBuffer<ctComplex> d_batch_up;   // 非空 = 上转段（RAII）
            const ctComplex* d_batch_r = d_batch[static_cast<std::size_t>(gpu)];
            if (ctx.float_amps && !ctIsFloatComplex) {
                d_batch_up = allocGramTemp<ctComplex>(
                    gpu, static_cast<std::size_t>(nTot),
                    "buildPhspGramStreaming upcast batch");
                upcastAmpSegToDouble(
                    d_batch[static_cast<std::size_t>(gpu)],
                    static_cast<std::size_t>(nTot), d_batch_up.data());
                d_batch_r = d_batch_up.data();
            }

            // float32 累加（scale 后 CGEMM）
            {
                auto d_scaled = allocGramTemp<ctComplex>(
                    gpu, static_cast<std::size_t>(nTot),
                    "buildPhspGramStreaming scaled batch");
                gramCheckCuda(
                    cudaMemcpy(d_scaled.data(), d_batch_r,
                               static_cast<std::size_t>(nTot) * sizeof(ctComplex),
                               cudaMemcpyDeviceToDevice),
                    "buildPhspGramStreaming cudaMemcpy(scaled)");
                const double* d_w = (gpu < static_cast<int>(phsp_weights_vec.size()))
                                        ? phsp_weights_vec[static_cast<std::size_t>(gpu)]
                                        : nullptr;
                int grid = (nTot + 255) / 256;
                CTPWA_LAUNCH(scalePhspAmpsKernel, grid, 256, 0, d_scaled.data(),
                             d_w ? d_w + c0 : nullptr, nch, ctx.n_polar,
                             ctx.n_amplitudes, 1.0 / ctx.W_total, 0);
                auto d_m = allocGramTemp<ctComplex>(
                    gpu,
                    static_cast<std::size_t>(ctx.n_amplitudes) * ctx.n_amplitudes,
                    "buildPhspGramStreaming matrix (float32)");
                ctComplex alpha = ctMake(1.0f, 0.0f), beta = ctMake(0.0f, 0.0f);
                gramCheckCublas(
                    CUBLAS_CGEMM(cublas.handle, CUBLAS_OP_N, CUBLAS_OP_C,
                                 ctx.n_amplitudes, ctx.n_amplitudes,
                                 nch * ctx.n_polar, &alpha, d_scaled.data(),
                                 ctx.n_amplitudes, d_scaled.data(),
                                 ctx.n_amplitudes, &beta, d_m.data(),
                                 ctx.n_amplitudes),
                    "buildPhspGramStreaming CGEMM");
                ctpwa::multi_gpu_add_peer<ctComplex>(
                    gpu, d_m.data(), ctx.primary_dev,
                    ctx.d_phsp_matrix->data(),
                    (std::size_t)ctx.n_amplitudes * ctx.n_amplitudes,
                    ctMake(1.0f, 0.0f), peer_scratch);
            }

            // double 累加（cast → ZGEMM）
            {
                auto d_batch_d = allocGramTemp<cuDoubleComplex>(
                    gpu, static_cast<std::size_t>(nTot),
                    "buildPhspGramStreaming double batch");
                if (d_batch_up) {
                    // double .so 上 cuDoubleComplex 与 ctComplex 布局相同:
                    // 直接 D2D 拷贝上转段（值=double 原生, 与 cast kernel 等价）
                    gramCheckCuda(
                        cudaMemcpy(d_batch_d.data(), d_batch_up.data(),
                                   static_cast<std::size_t>(nTot) *
                                       sizeof(cuDoubleComplex),
                                   cudaMemcpyDeviceToDevice),
                        "buildPhspGramStreaming cudaMemcpy(double batch)");
                } else {
                    int grid2 = (nTot + 255) / 256;
                    CTPWA_LAUNCH(castPhspBatchToDoubleKernel, grid2, 256, 0,
                                 d_batch[static_cast<std::size_t>(gpu)],
                                 d_batch_d.data(), nTot);
                }
                // 与 float32 分支**同一归一化**：A ← A·sqrt(w/ctx.W_total)。
                // 之前漏了这一步，double 矩阵是 Σ A A^H（未加权/未除 W），
                // 下游又乘回 ctx.W_total → W_rec 大 N 倍、有 phsp_weights 时整个
                // interference_rec 变成无权重矩阵。
                {
                    const double* d_w =
                        (gpu < static_cast<int>(phsp_weights_vec.size()))
                            ? phsp_weights_vec[static_cast<std::size_t>(gpu)]
                            : nullptr;
                    scalePhspAmpsDouble(d_batch_d.data(), d_w ? d_w + c0 : nullptr,
                                        nch, ctx.n_polar, ctx.n_amplitudes,
                                        1.0 / ctx.W_total);
                }
                auto d_md = allocGramTemp<cuDoubleComplex>(
                    gpu,
                    static_cast<std::size_t>(ctx.n_amplitudes) * ctx.n_amplitudes,
                    "buildPhspGramStreaming matrix (double)");
                cuDoubleComplex alpha = make_cuDoubleComplex(1.0, 0.0);
                cuDoubleComplex beta = make_cuDoubleComplex(0.0, 0.0);
                gramCheckCublas(
                    cublasZgemm(cublas.handle, CUBLAS_OP_N, CUBLAS_OP_C,
                                ctx.n_amplitudes, ctx.n_amplitudes,
                                nch * ctx.n_polar, &alpha, d_batch_d.data(),
                                ctx.n_amplitudes, d_batch_d.data(),
                                ctx.n_amplitudes, &beta, d_md.data(),
                                ctx.n_amplitudes),
                    "buildPhspGramStreaming ZGEMM");
                ctpwa::multi_gpu_add_peer<cuDoubleComplex>(
                    gpu, d_md.data(), ctx.primary_dev,
                    ctx.d_phsp_matrix_double->data(),
                    (std::size_t)ctx.n_amplitudes * ctx.n_amplitudes,
                    make_cuDoubleComplex(1.0, 0.0), peer_scratch_d);
            }

            // 批振幅（含占位 GPU 的 1 事件缓冲）与上转段在块末 RAII 释放。
            d_batch.clear();
            ctpwa::ensure_device(gpu);
        }
    }
    ctpwa::ensure_device(ctx.primary_dev);
    mergePhspGramWorkspacePeak(workspace_peak_bytes_per_gpu, local_peak);
}

}  // namespace ctpwa
