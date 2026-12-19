// src/app/ResultBuilder.cu — 结果构建（逐事件强度、归一化、观测直方图）
//
// 本文件由 AnalysisWrite.cu 中原 writeResult 的结果构建/直方图填充段抽出。
// 只依赖 AnalysisContext 与两个回调（OutputWorkspace、流式振幅重建），
// 不直接写 ROOT 文件；ROOT 写出仍由 writeResult / RootResultWriter 完成。
// P1.5 / INV-09：所需 app helper 来自 AppSupport.h，不再反向 include 上层编排头。
// Phase 2C 复审加固：全量结果（final/partial）与四动量设备缓冲严格按
// ResultBuilderOps::write_memory_plan（FitExecutionPlan output_* 字段）分配并
// 校验布局；小缓冲按 WriteMemoryPlan.h 口径计入实测 output_full 高水位。
#include <ResultBuilder.h>

#include <AppSupport.h>       // convertToLorentzVectors / sanitizeROOTName 等 app helper
#include <AmplitudeStore.h>   // AmplitudeStore 字段（d_all_amplitudes / n_polar / ...）
#include <EventLayout.h>      // EventLayout 字段（events / events_offsets / ...）
#include <EventCounts.h>
#include <Backend.h>          // CTPWA_KERNEL / CTPWA_LAUNCH
#include <BackendHelpers.h>   // ctpwa_dev
#include <DeviceGuard.h>      // ctpwa::ensure_device
#include <DevBuffer.h>        // 设备缓冲 RAII（异常路径不泄漏）
#include <cuda_runtime.h>     // cudaMalloc / cudaMemcpy / cudaFree / cudaMemset
#include <Figure.cuh>
#include <MixedPrecision.h>
#include <ComputeResults.cuh>

#include <algorithm>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace ctpwa {

namespace {

// 窄测试故障注入（仅测试设置；默认零行为）：CTPWA_TEST_FAIL_WRITE_RESULT=<stage>
// 在结果构建期抛 std::runtime_error，用于验证设备缓冲 RAII 在异常路径不泄漏、
// 可恢复且状态一致。stage：after_buffers / in_gpu_loop / before_release。
void maybeFailResultTestStage(const char* stage)
{
    const char* v = std::getenv("CTPWA_TEST_FAIL_WRITE_RESULT");
    if (v != nullptr && std::strcmp(v, stage) == 0) {
        throw std::runtime_error(std::string("injected test failure: ") +
                                 "CTPWA_TEST_FAIL_WRITE_RESULT=" + stage);
    }
}

// Phase 2C 复审加固：计划字段 vs 实际写出布局不一致时的统一错误文本。
std::string outputPlanMismatch(const char* who, std::size_t gpu,
                               const char* what, std::size_t plan,
                               std::size_t layout)
{
    return std::string(who) + ": output plan mismatch on gpu " +
           std::to_string(gpu) + " for " + what + " (plan=" +
           std::to_string(plan) + ", layout=" + std::to_string(layout) +
           "); FitExecutionPlan output_* fields are stale or mismatched";
}

}  // namespace

// ---------------------------------------------------------------------------
// phsp_weights: 逐事例权重进入写出的逐事件结果
//
// NLL 的归一化/梯度/Hessian 从一开始就用 phsp_weights，但 computeResults
// 只算 |A|^2。于是带权 phsp（效率修正/加权 MC）时：
//   * 模型直方图 hfit / h_<分波> 的形状是无权的；
//   * h_phsp_integral 也是无权的，normFactor 虽仍把总面积归一到达 dataIntegral，
//     但各 bin 的比例是错的；
//   * saved_weight 树的 totalweight / weight_i 同样缺权。
// 这里把权重乘进逐事件 total/partial（与 NLL 的 Σ w|A|² 同口径），后续
// host 拷贝、saved_weight 树和 Plot 直方图都自动带权。
// ---------------------------------------------------------------------------
static CTPWA_KERNEL void applyPhspWeightToResultsKernel(
    double* __restrict__ total, double* __restrict__ partials,
    const double* __restrict__ weights, int n_events, int npartials)
{
    const int ev = CTPWA_TID();
    if (ev >= n_events) return;
    const double w = weights[ev];
    if (total != nullptr) total[ev] *= w;
    if (partials != nullptr) {
        for (int p = 0; p < npartials; ++p)
            partials[(size_t)p * (size_t)n_events + (size_t)ev] *= w;
    }
}

static void applyPhspWeightToResults(double* d_total, double* d_partial,
                                     const double* d_weights,
                                     int n_events, int npartials)
{
    if (n_events <= 0 || d_weights == nullptr) return;
    const int grid = (n_events + 255) / 256;
    CTPWA_LAUNCH(applyPhspWeightToResultsKernel, grid, 256, 0,
                 d_total, d_partial, d_weights, n_events, npartials);
}

FitResult buildFitResult(const AnalysisContext& ctx,
                         const ResultBuilderOps& ops,
                         const torch::Tensor& extended_vector,
                         const std::vector<int>& wave_mask_host,
                         bool has_waves)
{
    ctpwa::ensure_device(ctx.primary_dev);

        const int target_dev = ctx.primary_dev;

        int npartials = ctx.amplitudes->nSLvectors.size();
        const std::size_t n_gpus = ctx.amplitudes->d_all_amplitudes.size();

        // 四动量索引（写出直方图与 convertToLorentzVectors 共用）：config Particles
        // 全量（含初态 Jpsi），即计划 output_momenta_bytes 的粒子索引空间。
        std::map<std::string, int> particleToIndex;
        for (int i = 0; i < (*ctx.particles).size(); ++i)
        {
            particleToIndex[(*ctx.particles)[i].name] = i;
        }
        const int n_particles = static_cast<int>(particleToIndex.size());

        // ---- Phase 2C 复审加固：全量写出缓冲计划校验（先于任何设备分配，fail-fast）----
        // 计划字节必须与真实布局一致；字段缺失/不一致显式抛 std::runtime_error，
        // 不静默回退旧公式。每卡口径：
        //   result_final   = n_phsp*8
        //   result_partial = n_phsp*npartials*8
        //   momenta        = (nPhsp+nData+nBkg)*n_config_particles*32
        //   misc           = 实际小缓冲上界（见 WriteMemoryPlan.h）
        if (ops.write_memory_plan.size() != n_gpus) {
            throw std::runtime_error(
                "buildFitResult: ops.write_memory_plan size (" +
                std::to_string(ops.write_memory_plan.size()) + ") != n_gpus (" +
                std::to_string(n_gpus) +
                "); FitExecutionPlan output_full plan missing/mismatched");
        }
        const std::size_t result_misc_bytes =
            ctpwa::writeResultObservedMiscBytes(has_waves, npartials,
                                                ctx.amplitudes->n_amplitudes);
        std::vector<std::size_t> momenta_bytes_per_gpu(n_gpus, 0);
        for (std::size_t i = 0; i < n_gpus; ++i) {
            const ctpwa::WriteMemoryPlan& wp = ops.write_memory_plan[i];
            const std::size_t ne = (std::size_t)ctx.event_layout->events[i][0];
            std::size_t n_total_events = 0;
            for (int n : ctx.event_layout->events[i])
                n_total_events += (std::size_t)n;
            const std::size_t expect_final = ne * sizeof(double);
            const std::size_t expect_partial =
                ne * (std::size_t)npartials * sizeof(double);
            const std::size_t expect_momenta = ctpwa::outputMomentaBytes(
                n_total_events, (std::size_t)n_particles);
            if (wp.output_result_final_bytes != expect_final)
                throw std::runtime_error(outputPlanMismatch(
                    "buildFitResult", i, "output_result_final_bytes",
                    wp.output_result_final_bytes, expect_final));
            if (wp.output_result_partial_bytes != expect_partial)
                throw std::runtime_error(outputPlanMismatch(
                    "buildFitResult", i, "output_result_partial_bytes",
                    wp.output_result_partial_bytes, expect_partial));
            if (wp.output_momenta_bytes != expect_momenta)
                throw std::runtime_error(outputPlanMismatch(
                    "buildFitResult", i, "output_momenta_bytes",
                    wp.output_momenta_bytes, expect_momenta));
            // 可选元数据交叉校验（AnalysisWrite 填 0 时跳过）。
            if (wp.n_phsp != 0 && (std::size_t)wp.n_phsp != ne)
                throw std::runtime_error(outputPlanMismatch(
                    "buildFitResult", i, "n_phsp",
                    (std::size_t)wp.n_phsp, ne));
            if (wp.n_total_events != 0 &&
                (std::size_t)wp.n_total_events != n_total_events)
                throw std::runtime_error(outputPlanMismatch(
                    "buildFitResult", i, "n_total_events",
                    (std::size_t)wp.n_total_events, n_total_events));
            if (wp.n_partials != 0 && wp.n_partials != npartials)
                throw std::runtime_error(outputPlanMismatch(
                    "buildFitResult", i, "n_partials",
                    (std::size_t)wp.n_partials, (std::size_t)npartials));
            if (wp.n_particles != 0 && wp.n_particles != n_particles)
                throw std::runtime_error(outputPlanMismatch(
                    "buildFitResult", i, "n_particles",
                    (std::size_t)wp.n_particles, (std::size_t)n_particles));
            if (result_misc_bytes > wp.output_misc_bytes) {
                throw std::runtime_error(
                    "buildFitResult: misc small-buffer bytes (" +
                    std::to_string(result_misc_bytes) +
                    ") exceed plan output_misc_bytes (" +
                    std::to_string(wp.output_misc_bytes) + ") on gpu " +
                    std::to_string(i));
            }
            if (wp.full_bytes != wp.expected_full_bytes()) {
                throw std::runtime_error(
                    "buildFitResult: output plan full_bytes (" +
                    std::to_string(wp.full_bytes) + ") != max(result,interf)+misc (" +
                    std::to_string(wp.expected_full_bytes()) + ") on gpu " +
                    std::to_string(i));
            }
            momenta_bytes_per_gpu[i] = wp.output_momenta_bytes;
        }

        // 将extended_vector分配到多个GPU
        std::vector<torch::Tensor> extended_vec_per_gpu;
        for (int i = 0; i < ctx.amplitudes->d_all_amplitudes.size(); ++i) {
            extended_vec_per_gpu.push_back(extended_vector.to(ctpwa_dev(i)));
        }

        // 每个GPU在自己的设备上按计划字节分配输出缓冲区（DevBuffer 持有所有权：
        // 计算期任何异常都会在栈展开时释放；显式 reset 时机保持在直方图写完之后）。
        std::vector<ctpwa::DevBuffer<double>> d_final_result_vec(n_gpus);
        std::vector<ctpwa::DevBuffer<double>> d_partial_result_vec(n_gpus);
        for (std::size_t i = 0; i < n_gpus; ++i) {
            ctpwa::ensure_device((int)i);
            const ctpwa::WriteMemoryPlan& wp = ops.write_memory_plan[i];
            // 计划字节 0（本卡无 phsp 事件）时不分配（避免 DevBuffer 的 1 元素占位
            // 超出计划）；非零时按计划字节精确分配并核对。
            if (wp.output_result_final_bytes > 0) {
                d_final_result_vec[i].allocate(
                    (int)i, wp.output_result_final_bytes / sizeof(double));
                if (d_final_result_vec[i].bytes() != wp.output_result_final_bytes)
                    throw std::runtime_error(outputPlanMismatch(
                        "buildFitResult", i, "allocated output_result_final_bytes",
                        wp.output_result_final_bytes,
                        d_final_result_vec[i].bytes()));
            }
            if (wp.output_result_partial_bytes > 0) {
                d_partial_result_vec[i].allocate(
                    (int)i, wp.output_result_partial_bytes / sizeof(double));
                if (d_partial_result_vec[i].bytes() !=
                    wp.output_result_partial_bytes)
                    throw std::runtime_error(outputPlanMismatch(
                        "buildFitResult", i, "allocated output_result_partial_bytes",
                        wp.output_result_partial_bytes,
                        d_partial_result_vec[i].bytes()));
                // ⚠️ 必须清零: kernel 对 partial 用 += 累加（总权重是 = 赋值），
                // 不清零 = 垃圾内存 → weight_<i> 分支一直是错的（守恒校验发掘）
                cudaMemset(d_partial_result_vec[i].data(), 0,
                    wp.output_result_partial_bytes);
            }
        }
        ctpwa::ensure_device(target_dev);

        // 窄测试故障注入：输出缓冲已分配（DevBuffer 必须在异常路径回收）。
        maybeFailResultTestStage("after_buffers");

        // 分配nSLvectors_的设备内存
        // int* d_nSLvectors;
        // cudaMalloc(&d_nSLvectors, amplitudes_.nSLvectors.size() * sizeof(int));
        // cudaMemcpy(d_nSLvectors, amplitudes_.nSLvectors.data(), npartials * sizeof(int), cudaMemcpyHostToDevice);

        // 分配干涉矩阵和事件干涉项的设备内存
        // 干涉矩阵不再由 computeResults 累加（改由 computeFileBatchIntegrals 出
        // interference_rec/gen），这里传 nullptr 省掉每事例 n² 次原子操作。

        // 阶段 4.3：跨卡计数走 ctpwa::countEvents（纯 host，不再在 app 层写 per-GPU 循环）
        const ctpwa::EventCounts counts = ctpwa::countEvents(ctx.event_layout->events);
        const int N_phsp = counts.phsp;
        const int N_data = counts.data;
        const int N_bkg = counts.bkg;

        double h_phsp_integral = 0.0;
        // 阶段 4.4：逐事件结果收进 FitResult（std::vector 自动释放，
        // 不再需要 h_guard 手工 delete[]；大样本下 N_phsp×npartials×8B 可达 GB 级）
        ctpwa::FitResult fit_result;
        fit_result.resize(N_phsp, npartials);
        fit_result.legends = (*ctx.legends);
        int ev_cumulative = 0;  // 多GPU累加偏移
        for (size_t gpu = 0; gpu < n_gpus; ++gpu) {
            ctpwa::ensure_device(gpu);
            // 每 GPU 临时缓冲全部 DevBuffer RAII：异常路径自动释放，释放时机与
            // 原循环末尾的 cudaFree 相同（本 GPU 迭代结束即析构）。
            ctpwa::DevBuffer<int> d_nSLvectors(
                (int)gpu, ctx.amplitudes->nSLvectors.size());
            cudaMemcpy(d_nSLvectors.data(), ctx.amplitudes->nSLvectors.data(),
                npartials * sizeof(int), cudaMemcpyHostToDevice);
            // 单个GPU integral
            ctpwa::DevBuffer<double> d_total_integral_gpu((int)gpu, 1);
            cudaMemset(d_total_integral_gpu.data(), 0, sizeof(double));
            // 单个GPU event interference（本函数不用, 传 nullptr; writeInterfResult 使用）
            // 子集选择（waves 非空时）: mask + 子集积分缓冲
            ctpwa::DevBuffer<int> d_wave_mask_gpu;
            ctpwa::DevBuffer<double> d_selected_integral_gpu;
            if (has_waves) {
                d_wave_mask_gpu.allocate((int)gpu, (size_t)npartials);
                cudaMemcpy(d_wave_mask_gpu.data(), wave_mask_host.data(),
                    npartials * sizeof(int), cudaMemcpyHostToDevice);
                d_selected_integral_gpu.allocate((int)gpu, 1);
                cudaMemset(d_selected_integral_gpu.data(), 0, sizeof(double));
            }

            // 窄测试故障注入：本 GPU 临时缓冲已分配（异常路径由 RAII 回收）。
            maybeFailResultTestStage("in_gpu_loop");

            /////////////////////////
            /////////////////////////
            // 分块临时缓冲（两分支共用；按"够用就复用"分配）
            // 每卡一份、按 analysis 持有：跨调用复用（批大小不变时零分配）
            ctpwa::OutputWorkspace& outWs = ops.output_workspace((int)gpu);

            if (!ctx.amplitudes->phsp_freed) {
                // phsp 驻留模式: 逐批上转 + computeResults 累加。原实现整表
                // upcast(double 副本) + computeResults 内部整段临时, 大 phsp 下
                // 峰值 = 2×PA×nEv×16B(可达 7GB+), A100-40GB 实测 OOM →
                // 改按批（峰值 ~批内 2×PA×16B, 默认 100k 事件 ≈ 0.3GB）。
                int ne = ctx.event_layout->events[gpu][0];
                if (ne > 0) {
                    // Phase 2C：批窗口来自 FitExecutionPlan::write_result_batch_events
                    // （CTPWA_WR_BATCH / 200MB-per-ev 公式已在计划构建期处理；本层不再
                    // 查询空闲显存或读 env）。
                    const int batch_cap = ops.write_result_batch_events;
                    TORCH_CHECK(batch_cap > 0,
                        "buildFitResult: write_result_batch_events must be > 0 "
                        "(FitExecutionPlan not injected into ResultBuilderOps)");
                    const ctComplex* d_amp_base = ctx.amplitudes->d_all_amplitudes[gpu];
                    for (int c0 = 0; c0 < ne; c0 += batch_cap) {
                        int nch = std::min(batch_cap, ne - c0);
                        const ctComplex* d_amp_seg = d_amp_base;
                        if (ctx.amplitudes->float_amps && !ctIsFloatComplex) {
                            // 注意: A 表为 float2(8B) 存储而 d_amp_base 是
                            // ctComplex*(16B 语义) —— 段偏移必须按 float2 算术,
                            // 否则 c0>0 的批指针翻倍错位（分批后 hfit 全 nan）
                            const float2* f2 =
                                reinterpret_cast<const float2*>(d_amp_base)
                                + (size_t)c0 * ctx.amplitudes->n_polar * ctx.amplitudes->n_amplitudes;
                            const std::size_t nElem =
                                (size_t)nch * ctx.amplitudes->n_polar * ctx.amplitudes->n_amplitudes;
                            d_amp_seg = upcastAmpSegToDouble(
                                reinterpret_cast<const ctComplex*>(f2), nElem,
                                outWs.ampUpcast(nElem));
                        } else {
                            d_amp_seg =
                                d_amp_base + (size_t)c0 * ctx.amplitudes->n_polar * ctx.amplitudes->n_amplitudes;
                        }
                        // 批缓冲由 OutputWorkspace 复用：批大小在一轮内恒定，
                        // 因此只会在第一批真正分配（原来是每批 malloc 三块）。
                        double* d_ct = outWs.chunkTotal((size_t)nch);
                        double* d_cp = outWs.chunkPartial((size_t)nch * npartials);
                        cudaMemset(d_cp, 0,
                                   (size_t)nch * npartials * sizeof(double));
                        computeResults(d_amp_seg,
                            reinterpret_cast<const ctComplex*>(
                                extended_vec_per_gpu[gpu].data_ptr()),
                            d_ct, d_total_integral_gpu.data(), d_cp,
                            nullptr, nullptr,
                            d_wave_mask_gpu.data(), d_selected_integral_gpu.data(),
                            d_ct,
                            nullptr, 0,
                            d_nSLvectors.data(), npartials, nch, ctx.amplitudes->n_amplitudes,
                            ctx.amplitudes->n_polar);
                        // 批结果拷回全尺寸缓冲偏移（total 段 = 赋值, partial
                        // 段 [p][ev] 主序）
                        cudaMemcpy(d_final_result_vec[gpu].data() + c0, d_ct,
                                   (size_t)nch * sizeof(double),
                                   cudaMemcpyDeviceToDevice);
                        for (int p = 0; p < npartials; ++p)
                            cudaMemcpy(d_partial_result_vec[gpu].data()
                                           + (size_t)p * ne + c0,
                                       d_cp + (size_t)p * nch,
                                       (size_t)nch * sizeof(double),
                                       cudaMemcpyDeviceToDevice);
                    }
                }
            } else {
                // phsp 流式模式: 按批重算 phsp 振幅 → computeResults 逐批累加
                int ne = ctx.event_layout->events[gpu][0];
                if (ne > 0) {
                    // Phase 2C：流式写出分块来自 FitExecutionPlan::phsp_stream_batch_events
                    // （与初始化流式 Gram 同源；不再在 app 层写第二套公式/查空闲显存）。
                    const int batch_cap = ops.phsp_stream_batch_events;
                    TORCH_CHECK(batch_cap > 0,
                        "buildFitResult: phsp_stream_batch_events must be > 0 "
                        "(FitExecutionPlan not injected into ResultBuilderOps)");
                    auto saved_ev = ctx.event_layout->events_offsets, saved_amp = ctx.event_layout->amp_offsets;
                    for (int c0 = 0; c0 < ne; c0 += batch_cap) {
                        int nch = std::min(batch_cap, ne - c0);
                        std::vector<std::map<std::string, std::vector<LorentzVector>>> Vp4_chunk(ctx.event_layout->n_gpus);
                        for (int g = 0; g < ctx.event_layout->n_gpus; ++g) {
                            if (g == (int)gpu) {
                                for (const auto& [k, v] : (*ctx.Vp4_all)[gpu])
                                    Vp4_chunk[g][k].assign(v.begin() + c0, v.begin() + c0 + nch);
                                ctx.event_layout->events_offsets[g] = {0, nch};
                                ctx.event_layout->amp_offsets[g] = {0, nch * ctx.amplitudes->n_polar * ctx.amplitudes->n_amplitudes};
                            } else {
                                for (const auto& [k, v] : (*ctx.Vp4_all)[g])
                                    Vp4_chunk[g][k].assign(v.begin(), v.begin() + 1);
                                ctx.event_layout->events_offsets[g] = {0, 1};
                                ctx.event_layout->amp_offsets[g] = {0, ctx.amplitudes->n_polar * ctx.amplitudes->n_amplitudes};
                            }
                        }
                        ctpwa::MultiGpuStorage<ctComplex> d_chunk = ops.calculate_amplitudes(Vp4_chunk);
                        ctpwa::ensure_device(gpu);
                        double* d_ct = outWs.chunkTotal((size_t)nch);
                        double* d_cp = outWs.chunkPartial((size_t)nch * npartials);
                        cudaMemset(d_cp, 0, (size_t)nch * npartials * sizeof(double));
                        {
                        const ctComplex* d_chunk_res = d_chunk[gpu];
                        if (ctx.amplitudes->float_amps && !ctIsFloatComplex) {
                            size_t nElem = (size_t)nch * ctx.amplitudes->n_polar * ctx.amplitudes->n_amplitudes;
                            d_chunk_res = upcastAmpSegToDouble(
                                d_chunk_res, nElem, outWs.ampUpcast(nElem));
                        }
                        computeResults(d_chunk_res,
                            reinterpret_cast<const ctComplex*>(extended_vec_per_gpu[gpu].data_ptr()),
                            d_ct, d_total_integral_gpu.data(), d_cp,
                            nullptr, nullptr,
                            d_wave_mask_gpu.data(), d_selected_integral_gpu.data(),
                            d_ct,
                            nullptr, 0,
                            d_nSLvectors.data(), npartials, nch, ctx.amplitudes->n_amplitudes, ctx.amplitudes->n_polar);
                        }
                        // 拷贝进全尺寸结果缓冲（chunk 结果 → 偏移 c0）
                        cudaMemcpy(d_final_result_vec[gpu].data() + c0, d_ct,
                                   nch * sizeof(double), cudaMemcpyDeviceToDevice);
                        for (int p = 0; p < npartials; ++p)
                            cudaMemcpy(d_partial_result_vec[gpu].data() + (size_t)p * ne + c0,
                                       d_cp + (size_t)p * nch, nch * sizeof(double),
                                       cudaMemcpyDeviceToDevice);
                        d_chunk.clear();
                        ctpwa::ensure_device(gpu);
                    }
                    ctx.event_layout->events_offsets = saved_ev;
                    ctx.event_layout->amp_offsets = saved_amp;
                }
            }

            // phsp_weights: 逐事件 total/partial 乘权（与 NLL 的 w·|A|² 同口径）。
            // 必须在 host 拷贝与直方图填充之前，这样 saved_weight 树和 Plot 都带权。
            if (gpu < (*ctx.phsp_weights).size() && (*ctx.phsp_weights)[gpu] != nullptr) {
                const int ne_w = ctx.event_layout->events[gpu][0];
                if (ne_w > 0)
                    applyPhspWeightToResults(d_final_result_vec[gpu].data(),
                        d_partial_result_vec[gpu].data(), (*ctx.phsp_weights)[gpu],
                        ne_w, npartials);
            }

            // 将单个GPU的结果累加到全局结果
            const int ne_gpu = ctx.event_layout->events[gpu][0];
            if (ne_gpu > 0) {
                std::vector<double> h_total_results_gpu((size_t)ne_gpu);
                cudaMemcpy(h_total_results_gpu.data(), d_final_result_vec[gpu].data(),
                           (size_t)ne_gpu * sizeof(double), cudaMemcpyDeviceToHost);
                // 积分从 host 逐事件结果求和（带权；waves 子集已在 kernel 里覆盖 total）
                for (int e = 0; e < ne_gpu; ++e)
                    h_phsp_integral += h_total_results_gpu[(size_t)e];
                std::copy(h_total_results_gpu.begin(), h_total_results_gpu.end(),
                          fit_result.total.begin() + ev_cumulative);
                // 每 GPU 块是 [分量][事件]（p-major）→ 展开到全局 [分量][全事件] 布局
                for (int p = 0; p < npartials; ++p)
                    cudaMemcpy(fit_result.partials.data() + (size_t)p * N_phsp + ev_cumulative,
                        d_partial_result_vec[gpu].data() + (size_t)p * ne_gpu,
                        (size_t)ne_gpu * sizeof(double), cudaMemcpyDeviceToHost);
            }
            fit_result.phsp_integral = h_phsp_integral;
            ev_cumulative += ne_gpu;
            // 本 GPU 的临时 DevBuffer 在循环迭代末尾析构释放（与原手工 cudaFree 同时机）。

        }

        // bkg weights积分
        double h_bkg_integral = 0.0;
        // if (bkg_weights_ != nullptr && bkg_length > 0)
        if (!(*ctx.bkg_weights).empty() && N_bkg > 0)
        {
            h_bkg_integral = *ctx.bkg_integral;
            // // thrust::device_ptr<double> d_ptr(bkg_weights_);
            // // std::cout << "Calculating background integral with " << event_layout_.events[2] << " events..." << std::endl;
            // // h_bkg_integral = thrust::reduce(d_ptr, d_ptr + event_layout_.events[2]);
            // // h_bkg_integral = thrust::reduce(d_ptr, d_ptr + bkg_length /
            // // amplitudes_.n_polar, 0.0, thrust::plus<double>());
            // for (size_t gpu = 0; gpu < amplitudes_.d_all_amplitudes.size(); ++gpu) {
            //     ctpwa::ensure_device(gpu);
            //     if (event_layout_.events[gpu][2] > 0) {
            //         // double* d_bkg_weights_gpu;
            //         // cudaMalloc(&d_bkg_weights_gpu, event_layout_.events[gpu][2] * sizeof(double));
            //         // cudaMemcpy(d_bkg_weights_gpu, bkg_weights_[gpu], event_layout_.events[gpu][2] * sizeof(double), cudaMemcpyDeviceToDevice);
            //         thrust::device_ptr<double> d_ptr_gpu(bkg_weights_[gpu]);
            //         h_bkg_integral += thrust::reduce(d_ptr_gpu, d_ptr_gpu + event_layout_.events[gpu][2]);
            //         // cudaFree(d_bkg_weights_gpu);
            //     }
            // }
        }

        // int dataIntegral = data_length / amplitudes_.n_polar;
        // if (bkg_fix_ != nullptr && bkg_length > 0)
        // data 加权时用总权重（无权重时 = 事件数），与 NLL 的 N_eff 一致
        double dataIntegral = *ctx.data_total_weight;
        if (N_bkg > 0)
        {
            if (h_bkg_integral > 0)
            {
                dataIntegral -= h_bkg_integral;
            }
            else
            {
                dataIntegral -= N_bkg;
            }
        }
        // 空 phsp（N_phsp=0）时 h_phsp_integral=0；inf 会把所有 plot 直方图
        // scale 成 inf。没有 phsp 就没有可画的拟合分布，保持 1.0 即可。
        double normFactor = (h_phsp_integral > 0.0)
            ? static_cast<double>(dataIntegral) / h_phsp_integral : 1.0;

        // 阶段 4.4：归一化量也进 FitResult（writer 只吃它，不再读局部变量）
        fit_result.phsp_integral = h_phsp_integral;
        fit_result.data_integral = static_cast<double>(dataIntegral);
        fit_result.norm_factor = normFactor;

        auto plotconfig = ctx.config->getPlotConfigs();

        // convertToLorentzVectors 自第一个 cudaMalloc 起即把指针登记进返回的
        // DeviceMomentaList（RAII）；helper 构造途中异常也会释放已分配指针。
        // Phase 2C：按计划 output_momenta_bytes 分配并交叉校验（计划 =
        // 全部样本事件 × config 粒子数 × 32B）；直方图写完后仍显式 reset。
        DeviceMomentaList device_momenta_list =
            convertToLorentzVectors((*ctx.Vp4_all), particleToIndex,
                                    &momenta_bytes_per_gpu);
        if (device_momenta_list.size() != n_gpus) {
            throw std::runtime_error(
                "buildFitResult: convertToLorentzVectors returned " +
                std::to_string(device_momenta_list.size()) +
                " devices, expected " + std::to_string(n_gpus));
        }
        // Phase 2C：此刻全量写出缓冲同时存活（结果/partial/四动量 + 小缓冲），
        // 上报本卡输出峰值（高水位 max）；analysis 在 refreshMemoryLedger 中记入
        // ledger region output_full。
        for (std::size_t i = 0; i < n_gpus; ++i) {
            const ctpwa::WriteMemoryPlan& wp = ops.write_memory_plan[i];
            const std::size_t observed_full =
                wp.output_result_final_bytes + wp.output_result_partial_bytes +
                wp.output_momenta_bytes + result_misc_bytes;
            ctpwa::updateObservedPeak(ops.output_full_peak_bytes, i, observed_full);
        }

        // 计算并保存data直方图
        // data_weights_ 为空/该 GPU 无权重时返回 nullptr，填充 kernel 按权重 1 处理。
        auto data_weights_for_gpu = [&ctx](size_t gpu) -> double* {
            return gpu < (*ctx.data_weights).size() ? (*ctx.data_weights)[gpu] : nullptr;
        };
        // =====================================================================
        // 统一观测直方图 (Plot 序列 form, type=="obs"): 1d/2d 自动区分
        //   数据 hdata: data_weights_（无权重时按 1）;  模型 hfit: phsp 权重
        //   d_final_result_vec (全模型或 waves 子集) × normFactor
        // =====================================================================
        {
            std::vector<PlotConfig> obshists;
            for (const auto& pc : plotconfig)
                if (pc.type == "obs") obshists.push_back(pc);

            // 阶段 4.4b：1D 观测直方图改成"计算侧填 bin 数组，writer 建 TH1F"。
            // 2D 暂留原路径（下一轮再改）。
            fit_result.plots.clear();
            fit_result.plots.resize(obshists.size());
            for (size_t j = 0; j < obshists.size(); ++j) {
                auto& fp = fit_result.plots[j];
                fp.name = obshists[j].name;
                fp.is2d = (obshists[j].obs.size() == 2);
                fp.nbins = obshists[j].bins[0];
                fp.lo = obshists[j].ranges[0][0];
                fp.hi = obshists[j].ranges[0][1];
                if (fp.is2d) {
                    fp.nbins_y = obshists[j].bins[1];
                    fp.lo_y = obshists[j].ranges[1][0];
                    fp.hi_y = obshists[j].ranges[1][1];
                }
                const size_t ncell = fp.nCells();
                fp.data.assign(ncell, 0.0);
                fp.bkg.assign(ncell, 0.0);
                fp.fit.assign(ncell, 0.0);
            }
            // 从临时 TH1F/TH2F 把 bin 内容累加进向量（计算仍走原设备路径）
            auto acc1d = [](std::vector<double>& dst, TH1F* src) {
                if (!src) return;
                for (int b = 0; b < (int)dst.size(); ++b)
                    dst[(size_t)b] += src->GetBinContent(b + 1);
            };
            auto acc2d = [](std::vector<double>& dst, TH2F* src, int nb_y) {
                if (!src) return;
                const int nb_x = nb_y > 0 ? (int)(dst.size() / (size_t)nb_y) : 0;
                for (int bx = 0; bx < nb_x; ++bx)
                    for (int by = 0; by < nb_y; ++by)
                        dst[(size_t)bx * (size_t)nb_y + (size_t)by] += src->GetBinContent(bx + 1, by + 1);
            };
            if (!obshists.empty()) {
                // 防御: 过滤 bins/ranges 维度不足的项(正常解析不会发生; 兜底手写/旧 .so)
                std::vector<PlotConfig> valid;
                for (const auto& cfg : obshists) {
                    bool ok = (int)cfg.bins.size() >= (int)cfg.obs.size()
                           && (int)cfg.ranges.size() >= (int)cfg.obs.size();
                    for (int d = 0; ok && d < (int)cfg.obs.size(); ++d)
                        if (cfg.ranges[d].size() < 2) ok = false;
                    if (ok) valid.push_back(cfg);
                    else std::cerr << "Warning: 跳过格式不完整的 obs 项 '"
                                   << cfg.name << "' (bins/ranges 维度不足)" << std::endl;
                }
                obshists.swap(valid);
                // 顶层母粒子 index（Angle/CosAngle 的轴; 取第一个链的第一步母粒子）
                int motherIdx = -1;
                {
                    const auto& chains = ctx.config->getDecayChains();
                    if (!chains.empty() && !chains[0].decay_steps.empty()) {
                        auto it = particleToIndex.find(chains[0].decay_steps[0].mother);
                        if (it != particleToIndex.end()) motherIdx = it->second;
                    }
                }

                // ---- 数据直方图（1D/2D 都直接累加进 FitPlot 的 bin 数组）----
                for (size_t gpu = 0; gpu < device_momenta_list.size(); ++gpu) {
                    if (ctx.event_layout->events[gpu][1] == 0) continue;
                    ctpwa::ensure_device(gpu);
                    std::vector<TH1F*> t1(obshists.size(), nullptr);
                    std::vector<TH2F*> t2(obshists.size(), nullptr);
                    for (size_t j = 0; j < obshists.size(); ++j) {
                        const auto& cfg = obshists[j];
                        if (cfg.obs.size() == 1)
                            t1[j] = new TH1F((cfg.name + "_t").c_str(), "",
                                cfg.bins[0], cfg.ranges[0][0], cfg.ranges[0][1]);
                        else
                            t2[j] = new TH2F((cfg.name + "_t").c_str(), "",
                                cfg.bins[0], cfg.ranges[0][0], cfg.ranges[0][1],
                                cfg.bins[1], cfg.ranges[1][0], cfg.ranges[1][1]);
                    }
                    CalculateObsHist(
                        device_momenta_list[gpu] + ctx.event_layout->events_offsets[gpu][1] * n_particles,
                        particleToIndex, obshists, data_weights_for_gpu(gpu), t1, t2,
                        ctx.event_layout->events[gpu][1], n_particles, motherIdx);
                    for (size_t j = 0; j < obshists.size(); ++j) {
                        if (fit_result.plots[j].is2d) acc2d(fit_result.plots[j].data, t2[j], fit_result.plots[j].nbins_y);
                        else acc1d(fit_result.plots[j].data, t1[j]);
                    }
                    for (auto* h : t1) if (h) delete h;
                    for (auto* h : t2) if (h) delete h;
                }

                // ---- 本底直方图 hbkg (与旧格式一致: bkg 事件 × bkg_weights_, 不 Scale) ----
                if (N_bkg > 0) {
                    std::vector<TH1F*> obs1d_bkg(obshists.size(), nullptr);
                    std::vector<TH2F*> obs2d_bkg(obshists.size(), nullptr);
                    for (size_t j = 0; j < obshists.size(); ++j) {
                        const auto& cfg = obshists[j];
                        if (cfg.obs.size() == 1)
                            obs1d_bkg[j] = new TH1F((cfg.name + "_bkg").c_str(), "",
                                cfg.bins[0], cfg.ranges[0][0], cfg.ranges[0][1]);
                        else
                            obs2d_bkg[j] = new TH2F((cfg.name + "_bkg").c_str(), "",
                                cfg.bins[0], cfg.ranges[0][0], cfg.ranges[0][1],
                                cfg.bins[1], cfg.ranges[1][0], cfg.ranges[1][1]);
                    }
                    for (size_t gpu = 0; gpu < device_momenta_list.size(); ++gpu) {
                        if (ctx.event_layout->events[gpu][2] == 0) continue;
                        ctpwa::ensure_device(gpu);
                        std::vector<TH1F*> t1(obshists.size(), nullptr);
                        std::vector<TH2F*> t2(obshists.size(), nullptr);
                        for (size_t j = 0; j < obshists.size(); ++j) {
                            const auto& cfg = obshists[j];
                            if (cfg.obs.size() == 1)
                                t1[j] = new TH1F((cfg.name + "_t").c_str(), "",
                                    cfg.bins[0], cfg.ranges[0][0], cfg.ranges[0][1]);
                            else
                                t2[j] = new TH2F((cfg.name + "_t").c_str(), "",
                                    cfg.bins[0], cfg.ranges[0][0], cfg.ranges[0][1],
                                    cfg.bins[1], cfg.ranges[1][0], cfg.ranges[1][1]);
                        }
                        CalculateObsHist(
                            device_momenta_list[gpu] + ctx.event_layout->events_offsets[gpu][2] * n_particles,
                            particleToIndex, obshists, (*ctx.bkg_weights)[gpu], t1, t2,
                            ctx.event_layout->events[gpu][2], n_particles, motherIdx);
                        for (size_t j = 0; j < obshists.size(); ++j) {
                            if (fit_result.plots[j].nbins > 0)
                                acc1d(fit_result.plots[j].bkg, t1[j]);
                            if (fit_result.plots[j].is2d && t2[j])
                                acc2d(fit_result.plots[j].bkg, t2[j], fit_result.plots[j].nbins_y);
                            else if (obs2d_bkg[j]) obs2d_bkg[j]->Add(t2[j]);
                        }
                        for (auto* h : t1) if (h) delete h;
                        for (auto* h : t2) if (h) delete h;
                    }
                }

                // ---- 模型直方图（同样直接累加进 FitPlot）----
                for (size_t gpu = 0; gpu < device_momenta_list.size(); ++gpu) {
                    if (ctx.event_layout->events[gpu][0] == 0) continue;
                    ctpwa::ensure_device(gpu);
                    std::vector<TH1F*> t1(obshists.size(), nullptr);
                    std::vector<TH2F*> t2(obshists.size(), nullptr);
                    for (size_t j = 0; j < obshists.size(); ++j) {
                        const auto& cfg = obshists[j];
                        if (cfg.obs.size() == 1)
                            t1[j] = new TH1F((cfg.name + "_t").c_str(), "",
                                cfg.bins[0], cfg.ranges[0][0], cfg.ranges[0][1]);
                        else
                            t2[j] = new TH2F((cfg.name + "_t").c_str(), "",
                                cfg.bins[0], cfg.ranges[0][0], cfg.ranges[0][1],
                                cfg.bins[1], cfg.ranges[1][0], cfg.ranges[1][1]);
                    }
                    CalculateObsHist(device_momenta_list[gpu], particleToIndex,
                        obshists, d_final_result_vec[gpu].data(), t1, t2,
                        ctx.event_layout->events[gpu][0], n_particles, motherIdx);
                    for (size_t j = 0; j < obshists.size(); ++j) {
                        if (fit_result.plots[j].is2d) acc2d(fit_result.plots[j].fit, t2[j], fit_result.plots[j].nbins_y);
                        else acc1d(fit_result.plots[j].fit, t1[j]);
                    }
                    for (auto* h : t1) if (h) delete h;
                    for (auto* h : t2) if (h) delete h;
                }
                for (size_t j = 0; j < obshists.size(); ++j) {
                    // 先按 normFactor 缩放，再交给 writer（分波形状稍后单独写）
                    for (double& v : fit_result.plots[j].fit) v *= normFactor;
                }

                // ---- 分波形状: 每个 obs 图 × 每波 |A_i|² 权重 → h_<波名> ----
                // 阶段 4.4b：同样只填 bin 数组，writer 统一写（writePlotFit 里已有该路径）
                for (size_t j = 0; j < obshists.size(); ++j) {
                    auto& fp = fit_result.plots[j];
                    if (fp.nbins <= 0) continue;
                    const auto& cfg = obshists[j];
                    const bool is2 = cfg.obs.size() == 2;
                    const size_t ncell = fp.nCells();
                    fp.partial_names.assign((size_t)npartials, std::string());
                    fp.partials.assign((size_t)npartials, std::vector<double>(ncell, 0.0));
                    for (int p = 0; p < npartials; ++p)
                        fp.partial_names[(size_t)p] = sanitizeROOTName((*ctx.resonance_names)[p]);

                    for (size_t gpu = 0; gpu < device_momenta_list.size(); ++gpu) {
                        if (ctx.event_layout->events[gpu][0] == 0) continue;
                        ctpwa::ensure_device(gpu);
                        for (int p = 0; p < npartials; ++p) {
                            std::vector<PlotConfig> one = {cfg};
                            std::vector<TH1F*> t1(is2 ? 0 : 1, nullptr);
                            std::vector<TH2F*> t2(is2 ? 1 : 0, nullptr);
                            std::string tn = cfg.name + "_t" + std::to_string(p);
                            if (is2)
                                t2[0] = new TH2F(tn.c_str(), "",
                                    cfg.bins[0], cfg.ranges[0][0], cfg.ranges[0][1],
                                    cfg.bins[1], cfg.ranges[1][0], cfg.ranges[1][1]);
                            else
                                t1[0] = new TH1F(tn.c_str(), "",
                                    cfg.bins[0], cfg.ranges[0][0], cfg.ranges[0][1]);
                            double* partial_weight_ptr =
                                d_partial_result_vec[gpu].data() + (size_t)p * ctx.event_layout->events[gpu][0];
                            CalculateObsHist(device_momenta_list[gpu], particleToIndex,
                                one, partial_weight_ptr, t1, t2,
                                ctx.event_layout->events[gpu][0], n_particles, motherIdx);
                            if (is2) acc2d(fp.partials[(size_t)p], t2[0], fp.nbins_y);
                            else acc1d(fp.partials[(size_t)p], t1[0]);
                            if (!t1.empty() && t1[0]) delete t1[0];
                            if (!t2.empty() && t2[0]) delete t2[0];
                        }
                    }
                    // 与原实现一致：分波形状按 normFactor 缩放后再写
                    for (auto& pv : fp.partials)
                        for (double& v : pv) v *= normFactor;
                }
            }
        }

        // 直方图都写完之后，先释放逐事例设备缓冲，再跑矩阵/误差的全样本扫描。
        // 大统计量下这些缓冲非常占显存（每卡）：
        //   d_partial_result_vec = N_phsp × npartials × 8 B   （15M×20 → 2.4 GB）
        //   d_final_result_vec   = N_phsp × 8 B
        //   device_momenta_list  = N_phsp × n_final × sizeof(LorentzVector)
        // 不先放掉，后面每张矩阵/每个误差方向都要再分配批 workspace → 多卡 OOM。
        // 窄测试故障注入：此处仍在 buildFitResult 内、显式释放之前；若抛异常，
        // 大缓冲由 DevBuffer / DeviceMomentaList 的析构统一回收。
        maybeFailResultTestStage("before_release");
        for (auto& b : d_final_result_vec) b.reset();
        for (auto& b : d_partial_result_vec) b.reset();
        device_momenta_list.reset();
        ctpwa::ensure_device(target_dev);
    return fit_result;
}

}  // namespace ctpwa
