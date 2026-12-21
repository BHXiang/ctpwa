// src/io/GPUBatchSampler.cu — 见 include/io/GPUBatchSampler.h
//
// GPU 舍选只替换“w_eff / Imax 批量统计 / mask+compact”这一段：
//   source.next -> host 末态四动量（同一批只上传一次）
//     -> AmpEvaluator::intensityForwardOnlyDevice（device 强度，无 D2H）
//     -> GPU: w_eff, block max, mask/count/scan/保序 scatter accepted
//     -> D2H: block max/bad + accepted compact 数据
//     -> host: Imax/rejudge、mt19937_64 u、chunk 累积与最终拼装
// host RejectionSampler 的规则逐行保留；weighted 由调用方回退 host 路径。
#include <GPUBatchSampler.h>

#include <ToyMCBatchPlan.h>

#include <Backend.h>
#include <DevBuffer.h>
#include <DeviceGuard.h>
#include <PhaseSpaceSource.h>
#include <runtime/Runtime.h>

#include <cuda_runtime.h>
#include <torch/extension.h>

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace ctpwa {

namespace {

struct GPUSamplerDiagState {
    GPUSamplerDiagnostics d;
};

GPUSamplerDiagState g_diag;

void copy_checked(void* dst, const void* src, std::size_t bytes, Dir dir,
                  const char* what)
{
    if (bytes == 0) return;
    ctpwa::copy(dst, src, bytes, dir);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess)
        throw std::runtime_error(
            std::string("runRejectionSamplerGPU: ") + what +
            " copy failed: " + cudaGetErrorString(e));
}

void memset_checked(void* p, int value, std::size_t bytes, const char* what)
{
    if (bytes == 0) return;
    ctpwa::memset(p, value, bytes);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess)
        throw std::runtime_error(
            std::string("runRejectionSamplerGPU: ") + what +
            " memset failed: " + cudaGetErrorString(e));
}

void sync_checked(const char* what)
{
    cudaError_t e = cudaDeviceSynchronize();
    if (e == cudaSuccess) e = cudaGetLastError();
    if (e != cudaSuccess)
        throw std::runtime_error(
            std::string("runRejectionSamplerGPU: ") + what +
            " failed: " + cudaGetErrorString(e));
}

// ---------------------------------------------------------------------------
// Kernels（CTPWA 双后端宏；实际只在 CUDA 后端执行）
// ---------------------------------------------------------------------------
// 每事件一线程：w_eff = base ? base*I : I（base 为空时直接用 I，逐位保持 host 语义）
CTPWA_KERNEL void gpuSamplerWEffKernel(const double* __restrict__ intensity,
    const double* __restrict__ base, int n, double* __restrict__ w_eff)
{
    const int i = CTPWA_TID();
    if (i >= n) return;
    w_eff[i] = base ? base[i] * intensity[i] : intensity[i];
}

// 每 block 一线程的 block max（不依赖 shared memory/syncthreads，CPU 构建也能编译）。
CTPWA_KERNEL void gpuSamplerBlockMaxKernel(const double* __restrict__ w_eff,
    int n, int block_size, double* __restrict__ block_max,
    int* __restrict__ bad)
{
    const int b = CTPWA_TID();
    const long long lo64 = static_cast<long long>(b) * block_size;
    if (lo64 >= n) return;
    long long hi64 = lo64 + block_size;
    if (hi64 > n) hi64 = n;
    const int lo = static_cast<int>(lo64);
    const int hi = static_cast<int>(hi64);
    double m = -DBL_MAX;
    int had_bad = 0;
    for (int i = lo; i < hi; ++i) {
        const double v = w_eff[i];
        if (v <= DBL_MAX && v >= -DBL_MAX) {
            if (v > m) m = v;
        } else {
            had_bad = 1;
        }
    }
    block_max[b] = m;
    if (had_bad) atomicAdd(bad, 1);
}

// 接受 mask + 每 block 计数：判据与 host 完全一致（u_t * Imax < w_eff）。
CTPWA_KERNEL void gpuSamplerMaskCountKernel(const double* __restrict__ w_eff,
    const double* __restrict__ u, double imax, int n, int block_size,
    unsigned char* __restrict__ keep, int* __restrict__ block_counts)
{
    const int b = CTPWA_TID();
    const long long lo64 = static_cast<long long>(b) * block_size;
    if (lo64 >= n) return;
    long long hi64 = lo64 + block_size;
    if (hi64 > n) hi64 = n;
    const int lo = static_cast<int>(lo64);
    const int hi = static_cast<int>(hi64);
    int c = 0;
    for (int i = lo; i < hi; ++i) {
        const bool k = u[i] * imax < w_eff[i];
        keep[i] = k ? static_cast<unsigned char>(1)
                    : static_cast<unsigned char>(0);
        if (k) ++c;
    }
    block_counts[b] = c;
}

// 单线程前缀和：block_counts -> block_offsets + total_count。
CTPWA_KERNEL void gpuSamplerScanKernel(const int* __restrict__ counts,
    int n_blocks, int* __restrict__ offsets, int* __restrict__ total)
{
    if (CTPWA_TID() != 0) return;
    int sum = 0;
    for (int i = 0; i < n_blocks; ++i) {
        offsets[i] = sum;
        sum += counts[i];
    }
    *total = sum;
}

// 保序 scatter：每 block 一线程按 block 内候选顺序写出 accepted compact 数据。
CTPWA_KERNEL void gpuSamplerScatterKernel(const double* __restrict__ momenta,
    int coords, const double* __restrict__ w_eff,
    const double* __restrict__ u, const double* __restrict__ base,
    const unsigned char* __restrict__ keep,
    const int* __restrict__ offsets, int n, int block_size,
    double* __restrict__ acc_events, double* __restrict__ acc_weights,
    double* __restrict__ acc_u, double* __restrict__ acc_base)
{
    const int b = CTPWA_TID();
    const long long lo64 = static_cast<long long>(b) * block_size;
    if (lo64 >= n) return;
    long long hi64 = lo64 + block_size;
    if (hi64 > n) hi64 = n;
    const int lo = static_cast<int>(lo64);
    const int hi = static_cast<int>(hi64);
    int pos = offsets[b];
    for (int i = lo; i < hi; ++i) {
        if (!keep[i]) continue;
        const double* src =
            momenta + static_cast<std::size_t>(i) * static_cast<std::size_t>(coords);
        double* dst =
            acc_events + static_cast<std::size_t>(pos) * static_cast<std::size_t>(coords);
        for (int c = 0; c < coords; ++c) dst[c] = src[c];
        acc_weights[pos] = w_eff[i];
        acc_u[pos] = u[i];
        if (base) acc_base[pos] = base[i];
        ++pos;
    }
}

void validateExpectedOrder(const std::vector<std::string>& order, const char* who)
{
    if (order.empty()) return;
    for (std::size_t i = 0; i < order.size(); ++i) {
        if (order[i].empty())
            throw std::runtime_error(
                std::string(who) +
                ": expected_final_state_order contains an empty name");
        for (std::size_t j = 0; j < i; ++j)
            if (order[j] == order[i])
                throw std::runtime_error(
                    std::string(who) +
                    ": expected_final_state_order contains duplicate name '" +
                    order[i] + "'");
    }
}

}  // namespace

bool gpuSamplerAvailable()
{
#if defined(CTPWA_HAS_CUDA)
    const char* b = ctpwa::backend_name();
    return b != nullptr && std::string(b) == "cuda" && ctpwa::device_count() > 0;
#else
    return false;
#endif
}

GPUSamplerDiagnostics lastGPUSamplerDiagnostics()
{
    return g_diag.d;
}

RejectionSamplerResult runRejectionSamplerGPU(const RejectionSamplerGpuCtx& ctx,
                                              int64_t n)
{
    if (n <= 0)
        throw std::invalid_argument("runRejectionSamplerGPU: n 必须为正");
    if (!ctx.source || !ctx.evaluator)
        throw std::invalid_argument("runRejectionSamplerGPU: 回调未设置");
    if (!gpuSamplerAvailable())
        throw std::runtime_error(
            "runRejectionSamplerGPU: 需要 CUDA 后端与可用 GPU；"
            "请移除 CTPWA_TOYMC_SAMPLER=gpu 或使用 host 路径");
    if (ctx.evaluator->resolvedSpec().device != 0)
        throw std::runtime_error(
            "runRejectionSamplerGPU: GPU sampler 仅支持 device 0（got " +
            std::to_string(ctx.evaluator->resolvedSpec().device) + "）");

    if (!ctx.expected_frame.empty())
        validatePhaseSpaceReferenceFrame(
            ReferenceFrame{ ctx.expected_frame }, ctx.expected_frame,
            "runRejectionSamplerGPU: expected metadata");
    validateExpectedOrder(ctx.expected_final_state_order,
                          "runRejectionSamplerGPU");
    const bool use_expected_order = !ctx.expected_final_state_order.empty();
    const std::string expected_frame =
        ctx.expected_frame.empty() ? std::string(kMotherRestFrameName)
                                   : ctx.expected_frame;

    const int64_t batch_cap = std::max<int64_t>(1, ctx.batch);
    const int64_t n_final_i64 = ctx.source->nFinal();
    if (n_final_i64 <= 0)
        throw std::runtime_error(
            "runRejectionSamplerGPU: source nFinal() must be positive (got " +
            std::to_string(n_final_i64) + ")");
    if (n_final_i64 > static_cast<int64_t>(std::numeric_limits<int>::max()))
        throw std::runtime_error(
            "runRejectionSamplerGPU: source nFinal() exceeds INT_MAX");
    const int n_final = static_cast<int>(n_final_i64);
    if (n_final > std::numeric_limits<int>::max() / 4)
        throw std::runtime_error(
            "runRejectionSamplerGPU: n_final*4 exceeds INT_MAX");
    const ToyMCBatchPlan plan = buildToyMCBatchPlan(n_final, batch_cap);
    const int block_size = plan.block_size;
    const std::int64_t n_blocks_plan = plan.n_blocks;

    DeviceGuard guard(0);

    // 所有采样器缓冲按 plan 分配；任何一项失败都显式报错（析构自动释放已分配项）。
    DevBuffer<double> d_momenta(
        0, plan.momenta_bytes / sizeof(double));
    DevBuffer<double> d_base(0, plan.base_weights_bytes / sizeof(double));
    DevBuffer<double> d_u(0, plan.u_bytes / sizeof(double));
    DevBuffer<double> d_w_eff(0, plan.w_eff_bytes / sizeof(double));
    DevBuffer<double> d_block_max(0, plan.block_max_bytes / sizeof(double));
    DevBuffer<unsigned char> d_mask(0, plan.mask_bytes / sizeof(unsigned char));
    DevBuffer<int> d_block_counts(0, plan.block_counts_bytes / sizeof(int));
    DevBuffer<int> d_block_offsets(0, plan.block_offsets_bytes / sizeof(int));
    DevBuffer<int> d_total_count(0, 1);
    DevBuffer<int> d_bad(0, 1);
    DevBuffer<double> d_acc_events(
        0, plan.accepted_events_bytes / sizeof(double));
    DevBuffer<double> d_acc_weights(
        0, plan.accepted_weights_bytes / sizeof(double));
    DevBuffer<double> d_acc_u(0, plan.accepted_u_bytes / sizeof(double));
    DevBuffer<double> d_acc_base(
        0, plan.accepted_base_weights_bytes / sizeof(double));

    auto require = [](bool ok, const char* what) {
        if (!ok)
            throw std::runtime_error(
                std::string("runRejectionSamplerGPU: buffer allocation failed: ") +
                what);
    };
    require(static_cast<bool>(d_momenta), "momenta");
    require(static_cast<bool>(d_base), "base_weights");
    require(static_cast<bool>(d_u), "u");
    require(static_cast<bool>(d_w_eff), "w_eff");
    require(static_cast<bool>(d_block_max), "block_max");
    require(static_cast<bool>(d_mask), "mask");
    require(static_cast<bool>(d_block_counts), "block_counts");
    require(static_cast<bool>(d_block_offsets), "block_offsets");
    require(static_cast<bool>(d_total_count), "total_count");
    require(static_cast<bool>(d_bad), "bad_flag");
    require(static_cast<bool>(d_acc_events), "accepted_events");
    require(static_cast<bool>(d_acc_weights), "accepted_weights");
    require(static_cast<bool>(d_acc_u), "accepted_u");
    require(static_cast<bool>(d_acc_base), "accepted_base_weights");

    auto add_bytes = [](std::initializer_list<std::size_t> vals) {
        std::int64_t sum = 0;
        for (std::size_t v : vals) sum += static_cast<std::int64_t>(v);
        return sum;
    };
    const std::int64_t actual_sampler_bytes = add_bytes({
        d_momenta.bytes(), d_base.bytes(), d_u.bytes(), d_w_eff.bytes(),
        d_block_max.bytes(), d_mask.bytes(), d_block_counts.bytes(),
        d_block_offsets.bytes(), d_total_count.bytes(), d_bad.bytes(),
        d_acc_events.bytes(), d_acc_weights.bytes(), d_acc_u.bytes(),
        d_acc_base.bytes()});
    g_diag.d.planned_sampler_bytes =
        static_cast<int64_t>(plan.total_sampler_bytes);
    g_diag.d.actual_sampler_bytes = actual_sampler_bytes;
    g_diag.d.peak_sampler_bytes =
        std::max(g_diag.d.peak_sampler_bytes, actual_sampler_bytes);
    g_diag.d.live_sampler_bytes = actual_sampler_bytes;
    g_diag.d.sampler_buffer_count = 14;
    struct LiveSamplerGuard {
        ~LiveSamplerGuard() { g_diag.d.live_sampler_bytes = 0; }
    } live_sampler_guard;
    g_diag.d.last_total_candidates = 0;
    g_diag.d.last_accepted = 0;
    g_diag.d.imax_updates = 0;
    g_diag.d.rejudged_dropped = 0;
    g_diag.d.n_calls += 1;

    auto opts = torch::TensorOptions().dtype(torch::kFloat64);
    struct Chunk {
        torch::Tensor ev;
        torch::Tensor u;
        torch::Tensor w;
        torch::Tensor bw;
    };
    std::vector<Chunk> chunks;
    int64_t total_flat = 0;
    int64_t accepted_total = 0;
    bool truncated = false;
    int64_t source_trials = 0;
    int64_t source_batches = 0;
    bool base_mode_set = false;
    bool base_mode = false;
    std::vector<std::string> first_order;
    std::string first_frame;

    bool have_max = ctx.max_weight.has_value();
    double Imax = have_max ? *ctx.max_weight : 0.0;
    int64_t imax_updates = 0;
    int64_t rejudged_dropped = 0;
    if (have_max && !(Imax > 0.0 && std::isfinite(Imax)))
        throw std::invalid_argument(
            "runRejectionSamplerGPU: max_weight 必须为正有限值");

    const int64_t max_trials_val = ctx.max_trials;
    const int64_t batch = std::max<int64_t>(1, ctx.batch);
    std::mt19937_64 urng(ctx.seed ^ 0xD1B54A32D192ED03ULL);
    std::uniform_real_distribution<double> unif(0.0, 1.0);
    const std::size_t coords = static_cast<std::size_t>(n_final) * 4;

    while (true) {
        int64_t want = batch;
        if (max_trials_val >= 0) {
            const int64_t left = max_trials_val - total_flat;
            if (left <= 0) {
                truncated = true;
                break;
            }
            want = std::min(want, left);
        }
        if (want <= 0) {
            truncated = true;
            break;
        }

        const PhaseSpaceBatch b = ctx.source->next(want);
        b.validate();
        const int64_t batch_no = source_batches + 1;
        const std::string batch_where =
            "runRejectionSamplerGPU: batch #" + std::to_string(batch_no);
        validatePhaseSpaceReferenceFrame(b.frame, expected_frame,
                                         batch_where.c_str());
        if (use_expected_order &&
            b.final_state_order != ctx.expected_final_state_order) {
            throw std::runtime_error(
                batch_where + ": PhaseSpaceBatch final_state_order " +
                formatFinalStateOrder(b.final_state_order) + " != expected " +
                formatFinalStateOrder(ctx.expected_final_state_order));
        }
        if (first_order.empty()) {
            first_order = b.final_state_order;
            first_frame = b.frame.name;
        } else {
            if (b.final_state_order != first_order)
                throw std::runtime_error(
                    batch_where + ": source 各批 final_state_order 不一致 (got " +
                    formatFinalStateOrder(b.final_state_order) + " vs " +
                    formatFinalStateOrder(first_order) + ")");
            if (b.frame.name != first_frame)
                throw std::runtime_error(
                    batch_where + ": source 各批 frame 不一致 ('" + b.frame.name +
                    "' vs '" + first_frame + "')");
        }
        const int64_t got = b.momenta.n_events;
        if (got <= 0)
            throw std::runtime_error(
                batch_where + ": source 返回空批次（请求 " +
                std::to_string(want) + " 个候选）");
        if (got > want)
            throw std::runtime_error(
                batch_where + ": source 返回候选数 " + std::to_string(got) +
                " 超过请求 " + std::to_string(want));
        if (b.momenta.n_final != n_final)
            throw std::runtime_error(
                batch_where + ": source 批次 n_final (" +
                std::to_string(b.momenta.n_final) + ") != plan n_final (" +
                std::to_string(n_final) + ")");
        if (got > batch_cap)
            throw std::runtime_error(
                batch_where + ": source 返回候选数 " + std::to_string(got) +
                " 超过 batch cap " + std::to_string(batch_cap));
        if (got > static_cast<int64_t>(std::numeric_limits<int>::max()))
            throw std::runtime_error(
                batch_where + ": source 批次候选数超过 INT_MAX");

        const bool batch_has_base = !b.base_weights.empty();
        if (batch_has_base) {
            if (!base_mode_set) {
                base_mode_set = true;
                base_mode = true;
            } else if (!base_mode) {
                throw std::runtime_error(
                    batch_where + ": source 在批次间混用平权/带权 base_weights");
            }
        } else {
            if (!base_mode_set) {
                base_mode_set = true;
                base_mode = false;
            } else if (base_mode) {
                throw std::runtime_error(
                    batch_where + ": source 在批次间混用平权/带权 base_weights");
            }
        }
        source_trials += b.trials;
        ++source_batches;
        total_flat += got;

        const int got_i = static_cast<int>(got);
        const std::size_t got_sz = static_cast<std::size_t>(got_i);
        copy_checked(d_momenta.data(), b.momenta.data.data(),
                     got_sz * coords * sizeof(double), Dir::H2D,
                     "momenta H2D");
        if (batch_has_base)
            copy_checked(d_base.data(), b.base_weights.data(),
                         got_sz * sizeof(double), Dir::H2D, "base_weights H2D");

        DeviceMomentaBatchView view;
        view.data = d_momenta.data();
        view.n_events = got_i;
        view.n_final = n_final;
        view.device = 0;
        const DeviceIntensityView Iview =
            ctx.evaluator->intensityForwardOnlyDevice(view, ctx.params);
        if (!Iview.data)
            throw std::runtime_error(
                "runRejectionSamplerGPU: device intensity view is null");
        if (Iview.n_events != got_i)
            throw std::runtime_error(
                "runRejectionSamplerGPU: device intensity n_events (" +
                std::to_string(Iview.n_events) + ") != batch (" +
                std::to_string(got_i) + ")");

        const int64_t n_blocks_used64 = (got + block_size - 1) / block_size;
        if (n_blocks_used64 > n_blocks_plan)
            throw std::runtime_error(
                "runRejectionSamplerGPU: internal error: n_blocks exceeds plan");
        const int n_blocks_used = static_cast<int>(n_blocks_used64);

        CTPWA_LAUNCH(gpuSamplerWEffKernel, n_blocks_used, block_size, 0,
            Iview.data, batch_has_base ? d_base.data() : nullptr, got_i,
            d_w_eff.data());
        memset_checked(d_bad.data(), 0, sizeof(int), "bad_flag reset");
        CTPWA_LAUNCH(gpuSamplerBlockMaxKernel, n_blocks_used, 1, 0,
            d_w_eff.data(), got_i, block_size, d_block_max.data(),
            d_bad.data());
        sync_checked("w_eff/block_max");

        std::vector<double> h_block_max(static_cast<std::size_t>(n_blocks_used));
        int h_bad = 0;
        copy_checked(h_block_max.data(), d_block_max.data(),
                     static_cast<std::size_t>(n_blocks_used) * sizeof(double),
                     Dir::D2H, "block_max D2H");
        copy_checked(&h_bad, d_bad.data(), sizeof(int), Dir::D2H,
                     "bad_flag D2H");
        double bmax = h_block_max.front();
        for (double x : h_block_max)
            if (x > bmax) bmax = x;
        if (h_bad != 0 || !(std::isfinite(bmax) && bmax > 0.0))
            throw std::runtime_error(
                "runRejectionSamplerGPU: 有效权重全为零或非有限（max=" +
                std::to_string(bmax) + ", bad=" + std::to_string(h_bad) +
                "）；检查 params/模型/base_weights");

        if (!have_max || bmax * 1.05 > Imax) {
            const double new_max = std::max(bmax * 1.05, 1e-300);
            if (have_max && new_max > Imax) {
                // Imax 抬高后，已接受事例按保存的 u 精确重判（与 host 同式）。
                const int64_t before = accepted_total;
                for (auto& c : chunks) {
                    auto keep = (c.u * new_max < c.w);
                    c.ev = c.ev.index({ keep });
                    c.u = c.u.index({ keep });
                    c.w = c.w.index({ keep });
                    if (c.bw.defined()) c.bw = c.bw.index({ keep });
                }
                accepted_total = 0;
                for (const auto& c : chunks)
                    accepted_total += c.ev.size(0);
                rejudged_dropped += before - accepted_total;
            }
            Imax = new_max;
            have_max = true;
            ++imax_updates;
        }

        // RNG：u 在 Imax 更新/重判之后按候选顺序生成（与 host 完全相同）。
        std::vector<double> u(static_cast<std::size_t>(got));
        for (auto& x : u) x = unif(urng);
        copy_checked(d_u.data(), u.data(), got_sz * sizeof(double), Dir::H2D,
                     "u H2D");

        CTPWA_LAUNCH(gpuSamplerMaskCountKernel, n_blocks_used, 1, 0,
            d_w_eff.data(), d_u.data(), Imax, got_i, block_size,
            d_mask.data(), d_block_counts.data());
        CTPWA_LAUNCH(gpuSamplerScanKernel, 1, 1, 0,
            d_block_counts.data(), n_blocks_used, d_block_offsets.data(),
            d_total_count.data());
        CTPWA_LAUNCH(gpuSamplerScatterKernel, n_blocks_used, 1, 0,
            d_momenta.data(), static_cast<int>(coords), d_w_eff.data(),
            d_u.data(), batch_has_base ? d_base.data() : nullptr,
            d_mask.data(), d_block_offsets.data(), got_i, block_size,
            d_acc_events.data(), d_acc_weights.data(), d_acc_u.data(),
            d_acc_base.data());
        sync_checked("mask/scan/scatter");

        int m_i = 0;
        copy_checked(&m_i, d_total_count.data(), sizeof(int), Dir::D2H,
                     "total_count D2H");
        if (m_i < 0 || m_i > got_i)
            throw std::runtime_error(
                "runRejectionSamplerGPU: internal error: accepted count " +
                std::to_string(m_i) + " outside [0," +
                std::to_string(got_i) + "]");
        const int64_t m = static_cast<int64_t>(m_i);
        const std::size_t m_sz = static_cast<std::size_t>(m_i);

        torch::Tensor ev_t = torch::empty({ m, n_final, 4 }, opts);
        torch::Tensor w_t = torch::empty({ m }, opts);
        torch::Tensor u_t = torch::empty({ m }, opts);
        torch::Tensor bw_t;
        if (m > 0) {
            copy_checked(ev_t.data_ptr<double>(), d_acc_events.data(),
                         m_sz * coords * sizeof(double), Dir::D2H,
                         "accepted events D2H");
            copy_checked(w_t.data_ptr<double>(), d_acc_weights.data(),
                         m_sz * sizeof(double), Dir::D2H,
                         "accepted weights D2H");
            copy_checked(u_t.data_ptr<double>(), d_acc_u.data(),
                         m_sz * sizeof(double), Dir::D2H, "accepted u D2H");
        }
        if (batch_has_base) {
            bw_t = torch::empty({ m }, opts);
            if (m > 0)
                copy_checked(bw_t.data_ptr<double>(), d_acc_base.data(),
                             m_sz * sizeof(double), Dir::D2H,
                             "accepted base_weights D2H");
        }

        Chunk c;
        c.ev = std::move(ev_t);
        c.u = std::move(u_t);
        c.w = std::move(w_t);
        if (batch_has_base) c.bw = std::move(bw_t);
        chunks.push_back(std::move(c));
        accepted_total += m;

        if (accepted_total >= n) break;
        if (max_trials_val >= 0 && total_flat >= max_trials_val) {
            truncated = true;
            break;
        }
    }

    RejectionSamplerResult out;
    const int64_t nf = chunks.empty() ? 0 : chunks.front().ev.size(1);
    const bool carry_base = base_mode_set && base_mode;
    if (chunks.empty()) {
        out.events = torch::empty({ 0, nf, 4 }, opts);
        out.weights = torch::empty({ 0 }, opts);
    } else {
        std::vector<torch::Tensor> evs, bws;
        evs.reserve(chunks.size());
        bws.reserve(chunks.size());
        for (const auto& c : chunks) {
            evs.push_back(c.ev);
            if (carry_base && c.bw.defined()) bws.push_back(c.bw);
        }
        out.events = torch::cat(evs, 0);
        torch::Tensor bw_all;
        if (carry_base && !bws.empty()) bw_all = torch::cat(bws, 0);
        if (out.events.size(0) > n) {
            out.events = out.events.narrow(0, 0, n);
            if (bw_all.defined()) bw_all = bw_all.narrow(0, 0, n);
        }
        out.weights = torch::empty({ 0 }, opts);
        if (bw_all.defined() && bw_all.numel() > 0) {
            auto bc = bw_all.contiguous();
            const double* p = bc.data_ptr<double>();
            out.base_weights.assign(p, p + bc.numel());
        }
    }
    out.n_flat = total_flat;
    out.truncated = truncated;
    out.max_weight = Imax;
    out.n_source_trials = source_trials;
    out.n_source_batches = source_batches;
    g_diag.d.last_total_candidates = total_flat;
    g_diag.d.last_accepted = accepted_total;
    g_diag.d.imax_updates = imax_updates;
    g_diag.d.rejudged_dropped = rejudged_dropped;
    return out;
}

}  // namespace ctpwa
