// src/io/RejectionSampler.cu — 见 include/io/RejectionSampler.h
//
// 逻辑逐行搬自 analysis::generateMC 的舍选循环（含 Imax 自适应的精确重判、
// weighted/unweighted 两条分支、max_trials 截断），只是把"生成候选"和"算强度"
// 换成了可调用对象。
#include <RejectionSampler.h>

#include <torch/extension.h>

#include <algorithm>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace ctpwa {

RejectionSamplerResult runRejectionSampler(const RejectionSamplerCtx& ctx, int64_t n)
{
    if (n <= 0) throw std::invalid_argument("runRejectionSampler: n 必须为正");
    if (!ctx.generate_flat || !ctx.intensity)
        throw std::invalid_argument("runRejectionSampler: 回调未设置");

    const bool weighted = ctx.weighted;
    auto opts = torch::TensorOptions().dtype(torch::kFloat64);

    std::vector<torch::Tensor> ev_chunks, u_chunks, i_chunks;
    int64_t total_flat = 0;
    int64_t accepted_total = 0;
    bool truncated = false;

    bool have_max = ctx.max_weight.has_value();
    double Imax = have_max ? *ctx.max_weight : 0.0;
    if (have_max && !(Imax > 0.0 && std::isfinite(Imax)))
        throw std::invalid_argument("runRejectionSampler: max_weight 必须为正有限值");

    const int64_t max_trials_val = ctx.max_trials;
    const int64_t batch = std::max<int64_t>(1, ctx.batch);

    std::mt19937_64 urng(ctx.seed ^ 0xD1B54A32D192ED03ULL);
    std::uniform_real_distribution<double> unif(0.0, 1.0);

    int64_t iter = 0;
    while (true) {
        int64_t want = batch;
        if (max_trials_val >= 0) {
            const int64_t left = max_trials_val - total_flat;
            if (left <= 0) { truncated = true; break; }
            want = std::min(want, left);
        }
        if (weighted) want = std::min(want, n - total_flat);
        if (want <= 0) { truncated = true; break; }

        const uint64_t batch_seed =
            ctx.seed + 0x9E3779B97F4A7C15ULL * static_cast<uint64_t>(iter + 1);
        torch::Tensor flat = ctx.generate_flat(want, batch_seed);
        torch::Tensor I = ctx.intensity(flat);
        total_flat += flat.size(0);

        if (weighted) {
            if (!torch::isfinite(I).all().item<bool>())
                throw std::runtime_error(
                    "runRejectionSampler: weighted 模式出现非有限强度（检查 params/模型）");
            ev_chunks.push_back(flat);
            i_chunks.push_back(I);
            if (total_flat >= n) break;
            if (max_trials_val >= 0 && total_flat >= max_trials_val) { truncated = true; break; }
            ++iter;
            continue;
        }

        const double bmax = I.max().item<double>();
        if (!(std::isfinite(bmax) && bmax > 0.0))
            throw std::runtime_error(
                "runRejectionSampler: intensity 全为零或非有限（max=" +
                std::to_string(bmax) + "）；检查 params/模型");
        if (!have_max || bmax * 1.05 > Imax) {
            const double new_max = std::max(bmax * 1.05, 1e-300);
            if (have_max && new_max > Imax) {
                // Imax 抬高后，已接受事例按保存的 u 精确重判：
                // 最终判据统一为 u*Imax_final < I，样本无偏。
                for (std::size_t c = 0; c < ev_chunks.size(); ++c) {
                    auto keep = (u_chunks[c] * new_max < i_chunks[c]);
                    ev_chunks[c] = ev_chunks[c].index({ keep });
                    u_chunks[c] = u_chunks[c].index({ keep });
                    i_chunks[c] = i_chunks[c].index({ keep });
                }
                accepted_total = 0;
                for (const auto& t : ev_chunks) accepted_total += t.size(0);
            }
            Imax = new_max;
            have_max = true;
        }

        std::vector<double> u(static_cast<std::size_t>(want));
        for (auto& x : u) x = unif(urng);
        torch::Tensor u_t = torch::from_blob(u.data(), { want }, opts).clone();
        auto keep = (u_t * Imax < I);
        torch::Tensor ev_keep = flat.index({ keep });
        ev_chunks.push_back(ev_keep);
        u_chunks.push_back(u_t.index({ keep }));
        i_chunks.push_back(I.index({ keep }));
        accepted_total += ev_keep.size(0);

        if (accepted_total >= n) break;
        if (max_trials_val >= 0 && total_flat >= max_trials_val) { truncated = true; break; }
        ++iter;
    }

    RejectionSamplerResult out;
    const int64_t nf = ev_chunks.empty() ? 0 : ev_chunks.front().size(1);
    if (ev_chunks.empty()) {
        out.events = torch::empty({ 0, nf, 4 }, opts);
        out.weights = torch::empty({ 0 }, opts);
    } else if (weighted) {
        out.events = torch::cat(ev_chunks, 0);
        out.weights = torch::cat(i_chunks, 0);
        if (out.events.size(0) > n) {
            out.events = out.events.narrow(0, 0, n);
            out.weights = out.weights.narrow(0, 0, n);
        }
    } else {
        out.events = torch::cat(ev_chunks, 0);
        if (out.events.size(0) > n) out.events = out.events.narrow(0, 0, n);
        out.weights = torch::empty({ 0 }, opts);
    }
    out.n_flat = total_flat;
    out.truncated = truncated;
    out.max_weight = Imax;
    return out;
}

}  // namespace ctpwa
