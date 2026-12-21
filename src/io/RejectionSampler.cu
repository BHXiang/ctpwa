// src/io/RejectionSampler.cu — 见 include/io/RejectionSampler.h
//
// 逻辑逐行搬自 analysis::generateMC 的舍选循环（含 Imax 自适应的精确重判、
// weighted/unweighted 两条分支、max_trials 截断），只是把"生成候选"和"算强度"
// 换成了可调用对象。Phase 3 增加 generate_next 批次来源与统一权重语义：
//     w_eff = base_weight * intensity（base_weights 空 = 1）
// legacy generate_flat 路径（base=1）保持逐位行为不变。
#include <RejectionSampler.h>

#include <torch/extension.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace ctpwa {

namespace {

torch::Tensor momentaToTensor(const MomentaBatch& m)
{
    auto opts = torch::TensorOptions().dtype(torch::kFloat64);
    torch::Tensor t = torch::empty({ m.n_events, m.n_final, 4 }, opts);
    if (m.n_events > 0)
        std::memcpy(t.data_ptr<double>(), m.data.data(),
            m.data.size() * sizeof(double));
    return t;
}

torch::Tensor vectorToTensor(const std::vector<double>& v)
{
    auto opts = torch::TensorOptions().dtype(torch::kFloat64);
    torch::Tensor t =
        torch::empty({ static_cast<int64_t>(v.size()) }, opts);
    if (!v.empty())
        std::memcpy(t.data_ptr<double>(), v.data(), v.size() * sizeof(double));
    return t;
}

torch::Tensor validateIntensityTensor(const torch::Tensor& I, int64_t expected)
{
    TORCH_CHECK(I.defined(), "runRejectionSampler: intensity 返回未定义张量");
    TORCH_CHECK(I.device().is_cpu(), "runRejectionSampler: intensity 必须返回 CPU 张量");
    TORCH_CHECK(I.scalar_type() == torch::kFloat64,
        "runRejectionSampler: intensity 必须返回 float64");
    TORCH_CHECK(I.dim() == 1 && I.numel() == expected,
        "runRejectionSampler: intensity 形状应为 [", expected, "]，实际 ",
        I.sizes());
    return I.contiguous();
}

}  // namespace

RejectionSamplerResult runRejectionSampler(const RejectionSamplerCtx& ctx, int64_t n)
{
    if (n <= 0) throw std::invalid_argument("runRejectionSampler: n 必须为正");
    const bool use_next = static_cast<bool>(ctx.generate_next);
    if (!ctx.intensity)
        throw std::invalid_argument("runRejectionSampler: 回调未设置");
    if (!use_next && !ctx.generate_flat)
        throw std::invalid_argument("runRejectionSampler: 回调未设置");

    // Phase 3：expected 元数据只用于 generate_next 批次；提前校验期望参考系/顺序，
    // 避免坏期望在消耗 source RNG 之后才报错。
    if (ctx.expected_frame.has_value()) {
        validatePhaseSpaceReferenceFrame(
            ReferenceFrame{ *ctx.expected_frame }, *ctx.expected_frame,
            "runRejectionSampler: expected metadata");
    }
    if (ctx.expected_final_state_order.has_value()) {
        const auto& eo = *ctx.expected_final_state_order;
        if (eo.empty())
            throw std::runtime_error(
                "runRejectionSampler: expected_final_state_order must be "
                "explicit/non-empty");
        for (std::size_t i = 0; i < eo.size(); ++i) {
            if (eo[i].empty())
                throw std::runtime_error(
                    "runRejectionSampler: expected_final_state_order contains "
                    "an empty name");
            for (std::size_t j = 0; j < i; ++j)
                if (eo[j] == eo[i])
                    throw std::runtime_error(
                        "runRejectionSampler: expected_final_state_order "
                        "contains duplicate name '" + eo[i] + "'");
        }
    }

    const bool weighted = ctx.weighted;
    auto opts = torch::TensorOptions().dtype(torch::kFloat64);

    struct Chunk {
        torch::Tensor ev;
        torch::Tensor u;
        torch::Tensor w;   // w_eff = base_weight * intensity（或 legacy 的 I）
        torch::Tensor bw;  // base_weights（空/未定义若为平权来源）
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

        torch::Tensor ev;
        torch::Tensor bw_t;
        int64_t got = 0;

        if (use_next) {
            const PhaseSpaceBatch b = ctx.generate_next(want);
            b.validate();
            const int64_t batch_no = source_batches + 1;
            const std::string batch_where =
                "runRejectionSampler: batch #" + std::to_string(batch_no);
            // 参考系：当前实现只支持 mother_rest（expected_frame 未设置时也拒绝
            // 非 mother_rest 批次；设置时必须与期望一致）。
            validatePhaseSpaceReferenceFrame(b.frame,
                ctx.expected_frame.value_or(std::string(kMotherRestFrameName)),
                batch_where.c_str());
            // 每批期望末态顺序（ToyMC 总会设置；未设置时仍做批次间一致性检查）。
            if (ctx.expected_final_state_order.has_value() &&
                b.final_state_order != *ctx.expected_final_state_order) {
                throw std::runtime_error(
                    batch_where + ": PhaseSpaceBatch final_state_order " +
                    formatFinalStateOrder(b.final_state_order) +
                    " != expected " +
                    formatFinalStateOrder(*ctx.expected_final_state_order));
            }
            if (first_order.empty()) {
                first_order = b.final_state_order;
                first_frame = b.frame.name;
            } else {
                if (b.final_state_order != first_order)
                    throw std::runtime_error(
                        batch_where +
                        ": source 各批 final_state_order 不一致 (got " +
                        formatFinalStateOrder(b.final_state_order) + " vs " +
                        formatFinalStateOrder(first_order) + ")");
                if (b.frame.name != first_frame)
                    throw std::runtime_error(
                        batch_where + ": source 各批 frame 不一致 ('" +
                        b.frame.name + "' vs '" + first_frame + "')");
            }
            got = b.momenta.n_events;
            if (got <= 0)
                throw std::runtime_error(
                    batch_where + ": source 返回空批次（请求 " +
                    std::to_string(want) + " 个候选）");
            if (got > want)
                throw std::runtime_error(
                    batch_where + ": source 返回候选数 " +
                    std::to_string(got) + " 超过请求 " +
                    std::to_string(want));
            ev = momentaToTensor(b.momenta);
            if (!b.base_weights.empty()) {
                if (!base_mode_set) {
                    base_mode_set = true;
                    base_mode = true;
                } else if (!base_mode) {
                    throw std::runtime_error(
                        batch_where + ": source 在批次间混用平权/带权 "
                        "base_weights");
                }
                bw_t = vectorToTensor(b.base_weights);
            } else {
                if (!base_mode_set) {
                    base_mode_set = true;
                    base_mode = false;
                } else if (base_mode) {
                    throw std::runtime_error(
                        batch_where + ": source 在批次间混用平权/带权 "
                        "base_weights");
                }
            }
            source_trials += b.trials;
            ++source_batches;
        } else {
            const uint64_t batch_seed =
                ctx.seed + 0x9E3779B97F4A7C15ULL * static_cast<uint64_t>(iter + 1);
            ev = ctx.generate_flat(want, batch_seed);
            TORCH_CHECK(ev.defined() && ev.dim() == 3 && ev.size(2) == 4,
                "runRejectionSampler: generate_flat 必须返回 [n, n_final, 4]");
            got = ev.size(0);
            if (got != want)
                throw std::runtime_error(
                    "runRejectionSampler: generate_flat 返回 " +
                    std::to_string(got) + " 个候选，请求 " +
                    std::to_string(want));
        }
        total_flat += got;

        torch::Tensor I = validateIntensityTensor(ctx.intensity(ev), got);
        torch::Tensor w_eff = I;
        if (base_mode_set && base_mode) {
            TORCH_CHECK(bw_t.defined() && bw_t.numel() == got,
                "runRejectionSampler: base_weights 与候选事件数不一致");
            w_eff = bw_t * I;
        }

        if (weighted) {
            if (!torch::isfinite(w_eff).all().item<bool>())
                throw std::runtime_error(
                    "runRejectionSampler: weighted 模式出现非有限强度/有效权重"
                    "（检查 params/模型/base_weights）");
            Chunk c;
            c.ev = ev;
            c.w = w_eff;
            if (base_mode_set && base_mode) c.bw = bw_t;
            chunks.push_back(std::move(c));
            if (total_flat >= n) break;
            if (max_trials_val >= 0 && total_flat >= max_trials_val) {
                truncated = true;
                break;
            }
            ++iter;
            continue;
        }

        // 与 GPU 路径一致：unweighted 也拒绝任何非有限有效权重（含混合
        // finite/-Inf 的批）；否则 host 的 clamp/比较行为和 GPU bad_flag 不一致。
        if (!torch::isfinite(w_eff).all().item<bool>())
            throw std::runtime_error(
                "runRejectionSampler: unweighted 模式出现非有限强度/有效权重"
                "（检查 params/模型/base_weights）");
        const double bmax = w_eff.max().item<double>();
        if (!(std::isfinite(bmax) && bmax > 0.0))
            throw std::runtime_error(
                "runRejectionSampler: 有效权重全为零或非有限（max=" +
                std::to_string(bmax) + "）；检查 params/模型/base_weights");
        if (!have_max || bmax * 1.05 > Imax) {
            const double new_max = std::max(bmax * 1.05, 1e-300);
            if (have_max && new_max > Imax) {
                // Imax 抬高后，已接受事例按保存的 u 精确重判：
                // 最终判据统一为 u*Imax_final < w_eff，样本无偏。
                for (auto& c : chunks) {
                    auto keep = (c.u * new_max < c.w);
                    c.ev = c.ev.index({ keep });
                    c.u = c.u.index({ keep });
                    c.w = c.w.index({ keep });
                    if (c.bw.defined()) c.bw = c.bw.index({ keep });
                }
                accepted_total = 0;
                for (const auto& c : chunks) accepted_total += c.ev.size(0);
            }
            Imax = new_max;
            have_max = true;
        }

        std::vector<double> u(static_cast<std::size_t>(got));
        for (auto& x : u) x = unif(urng);
        torch::Tensor u_t = vectorToTensor(u);
        auto keep = (u_t * Imax < w_eff);
        Chunk c;
        c.ev = ev.index({ keep });
        c.u = u_t.index({ keep });
        c.w = w_eff.index({ keep });
        if (base_mode_set && base_mode) c.bw = bw_t.index({ keep });
        chunks.push_back(std::move(c));
        accepted_total += chunks.back().ev.size(0);

        if (accepted_total >= n) break;
        if (max_trials_val >= 0 && total_flat >= max_trials_val) {
            truncated = true;
            break;
        }
        ++iter;
    }

    RejectionSamplerResult out;
    const int64_t nf = chunks.empty() ? 0 : chunks.front().ev.size(1);
    const bool carry_base = base_mode_set && base_mode;
    if (chunks.empty()) {
        out.events = torch::empty({ 0, nf, 4 }, opts);
        out.weights = torch::empty({ 0 }, opts);
    } else if (weighted) {
        std::vector<torch::Tensor> evs, ws, bws;
        evs.reserve(chunks.size());
        ws.reserve(chunks.size());
        bws.reserve(chunks.size());
        for (const auto& c : chunks) {
            evs.push_back(c.ev);
            ws.push_back(c.w);
            if (carry_base && c.bw.defined()) bws.push_back(c.bw);
        }
        out.events = torch::cat(evs, 0);
        out.weights = torch::cat(ws, 0);
        torch::Tensor bw_all;
        if (carry_base && !bws.empty()) bw_all = torch::cat(bws, 0);
        if (out.events.size(0) > n) {
            out.events = out.events.narrow(0, 0, n);
            out.weights = out.weights.narrow(0, 0, n);
            if (bw_all.defined()) bw_all = bw_all.narrow(0, 0, n);
        }
        if (bw_all.defined() && bw_all.numel() > 0) {
            auto bc = bw_all.contiguous();
            const double* p = bc.data_ptr<double>();
            out.base_weights.assign(p, p + bc.numel());
        }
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
    return out;
}

}  // namespace ctpwa
