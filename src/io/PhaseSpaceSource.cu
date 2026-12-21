// src/io/PhaseSpaceSource.cu — 见 include/io/PhaseSpaceSource.h
//
// Phase 3 / P3.1：PhaseSpaceBatch 自检 + 内建 GENBOD 批次来源
// （GenbodPhaseSpaceSource）。不读 data/phsp/bkg；只使用 ConfigParser 的
// Particles/Data.order/DecayChains（经 PhaseSpaceGenerator 校验/推断）。
#include <PhaseSpaceSource.h>

#include <Config.cuh>
#include <Info.cuh>
#include <PhaseSpace.cuh>

#include <cmath>
#include <cstring>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace ctpwa {

namespace {

MomentaBatch momentaFromTensor(const torch::Tensor& events)
{
    TORCH_CHECK(events.defined(), "GenbodPhaseSpaceSource: events undefined");
    torch::Tensor t = events.detach().to(torch::kCPU).contiguous();
    TORCH_CHECK(t.scalar_type() == torch::kFloat64,
        "GenbodPhaseSpaceSource: moments must be float64");
    TORCH_CHECK(t.dim() == 3 && t.size(2) == 4,
        "GenbodPhaseSpaceSource: moments must be [n, n_final, 4]");

    MomentaBatch out;
    out.n_events = static_cast<int>(t.size(0));
    out.n_final = static_cast<int>(t.size(1));
    const int64_t numel = t.numel();
    out.data.resize(static_cast<std::size_t>(numel));
    if (numel > 0)
        std::memcpy(out.data.data(), t.data_ptr<double>(),
            static_cast<std::size_t>(numel) * sizeof(double));
    return out;
}

std::vector<double> vectorFromTensor(const torch::Tensor& t)
{
    TORCH_CHECK(t.defined(), "GenbodPhaseSpaceSource: weights undefined");
    torch::Tensor tc = t.detach().to(torch::kCPU).contiguous();
    TORCH_CHECK(tc.scalar_type() == torch::kFloat64 && tc.dim() == 1,
        "GenbodPhaseSpaceSource: weights must be float64 1-D");
    const double* p = tc.data_ptr<double>();
    return std::vector<double>(p, p + tc.numel());
}

}  // namespace

// ============================================================
// GenbodPhaseSpaceSource
// ============================================================

struct GenbodPhaseSpaceSource::Impl {
    std::unique_ptr<PhaseSpaceGenerator> gen;
    bool weighted_proposal = false;
    std::mt19937_64 rng;
    int64_t last_trials = 0;
};

GenbodPhaseSpaceSource::GenbodPhaseSpaceSource(const DecayInfo& info,
    std::string mother, uint64_t seed, bool weighted_proposal)
{
    if (!info.isValid()) {
        std::string msg =
            "GenbodPhaseSpaceSource: invalid DecayInfo config";
        for (const auto& e : info.errors()) msg += "\n  - " + e;
        throw std::runtime_error(msg);
    }
    impl_ = std::make_unique<Impl>();
    impl_->weighted_proposal = weighted_proposal;
    impl_->rng.seed(seed);
    impl_->gen = std::make_unique<PhaseSpaceGenerator>(
        info.configParser(), mother);
}

GenbodPhaseSpaceSource::GenbodPhaseSpaceSource(const std::string& config_file,
    std::string mother, uint64_t seed, bool weighted_proposal)
{
    impl_ = std::make_unique<Impl>();
    impl_->weighted_proposal = weighted_proposal;
    impl_->rng.seed(seed);
    impl_->gen = std::make_unique<PhaseSpaceGenerator>(config_file, mother);
}

GenbodPhaseSpaceSource::GenbodPhaseSpaceSource(const ConfigParser& parser,
    std::string mother, uint64_t seed, bool weighted_proposal)
{
    impl_ = std::make_unique<Impl>();
    impl_->weighted_proposal = weighted_proposal;
    impl_->rng.seed(seed);
    impl_->gen = std::make_unique<PhaseSpaceGenerator>(parser, mother);
}

GenbodPhaseSpaceSource::~GenbodPhaseSpaceSource() = default;

GenbodPhaseSpaceSource::GenbodPhaseSpaceSource(GenbodPhaseSpaceSource&&) noexcept =
    default;
GenbodPhaseSpaceSource& GenbodPhaseSpaceSource::operator=(
    GenbodPhaseSpaceSource&&) noexcept = default;

std::string GenbodPhaseSpaceSource::name() const
{
    return impl_->weighted_proposal ? "genbod-weighted" : "genbod";
}

FinalStateOrder GenbodPhaseSpaceSource::finalStateOrder() const
{
    return impl_->gen->finalStates();
}

ReferenceFrame GenbodPhaseSpaceSource::frame() const
{
    return ReferenceFrame{ "mother_rest" };
}

int64_t GenbodPhaseSpaceSource::nFinal() const
{
    return static_cast<int64_t>(impl_->gen->nFinal());
}

double GenbodPhaseSpaceSource::weightMax() const
{
    return impl_->gen->weightMax();
}

bool GenbodPhaseSpaceSource::weightedProposal() const
{
    return impl_->weighted_proposal;
}

const std::string& GenbodPhaseSpaceSource::mother() const
{
    return impl_->gen->mother();
}

double GenbodPhaseSpaceSource::motherMass() const
{
    return impl_->gen->motherMass();
}

int64_t GenbodPhaseSpaceSource::lastTrials() const
{
    return impl_->last_trials;
}

void GenbodPhaseSpaceSource::setSeed(uint64_t seed)
{
    impl_->rng.seed(seed);
    impl_->last_trials = 0;
}

PhaseSpaceBatch GenbodPhaseSpaceSource::next(int64_t n)
{
    if (n < 0)
        throw std::invalid_argument(
            "GenbodPhaseSpaceSource::next: n must be >= 0 (got " +
            std::to_string(n) + ")");

    PhaseSpaceBatch batch;
    batch.final_state_order = impl_->gen->finalStates();
    batch.frame = frame();

    if (n == 0) {
        batch.momenta.n_events = 0;
        batch.momenta.n_final = impl_->gen->nFinal();
        impl_->last_trials = 0;
        batch.trials = 0;
        return batch;
    }

    if (impl_->weighted_proposal) {
        auto res = impl_->gen->generateWeightedWithRng(n, impl_->rng);
        impl_->last_trials = impl_->gen->lastTrials();
        batch.momenta = momentaFromTensor(res.first);
        batch.base_weights = vectorFromTensor(res.second);
    } else {
        // 可行性保护（仅新增的 PhaseSpaceSource API）：GENBOD 平坦拒绝的接受率 =
        // E[weight]；高末态数/近阈值时该值可低至 1e-19 量级，直接 generateFlat 会
        // 实际挂死。先在 RNG 副本上抽 64 个加权样本估计 E[weight]；若预计试抽数
        // 超过 1e10 次，显式报错并提示改用 weighted_proposal 或 TGenPhaseSpace。
        // 不推进 source 主 RNG 状态（probe_rng 是 impl_->rng 的副本）。
        std::mt19937_64 probe_rng = impl_->rng;
        auto probe = impl_->gen->generateWeightedWithRng(64, probe_rng);
        const double mean_w = probe.second.mean().item<double>();
        const double expected_trials =
            (mean_w > 0.0) ? static_cast<double>(n) / mean_w
                           : std::numeric_limits<double>::infinity();
        if (!(expected_trials <= 1e10)) {
            throw std::runtime_error(
                "GenbodPhaseSpaceSource: GENBOD flat rejection is infeasible "
                "for this multiplicity/kinematics (estimated E[weight]=" +
                std::to_string(mean_w) + ", expected trials for n=" +
                std::to_string(n) + " ~ " +
                std::to_string(expected_trials) +
                "); use weighted_proposal=True or TGenPhaseSpaceSource");
        }
        torch::Tensor ev = impl_->gen->generateFlatWithRng(n, impl_->rng);
        impl_->last_trials = impl_->gen->lastTrials();
        batch.momenta = momentaFromTensor(ev);
    }
    batch.trials = impl_->last_trials;
    batch.validate();
    return batch;
}

}  // namespace ctpwa
