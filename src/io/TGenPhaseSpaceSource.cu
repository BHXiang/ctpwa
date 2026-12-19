// src/io/TGenPhaseSpaceSource.cu — 见 include/io/TGenPhaseSpaceSource.h
//
// ROOT TGenPhaseSpace 适配器（Phase 3 / P3.3）：
//   * 母粒子静止系；末态顺序 = Data.order；weightMax = GetWtMax()；
//   * Generate() 返回的 proposal/phase-space 权重原样保留到 base_weights（不丢弃）；
//   * 批次内把 gRandom 临时切到 source 自有的 TRandom3（RNG 状态跨批次持续推进），
//     结束/异常时用 RAII 恢复调用方 gRandom 指针，并校验调用方 GetSeed() 未变；
//   * TGenPhaseSpace 固定数组上限 18 个末态；超过 18 显式抛错。
#include <TGenPhaseSpaceSource.h>

#include <Config.cuh>
#include <Info.cuh>
#include <PhaseSpace.cuh>

#include <TLorentzVector.h>
#include <TRandom.h>
#include <TRandom3.h>
#include <TGenPhaseSpace.h>

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace ctpwa {

namespace {

// ROOT TRandom3::SetSeed(0) 是非确定的（内部改用时间/UUID 派生）；把用户 seed=0
// 映射到固定非零种子，保证 TGenPhaseSpaceSource(seed=0) 同 seed 可复现。
uint64_t effectiveTRandomSeed(uint64_t seed)
{
    return seed == 0 ? 0x9E3779B97F4A7C15ULL : seed;
}

struct GRandomSwapGuard {
    TRandom* caller = nullptr;
    TRandom* owned = nullptr;
    bool restored = false;

    GRandomSwapGuard(TRandom* caller_, TRandom* owned_)
        : caller(caller_), owned(owned_)
    {
        gRandom = owned;
    }
    ~GRandomSwapGuard() { restore(); }
    GRandomSwapGuard(const GRandomSwapGuard&) = delete;
    GRandomSwapGuard& operator=(const GRandomSwapGuard&) = delete;

    void restore()
    {
        if (restored) return;
        gRandom = caller;
        restored = true;
    }
    bool callerPreserved(UInt_t caller_seed_before) const
    {
        if (gRandom != caller) return false;
        if (caller == nullptr) return true;
        return caller->GetSeed() == caller_seed_before;
    }
};

}  // namespace

struct TGenPhaseSpaceSource::Impl {
    // PhaseSpaceGenerator 仅用于配置解析/母粒子推断/阈值校验/末态与质量视图，
    // 实际抽样走 ROOT TGenPhaseSpace。
    std::unique_ptr<PhaseSpaceGenerator> ps;
    std::unique_ptr<TGenPhaseSpace> gen;
    std::unique_ptr<TRandom3> rng;
    std::vector<double> masses;
    std::string mother;
    double mother_mass = 0.0;
    int n_final = 0;
    double wtmax = 0.0;
    uint64_t base_seed = 0;
    uint64_t batch_counter = 0;
    bool last_swapped = false;
    bool last_restored = false;
    uint64_t restore_count = 0;

    void build(const std::string& mother_override, uint64_t seed)
    {
        final_check();
        mother = ps->mother();
        mother_mass = ps->motherMass();
        masses = ps->masses();
        n_final = ps->nFinal();
        if (n_final < 2)
            throw std::runtime_error(
                "TGenPhaseSpaceSource: at least 2 final-state particles are "
                "required (got " + std::to_string(n_final) + ")");
        if (n_final > kMaxFinalStates)
            throw std::runtime_error(
                "TGenPhaseSpaceSource: TGenPhaseSpace supports at most " +
                std::to_string(kMaxFinalStates) +
                " final-state particles (got " + std::to_string(n_final) + ")");

        gen = std::make_unique<TGenPhaseSpace>();
        TLorentzVector p4(0.0, 0.0, 0.0, mother_mass);
        if (!gen->SetDecay(p4, n_final, masses.data()))
            throw std::runtime_error(
                "TGenPhaseSpaceSource: TGenPhaseSpace::SetDecay failed "
                "(mother mass " + std::to_string(mother_mass) +
                " GeV may be below the final-state threshold)");
        if (gen->GetNt() != n_final)
            throw std::runtime_error(
                "TGenPhaseSpaceSource: TGenPhaseSpace::SetDecay produced an "
                "unexpected multiplicity");
        wtmax = gen->GetWtMax();
        if (!(wtmax > 0.0) || !std::isfinite(wtmax))
            throw std::runtime_error(
                "TGenPhaseSpaceSource: invalid TGenPhaseSpace::GetWtMax()");

        rng = std::make_unique<TRandom3>();
        setSeed(seed);
        (void)mother_override;
    }

    // 若基类构造后还需要配置解析，在此统一检查 ps 非空。
    void final_check() const
    {
        if (!ps)
            throw std::runtime_error(
                "TGenPhaseSpaceSource: PhaseSpaceGenerator was not initialized");
    }

    void setSeed(uint64_t seed)
    {
        base_seed = seed;
        batch_counter = 0;
        if (rng) rng->SetSeed(effectiveTRandomSeed(seed));
    }
};

TGenPhaseSpaceSource::TGenPhaseSpaceSource(const DecayInfo& info,
    std::string mother, uint64_t seed)
{
    if (!info.isValid()) {
        std::string msg = "TGenPhaseSpaceSource: invalid DecayInfo config";
        for (const auto& e : info.errors()) msg += "\n  - " + e;
        throw std::runtime_error(msg);
    }
    impl_ = std::make_unique<Impl>();
    impl_->ps = std::make_unique<PhaseSpaceGenerator>(info.configParser(),
        mother);
    impl_->build(mother, seed);
}

TGenPhaseSpaceSource::TGenPhaseSpaceSource(const std::string& config_file,
    std::string mother, uint64_t seed)
{
    impl_ = std::make_unique<Impl>();
    impl_->ps = std::make_unique<PhaseSpaceGenerator>(config_file, mother);
    impl_->build(mother, seed);
}

TGenPhaseSpaceSource::TGenPhaseSpaceSource(const ConfigParser& parser,
    std::string mother, uint64_t seed)
{
    impl_ = std::make_unique<Impl>();
    impl_->ps = std::make_unique<PhaseSpaceGenerator>(parser, mother);
    impl_->build(mother, seed);
}

TGenPhaseSpaceSource::~TGenPhaseSpaceSource() = default;

TGenPhaseSpaceSource::TGenPhaseSpaceSource(TGenPhaseSpaceSource&&) noexcept =
    default;
TGenPhaseSpaceSource& TGenPhaseSpaceSource::operator=(
    TGenPhaseSpaceSource&&) noexcept = default;

std::string TGenPhaseSpaceSource::name() const
{
    return "tgenphasespace";
}

FinalStateOrder TGenPhaseSpaceSource::finalStateOrder() const
{
    return impl_->ps->finalStates();
}

ReferenceFrame TGenPhaseSpaceSource::frame() const
{
    return ReferenceFrame{ "mother_rest" };
}

int64_t TGenPhaseSpaceSource::nFinal() const
{
    return static_cast<int64_t>(impl_->n_final);
}

double TGenPhaseSpaceSource::weightMax() const
{
    return impl_->wtmax;
}

const std::string& TGenPhaseSpaceSource::mother() const
{
    return impl_->mother;
}

double TGenPhaseSpaceSource::motherMass() const
{
    return impl_->mother_mass;
}

bool TGenPhaseSpaceSource::lastGRandomSwapped() const
{
    return impl_->last_swapped;
}

bool TGenPhaseSpaceSource::lastGRandomRestored() const
{
    return impl_->last_restored;
}

uint64_t TGenPhaseSpaceSource::gRandomRestoreCount() const
{
    return impl_->restore_count;
}

void TGenPhaseSpaceSource::setSeed(uint64_t seed)
{
    impl_->setSeed(seed);
}

PhaseSpaceBatch TGenPhaseSpaceSource::next(int64_t n)
{
    if (n < 0)
        throw std::invalid_argument(
            "TGenPhaseSpaceSource::next: n must be >= 0 (got " +
            std::to_string(n) + ")");

    PhaseSpaceBatch batch;
    batch.final_state_order = finalStateOrder();
    batch.frame = frame();
    batch.momenta.n_events = static_cast<int>(n);
    batch.momenta.n_final = impl_->n_final;

    if (n == 0) {
        impl_->last_swapped = false;
        impl_->last_restored = true;
        batch.trials = 0;
        return batch;
    }

    const uint64_t caller_seed_before = gRandom ? gRandom->GetSeed() : 0U;
    TRandom* const caller = gRandom;
    bool swapped_ok = false;
    bool restored_ok = false;

    GRandomSwapGuard guard(caller, impl_->rng.get());
    try {
        swapped_ok = (gRandom == impl_->rng.get());

        // TGenPhaseSpace::SetDecay 不使用 gRandom；放在 guard 内以覆盖任何内部
        // ROOT 随机调用（异常时 guard 仍恢复调用方状态）。
        TLorentzVector p4(0.0, 0.0, 0.0, impl_->mother_mass);
        if (!impl_->gen->SetDecay(p4, impl_->n_final, impl_->masses.data()))
            throw std::runtime_error(
                "TGenPhaseSpaceSource: TGenPhaseSpace::SetDecay failed for "
                "batch generation");

        const int nf = impl_->n_final;
        batch.momenta.data.resize(
            static_cast<std::size_t>(n) * static_cast<std::size_t>(nf) * 4);
        batch.base_weights.resize(static_cast<std::size_t>(n));

        for (int64_t i = 0; i < n; ++i) {
            const double w = impl_->gen->Generate();
            batch.base_weights[static_cast<std::size_t>(i)] = w;
            double* dst = batch.momenta.data.data() +
                static_cast<std::size_t>(i) * static_cast<std::size_t>(nf) * 4;
            for (int a = 0; a < nf; ++a) {
                const TLorentzVector* p = impl_->gen->GetDecay(a);
                if (p == nullptr)
                    throw std::runtime_error(
                        "TGenPhaseSpaceSource: TGenPhaseSpace::GetDecay "
                        "returned null");
                dst[4 * a + 0] = p->E();
                dst[4 * a + 1] = p->Px();
                dst[4 * a + 2] = p->Py();
                dst[4 * a + 3] = p->Pz();
            }
        }
        swapped_ok = swapped_ok && (gRandom == impl_->rng.get());
        batch.trials = n;
        guard.restore();
        restored_ok = guard.callerPreserved(caller_seed_before);
        ++impl_->batch_counter;
        batch.validate();
    } catch (...) {
        guard.restore();
        impl_->last_swapped = swapped_ok;
        impl_->last_restored = guard.callerPreserved(caller_seed_before);
        ++impl_->restore_count;
        throw;
    }

    impl_->last_swapped = swapped_ok;
    impl_->last_restored = restored_ok;
    ++impl_->restore_count;
    return batch;
}

}  // namespace ctpwa
