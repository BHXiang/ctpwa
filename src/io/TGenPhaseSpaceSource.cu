// src/io/TGenPhaseSpaceSource.cu — 见 include/io/TGenPhaseSpaceSource.h
//
// rootio TGenPhaseSpace 适配器（Phase 3 / P3.3）：
//   * 母粒子静止系；末态顺序 = Data.order；weightMax = rootio 缓存/校验的 weight_max()；
//   * 采样返回的 proposal/phase-space 权重原样保留到 base_weights（不丢弃）；
//   * gRandom 临时切换/恢复、跨批 RNG 推进、seed=0 映射与诊断字段由 rootio
//     TGenPhaseSpace 句柄（rootio_tgen）实现；本类只做配置解析/元数据封装与错误转译；
//   * 最多 18 个末态；超过 18 显式抛错。
#include <TGenPhaseSpaceSource.h>

#include <Config.cuh>
#include <Info.cuh>
#include <PhaseSpace.cuh>

#include <rootio/RootIO.h>

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace ctpwa {

namespace {

// 与旧实现/rootio 设计 §5.6 一致的 seed=0 映射：TRandom3::SetSeed(0) 非确定，
// 把用户 seed=0 映射到固定非零种子（映射幂等：非零值不变；rootio 侧再做一次
// 相同映射也不改变结果），保证 TGenPhaseSpaceSource(seed=0) 同 seed 可复现。
uint64_t effectiveSeed(uint64_t seed)
{
    return seed == 0 ? 0x9E3779B97F4A7C15ULL : seed;
}

std::string withSourcePrefix(const std::string& msg)
{
    static const std::string kPrefix = "TGenPhaseSpaceSource: ";
    if (msg.rfind(kPrefix, 0) == 0)
        return msg;
    return kPrefix + msg;
}

}  // namespace

struct TGenPhaseSpaceSource::Impl {
    // PhaseSpaceGenerator 仅用于配置解析/母粒子推断/阈值校验/末态与质量视图，
    // 实际抽样走 rootio TGenPhaseSpace 句柄。
    std::unique_ptr<PhaseSpaceGenerator> ps;
    std::unique_ptr<ctpwa::rootio::TGenPhaseSpace> gen;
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
        ctpwa::rootio::RootIOOperationScope rootio_scope;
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

        gen = std::make_unique<ctpwa::rootio::TGenPhaseSpace>();
        try {
            // rootio 在 create 内完成 SetDecay、GetWtMax 校验与 RNG 初始化，
            // 错误文本保留 SetDecay/threshold/GetWtMax 等关键信息。
            gen->create(mother_mass, masses, effectiveSeed(seed));
        } catch (const std::exception& e) {
            throw std::runtime_error(withSourcePrefix(e.what()));
        }
        try {
            wtmax = gen->weight_max();
        } catch (const std::exception& e) {
            throw std::runtime_error(withSourcePrefix(e.what()));
        }
        if (!(wtmax > 0.0) || !std::isfinite(wtmax))
            throw std::runtime_error(
                "TGenPhaseSpaceSource: invalid rootio TGenPhaseSpace "
                "weight_max() (GetWtMax)");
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
        ctpwa::rootio::RootIOOperationScope rootio_scope;
        base_seed = seed;
        batch_counter = 0;
        if (!gen)
            return;
        try {
            gen->set_seed(effectiveSeed(seed));
        } catch (const std::exception& e) {
            throw std::runtime_error(withSourcePrefix(e.what()));
        }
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
    ctpwa::rootio::RootIOOperationScope rootio_scope;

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
        // 空批次：不调用 rootio generate（不 swap gRandom、不递增 restore_count）。
        impl_->last_swapped = false;
        impl_->last_restored = true;
        batch.trials = 0;
        return batch;
    }

    const int nf = impl_->n_final;
    batch.momenta.data.resize(
        static_cast<std::size_t>(n) * static_cast<std::size_t>(nf) * 4);
    batch.base_weights.resize(static_cast<std::size_t>(n));

    int64_t trials = 0;
    try {
        impl_->gen->generate(n, batch.momenta.data.data(),
            batch.base_weights.data(), &trials);
    } catch (...) {
        // 错误路径：按 rootio 设计 §5.6，rootio 在失败返回前已更新句柄 diagnostics；
        // 先同步回本对象诊断字段再抛出原始错误（diagnostics 查询自身失败时保留
        // 原始错误与已有缓存字段）。
        try {
            const ctpwa::rootio::TGenDiagnostics diag =
                impl_->gen->diagnostics();
            impl_->last_swapped = diag.last_swapped;
            impl_->last_restored = diag.last_restored;
            impl_->restore_count = diag.restore_count;
        } catch (...) {
        }
        throw;
    }

    // 成功路径：同步 rootio diagnostics（helper 模式经 RPC 回传 helper 进程内计数）。
    {
        const ctpwa::rootio::TGenDiagnostics diag =
            impl_->gen->diagnostics();
        impl_->last_swapped = diag.last_swapped;
        impl_->last_restored = diag.last_restored;
        impl_->restore_count = diag.restore_count;
    }

    if (trials != n) {
        throw std::runtime_error(
            "TGenPhaseSpaceSource: rootio TGenPhaseSpace returned trials=" +
            std::to_string(trials) + " for n=" + std::to_string(n));
    }
    batch.trials = n;
    ++impl_->batch_counter;
    batch.validate();
    return batch;
}

}  // namespace ctpwa
