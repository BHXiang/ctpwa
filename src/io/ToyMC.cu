// src/io/ToyMC.cu — 见 include/io/ToyMC.h
//
// Phase 3 / G3 独立 ToyMC 编排 + analysis.generateMC 兼容包装：
//   * 独立 ToyMC 持有自己的 AmpEvaluator（独占 runtime），不构造 analysis、不读
//     data/phsp/bkg、不建 Gram；参数显式对应所持 ParameterPlan（2*nVector+nTheta）；
//   * 统一编排（runToyMCGenerate）：PhaseSpaceSource（RNG 自有/状态推进）→
//     RejectionSampler（w_eff = base_weight * intensity）→ 统计/输出；
//   * 兼容 ctpwa::generateMC(ToyMCContext)：同一编排 + GenbodPhaseSpaceSource +
//     analysis 的 intensity 回调，保留旧签名/stats 键/事件语义；
//   * ToyMC.write / ctpwa::writeMC 委托 EventWriter（只依赖最终态信息）。
#include <ToyMC.h>

#include <BackendHelpers.h>
#include <Config.cuh>
#include <ExecutionPlan.h>
#include <GPUBatchSampler.h>
#include <Info.cuh>
#include <ParameterPlan.cuh>
#include <PhaseSpace.cuh>
#include <PhaseSpaceSource.h>
#include <RejectionSampler.h>
#include <TGenPhaseSpaceSource.h>
#include <runtime/Runtime.h>

#include <torch/extension.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstring>
#include <cstdlib>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace ctpwa {

namespace {

// ---------------------------------------------------------------------------
// 小工具：向量/张量/批次转换
// ---------------------------------------------------------------------------
torch::Tensor vectorToCpuTensor(const std::vector<double>& v)
{
    auto opts = torch::TensorOptions().dtype(torch::kFloat64).device(torch::kCPU);
    torch::Tensor t = torch::empty({ static_cast<int64_t>(v.size()) }, opts);
    if (!v.empty())
        std::memcpy(t.data_ptr<double>(), v.data(), v.size() * sizeof(double));
    return t;
}

MomentaBatch momentaFromTensor(const torch::Tensor& events,
    int64_t expected_nfinal, const char* who)
{
    TORCH_CHECK(events.defined(), who, ": events is undefined");
    TORCH_CHECK(events.device().is_cpu(), who, ": momenta must be on CPU");
    TORCH_CHECK(events.scalar_type() == torch::kFloat64,
        who, ": momenta must be float64");
    TORCH_CHECK(events.dim() == 3 && events.size(2) == 4,
        who, ": momenta must have shape [N, n_final, 4]");
    const int64_t nf = events.size(1);
    TORCH_CHECK(expected_nfinal == 0 || nf == expected_nfinal || events.size(0) == 0,
        who, ": momenta n_final (", nf, ") != expected (", expected_nfinal, ")");
    auto tc = events.contiguous();
    MomentaBatch out;
    out.n_events = static_cast<int>(tc.size(0));
    out.n_final = static_cast<int>(tc.size(1));
    out.data.resize(static_cast<std::size_t>(tc.numel()));
    if (tc.numel() > 0)
        std::memcpy(out.data.data(), tc.data_ptr<double>(),
            out.data.size() * sizeof(double));
    return out;
}

// ---------------------------------------------------------------------------
// ToyMC 专用 RuntimeSpec 解析（None/dict/RuntimeSpec；默认 mode=toymc）
// ---------------------------------------------------------------------------
RuntimeSpec defaultToyMCSpec()
{
    RuntimeSpec s;
    s.mode = RuntimeMode::ToyMC;
    return s;
}

void requireToyMCMode(const RuntimeSpec& s)
{
    if (s.mode == RuntimeMode::FitResident)
        throw std::invalid_argument(
            "ToyMC: RuntimeSpec mode=fit_resident is not supported; use "
            "batch/toymc (ToyMC runs a single device, independent batch)");
}

RuntimeSpec parseToyMCSpecObject(pybind11::object spec_obj)
{
    if (spec_obj.is_none()) return defaultToyMCSpec();
    if (pybind11::isinstance<RuntimeSpec>(spec_obj)) {
        RuntimeSpec s = spec_obj.cast<RuntimeSpec>();
        requireToyMCMode(s);
        return s;
    }
    if (pybind11::isinstance<pybind11::dict>(spec_obj)) {
        const auto d = spec_obj.cast<pybind11::dict>();
        RuntimeSpec s = defaultToyMCSpec();
        for (const auto& item : d) {
            const std::string key = pybind11::cast<std::string>(item.first);
            const pybind11::object val = pybind11::reinterpret_borrow<pybind11::object>(item.second);
            if (key == "backend") {
                if (!runtimeBackendFromString(val.cast<std::string>(), &s.backend))
                    throw std::invalid_argument(
                        "ToyMC: spec backend must be auto|cpu|cuda");
            } else if (key == "precision") {
                if (!runtimePrecisionFromString(val.cast<std::string>(), &s.precision))
                    throw std::invalid_argument(
                        "ToyMC: spec precision must be auto|hybrid|float|double");
            } else if (key == "device") {
                s.device = val.cast<int>();
            } else if (key == "n_gpus" || key == "nGpus") {
                s.n_gpus = val.cast<int>();
            } else if (key == "batch_size" || key == "batchSize") {
                s.batch_size = val.cast<int64_t>();
            } else if (key == "mode") {
                if (!runtimeModeFromString(val.cast<std::string>(), &s.mode))
                    throw std::invalid_argument(
                        "ToyMC: spec mode must be batch|toymc (fit_resident not "
                        "supported)");
            } else if (key == "streaming") {
                s.streaming = val.cast<bool>();
            } else {
                throw std::invalid_argument(
                    "ToyMC: unknown RuntimeSpec key '" + key + "'");
            }
        }
        requireToyMCMode(s);
        return s;
    }
    throw pybind11::type_error(
        "ToyMC: spec must be None, dict or RuntimeSpec");
}

// ---------------------------------------------------------------------------
// Python-facing plan 解析（None / int fit_mode / ParameterizationSpec /
// ParameterPlan）。ParameterizationSpec 由 main.cu 以轻量包装器暴露（含 .value 与
// __int__），这里不依赖其 C++ 类型，按 .value/int 解析。
// ---------------------------------------------------------------------------
ParameterPlan parsePlanObject(const DecayInfo& info, pybind11::object plan_obj)
{
    if (plan_obj.is_none()) return info.defaultParameterPlan();
    if (pybind11::isinstance<ParameterPlan>(plan_obj))
        return plan_obj.cast<ParameterPlan>();

    int mode = -1;
    bool is_int_like = false;
    if (pybind11::isinstance<pybind11::int_>(plan_obj)) {
        mode = plan_obj.cast<int>();
        is_int_like = true;
    } else if (pybind11::hasattr(plan_obj, "value") &&
               pybind11::isinstance<pybind11::int_>(plan_obj.attr("value"))) {
        mode = plan_obj.attr("value").cast<int>();
        is_int_like = true;
    }
    if (!is_int_like)
        throw pybind11::type_error(
            "ToyMC: plan must be None, int fit_mode, ParameterizationSpec or "
            "ParameterPlan");
    ParameterizationSpec spec = ParameterizationSpec::FREEPARAMS;
    if (!parameterizationSpecFromInt(mode, &spec))
        throw std::invalid_argument(
            "ToyMC: invalid fit_mode " + std::to_string(mode) +
            " (expected 0=FREEPARAMS, 1=VSPACE)");
    return info.parameterPlan(spec);
}

// ---------------------------------------------------------------------------
// 编排核心：source + intensity 回调 + RejectionSampler → {events, weights, stats}
//
// 约定（RNG/seed）：
//   * seed 有值 → source.setSeed(seed)（重置 source RNG）且接受/拒绝 RNG 用 seed；
//     调用后 *next_accept_seed 置为 seed+1（供后续 seed=None 的连续调用）；
//   * seed=None → 不重置 source；接受/拒绝 RNG 用 *next_accept_seed 并自增；
//   * 统计中的 seed = 本次实际使用的接受/拒绝 RNG seed。
// ---------------------------------------------------------------------------
pybind11::dict runToyMCGenerate(PhaseSpaceSource& source,
    const std::vector<std::string>& expected_order,
    int n_params,
    const std::function<torch::Tensor(const torch::Tensor&)>& intensity,
    int64_t n,
    std::optional<uint64_t> seed,
    const std::string& mode,
    int64_t batch,
    std::optional<double> max_weight,
    std::optional<int64_t> max_trials,
    uint64_t* next_accept_seed,
    uint64_t* last_seed_out,
    const std::string& plan_spec_name,
    int n_vector,
    int n_theta,
    AmpEvaluator* gpu_evaluator = nullptr,
    const std::vector<double>* gpu_params = nullptr)
{
    TORCH_CHECK(n > 0, "ToyMC.generate: n must be positive (got ", n, ")");
    TORCH_CHECK(mode == "unweighted" || mode == "weighted",
        "ToyMC.generate: mode must be 'unweighted' or 'weighted' (got '",
        mode, "')");

    // Phase 3 元数据校验（与 ToyMC 构造共用 helper）：期望 order/frame、nFinal、
    // 仅支持 mother_rest、weightMax 正有限。source 自身元数据不符立即显式报错；
    // 每批 batch 的 order/frame 还会由 RejectionSamplerCtx.expected_* 再校验。
    const auto src_order = source.finalStateOrder();
    const int64_t src_n_final = source.nFinal();
    const auto src_frame = source.frame();
    const double wmax = source.weightMax();
    validatePhaseSpaceSourceMetadata(src_order, src_n_final, src_frame, wmax,
        expected_order, kMotherRestFrameName, "ToyMC.generate");

    uint64_t accept_seed = 0;
    if (seed.has_value()) {
        source.setSeed(*seed);
        accept_seed = *seed;
        if (next_accept_seed) *next_accept_seed = accept_seed + 1;
    } else {
        accept_seed = next_accept_seed ? *next_accept_seed : 0;
        if (next_accept_seed) *next_accept_seed = accept_seed + 1;
    }
    if (last_seed_out) *last_seed_out = accept_seed;

    const bool weighted = (mode == "weighted");
    RejectionSamplerResult r;
    if (gpu_evaluator != nullptr && gpu_params != nullptr) {
        if (weighted)
            throw std::invalid_argument(
                "runToyMCGenerate: GPU sampler path only supports unweighted "
                "mode");
        RejectionSamplerGpuCtx gctx;
        gctx.source = &source;
        gctx.evaluator = gpu_evaluator;
        gctx.params = *gpu_params;
        gctx.expected_final_state_order = expected_order;
        gctx.expected_frame = std::string(kMotherRestFrameName);
        gctx.batch = batch;
        gctx.max_trials = max_trials.value_or(-1);
        gctx.max_weight = max_weight;
        gctx.seed = accept_seed;
        r = runRejectionSamplerGPU(gctx, n);
    } else {
        RejectionSamplerCtx sctx;
        sctx.batch = batch;
        sctx.seed = accept_seed;
        sctx.weighted = weighted;
        sctx.max_weight = max_weight;
        sctx.max_trials = max_trials.value_or(-1);
        sctx.generate_next = [&source](int64_t want) { return source.next(want); };
        sctx.expected_final_state_order = expected_order;
        sctx.expected_frame = std::string(kMotherRestFrameName);
        sctx.intensity = intensity;
        r = runRejectionSampler(sctx, n);
    }

    torch::Tensor events = r.events;
    torch::Tensor weights = r.weights;
    const int64_t n_events = events.size(0);

    double max_w = r.max_weight;
    if (weighted && weights.numel() > 0)
        max_w = weights.max().item<double>();

    pybind11::dict stats;
    stats["mode"] = mode;
    stats["n_requested"] = n;
    stats["n_events"] = n_events;
    stats["n_flat"] = r.n_flat;
    stats["n_genbod_trials"] = r.n_source_trials;
    stats["n_accepted"] = n_events;
    stats["acceptance"] = r.n_flat > 0
        ? static_cast<double>(n_events) / static_cast<double>(r.n_flat)
        : 0.0;
    stats["flat_acceptance"] = r.n_source_trials > 0
        ? static_cast<double>(r.n_flat) / static_cast<double>(r.n_source_trials)
        : 0.0;
    stats["max_weight"] = max_w;
    stats["truncated"] = r.truncated;
    stats["seed"] = accept_seed;

    // Phase 3 元信息：generator / frame / base weight / source trials / batch。
    stats["generator"] = source.name();
    stats["frame"] = src_frame.name;
    stats["final_state_order"] = src_order;
    stats["base_weights"] = !r.base_weights.empty();
    if (!r.base_weights.empty()) {
        double bmin = std::numeric_limits<double>::infinity();
        double bmax = -std::numeric_limits<double>::infinity();
        double bsum = 0.0;
        for (double b : r.base_weights) {
            bmin = std::min(bmin, b);
            bmax = std::max(bmax, b);
            bsum += b;
        }
        stats["base_weight_min"] = bmin;
        stats["base_weight_max"] = bmax;
        stats["base_weight_mean"] =
            r.base_weights.empty() ? 0.0
                                   : bsum / static_cast<double>(r.base_weights.size());
    }
    stats["source_weight_max"] = wmax;
    stats["n_source_trials"] = r.n_source_trials;
    stats["n_source_batches"] = r.n_source_batches;
    stats["batch"] = batch;
    stats["n_params"] = n_params;
    if (!plan_spec_name.empty()) stats["parameterization"] = plan_spec_name;
    if (n_vector >= 0) stats["n_vector"] = n_vector;
    if (n_theta >= 0) stats["n_theta"] = n_theta;

    pybind11::dict out;
    out["events"] = events;
    out["weights"] = weights;
    out["stats"] = stats;
    return out;
}

}  // namespace

// ============================================================
// ToyMC::Impl
// ============================================================

struct ToyMC::Impl {
    std::shared_ptr<PhaseSpaceSource> source;
    std::unique_ptr<AmpEvaluator> evaluator;
    ParameterizationSpec plan_spec = ParameterizationSpec::FREEPARAMS;
    int n_vector = 0;
    int n_theta = 0;
    std::vector<std::string> final_state_order;
    std::vector<std::string> param_names;
    std::string frame_name = kMotherRestFrameName;
    RuntimeSpec spec;
    uint64_t seed = 0;
    uint64_t next_accept_seed = 0;
    uint64_t last_seed = 0;
};

// ============================================================
// ToyMC construction
// ============================================================

void ToyMC::initialize(const DecayInfo& info, const ParameterPlan& plan,
    std::shared_ptr<PhaseSpaceSource> source, const RuntimeSpec& spec,
    uint64_t seed)
{
    if (!info.isValid()) {
        std::string msg = "ToyMC: invalid DecayInfo config";
        for (const auto& e : info.errors()) msg += "\n  - " + e;
        throw std::runtime_error(msg);
    }
    if (spec.mode == RuntimeMode::FitResident)
        throw std::invalid_argument(
            "ToyMC: RuntimeSpec mode=fit_resident is not supported; use "
            "batch/toymc");

    // 先建 evaluator（独占 runtime）；AmpProgram 会校验 info/plan 一致性。
    RuntimeBuilder builder(info, plan);
    AmpEvaluator evaluator = builder.makeEvaluator(spec);
    const AmpProgram& program = evaluator.program();

    impl_->plan_spec = program.parameterPlan().spec;
    impl_->n_vector = program.nVector();
    impl_->n_theta = program.nTheta();
    impl_->final_state_order = program.finalStateOrder();
    impl_->param_names = program.parameterPlan().paramNames();
    impl_->spec = evaluator.spec();
    if (impl_->final_state_order.empty())
        throw std::runtime_error(
            "ToyMC: evaluator finalStateOrder is empty (Data.order required)");

    // 相空间来源：缺省 = 内建 GENBOD flat proposal（不读数据文件）。
    if (!source)
        source = std::make_shared<GenbodPhaseSpaceSource>(info, "", seed, false);

    // 显式校验源元数据与 evaluator 一致（P3.1/P3.2 合同；与 runToyMCGenerate 共用
    // helper）：order/nFinal/weightMax/仅 mother_rest 参考系。
    const auto src_order = source->finalStateOrder();
    const int64_t src_n_final = source->nFinal();
    const auto src_frame = source->frame();
    const double wmax = source->weightMax();
    validatePhaseSpaceSourceMetadata(src_order, src_n_final, src_frame, wmax,
        impl_->final_state_order, kMotherRestFrameName, "ToyMC");
    impl_->frame_name = kMotherRestFrameName;

    impl_->source = std::move(source);
    impl_->evaluator = std::make_unique<AmpEvaluator>(std::move(evaluator));
    impl_->seed = seed;
    impl_->next_accept_seed = seed;
    impl_->last_seed = seed;
}

ToyMC::ToyMC(const DecayInfo& info, const ParameterPlan& plan,
    std::shared_ptr<PhaseSpaceSource> source, const RuntimeSpec& spec,
    uint64_t seed)
{
    impl_ = std::make_unique<Impl>();
    initialize(info, plan, std::move(source), spec, seed);
}

ToyMC::ToyMC(const DecayInfo& info, ParameterizationSpec plan_spec,
    std::shared_ptr<PhaseSpaceSource> source, const RuntimeSpec& spec,
    uint64_t seed)
{
    impl_ = std::make_unique<Impl>();
    if (!info.isValid()) {
        std::string msg = "ToyMC: invalid DecayInfo config";
        for (const auto& e : info.errors()) msg += "\n  - " + e;
        throw std::runtime_error(msg);
    }
    initialize(info, info.parameterPlan(plan_spec), std::move(source), spec,
        seed);
}

ToyMC::ToyMC(const DecayInfo& info, int fit_mode,
    std::shared_ptr<PhaseSpaceSource> source, const RuntimeSpec& spec,
    uint64_t seed)
{
    impl_ = std::make_unique<Impl>();
    ParameterizationSpec plan_spec = ParameterizationSpec::FREEPARAMS;
    if (!parameterizationSpecFromInt(fit_mode, &plan_spec))
        throw std::invalid_argument(
            "ToyMC: invalid fit_mode " + std::to_string(fit_mode) +
            " (expected 0=FREEPARAMS, 1=VSPACE)");
    if (!info.isValid()) {
        std::string msg = "ToyMC: invalid DecayInfo config";
        for (const auto& e : info.errors()) msg += "\n  - " + e;
        throw std::runtime_error(msg);
    }
    initialize(info, info.parameterPlan(plan_spec), std::move(source), spec,
        seed);
}

ToyMC::ToyMC(const DecayInfo& info, std::nullptr_t,
    std::shared_ptr<PhaseSpaceSource> source, const RuntimeSpec& spec,
    uint64_t seed)
{
    impl_ = std::make_unique<Impl>();
    if (!info.isValid()) {
        std::string msg = "ToyMC: invalid DecayInfo config";
        for (const auto& e : info.errors()) msg += "\n  - " + e;
        throw std::runtime_error(msg);
    }
    initialize(info, info.defaultParameterPlan(), std::move(source), spec, seed);
}

ToyMC::ToyMC(const DecayInfo& info, std::shared_ptr<PhaseSpaceSource> source,
    const RuntimeSpec& spec, uint64_t seed)
{
    impl_ = std::make_unique<Impl>();
    if (!info.isValid()) {
        std::string msg = "ToyMC: invalid DecayInfo config";
        for (const auto& e : info.errors()) msg += "\n  - " + e;
        throw std::runtime_error(msg);
    }
    initialize(info, info.defaultParameterPlan(), std::move(source), spec, seed);
}

ToyMC::ToyMC(const std::string& config_file,
    std::shared_ptr<PhaseSpaceSource> source, const RuntimeSpec& spec,
    uint64_t seed)
{
    impl_ = std::make_unique<Impl>();
    DecayInfo info(config_file);
    if (!info.isValid()) {
        std::string msg = "ToyMC: invalid DecayInfo config '" + config_file + "'";
        for (const auto& e : info.errors()) msg += "\n  - " + e;
        throw std::runtime_error(msg);
    }
    initialize(info, info.defaultParameterPlan(), std::move(source), spec, seed);
}

ToyMC::ToyMC(pybind11::object decay_or_config, pybind11::object plan,
    std::shared_ptr<PhaseSpaceSource> source, uint64_t seed,
    pybind11::object spec)
{
    impl_ = std::make_unique<Impl>();

    DecayInfo info = [&]() -> DecayInfo {
        if (pybind11::isinstance<DecayInfo>(decay_or_config))
            return decay_or_config.cast<DecayInfo>();
        if (pybind11::isinstance<pybind11::str>(decay_or_config))
            return DecayInfo(decay_or_config.cast<std::string>());
        throw pybind11::type_error(
            "ToyMC: decay_or_config must be a DecayInfo or config path string");
    }();
    if (!info.isValid()) {
        std::string msg = "ToyMC: invalid DecayInfo config";
        for (const auto& e : info.errors()) msg += "\n  - " + e;
        throw std::runtime_error(msg);
    }

    ParameterPlan parameter_plan = parsePlanObject(info, plan);
    RuntimeSpec runtime_spec = parseToyMCSpecObject(spec);
    initialize(info, parameter_plan, std::move(source), runtime_spec, seed);
}

// 公共简化入口：由 source_kind 字符串构造内建来源（PhaseSpaceSource 细节不暴露在
// 公共 API；高级用户仍可显式传入 _internal.PhaseSpaceSource 对象）。
ToyMC::ToyMC(pybind11::object decay_or_config, pybind11::object plan,
    const std::string& source_kind, uint64_t seed, pybind11::object spec)
{
    impl_ = std::make_unique<Impl>();

    DecayInfo info = [&]() -> DecayInfo {
        if (pybind11::isinstance<DecayInfo>(decay_or_config))
            return decay_or_config.cast<DecayInfo>();
        if (pybind11::isinstance<pybind11::str>(decay_or_config))
            return DecayInfo(decay_or_config.cast<std::string>());
        throw pybind11::type_error(
            "toymc: decay_or_config must be a decayinfo or config path string");
    }();
    if (!info.isValid()) {
        std::string msg = "toymc: invalid DecayInfo config";
        for (const auto& e : info.errors()) msg += "\n  - " + e;
        throw std::runtime_error(msg);
    }

    ParameterPlan parameter_plan = parsePlanObject(info, plan);
    RuntimeSpec runtime_spec = parseToyMCSpecObject(spec);

    std::string kind = source_kind;
    std::transform(kind.begin(), kind.end(), kind.begin(),
        [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    std::shared_ptr<PhaseSpaceSource> source;
    if (kind.empty() || kind == "genbod" || kind == "genbod-flat" || kind == "flat") {
        source = std::make_shared<GenbodPhaseSpaceSource>(info, "", seed, false);
    } else if (kind == "genbod-weighted" || kind == "genbod_weighted" ||
               kind == "weighted") {
        source = std::make_shared<GenbodPhaseSpaceSource>(info, "", seed, true);
    } else if (kind == "tgen" || kind == "tgenphasespace" ||
               kind == "tgen-phase-space") {
        source = std::make_shared<TGenPhaseSpaceSource>(info, "", seed);
    } else {
        throw std::invalid_argument(
            "toymc: unknown source '" + source_kind +
            "' (supported: 'genbod', 'genbod-weighted', 'tgen')");
    }
    initialize(info, parameter_plan, std::move(source), runtime_spec, seed);
}

ToyMC::~ToyMC() = default;
ToyMC::ToyMC(ToyMC&&) noexcept = default;
ToyMC& ToyMC::operator=(ToyMC&&) noexcept = default;

// ============================================================
// ToyMC::intensity / generate / write
// ============================================================

torch::Tensor ToyMC::intensity(const MomentaBatch& momenta,
    const std::vector<double>& params)
{
    const int expected_nfinal =
        static_cast<int>(impl_->final_state_order.size());
    if (momenta.n_final != expected_nfinal &&
        !(momenta.n_events == 0 && momenta.n_final == 0))
        throw std::runtime_error(
            "ToyMC.intensity: momenta n_final (" +
            std::to_string(momenta.n_final) + ") != finalStateOrder size (" +
            std::to_string(expected_nfinal) + ")");
    const std::size_t expected_params =
        static_cast<std::size_t>(2 * impl_->n_vector + impl_->n_theta);
    if (params.size() != expected_params)
        throw std::runtime_error(
            "ToyMC.intensity: params size (" + std::to_string(params.size()) +
            ") != 2*nVector + nTheta (" + std::to_string(expected_params) +
            "; nVector=" + std::to_string(impl_->n_vector) + ", nTheta=" +
            std::to_string(impl_->n_theta) + ", parameterization=" +
            parameterizationSpecName(impl_->plan_spec) +
            "); 复用最佳拟合参数时必须显式使用同一 ParameterPlan");
    return vectorToCpuTensor(impl_->evaluator->intensityForwardOnly(momenta, params));
}

pybind11::dict ToyMC::generate(int64_t n, const std::vector<double>& params,
    std::optional<uint64_t> seed, const std::string& mode, int64_t batch,
    std::optional<double> max_weight, std::optional<int64_t> max_trials)
{
    const int expected_nfinal =
        static_cast<int>(impl_->final_state_order.size());
    const std::size_t expected_params =
        static_cast<std::size_t>(2 * impl_->n_vector + impl_->n_theta);
    if (params.size() != expected_params)
        throw std::runtime_error(
            "ToyMC.generate: params size (" + std::to_string(params.size()) +
            ") != 2*nVector + nTheta (" + std::to_string(expected_params) +
            "; nVector=" + std::to_string(impl_->n_vector) + ", nTheta=" +
            std::to_string(impl_->n_theta) + ", parameterization=" +
            parameterizationSpecName(impl_->plan_spec) +
            "); 复用最佳拟合参数时必须显式使用同一 ParameterPlan");

    auto intensity = [this, &params, expected_nfinal](
                         const torch::Tensor& ev) -> torch::Tensor {
        MomentaBatch mb =
            momentaFromTensor(ev, expected_nfinal, "ToyMC.generate");
        return vectorToCpuTensor(impl_->evaluator->intensityForwardOnly(mb, params));
    };

    // 内部开关（默认 host；weighted 始终回退 host 参考路径）。
    bool use_gpu_sampler = false;
    if (const char* sampler_env = std::getenv("CTPWA_TOYMC_SAMPLER")) {
        if (sampler_env[0] != '\0') {
            const std::string sampler(sampler_env);
            if (sampler == "host") {
                use_gpu_sampler = false;
            } else if (sampler == "gpu") {
                if (mode == "unweighted") {
                    if (!gpuSamplerAvailable())
                        throw std::runtime_error(
                            "ToyMC.generate: CTPWA_TOYMC_SAMPLER=gpu 需要 CUDA "
                            "后端与可用 GPU；请移除该环境变量或改用 host 路径");
                    use_gpu_sampler = true;
                }
            } else {
                throw std::invalid_argument(
                    "ToyMC.generate: CTPWA_TOYMC_SAMPLER must be host|gpu (got '" +
                    sampler + "')");
            }
        }
    }

    return runToyMCGenerate(*impl_->source, impl_->final_state_order,
        impl_->n_vector * 2 + impl_->n_theta, intensity, n, seed, mode, batch,
        max_weight, max_trials, &impl_->next_accept_seed, &impl_->last_seed,
        parameterizationSpecName(impl_->plan_spec), impl_->n_vector,
        impl_->n_theta, use_gpu_sampler ? impl_->evaluator.get() : nullptr,
        use_gpu_sampler ? &params : nullptr);
}

void ToyMC::write(const torch::Tensor& events, const std::string& filename,
    pybind11::object weights) const
{
    torch::Tensor w;
    if (!weights.is_none()) w = weights.cast<torch::Tensor>();
    writeEventFile(impl_->final_state_order, events, filename, w);
}

// ============================================================
// ToyMC read-only views
// ============================================================

int ToyMC::nVector() const { return impl_->n_vector; }
int ToyMC::nTheta() const { return impl_->n_theta; }
int ToyMC::nParams() const { return 2 * impl_->n_vector + impl_->n_theta; }

const std::vector<std::string>& ToyMC::finalStateOrder() const
{
    return impl_->final_state_order;
}

std::string ToyMC::sourceName() const { return impl_->source->name(); }

std::string ToyMC::frame() const { return impl_->frame_name; }

std::string ToyMC::parameterization() const
{
    return std::string(parameterizationSpecName(impl_->plan_spec));
}

std::vector<std::string> ToyMC::paramNames() const
{
    return impl_->param_names;
}

const RuntimeSpec& ToyMC::spec() const { return impl_->spec; }

const ResolvedRuntimeSpec& ToyMC::resolvedSpec() const
{
    return impl_->evaluator->resolvedSpec();
}

std::shared_ptr<PhaseSpaceSource> ToyMC::source() const
{
    return impl_->source;
}

uint64_t ToyMC::lastSeed() const { return impl_->last_seed; }

// ============================================================
// 兼容包装：ctpwa::generateMC / ctpwa::writeMC
// ============================================================

pybind11::dict generateMC(const ToyMCContext& ctx, int64_t n,
    torch::Tensor params, uint64_t seed, std::string mode,
    int64_t batch, pybind11::object max_weight, pybind11::object max_trials)
{
    TORCH_CHECK(ctx.initialized, "generateMC: analysis not initialized");
    TORCH_CHECK(ctx.config != nullptr, "generateMC: missing ConfigParser");
    TORCH_CHECK(ctx.intensity, "generateMC: missing intensity callback");
    TORCH_CHECK(n > 0, "generateMC: n must be positive");
    TORCH_CHECK(ctpwa_is_cuda_like(params),
        "generateMC: params 必须位于当前后端的设备上（CPU 构建用 CPU 张量）");
    TORCH_CHECK(params.dtype() == torch::kFloat64 && params.dim() == 1,
        "generateMC: params must be 1-D float64");
    TORCH_CHECK(params.numel() == ctx.n_params,
        "generateMC: params size mismatch: got ", params.numel(),
        ", expected ", ctx.n_params);
    TORCH_CHECK(mode == "unweighted" || mode == "weighted",
        "generateMC: mode must be 'unweighted' or 'weighted'");

    std::optional<double> mw;
    if (!max_weight.is_none()) mw = max_weight.cast<double>();
    std::optional<int64_t> mt;
    if (!max_trials.is_none()) mt = max_trials.cast<int64_t>();

    // 兼容语义：无论 mode，都从平坦 dPhi 候选出发（base_weight == 1），
    // weighted 输出 weights = intensity；unweighted 接受概率 ∝ intensity/Imax。
    GenbodPhaseSpaceSource source(*ctx.config, "", 0, false);
    const std::vector<std::string> order = source.finalStateOrder();

    auto intensity = [&ctx](const torch::Tensor& ev) -> torch::Tensor {
        return ctx.intensity(ev);
    };

    uint64_t next_accept_seed = seed;
    uint64_t last_seed = seed;
    pybind11::dict result = runToyMCGenerate(source, order, ctx.n_params,
        intensity, n, std::optional<uint64_t>(seed), mode, batch, mw, mt,
        &next_accept_seed, &last_seed, ctx.plan_spec_name, ctx.n_vector,
        ctx.n_theta);
    return result;
}

void writeMC(const ConfigParser& config, torch::Tensor events,
    const std::string& filename, pybind11::object weights)
{
    PhaseSpaceGenerator ps(config);
    torch::Tensor w;
    if (!weights.is_none()) w = weights.cast<torch::Tensor>();
    writeEventFile(ps.finalStates(), events, filename, w);
}

}  // namespace ctpwa
