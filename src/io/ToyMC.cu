// src/io/ToyMC.cu — 见 include/io/ToyMC.h
#include <ToyMC.h>

#include <BackendHelpers.h>
#include <PhaseSpace.cuh>
#include <RejectionSampler.h>

#include <memory>

namespace ctpwa {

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

    auto ps = std::make_shared<PhaseSpaceGenerator>(*ctx.config);
    int64_t total_genbod = 0;

    ctpwa::RejectionSamplerCtx sctx;
    sctx.batch = batch;
    sctx.seed = seed;
    sctx.weighted = (mode == "weighted");
    if (!max_weight.is_none()) sctx.max_weight = max_weight.cast<double>();
    if (!max_trials.is_none()) sctx.max_trials = max_trials.cast<int64_t>();

    sctx.generate_flat = [ps, &total_genbod](int64_t want, uint64_t s) {
        torch::Tensor flat = ps->generate(want, s);
        total_genbod += ps->lastTrials();
        return flat;
    };
    sctx.intensity = [ctx](const torch::Tensor& ev) {
        return ctx.intensity(ev);
    };

    const ctpwa::RejectionSamplerResult r = ctpwa::runRejectionSampler(sctx, n);

    torch::Tensor events = r.events;
    torch::Tensor weights = r.weights;
    const int64_t n_events = events.size(0);

    double max_w = r.max_weight;
    if (sctx.weighted && weights.numel() > 0)
        max_w = weights.max().item<double>();

    pybind11::dict stats;
    stats["mode"] = mode;
    stats["n_requested"] = n;
    stats["n_events"] = n_events;
    stats["n_flat"] = r.n_flat;
    stats["n_genbod_trials"] = total_genbod;
    stats["n_accepted"] = n_events;
    stats["acceptance"] = r.n_flat > 0
        ? static_cast<double>(n_events) / static_cast<double>(r.n_flat)
        : 0.0;
    stats["flat_acceptance"] = total_genbod > 0
        ? static_cast<double>(r.n_flat) / static_cast<double>(total_genbod)
        : 0.0;
    stats["max_weight"] = max_w;
    stats["truncated"] = r.truncated;
    stats["seed"] = seed;

    pybind11::dict out;
    out["events"] = events;
    out["weights"] = weights;
    out["stats"] = stats;
    return out;
}

void writeMC(const ConfigParser& config, torch::Tensor events,
    const std::string& filename, pybind11::object weights)
{
    PhaseSpaceGenerator ps(config);
    if (weights.is_none())
        ps.write(events, filename);
    else
        ps.write(events, filename, weights.cast<torch::Tensor>());
}

}  // namespace ctpwa
