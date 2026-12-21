// src/fit/Objective.cu — 纯 fit 层 Objective / LikelihoodTerm 实现（Phase 4 / G4）
//
// 只做目标参数上的标量值、梯度与 Hessian 的组装/解析项；不接触配置、物理模型、
// 四动量或设备资源。详细约定见 include/fit/Objective.h。
#include <Objective.h>

#include <torch/autograd.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace ctpwa {

namespace {

constexpr const char* kDeviceMismatch =
    " (后端设备不匹配；当前张量必须与 ModelObjectiveBackend::device() 同设备)";

std::vector<double> broadcast_or_default(const std::vector<double>& values,
                                         std::size_t n,
                                         double default_value,
                                         bool allow_default,
                                         const char* what)
{
    if (n == 0) {
        if (values.empty() || values.size() == 1) return {};
        throw std::invalid_argument(std::string(what) +
                                    ": expected scalar or empty sequence for empty indices");
    }
    if (values.empty()) {
        if (allow_default) return std::vector<double>(n, default_value);
        throw std::invalid_argument(std::string(what) + ": must not be empty");
    }
    if (values.size() == 1) return std::vector<double>(n, values[0]);
    if (values.size() == n) return values;
    throw std::invalid_argument(std::string(what) + ": expected scalar (len 1) or len " +
                                std::to_string(n) + ", got len " +
                                std::to_string(values.size()));
}

void check_indices_non_negative(const std::vector<int64_t>& indices, const char* what)
{
    for (std::size_t i = 0; i < indices.size(); ++i) {
        if (indices[i] < 0) {
            throw std::invalid_argument(std::string(what) + ": index #" +
                                        std::to_string(i) + " is negative (" +
                                        std::to_string(indices[i]) +
                                        "); global objective indices must be >= 0");
        }
    }
}

std::vector<double> gaussian_weights(const std::vector<double>& sigma,
                                     std::size_t n)
{
    std::vector<double> normalized = broadcast_or_default(
        sigma, n, 0.0, /*allow_default=*/false, "GaussianConstraintTerm sigma");
    std::vector<double> weights(normalized.size(), 0.0);
    for (std::size_t i = 0; i < normalized.size(); ++i) {
        const double s = normalized[i];
        if (!(std::isfinite(s) && s > 0.0)) {
            throw std::invalid_argument(
                "GaussianConstraintTerm: sigma[" + std::to_string(i) +
                "] must be finite and > 0, got " + std::to_string(s));
        }
        weights[i] = 1.0 / (s * s);
    }
    return weights;
}

}  // namespace

// ---------------------------------------------------------------------------
// ObjectiveEvalContext
// ---------------------------------------------------------------------------

torch::Tensor ObjectiveEvalContext::paramsSlice(int64_t begin, int64_t end) const
{
    TORCH_CHECK(params != nullptr && params->defined(),
                "ObjectiveEvalContext: params pointer is null or tensor is undefined");
    TORCH_CHECK(begin >= 0 && end >= begin && end <= nParams(),
                "ObjectiveEvalContext: slice [", begin, ", ", end,
                ") out of range for nParams=", nParams());
    return params->narrow(0, begin, end - begin);
}

torch::Tensor ObjectiveEvalContext::modelParams() const
{
    return paramsSlice(0, n_model_params);
}

torch::Tensor ObjectiveEvalContext::nuisanceParams() const
{
    return paramsSlice(n_model_params, nParams());
}

// ---------------------------------------------------------------------------
// NLLTerm
// ---------------------------------------------------------------------------

NLLTerm::NLLTerm(std::shared_ptr<ModelObjectiveBackend> backend)
    : backend_(std::move(backend))
{
    TORCH_CHECK(backend_ != nullptr, "NLLTerm: backend must not be null");
}

torch::Tensor NLLTerm::value(const ObjectiveEvalContext& ctx)
{
    TORCH_CHECK(backend_ != nullptr, "NLLTerm::value: backend is null");
    const int n_model = backend_->nModelParams();
    TORCH_CHECK(ctx.n_model_params == n_model,
                "NLLTerm::value: context model params mismatch: got ",
                ctx.n_model_params, ", backend expects ", n_model);
    auto model_params = ctx.modelParams().contiguous();
    torch::Tensor out = backend_->value(model_params);
    TORCH_CHECK(out.defined(), "NLLTerm::value: backend returned undefined tensor");
    TORCH_CHECK(out.scalar_type() == torch::kFloat64,
                "NLLTerm::value: backend must return float64, got ", out.scalar_type());
    TORCH_CHECK(out.numel() == 1,
                "NLLTerm::value: backend must return a scalar, got numel=", out.numel());
    TORCH_CHECK(out.device() == model_params.device(),
                "NLLTerm::value: backend returned tensor on ", out.device(),
                ", expected ", model_params.device());
    return out.reshape({});
}

torch::Tensor NLLTerm::gradient(const ObjectiveEvalContext& ctx)
{
    TORCH_CHECK(backend_ != nullptr, "NLLTerm::gradient: backend is null");
    const int n_model = backend_->nModelParams();
    TORCH_CHECK(ctx.n_model_params == n_model,
                "NLLTerm::gradient: context model params mismatch: got ",
                ctx.n_model_params, ", backend expects ", n_model);
    auto model_params = ctx.modelParams().contiguous();
    torch::Tensor g_model = backend_->gradient(model_params);
    TORCH_CHECK(g_model.defined(), "NLLTerm::gradient: backend returned undefined tensor");
    TORCH_CHECK(g_model.scalar_type() == torch::kFloat64,
                "NLLTerm::gradient: backend must return float64, got ",
                g_model.scalar_type());
    TORCH_CHECK(g_model.dim() == 1 && g_model.numel() == n_model,
                "NLLTerm::gradient: expected shape [", n_model, "], got ",
                g_model.sizes());
    TORCH_CHECK(g_model.device() == model_params.device(),
                "NLLTerm::gradient: backend returned tensor on ", g_model.device(),
                ", expected ", model_params.device());
    g_model = g_model.detach();
    if (ctx.n_nuisance_params == 0) return g_model;

    auto zeros = torch::zeros({ctx.n_nuisance_params},
                              torch::TensorOptions()
                                  .dtype(torch::kFloat64)
                                  .device(model_params.device()));
    return torch::cat({g_model, zeros}, 0);
}

torch::Tensor NLLTerm::hessian(const ObjectiveEvalContext& ctx)
{
    TORCH_CHECK(backend_ != nullptr, "NLLTerm::hessian: backend is null");
    const int n_model = backend_->nModelParams();
    TORCH_CHECK(ctx.n_model_params == n_model,
                "NLLTerm::hessian: context model params mismatch: got ",
                ctx.n_model_params, ", backend expects ", n_model);
    auto model_params = ctx.modelParams().detach().contiguous();
    torch::Tensor h_model = backend_->hessian(model_params);
    TORCH_CHECK(h_model.defined(), "NLLTerm::hessian: backend returned undefined tensor");
    TORCH_CHECK(h_model.scalar_type() == torch::kFloat64,
                "NLLTerm::hessian: backend must return float64, got ",
                h_model.scalar_type());
    TORCH_CHECK(h_model.dim() == 2 && h_model.size(0) == n_model &&
                    h_model.size(1) == n_model,
                "NLLTerm::hessian: expected shape [", n_model, ", ", n_model,
                "], got ", h_model.sizes());
    TORCH_CHECK(h_model.device() == model_params.device(),
                "NLLTerm::hessian: backend returned tensor on ", h_model.device(),
                ", expected ", model_params.device());
    h_model = h_model.detach();
    const int n_nuis = ctx.n_nuisance_params;
    if (n_nuis == 0) return h_model;

    auto opts = torch::TensorOptions()
                    .dtype(torch::kFloat64)
                    .device(model_params.device());
    auto zeros_mn = torch::zeros({n_model, n_nuis}, opts);
    auto zeros_nm = torch::zeros({n_nuis, n_model}, opts);
    auto zeros_nn = torch::zeros({n_nuis, n_nuis}, opts);
    auto top = torch::cat({h_model, zeros_mn}, 1);
    auto bottom = torch::cat({zeros_nm, zeros_nn}, 1);
    return torch::cat({top, bottom}, 0);
}

// ---------------------------------------------------------------------------
// QuadraticPenaltyTerm
// ---------------------------------------------------------------------------

QuadraticPenaltyTerm::QuadraticPenaltyTerm(std::vector<int64_t> indices,
                                           std::vector<double> center,
                                           std::vector<double> weight)
    : indices_(std::move(indices))
{
    check_indices_non_negative(indices_, "QuadraticPenaltyTerm");
    const std::size_t n = indices_.size();
    center_ = broadcast_or_default(center, n, 0.0, /*allow_default=*/false,
                                   "QuadraticPenaltyTerm center");
    weight_ = broadcast_or_default(weight, n, 1.0, /*allow_default=*/true,
                                   "QuadraticPenaltyTerm weight");
}

QuadraticPenaltyTerm::QuadraticPenaltyTerm(std::vector<int64_t> indices,
                                           double center,
                                           double weight)
    : QuadraticPenaltyTerm(std::move(indices),
                           std::vector<double>{center},
                           std::vector<double>{weight})
{
}

void QuadraticPenaltyTerm::validateAgainst(const ObjectiveEvalContext& ctx) const
{
    TORCH_CHECK(ctx.params != nullptr && ctx.params->defined(),
                "QuadraticPenaltyTerm: context params pointer is null/undefined");
    TORCH_CHECK(ctx.params->dim() == 1 && ctx.params->numel() == ctx.nParams(),
                "QuadraticPenaltyTerm: params shape mismatch: got numel=",
                ctx.params->numel(), ", context expects ", ctx.nParams());
    TORCH_CHECK(ctx.params->scalar_type() == torch::kFloat64,
                "QuadraticPenaltyTerm: params must be float64, got ",
                ctx.params->scalar_type());
    for (std::size_t i = 0; i < indices_.size(); ++i) {
        TORCH_CHECK(indices_[i] >= 0 && indices_[i] < ctx.nParams(),
                    "QuadraticPenaltyTerm: index #", i, " = ", indices_[i],
                    " out of range [0, ", ctx.nParams(), ")");
    }
}

torch::Tensor QuadraticPenaltyTerm::indexTensor(const torch::TensorOptions& opts) const
{
    auto iopts = torch::TensorOptions().dtype(torch::kInt64).device(opts.device());
    if (indices_.empty()) return torch::empty({0}, iopts);
    return torch::tensor(indices_, iopts);
}

torch::Tensor QuadraticPenaltyTerm::broadcastTensor(
    const std::vector<double>& values, const torch::TensorOptions& opts) const
{
    if (values.empty()) return torch::empty({0}, opts);
    return torch::tensor(values, opts);
}

torch::Tensor QuadraticPenaltyTerm::value(const ObjectiveEvalContext& ctx)
{
    validateAgainst(ctx);
    auto opts = torch::TensorOptions()
                    .dtype(torch::kFloat64)
                    .device(ctx.params->device());
    auto idx = indexTensor(opts);
    auto p = ctx.params->index_select(0, idx);
    auto diff = p - broadcastTensor(center_, opts);
    auto w = broadcastTensor(weight_, opts);
    return 0.5 * (w * diff * diff).sum();
}

torch::Tensor QuadraticPenaltyTerm::gradient(const ObjectiveEvalContext& ctx)
{
    validateAgainst(ctx);
    auto opts = torch::TensorOptions()
                    .dtype(torch::kFloat64)
                    .device(ctx.params->device());
    auto idx = indexTensor(opts);
    auto p = ctx.params->detach().index_select(0, idx);
    auto diff = p - broadcastTensor(center_, opts);
    auto w = broadcastTensor(weight_, opts);
    auto g = torch::zeros({ctx.nParams()}, opts);
    g.index_add_(0, idx, w * diff);
    return g;
}

torch::Tensor QuadraticPenaltyTerm::hessian(const ObjectiveEvalContext& ctx)
{
    validateAgainst(ctx);
    auto opts = torch::TensorOptions()
                    .dtype(torch::kFloat64)
                    .device(ctx.params->device());
    auto idx = indexTensor(opts);
    auto w = broadcastTensor(weight_, opts);
    auto h = torch::zeros({ctx.nParams(), ctx.nParams()}, opts);
    auto diag = torch::zeros({ctx.nParams()}, opts);
    diag.index_add_(0, idx, w);
    h.diagonal().copy_(diag);
    return h;
}

// ---------------------------------------------------------------------------
// GaussianConstraintTerm
// ---------------------------------------------------------------------------

GaussianConstraintTerm::GaussianConstraintTerm(std::vector<int64_t> indices,
                                               std::vector<double> mean,
                                               std::vector<double> sigma)
    : QuadraticPenaltyTerm(
          indices,
          broadcast_or_default(mean, indices.size(), 0.0, /*allow_default=*/false,
                               "GaussianConstraintTerm mean"),
          gaussian_weights(sigma, indices.size())),
      mean_(broadcast_or_default(std::move(mean), indices.size(), 0.0,
                                 /*allow_default=*/false,
                                 "GaussianConstraintTerm mean")),
      sigma_(broadcast_or_default(sigma, indices.size(), 1.0,
                                  /*allow_default=*/false,
                                  "GaussianConstraintTerm sigma"))
{
    // sigma 的合法性已由 gaussian_weights() 检查；这里再确认 normalise 结果一致。
    check_indices_non_negative(indices_, "GaussianConstraintTerm");
}

GaussianConstraintTerm::GaussianConstraintTerm(std::vector<int64_t> indices,
                                               double mean,
                                               double sigma)
    : GaussianConstraintTerm(std::move(indices),
                             std::vector<double>{mean},
                             std::vector<double>{sigma})
{
}

// ---------------------------------------------------------------------------
// Objective
// ---------------------------------------------------------------------------

Objective::Objective(std::shared_ptr<ModelObjectiveBackend> backend,
                     std::vector<std::string> nuisance_names,
                     bool include_nll)
    : backend_(std::move(backend)), nuisance_names_(std::move(nuisance_names))
{
    TORCH_CHECK(backend_ != nullptr, "Objective: backend must not be null");
    n_model_params_ = backend_->nModelParams();
    n_vector_ = backend_->nVector();
    n_theta_ = backend_->nTheta();
    TORCH_CHECK(n_model_params_ >= 0 && n_vector_ >= 0 && n_theta_ >= 0,
                "Objective: backend reported negative dimensions: nModelParams=",
                n_model_params_, ", nVector=", n_vector_, ", nTheta=", n_theta_);
    TORCH_CHECK(n_model_params_ == 2 * n_vector_ + n_theta_,
                "Objective: backend dimensions inconsistent: nModelParams=",
                n_model_params_, " != 2*nVector+nTheta = ", 2 * n_vector_ + n_theta_);
    // 模型参数名必须与完整目标参数布局一一对应（长度 == nModelParams）。
    model_param_names_ = backend_->paramNames();
    TORCH_CHECK(static_cast<int>(model_param_names_.size()) == n_model_params_,
                "Objective: backend paramNames size ", model_param_names_.size(),
                " != nModelParams ", n_model_params_,
                " (complete target parameter layout required)");
    for (std::size_t i = 0; i < model_param_names_.size(); ++i) {
        TORCH_CHECK(!model_param_names_[i].empty(),
                    "Objective: backend paramNames[", i, "] must not be empty");
        for (std::size_t j = 0; j < i; ++j) {
            TORCH_CHECK(model_param_names_[j] != model_param_names_[i],
                        "Objective: duplicate backend param name '",
                        model_param_names_[i], "'");
        }
    }

    for (std::size_t i = 0; i < nuisance_names_.size(); ++i) {
        const std::string& nm = nuisance_names_[i];
        TORCH_CHECK(!nm.empty(), "Objective: nuisance_names[", i, "] must not be empty");
        for (std::size_t j = 0; j < i; ++j) {
            TORCH_CHECK(nuisance_names_[j] != nm,
                        "Objective: duplicate nuisance name '", nm, "'");
        }
        for (const std::string& model_nm : model_param_names_) {
            TORCH_CHECK(model_nm != nm,
                        "Objective: nuisance name '", nm,
                        "' collides with a model parameter name");
        }
    }
    n_nuisance_params_ = static_cast<int>(nuisance_names_.size());
    n_params_ = n_model_params_ + n_nuisance_params_;
    param_names_.reserve(static_cast<std::size_t>(n_params_));
    param_names_.insert(param_names_.end(),
                        model_param_names_.begin(), model_param_names_.end());
    param_names_.insert(param_names_.end(),
                        nuisance_names_.begin(), nuisance_names_.end());

    if (include_nll) {
        auto nll = std::make_shared<NLLTerm>(backend_);
        nll_term_ = nll;
        addTerm(std::move(nll), "nll");
    }
}

int Objective::findTermIndex(const std::string& name) const
{
    for (std::size_t i = 0; i < terms_.size(); ++i) {
        if (terms_[i].first == name) return static_cast<int>(i);
    }
    return -1;
}

void Objective::addTerm(std::shared_ptr<LikelihoodTerm> term, std::string name)
{
    TORCH_CHECK(term != nullptr, "Objective::addTerm: term must not be null");
    const std::string base = term->name();
    TORCH_CHECK(!base.empty(), "Objective::addTerm: term->name() must not be empty");

    std::string resolved;
    if (!name.empty()) {
        resolved = std::move(name);
        if (findTermIndex(resolved) >= 0) {
            throw std::logic_error("Objective::addTerm: duplicate term name '" +
                                   resolved + "'");
        }
    } else {
        resolved = base;
        if (findTermIndex(resolved) >= 0) {
            for (int suffix = 2; suffix < 1000000; ++suffix) {
                std::string candidate = base + "_" + std::to_string(suffix);
                if (findTermIndex(candidate) < 0) {
                    resolved = std::move(candidate);
                    break;
                }
            }
        }
    }
    terms_.emplace_back(std::move(resolved), std::move(term));
}

void Objective::removeTerm(const std::string& name)
{
    const int idx = findTermIndex(name);
    if (idx < 0) {
        throw std::logic_error("Objective::removeTerm: no term named '" + name + "'");
    }
    terms_.erase(terms_.begin() + idx);
}

void Objective::clearTerms()
{
    terms_.clear();
    nll_term_.reset();
}

std::vector<std::string> Objective::termNames() const
{
    std::vector<std::string> out;
    out.reserve(terms_.size());
    for (const auto& entry : terms_) out.push_back(entry.first);
    return out;
}

bool Objective::hasNll() const
{
    if (!nll_term_) return false;
    for (const auto& entry : terms_) {
        if (entry.second.get() == nll_term_.get()) return true;
    }
    return false;
}

ObjectiveEvalContext Objective::makeContext(const torch::Tensor& params) const
{
    TORCH_CHECK(backend_ != nullptr, "Objective: backend is null");
    TORCH_CHECK(params.defined(), "Objective: params must be a defined tensor");
    TORCH_CHECK(params.scalar_type() == torch::kFloat64,
                "Objective: params must be float64, got ", params.scalar_type());
    TORCH_CHECK(params.dim() == 1,
                "Objective: params must be 1-D, got dim=", params.dim());
    TORCH_CHECK(params.numel() == n_params_,
                "Objective: params size mismatch: got ", params.numel(),
                ", expected ", n_params_, " (", n_model_params_, " model + ",
                n_nuisance_params_, " nuisance)");
    TORCH_CHECK(params.device() == backend_->device(),
                "Objective: params must be on backend device ", backend_->device(),
                ", got ", params.device(), kDeviceMismatch);

    ObjectiveEvalContext ctx;
    ctx.params = &params;
    ctx.n_model_params = n_model_params_;
    ctx.n_nuisance_params = n_nuisance_params_;
    ctx.n_vector = n_vector_;
    ctx.n_theta = n_theta_;
    return ctx;
}

torch::Tensor Objective::value(torch::Tensor params)
{
    ObjectiveEvalContext ctx = makeContext(params);
    if (terms_.empty()) {
        throw std::logic_error(
            "Objective::value: no likelihood terms (construct with include_nll=true "
            "or call addTerm before evaluating)");
    }
    torch::Tensor total;
    for (const auto& entry : terms_) {
        torch::Tensor v = entry.second->value(ctx);
        TORCH_CHECK(v.defined(), "Objective::value: term '", entry.first,
                    "' returned undefined tensor");
        TORCH_CHECK(v.scalar_type() == torch::kFloat64, "Objective::value: term '",
                    entry.first, "' returned ", v.scalar_type(),
                    " (expected float64)");
        TORCH_CHECK(v.numel() == 1, "Objective::value: term '", entry.first,
                    "' must return a scalar, got numel=", v.numel());
        TORCH_CHECK(v.device() == params.device(), "Objective::value: term '",
                    entry.first, "' returned tensor on ", v.device(),
                    " (expected ", params.device(), ")");
        v = v.reshape({});
        total = total.defined() ? (total + v) : v;
    }
    return total;
}

torch::Tensor Objective::gradient(torch::Tensor params)
{
    ObjectiveEvalContext ctx = makeContext(params);
    if (terms_.empty()) {
        throw std::logic_error(
            "Objective::gradient: no likelihood terms (construct with include_nll=true "
            "or call addTerm before evaluating)");
    }
    torch::Tensor total;
    for (const auto& entry : terms_) {
        torch::Tensor g = entry.second->gradient(ctx);
        TORCH_CHECK(g.defined(), "Objective::gradient: term '", entry.first,
                    "' returned undefined tensor");
        TORCH_CHECK(g.scalar_type() == torch::kFloat64, "Objective::gradient: term '",
                    entry.first, "' returned ", g.scalar_type(),
                    " (expected float64)");
        TORCH_CHECK(g.dim() == 1 && g.numel() == n_params_,
                    "Objective::gradient: term '", entry.first,
                    "' must return shape [", n_params_, "], got ", g.sizes());
        TORCH_CHECK(g.device() == params.device(), "Objective::gradient: term '",
                    entry.first, "' returned tensor on ", g.device(),
                    " (expected ", params.device(), ")");
        g = g.detach();
        total = total.defined() ? (total + g) : g;
    }
    return total;
}

torch::Tensor Objective::hessian(torch::Tensor params)
{
    ObjectiveEvalContext ctx = makeContext(params);
    if (terms_.empty()) {
        throw std::logic_error(
            "Objective::hessian: no likelihood terms (construct with include_nll=true "
            "or call addTerm before evaluating)");
    }
    torch::Tensor total;
    for (const auto& entry : terms_) {
        TORCH_CHECK(entry.second->supportsHessian(), "Objective::hessian: term '",
                    entry.first, "' does not support Hessian");
        torch::Tensor h = entry.second->hessian(ctx);
        TORCH_CHECK(h.defined(), "Objective::hessian: term '", entry.first,
                    "' returned undefined tensor");
        TORCH_CHECK(h.scalar_type() == torch::kFloat64, "Objective::hessian: term '",
                    entry.first, "' returned ", h.scalar_type(),
                    " (expected float64)");
        TORCH_CHECK(h.dim() == 2 && h.size(0) == n_params_ && h.size(1) == n_params_,
                    "Objective::hessian: term '", entry.first,
                    "' must return shape [", n_params_, ", ", n_params_,
                    "], got ", h.sizes());
        TORCH_CHECK(h.device() == params.device(), "Objective::hessian: term '",
                    entry.first, "' returned tensor on ", h.device(),
                    " (expected ", params.device(), ")");
        h = h.detach();
        total = total.defined() ? (total + h) : h;
    }
    return total;
}

std::pair<torch::Tensor, torch::Tensor> Objective::valueAndGrad(torch::Tensor params)
{
    torch::Tensor v = value(params);
    torch::Tensor g = gradient(params);
    return {v, g};
}

ObjectiveEvaluation Objective::evaluate(torch::Tensor params, bool need_hessian)
{
    ObjectiveEvaluation out;
    out.value = value(params);
    out.gradient = gradient(params);
    if (need_hessian) out.hessian = hessian(params);
    return out;
}

}  // namespace ctpwa
