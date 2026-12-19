// src/app/AnalysisObjective.cu — analysis 的 Objective 后端适配器（Phase 4 / G4）
//
// 只把 analysis 现有的目标级接口（getNLL / autograd / getHessian）包成
// ModelObjectiveBackend；不做模型展开、不构建/替换求值层、不缓存全局 Objective。
#include <AnalysisObjective.h>

#include <Analysis.h>
#include <BackendHelpers.h>

#include <torch/autograd.h>

#include <stdexcept>
#include <utility>
#include <vector>

namespace ctpwa {

namespace {

void check_model_params(const analysis& ana, const torch::Tensor& model_params,
                        const torch::Device& expected_device, const char* where)
{
    const int n_model = ana.getNParams();
    TORCH_CHECK(model_params.defined(), where, ": model_params must be defined");
    TORCH_CHECK(model_params.scalar_type() == torch::kFloat64, where,
                ": model_params must be float64, got ", model_params.scalar_type());
    TORCH_CHECK(model_params.dim() == 1, where,
                ": model_params must be 1-D, got dim=", model_params.dim());
    TORCH_CHECK(model_params.numel() == n_model, where,
                ": model_params size mismatch: got ", model_params.numel(),
                ", expected ", n_model);
    TORCH_CHECK(model_params.device() == expected_device, where,
                ": model_params must be on backend device ", expected_device,
                ", got ", model_params.device());
}

}  // namespace

AnalysisModelBackend::AnalysisModelBackend(analysis* ana) : ana_(ana)
{
    TORCH_CHECK(ana_ != nullptr,
                "AnalysisModelBackend: analysis pointer must not be null");
}

int AnalysisModelBackend::nModelParams() const
{
    TORCH_CHECK(ana_ != nullptr, "AnalysisModelBackend: analysis pointer is null");
    return ana_->getNParams();
}

int AnalysisModelBackend::nVector() const
{
    TORCH_CHECK(ana_ != nullptr, "AnalysisModelBackend: analysis pointer is null");
    return ana_->getNVector();
}

int AnalysisModelBackend::nTheta() const
{
    TORCH_CHECK(ana_ != nullptr, "AnalysisModelBackend: analysis pointer is null");
    return ana_->getNFreeTheta();
}

std::vector<std::string> AnalysisModelBackend::paramNames() const
{
    TORCH_CHECK(ana_ != nullptr, "AnalysisModelBackend: analysis pointer is null");
    // ana.getParamNames() 的公共约定是「每个自由复耦合 1 个名字 + 每个自由 θ 1 个
    // 名字」，长度为 nVector+nTheta；而 Objective 目标参数布局是
    // [全部 Re | 全部 Im | θ] = [Re_0..Re_{n-1}, Im_0..Im_{n-1}, θ...]，
    // 长度为 2*nVector+nTheta（不是逐耦合交错的 [Re0, Im0, Re1, Im1, ...]）。
    // 这里按真实布局展开完整名字（不改变 analysis.getParamNames() 的公共行为）：
    //   Re(raw[0]), ..., Re(raw[nVector-1]),
    //   Im(raw[0]), ..., Im(raw[nVector-1]),
    //   raw[nVector], ..., raw[nVector+nTheta-1]
    // 若后端已经返回完整布局（长度 == nModelParams），则直接使用。
    const std::vector<std::string> raw = ana_->getParamNames();
    const int n_vector = ana_->getNVector();
    const int n_theta = ana_->getNFreeTheta();
    const int n_model = ana_->getNParams();
    if (static_cast<int>(raw.size()) == n_model) return raw;
    if (static_cast<int>(raw.size()) != n_vector + n_theta) {
        throw std::logic_error(
            "AnalysisModelBackend::paramNames: analysis.getParamNames() returned " +
            std::to_string(raw.size()) + " names; expected nVector+nTheta=" +
            std::to_string(n_vector + n_theta) + " or nModelParams=" +
            std::to_string(n_model));
    }
    std::vector<std::string> full;
    full.reserve(static_cast<std::size_t>(n_model));
    for (int i = 0; i < n_vector; ++i) {
        full.push_back("Re(" + raw[static_cast<std::size_t>(i)] + ")");
    }
    for (int i = 0; i < n_vector; ++i) {
        full.push_back("Im(" + raw[static_cast<std::size_t>(i)] + ")");
    }
    for (int i = n_vector; i < n_vector + n_theta; ++i) {
        full.push_back(raw[static_cast<std::size_t>(i)]);
    }
    TORCH_CHECK(static_cast<int>(full.size()) == n_model,
                "AnalysisModelBackend::paramNames: expanded name count ",
                full.size(), " != nModelParams ", n_model);
    return full;
}

torch::Device AnalysisModelBackend::device() const
{
    TORCH_CHECK(ana_ != nullptr, "AnalysisModelBackend: analysis pointer is null");
    int primary = 0;
    const int p = ana_->getParams().primaryDevice();
    if (p >= 0) primary = p;
    return ctpwa_dev(primary);
}

torch::Tensor AnalysisModelBackend::value(const torch::Tensor& model_params)
{
    TORCH_CHECK(ana_ != nullptr, "AnalysisModelBackend::value: analysis pointer is null");
    const torch::Device expected = device();
    check_model_params(*ana_, model_params, expected, "AnalysisModelBackend::value");
    // 保留 model_params 的 autograd 图（调用方可能在完整 params 上 backward）。
    return ana_->getNLL(model_params.contiguous());
}

torch::Tensor AnalysisModelBackend::gradient(const torch::Tensor& model_params)
{
    TORCH_CHECK(ana_ != nullptr, "AnalysisModelBackend::gradient: analysis pointer is null");
    const torch::Device expected = device();
    check_model_params(*ana_, model_params, expected, "AnalysisModelBackend::gradient");
    // 独立叶子张量：不污染调用方图，也不要求调用方传入 requires_grad。
    torch::Tensor p = model_params.detach().contiguous().clone().requires_grad_(true);
    torch::Tensor nll = ana_->getNLL(p);
    TORCH_CHECK(nll.defined(), "AnalysisModelBackend::gradient: getNLL returned undefined");
    TORCH_CHECK(nll.requires_grad(), "AnalysisModelBackend::gradient: NLL did not require grad");
    auto grads = torch::autograd::grad(
        {nll}, {p},
        /*grad_outputs=*/{},
        /*retain_graph=*/false,
        /*create_graph=*/false,
        /*allow_unused=*/true);
    TORCH_CHECK(!grads.empty() && grads[0].defined(),
                "AnalysisModelBackend::gradient: autograd returned no gradient");
    return grads[0].detach();
}

torch::Tensor AnalysisModelBackend::hessian(const torch::Tensor& model_params)
{
    TORCH_CHECK(ana_ != nullptr, "AnalysisModelBackend::hessian: analysis pointer is null");
    const torch::Device expected = device();
    check_model_params(*ana_, model_params, expected, "AnalysisModelBackend::hessian");
    torch::Tensor h = ana_->getHessian(model_params.detach().contiguous());
    const int n_model = ana_->getNParams();
    TORCH_CHECK(h.defined(), "AnalysisModelBackend::hessian: getHessian returned undefined");
    TORCH_CHECK(h.scalar_type() == torch::kFloat64,
                "AnalysisModelBackend::hessian: expected float64, got ", h.scalar_type());
    TORCH_CHECK(h.dim() == 2 && h.size(0) == n_model && h.size(1) == n_model,
                "AnalysisModelBackend::hessian: expected shape [", n_model, ", ",
                n_model, "], got ", h.sizes());
    TORCH_CHECK(h.device() == expected,
                "AnalysisModelBackend::hessian: Hessian on ", h.device(),
                ", expected ", expected);
    return h;
}

}  // namespace ctpwa

std::shared_ptr<ctpwa::Objective> analysis_get_objective(
    analysis& a,
    std::vector<std::string> nuisance_names,
    bool include_nll)
{
    auto backend = std::make_shared<ctpwa::AnalysisModelBackend>(&a);
    return std::make_shared<ctpwa::Objective>(
        std::move(backend), std::move(nuisance_names), include_nll);
}
