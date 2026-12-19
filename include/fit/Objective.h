// include/fit/Objective.h — 纯 fit 层拟合目标 / 似然项接口（Phase 4 / G4）
//
// 本文件只定义"目标参数"上的标量目标及其一/二阶导数，不涉及配置解析、物理模型
// 展开、四动量求值或设备资源管理；振幅求值与振幅参数导数属于上层求值模块，不在
// 本接口中暴露。
//
// 参数布局与约定
// --------------
//   * params: 一维 float64 张量，布局为
//         [ model params (2*nVector + nTheta) | nuisance params ]
//     位于后端设备（由 ModelObjectiveBackend::device() 声明）。
//   * 目标参数名字 = 模型参数名（ModelObjectiveBackend::paramNames，长度必须等于
//     nModelParams，与 [Re, Im, θ] 布局一一对应）+ nuisance 名字；完整 paramNames
//     长度等于 nParams。统计 nuisance 参数只存在于 Objective 的参数布局，不进入
//     静态模型 / 参数计划。
//   * value() 返回标量张量，并保持对 params 的可微 torch 图，供拟合器闭包直接
//     backward；gradient()/hessian() 返回解析/后端求导结果。
//   * 合成项（二次惩罚、高斯约束）可任意增删/替换，不触发上游模型或求值层重建。
#pragma once

#include <torch/extension.h>

#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace ctpwa {

// ---------------------------------------------------------------------------
// 求值上下文：把完整 params 切分为模型参数与 nuisance 参数（视图，不复制数据）。
// ---------------------------------------------------------------------------
struct ObjectiveEvalContext {
    const torch::Tensor* params = nullptr;
    int n_model_params = 0;
    int n_nuisance_params = 0;
    int n_vector = 0;
    int n_theta = 0;

    int nParams() const { return n_model_params + n_nuisance_params; }
    bool hasNuisance() const { return n_nuisance_params > 0; }

    // params[0, n_model_params)
    torch::Tensor modelParams() const;
    // params[n_model_params, n_model_params + n_nuisance_params)
    torch::Tensor nuisanceParams() const;
    // params[begin, end)
    torch::Tensor paramsSlice(int64_t begin, int64_t end) const;
};

// ---------------------------------------------------------------------------
// 似然项基类：value 可为可微 torch 图；gradient/hessian 为目标参数导数。
// ---------------------------------------------------------------------------
class LikelihoodTerm {
public:
    virtual ~LikelihoodTerm() = default;

    virtual std::string name() const = 0;
    virtual torch::Tensor value(const ObjectiveEvalContext& ctx) = 0;
    virtual torch::Tensor gradient(const ObjectiveEvalContext& ctx) = 0;
    virtual torch::Tensor hessian(const ObjectiveEvalContext& ctx) = 0;
    virtual bool supportsHessian() const { return true; }
};

// ---------------------------------------------------------------------------
// 模型目标后端：只暴露目标参数 NLL/梯度/Hessian；不暴露振幅参数导数。
// ---------------------------------------------------------------------------
class ModelObjectiveBackend {
public:
    virtual ~ModelObjectiveBackend() = default;

    virtual int nModelParams() const = 0;
    virtual int nVector() const = 0;
    virtual int nTheta() const = 0;
    virtual std::vector<std::string> paramNames() const = 0;

    virtual torch::Tensor value(const torch::Tensor& model_params) = 0;
    virtual torch::Tensor gradient(const torch::Tensor& model_params) = 0;
    virtual torch::Tensor hessian(const torch::Tensor& model_params) = 0;

    // 目标参数必须位于该设备上；默认 CPU，GPU 后端覆盖。
    virtual torch::Device device() const { return torch::Device(torch::kCPU); }
};

// ---------------------------------------------------------------------------
// 基础 NLL 项：调用 ModelObjectiveBackend；对 nuisance 维补零。
// ---------------------------------------------------------------------------
class NLLTerm : public LikelihoodTerm {
public:
    explicit NLLTerm(std::shared_ptr<ModelObjectiveBackend> backend);

    std::string name() const override { return "nll"; }
    torch::Tensor value(const ObjectiveEvalContext& ctx) override;
    torch::Tensor gradient(const ObjectiveEvalContext& ctx) override;
    torch::Tensor hessian(const ObjectiveEvalContext& ctx) override;

    const std::shared_ptr<ModelObjectiveBackend>& backend() const { return backend_; }

private:
    std::shared_ptr<ModelObjectiveBackend> backend_;
};

// ---------------------------------------------------------------------------
// 二次惩罚项: 0.5 * sum_i weight_i * (p[idx_i] - center_i)^2
//   * indices 为全局目标参数下标（可为 model 或 nuisance）；
//   * center / weight 可为标量（长度 1 广播）或逐项序列；weight 省略时全 1；
//   * value 用可微 torch 运算；gradient/hessian 解析给出。
// ---------------------------------------------------------------------------
class QuadraticPenaltyTerm : public LikelihoodTerm {
public:
    QuadraticPenaltyTerm(std::vector<int64_t> indices,
                         std::vector<double> center,
                         std::vector<double> weight = {});
    QuadraticPenaltyTerm(std::vector<int64_t> indices, double center, double weight = 1.0);

    std::string name() const override { return "quadratic"; }
    torch::Tensor value(const ObjectiveEvalContext& ctx) override;
    torch::Tensor gradient(const ObjectiveEvalContext& ctx) override;
    torch::Tensor hessian(const ObjectiveEvalContext& ctx) override;

    const std::vector<int64_t>& indices() const { return indices_; }
    const std::vector<double>& center() const { return center_; }
    const std::vector<double>& weight() const { return weight_; }

protected:
    void validateAgainst(const ObjectiveEvalContext& ctx) const;
    torch::Tensor indexTensor(const torch::TensorOptions& opts) const;
    torch::Tensor broadcastTensor(const std::vector<double>& values,
                                  const torch::TensorOptions& opts) const;

    std::vector<int64_t> indices_;
    std::vector<double> center_;
    std::vector<double> weight_;
};

// ---------------------------------------------------------------------------
// 高斯约束项: 0.5 * sum_i ((p[idx_i] - mean_i) / sigma_i)^2  (sigma_i > 0)
// 等价于 QuadraticPenaltyTerm(weight_i = 1 / sigma_i^2)。
// ---------------------------------------------------------------------------
class GaussianConstraintTerm : public QuadraticPenaltyTerm {
public:
    GaussianConstraintTerm(std::vector<int64_t> indices,
                           std::vector<double> mean,
                           std::vector<double> sigma);
    GaussianConstraintTerm(std::vector<int64_t> indices, double mean, double sigma);

    std::string name() const override { return "gaussian"; }

    const std::vector<double>& mean() const { return mean_; }
    const std::vector<double>& sigma() const { return sigma_; }

private:
    std::vector<double> mean_;
    std::vector<double> sigma_;
};

// ---------------------------------------------------------------------------
// evaluate() 的返回结构：hessian 未计算时保持 undefined。
// ---------------------------------------------------------------------------
struct ObjectiveEvaluation {
    torch::Tensor value;
    torch::Tensor gradient;
    torch::Tensor hessian;

    bool hasHessian() const { return hessian.defined(); }
};

// ---------------------------------------------------------------------------
// Objective：按插入顺序累加所有 LikelihoodTerm，统一提供 value/gradient/hessian。
//   * 构造时 include_nll=true 会先加入名为 "nll" 的基础项；
//   * nuisance_names 只扩展目标参数布局（长度 nModelParams + nNuisanceParams），
//     不改变后端/静态模型；
//   * 参数校验在每次求值时显式进行（dtype/device/长度）；
//   * 无任何 term 时 value/gradient/hessian 显式报错。
// ---------------------------------------------------------------------------
class Objective {
public:
    Objective(std::shared_ptr<ModelObjectiveBackend> backend,
              std::vector<std::string> nuisance_names = {},
              bool include_nll = true);

    // 增删/清空 term。name 为空时使用 term->name()，重名会自动加 _2/_3 后缀；
    // 显式指定重名或删除不存在的 term 会显式报错。
    void addTerm(std::shared_ptr<LikelihoodTerm> term, std::string name = "");
    void removeTerm(const std::string& name);
    void clearTerms();

    // ---- 只读元信息 ----
    int nParams() const { return n_params_; }
    int nModelParams() const { return n_model_params_; }
    int nNuisanceParams() const { return n_nuisance_params_; }
    int nVector() const { return n_vector_; }
    int nTheta() const { return n_theta_; }
    std::vector<std::string> paramNames() const { return param_names_; }
    std::vector<std::string> termNames() const;
    std::vector<std::string> nuisanceNames() const { return nuisance_names_; }
    bool hasNll() const;

    // ---- 求值 ----
    // value: 标量、可微；gradient: [nParams]；hessian: [nParams, nParams]。
    torch::Tensor value(torch::Tensor params);
    torch::Tensor gradient(torch::Tensor params);
    torch::Tensor hessian(torch::Tensor params);
    // 返回 {value, gradient}；value 保留可微图，gradient 已 detach。
    std::pair<torch::Tensor, torch::Tensor> valueAndGrad(torch::Tensor params);
    // 一次求值；need_hessian=false 时 out.hessian 未定义。
    ObjectiveEvaluation evaluate(torch::Tensor params, bool need_hessian = true);

    const std::shared_ptr<ModelObjectiveBackend>& backend() const { return backend_; }

private:
    ObjectiveEvalContext makeContext(const torch::Tensor& params) const;
    int findTermIndex(const std::string& name) const;

    std::shared_ptr<ModelObjectiveBackend> backend_;
    std::vector<std::string> nuisance_names_;
    std::vector<std::string> model_param_names_;
    std::vector<std::string> param_names_;
    // (name, term) 按插入顺序保存。
    std::vector<std::pair<std::string, std::shared_ptr<LikelihoodTerm>>> terms_;
    // 基础 NLL 项的强引用：用于 hasNll() 的身份判定（clearTerms 后仍安全）。
    std::shared_ptr<LikelihoodTerm> nll_term_;
    int n_model_params_ = 0;
    int n_nuisance_params_ = 0;
    int n_vector_ = 0;
    int n_theta_ = 0;
    int n_params_ = 0;
};

}  // namespace ctpwa
