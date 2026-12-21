// include/app/AnalysisObjective.h — analysis 的 Objective 后端适配器（Phase 4 / G4）
//
// 只把 analysis 已有的目标级接口（getNLL / autograd / getHessian）适配为
// ModelObjectiveBackend；不做模型展开、不构建/替换求值层、不缓存全局 Objective。
// 统计 nuisance 参数只属于 Objective 的参数布局，不进入静态模型/参数计划。
#pragma once

#include <Objective.h>

#include <memory>
#include <string>
#include <vector>

class analysis;

namespace ctpwa {

// 非 owning 适配器：analysis 生命周期由调用方保证（每次 analysis_get_objective
// 新建一个 Objective/适配器，共享同一 analysis）。
class AnalysisModelBackend : public ModelObjectiveBackend {
public:
    explicit AnalysisModelBackend(analysis* ana);

    int nModelParams() const override;
    int nVector() const override;
    int nTheta() const override;
    // 完整目标参数布局名（长度 == nModelParams）：目标参数布局为
    // [全部 Re | 全部 Im | θ] = [Re_0..Re_{n-1}, Im_0..Im_{n-1}, θ...]，
    // 不是逐耦合交错的 [Re0, Im0, Re1, Im1, ...]。
    // analysis.getParamNames() 若按「复耦合名 + θ 名」返回（nVector+nTheta），
    // 则展开为 Re(raw[0..n-1]) + Im(raw[0..n-1]) + raw[nVector..]；
    // 若已是 nModelParams 则直接返回；其它长度显式报错。
    std::vector<std::string> paramNames() const override;
    torch::Device device() const override;

    // value: 直接调用 analysis.getNLL(model_params)，保持 model_params 的 autograd 图。
    torch::Tensor value(const torch::Tensor& model_params) override;
    // gradient: 对 model_params 做 autograd（内部 detach+clone+requires_grad，不污染
    // 调用方图）；数值与 analysis.getNLL 的 autograd 梯度一致。
    torch::Tensor gradient(const torch::Tensor& model_params) override;
    // hessian: 直接调用 analysis.getHessian(model_params)。
    torch::Tensor hessian(const torch::Tensor& model_params) override;

    analysis* analysisPtr() const { return ana_; }

private:
    analysis* ana_ = nullptr;
};

}  // namespace ctpwa

// 独立自由函数（不向 Analysis.h 加成员、不缓存全局 Objective）：
//   * 默认 nuisance_names 为空、include_nll=true（等价于现有 NLL 目标）；
//   * nuisance_names 只扩展 Objective 的参数布局（model params + nuisance params），
//     不修改静态模型 / 参数计划 / getParamNames；
//   * 每次调用返回新的 Objective，共享同一 analysis。
//   * 生命周期：AnalysisModelBackend 只持有非 owning 的 analysis*；Python 绑定的
//     Objective 构造与 analysis.getObjective 使用 pybind11::keep_alive 让 Objective
//     持有 analysis 存活；C++ 调用方必须自行保证 analysis 生命周期覆盖 Objective。
std::shared_ptr<ctpwa::Objective> analysis_get_objective(
    analysis& a,
    std::vector<std::string> nuisance_names = {},
    bool include_nll = true);
