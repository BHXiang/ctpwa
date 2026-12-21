// include/app/ObjectiveBindings.h — Phase 4 Objective / LikelihoodTerm Python 绑定
//
// 接线约定（由 main.cu / setup.py 统一完成）：
//   1. setup.py 的 SOURCES_CORE 增加：
//        src/fit/Objective.cu
//        src/app/AnalysisObjective.cu
//        src/app/ObjectiveBindings.cu
//   2. src/app/main.cu 增加 `#include <ObjectiveBindings.h>`；
//      在 analysis 类绑定上挂 `getObjective`（或在类绑定链末尾加 .def）：
//        .def("getObjective", &analysis_get_objective,
//             pybind11::arg("nuisance_names") = std::vector<std::string>{},
//             pybind11::arg("include_nll") = true,
//             "返回统一拟合目标 Objective；nuisance 只属于 Objective 参数布局。")
//   3. 在 bind_ctpwa(m) 末尾（analysis 类已注册之后）调用：
//        ctpwa::bind_objective(m);
//      bind_objective 注册 LikelihoodTerm / QuadraticPenaltyTerm /
//      GaussianConstraintTerm / ObjectiveEvaluation / Objective（含
//      Objective(analysis, nuisance_names=[], include_nll=True) 构造）。
#pragma once

#include <pybind11/pybind11.h>

#include <AnalysisObjective.h>

namespace ctpwa {

// 注册 Phase 4 Python 类型：LikelihoodTerm / QuadraticPenaltyTerm /
// GaussianConstraintTerm / ObjectiveEvaluation / Objective。
// 必须在 analysis 类型已注册之后调用。
void bind_objective(pybind11::module_& m);

}  // namespace ctpwa
