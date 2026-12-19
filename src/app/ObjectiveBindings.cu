// src/app/ObjectiveBindings.cu — Phase 4 Objective / LikelihoodTerm Python 绑定
//
// 注册：LikelihoodTerm / QuadraticPenaltyTerm / GaussianConstraintTerm /
//       ObjectiveEvaluation / Objective。
// analysis.getObjective 由 main.cu 在 analysis 类绑定上挂载
// analysis_get_objective（见 include/app/ObjectiveBindings.h 顶部接线说明）。
#include <ObjectiveBindings.h>

#include <Analysis.h>
#include <AnalysisObjective.h>

#include <torch/extension.h>
#include <torch/csrc/autograd/python_variable.h>

#include <pybind11/detail/init.h>
#include <pybind11/stl.h>

#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace {

bool is_str_or_bytes(const pybind11::object& obj)
{
    return pybind11::isinstance<pybind11::str>(obj) ||
           pybind11::isinstance<pybind11::bytes>(obj);
}

std::vector<int64_t> parse_indices(const pybind11::object& obj)
{
    if (obj.is_none()) {
        throw pybind11::type_error("indices must not be None");
    }
    if (THPVariable_Check(obj.ptr())) {
        torch::Tensor t = obj.cast<torch::Tensor>().detach();
        if (!torch::isIntegralType(t.scalar_type(), /*includeBool=*/false)) {
            throw pybind11::type_error("indices tensor must have an integer dtype");
        }
        t = t.to(torch::TensorOptions().dtype(torch::kInt64).device(torch::kCPU))
                 .contiguous();
        if (t.dim() == 0) return {t.item<int64_t>()};
        if (t.dim() != 1) {
            throw pybind11::value_error("indices tensor must be 0-D or 1-D");
        }
        std::vector<int64_t> out(static_cast<std::size_t>(t.numel()));
        const int64_t* p = t.data_ptr<int64_t>();
        for (std::size_t i = 0; i < out.size(); ++i) out[i] = p[i];
        return out;
    }
    if (is_str_or_bytes(obj)) {
        throw pybind11::type_error(
            "indices must be an int, a sequence of ints, or a 1-D integer tensor");
    }
    if (pybind11::hasattr(obj, "__iter__")) {
        pybind11::list items = pybind11::list(obj);
        std::vector<int64_t> out;
        out.reserve(static_cast<std::size_t>(pybind11::len(items)));
        for (pybind11::handle item : items) out.push_back(item.cast<int64_t>());
        return out;
    }
    return {pybind11::cast<int64_t>(obj)};
}

std::vector<double> parse_doubles(const pybind11::object& obj, const char* what)
{
    if (obj.is_none()) {
        throw pybind11::type_error(std::string(what) + " must not be None");
    }
    if (THPVariable_Check(obj.ptr())) {
        torch::Tensor t = obj.cast<torch::Tensor>()
                              .detach()
                              .to(torch::TensorOptions()
                                      .dtype(torch::kFloat64)
                                      .device(torch::kCPU))
                              .contiguous();
        if (t.dim() == 0) return {t.item<double>()};
        if (t.dim() != 1) {
            throw pybind11::value_error(std::string(what) +
                                        " tensor must be 0-D or 1-D");
        }
        std::vector<double> out(static_cast<std::size_t>(t.numel()));
        const double* p = t.data_ptr<double>();
        for (std::size_t i = 0; i < out.size(); ++i) out[i] = p[i];
        return out;
    }
    if (is_str_or_bytes(obj)) {
        throw pybind11::type_error(std::string(what) +
                                   " must be a number or a sequence of numbers");
    }
    if (pybind11::hasattr(obj, "__iter__")) {
        pybind11::list items = pybind11::list(obj);
        std::vector<double> out;
        out.reserve(static_cast<std::size_t>(pybind11::len(items)));
        for (pybind11::handle item : items) out.push_back(item.cast<double>());
        return out;
    }
    return {pybind11::cast<double>(obj)};
}

pybind11::object optional_tensor(const torch::Tensor& t)
{
    if (!t.defined()) return pybind11::none();
    return pybind11::cast(t);
}

// 注意：nvcc 13.x + torch 自带 pybind11 3.0.1 下，pybind11::init(factory lambda)
// 会触发 pybind11::detail::initimpl::factory 偏特化二义性（同一份代码 g++ 正常，
// nvcc 编译失败）。此处按 pybind11 factory::execute 的内部路径手工绑定 __init__：
// 用 is_new_style_constructor() + initimpl::construct<PyClass> 接管 holder，
// 保持 Python 签名/默认值/继承行为不变，同时兼容 g++ 与 nvcc 编译。
template <typename PyClass, typename T>
void finish_construct(pybind11::detail::value_and_holder& v_h,
                      std::shared_ptr<T> holder)
{
    pybind11::detail::initimpl::construct<PyClass>(
        v_h, std::move(holder), Py_TYPE(v_h.inst) != v_h.type->type);
}

}  // namespace

namespace ctpwa {

void bind_objective(pybind11::module_& m)
{
    // ---- 项基类 ----
    pybind11::class_<LikelihoodTerm, std::shared_ptr<LikelihoodTerm>>(m, "LikelihoodTerm")
        .def_property_readonly("name",
            [](const LikelihoodTerm& t) { return t.name(); },
            "项名（只读）")
        .def("__repr__", [](const LikelihoodTerm& t) {
            return "<ctpwa.LikelihoodTerm name='" + t.name() + "'>";
        });

    // ---- 二次惩罚项 ----
    using QuadraticClass =
        pybind11::class_<QuadraticPenaltyTerm, LikelihoodTerm,
                         std::shared_ptr<QuadraticPenaltyTerm>>;
    QuadraticClass quadratic_cls(m, "QuadraticPenaltyTerm");
    quadratic_cls
        .def("__init__",
             [](pybind11::detail::value_and_holder& v_h,
                pybind11::object indices, pybind11::object center,
                pybind11::object weight) {
                 auto holder = std::make_shared<QuadraticPenaltyTerm>(
                     parse_indices(indices),
                     parse_doubles(center, "center"),
                     parse_doubles(weight, "weight"));
                 finish_construct<QuadraticClass>(v_h, std::move(holder));
             },
             pybind11::detail::is_new_style_constructor(),
             pybind11::arg("indices"), pybind11::arg("center"),
             pybind11::arg("weight") = 1.0,
             "QuadraticPenaltyTerm(indices, center, weight=1.0): "
             "0.5 * sum_i weight_i * (params[idx_i] - center_i)^2；"
             "indices 为 Objective 全局参数下标（model 或 nuisance），"
             "center/weight 可为标量或逐项序列。")
        .def_property_readonly("indices",
            [](const QuadraticPenaltyTerm& t) { return t.indices(); })
        .def_property_readonly("center",
            [](const QuadraticPenaltyTerm& t) { return t.center(); })
        .def_property_readonly("weight",
            [](const QuadraticPenaltyTerm& t) { return t.weight(); });

    // ---- 高斯约束项 ----
    using GaussianClass =
        pybind11::class_<GaussianConstraintTerm, QuadraticPenaltyTerm,
                         std::shared_ptr<GaussianConstraintTerm>>;
    GaussianClass gaussian_cls(m, "GaussianConstraintTerm");
    gaussian_cls
        .def("__init__",
             [](pybind11::detail::value_and_holder& v_h,
                pybind11::object indices, pybind11::object mean,
                pybind11::object sigma) {
                 auto holder = std::make_shared<GaussianConstraintTerm>(
                     parse_indices(indices),
                     parse_doubles(mean, "mean"),
                     parse_doubles(sigma, "sigma"));
                 finish_construct<GaussianClass>(v_h, std::move(holder));
             },
             pybind11::detail::is_new_style_constructor(),
             pybind11::arg("indices"), pybind11::arg("mean"), pybind11::arg("sigma"),
             "GaussianConstraintTerm(indices, mean, sigma): "
             "0.5 * sum_i ((params[idx_i] - mean_i) / sigma_i)^2 (sigma>0)；"
             "等价于 weight_i = 1/sigma_i^2 的 QuadraticPenaltyTerm。")
        .def_property_readonly("mean",
            [](const GaussianConstraintTerm& t) { return t.mean(); })
        .def_property_readonly("sigma",
            [](const GaussianConstraintTerm& t) { return t.sigma(); });

    // ---- evaluate() 返回对象：同时支持属性与 dict 风格访问 ----
    pybind11::class_<ObjectiveEvaluation>(m, "ObjectiveEvaluation")
        .def_property_readonly("value",
            [](const ObjectiveEvaluation& e) { return optional_tensor(e.value); })
        .def_property_readonly("gradient",
            [](const ObjectiveEvaluation& e) { return optional_tensor(e.gradient); })
        .def_property_readonly("hessian",
            [](const ObjectiveEvaluation& e) { return optional_tensor(e.hessian); })
        .def("__getitem__",
             [](const ObjectiveEvaluation& e, const std::string& key) -> pybind11::object {
                 if (key == "value") return optional_tensor(e.value);
                 if (key == "gradient") return optional_tensor(e.gradient);
                 if (key == "hessian") return optional_tensor(e.hessian);
                 PyErr_SetString(
                     PyExc_KeyError,
                     ("ObjectiveEvaluation has no key '" + key + "'").c_str());
                 throw pybind11::error_already_set();
             },
             pybind11::arg("key"))
        .def("keys", [](const ObjectiveEvaluation&) {
            return std::vector<std::string>{"value", "gradient", "hessian"};
        })
        .def("__contains__",
             [](const ObjectiveEvaluation&, const std::string& key) {
                 return key == "value" || key == "gradient" || key == "hessian";
             })
        .def("to_dict", [](const ObjectiveEvaluation& e) {
            pybind11::dict d;
            d["value"] = optional_tensor(e.value);
            d["gradient"] = optional_tensor(e.gradient);
            d["hessian"] = optional_tensor(e.hessian);
            return d;
        })
        .def("__repr__", [](const ObjectiveEvaluation& e) {
            return std::string("ObjectiveEvaluation(hasHessian=") +
                   (e.hasHessian() ? "True" : "False") + ")";
        });

    // ---- Objective ----
    using ObjectiveClass = pybind11::class_<Objective, std::shared_ptr<Objective>>;
    ObjectiveClass objective_cls(m, "Objective");
    objective_cls
        .def("__init__",
             [](pybind11::detail::value_and_holder& v_h, analysis& a,
                std::vector<std::string> nuisance_names, bool include_nll) {
                 auto holder = analysis_get_objective(
                     a, std::move(nuisance_names), include_nll);
                 finish_construct<ObjectiveClass>(v_h, std::move(holder));
             },
             pybind11::detail::is_new_style_constructor(),
             pybind11::arg("analysis"),
             pybind11::arg("nuisance_names") = std::vector<std::string>{},
             pybind11::arg("include_nll") = true,
             // AnalysisModelBackend 对 analysis 是非 owning 指针；Python 侧让新建
             // Objective(self=1) 持有 analysis 参数(2) 的引用，避免 Objective 比
             // analysis 活得久时出现悬空指针（new-style ctor 的索引约定：1=self,
             // 2=第一个用户参数 analysis）。analysis.getObjective 侧由 main.cu
             // 的 .def(..., keep_alive<0, 1>()) 对称保证。
             pybind11::keep_alive<1, 2>(),
             "Objective(analysis, nuisance_names=[], include_nll=True): "
             "统一拟合目标；默认含 NLL 项，nuisance_names 只扩展 Objective 参数布局"
             "（不进入 DecayInfo/ParameterPlan）。")
        .def_property_readonly("nParams", &Objective::nParams)
        .def_property_readonly("nModelParams", &Objective::nModelParams)
        .def_property_readonly("nNuisanceParams", &Objective::nNuisanceParams)
        .def_property_readonly("nVector", &Objective::nVector)
        .def_property_readonly("nTheta", &Objective::nTheta)
        .def_property_readonly("paramNames", &Objective::paramNames)
        .def_property_readonly("termNames", &Objective::termNames)
        .def_property_readonly("nuisanceNames", &Objective::nuisanceNames)
        .def_property_readonly("hasNll", &Objective::hasNll)
        .def("addTerm",
             [](Objective& o, std::shared_ptr<LikelihoodTerm> term,
                const std::string& name) {
                 if (name.empty()) o.addTerm(std::move(term));
                 else o.addTerm(std::move(term), name);
             },
             pybind11::arg("term"), pybind11::arg("name") = "",
             "addTerm(term, name=''): 追加一个 LikelihoodTerm（name 为空时用 term.name，"
             "并自动避免重名；显式重名报错）。")
        .def("addGaussianConstraint",
             [](Objective& o, pybind11::object indices, pybind11::object mean,
                pybind11::object sigma, const std::string& name) {
                 auto term = std::make_shared<GaussianConstraintTerm>(
                     parse_indices(indices), parse_doubles(mean, "mean"),
                     parse_doubles(sigma, "sigma"));
                 if (name.empty()) o.addTerm(std::move(term));
                 else o.addTerm(std::move(term), name);
             },
             pybind11::arg("indices"), pybind11::arg("mean"),
             pybind11::arg("sigma"), pybind11::arg("name") = "",
             "addGaussianConstraint(indices, mean, sigma, name=''): "
             "追加高斯约束项 0.5*sum((p[idx]-mean)/sigma)^2。")
        .def("addQuadraticPenalty",
             [](Objective& o, pybind11::object indices, pybind11::object center,
                pybind11::object weight, const std::string& name) {
                 auto term = std::make_shared<QuadraticPenaltyTerm>(
                     parse_indices(indices), parse_doubles(center, "center"),
                     parse_doubles(weight, "weight"));
                 if (name.empty()) o.addTerm(std::move(term));
                 else o.addTerm(std::move(term), name);
             },
             pybind11::arg("indices"), pybind11::arg("center"),
             pybind11::arg("weight") = 1.0, pybind11::arg("name") = "",
             "addQuadraticPenalty(indices, center, weight=1.0, name=''): "
             "追加二次惩罚项 0.5*sum_i weight_i*(p[idx_i]-center_i)^2。")
        .def("removeTerm",
             [](Objective& o, const std::string& name) { o.removeTerm(name); },
             pybind11::arg("name"),
             "removeTerm(name): 移除指定名字的 term；不存在时报错。")
        .def("clearTerms", &Objective::clearTerms,
             "clearTerms(): 清空全部 term（含基础 NLL 项）。")
        .def("value", &Objective::value, pybind11::arg("params"),
             "value(params): 标量目标值（保持可微 torch 图）。")
        // 注意：AnalysisModelBackend::gradient 内部调用 C++ torch::autograd::grad，
        // 该路径要求调用方释放 GIL（valueAndGrad/evaluate 内部也走 gradient；
        // hessian 同类重计算一并释放）。value 不释放以保持 autograd 图/回调安全。
        .def("gradient",
             [](Objective& o, torch::Tensor params) {
                 pybind11::gil_scoped_release no_gil;
                 return o.gradient(std::move(params));
             },
             pybind11::arg("params"),
             "gradient(params): 目标对完整 params 的梯度 [nParams]。")
        .def("hessian",
             [](Objective& o, torch::Tensor params) {
                 pybind11::gil_scoped_release no_gil;
                 return o.hessian(std::move(params));
             },
             pybind11::arg("params"),
             "hessian(params): 目标对完整 params 的 Hessian [nParams, nParams]。")
        .def("valueAndGrad",
             [](Objective& o, torch::Tensor params) {
                 pybind11::gil_scoped_release no_gil;
                 return o.valueAndGrad(std::move(params));
             },
             pybind11::arg("params"),
             "valueAndGrad(params): 返回 (value, gradient)。")
        .def("evaluate",
             [](Objective& o, torch::Tensor params, bool need_hessian) {
                 pybind11::gil_scoped_release no_gil;
                 return o.evaluate(std::move(params), need_hessian);
             },
             pybind11::arg("params"), pybind11::arg("need_hessian") = true,
             "evaluate(params, need_hessian=True): 返回 ObjectiveEvaluation"
             "（value/gradient/hessian；need_hessian=False 时 hessian=None）。")
        .def("__repr__", [](const Objective& o) {
            std::string s = "<ctpwa.Objective nParams=" + std::to_string(o.nParams()) +
                            " nModelParams=" + std::to_string(o.nModelParams()) +
                            " nNuisanceParams=" + std::to_string(o.nNuisanceParams()) +
                            " terms=[";
            const auto names = o.termNames();
            for (std::size_t i = 0; i < names.size(); ++i) {
                if (i) s += ", ";
                s += names[i];
            }
            s += "]>";
            return s;
        });
}

}  // namespace ctpwa
