// src/io/ToyMCBindings.cu — 见 include/io/ToyMCBindings.h
//
// Phase 3 / G3 Python 绑定：PhaseSpaceBatch / PhaseSpaceSource /
// GenbodPhaseSpaceSource / TGenPhaseSpaceSource / ToyMC / 模块级 writeMC。
// 由 main.cu 在既有类型（DecayInfo/ParameterPlan/RuntimeSpec/...）注册之后调用
// bind_toymc(m)。不覆盖 analysis.generateMC / analysis.writeMC。
#include <ToyMCBindings.h>

#include <EventWriter.h>
#include <GPUBatchSampler.h>
#include <Info.cuh>
#include <ParameterPlan.cuh>
#include <PhaseSpace.cuh>
#include <PhaseSpaceSource.h>
#include <TGenPhaseSpaceSource.h>
#include <ToyMCBatchPlan.h>
#include <ToyMC.h>
#include <runtime/Runtime.h>

#include <torch/extension.h>
#include <torch/csrc/autograd/python_variable.h>

#include <pybind11/stl.h>

#include <cstring>
#include <optional>
#include <string>
#include <vector>

namespace {

// ---------------------------------------------------------------------------
// Python 参数转换
// ---------------------------------------------------------------------------
torch::Tensor vectorToCpuTensor(const std::vector<double>& v)
{
    auto opts = torch::TensorOptions().dtype(torch::kFloat64).device(torch::kCPU);
    torch::Tensor t = torch::empty({ static_cast<int64_t>(v.size()) }, opts);
    if (!v.empty())
        std::memcpy(t.data_ptr<double>(), v.data(), v.size() * sizeof(double));
    return t;
}

torch::Tensor momentaToCpuTensor(const ctpwa::MomentaBatch& m)
{
    auto opts = torch::TensorOptions().dtype(torch::kFloat64).device(torch::kCPU);
    torch::Tensor t = torch::empty({ m.n_events, m.n_final, 4 }, opts);
    if (m.n_events > 0 && m.n_final > 0)
        std::memcpy(t.data_ptr<double>(), m.data.data(),
            m.data.size() * sizeof(double));
    return t;
}

// 接受 CPU float64 [N,n_final,4] 或嵌套 list [[[...]]]
ctpwa::MomentaBatch toMomentaBatch(pybind11::object obj, const char* who)
{
    ctpwa::MomentaBatch out;
    if (THPVariable_Check(obj.ptr())) {
        auto t = obj.cast<torch::Tensor>();
        TORCH_CHECK(t.device().is_cpu(), who, ": momenta must be a CPU tensor");
        TORCH_CHECK(t.scalar_type() == torch::kFloat64,
            who, ": momenta must be float64");
        TORCH_CHECK(t.dim() == 3 && t.size(2) == 4,
            who, ": momenta must have shape [N, n_final, 4]");
        auto tc = t.contiguous();
        out.n_events = static_cast<int>(tc.size(0));
        out.n_final = static_cast<int>(tc.size(1));
        const double* p = tc.data_ptr<double>();
        out.data.assign(p, p + tc.numel());
        return out;
    }
    std::vector<std::vector<std::vector<double>>> rows;
    try {
        rows = obj.cast<std::vector<std::vector<std::vector<double>>>>();
    } catch (const pybind11::cast_error&) {
        throw pybind11::type_error(
            std::string(who) +
            ": momenta must be a CPU float64 tensor [N, n_final, 4] or "
            "nested list");
    }
    out.n_events = static_cast<int>(rows.size());
    if (!rows.empty()) {
        out.n_final = static_cast<int>(rows[0].size());
        for (const auto& ev : rows) {
            if (static_cast<int>(ev.size()) != out.n_final)
                throw std::invalid_argument(std::string(who) +
                    ": momenta nested list is ragged");
            for (const auto& p : ev) {
                if (p.size() != 4)
                    throw std::invalid_argument(std::string(who) +
                        ": each particle must have 4 components (E,px,py,pz)");
                out.data.insert(out.data.end(), p.begin(), p.end());
            }
        }
    }
    return out;
}

// 接受 CPU 或后端设备上的 float64 1-D tensor（统一转 CPU），或 1-D list。
std::vector<double> toParamVector(pybind11::object obj, const char* who)
{
    if (THPVariable_Check(obj.ptr())) {
        auto t = obj.cast<torch::Tensor>();
        TORCH_CHECK(t.scalar_type() == torch::kFloat64,
            who, ": params must be float64");
        TORCH_CHECK(t.dim() == 1, who, ": params must be 1-D");
        auto tc = t.detach().to(torch::kCPU).contiguous();
        const double* p = tc.data_ptr<double>();
        return std::vector<double>(p, p + tc.numel());
    }
    try {
        return obj.cast<std::vector<double>>();
    } catch (const pybind11::cast_error&) {
        throw pybind11::type_error(
            std::string(who) + ": params must be a 1-D float64 tensor or list");
    }
}

std::optional<uint64_t> parseSeedOptional(pybind11::object seed, const char* who)
{
    if (seed.is_none()) return std::nullopt;
    if (!pybind11::isinstance<pybind11::int_>(seed) &&
        !pybind11::isinstance<pybind11::float_>(seed))
        throw pybind11::type_error(
            std::string(who) + ": seed must be None or a non-negative integer");
    const long long s = seed.cast<long long>();
    if (s < 0)
        throw std::invalid_argument(
            std::string(who) + ": seed must be >= 0 (got " + std::to_string(s) +
            ")");
    return static_cast<uint64_t>(s);
}

std::optional<double> parseOptionalDouble(pybind11::object obj, const char* who)
{
    if (obj.is_none()) return std::nullopt;
    try {
        return obj.cast<double>();
    } catch (const pybind11::cast_error&) {
        throw pybind11::type_error(
            std::string(who) + " must be a number or None");
    }
}

std::optional<int64_t> parseOptionalInt(pybind11::object obj, const char* who)
{
    if (obj.is_none()) return std::nullopt;
    try {
        return obj.cast<int64_t>();
    } catch (const pybind11::cast_error&) {
        throw pybind11::type_error(
            std::string(who) + " must be an integer or None");
    }
}

pybind11::dict resolvedSpecDict(const ctpwa::ResolvedRuntimeSpec& r)
{
    pybind11::dict d;
    d["isCuda"] = r.is_cuda;
    d["backend"] = std::string(r.is_cuda ? "cuda" : "cpu");
    d["device"] = r.device;
    d["nGpus"] = r.n_gpus;
    d["floatAmps"] = r.float_amps;
    d["dFFloat"] = r.d_f_float;
    d["precision"] = r.precision;
    return d;
}

// 仅依赖最终态信息的 writeMC：DecayInfo 或 config path。
std::vector<std::string> finalStateOrderForWrite(pybind11::object decay_or_config)
{
    if (pybind11::isinstance<DecayInfo>(decay_or_config)) {
        const DecayInfo info = decay_or_config.cast<DecayInfo>();
        if (!info.isValid()) {
            std::string msg = "writeMC: invalid DecayInfo config";
            for (const auto& e : info.errors()) msg += "\n  - " + e;
            throw std::runtime_error(msg);
        }
        if (!info.dataOrder().empty()) return info.dataOrder();
        PhaseSpaceGenerator ps(info.configParser(), "");
        return ps.finalStates();
    }
    if (pybind11::isinstance<pybind11::str>(decay_or_config)) {
        PhaseSpaceGenerator ps(decay_or_config.cast<std::string>());
        return ps.finalStates();
    }
    throw pybind11::type_error(
        "writeMC: decay_or_config must be a DecayInfo or config path string");
}

}  // namespace

void bind_toymc(pybind11::module_& m)
{
    pybind11::module_::import("torch");

    // ---- PhaseSpaceBatch（source.next 的返回值） ----
    pybind11::class_<ctpwa::PhaseSpaceBatch>(m, "PhaseSpaceBatch",
            "PhaseSpaceSource.next(n) 返回的一批候选：momenta [N,n_final,4]"
            "（E,px,py,pz；CPU float64）、可选 base_weights（空=全 1）、"
            "显式 final_state_order/frame 与 source 内部 trials。")
        .def_property_readonly("momenta",
            [](const ctpwa::PhaseSpaceBatch& b) {
                return momentaToCpuTensor(b.momenta);
            })
        .def_property_readonly("base_weights",
            [](const ctpwa::PhaseSpaceBatch& b) {
                return vectorToCpuTensor(b.base_weights);
            })
        .def_property_readonly("final_state_order",
            [](const ctpwa::PhaseSpaceBatch& b) { return b.final_state_order; })
        .def_property_readonly("frame",
            [](const ctpwa::PhaseSpaceBatch& b) { return b.frame.name; })
        .def_readonly("trials", &ctpwa::PhaseSpaceBatch::trials)
        .def_property_readonly("n_events",
            [](const ctpwa::PhaseSpaceBatch& b) { return b.nEvents(); })
        .def_property_readonly("n_final",
            [](const ctpwa::PhaseSpaceBatch& b) { return b.nFinal(); })
        .def("__repr__", [](const ctpwa::PhaseSpaceBatch& b) {
            return std::string("PhaseSpaceBatch(n_events=") +
                   std::to_string(b.nEvents()) +
                   ", n_final=" + std::to_string(b.nFinal()) +
                   ", base_weights=" +
                   (b.hasBaseWeights() ? "yes" : "empty") +
                   ", trials=" + std::to_string(b.trials) +
                   ", frame='" + b.frame.name + "')";
        });

    // ---- PhaseSpaceSource 基类 ----
    pybind11::class_<ctpwa::PhaseSpaceSource,
            std::shared_ptr<ctpwa::PhaseSpaceSource>>(m, "PhaseSpaceSource",
            "有状态批次相空间来源（第一版非线程安全）：next(n) -> PhaseSpaceBatch，"
            "setSeed(seed) 重置 source 自有 RNG。")
        .def_property_readonly("name", &ctpwa::PhaseSpaceSource::name)
        .def_property_readonly("finalStateOrder",
            [](const ctpwa::PhaseSpaceSource& s) { return s.finalStateOrder(); })
        .def_property_readonly("final_state_order",
            [](const ctpwa::PhaseSpaceSource& s) { return s.finalStateOrder(); })
        .def_property_readonly("frame",
            [](const ctpwa::PhaseSpaceSource& s) { return s.frame().name; })
        .def_property_readonly("nFinal", &ctpwa::PhaseSpaceSource::nFinal)
        .def_property_readonly("n_final", &ctpwa::PhaseSpaceSource::nFinal)
        .def_property_readonly("weightMax", &ctpwa::PhaseSpaceSource::weightMax)
        .def_property_readonly("weight_max",
            &ctpwa::PhaseSpaceSource::weightMax)
        .def("next", &ctpwa::PhaseSpaceSource::next, pybind11::arg("n"),
            "next(n) -> PhaseSpaceBatch：生成 n 个候选并推进 source 自有 RNG。")
        .def("setSeed", &ctpwa::PhaseSpaceSource::setSeed,
            pybind11::arg("seed"),
            "setSeed(seed)：重置 source 自有 RNG（同 seed 可重放同一候选序列）。")
        .def("__repr__", [](const ctpwa::PhaseSpaceSource& s) {
            return std::string("<PhaseSpaceSource name='") + s.name() +
                   "' nFinal=" + std::to_string(s.nFinal()) +
                   " weightMax=" + std::to_string(s.weightMax()) + ">";
        });

    // ---- GenbodPhaseSpaceSource ----
    pybind11::class_<ctpwa::GenbodPhaseSpaceSource, ctpwa::PhaseSpaceSource,
            std::shared_ptr<ctpwa::GenbodPhaseSpaceSource>>(
            m, "GenbodPhaseSpaceSource",
            "内建 GENBOD 相空间来源（不读 data/phsp/bkg）。"
            "默认 flat proposal：next(n) 返回 n 个平坦 dPhi 候选，base_weights 空；"
            "weighted_proposal=True：base_weights=GENBOD 权重（≤weightMax，trials=n）。")
        .def(pybind11::init<const DecayInfo&, std::string, uint64_t, bool>(),
            pybind11::arg("decay_or_config"), pybind11::arg("mother") = "",
            pybind11::arg("seed") = 0,
            pybind11::arg("weighted_proposal") = false,
            "GenbodPhaseSpaceSource(decay_or_config, mother='', seed=0, "
            "weighted_proposal=False)")
        .def(pybind11::init<const std::string&, std::string, uint64_t, bool>(),
            pybind11::arg("decay_or_config"), pybind11::arg("mother") = "",
            pybind11::arg("seed") = 0,
            pybind11::arg("weighted_proposal") = false,
            "GenbodPhaseSpaceSource(config_path, mother='', seed=0, "
            "weighted_proposal=False)")
        .def_property_readonly("weightedProposal",
            &ctpwa::GenbodPhaseSpaceSource::weightedProposal)
        .def_property_readonly("weighted_proposal",
            &ctpwa::GenbodPhaseSpaceSource::weightedProposal)
        .def_property_readonly("mother", &ctpwa::GenbodPhaseSpaceSource::mother)
        .def_property_readonly("motherMass",
            &ctpwa::GenbodPhaseSpaceSource::motherMass)
        .def_property_readonly("lastTrials",
            &ctpwa::GenbodPhaseSpaceSource::lastTrials)
        .def("__repr__", [](const ctpwa::GenbodPhaseSpaceSource& s) {
            return std::string("<GenbodPhaseSpaceSource name='") + s.name() +
                   "' weighted_proposal=" +
                   (s.weightedProposal() ? "True" : "False") +
                   " weightMax=" + std::to_string(s.weightMax()) + ">";
        });

    // ---- TGenPhaseSpaceSource（rootio TGenPhaseSpace 适配器） ----
    pybind11::class_<ctpwa::TGenPhaseSpaceSource, ctpwa::PhaseSpaceSource,
            std::shared_ptr<ctpwa::TGenPhaseSpaceSource>>(
            m, "TGenPhaseSpaceSource",
            "rootio TGenPhaseSpace 适配器：mother rest frame；末态顺序=Data.order；"
            "base_weights=采样返回的 proposal weight（保留，≤weightMax="
            "GetWtMax()）；gRandom 接管/恢复与诊断由 rootio 句柄记录；"
            "最多 18 个末态。第一版非线程安全。")
        .def(pybind11::init<const DecayInfo&, std::string, uint64_t>(),
            pybind11::arg("decay_or_config"), pybind11::arg("mother") = "",
            pybind11::arg("seed") = 0,
            "TGenPhaseSpaceSource(decay_or_config, mother='', seed=0)")
        .def(pybind11::init<const std::string&, std::string, uint64_t>(),
            pybind11::arg("decay_or_config"), pybind11::arg("mother") = "",
            pybind11::arg("seed") = 0,
            "TGenPhaseSpaceSource(config_path, mother='', seed=0)")
        .def_property_readonly("mother",
            &ctpwa::TGenPhaseSpaceSource::mother)
        .def_property_readonly("motherMass",
            &ctpwa::TGenPhaseSpaceSource::motherMass)
        .def_property_readonly("lastGRandomSwapped",
            &ctpwa::TGenPhaseSpaceSource::lastGRandomSwapped,
            "最近一次 next() 是否确实执行了 gRandom 临时切换（rootio 诊断字段；"
            "helper 模式下发生在 helper 进程内）。")
        .def_property_readonly("lastGRandomRestored",
            &ctpwa::TGenPhaseSpaceSource::lastGRandomRestored,
            "最近一次 next() 后 gRandom 指针已恢复且调用方 RNG seed 未变"
            "（rootio 诊断字段；helper 模式下发生在 helper 进程内）。")
        .def_property_readonly("gRandomRestoreCount",
            &ctpwa::TGenPhaseSpaceSource::gRandomRestoreCount)
        .def("__repr__", [](const ctpwa::TGenPhaseSpaceSource& s) {
            return std::string("<TGenPhaseSpaceSource name='") + s.name() +
                   "' weightMax=" + std::to_string(s.weightMax()) + ">";
        });

    // ---- toymc（独立 orchestration，owning AmpEvaluator；公共 4 类之一） ----
    pybind11::class_<ctpwa::ToyMC>(m, "toymc",
            "独立 ToyMC：从 DecayInfo + ParameterPlan 构建自己的 AmpEvaluator"
            "（独占 runtime）；不构造 analysis、不读 data/phsp/bkg、不建 Gram。"
            "source 的 final_state_order 必须与 evaluator 一致；params 必须匹配所持 "
            "plan 的 2*nVector+nTheta（FREEPARAMS/VSPACE 复用参数时显式使用同一 plan）。"
            "RNG/seed：generate(seed=k) 重置 source+接受拒绝 RNG；seed=None 继续当前 "
            "source 状态并使用自增 continuation seed。")
        // 公共简化入口：source 用字符串选择内建来源（无需接触 PhaseSpaceSource 类）。
        // 放在前面：不传 source 时走默认 GENBOD flat；传 "tgen"/"genbod-weighted" 等走此重载；
        // 传 PhaseSpaceSource 对象时回落到下面的对象重载（高级/内部用法）。
        .def(pybind11::init<pybind11::object, pybind11::object,
                const std::string&, uint64_t, pybind11::object>(),
            pybind11::arg("decay_or_config"),
            pybind11::arg("plan") = pybind11::none(),
            pybind11::arg("source") = "genbod",
            pybind11::arg("seed") = 0,
            pybind11::arg("spec") = pybind11::none(),
            "toymc(decay_or_config, plan=None, source='genbod', seed=0, spec=None)\n"
            "  decay_or_config: decayinfo 或 config path\n"
            "  plan: None(FREEPARAMS) | int fit_mode(0/1) | 内部 ParameterizationSpec/"
            "ParameterPlan\n"
            "  source: 'genbod'(默认平坦 GENBOD) | 'genbod-weighted' | 'tgen'(rootio "
            "TGenPhaseSpace，≤18 末态)；也可传内部 PhaseSpaceSource 对象\n"
            "  spec: None | dict | 内部 RuntimeSpec（默认 mode='toymc'，单设备）")
        .def(pybind11::init<pybind11::object, pybind11::object,
                std::shared_ptr<ctpwa::PhaseSpaceSource>, uint64_t,
                pybind11::object>(),
            pybind11::arg("decay_or_config"),
            pybind11::arg("plan") = pybind11::none(),
            pybind11::arg("source") =
                std::shared_ptr<ctpwa::PhaseSpaceSource>(),
            pybind11::arg("seed") = 0,
            pybind11::arg("spec") = pybind11::none(),
            "toymc(decay_or_config, plan=None, source=None, seed=0, spec=None)\n"
            "  decay_or_config: decayinfo 或 config path\n"
            "  plan: None(FREEPARAMS) | int fit_mode(0/1) | 内部 ParameterizationSpec/"
            "ParameterPlan\n"
            "  source: 内部 PhaseSpaceSource 对象（None → 默认 GENBOD flat, seed）\n"
            "  spec: None | dict | RuntimeSpec（默认 mode='toymc'，单设备）")
        .def("intensity",
            [](ctpwa::ToyMC& t, pybind11::object momenta,
               pybind11::object params) {
                return t.intensity(toMomentaBatch(momenta, "ToyMC.intensity"),
                    toParamVector(params, "ToyMC.intensity"));
            },
            pybind11::arg("momenta"), pybind11::arg("params"),
            "intensity(momenta, params) -> CPU float64 [N]：momenta=[N,n_final,4] "
            "CPU float64（顺序=finalStateOrder）；params=[2*nVector+nTheta]（CPU 或"
            "后端设备 float64，统一转 CPU）。")
        .def("generate",
            [](ctpwa::ToyMC& t, int64_t n, pybind11::object params,
               pybind11::object seed, const std::string& mode, int64_t batch,
               pybind11::object max_weight, pybind11::object max_trials) {
                const auto pv = toParamVector(params, "ToyMC.generate");
                const auto so = parseSeedOptional(seed, "ToyMC.generate");
                const auto mw =
                    parseOptionalDouble(max_weight, "ToyMC.generate max_weight");
                const auto mt =
                    parseOptionalInt(max_trials, "ToyMC.generate max_trials");
                return t.generate(n, pv, so, mode, batch, mw, mt);
            },
            pybind11::arg("n"), pybind11::arg("params"),
            pybind11::arg("seed") = pybind11::none(),
            pybind11::arg("mode") = "unweighted",
            pybind11::arg("batch") = 100000,
            pybind11::arg("max_weight") = pybind11::none(),
            pybind11::arg("max_trials") = pybind11::none(),
            "generate(n, params, seed=None, mode='unweighted', batch=100000, "
            "max_weight=None, max_trials=None) -> dict: {events, weights, stats}。\n"
            "统一权重语义：w_eff = base_weight * intensity；weighted 输出 weights="
            "w_eff；unweighted 接受概率 ∝ w_eff/max_weight。\n"
            "seed 给定时重置 source+接受拒绝 RNG（同 seed 可复现）；seed=None 继续 "
            "source 当前状态（连续调用不重复）。")
        .def("write",
            [](const ctpwa::ToyMC& t, const torch::Tensor& events,
               const std::string& filename, pybind11::object weights) {
                t.write(events, filename, weights);
            },
            pybind11::arg("events"), pybind11::arg("filename"),
            pybind11::arg("weights") = pybind11::none(),
            "write(events, filename, weights=None)：.dat 或 .root（rootio 写 "
            "TTree 'mc'）；末态顺序=finalStateOrder，只依赖 EventWriter。")
        .def_property_readonly("nVector", &ctpwa::ToyMC::nVector)
        .def_property_readonly("nTheta", &ctpwa::ToyMC::nTheta)
        .def_property_readonly("nParams", &ctpwa::ToyMC::nParams)
        .def_property_readonly("finalStateOrder",
            [](const ctpwa::ToyMC& t) { return t.finalStateOrder(); })
        .def_property_readonly("final_state_order",
            [](const ctpwa::ToyMC& t) { return t.finalStateOrder(); })
        .def_property_readonly("sourceName", &ctpwa::ToyMC::sourceName)
        .def_property_readonly("frame", &ctpwa::ToyMC::frame)
        .def_property_readonly("parameterization",
            &ctpwa::ToyMC::parameterization)
        .def_property_readonly("paramNames",
            [](const ctpwa::ToyMC& t) { return t.paramNames(); })
        .def_property_readonly("spec",
            [](const ctpwa::ToyMC& t) { return t.spec(); })
        .def_property_readonly("resolvedSpec",
            [](const ctpwa::ToyMC& t) { return resolvedSpecDict(t.resolvedSpec()); })
        .def_property_readonly("source", &ctpwa::ToyMC::source)
        .def_property_readonly("lastSeed", &ctpwa::ToyMC::lastSeed)
        .def("__repr__", [](const ctpwa::ToyMC& t) {
            return std::string("<toymc parameterization='") +
                   t.parameterization() + "' nParams=" +
                   std::to_string(t.nParams()) + " source='" +
                   t.sourceName() + "' frame='" + t.frame() + "'>";
        });

    // ---- 模块级 writeMC（只依赖最终态信息 + EventWriter） ----
    m.def("writeMC",
        [](pybind11::object decay_info_or_config, torch::Tensor events,
           const std::string& filename, pybind11::object weights) {
            const auto order = finalStateOrderForWrite(decay_info_or_config);
            torch::Tensor w;
            if (!weights.is_none()) w = weights.cast<torch::Tensor>();
            ctpwa::writeEventFile(order, events, filename, w);
        },
        pybind11::arg("decay_info_or_config"), pybind11::arg("events"),
        pybind11::arg("filename"), pybind11::arg("weights") = pybind11::none(),
        "writeMC(decay_or_config, events, filename, weights=None)：模块级写出"
        "（只依赖最终态信息/EventWriter）；decay_or_config 可为 DecayInfo 或 "
        "config path。.dat 不支持 weights；.root 经 rootio 写 TTree 'mc' 与可选 "
        "weight 分支。");

    // ---- PR3 只读诊断（非公共 API；经 ctpwa._internal 暴露） ----
    m.def("toymcBatchPlan",
        [](int n_final, int64_t batch_cap) {
            const ctpwa::ToyMCBatchPlan p =
                ctpwa::buildToyMCBatchPlan(n_final, batch_cap);
            pybind11::dict d;
            d["n_final"] = p.n_final;
            d["batch_cap"] = p.batch_cap;
            d["block_size"] = p.block_size;
            d["n_blocks"] = p.n_blocks;
            d["device"] = p.device;
            d["momenta_bytes"] = p.momenta_bytes;
            d["base_weights_bytes"] = p.base_weights_bytes;
            d["u_bytes"] = p.u_bytes;
            d["w_eff_bytes"] = p.w_eff_bytes;
            d["block_max_bytes"] = p.block_max_bytes;
            d["mask_bytes"] = p.mask_bytes;
            d["block_counts_bytes"] = p.block_counts_bytes;
            d["block_offsets_bytes"] = p.block_offsets_bytes;
            d["total_count_bytes"] = p.total_count_bytes;
            d["bad_flag_bytes"] = p.bad_flag_bytes;
            d["accepted_events_bytes"] = p.accepted_events_bytes;
            d["accepted_weights_bytes"] = p.accepted_weights_bytes;
            d["accepted_u_bytes"] = p.accepted_u_bytes;
            d["accepted_base_weights_bytes"] = p.accepted_base_weights_bytes;
            d["total_sampler_bytes"] = p.total_sampler_bytes;
            return d;
        },
        pybind11::arg("n_final"), pybind11::arg("batch_cap"),
        "toymcBatchPlan(n_final, batch_cap)：host-only GPU 舍选缓冲计划"
        "（只随 batch 上限与末态数变化，不依赖 target）。");
    m.def("toymcGPUSamplerDiagnostics",
        []() {
            const ctpwa::GPUSamplerDiagnostics d =
                ctpwa::lastGPUSamplerDiagnostics();
            pybind11::dict out;
            out["planned_sampler_bytes"] = d.planned_sampler_bytes;
            out["actual_sampler_bytes"] = d.actual_sampler_bytes;
            out["peak_sampler_bytes"] = d.peak_sampler_bytes;
            out["live_sampler_bytes"] = d.live_sampler_bytes;
            out["sampler_buffer_count"] = d.sampler_buffer_count;
            out["last_total_candidates"] = d.last_total_candidates;
            out["last_accepted"] = d.last_accepted;
            out["imax_updates"] = d.imax_updates;
            out["rejudged_dropped"] = d.rejudged_dropped;
            out["n_calls"] = d.n_calls;
            return out;
        },
        "toymcGPUSamplerDiagnostics()：最近一次 GPU 舍选的计划字节/接受计数"
        "（内部诊断；host 路径不会更新）。");
    m.def("toymcGPUSamplerAvailable", &ctpwa::gpuSamplerAvailable,
        "toymcGPUSamplerAvailable()：当前构建/设备是否可用 GPU 舍选路径。");
}
