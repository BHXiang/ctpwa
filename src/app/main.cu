// main.cu — 编译入口 & pybind11 绑定
//
// P1（真 TU）：DeviceManager / Config / PhaseSpace / Info / ResModel / Resonance
// 已经是独立翻译单元，这里只包含头文件。唯一仍以文本方式内联的是 Analysis.cu
// —— 它没有头文件（analysis 只供本 TU 的 pybind 绑定使用）。
//
// 收益：改 Config.cu 只重编 Config.cu + 链接（此前会重编 12.8k 行的整个 TU）；
// 并且编译器第一次能告诉你"谁越界用了谁"。

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <ctpwa_build_info.h>

#include "Backend.h"   // ctpwa::backend_name() 等

#include <Amplitude.cuh>

#include <DeviceManager.cuh>

#include <ComputeHessian.cuh>

#include <AmpGen.cuh>
#include <ComputeNLL.cuh>
#include <ComputeResults.cuh>
#include <ComputeBF.cuh>
#include <Config.cuh>
#include <PhaseSpace.cuh>
#include <Figure.cuh>
#include <AllocLedger.h>
#include <Analysis.h>
#include <Info.cuh>
#include <Parameters.cuh>
#include <SymbolicDiff.cuh>  // Node/deriv for modelDeriv+buildModelAST
#include <ResModel.cuh>
#include <CustomExpr.cuh>
#include <Resonance.cuh>
#include <runtime/Runtime.h>
#include <ObjectiveBindings.h>
#include <ToyMCBindings.h>
#include <rootio/RootIO.h>
#include <rootio/RootIOPyBindGlue.h>

#include <cstddef>
#include <cstring>
#include <torch/csrc/autograd/python_variable.h>


// ---------------------------------------------------------------------------
// 后端探针：_probe() 供 ctpwa/__init__.py 在 import 时决定用哪个后端。
// 只做 alloc 或 torch.cuda.is_available() 都不够——「驱动看得见卡、但 kernel 起不来」
// （编译架构与卡不匹配、卡被 MIG 切分或占满）必须靠真启动一次才能发现。
// ---------------------------------------------------------------------------
CTPWA_KERNEL void ctpwaProbeKernel(ctComplex* out)
{
    const int i = CTPWA_TID();
    if (i == 0) out[0] = ctMake(1.0, 0.0);
}

namespace {

// NVCC + pybind11 3.x: pybind11::enum_ 在 nvcc 编译的 TU 里出现模板二义性
// （CPU 后端由 g++ 编译同一份 main.cu 正常）。这里用轻量值包装器暴露
// ParameterizationSpec，保持 Python 侧 FREEPARAMS/VSPACE、相等比较、int()
// 与 parameterPlan(spec) 的既有合同；C++ 侧仍是 ctpwa::ParameterizationSpec enum。
struct ParameterizationSpecPy {
    int value = 0;
};

// ---- M2/2A runtime Python 绑定辅助 ----

ctpwa::RuntimeSpec parse_runtime_spec_arg(pybind11::object obj)
{
    if (obj.is_none()) return ctpwa::RuntimeSpec{};
    if (pybind11::isinstance<ctpwa::RuntimeSpec>(obj))
        return obj.cast<ctpwa::RuntimeSpec>();
    throw pybind11::type_error("expected RuntimeSpec or None");
}

ctpwa::MomentaBatch to_momenta_batch(pybind11::object obj)
{
    ctpwa::MomentaBatch out;
    // torch.Tensor 在 pybind11 里走自定义 type_caster，不是注册的 class type_info；
    // 不能用 pybind11::isinstance<torch::Tensor>（会恒 false）。用 THPVariable_Check。
    if (THPVariable_Check(obj.ptr())) {
        auto t = obj.cast<torch::Tensor>();
        TORCH_CHECK(t.device().is_cpu(), "momenta must be a CPU tensor");
        TORCH_CHECK(t.scalar_type() == torch::kFloat64, "momenta must be float64");
        TORCH_CHECK(t.dim() == 3 && t.size(2) == 4,
                    "momenta must have shape [N, n_final, 4]");
        auto tc = t.contiguous();
        out.n_events = static_cast<int>(tc.size(0));
        out.n_final = static_cast<int>(tc.size(1));
        const double* p = tc.data_ptr<double>();
        out.data.assign(p, p + tc.numel());
        return out;
    }
    auto rows = obj.cast<std::vector<std::vector<std::vector<double>>>>();
    out.n_events = static_cast<int>(rows.size());
    if (!rows.empty()) {
        out.n_final = static_cast<int>(rows[0].size());
        for (const auto& ev : rows) {
            if (static_cast<int>(ev.size()) != out.n_final)
                throw std::invalid_argument("momenta: ragged nested list");
            for (const auto& p : ev) {
                if (p.size() != 4)
                    throw std::invalid_argument(
                        "momenta: each particle must have 4 components");
                out.data.insert(out.data.end(), p.begin(), p.end());
            }
        }
    }
    return out;
}

std::vector<double> to_param_vector(pybind11::object obj)
{
    if (THPVariable_Check(obj.ptr())) {
        auto t = obj.cast<torch::Tensor>();
        TORCH_CHECK(t.device().is_cpu(), "params must be a CPU tensor");
        TORCH_CHECK(t.scalar_type() == torch::kFloat64, "params must be float64");
        TORCH_CHECK(t.dim() == 1, "params must be 1-D");
        auto tc = t.contiguous();
        const double* p = tc.data_ptr<double>();
        return std::vector<double>(p, p + tc.numel());
    }
    return obj.cast<std::vector<double>>();
}

torch::Tensor vector_to_cpu_tensor(const std::vector<double>& v)
{
    auto opts = torch::TensorOptions().dtype(torch::kFloat64).device(torch::kCPU);
    torch::Tensor t = torch::empty({static_cast<int64_t>(v.size())}, opts);
    if (!v.empty())
        std::memcpy(t.data_ptr<double>(), v.data(), v.size() * sizeof(double));
    return t;
}

pybind11::dict resolved_spec_dict(const ctpwa::ResolvedRuntimeSpec& r)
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

pybind11::dict plan_info_dict(const ctpwa::BatchExecutionPlan& p)
{
    pybind11::dict d;
    d["spec"] = p.spec;
    d["resolved"] = resolved_spec_dict(p.resolved);
    d["nEvents"] = p.n_events;
    d["nGpus"] = p.n_gpus;
    d["nAmplitudes"] = p.n_amplitudes;
    d["nPolar"] = p.n_polar;
    d["nTheta"] = p.n_theta;
    d["ampElemBytes"] = p.amp_elem_bytes;
    d["eventsPerGpu"] = p.events_per_gpu;
    d["eventsOffsets"] = p.events_offsets;
    d["ampOffsets"] = p.amp_offsets;
    d["ampBytesPerGpu"] = p.amp_bytes_per_gpu;
    d["ampTableBytes"] = p.amp_table_bytes;
    d["intensityBytesPerGpu"] = p.intensity_bytes_per_gpu;
    d["intensityBytes"] = p.intensity_bytes;
    d["workspaceBytesPerGpu"] = p.workspace_bytes_per_gpu;
    d["workspaceBytes"] = p.workspace_bytes;
    // workspace 唯一布局来源（theta | v_ext | upcast 三区；intensity 是独立输出预算）。
    pybind11::list workspace_layouts;
    for (const auto& layout : p.workspace_layouts_per_gpu) {
        pybind11::dict item;
        item["thetaOff"] = layout.theta_off;
        item["vExtOff"] = layout.v_ext_off;
        item["upcastOff"] = layout.upcast_off;
        item["total"] = layout.total;
        workspace_layouts.append(item);
    }
    d["workspaceLayoutsPerGpu"] = workspace_layouts;
    d["floatAmps"] = p.resolved.float_amps;
    d["dFFloat"] = p.resolved.d_f_float;
    d["precision"] = p.resolved.precision;
    return d;
}

// 执行策略诊断视图（内部/不稳定；env 在计划构建期冻结一次）。
pybind11::dict execution_policy_dict(const ctpwa::ExecutionPolicy& p)
{
    pybind11::dict d;
    d["jit"] = p.jit;
    d["prop6"] = p.prop6;
    d["kin"] = p.kin;
    d["staticFactors"] = p.static_factors;
    d["keepSlamp"] = p.keep_slamp;
    d["ad"] = p.ad;
    d["lift"] = p.lift;
    d["liftGrad"] = p.lift_grad;
    d["bwrSpec"] = p.bwr_spec;
    d["hessFast"] = p.hess_fast;
    d["slBatchBytes"] = p.sl_batch_bytes;
    d["hessianSegmentChunkEvents"] = p.hessian_segment_chunk_events;
    d["hessianUnifiedChunkEvents"] = p.hessian_unified_chunk_events;
    return d;
}

// FitExecutionPlan 诊断视图（内部/不稳定；供后续 analysis 迁移/测试核对）。
pybind11::dict fit_plan_info_dict(const ctpwa::FitExecutionPlan& p)
{
    pybind11::dict d;
    d["spec"] = p.spec;
    d["resolved"] = resolved_spec_dict(p.resolved);
    d["policy"] = execution_policy_dict(p.policy);
    d["nGpus"] = p.n_gpus;
    d["nAmplitudes"] = p.n_amplitudes;
    d["nPolar"] = p.n_polar;
    d["nTheta"] = p.n_theta;
    d["nParticles"] = p.n_particles;
    d["nConfigParticles"] = p.n_config_particles;
    d["nPartials"] = p.n_partials;
    d["nSlPeak"] = p.n_sl_peak;
    d["nSlFullRows"] = p.n_sl_full_rows;
    d["phspFreed"] = p.phsp_freed;
    d["earlySlRelease"] = p.early_sl_release;
    d["primaryDevice"] = p.primary_device;
    d["gramDevice"] = p.gram_device;
    d["batchScanEvents"] = p.batch_scan_events;
    d["phspGramBatchEvents"] = p.phsp_gram_batch_events;
    d["phspStreamBatchEvents"] = p.phsp_stream_batch_events;
    d["writeResultBatchEvents"] = p.write_result_batch_events;
    d["batchApiMaxEvents"] = p.batch_api_max_events;
    d["hessianSegmentChunkEvents"] = p.hessian_segment_chunk_events;
    d["hessianUnifiedChunkEvents"] = p.hessian_unified_chunk_events;
    d["hessianUhSumNt"] = p.hessian_uh_sum_nt;
    d["hessianUhSumNtPol"] = p.hessian_uh_sum_nt_pol;
    d["hessianUhSumNslNprNsigma"] = p.hessian_uh_sum_nsl_npr_nsigma;
    d["hessianUhSumNres"] = p.hessian_uh_sum_nres;
    d["totalBytes"] = p.total_bytes();
    pybind11::list gpus;
    for (const auto& gpu : p.per_gpu) {
        pybind11::dict g;
        g["device"] = gpu.device;
        g["nPhsp"] = gpu.n_phsp;
        g["nData"] = gpu.n_data;
        g["nBkg"] = gpu.n_bkg;
        g["nResident"] = gpu.n_resident;
        g["totalBytes"] = gpu.total_bytes();
        g["precheckPeakBytes"] = gpu.precheck_peak_bytes();
        g["precheckInterfPeakBytes"] = gpu.precheck_peak_bytes(true);
        g["residentABytes"] = gpu.resident_a_bytes;
        g["slTablePeakBytes"] = gpu.sl_table_peak_bytes;
        g["slTableAuxBytes"] = gpu.sl_table_aux_bytes;
        g["slScratchPeakBytes"] = gpu.sl_scratch_peak_bytes;
        g["runtimeCacheBytes"] = gpu.runtime_cache_bytes;
        g["nllWorkspaceBytes"] = gpu.nll_workspace_bytes;
        g["hessianWorkspaceBytes"] = gpu.hessian_workspace_bytes;
        g["hessianSegmentChunkEvents"] = gpu.hessian_segment_chunk_events;
        g["hessianUnifiedChunkEvents"] = gpu.hessian_unified_chunk_events;
        g["hessianSegmentTransientBytes"] = gpu.hessian_segment_transient_bytes;
        g["hessianUnifiedTransientBytes"] = gpu.hessian_unified_transient_bytes;
        g["hessianTransientBytes"] = gpu.hessian_transient_bytes;
        g["outputWorkspaceBytes"] = gpu.output_workspace_bytes;
        g["outputParticles"] = gpu.output_particles;
        g["outputResultFinalBytes"] = gpu.output_result_final_bytes;
        g["outputResultPartialBytes"] = gpu.output_result_partial_bytes;
        g["outputMomentaBytes"] = gpu.output_momenta_bytes;
        g["outputInterfTotalBytes"] = gpu.output_interf_total_bytes;
        g["outputInterfPartialBytes"] = gpu.output_interf_partial_bytes;
        g["outputInterfPairsBytes"] = gpu.output_interf_pairs_bytes;
        g["outputInterfUpcastBytes"] = gpu.output_interf_upcast_bytes;
        g["outputMiscBytes"] = gpu.output_misc_bytes;
        g["outputFullBytes"] = gpu.output_full_bytes;
        g["batchABytes"] = gpu.batch_a_bytes;
        g["scanWorkspaceBytes"] = gpu.scan_workspace_bytes;
        g["scanRuntimeCacheBytes"] = gpu.scan_runtime_cache_bytes;
        g["scanAmpcalcCacheBytes"] = gpu.scan_ampcalc_cache_bytes;
        g["scanSlPeakBytes"] = gpu.scan_sl_peak_bytes;
        g["scanSlAuxBytes"] = gpu.scan_sl_aux_bytes;
        g["scanSlScratchBytes"] = gpu.scan_sl_scratch_bytes;
        g["scanReduceScratchBytes"] = gpu.scan_reduce_scratch_bytes;
        g["batchApiMaxEvents"] = gpu.batch_api_max_events;
        g["batchApiAmpcalcCacheBytes"] = gpu.batch_api_ampcalc_cache_bytes;
        g["batchApiSlPeakBytes"] = gpu.batch_api_sl_peak_bytes;
        g["batchApiSlAuxBytes"] = gpu.batch_api_sl_aux_bytes;
        g["batchApiSlScratchBytes"] = gpu.batch_api_sl_scratch_bytes;
        g["batchApiABytes"] = gpu.batch_api_a_bytes;
        g["batchApiWorkspaceBytes"] = gpu.batch_api_workspace_bytes;
        g["batchApiOutputBytes"] = gpu.batch_api_output_bytes;
        g["batchApiCacheBytes"] = gpu.batch_api_cache_bytes;
        g["gramBytes"] = gpu.gram_bytes;
        g["gramDoubleBytes"] = gpu.gram_double_bytes;
        g["gramResidentWorkspaceBytes"] = gpu.gram_resident_workspace_bytes;
        g["gramStreamWorkspaceBytes"] = gpu.gram_stream_workspace_bytes;
        g["gramWorkspaceBytes"] = gpu.gram_workspace_bytes;
        g["inputWeightsBytes"] = gpu.input_weights_bytes;
        g["thetaBytes"] = gpu.theta_bytes;
        pybind11::list regions;
        for (const auto& r : gpu.regions) {
            pybind11::dict rd;
            rd["name"] = r.name;
            rd["bytes"] = r.bytes;
            rd["exact"] = r.exact;
            regions.append(rd);
        }
        g["regions"] = regions;
        gpus.append(g);
    }
    d["perGpu"] = gpus;
    return d;
}

pybind11::dict program_summary_dict(const ctpwa::AmpProgram& p)
{
    pybind11::dict d;
    d["nVector"] = p.nVector();
    d["nTheta"] = p.nTheta();
    d["nAmplitudes"] = p.nAmplitudes();
    d["nPolarizations"] = p.nPolarizations();
    d["nPolarizationsTotal"] = p.nPolarizationsTotal();
    d["nChains"] = static_cast<int>(p.chains().size());
    d["nBlocks"] = static_cast<int>(p.blocks().size());
    d["finalStateOrder"] = p.finalStateOrder();
    d["paramNames"] = p.parameterPlan().paramNames();
    return d;
}

}  // namespace

static void bind_ctpwa(pybind11::module_& m)
{
    // Ensure torch's Python-side bindings exist before any at::Tensor is
    // returned.  Without this, `import ctpwa` (without a prior `import
    // torch`) can crash inside pybind's at::Tensor type caster.
    pybind11::module_::import("torch");

    // rootio：注册 Python builder 回调（惰性自举时 import ctpwa.rootio_builder；
    // 回调首行自行获取 GIL）。必须在任何 rootio I/O 之前完成。
    ctpwa::rootio::register_rootio_pybind_glue();

    m.doc() = "ctpwa";

    // 分配 → 启动 1 个工作项的探针 kernel → 同步 → 读回校验。
    // 任一步失败（无卡 / 驱动不匹配 / 架构不符 / 卡被占）都返回 false，
    // 由 Python 门面回退到 CPU 后端。
    m.def("_probe", []() -> bool {
        ctComplex* d = static_cast<ctComplex*>(ctpwa::alloc(sizeof(ctComplex)));
        if (!d) return false;
        bool ok = true;
        CTPWA_LAUNCH(ctpwaProbeKernel, 1, 1, 0, d);
        CTPWA_SYNC();
#if defined(CTPWA_HAS_CUDA)
        ok = (cudaGetLastError() == cudaSuccess);
        if (ok) {
            ctComplex h = ctMake(0.0, 0.0);
            ok = (cudaMemcpy(&h, d, sizeof(ctComplex), cudaMemcpyDeviceToHost) ==
                  cudaSuccess) && (h.x == 1.0);
        }
#else
        ok = (d[0].x == 1.0);
#endif
        ctpwa::dealloc(d);
        return ok;
    }, "后端自检：分配 + 启动探针 kernel + 读回。失败即视为该后端不可用");

    // 当前 .so 的后端与编译信息（用户报问题时第一手信息；测试据此跳过不适用的用例）
    m.def("backend", &ctpwa::backend_name,
          "编译进本 .so 的后端：'cpu' 或 'cuda'");
    m.def("build_info", []() {
        pybind11::dict d;
        d["backend"] = ctpwa::backend_name();
        d["precision"] = PRECISION_NAME;
        d["complex_bytes"] = (int)sizeof(ctComplex);
        d["git_revision"] = CTPWA_GIT_REVISION;
        d["build_time"] = CTPWA_BUILD_TIME;
        d["has_cuda"] =
#if defined(CTPWA_HAS_CUDA)
            true;
#else
            false;
#endif
        return d;
    }, "本 .so 的构建信息（backend / precision / complex_bytes / has_cuda / git_revision / build_time）");

    // rootio 运行期状态/惰性自举入口（非公共 API：ctpwa._internal.rootio_info）。
    // connect=True 时未绑定会触发 ensure_bound()（默认 helper：经 Python builder
    // 构建/启动常驻 helper；显式 inprocess 需 env + 探针），绑定失败抛 RootIOError
    // （pybind 转成 RuntimeError）；connect=False 只读当前状态、不触发绑定。
    m.def("rootio_info", [](bool connect) {
        const ctpwa::rootio::RootIOStatus st = ctpwa::rootio::rootio_status(connect);
        pybind11::dict d;
        d["bound"] = st.bound;
        d["backend"] = st.backend;
        d["endpoint"] = st.endpoint;
        d["root_version"] = st.root_version;
        d["so_path"] = st.so_path;
        d["helper_log"] = st.helper_log;
        return d;
    }, pybind11::arg("connect") = true,
       "rootio_info(connect=True): rootio 绑定状态 "
       "{bound, backend, endpoint, root_version, so_path, helper_log}；"
       "connect=True 且未绑定时触发 ensure_bound()（失败抛 RuntimeError）");

    // ---- DIYMC phase-space generator (native GENBOD) ----
    pybind11::class_<PhaseSpaceGenerator>(m, "PhaseSpaceGenerator")
        .def(pybind11::init<const std::string&, const std::string&>(),
             pybind11::arg("config_file"), pybind11::arg("mother") = "",
             "PhaseSpaceGenerator(config_file, mother=''): generate flat "
             "n-body phase space from config.yml. Only Particles/Data.order/"
             "DecayChains are read; data files are not opened.")
        .def("mother", &PhaseSpaceGenerator::mother)
        .def("motherMass", &PhaseSpaceGenerator::motherMass)
        .def("setMotherMass", &PhaseSpaceGenerator::setMotherMass,
             pybind11::arg("mass"))
        .def("finalStates", &PhaseSpaceGenerator::finalStates)
        .def("nFinal", &PhaseSpaceGenerator::nFinal)
        .def("weightMax", &PhaseSpaceGenerator::weightMax)
        .def("lastTrials", &PhaseSpaceGenerator::lastTrials)
        .def("generate", &PhaseSpaceGenerator::generate,
             pybind11::arg("n"), pybind11::arg("seed") = 0,
             "generate(n, seed=0): flat phase-space events, float64 CPU "
             "[n, n_final, 4] in (E, px, py, pz), final states in Data.order.")
        .def("generateWeighted", &PhaseSpaceGenerator::generateWeighted,
             pybind11::arg("n"), pybind11::arg("seed") = 0,
             "generateWeighted(n, seed=0): GENBOD events + weights "
             "(events, weights).")
        .def("write",
             [](const PhaseSpaceGenerator& g, const torch::Tensor& events,
                 const std::string& filename, pybind11::object weights) {
                 if (weights.is_none())
                     g.write(events, filename);
                 else
                     g.write(events, filename, weights.cast<torch::Tensor>());
             },
             pybind11::arg("events"), pybind11::arg("filename"),
             pybind11::arg("weights") = pybind11::none(),
             "write(events, filename, weights=None): .dat (E px py pz) or "
             ".root (TTree 'mc' with TLorentzVector branches; written via rootio).");

    pybind11::class_<ChainView>(m, "ChainView")
        .def_readonly("name", &ChainView::name)
        .def_readonly("topology", &ChainView::topology)
        .def_readonly("steps", &ChainView::steps)
        .def_readonly("intermediates", &ChainView::intermediates)
        .def_readonly("amplitude_names", &ChainView::amplitude_names)
        .def("exactchains", &ChainView::exactchains, pybind11::arg("containing") = "",
             "该链全部完整链串(chains_exact 格式); containing 非空时只返回含它的串")
        .def("amplitudes", &ChainView::amplitudes, "该链波名(_LS 格式)")
        .def("counts", &ChainView::counts, "返回 [中间态数, 共振态总数, 完整链串数, 振幅数]")
        .def("print", &ChainView::print);

    // ---- 参数计划（M1 / Phase 1）：ParameterizationSpec / ParameterPlan ----
    auto spec_cls = pybind11::class_<ParameterizationSpecPy>(m, "ParameterizationSpec")
        .def(pybind11::init<int>(), pybind11::arg("value") = 0)
        .def_readonly("value", &ParameterizationSpecPy::value)
        .def("__int__", [](const ParameterizationSpecPy& s) { return s.value; })
        .def("__index__", [](const ParameterizationSpecPy& s) { return s.value; })
        .def("__eq__", [](const ParameterizationSpecPy& a, const ParameterizationSpecPy& b) {
            return a.value == b.value;
        })
        .def("__eq__", [](const ParameterizationSpecPy& a, pybind11::object b) {
            if (pybind11::isinstance<pybind11::int_>(b))
                return a.value == b.cast<int>();
            return false;
        }, pybind11::is_operator())
        .def("__hash__", [](const ParameterizationSpecPy& s) { return s.value; })
        .def("__repr__", [](const ParameterizationSpecPy& s) {
            return std::string("ParameterizationSpec.") +
                   (s.value == 0 ? "FREEPARAMS" : s.value == 1 ? "VSPACE" : "UNKNOWN");
        });
    spec_cls.attr("FREEPARAMS") = ParameterizationSpecPy{0};
    spec_cls.attr("VSPACE") = ParameterizationSpecPy{1};

    pybind11::class_<ctpwa::ThetaSlot>(m, "ThetaSlot")
        .def_readonly("name", &ctpwa::ThetaSlot::name)
        .def_readonly("blockIndex", &ctpwa::ThetaSlot::block_index)
        .def_readonly("resonanceIndex", &ctpwa::ThetaSlot::resonance_index)
        .def_readonly("paramIndex", &ctpwa::ThetaSlot::param_index)
        .def_readonly("initValue", &ctpwa::ThetaSlot::init_value)
        .def_readonly("lower", &ctpwa::ThetaSlot::lower)
        .def_readonly("upper", &ctpwa::ThetaSlot::upper);

    pybind11::class_<ctpwa::ThetaGhost>(m, "ThetaGhost")
        .def_readonly("memberBlock", &ctpwa::ThetaGhost::member_block)
        .def_readonly("memberResonance", &ctpwa::ThetaGhost::member_resonance)
        .def_readonly("memberParam", &ctpwa::ThetaGhost::member_param)
        .def_readonly("ownerSlot", &ctpwa::ThetaGhost::owner_slot);

    pybind11::class_<ctpwa::ThetaConjugateBroadcast>(m, "ThetaConjugateBroadcast")
        .def_readonly("memberBlock", &ctpwa::ThetaConjugateBroadcast::member_block)
        .def_readonly("memberResonance", &ctpwa::ThetaConjugateBroadcast::member_resonance)
        .def_readonly("ownerBlock", &ctpwa::ThetaConjugateBroadcast::owner_block)
        .def_readonly("ownerResonance", &ctpwa::ThetaConjugateBroadcast::owner_resonance);

    pybind11::class_<ctpwa::ThetaBindings>(m, "ThetaBindings")
        .def_property_readonly("slots", [](const ctpwa::ThetaBindings& t) {
            return t.slots;
        })
        .def("names", &ctpwa::ThetaBindings::names, "自由 theta 参数名（按槽顺序）")
        .def("nFree", &ctpwa::ThetaBindings::nFree)
        .def_property_readonly("varEqualGhosts", [](const ctpwa::ThetaBindings& t) {
            return t.var_equal_ghosts;
        })
        .def_property_readonly("conjugateBroadcasts", [](const ctpwa::ThetaBindings& t) {
            return t.conjugate_broadcasts;
        });

    pybind11::class_<ctpwa::CouplingMap>(m, "CouplingMap")
        .def_property_readonly("nAmps", [](const ctpwa::CouplingMap& c) {
            return c.matrix.n_amps;
        })
        .def_property_readonly("nFree", [](const ctpwa::CouplingMap& c) {
            return c.matrix.n_free;
        })
        .def_property_readonly("nChainFree", [](const ctpwa::CouplingMap& c) {
            return c.matrix.n_chain_free;
        })
        .def_property_readonly("nStepFree", [](const ctpwa::CouplingMap& c) {
            return c.matrix.n_step_free;
        })
        .def_property_readonly("isComplexLinear", [](const ctpwa::CouplingMap& c) {
            return c.isComplexLinear();
        }, "是否复线性映射（VSPACE 或 n_step_free==0）；否则为 chain×step 乘法因子分解")
        .def_property_readonly("kind", [](const ctpwa::CouplingMap& c) {
            return std::string(c.kind());
        })
        .def_property_readonly("paramNames", [](const ctpwa::CouplingMap& c) {
            return c.param_names;
        })
        .def_property_readonly("ampChain", [](const ctpwa::CouplingMap& c) {
            return c.matrix.amp_chain;
        })
        .def_property_readonly("ampChainRatio", [](const ctpwa::CouplingMap& c) {
            return c.matrix.amp_chain_ratio;
        })
        .def_property_readonly("ampStepParams", [](const ctpwa::CouplingMap& c) {
            return c.matrix.amp_step_params;
        })
        .def_property_readonly("chainNames", [](const ctpwa::CouplingMap& c) {
            return c.matrix.chain_names;
        });

    pybind11::class_<ctpwa::Profile>(m, "Profile")
        .def_readonly("nChains", &ctpwa::Profile::n_chains)
        .def_readonly("nWaves", &ctpwa::Profile::n_waves)
        .def_readonly("nBlocks", &ctpwa::Profile::n_blocks)
        .def_readonly("nAmplitudes", &ctpwa::Profile::n_amplitudes)
        .def_readonly("nSlGroups", &ctpwa::Profile::n_sl_groups)
        .def_readonly("nPartialWaves", &ctpwa::Profile::n_partial_waves)
        .def_readonly("nSlTotal", &ctpwa::Profile::n_sl_total)
        .def_readonly("nSigmaTotal", &ctpwa::Profile::n_sigma_total)
        .def_readonly("nTheta", &ctpwa::Profile::n_theta)
        .def_property_readonly("slcombsPerJp", [](const ctpwa::Profile& p) {
            return p.slcombs_per_jp;
        })
        .def_property_readonly("nsigmaPerJp", [](const ctpwa::Profile& p) {
            return p.nsigma_per_jp;
        });

    pybind11::class_<ctpwa::ParameterPlan>(m, "ParameterPlan")
        .def_property_readonly("spec", [](const ctpwa::ParameterPlan& p) {
            return ParameterizationSpecPy{static_cast<int>(p.spec)};
        })
        .def_property_readonly("specName", [](const ctpwa::ParameterPlan& p) {
            return std::string(ctpwa::parameterizationSpecName(p.spec));
        })
        .def("nVector", &ctpwa::ParameterPlan::nVector)
        .def("nTheta", &ctpwa::ParameterPlan::nTheta)
        .def("nParams", &ctpwa::ParameterPlan::nParams)
        .def("paramNames", &ctpwa::ParameterPlan::paramNames,
             "完整拟合参数名（耦合名 + theta 名，与 analysis.getParamNames() 同序）")
        .def("couplingParamNames", &ctpwa::ParameterPlan::couplingParamNames)
        .def("thetaParamNames", &ctpwa::ParameterPlan::thetaParamNames)
        .def_property_readonly("coupling", [](const ctpwa::ParameterPlan& p) {
            return p.coupling;
        })
        .def_property_readonly("theta", [](const ctpwa::ParameterPlan& p) {
            return p.theta;
        })
        .def_property_readonly("profile", [](const ctpwa::ParameterPlan& p) {
            return p.profile;
        });

    pybind11::class_<DecayInfo>(m, "decayinfo")
        .def(pybind11::init<const std::string&>(), pybind11::arg("config_file") = "config.yml")
        .def("isValid", &DecayInfo::isValid)
        .def("errors", [](const DecayInfo& d) { return d.errors(); },
             "构造期收集的解析/校验错误（ConfigParser + 模型级校验）")
        .def("profile", [](const DecayInfo& d) { return d.profile(); },
             "静态模型计数 Profile（与参数化无关）")
        .def("parameterPlan",
             [](const DecayInfo& d, pybind11::object spec_obj) -> ctpwa::ParameterPlan {
                 ctpwa::ParameterizationSpec spec =
                     ctpwa::ParameterizationSpec::FREEPARAMS;
                 if (!spec_obj.is_none()) {
                     if (pybind11::isinstance<ParameterizationSpecPy>(spec_obj)) {
                         const int mode = spec_obj.cast<ParameterizationSpecPy>().value;
                         if (!ctpwa::parameterizationSpecFromInt(mode, &spec))
                             throw std::invalid_argument(
                                 "DecayInfo.parameterPlan: invalid spec value " +
                                 std::to_string(mode));
                     } else if (pybind11::isinstance<pybind11::int_>(spec_obj)) {
                         int mode = spec_obj.cast<int>();
                         if (!ctpwa::parameterizationSpecFromInt(mode, &spec))
                             throw std::invalid_argument(
                                 "DecayInfo.parameterPlan: invalid fit_mode " +
                                 std::to_string(mode) +
                                 " (expected 0=FREEPARAMS, 1=VSPACE)");
                     } else {
                         throw pybind11::type_error(
                             "parameterPlan(spec): expected None, int or ParameterizationSpec");
                     }
                 }
                 return d.parameterPlan(spec);
             },
             pybind11::arg("spec") = pybind11::none(),
             "返回指定参数化的不可变 ParameterPlan（默认 FREEPARAMS）；"
             "spec 可为 None、0/1 或 ParameterizationSpec。")
        .def("nAmplitudes", &DecayInfo::nAmplitudes)
        .def("nFreeParams", &DecayInfo::nFreeParams)
        .def("amplitudeNames", &DecayInfo::amplitudeNames)
        .def("paramNames", &DecayInfo::paramNames)
        .def("resonanceNames", &DecayInfo::resonanceNames)
        .def("resonanceParamNames", &DecayInfo::resonanceParamNames)
        .def("hasCouplingMatrix", &DecayInfo::hasCouplingMatrix)
        .def("print", &DecayInfo::print, pybind11::arg("level") = 1,
             "0=总览 1=链概览(默认) 2=链明细+完整链串 3=全部振幅")
        .def("summary", &DecayInfo::summary, "只打总览(粒子/链数/振幅数/链串数)")
        .def("chains", &DecayInfo::chains, "分层浏览: 返回 [ChainView, ...]")
        .def("exactchains", &DecayInfo::exactchains,
             pybind11::arg("chain") = -1, pybind11::arg("containing") = "",
             "完整链串(chains_exact 格式); chain<0=全部链, containing 非空时过滤")
        .def("printExactChains", &DecayInfo::printExactChains,
             pybind11::arg("containing") = "",
             "扁平打印全部完整链串(一行一条, 首行 # 计数); 可直接存为 chains_exact 外部文件")
        .def("printParamNames", &DecayInfo::printParamNames,
             pybind11::arg("containing") = "",
             "扁平打印全部拟合参数名(chain×step: 链/步耦合 + 末尾 θ 段; 下标与 parameters.txt 一致)")
        .def("amplitudes", &DecayInfo::amplitudes,
             pybind11::arg("chain") = -1, pybind11::arg("resonance") = "",
             "波名(_LS 格式); chain<0=全部链, resonance 非空时按名字子串过滤");

    // ---- M2/2A：运行期（RuntimeSpec/RuntimeBuilder/AmpEvaluator/AmplitudeRuntime） ----
    pybind11::class_<ctpwa::RuntimeSpec>(m, "RuntimeSpec")
        // 注意：nvcc + pybind11 3 下 pybind11::init(factory) 存在模板二义性；
        // 这里用真实 C++ 构造函数绑定，避免 factory 特化。
        .def(pybind11::init<const std::string&, int, const std::string&,
                            int64_t, int, const std::string&, bool>(),
             pybind11::arg("backend") = "auto",
             pybind11::arg("device") = 0,
             pybind11::arg("precision") = "auto",
             pybind11::arg("batch_size") = 0,
             pybind11::arg("n_gpus") = 1,
             pybind11::arg("mode") = "batch",
             pybind11::arg("streaming") = false,
             "RuntimeSpec(backend='auto', device=0, precision='auto', "
             "batch_size=0, n_gpus=1, mode='batch', streaming=False)：运行期策略。\n"
             "**内部/不稳定计划元数据（Phase 2C）**：mode 支持 batch|fit_resident|toymc；"
             "batch/toymc 仅单设备，fit_resident 允许 n_gpus>=1/device∈[0,n_gpus) 与"
             "streaming；event_layout 仅 C++ 内部设置（hasEventLayout 只读）。")
        .def_property_readonly("backend", [](const ctpwa::RuntimeSpec& s) {
            return std::string(ctpwa::runtimeBackendName(s.backend));
        })
        .def_property_readonly("precision", [](const ctpwa::RuntimeSpec& s) {
            return std::string(ctpwa::runtimePrecisionName(s.precision));
        })
        .def_readonly("device", &ctpwa::RuntimeSpec::device)
        .def_property_readonly("nGpus", [](const ctpwa::RuntimeSpec& s) {
            return s.n_gpus;
        })
        .def_property_readonly("n_gpus", [](const ctpwa::RuntimeSpec& s) {
            return s.n_gpus;
        })
        .def_property_readonly("batchSize", [](const ctpwa::RuntimeSpec& s) {
            return s.batch_size;
        })
        .def_property_readonly("batch_size", [](const ctpwa::RuntimeSpec& s) {
            return s.batch_size;
        })
        .def_property_readonly("batchMode", [](const ctpwa::RuntimeSpec& s) {
            return s.mode != ctpwa::RuntimeMode::FitResident;
        })
        .def_property_readonly("mode", [](const ctpwa::RuntimeSpec& s) {
            return std::string(ctpwa::runtimeModeName(s.mode));
        })
        .def_property_readonly("streaming", [](const ctpwa::RuntimeSpec& s) {
            return s.streaming;
        })
        .def_property_readonly("hasEventLayout", [](const ctpwa::RuntimeSpec& s) {
            return s.event_layout.has_value();
        })
        .def("__repr__", [](const ctpwa::RuntimeSpec& s) {
            return std::string("RuntimeSpec(backend=") +
                   ctpwa::runtimeBackendName(s.backend) + ", precision=" +
                   ctpwa::runtimePrecisionName(s.precision) +
                   ", device=" + std::to_string(s.device) +
                   ", n_gpus=" + std::to_string(s.n_gpus) +
                   ", batch_size=" + std::to_string(s.batch_size) +
                   ", mode=" + ctpwa::runtimeModeName(s.mode) +
                   ", streaming=" + (s.streaming ? "True" : "False") + ")";
        });

    pybind11::class_<ctpwa::AmplitudeDerivativeBlock>(m, "AmplitudeDerivativeBlock")
        .def_readonly("blockIndex", &ctpwa::AmplitudeDerivativeBlock::block_index)
        .def_readonly("site", &ctpwa::AmplitudeDerivativeBlock::site)
        .def_readonly("nSl", &ctpwa::AmplitudeDerivativeBlock::n_sl)
        .def_readonly("nFree", &ctpwa::AmplitudeDerivativeBlock::n_free)
        .def_property_readonly("freeGlobalIndices",
            [](const ctpwa::AmplitudeDerivativeBlock& b) {
                return b.free_global_indices;
            });

    pybind11::class_<ctpwa::AmpEvaluator>(m, "AmpEvaluator")
        .def("intensity",
             [](ctpwa::AmpEvaluator& e, pybind11::object momenta,
                pybind11::object params) {
                 return vector_to_cpu_tensor(
                     e.intensity(to_momenta_batch(momenta), to_param_vector(params)));
             },
             pybind11::arg("momenta"), pybind11::arg("params"),
             "intensity(momenta, params) -> CPU float64 [N]：内部稳定窄接口；\n"
             "独立 owning runtime 的求值入口。\n"
             "momenta=[N,n_final,4] CPU float64（顺序=finalStateOrder），"
             "params=[2*nVector+nTheta] CPU float64。")
        .def("intensityForwardOnly",
             [](ctpwa::AmpEvaluator& e, pybind11::object momenta,
                pybind11::object params) {
                 return vector_to_cpu_tensor(
                     e.intensityForwardOnly(to_momenta_batch(momenta), to_param_vector(params)));
             },
             pybind11::arg("momenta"), pybind11::arg("params"),
             "**内部/不稳定测试 API**：forward-only 强度（任意 θ，值路径不算 dF）；"
             "内部稳定窄接口仍是 intensity。")
        .def("intensityForwardOnlyDevice",
             [](ctpwa::AmpEvaluator& e, pybind11::object momenta,
                pybind11::object params) {
                 auto v = e.intensityForwardOnlyDevice(
                     to_momenta_batch(momenta), to_param_vector(params));
                 auto opts = torch::TensorOptions().dtype(torch::kFloat64)
                     .device(torch::kCUDA, v.device);
                 if (!v.data) return torch::empty({0}, opts);
                 return torch::from_blob(const_cast<double*>(v.data),
                                         {v.n_events}, opts);
             },
             pybind11::arg("momenta"), pybind11::arg("params"),
             pybind11::keep_alive<0, 1>(),
             "**内部/不稳定测试 API**：返回 device 强度视图（CUDA tensor，不 D2H）；"
             "有效窗口至下一次求值；Tensor 持住 evaluator 生命周期。")
        .def("batchDfPeakBytesPerGpu",
             [](ctpwa::AmpEvaluator& e) {
                 return e.batchDfPeakBytesPerGpu();
             },
             "**内部/不稳定诊断**：最近 batch 的 AmpCalc dF 峰值字节（逐 GPU）。")
        .def("intensityForwardOnlyDeviceFromDevice",
             [](ctpwa::AmpEvaluator& e, torch::Tensor momenta,
                pybind11::object params) {
                 TORCH_CHECK(momenta.is_cuda(),
                     "intensityForwardOnlyDeviceFromDevice: momenta must be CUDA");
                 TORCH_CHECK(momenta.scalar_type() == torch::kFloat64,
                     "intensityForwardOnlyDeviceFromDevice: momenta must be float64");
                 TORCH_CHECK(momenta.dim() == 3 && momenta.size(2) == 4,
                     "intensityForwardOnlyDeviceFromDevice: momenta must be [N,n_final,4]");
                 auto tn = momenta.contiguous();
                 ctpwa::DeviceMomentaBatchView view;
                 view.data = tn.data_ptr<double>();
                 view.n_events = static_cast<int>(tn.size(0));
                 view.n_final = static_cast<int>(tn.size(1));
                 view.device = static_cast<int>(tn.device().index());
                 auto v = e.intensityForwardOnlyDevice(view, to_param_vector(params));
                 auto opts = torch::TensorOptions().dtype(torch::kFloat64)
                     .device(torch::kCUDA, v.device);
                 if (!v.data) return torch::empty({0}, opts);
                 return torch::from_blob(const_cast<double*>(v.data),
                                         {v.n_events}, opts);
             },
             pybind11::arg("momenta"), pybind11::arg("params"),
             pybind11::keep_alive<0, 1>(),
             "**内部/不稳定测试 API**：device 末态动量输入（CUDA [N,n_final,4]）；"
             "返回 device 强度视图（不 D2H）；Tensor 持住 evaluator 生命周期。")
        .def("nVector", &ctpwa::AmpEvaluator::nVector)
        .def("nTheta", &ctpwa::AmpEvaluator::nTheta)
        .def_property_readonly("spec", [](const ctpwa::AmpEvaluator& e) {
            return e.spec();
        })
        .def_property_readonly("resolvedSpec", [](const ctpwa::AmpEvaluator& e) {
            return resolved_spec_dict(e.resolvedSpec());
        })
        .def_property_readonly("lastPlan", [](const ctpwa::AmpEvaluator& e) {
            return plan_info_dict(e.lastPlan());
        })
        .def_property_readonly("programSummary", [](const ctpwa::AmpEvaluator& e) {
            return program_summary_dict(e.program());
        });

    pybind11::class_<ctpwa::AmplitudeRuntime>(
        m, "AmplitudeRuntime",
        "**内部/不稳定测试 API（非稳定公共接口）**：供 M2/G2A 隔离与内部拟合接口测试\n"
        "使用；内部稳定窄接口是 AmpEvaluator.intensity。该类型及字段可能随 M2 2C\n"
        "及后续演进调整，外部代码不应依赖。")
        .def("intensity",
             [](ctpwa::AmplitudeRuntime& r, pybind11::object momenta,
                pybind11::object params) {
                 return vector_to_cpu_tensor(
                     r.intensity(to_momenta_batch(momenta), to_param_vector(params)));
             },
             pybind11::arg("momenta"), pybind11::arg("params"),
             "**内部/不稳定测试 API（非稳定公共接口）**：返回 CPU float64 [N]；\n"
             "内部稳定窄接口请用 AmpEvaluator.intensity。可能随 M2 2C/后续调整。")
        .def("intensityForwardOnly",
             [](ctpwa::AmplitudeRuntime& r, pybind11::object momenta,
                pybind11::object params) {
                 return vector_to_cpu_tensor(
                     r.intensityForwardOnly(to_momenta_batch(momenta), to_param_vector(params)));
             },
             pybind11::arg("momenta"), pybind11::arg("params"),
             "**内部/不稳定测试 API**：forward-only 强度（任意 θ，值路径不算 dF）。")
        .def("evaluateAmplitudes",
             [](ctpwa::AmplitudeRuntime& r, pybind11::object momenta,
                pybind11::object params) {
                 r.evaluateAmplitudes(to_momenta_batch(momenta),
                                      to_param_vector(params));
             },
             pybind11::arg("momenta"), pybind11::arg("params"),
             "**内部/不稳定测试 API（非稳定公共接口）**：内部拟合接口，计算并将 A 表\n"
             "保留在本 runtime workspace（不返回指针）；内部稳定窄接口是\n"
             "AmpEvaluator.intensity。可能随 M2 2C/后续调整。")
        .def("amplitudeDerivatives",
             [](ctpwa::AmplitudeRuntime& r, pybind11::object momenta,
                pybind11::object params) {
                 return r.amplitudeDerivatives(to_momenta_batch(momenta),
                                               to_param_vector(params));
             },
             pybind11::arg("momenta"), pybind11::arg("params"),
             "**内部/不稳定测试 API（非稳定公共接口）**：内部拟合接口，触发 ∂A/∂θ\n"
             "并返回各 block 的布局描述（数值留在 workspace）；内部稳定窄接口是\n"
             "AmpEvaluator.intensity。可能随 M2 2C/后续调整。")
        .def("nVector", &ctpwa::AmplitudeRuntime::nVector)
        .def("nTheta", &ctpwa::AmplitudeRuntime::nTheta)
        .def_property_readonly("spec", [](const ctpwa::AmplitudeRuntime& r) {
            return r.spec();
        })
        .def_property_readonly("resolvedSpec", [](const ctpwa::AmplitudeRuntime& r) {
            return resolved_spec_dict(r.resolvedSpec());
        })
        .def_property_readonly("lastPlan", [](const ctpwa::AmplitudeRuntime& r) {
            return plan_info_dict(r.lastPlan());
        })
        .def_property_readonly("programSummary", [](const ctpwa::AmplitudeRuntime& r) {
            return program_summary_dict(r.program());
        })
        // Phase 2C 内部/不稳定诊断：fit runtime 的计划快照与内存报告（普通
        // batch/ToyMC runtime 返回 None / 空 list）。
        .def_property_readonly("hasFitPlan", &ctpwa::AmplitudeRuntime::hasFitPlan,
             "**内部/不稳定**：是否持有 FitExecutionPlan（makeFitRuntime(plan)）。")
        .def_property_readonly("fitPlan", [](const ctpwa::AmplitudeRuntime& r) {
            return r.hasFitPlan()
                       ? pybind11::object(fit_plan_info_dict(r.fitPlan()))
                       : pybind11::object(pybind11::none());
        }, "**内部/不稳定**：FitExecutionPlan 诊断摘要（无计划为 None）。")
        .def_property_readonly("fitRuntimeCacheBytesPerGpu",
             &ctpwa::AmplitudeRuntime::fitRuntimeCacheBytesPerGpu,
             "**内部/不稳定**：AmpCalc 持久缓存峰值 + cas 辅助表峰值（逐卡）。")
        .def_property_readonly("fitAmpCalcCacheBytesPerGpu",
             &ctpwa::AmplitudeRuntime::fitAmpCalcCacheBytesPerGpu,
             "**内部/不稳定**：AmpCalc 持久缓存峰值（逐卡）。")
        .def_property_readonly("fitCasAuxPeakBytesPerGpu",
             &ctpwa::AmplitudeRuntime::fitCasAuxPeakBytesPerGpu,
             "**内部/不稳定**：cas 辅助表（momenta 等）峰值之和（逐卡）。")
        .def_property_readonly("fitSlTablePeakBytesPerGpu",
             &ctpwa::AmplitudeRuntime::fitSlTablePeakBytesPerGpu,
             "**内部/不稳定**：SL 主表同时峰值（逐卡；resident 物化后更新）。")
        .def_property_readonly("fitSlScratchPeakBytesPerGpu",
             &ctpwa::AmplitudeRuntime::fitSlScratchPeakBytesPerGpu,
             "**内部/不稳定**：computeSLAmps 瞬时 scratch 峰值（逐卡）。")
        // Phase 2C v2.1：唯一 batch-scan 上下文内存报告（无 scan context 返回空
        // list；普通 batch runtime 恒为空）。
        .def_property_readonly("fitScanRuntimeCacheBytesPerGpu",
             &ctpwa::AmplitudeRuntime::fitScanRuntimeCacheBytesPerGpu,
             "**内部/不稳定**：唯一 scan context 的 runtime cache 上界（ampcalc+"
             "SL 主表+aux+scratch；与计划 scan_runtime_cache 同口径）。")
        .def_property_readonly("fitScanSlTablePeakBytesPerGpu",
             &ctpwa::AmplitudeRuntime::fitScanSlTablePeakBytesPerGpu,
             "**内部/不稳定**：scan context 全链 SL 主表峰值之和（逐卡）。")
        .def_property_readonly("fitScanSlAuxPeakBytesPerGpu",
             &ctpwa::AmplitudeRuntime::fitScanSlAuxPeakBytesPerGpu,
             "**内部/不稳定**：scan context cas 辅助表峰值之和（逐卡）。")
        .def_property_readonly("fitScanSlScratchPeakBytesPerGpu",
             &ctpwa::AmplitudeRuntime::fitScanSlScratchPeakBytesPerGpu,
             "**内部/不稳定**：scan context computeSLAmps scratch 峰值（逐卡）。")
        .def_property_readonly("fitScanAmpCalcCacheBytesPerGpu",
             &ctpwa::AmplitudeRuntime::fitScanAmpCalcCacheBytesPerGpu,
             "**内部/不稳定**：scan context AmpCalc 持久缓存峰值（含多卡 reduce scratch）。")
        .def_property_readonly("fitScanReduceScratchBytesPerGpu",
             &ctpwa::AmplitudeRuntime::fitScanReduceScratchBytesPerGpu,
             "**内部/不稳定**：scan context 多卡 reduce scratch（primary 的 n_theta*8；"
             "为 fitScanAmpCalcCacheBytes 的子集，不是加项）。")
        // Phase 2C v2.2：batch API 上下文内存报告（fit runtime 懒建；仅 device 0）。
        .def_property_readonly("fitBatchApiCachePeakBytesPerGpu",
             &ctpwa::AmplitudeRuntime::fitBatchApiCachePeakBytesPerGpu,
             "**内部/不稳定**：batch API 上下文缓存峰值（fit runtime 懒建；非 fit 为空；"
             "fit 返回 size=n_gpus，仅 device 0 非零：ampcalc+SL+aux+scratch+批缓冲"
             "高水位；与计划 batch_api_cache 同口径）。");

    pybind11::class_<ctpwa::RuntimeBuilder>(m, "RuntimeBuilder")
        // 同上：用重载构造函数而非 pybind11::init(factory)，兼容 nvcc 编译。
        .def(pybind11::init<const DecayInfo&>(), pybind11::arg("decay_info"),
             "RuntimeBuilder(decay_info)：plan 缺省 = FREEPARAMS。")
        .def(pybind11::init<const DecayInfo&, int>(),
             pybind11::arg("decay_info"), pybind11::arg("fit_mode"),
             "RuntimeBuilder(decay_info, fit_mode)：fit_mode 0=FREEPARAMS, 1=VSPACE。")
        .def(pybind11::init<const DecayInfo&, const ctpwa::ParameterPlan&>(),
             pybind11::arg("decay_info"), pybind11::arg("plan"),
             "RuntimeBuilder(decay_info, plan)：从显式 ParameterPlan 构建。")
        .def(pybind11::init<const DecayInfo&, std::nullptr_t>(),
             pybind11::arg("decay_info"), pybind11::arg("plan"),
             "RuntimeBuilder(decay_info, None)：plan=None 等价于 FREEPARAMS。")
        .def("makeEvaluator",
             [](const ctpwa::RuntimeBuilder& rb, pybind11::object spec_obj) {
                 const auto spec = parse_runtime_spec_arg(spec_obj);
                 return std::make_unique<ctpwa::AmpEvaluator>(
                     rb.makeEvaluator(spec));
             },
             pybind11::arg("spec") = pybind11::none(),
             "创建独立的 owning AmpEvaluator（move-only；每次调用新 runtime/workspace）。")
        .def("makeRuntime",
             [](const ctpwa::RuntimeBuilder& rb, pybind11::object spec_obj) {
                 return rb.makeRuntime(parse_runtime_spec_arg(spec_obj));
             },
             pybind11::arg("spec") = pybind11::none(),
             "**内部/不稳定测试 API（非稳定公共接口）**：创建独立 AmplitudeRuntime\n"
             "（每次调用新实例、不共享可变状态）；内部稳定窄接口是\n"
             "AmpEvaluator.intensity；可能随 M2 2C/后续调整。新代码请用 makeEvaluator。")
        .def_property_readonly("profile", [](const ctpwa::RuntimeBuilder& rb) {
            return rb.program().profile();
        })
        .def_property_readonly("finalStateOrder", [](const ctpwa::RuntimeBuilder& rb) {
            return rb.program().finalStateOrder();
        })
        .def_property_readonly("nVector", [](const ctpwa::RuntimeBuilder& rb) {
            return rb.program().nVector();
        })
        .def_property_readonly("nTheta", [](const ctpwa::RuntimeBuilder& rb) {
            return rb.program().nTheta();
        })
        .def_property_readonly("nAmplitudes", [](const ctpwa::RuntimeBuilder& rb) {
            return rb.program().nAmplitudes();
        })
        .def_property_readonly("nPolarizations", [](const ctpwa::RuntimeBuilder& rb) {
            return rb.program().nPolarizations();
        })
        .def_property_readonly("programSummary", [](const ctpwa::RuntimeBuilder& rb) {
            return program_summary_dict(rb.program());
        });

    pybind11::class_<DeviceManager>(m, "dev")
        .def(pybind11::init<>())
        .def("detect", &DeviceManager::detect)
        .def("numDevices", &DeviceManager::numDevices)
        .def("hasDevices", &DeviceManager::hasDevices)
        .def("print", &DeviceManager::print)
        .def("deviceName", [](const DeviceManager& dm, int i) {
            return dm.device(i).name; })
        .def("deviceMemoryTotal", [](const DeviceManager& dm, int i) {
            return dm.device(i).total_memory; })
        .def("deviceMemoryFree", [](const DeviceManager& dm, int i) {
            return dm.device(i).free_memory; })
        .def("deviceFreeMemoryKnown", [](const DeviceManager& dm, int i) {
            return dm.device(i).free_memory_known; },
             "detect() 时空闲显存查询是否成功（B3：未知不得回退总显存）")
        .def("deviceComputeCapability", [](const DeviceManager& dm, int i) {
            const auto& d = dm.device(i);
            return std::make_pair(d.cc_major, d.cc_minor); })
        .def("estimateMemory", [](const DeviceManager& dm, int n_events,
                                   int n_amps, int n_pol, int n_sl, int n_part,
                                   bool has_bkg) {
            auto m = dm.estimate(n_events, n_amps, n_pol, n_sl, n_part, has_bkg);
            return std::make_pair(m.total_bytes_gpu, m.total_bytes_other); })
        .def("checkCapacity", [](const DeviceManager& dm,
                                  std::vector<int> events_per_gpu,
                                  int n_amps, int n_pol, int n_sl, int n_part,
                                  bool has_bkg) {
            auto r = dm.checkCapacity(events_per_gpu, n_amps, n_pol, n_sl,
                                      n_part, has_bkg);
            return std::make_tuple((int)r.overall, r.failing_device,
                                   r.failing_buffer, r.required_bytes,
                                   r.available_bytes); })
        .def("checkCapacityDetailed", [](const DeviceManager& dm,
                                          std::vector<int> events_per_gpu,
                                          int n_amps, int n_pol, int n_sl,
                                          int n_part, bool has_bkg) {
            auto r = dm.checkCapacity(events_per_gpu, n_amps, n_pol, n_sl,
                                      n_part, has_bkg);
            pybind11::dict d;
            d["overall"] = (int)r.overall;
            d["failingDevice"] = r.failing_device;
            d["failingBuffer"] = r.failing_buffer;
            d["requiredBytes"] = r.required_bytes;
            d["availableBytes"] = r.available_bytes;
            d["capacityKnown"] = r.capacity_known;
            d["skipAllowed"] = r.skip_allowed;
            d["skipAllowedByHelper"] = capacity_skip_allowed(r);
            return d;
        },
             "**内部/不稳定**：checkCapacity 详细结果（含 B3/CTPWA_SKIP_MEM_CHECK 语义："
             "capacityKnown / skipAllowed / skipAllowedByHelper）。")
        .def("complexSize", &DeviceManager::complexSize)
        .def("setComplexPrecision", [](DeviceManager& dm, int p) {
            dm.setComplexPrecision(p == 0 ? ComplexPrecision::Float
                                          : ComplexPrecision::Double); })
        .def("complexPrecision", [](const DeviceManager& dm) {
            return (int)dm.complexPrecision(); })
        .def("compiledPrecision", [](const DeviceManager&) {
            return std::string(PRECISION_NAME); })
        .def("setAmplitudeBytes", &DeviceManager::setAmplitudeBytes,
             pybind11::arg("bytes"), "设置运行时驻留振幅 A 的每元素字节数（8/16）")
        .def("amplitudeBytes", &DeviceManager::amplitudeBytes);

    pybind11::class_<analysis>(m, "analysis")
        .def(pybind11::init<const std::string&, int>(),
             pybind11::arg("config_file") = "config.yml",
             pybind11::arg("fit_mode") = 0,
             "analysis(config_file='config.yml', fit_mode=0): fit_mode 0=FREEPARAMS "
             "(chain×step, 默认), 1=VSPACE (逐振幅)。参数化在构造期决定，"
             "需要 VSPACE 必须在此处传 1。无效配置/模型或非法 fit_mode 在构造期抛 RuntimeError。")
        .def("getDecayInfo", [](const analysis& a) { return a.getDecayInfo(); },
             "返回本 analysis 共享的不可变静态模型 DecayInfo")
        .def("getNLL", &analysis::getNLL, pybind11::arg("params"),
             "Compute NLL. params: [real(v), imag(v), theta] float64")
        .def("release", &analysis::release,
             "释放本对象持有的全部设备资源并标记为不可用；析构时自动调用。"
             "长进程反复构造 analysis 时无需依赖进程退出回收显存。")
        // Phase 2C 内部/不稳定诊断：Fit/Resident ExecutionPlan 与 MemoryLedger 对账。
        .def("_fit_plan", [](const analysis& a) {
                 return ctpwa::fitPlanDict(a.fitPlan());
             },
             "**内部/不稳定**：Fit/Resident ExecutionPlan 诊断视图（Phase 2C）。")
        .def("_memory_ledger", [](const analysis& a) {
                 return ctpwa::memoryLedgerDict(a.memoryLedger());
             },
             "**内部/不稳定**：MemoryLedger 对账视图（verify 不通过时抛 RuntimeError）。")
        .def("setFitMode", &analysis::setFitMode, pybind11::arg("mode"),
             "Set fit mode: 0=FREEPARAMS (chain×step, default), 1=VSPACE (direct amplitudes). "
             "fit_mode 在构造期由 ParameterPlan 固定：传入与构造期相同的模式为 no-op；"
             "传入不同模式或非法值抛 RuntimeError（不会改变 getFitMode/getNVector/"
             "getParamNames 或实际参数化）。需要 VSPACE 请用 ctpwa.analysis(config, 1)。")
        .def("getFitMode", &analysis::getFitMode)
        .def("getNVector", &analysis::getNVector)
        .def("getNFreeTheta", &analysis::getNFreeTheta)
        .def("getNParams", &analysis::getNParams)
        .def("getParamNames", &analysis::getParamNames)
        .def("getSLVectors", &analysis::getSLVectors)
        .def("getLegends", &analysis::getLegends,
             "config legends 规则按展开链顺序解析出的图例名列表 (getLegends())")
        .def("writeResult",
             [](analysis& a, torch::Tensor params, const std::string& filename,
                int is_saved_weight, std::vector<int> waves, pybind11::object hessian,
                const std::string& schema_profile) {
                 torch::Tensor h;
                 if (!hessian.is_none()) h = hessian.cast<torch::Tensor>();
                 a.writeResult(params, filename, is_saved_weight, waves, h,
                               schema_profile);
             },
             pybind11::arg("params"), pybind11::arg("filename"),
             pybind11::arg("is_saved_weight") = 0,
             pybind11::arg("waves") = std::vector<int>(),
             pybind11::arg("hessian") = pybind11::none(),
             pybind11::arg("schema_profile") = "1.0",
             "Save weights/histograms (ROOT objects written via rootio). waves: 可选分波下标子集, "
             "只画 |Σ_{i∈S}A_i·v_i|² 的分布"
             "（空=全部）; is_saved_weight=1 时额外导出逐事件 TTree（经 rootio 写出）. "
             "hessian: 可选统一 Hessian, 给了就顺便写 interference_rec_err/"
             "interference_gen_err（参数误差, 省一次 Hessian 计算）; "
             "schema_profile: 输出 schema 版本, 默认 '1.0'（当前仅支持 '1.0'）")
        .def("getHessian", &analysis::getHessian, pybind11::arg("params"),
             "Full Hessian (2n+P)×(2n+P). params: [real(v), imag(v), theta] float64")
        // Phase 4 / G4：统一拟合目标接口（默认含 NLL 项；nuisance 只属于 Objective
        // 参数布局，不进入 DecayInfo/ParameterPlan）。兼容 API getNLL/getHessian 保留。
        .def("getObjective", &analysis_get_objective,
             pybind11::arg("nuisance_names") = std::vector<std::string>{},
             pybind11::arg("include_nll") = true,
             // Objective 后端持有非 owning analysis*；keep_alive 让返回的 Objective
             // 持住 analysis（self 为参数 1），避免 Objective 比 analysis 活得久时悬空。
             pybind11::keep_alive<0, 1>(),
             "getObjective(nuisance_names=[], include_nll=True): 返回统一拟合目标 "
             "Objective（value/gradient/hessian）；默认含 NLL 项；nuisance_names "
             "只扩展 Objective 参数布局，不修改静态模型/参数计划。")
        // [deprecated · 保留到兼容性 PR F4] 逐事例干涉树；与 writeResult 的
        // saved_weight 撞名，后续合并进 writeResult(..., pairs=...)。重构期间保留
        // 功能并走统一 state 协议；删除另开兼容性 PR。
        .def("writeInterfResult",
             [](analysis& a, torch::Tensor params, const std::string& filename,
                const std::vector<std::vector<int>>& pairs,
                const std::string& schema_profile) {
                 a.writeInterfResult(params, filename, pairs, schema_profile);
             },
             pybind11::arg("params"), pybind11::arg("filename"),
             pybind11::arg("pairs"),
             pybind11::arg("schema_profile") = "1.0",
             "[deprecated] 保存指定波对的逐事件干涉形状到 TTree saved_weight（经 rootio 写出）"
             "(totalweight/weight_<i>/interf_<i>_<j>/末态四动量); pairs=[[i,j],...]。"
             "后续将合并进 writeResult；重构期间保留并走统一状态协议。"
             "schema_profile: 输出 schema 版本, 默认 '1.0'（当前仅支持 '1.0'）")
        .def("getNDevices", &analysis::getNDevices)
        .def("getDataTensor", &analysis::getDataTensor)
        .def("getPhspTensor", pybind11::overload_cast<>(&analysis::getPhspTensor,
             pybind11::const_))
        .def("getPhspTensor", pybind11::overload_cast<int>(&analysis::getPhspTensor,
             pybind11::const_), pybind11::arg("gpu"),
             "读取指定 GPU 的 phsp 振幅；多卡独立重建需遍历 getNDevices() 并拼接。")
        .def("getExtendedVector", [](analysis& a, const torch::Tensor& v) {
                 // 折叠表在构造期上传到主 GPU，coupling kernel 固定在其上 →
                 // 传别的卡的向量会跨卡读表（多卡下非法访问）。这里显式挡住。
#if defined(CTPWA_BACKEND_CPU)
                 TORCH_CHECK(v.device().is_cpu(),
                             "coupling_vector must be a CPU tensor (CPU backend)");
#else
                 TORCH_CHECK(v.is_cuda(), "coupling_vector must be on CUDA");
                 TORCH_CHECK(v.device().index() == a.getParams().primaryDevice(),
                     "coupling_vector 必须位于主 GPU (cuda:",
                     a.getParams().primaryDevice(), ")，当前在 cuda:",
                     v.device().index(), "（折叠表固定在主卡）");
#endif
                 return a.freeParamsToAmplitudes(v);
             },
             pybind11::arg("coupling_vector"),
             "自由耦合向量 (complex [n_free], 主 GPU) → 扩展振幅耦合向量 v_ext "
             "(complex [n_amps])。用于校验 trans/var_equal 折叠与链×步参数化："
             "两模型的 v_ext 相同 ⇔ 拟合结果相同。")
        // .def("getTruthTensor", &analysis::getTruthTensor)
        // [可删·v0.3.22 标记] 中心值 = diag(interference_gen)/Σdiag（ROOT 里就有），
        // 误差是非相干口径、与 ROOT 的 interference_gen_err 不是同一个量。
        // 删除前先把 example/fit.py 的调用改掉。
        .def("getFitFractions", pybind11::overload_cast<torch::Tensor>(
                 &analysis::getFitFractions),
             pybind11::arg("vector"),
             "Fit fractions: FF_i = ∫|A_i|² / Σ_j∫|A_j|² (纯形状份额, 无效率, "
             "只用 phsp_truth → 与效率 MC/归一化无关, 跨实验可比). "
             "配了 phsp_truth_weights 时积分改为 Σw|A_i|² (带模型产生的 truth 样本 "
             "用 w∝1/|M_gen|² 重加权即可当平坦 PHSP MC). "
             "Σ_i FF_i = 1; 绝对分支比 = BF_total × FF_i. "
             "返回 [npartials, 2] = [center, error].")
        .def("getFitFractions", pybind11::overload_cast<torch::Tensor, torch::Tensor>(
                 &analysis::getFitFractions),
             pybind11::arg("vector"), pybind11::arg("hessian"),
             "getFitFractions(vector, hessian): hessian 为可选统一 Hessian "
             "(与拟合 getHessian 同源), 用于误差传播。")
        .def("getEfficiency", pybind11::overload_cast<torch::Tensor>(
                 &analysis::getEfficiency),
             pybind11::arg("vector"),
             "分波效率: ε_i = (Σ_{phsp}w|A_i|²/Σw) / (Σ_{phsp_truth}w|A_i|²/Σw), "
             "phsp(如 cut 后 MC)=带效率样本, phsp_truth=无效率 MC truth, "
             "即分波加权的探测/选择效率 ∫|A_i|²ε(x)dΦ/∫|A_i|²dΦ. "
             "权重来自 phsp_weights / phsp_truth_weights (缺省 w≡1), "
             "统计误差取 S=Σ(w|A_i|²)² (tf-pwa _eval_integral 同款). "
             "依赖拟合结果(振幅形状含共振参数), 用拟合后 vector 计算. "
             "返回 [npartials, 2] = [center, error], "
             "误差 = 参数误差(Jacobian@H⁻¹@Jᵀ) ⊕ MC 统计误差(tf-pwa add_int_error 同款). "
             "缺 phsp 或 phsp_truth 时返回空张量 [0,2].")
        .def("getEfficiency", pybind11::overload_cast<torch::Tensor, torch::Tensor>(
                 &analysis::getEfficiency),
             pybind11::arg("vector"), pybind11::arg("hessian"),
             "getEfficiency(vector, hessian): hessian 为可选统一 Hessian, "
             "用于参数误差传播。")
        .def("getBkgTensor", &analysis::getBkgTensor)
        .def("getBkgWeightsTensor", &analysis::getBkgWeightsTensor)
        .def("saveSLAmps", &analysis::saveSLAmps)
        .def("getMomentaTensor", &analysis::getMomentaTensor, pybind11::arg("cas_idx"), "某 cas 的四动量（调试）")
        .def("getFullVector", &analysis::getFullVector, pybind11::arg("params"), "自由参数 → n_amps 列耦合（CPU，调试）")
        .def("freeParamsToAmplitudes", &analysis::freeParamsToAmplitudes, pybind11::arg("params"), "自由参数 → 84 列耦合（调试）")
        .def("getAllAmpsTensor", &analysis::getAllAmpsTensor, "整段振幅 [nEv][nPol][nAmp]（调试）")
        .def("getWeightsTensor", &analysis::getWeightsTensor, pybind11::arg("which"), "样本权重（调试）")
        .def("getFreeBlockInfo", [](analysis& a) {
            pybind11::list out;
            for (const auto& d : a.getFreeBlockInfo()) {
                pybind11::dict o;
                o["cas_idx"] = d.cas_idx;
                o["site"] = d.site;
                o["nSL"] = d.nSL;
                o["nEv"] = d.nEv;
                o["nSigma"] = d.nSigma;
                o["nPolar"] = d.nPolar;
                o["nNodes"] = d.nNodes;
                o["node_free_mask"] = d.node_free_mask;
                o["L"] = d.L;
                o["S"] = d.S;
                o["slot_names"] = d.slot_names;
                o["all_params"] = d.all_params;
                o["node_mass"] = d.node_mass;
                o["node_bfd"] = d.node_bfd;
                o["node_lmin"] = d.node_lmin;
                o["node_hasbf"] = d.node_hasbf;
                o["node_type"] = d.node_type;
                o["node_param_off"] = d.node_param_off;
                o["node_param_cnt"] = d.node_param_cnt;
                o["node_particle"] = d.node_particle;
                o["node_daug1"] = d.node_daug1;
                o["node_daug2"] = d.node_daug2;
                out.append(o);
            }
            return out;
        }, "自由 block 结构（诊断）")
        .def("getSLAmpsTensor", &analysis::getSLAmpsTensor)
        .def("getConstraintsIndex", &analysis::getConstraintsIndex)
        .def("getConstraintsValues", &analysis::getConstraintsValues)
        .def("getAmplitudeNames", &analysis::getAmplitudeNames)
        .def("getNPolarizations", &analysis::getNPolarizations)
        // 分配台账（泄漏监测 + 真实存活字节观测，见 include/device/AllocLedger.h）
        // enable=None → 只读查询；True → reset 后开启（重新测量窗口）；False → 关闭
        //              （不清空指针表/计数，关闭期间不记账）。reset 入口即 enable=True。
        // CPU 构建：所有 ctpwa::alloc/dealloc 真实记账；CUDA 构建仅在
        // CTPWA_ALLOC_LEDGER=1 时由 wrapper 记账（默认 CUDA 构建不跟踪）。
        .def_static("_alloc_ledger",
             [](pybind11::object enable) {
                 // enable=None → 只查询（不改变开关）；True/False → 重置并开/关
                 if (!enable.is_none()) {
                     const bool on = enable.cast<bool>();
                     if (on) ctpwa::ledger::reset();
                     ctpwa::ledger::setEnabled(on);
                 }
                 const bool enabled = ctpwa::ledger::enabled();
                 auto s = ctpwa::ledger::snapshot();
                 pybind11::dict d;
                 d["enabled"] = enabled;
                 d["live_count"] = s.live_count;
                 d["live_bytes"] = s.live_bytes;
                 d["peak_live_bytes"] = s.peak_live_bytes;
                 d["alloc_bytes"] = s.alloc_bytes;
                 d["total_allocs"] = s.total_allocs;
                 d["total_frees"] = s.total_frees;
                 return d;
             },
             pybind11::arg("enable") = pybind11::none())
        .def("getIntensity", &analysis::getIntensity,
             pybind11::arg("momenta"), pybind11::arg("params"),
             "getIntensity(momenta, params): 任意四动量的逐事件强度 "
             "Σ_pol |Σ_i A_i v_i|²。momenta 为 CPU float64 [N, n_final, 4] "
             "(E,px,py,pz)，末态顺序 = Data.order；返回 CPU float64 [N]。"
             "归一化任意，只保证相对值。")
        .def("generateMC", &analysis::generateMC,
             pybind11::arg("n"), pybind11::arg("params"),
             pybind11::arg("seed") = 0,
             pybind11::arg("mode") = "unweighted",
             pybind11::arg("batch") = 100000,
             pybind11::arg("max_weight") = pybind11::none(),
             pybind11::arg("max_trials") = pybind11::none(),
             "generateMC(n, params, seed=0, mode='unweighted', batch=100000, "
             "max_weight=None, max_trials=None): 用当前模型产生 MC。"
             "unweighted = 平坦相空间 + |M|² 舍选（等权）；"
             "weighted = 平坦事例 + I 权重。返回 dict: "
             "{'events': [N,n_final,4], 'weights': [N] 或空, 'stats': {...}}。")
        .def("writeMC",
             [](analysis& a, torch::Tensor events, const std::string& filename,
                 pybind11::object weights) {
                 if (weights.is_none())
                     a.writeMC(events, filename);
                 else
                     a.writeMC(events, filename, weights);
             },
             pybind11::arg("events"), pybind11::arg("filename"),
             pybind11::arg("weights") = pybind11::none(),
             "writeMC(events, filename, weights=None): .dat (E px py pz) 或 "
             ".root (TTree 'mc'，TLorentzVector 分支；经 rootio 写出)。")
        .def("reCalcAmp", &analysis::reCalcAmp)
        .def("getFreeResParams", &analysis::getFreeResParams)
        .def("isValid", &analysis::isValid);

    // Phase 3 / G3：独立 ToyMC / PhaseSpaceSource / TGenPhaseSpace / EventWriter 绑定。
    // 必须在 DecayInfo/ParameterPlan/RuntimeSpec/analysis 等既有类型之后注册。
    bind_toymc(m);
    // Phase 4 / G4：LikelihoodTerm / Objective / 合成项绑定（analysis 类型已注册）。
    ctpwa::bind_objective(m);
}

// ---------------------------------------------------------------------------
// 模块入口：同一个源码树编出三个可能的模块名
//   -DCTPWA_MODULE_CUDA → _cuda.so   （GPU 后端）
//   -DCTPWA_MODULE_CPU  → _cpu.so    （CPU 后端，纯 g++ 构建）
//   都不定义            → ctpwa.so   （旧式单模块，兼容本地开发）
// pybind11 的文件名与 PyInit_<name> 必须一致，故这里用字面量而不是宏拼接。
// ---------------------------------------------------------------------------
#if defined(CTPWA_MODULE_CUDA)
PYBIND11_MODULE(_cuda, m) { bind_ctpwa(m); }
#elif defined(CTPWA_MODULE_CPU)
PYBIND11_MODULE(_cpu, m) { bind_ctpwa(m); }
#else
PYBIND11_MODULE(ctpwa, m) { bind_ctpwa(m); }
#endif
