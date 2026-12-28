// src/AnalysisWrite.cu — analysis 的结果写出（M2 / Phase 2B：snapshot + 局部视图）
//
// Phase 2B（P2B.4/P2B.5）后的写出协议：
//   * 入口先校验 params / hessian_in（错误发生在任何状态/文件变更之前）；
//   * 把 AnalysisState 的 A/Gram 对齐到 params θ（已有 θ 则跳过重算；无 H 且会写
//     误差时先 getHessian(params)，它自己 ensure 并停在 params θ）；
//   * FitSnapshot snap = state_.snapshot(event_data_)（调用作用域只读；不进入
//     Writer/pybind）；计算阶段（buildFitResult / MatrixIntegrator / MatrixErrors）
//     只读 snap/EventData；ResultBuilder 仍消费 AnalysisContext，但传入的是**局部**
//     EventLayout 副本 + 非 owning AmplitudeStore 视图（MultiGpuStorage::set_views /
//     DevBuffer::view）+ 局部权重/粒子副本，因此其流式分支对 offsets 的改写只落在
//     局部副本上，EventData 保持不可变；
//   * 计算完成、snapshot 作用域结束后才打开 RootResultWriter 并写出 host FitResult；
//     正常成功路径显式 close()（先于成功日志/账本刷新，写盘失败抛异常）；析构仅作
//     异常路径兜底（幂等）。state 仍停在 params θ（A/Gram 一致）。
//   * 两条写出路径都在入口创建 rootio::RootIOOperationScope（顶层操作代次覆盖
//     函数内全部 rootio I/O）；schema_profile 仅支持冻结的 "1.0"。
//   * Phase 2C：输出/流式分块大小全部取 FitExecutionPlan 的 write_result_batch_events
//     / phsp_stream_batch_events（不再查空闲显存或写第二套公式）；写出后刷新
//     MemoryLedger（output_workspace / runtime 峰值等）并 verify。
//   * Phase 2C 复审加固：写出全量设备缓冲（最终结果 / partial / 四动量 /
//     writeInterfResult 的 total+partial+interf+全量上转）按 FitExecutionPlan 的
//     output_* 字节分配（经纯 host 的 WriteMemoryPlan 注入 ResultBuilder），
//     实测每卡 full 峰值高水位写入 output_full_peak_bytes_ → ledger output_full；
//     计划缺失/布局不一致显式抛 std::runtime_error。
#include <Analysis.h>
#include <EventCounts.h>
#include <FitResult.h>
#include <FitSnapshot.h>
#include <RootResultWriter.h>
#include <rootio/RootIO.h>
#include <OutputWorkspace.h>

#include <ResultBuilder.h>
#include <MatrixIntegrator.h>
#include <AmplitudeStore.h>   // 局部非 owning 视图（ResultBuilder 兼容）
#include <EventLayout.h>
#include <DevBuffer.h>        // writeInterfResult 的 RAII 设备缓冲
#include <WriteMemoryPlan.h>  // Phase 2C：全量写出缓冲计划视图（output_full）

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

// 把每卡 phsp 权重拷到 host（按全局 phsp 事件顺序拼接；无权重卡按 1.0）。
// 空数组 = 没有配置 phsp_weights（调用方按"全部 w=1"处理）。
static std::vector<double> loadPhspWeightsToHost(
    const std::vector<double*>& weights,
    const std::vector<std::vector<int>>& events)
{
    if (weights.empty()) return {};
    size_t total = 0;
    for (const auto& ev : events)
        if (!ev.empty()) total += (size_t)ev[0];
    std::vector<double> host(total, 1.0);
    size_t off = 0;
    for (size_t g = 0; g < events.size(); ++g) {
        const int ne = events[g].empty() ? 0 : events[g][0];
        if (ne > 0 && g < weights.size() && weights[g] != nullptr) {
            ctpwa::ensure_device((int)g);
            cudaMemcpy(host.data() + off, weights[g],
                       (size_t)ne * sizeof(double), cudaMemcpyDeviceToHost);
        }
        off += (size_t)ne;
    }
    return host;
}

namespace {

// 窄测试故障注入（仅测试设置；默认零行为）：在写出计算期指定 stage 抛
// std::runtime_error，用于验证异常路径不泄漏设备缓冲、可恢复、状态一致。
// 生产环境不设置 CTPWA_TEST_FAIL_WRITE_INTERF / CTPWA_TEST_FAIL_WRITE_RESULT 时
// 本函数只做一次 getenv，不改变任何行为。合法 stage 见各调用点与测试。
void maybeFailTestStage(const char* env_name, const char* stage)
{
    const char* v = std::getenv(env_name);
    if (v != nullptr && std::strcmp(v, stage) == 0) {
        throw std::runtime_error(std::string("injected test failure: ") +
                                 env_name + "=" + stage);
    }
}

// Phase 2C 复审加固：writeInterfResult 全量缓冲计划 vs 实际布局不一致时的错误文本。
std::string interfPlanMismatch(std::size_t gpu, const char* what,
                               std::size_t plan, std::size_t layout)
{
    return "writeInterfResult: output plan mismatch on gpu " +
           std::to_string(gpu) + " for " + what + " (plan=" +
           std::to_string(plan) + ", layout=" + std::to_string(layout) +
           "); FitExecutionPlan output_interf_* fields are stale or mismatched";
}

// 把 params 完整 host 拷贝进 FitResult（统一参数布局 [Re(v), Im(v), θ]）。
// 正常路径为 float64 [2*nVector + nTheta]；legacy 复向量路径按 [Re..., Im...] 展开。
void fillFitParameters(ctpwa::FitResult& out, const torch::Tensor& params,
                       const std::vector<std::string>& names, int n_vector,
                       int n_theta)
{
    out.parameters.names = names;
    out.parameters.n_vector = n_vector;
    out.parameters.n_theta = n_theta;
    out.parameters.values.clear();
    if (!params.defined() || params.numel() == 0) return;
    torch::Tensor host = params.detach().to(torch::kCPU).contiguous();
    if (host.scalar_type() == torch::kFloat64) {
        const double* p = host.data_ptr<double>();
        out.parameters.values.assign(p, p + host.numel());
    } else if (host.is_complex()) {
        auto vr = torch::view_as_real(host);   // [n, 2] interleaved
        auto re = vr.select(1, 0).to(torch::kFloat64).contiguous();
        auto im = vr.select(1, 1).to(torch::kFloat64).contiguous();
        const double* pr = re.data_ptr<double>();
        const double* pi = im.data_ptr<double>();
        out.parameters.values.reserve((size_t)(re.numel() + im.numel()));
        out.parameters.values.insert(out.parameters.values.end(), pr, pr + re.numel());
        out.parameters.values.insert(out.parameters.values.end(), pi, pi + im.numel());
    } else {
        out.parameters.values.clear();
    }
}

// 把设备上的 n×n 误差张量摊平成 host 行主序块（旧 writeResult 的写出格式）。
ctpwa::FitResult::FitMatrixBlock matrixBlockFromTensor(
    const std::string& name, const torch::Tensor& E, int n)
{
    ctpwa::FitResult::FitMatrixBlock block;
    block.name = name;
    block.n = n;
    block.values.assign((size_t)n * (size_t)n, 0.0);
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j)
            block.values[(size_t)i * (size_t)n + (size_t)j] = E[i][j].item<double>();
    return block;
}

// 把 params 展开成 extended_vector（[Re_v, Im_v, θ] 的 complex v 部分）。
// 校验 params 形状/长度/设备与 θ 数一致；legacy（无耦合矩阵）只允许 nθ==0。
torch::Tensor extendVectorChecked(Parameters& params_mgr,
                                  int n_theta, const torch::Tensor& params,
                                  torch::Device dev)
{
    torch::Tensor extended_vector;
    if (params_mgr.hasCouplingMatrix()) {
        TORCH_CHECK(params.dtype() == torch::kFloat64,
                    "params must be float64 with coupling matrix");
        const auto& cm = params_mgr.couplingMatrix();
        const int ncf = cm.n_free;
        const int na = cm.n_amps;
        TORCH_CHECK(params.numel() == 2 * ncf + n_theta,
            "params size mismatch: got ", params.numel(),
            ", expected ", 2 * ncf + n_theta);
        const int nt = n_theta;
        auto ext = torch::empty({2 * na + nt},
            torch::TensorOptions().dtype(torch::kFloat64).device(dev));
        params_mgr.extendCouplingParams(
            params.data_ptr<double>(), ext.data_ptr<double>(), ncf, nt);
        extended_vector = torch::complex(
            ext.slice(0, 0, na).to(TORCH_FLOAT),
            ext.slice(0, na, 2 * na).to(TORCH_FLOAT));
    } else {
        TORCH_CHECK(params.dtype() == TORCH_COMPLEX,
                    "params must be complex128 in legacy mode");
        TORCH_CHECK(n_theta == 0,
                    "legacy complex params cannot carry free theta (nTheta=",
                    n_theta, ")");
        extended_vector = params_mgr.extendVector(params, dev);
    }
    return extended_vector;
}

}  // namespace

void analysis::writeResult(torch::Tensor params, const std::string& filename,
                           const int is_saved_weight,
                           const std::vector<int>& waves,
                           torch::Tensor hessian_in,
                           const std::string& schema_profile)
{
        // schema_profile 校验在任何状态/文件变更之前（当前仅支持冻结的 v1.0）。
        if (schema_profile != "1.0") {
            throw std::runtime_error(
                "writeResult: unsupported schema_profile '" + schema_profile +
                "' (only '1.0' is supported)");
        }
        // 顶层 rootio 操作代次：覆盖本函数内全部 rootio I/O（含 Hessian 计算期间
        // 可能触发的读取与 writer 的 open/写入/显式 close）。
        ctpwa::rootio::RootIOOperationScope rootio_scope;
        ctpwa::ensure_device(primary_dev_);   // 入口恢复主设备
        auto dev_guard = makeScopeExit([this]() { ctpwa::ensure_device(primary_dev_); });
        TORCH_CHECK(fit_state_.initialized && state_.initialized(),
            "writeResult: analysis not initialized");
        TORCH_CHECK(fit_plan_.n_gpus > 0,
            "writeResult: FitExecutionPlan unavailable (released?)");
        TORCH_CHECK(ctpwa_is_cuda_like(params),
            "params 必须位于当前后端的设备上（CPU 构建用 CPU 张量）");
        TORCH_CHECK(params.defined() && params.dim() == 1,
            "writeResult: params must be 1-dimensional");
        TORCH_CHECK(ctpwa_on_primary(params, primary_dev_),
            "writeResult: params 必须位于主设备 (primary=" +
            std::to_string(primary_dev_) + ")");

        const auto& layout = event_data_.amplitudeLayout();
        const int npartials = (int)layout.nSLvectors.size();
        std::vector<int> wave_mask_host((size_t)npartials, 0);
        bool has_waves = !waves.empty();
        if (has_waves) {
            for (int w : waves) {
                TORCH_CHECK(w >= 0 && w < npartials,
                    "waves 下标越界: ", w, " (partials = ", npartials, ")");
                wave_mask_host[(size_t)w] = 1;
            }
        }

        // ---- 1) 输入校验（错误发生在任何状态/文件变更之前）----
        if (hessian_in.defined() && hessian_in.numel() > 0) {
            TORCH_CHECK(hessian_in.dtype() == torch::kFloat64,
                "hessian 必须是 float64");
            TORCH_CHECK(ctpwa_on_primary(hessian_in, primary_dev_),
                "hessian 必须位于主设备 (primary=" + std::to_string(primary_dev_) + ")");
            TORCH_CHECK(hessian_in.dim() == 2 &&
                        hessian_in.size(0) == getNParams() &&
                        hessian_in.size(1) == getNParams(),
                "hessian 维度与 params 不一致: ", hessian_in.dim() == 2 ? hessian_in.size(0) : -1,
                "x", hessian_in.dim() == 2 ? hessian_in.size(1) : -1,
                " vs ", getNParams(), "x", getNParams());
        }

        torch::Device dev = params.device();
        torch::Tensor extended_vector =
            extendVectorChecked(params_, state_.nTheta(), params, dev);

        // ---- 2) 状态对齐到 params θ（A/Gram 就绪；已同步则冷路径跳过重算）----
        const auto& wr_data_files = config_parser_.getDataFiles();
        const bool want_raw = (std::getenv("CTPWA_WR_NO_INTEGRALS") == nullptr);
        const bool has_phsp = wr_data_files.count("phsp") > 0;
        const bool has_truth = wr_data_files.count("phsp_truth") > 0;
        const bool want_error_block = params_.hasCouplingMatrix() &&
                                      params.dtype() == torch::kFloat64 &&
                                      std::getenv("CTPWA_WR_NO_ERR") == nullptr;
        // integrateInterferenceMatrices 在 want_raw && has_phsp && npartials>0 时
        // 一定产出非空 P_diag（即使 phsp 为空文件，也是长度 npartials 的零向量）；
        // 与旧 writeResult 的 `!P_diag.empty()` 误差块条件等价。
        const bool want_errors = want_error_block && want_raw && has_phsp && npartials > 0;

        torch::Tensor effective_hessian = hessian_in;
        const bool have_explicit_h = hessian_in.defined() && hessian_in.numel() > 0;
        if (want_errors && !have_explicit_h) {
            // 无 H 且会写误差：先算统一 Hessian（它自己 ensure A/Gram 并停在 params θ）。
            effective_hessian = getHessian(params);
        } else {
            prepareStateAtTheta(params, /*need_gram=*/true, /*allow_skip=*/true);
        }

        // ---- 3) snapshot 作用域内只做纯计算（ResultBuilder + 矩阵 + 误差）----
        // 参数/干涉矩阵/误差矩阵/integrals 全部在 snapshot 内填进 host FitResult；
        // 作用域结束后 Writer 只消费 FitResult（不再旁路接收 mi/err_tensors）。
        ctpwa::FitResult fit_result;
        {
            ctpwa::FitSnapshot snap = state_.snapshot(event_data_);
            const auto& snap_events = snap.events();
            ctpwa::InterferenceMatrixResult mi;
            std::vector<torch::Tensor> err_tensors;

            // ResultBuilder 兼容上下文：局部 EventLayout 副本 + 非 owning A 视图 +
            // 局部权重/粒子副本；数据不可变（EventData）。
            ctpwa::EventLayout local_layout = snap_events.layout();
            ctpwa::AmplitudeStore amp_view;
            {
                const auto& A = snap.amplitudes();
                std::vector<ctComplex*> a_ptrs = A.d_all_amplitudes.data();
                std::vector<std::size_t> counts;
                counts.reserve((size_t)snap_events.nGpus());
                for (int g = 0; g < snap_events.nGpus(); ++g) {
                    const auto& off = snap_events.ampOffsets()[(size_t)g];
                    counts.push_back(off.empty() ? 0 : (size_t)off.back());
                }
                amp_view.d_all_amplitudes.set_views(a_ptrs, counts);
                amp_view.nSLvectors = layout.nSLvectors;
                amp_view.n_amplitudes = layout.n_amplitudes;
                amp_view.n_polar = layout.n_polar;
                amp_view.n_polar_total = layout.n_polar_total;
                amp_view.polarization_map = layout.polarization_map;
                amp_view.float_amps = layout.float_amps;
                amp_view.phsp_freed = layout.phsp_freed;
            }
            ctpwa::FitState local_fit_state = fit_state_;
            std::vector<double*> data_w = snap_events.dataWeights();
            std::vector<double*> phsp_w = snap_events.phspWeights();
            std::vector<double*> bkg_w = snap_events.bkgWeights();
            double data_total = snap_events.dataTotalWeight();
            double bkg_int = snap_events.bkgIntegral();
            std::vector<Particle> particles = snap_events.particles();

            ctpwa::AnalysisContext actx;
            actx.config = &config_parser_;
            actx.params = &params_;
            actx.device_mgr = &device_mgr_;
            actx.amp_calc = &runtime_->ampCalc();
            actx.amplitudes = &amp_view;
            actx.event_layout = &local_layout;   // 局部副本：ResultBuilder 流式改写只落这里
            actx.fit_state = &local_fit_state;
            actx.primary_dev = primary_dev_;
            actx.legends = &legends_;
            actx.resonance_names = &resonance_names_;
            actx.data_weights = &data_w;
            actx.phsp_weights = &phsp_w;
            actx.bkg_weights = &bkg_w;
            actx.data_total_weight = &data_total;
            actx.bkg_integral = &bkg_int;
            actx.particles = &particles;
            actx.Vp4_all = &snap_events.momenta();   // 只读四动量视图

            // snapshot θ 的 device 指针（流式分支/批积分显式 θ；nθ==0 时为 nullptr）
            const double* theta_dev_ptr = nullptr;
            if (state_.nTheta() > 0) theta_dev_ptr = snap.theta().data_ptr<double>();

            ctpwa::ResultBuilderOps rb_ops;
            rb_ops.output_workspace = [this](int gpu) -> ctpwa::OutputWorkspace& {
                return outputWorkspace(gpu);
            };
            rb_ops.calculate_amplitudes =
                [this, &local_layout, theta_dev_ptr](
                    const ctpwa::ResultBuilderOps::Vp4All& vp4) {
                    // ResultBuilder 流式分支已把本批 offsets 写入局部 EventLayout
                    // （同一副本）；这里用局部偏移 + 显式 θ 走 runtime batch eval。
                    return evaluateBatchStorage(
                        vp4, local_layout.events_offsets, local_layout.amp_offsets,
                        theta_dev_ptr);
                };
            // Phase 2C：输出分块大小唯一来源 = FitExecutionPlan。
            rb_ops.write_result_batch_events = fit_plan_.write_result_batch_events;
            rb_ops.phsp_stream_batch_events = fit_plan_.phsp_stream_batch_events;
            // Phase 2C 复审加固：全量写出缓冲（最终结果 / partial / 四动量）计划
            // 与实测峰值指针；ResultBuilder 严格按计划字节分配并回写高水位。
            rb_ops.write_memory_plan.clear();
            rb_ops.write_memory_plan.reserve(fit_plan_.per_gpu.size());
            const int n_pairs_max = npartials * (npartials - 1) / 2;
            for (std::size_t gi = 0; gi < fit_plan_.per_gpu.size(); ++gi) {
                const auto& gpu_plan = fit_plan_.per_gpu[gi];
                ctpwa::WriteMemoryPlan wp;
                wp.output_result_final_bytes =
                    gpu_plan.output_result_final_bytes;
                wp.output_result_partial_bytes =
                    gpu_plan.output_result_partial_bytes;
                wp.output_momenta_bytes = gpu_plan.output_momenta_bytes;
                wp.output_interf_total_bytes = gpu_plan.output_interf_total_bytes;
                wp.output_interf_partial_bytes =
                    gpu_plan.output_interf_partial_bytes;
                wp.output_interf_pairs_bytes = gpu_plan.output_interf_pairs_bytes;
                wp.output_interf_upcast_bytes =
                    gpu_plan.output_interf_upcast_bytes;
                wp.output_misc_bytes = gpu_plan.output_misc_bytes;
                wp.full_bytes = gpu_plan.output_full_bytes;
                // 可选布局元数据：供 ResultBuilder 做计划 vs 布局交叉校验。
                wp.n_phsp = gpu_plan.n_phsp;
                wp.n_total_events = gpu_plan.n_phsp + gpu_plan.n_data +
                                    gpu_plan.n_bkg;
                if (gi < fit_plan_.event_layout.events_offsets.size() &&
                    !fit_plan_.event_layout.events_offsets[gi].empty()) {
                    wp.n_total_events =
                        fit_plan_.event_layout.events_offsets[gi].back();
                }
                wp.n_partials = npartials;
                wp.n_pairs_max = n_pairs_max;
                wp.n_particles = gpu_plan.output_particles;
                wp.upcast = (layout.float_amps && !ctIsFloatComplex);
                rb_ops.write_memory_plan.push_back(wp);
            }
            rb_ops.output_full_peak_bytes = &output_full_peak_bytes_;
            fit_result = ctpwa::buildFitResult(
                actx, rb_ops, extended_vector, wave_mask_host, has_waves);
            fillFitParameters(fit_result, params, getParamNames(),
                              getNVector(), state_.nTheta());

            // 两张干涉矩阵：重建侧收缩 snapshot 的常驻 B̄；产生侧走显式 θ 批扫描。
            // 需要参数误差时，phsp_truth 的中心积分由 computeMatrixErrors 的
            // 同一趟扫描带出（它本来就要扫 phsp_truth 做 Jacobian）；此时不要再
            // 让 MatrixIntegrator 单独扫一遍。不需要误差/没有 truth 时保持旧路径。
            const bool errors_scan_truth = want_errors && has_truth;
            ctpwa::MatrixIntegratorCtx mi_ctx;
            mi_ctx.npartials = npartials;
            mi_ctx.want_raw = want_raw;
            mi_ctx.has_phsp = has_phsp;
            mi_ctx.has_phsp_truth = has_truth && !errors_scan_truth;
            ctpwa::MatrixIntegratorOps mi_ops;
            mi_ops.phsp_matrix = [this](const torch::Tensor& v, double* W, double* N) {
                return phspMatrixFromGram(v, W, N);
            };
            mi_ops.file_integrals =
                [this, &snap](const std::string& key, const torch::Tensor& v,
                              double* diag, double* off, int np) {
                    return computeFileBatchIntegralsAtTheta(
                        key, snap.thetaHost(), v,
                        std::vector<torch::Tensor>{}, std::vector<torch::Tensor>{},
                        diag, off, nullptr, nullptr, nullptr, nullptr, nullptr, np);
                };
            mi = ctpwa::integrateInterferenceMatrices(mi_ctx, mi_ops, extended_vector);

            // 参数误差矩阵（只含拟合参数；显式 H；MatrixErrors 内部用局部 θ 镜像）。
            if (want_errors && !mi.P_diag.empty()) {
                ctpwa::MatrixErrorTruthCenter truth_center;
                err_tensors = computeMatrixErrors(params, effective_hessian,
                    errors_scan_truth ? &truth_center : nullptr);
                if (errors_scan_truth) {
                    // phsp_truth 中心积分：与误差 Jacobian 同一趟扫描，省掉
                    // MatrixIntegrator 的重复全样本扫描（振幅重算）。
                    TORCH_CHECK(truth_center.valid,
                        "writeResult: phsp_truth 中心积分缺失（MatrixErrors 未扫描）");
                    mi.T_diag = std::move(truth_center.diag);
                    mi.T_off = std::move(truth_center.off);
                    mi.N_gen = truth_center.N;
                    mi.W_gen = truth_center.W;
                    mi.have_truth = true;
                }
            }

            // ---- 把干涉矩阵 / integrals / 误差矩阵收进 host FitResult ----
            fit_result.have_rec = !mi.P_diag.empty();
            fit_result.interference_rec.n_partials = npartials;
            fit_result.interference_rec.diag = mi.P_diag;
            fit_result.interference_rec.off = mi.P_off;
            fit_result.interference_rec.N = mi.N_rec;
            fit_result.interference_rec.W = mi.W_rec;

            fit_result.have_truth = mi.have_truth;
            fit_result.interference_gen.n_partials = npartials;
            fit_result.interference_gen.diag = mi.T_diag;
            fit_result.interference_gen.off = mi.T_off;
            fit_result.interference_gen.N = mi.N_gen;
            fit_result.interference_gen.W = mi.W_gen;

            fit_result.integrals.N_rec = mi.N_rec;
            fit_result.integrals.W_rec = mi.W_rec;
            fit_result.integrals.N_gen = mi.N_gen;
            fit_result.integrals.W_gen = mi.W_gen;
            fit_result.integrals.n_partials = npartials;
            fit_result.integrals.present = (!mi.P_diag.empty() || mi.have_truth);

            if (want_errors && !mi.P_diag.empty() && err_tensors.size() == 2) {
                // rec/gen 独立写：空 phsp 时 rec_err 为空但 gen_err 仍有效。
                if (err_tensors[0].numel() > 0)
                    fit_result.error_matrices.push_back(matrixBlockFromTensor(
                        "interference_rec_err", err_tensors[0], npartials));
                if (err_tensors[1].numel() > 0)
                    fit_result.error_matrices.push_back(matrixBlockFromTensor(
                        "interference_gen_err", err_tensors[1], npartials));
            }
        }   // snapshot 作用域结束：之后只写文件（writer 只消费 host FitResult）

        // 窄测试故障注入：snapshot 已关闭、FitResult 已组装，但尚未打开 Writer。
        maybeFailTestStage("CTPWA_TEST_FAIL_WRITE_RESULT", "before_writer");

        // ---- 4) 打开结果文件并写出（rootio；writer 只吃 host FitResult）----
        ctpwa::RootResultWriter root_writer(filename);
        root_writer.writeLegends(fit_result.legends);

        if (is_saved_weight == 1)
        {
            // 动量表按 phsp 事件展开（writer 只吃数据，不碰 analysis 状态）
            ctpwa::SavedWeightInputs sw;
            const auto& mom = event_data_.momenta();
            if (!mom.empty())
                for (const auto& kv : mom[0]) sw.mom_names.push_back(kv.first);
            sw.n_mom = static_cast<int>(sw.mom_names.size());
            sw.mom_host.assign((size_t)fit_result.n_phsp * (size_t)std::max(1, sw.n_mom),
                               LorentzVector{0, 0, 0, 0});
            {
                int off = 0;
                for (size_t gpu = 0; gpu < mom.size(); ++gpu) {
                    const int ne = event_data_.events()[gpu][0];
                    for (int m = 0; m < sw.n_mom; ++m) {
                        const auto& vec = mom[gpu].at(sw.mom_names[(size_t)m]);
                        // 目标布局是 [事件][粒子]（stride = n_mom），不能整段 copy
                        for (int e = 0; e < ne; ++e)
                            sw.mom_host[(size_t)(off + e) * sw.n_mom + m] = vec[(size_t)e];
                    }
                    off += ne;
                }
            }
            root_writer.writeSavedWeight(fit_result, sw);
        }

        // 结果构建阶段只填 FitResult；输出对象由 writer 经 rootio 统一写出。
        {
            const ctpwa::EventCounts counts = event_data_.counts();
            std::map<std::string, std::vector<std::string>> plot_display;
            for (const auto& cfg : config_parser_.getPlotConfigs())
                if (cfg.type == "obs") plot_display[cfg.name] = cfg.display;
            for (const auto& fp : fit_result.plots) {
                auto it = plot_display.find(fp.name);
                if (it != plot_display.end())
                    root_writer.writePlotTitles(fp.name, it->second);
                root_writer.writePlotData(fp);
                if (counts.bkg > 0) root_writer.writePlotBkg(fp);
                root_writer.writePlotFit(fp);
            }
        }

        // =====================================================================
        // 派生结果（干涉矩阵 / 误差矩阵 / integrals）统一由 writer 消费 host
        // FitResult 写出；对象名、顺序与归一化口径（除以相干总额 W）与旧路径一致:
        //   interference_rec : P_ij / W_rec   （重建侧，带效率 MC）
        //   interference_gen : T_ij / W_gen   （产生侧 truth / 无效率 MC）
        // 定义（权重口径与拟合 NLL 一致，phsp_weights / phsp_truth_weights 生效）:
        //   M_ii = Σ_e w·|A_i|² ,  M_ij = Σ_e w·2Re(A_iA_j*)  (i≠j, 对称)
        //   W    = Σ_i M_ii + Σ_{i<j} M_ij  = Σ_e w·|Σ_i A_i|²
        // integrals 树给出 W_rec, W_gen, N_rec, N_gen（Σw）, npartials。
        // CTPWA_WR_NO_INTEGRALS=1 可跳过这两趟全样本扫描（不写矩阵与 integrals）。
        // =====================================================================
        root_writer.writeDerivedResults(fit_result);

        // ---- 参数误差矩阵未写出的诊断（条件与旧路径一致）----
        if (want_errors && !fit_result.interference_rec.diag.empty() &&
            fit_result.error_matrices.empty()) {
            std::cerr << "参数误差矩阵未写出（Hessian 非正定/缺失，或对应样本为空）"
                      << std::endl;
        }
        // 正常成功路径显式 close：把 TTree/直方图缓冲落盘并上报写盘错误；失败抛异常
        //（不会打印成功、不会刷新账本）。析构仅作异常路径兜底；close() 幂等，
        // 显式关闭后析构不会二次关闭/双重释放。
        root_writer.close();
        // Phase 2C：写出路径会分配 OutputWorkspace / 可能增长 runtime 峰值 → 刷新账本。
        refreshMemoryLedger();
        ctpwa::ensure_device(primary_dev_);
}

// ============================================================================
// writeInterfResult [deprecated]：保留功能（统一 ensure A/Gram + FitSnapshot）
// ============================================================================
// 与 writeResult 同协议：校验 params → 对齐 A/Gram 到 params θ → snapshot 内
// 只读 A/EventData 计算逐事例干涉形状并组装 host FitResult（参数/总权重/分波/
// 干涉对）→ snapshot 作用域结束 → RootResultWriter 只消费 host FitResult。
// 流式分支用局部 offsets + runtime batch eval（不再改写 EventData layout）；
// Gram 也随 params θ 刷新（修复旧版只更新 A 不更新 B̄ 的陈旧路径 G3）。
// 设备临时缓冲全部由 DevBuffer / OutputWorkspace / MultiGpuStorage RAII 管理：
// 任何阶段抛异常都不会泄漏；计算期异常后 state 仍停在 params θ，可重试。
void analysis::writeInterfResult(torch::Tensor params, const std::string& filename,
                           const std::vector<std::vector<int>>& pairs,
                           const std::string& schema_profile)
{
        // schema_profile 校验在任何状态/文件变更之前（当前仅支持冻结的 v1.0）。
        if (schema_profile != "1.0") {
            throw std::runtime_error(
                "writeInterfResult: unsupported schema_profile '" + schema_profile +
                "' (only '1.0' is supported)");
        }
        // 顶层 rootio 操作代次：覆盖本函数内全部 rootio I/O。
        ctpwa::rootio::RootIOOperationScope rootio_scope;
        ctpwa::ensure_device(primary_dev_);
        auto dev_guard = makeScopeExit([this]() { ctpwa::ensure_device(primary_dev_); });
        TORCH_CHECK(fit_state_.initialized && state_.initialized(),
            "writeInterfResult: analysis not initialized");
        TORCH_CHECK(fit_plan_.n_gpus > 0,
            "writeInterfResult: FitExecutionPlan unavailable (released?)");
        TORCH_CHECK(ctpwa_is_cuda_like(params), "params 必须位于当前后端的设备上（CPU 构建用 CPU 张量）");
        TORCH_CHECK(params.defined() && params.dim() == 1,
            "writeInterfResult: params must be 1-dimensional");
        TORCH_CHECK(ctpwa_on_primary(params, primary_dev_),
            "writeInterfResult: params 必须位于主设备");
        TORCH_CHECK(!pairs.empty(), "pairs 不能为空");

        const auto& layout = event_data_.amplitudeLayout();
        const int npartials = (int)layout.nSLvectors.size();
        std::vector<int> pair_list;
        std::vector<std::pair<int, int>> pair_named;
        for (const auto& pr : pairs) {
            TORCH_CHECK(pr.size() == 2, "每个 pair 需要 [i, j] 两元素");
            int i = pr[0], j = pr[1];
            TORCH_CHECK(i >= 0 && i < npartials && j >= 0 && j < npartials && i != j,
                "pair 下标越界或相同: ", i, ",", j);
            if (i > j) std::swap(i, j);
            pair_list.push_back(i * npartials - i * (i - 1) / 2 + (j - i));
            pair_named.emplace_back(i, j);
        }
        const int npairs = (int)pair_list.size();
        const int npairs_max = npartials * (npartials - 1) / 2;
        const bool interf_needs_upcast =
            (layout.float_amps && !ctIsFloatComplex);

        torch::Device dev = params.device();
        torch::Tensor extended_vector =
            extendVectorChecked(params_, state_.nTheta(), params, dev);

        // 统一状态协议：A/Gram 对齐到 params θ（G3 修复：Gram 也刷新）。
        prepareStateAtTheta(params, /*need_gram=*/true, /*allow_skip=*/true);

        ctpwa::FitResult fit_result;
        int N_phsp = 0;
        {
            ctpwa::FitSnapshot snap = state_.snapshot(event_data_);
            const auto& snap_events = snap.events();
            if (fit_plan_.per_gpu.size() !=
                static_cast<std::size_t>(snap_events.nGpus())) {
                throw std::runtime_error(
                    "writeInterfResult: FitExecutionPlan per_gpu size (" +
                    std::to_string(fit_plan_.per_gpu.size()) +
                    ") != n_gpus (" + std::to_string(snap_events.nGpus()) +
                    "); output_interf_* plan missing/mismatched");
            }
            const auto& events = snap_events.events();
            const auto& A = snap.amplitudes();
            const auto& gram = snap.gram();   // 保持 snapshot 一致（B̄ 已对应当前 θ）
            (void)gram;
            const double* theta_dev_ptr =
                (state_.nTheta() > 0) ? snap.theta().data_ptr<double>() : nullptr;

            std::vector<torch::Tensor> ev_per_gpu;
            for (size_t i = 0; i < (size_t)snap_events.nGpus(); ++i)
                ev_per_gpu.push_back(extended_vector.to(ctpwa_dev((int)i)));

            for (int gpu = 0; gpu < snap_events.nGpus(); ++gpu)
                N_phsp += events[(size_t)gpu][0];
            TORCH_CHECK(N_phsp > 0, "没有 phsp 事件");

            // host 结果缓冲（std::vector RAII；异常路径自动释放）。
            std::vector<double> h_total((size_t)N_phsp, 0.0);
            std::vector<double> h_partial((size_t)N_phsp * (size_t)npartials, 0.0);
            std::vector<double> h_interf((size_t)N_phsp * (size_t)npairs, 0.0);

            int ev_cum = 0;
            for (int gpu = 0; gpu < snap_events.nGpus(); ++gpu) {
                int ne = events[(size_t)gpu][0];
                if (ne == 0) continue;
                ctpwa::ensure_device(gpu);
                if ((std::size_t)gpu >= fit_plan_.per_gpu.size())
                    throw std::runtime_error(
                        "writeInterfResult: FitExecutionPlan per_gpu missing gpu " +
                        std::to_string(gpu) + " (per_gpu=" +
                        std::to_string(fit_plan_.per_gpu.size()) + ")");
                const ctpwa::GpuMemoryPlan& gpu_plan =
                    fit_plan_.per_gpu[(std::size_t)gpu];
                // 每 GPU 自己的归约/索引/结果缓冲：DevBuffer RAII（异常路径自动释放）。
                ctpwa::DevBuffer<double> d_total_integral((int)gpu, 1);
                ctpwa::DevBuffer<int> d_pair_list((int)gpu, (size_t)npairs);
                cudaMemcpy(d_pair_list.data(), pair_list.data(),
                    (size_t)npairs * sizeof(int), cudaMemcpyHostToDevice);
                ctpwa::DevBuffer<int> d_nsl((int)gpu, (size_t)npartials);
                cudaMemcpy(d_nsl.data(), layout.nSLvectors.data(),
                    (size_t)npartials * sizeof(int), cudaMemcpyHostToDevice);
                ctpwa::DevBuffer<double> d_total;
                ctpwa::DevBuffer<double> d_partial;
                ctpwa::DevBuffer<double> d_intf;
                if (!layout.phsp_freed) {
                    // phsp 驻留模式: 每 GPU 全尺寸结果缓冲。Phase 2C 复审加固：
                    // 严格按 FitExecutionPlan output_interf_* 计划字节分配并校验
                    // layout；请求的 pairs 可为子集，但 d_intf 按计划上限
                    // npairs_max 分配（实际峰值上报见下方）。
                    const std::size_t exp_total =
                        (std::size_t)ne * sizeof(double);
                    const std::size_t exp_partial =
                        (std::size_t)ne * (std::size_t)npartials * sizeof(double);
                    const std::size_t exp_pairs =
                        (std::size_t)ne * (std::size_t)npairs_max * sizeof(double);
                    const std::size_t exp_upcast =
                        interf_needs_upcast
                            ? (std::size_t)ne * (std::size_t)layout.n_polar *
                                  (std::size_t)layout.n_amplitudes * 16u
                            : 0u;
                    if (gpu_plan.output_interf_total_bytes != exp_total)
                        throw std::runtime_error(interfPlanMismatch(
                            (std::size_t)gpu, "output_interf_total_bytes",
                            gpu_plan.output_interf_total_bytes, exp_total));
                    if (gpu_plan.output_interf_partial_bytes != exp_partial)
                        throw std::runtime_error(interfPlanMismatch(
                            (std::size_t)gpu, "output_interf_partial_bytes",
                            gpu_plan.output_interf_partial_bytes, exp_partial));
                    if (gpu_plan.output_interf_pairs_bytes != exp_pairs)
                        throw std::runtime_error(interfPlanMismatch(
                            (std::size_t)gpu, "output_interf_pairs_bytes",
                            gpu_plan.output_interf_pairs_bytes, exp_pairs));
                    if (gpu_plan.output_interf_upcast_bytes != exp_upcast)
                        throw std::runtime_error(interfPlanMismatch(
                            (std::size_t)gpu, "output_interf_upcast_bytes",
                            gpu_plan.output_interf_upcast_bytes, exp_upcast));
                    const std::size_t interf_misc_bytes =
                        ctpwa::writeInterfObservedMiscBytes(
                            npartials, npairs, layout.n_amplitudes);
                    if (interf_misc_bytes > gpu_plan.output_misc_bytes) {
                        throw std::runtime_error(
                            "writeInterfResult: misc small-buffer bytes (" +
                            std::to_string(interf_misc_bytes) +
                            ") exceed plan output_misc_bytes (" +
                            std::to_string(gpu_plan.output_misc_bytes) +
                            ") on gpu " + std::to_string(gpu));
                    }
                    std::size_t plan_big = 0;
                    {
                        const std::size_t plan_result =
                            gpu_plan.output_result_final_bytes +
                            gpu_plan.output_result_partial_bytes +
                            gpu_plan.output_momenta_bytes;
                        const std::size_t plan_interf =
                            gpu_plan.output_interf_total_bytes +
                            gpu_plan.output_interf_partial_bytes +
                            gpu_plan.output_interf_pairs_bytes +
                            gpu_plan.output_interf_upcast_bytes;
                        plan_big = std::max(plan_result, plan_interf);
                    }
                    if (gpu_plan.output_full_bytes !=
                        plan_big + gpu_plan.output_misc_bytes) {
                        throw std::runtime_error(
                            "writeInterfResult: output plan full_bytes (" +
                            std::to_string(gpu_plan.output_full_bytes) +
                            ") != max(result,interf)+misc (" +
                            std::to_string(plan_big +
                                           gpu_plan.output_misc_bytes) +
                            ") on gpu " + std::to_string(gpu));
                    }
                    if (exp_total > 0) {
                        d_total.allocate(
                            gpu, gpu_plan.output_interf_total_bytes / sizeof(double));
                        if (d_total.bytes() != gpu_plan.output_interf_total_bytes)
                            throw std::runtime_error(interfPlanMismatch(
                                (std::size_t)gpu,
                                "allocated output_interf_total_bytes",
                                gpu_plan.output_interf_total_bytes,
                                d_total.bytes()));
                    }
                    if (exp_partial > 0) {
                        d_partial.allocate(
                            gpu, gpu_plan.output_interf_partial_bytes / sizeof(double));
                        if (d_partial.bytes() != gpu_plan.output_interf_partial_bytes)
                            throw std::runtime_error(interfPlanMismatch(
                                (std::size_t)gpu,
                                "allocated output_interf_partial_bytes",
                                gpu_plan.output_interf_partial_bytes,
                                d_partial.bytes()));
                        cudaMemset(d_partial.data(), 0,
                            gpu_plan.output_interf_partial_bytes);
                    }
                    if (exp_pairs > 0) {
                        d_intf.allocate(
                            gpu, gpu_plan.output_interf_pairs_bytes / sizeof(double));
                        if (d_intf.bytes() != gpu_plan.output_interf_pairs_bytes)
                            throw std::runtime_error(interfPlanMismatch(
                                (std::size_t)gpu,
                                "allocated output_interf_pairs_bytes",
                                gpu_plan.output_interf_pairs_bytes,
                                d_intf.bytes()));
                    }
                }
                // 本函数只用逐事例干涉项（d_intf）与 partial，矩阵传 nullptr
                cudaMemset(d_total_integral.data(), 0, sizeof(double));

                // 窄测试故障注入：首卡缓冲分配后（RAII 必须回收这些临时缓冲）。
                maybeFailTestStage("CTPWA_TEST_FAIL_WRITE_INTERF", "after_buffers");

                if (!layout.phsp_freed) {
                    const ctComplex* d_amp_res = A.d_all_amplitudes[(size_t)gpu];
                    ctpwa::DevBuffer<ctComplex> d_amp_dbl;
                    if (interf_needs_upcast) {
                        size_t nElem = (size_t)ne * layout.n_polar * layout.n_amplitudes;
                        // 计划字节已在上方校验 == nElem*16；按计划字节分配
                        // （计划为 0 时不得分配；needs_upcast 下计划必 > 0）。
                        d_amp_dbl.allocate(
                            gpu, gpu_plan.output_interf_upcast_bytes / sizeof(ctComplex));
                        if (d_amp_dbl.bytes() != gpu_plan.output_interf_upcast_bytes)
                            throw std::runtime_error(interfPlanMismatch(
                                (std::size_t)gpu,
                                "allocated output_interf_upcast_bytes",
                                gpu_plan.output_interf_upcast_bytes,
                                d_amp_dbl.bytes()));
                        d_amp_res = upcastAmpSegToDouble(d_amp_res, nElem,
                                                         d_amp_dbl.data());
                    }
                    // Phase 2C：此刻全尺寸输出缓冲（total/partial/intf/upcast +
                    // 小缓冲）同时存活；上报本卡 output_full 高水位（max），由
                    // refreshMemoryLedger 记入 ledger region output_full。
                    const std::size_t interf_misc_bytes =
                        ctpwa::writeInterfObservedMiscBytes(
                            npartials, npairs, layout.n_amplitudes);
                    const std::size_t observed_full =
                        gpu_plan.output_interf_total_bytes +
                        gpu_plan.output_interf_partial_bytes +
                        gpu_plan.output_interf_pairs_bytes +
                        gpu_plan.output_interf_upcast_bytes +
                        interf_misc_bytes;
                    ctpwa::updateObservedPeak(&output_full_peak_bytes_,
                                              (std::size_t)gpu, observed_full);
                    computeResults(d_amp_res,
                        reinterpret_cast<const ctComplex*>(ev_per_gpu[(size_t)gpu].data_ptr()),
                        d_total.data(), d_total_integral.data(), d_partial.data(), nullptr,
                        d_intf.data(), nullptr, nullptr, nullptr,
                        d_pair_list.data(), npairs,
                        d_nsl.data(), npartials, ne,
                        layout.n_amplitudes, layout.n_polar);
                } else {
                    // phsp 流式模式: 按批重算 phsp 振幅 → computeResults 逐批累加。
                    // 局部 offsets（绝不改写 EventData resident 布局）。
                    // Phase 2C：流式分块来自 FitExecutionPlan（与初始化流式 Gram 同源）。
                    const int batch_cap = fit_plan_.phsp_stream_batch_events;
                    TORCH_CHECK(batch_cap > 0,
                        "writeInterfResult: phsp_stream_batch_events must be > 0 "
                        "(FitExecutionPlan)");
                    std::vector<std::vector<int>> local_ev_off((size_t)snap_events.nGpus());
                    std::vector<std::vector<int>> local_amp_off((size_t)snap_events.nGpus());
                    for (int c0 = 0; c0 < ne; c0 += batch_cap) {
                        int nch = std::min(batch_cap, ne - c0);
                        std::vector<std::map<std::string, std::vector<LorentzVector>>> Vp4_chunk(
                            (size_t)snap_events.nGpus());
                        for (int g = 0; g < snap_events.nGpus(); ++g) {
                            if (g == gpu) {
                                for (const auto& [k, v] : snap_events.momenta()[(size_t)gpu])
                                    Vp4_chunk[(size_t)g][k].assign(v.begin() + c0,
                                                                   v.begin() + c0 + nch);
                                local_ev_off[(size_t)g] = {0, nch};
                                local_amp_off[(size_t)g] = {0, nch * layout.n_polar * layout.n_amplitudes};
                            } else {
                                for (const auto& [k, v] : snap_events.momenta()[(size_t)g])
                                    Vp4_chunk[(size_t)g][k].assign(v.begin(), v.begin() + 1);
                                local_ev_off[(size_t)g] = {0, 1};
                                local_amp_off[(size_t)g] = {0, layout.n_polar * layout.n_amplitudes};
                            }
                        }
                        ctpwa::MultiGpuStorage<ctComplex> d_chunk = evaluateBatchStorage(
                            Vp4_chunk, local_ev_off, local_amp_off, theta_dev_ptr);
                        ctpwa::ensure_device(gpu);
                        // 窄测试故障注入：流式批计算中（d_chunk 由 RAII 释放）。
                        maybeFailTestStage("CTPWA_TEST_FAIL_WRITE_INTERF", "in_stream_chunk");
                        // 与 writeResult 共用同一套分块缓冲（够用就复用）
                        ctpwa::OutputWorkspace& outWs = outputWorkspace(gpu);
                        double* d_ct = outWs.chunkTotal((size_t)nch);
                        double* d_cp = outWs.chunkPartial((size_t)nch * npartials);
                        cudaMemset(d_cp, 0, (size_t)nch * npartials * sizeof(double));
                        double* d_cintf = outWs.chunkInterf((size_t)nch * npairs);
                        {
                        const ctComplex* d_chunk_res = d_chunk[(size_t)gpu];
                        if (layout.float_amps && !ctIsFloatComplex) {
                            size_t nElem = (size_t)nch * layout.n_polar * layout.n_amplitudes;
                            d_chunk_res = upcastAmpSegToDouble(
                                d_chunk_res, nElem, outWs.ampUpcast(nElem));
                        }
                        computeResults(d_chunk_res,
                            reinterpret_cast<const ctComplex*>(ev_per_gpu[(size_t)gpu].data_ptr()),
                            d_ct, d_total_integral.data(), d_cp, nullptr, d_cintf,
                            nullptr, nullptr, nullptr,
                            d_pair_list.data(), npairs,
                            d_nsl.data(), npartials, nch,
                            layout.n_amplitudes, layout.n_polar);
                        }
                        cudaMemcpy(h_total.data() + ev_cum + c0, d_ct, nch * sizeof(double),
                            cudaMemcpyDeviceToHost);
                        for (int p = 0; p < npartials; ++p)
                            cudaMemcpy(h_partial.data() + (size_t)p * N_phsp + ev_cum + c0,
                                d_cp + (size_t)p * nch, nch * sizeof(double),
                                cudaMemcpyDeviceToHost);
                        for (int q = 0; q < npairs; ++q)
                            cudaMemcpy(h_interf.data() + (size_t)q * N_phsp + ev_cum + c0,
                                d_cintf + (size_t)q * nch, nch * sizeof(double),
                                cudaMemcpyDeviceToHost);
                        d_chunk.clear();
                        ctpwa::ensure_device(gpu);
                    }
                }

                if (!layout.phsp_freed) {
                    // phsp 驻留模式: 每 GPU 全尺寸结果缓冲 → 一次性拷到 host
                    cudaMemcpy(h_total.data() + ev_cum, d_total.data(),
                        ne * sizeof(double), cudaMemcpyDeviceToHost);
                    for (int p = 0; p < npartials; ++p)
                        cudaMemcpy(h_partial.data() + (size_t)p * N_phsp + ev_cum,
                            d_partial.data() + (size_t)p * ne,
                            ne * sizeof(double), cudaMemcpyDeviceToHost);
                    for (int q = 0; q < npairs; ++q)
                        cudaMemcpy(h_interf.data() + (size_t)q * N_phsp + ev_cum,
                            d_intf.data() + (size_t)q * ne,
                            ne * sizeof(double), cudaMemcpyDeviceToHost);
                }
                // 流式模式: host 结果已在分块循环内逐批拷出
                ev_cum += ne;
            } // 每 GPU 的 DevBuffer 在此析构释放
            // CPU 张量的 dev.index() == -1（非法设备号）；恢复主设备用 primary_dev_。
            ctpwa::ensure_device(primary_dev_);

            // 与 writeResult 同口径：phsp_weights 进入逐事件 total/partial/interf
            // （saved_weight 树的总权重与逐分波权重都应带 phsp 权重）。
            if (!snap_events.phspWeights().empty()) {
                const std::vector<double> w_host =
                    loadPhspWeightsToHost(snap_events.phspWeights(), events);
                if (w_host.size() == (size_t)N_phsp) {
                    for (int i = 0; i < N_phsp; ++i) h_total[(size_t)i] *= w_host[(size_t)i];
                    for (int p = 0; p < npartials; ++p)
                        for (int i = 0; i < N_phsp; ++i)
                            h_partial[(size_t)p * (size_t)N_phsp + (size_t)i] *=
                                w_host[(size_t)i];
                    for (int q = 0; q < npairs; ++q)
                        for (int i = 0; i < N_phsp; ++i)
                            h_interf[(size_t)q * (size_t)N_phsp + (size_t)i] *=
                                w_host[(size_t)i];
                }
                ctpwa::ensure_device(primary_dev_);
            }

            double h_phsp_integral = 0.0;
            for (int i = 0; i < N_phsp; ++i) h_phsp_integral += h_total[(size_t)i];
            double dataIntegral = snap_events.dataTotalWeight() - snap_events.bkgIntegral();
            double normFactor = h_phsp_integral > 0
                ? dataIntegral / h_phsp_integral : 1.0;

            // 阶段 4.4b：树的写出交给 RootResultWriter（只吃 FitResult + 动量）
            fit_result.n_phsp = N_phsp;
            fit_result.n_partials = npartials;
            fit_result.total = std::move(h_total);
            fit_result.partials = std::move(h_partial);
            fit_result.norm_factor = normFactor;
            fit_result.data_integral = dataIntegral;
            fit_result.phsp_integral = h_phsp_integral;

            // 参数与元信息（writeInterfResult 同样统一由 FitResult 承载）
            fillFitParameters(fit_result, params, getParamNames(),
                              getNVector(), state_.nTheta());

            // 逐事件干涉对（原先旁路传给 writer 的 pnames/pairnames/interf）
            fit_result.interf_weights.partial_names.clear();
            for (int i = 0; i < npartials; ++i)
                fit_result.interf_weights.partial_names.push_back(
                    resonance_names_[(size_t)i]);
            fit_result.interf_weights.pair_names.clear();
            for (int q = 0; q < npairs; ++q)
                fit_result.interf_weights.pair_names.push_back(
                    "interf_" + std::to_string(pair_named[(size_t)q].first)
                    + "_" + std::to_string(pair_named[(size_t)q].second));
            fit_result.interf_weights.weights = std::move(h_interf);
        }   // snapshot 作用域结束：之后只组装 host 输入并写出

        // 窄测试故障注入：snapshot 已关闭、FitResult 已组装，但尚未打开 Writer。
        maybeFailTestStage("CTPWA_TEST_FAIL_WRITE_INTERF", "before_writer");

        // 动量表按 phsp 事件展开（host 拷贝；EventData 不可变，writer 只吃 host 数据）
        ctpwa::SavedWeightInputs sw;
        const auto& mom = event_data_.momenta();
        if (!mom.empty())
            for (const auto& kv : mom[0]) sw.mom_names.push_back(kv.first);
        sw.n_mom = (int)sw.mom_names.size();
        sw.mom_host.assign((size_t)N_phsp * (size_t)std::max(1, sw.n_mom),
                           LorentzVector{0, 0, 0, 0});
        {
            int off = 0;
            for (size_t gpu = 0; gpu < mom.size(); ++gpu) {
                const int ne = event_data_.events()[gpu][0];
                for (int m = 0; m < sw.n_mom; ++m) {
                    const auto& vec = mom[gpu].at(sw.mom_names[(size_t)m]);
                    for (int e = 0; e < ne; ++e)
                        sw.mom_host[(size_t)(off + e) * sw.n_mom + m] = vec[(size_t)e];
                }
                off += ne;
            }
        }

        ctpwa::RootResultWriter writer(filename);
        writer.writeInterfWeights(fit_result, sw);
        // 正常成功路径显式 close：落盘并上报写盘错误；失败时抛异常，不打印成功日志、
        // 不刷新账本。析构仅作异常路径兜底（close 幂等）。
        writer.close();
        std::cout << "writeInterfResult: " << filename
                  << " (pairs=" << npairs << ", events=" << N_phsp << ")" << std::endl;
        // Phase 2C：写出后刷新 MemoryLedger（output_workspace / runtime 峰值等）并 verify。
        refreshMemoryLedger();
}
