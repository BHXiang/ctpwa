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
//     异常路径由 RAII 关闭文件（或从未创建），state 仍停在 params θ（A/Gram 一致）。
#include <Analysis.h>
#include <EventCounts.h>
#include <FitResult.h>
#include <FitSnapshot.h>
#include <RootResultWriter.h>
#include <OutputWorkspace.h>

#include <ResultBuilder.h>
#include <MatrixIntegrator.h>
#include <AmplitudeStore.h>   // 局部非 owning 视图（ResultBuilder 兼容）
#include <EventLayout.h>

#include <algorithm>
#include <map>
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
                           torch::Tensor hessian_in)
{
        ctpwa::ensure_device(primary_dev_);   // 入口恢复主设备
        auto dev_guard = makeScopeExit([this]() { ctpwa::ensure_device(primary_dev_); });
        TORCH_CHECK(fit_state_.initialized && state_.initialized(),
            "writeResult: analysis not initialized");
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
        ctpwa::FitResult fit_result;
        ctpwa::InterferenceMatrixResult mi;
        std::vector<torch::Tensor> err_tensors;
        {
            ctpwa::FitSnapshot snap = state_.snapshot(event_data_);
            const auto& snap_events = snap.events();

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
            fit_result = ctpwa::buildFitResult(
                actx, rb_ops, extended_vector, wave_mask_host, has_waves);

            // 两张干涉矩阵：重建侧收缩 snapshot 的常驻 B̄；产生侧走显式 θ 批扫描。
            ctpwa::MatrixIntegratorCtx mi_ctx;
            mi_ctx.npartials = npartials;
            mi_ctx.want_raw = want_raw;
            mi_ctx.has_phsp = has_phsp;
            mi_ctx.has_phsp_truth = has_truth;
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
                err_tensors = computeMatrixErrors(params, effective_hessian);
            }
        }   // snapshot 作用域结束：之后只写文件（writer 只消费 host FitResult）

        // ---- 4) 打开 ROOT 文件并写出（writer 只吃 host FitResult）----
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

        // 结果构建阶段只填 FitResult；ROOT 图对象由 writer 统一写出。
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
        // 两张干涉矩阵（各自除以本样本的相干总额 W，因此元素是 O(1) 的份额）:
        //   interference_rec : P_ij / W_rec   （重建侧，带效率 MC）
        //   interference_gen : T_ij / W_gen   （产生侧 truth / 无效率 MC）
        // 定义（权重口径与拟合 NLL 一致，phsp_weights / phsp_truth_weights 生效）:
        //   M_ii = Σ_e w·|A_i|² ,  M_ij = Σ_e w·2Re(A_iA_j*)  (i≠j, 对称)
        //   W    = Σ_i M_ii + Σ_{i<j} M_ij  = Σ_e w·|Σ_i A_i|²
        // integrals 树给出 W_rec, W_gen, N_rec, N_gen（Σw）, npartials。
        // CTPWA_WR_NO_INTEGRALS=1 可跳过这两趟全样本扫描（不写矩阵与 integrals）。
        // =====================================================================
        if (!mi.P_diag.empty() && mi.W_rec > 0.0)
            root_writer.writeInterferenceMatrix("interference_rec", mi.P_diag, mi.P_off,
                                                npartials, mi.W_rec);
        if (mi.have_truth && mi.W_gen > 0.0)
            root_writer.writeInterferenceMatrix("interference_gen", mi.T_diag, mi.T_off,
                                                npartials, mi.W_gen);

        // ---- 参数误差矩阵（线性化传播；MC 统计误差不在这里，属系统项）----
        if (want_errors && !mi.P_diag.empty())
        {
            bool wrote_err = false;
            if (err_tensors.size() == 2) {
                // 误差矩阵也交给 writer：先把张量摊平成 host 数组（行主序）
                auto writeTensor = [&](const char* name, const torch::Tensor& E) {
                    std::vector<double> flat((size_t)npartials * (size_t)npartials, 0.0);
                    for (int i = 0; i < npartials; ++i)
                        for (int j = 0; j < npartials; ++j)
                            flat[(size_t)i * npartials + j] = E[i][j].item<double>();
                    root_writer.writeMatrix(name, flat, npartials);
                };
                // rec/gen 独立写：空 phsp 时 rec_err 为空但 gen_err 仍有效。
                if (err_tensors[0].numel() > 0) {
                    writeTensor("interference_rec_err", err_tensors[0]);
                    wrote_err = true;
                }
                if (err_tensors[1].numel() > 0) {
                    writeTensor("interference_gen_err", err_tensors[1]);
                    wrote_err = true;
                }
            }
            if (!wrote_err) {
                std::cerr << "参数误差矩阵未写出（Hessian 非正定/缺失，或对应样本为空）"
                          << std::endl;
            }
        }

        // 归一化/换算要用的样本量（Σw）与相干总额（乘回去就是原始积分）
        if (!mi.P_diag.empty() || mi.have_truth) {
            ctpwa::RootResultWriter::IntegralsSummary is;
            is.N_rec = mi.N_rec; is.W_rec = mi.W_rec;
            is.N_gen = mi.N_gen; is.W_gen = mi.W_gen;
            is.npartials = npartials;
            root_writer.writeIntegrals(is);
        }
        // ROOT 文件由 RootResultWriter 的析构关闭（正常/异常路径都走那里），
        // 这里**不能**再手动 Close+delete —— 双重关闭会让析构拿到已释放的 TFile。
        ctpwa::ensure_device(primary_dev_);
}

// ============================================================================
// writeInterfResult [deprecated]：保留功能（统一 ensure A/Gram + FitSnapshot）
// ============================================================================
// 与 writeResult 同协议：校验 params → 对齐 A/Gram 到 params θ → snapshot →
// 只读 A/EventData 计算逐事例干涉形状 → host FitResult 子集 → RootResultWriter。
// 流式分支用局部 offsets + runtime batch eval（不再改写 EventData layout）；
// Gram 也随 params θ 刷新（修复旧版只更新 A 不更新 B̄ 的陈旧路径 G3）。
void analysis::writeInterfResult(torch::Tensor params, const std::string& filename,
                           const std::vector<std::vector<int>>& pairs)
{
        ctpwa::ensure_device(primary_dev_);
        auto dev_guard = makeScopeExit([this]() { ctpwa::ensure_device(primary_dev_); });
        TORCH_CHECK(fit_state_.initialized && state_.initialized(),
            "writeInterfResult: analysis not initialized");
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

        torch::Device dev = params.device();
        torch::Tensor extended_vector =
            extendVectorChecked(params_, state_.nTheta(), params, dev);

        // 统一状态协议：A/Gram 对齐到 params θ（G3 修复：Gram 也刷新）。
        prepareStateAtTheta(params, /*need_gram=*/true, /*allow_skip=*/true);

        ctpwa::FitSnapshot snap = state_.snapshot(event_data_);
        const auto& snap_events = snap.events();
        const auto& events = snap_events.events();
        const auto& A = snap.amplitudes();
        const auto& gram = snap.gram();   // 保持 snapshot 一致（B̄ 已对应当前 θ）
        (void)gram;
        const double* theta_dev_ptr =
            (state_.nTheta() > 0) ? snap.theta().data_ptr<double>() : nullptr;

        std::vector<torch::Tensor> ev_per_gpu;
        for (size_t i = 0; i < (size_t)snap_events.nGpus(); ++i)
            ev_per_gpu.push_back(extended_vector.to(ctpwa_dev((int)i)));

        int N_phsp = 0;
        for (int gpu = 0; gpu < snap_events.nGpus(); ++gpu)
            N_phsp += events[(size_t)gpu][0];
        TORCH_CHECK(N_phsp > 0, "没有 phsp 事件");

        double* h_total = new double[N_phsp];
        double* h_partial = new double[(size_t)N_phsp * npartials];
        double* h_interf = new double[(size_t)N_phsp * npairs];
        auto h_guard = makeScopeExit([&]() {
            delete[] h_total;
            delete[] h_partial;
            delete[] h_interf;
        });

        int ev_cum = 0;
        for (int gpu = 0; gpu < snap_events.nGpus(); ++gpu) {
            int ne = events[(size_t)gpu][0];
            if (ne == 0) continue;
            ctpwa::ensure_device(gpu);
            // 每 GPU 自己的归约/索引缓冲：跨设备指针传给 computeResults 会非法访问。
            double* d_total_integral = nullptr;
            cudaMalloc(&d_total_integral, sizeof(double));
            int* d_pair_list = nullptr;
            cudaMalloc(&d_pair_list, npairs * sizeof(int));
            cudaMemcpy(d_pair_list, pair_list.data(), npairs * sizeof(int),
                cudaMemcpyHostToDevice);
            int* d_nsl = nullptr;
            cudaMalloc(&d_nsl, npartials * sizeof(int));
            cudaMemcpy(d_nsl, layout.nSLvectors.data(), npartials * sizeof(int),
                cudaMemcpyHostToDevice);
            double* d_total = nullptr;
            double* d_partial = nullptr;
            double* d_intf = nullptr;
            if (!layout.phsp_freed) {
                // phsp 驻留模式: 每 GPU 全尺寸结果缓冲
                cudaMalloc(&d_total, (size_t)ne * sizeof(double));
                cudaMalloc(&d_partial, (size_t)ne * npartials * sizeof(double));
                cudaMemset(d_partial, 0, (size_t)ne * npartials * sizeof(double));
                cudaMalloc(&d_intf, (size_t)ne * npairs * sizeof(double));
            }
            // 本函数只用逐事例干涉项（d_intf）与 partial，矩阵传 nullptr
            cudaMemset(d_total_integral, 0, sizeof(double));

            if (!layout.phsp_freed) {
                const ctComplex* d_amp_res = A.d_all_amplitudes[(size_t)gpu];
                ctComplex* d_amp_dbl = nullptr;
                if (layout.float_amps && !ctIsFloatComplex) {
                    size_t nElem = (size_t)ne * layout.n_polar * layout.n_amplitudes;
                    d_amp_dbl = upcastAmpSegToDouble(d_amp_res, nElem);
                    d_amp_res = d_amp_dbl;
                }
                computeResults(d_amp_res,
                    reinterpret_cast<const ctComplex*>(ev_per_gpu[(size_t)gpu].data_ptr()),
                    d_total, d_total_integral, d_partial, nullptr, d_intf,
                    nullptr, nullptr, nullptr,
                    d_pair_list, npairs,
                    d_nsl, npartials, ne, layout.n_amplitudes, layout.n_polar);
                if (d_amp_dbl) cudaFree(d_amp_dbl);
            } else {
                // phsp 流式模式: 按批重算 phsp 振幅 → computeResults 逐批累加。
                // 局部 offsets（绝不改写 EventData resident 布局）。
                const int batch_cap = ctpwa::FitAllocationAdapter::phspStreamingBatchEvents(
                    layout.n_polar, layout.n_amplitudes);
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
                        d_ct, d_total_integral, d_cp, nullptr, d_cintf,
                        nullptr, nullptr, nullptr,
                        d_pair_list, npairs,
                        d_nsl, npartials, nch, layout.n_amplitudes, layout.n_polar);
                    }
                    cudaMemcpy(h_total + ev_cum + c0, d_ct, nch * sizeof(double),
                        cudaMemcpyDeviceToHost);
                    for (int p = 0; p < npartials; ++p)
                        cudaMemcpy(h_partial + (size_t)p * N_phsp + ev_cum + c0,
                            d_cp + (size_t)p * nch, nch * sizeof(double),
                            cudaMemcpyDeviceToHost);
                    for (int q = 0; q < npairs; ++q)
                        cudaMemcpy(h_interf + (size_t)q * N_phsp + ev_cum + c0,
                            d_cintf + (size_t)q * nch, nch * sizeof(double),
                            cudaMemcpyDeviceToHost);
                    d_chunk.clear();
                    ctpwa::ensure_device(gpu);
                }
            }

            if (!layout.phsp_freed) {
                // phsp 驻留模式: 每 GPU 全尺寸结果缓冲 → 一次性拷到 host
                cudaMemcpy(h_total + ev_cum, d_total, ne * sizeof(double),
                    cudaMemcpyDeviceToHost);
                for (int p = 0; p < npartials; ++p)
                    cudaMemcpy(h_partial + (size_t)p * N_phsp + ev_cum,
                        d_partial + (size_t)p * ne, ne * sizeof(double),
                        cudaMemcpyDeviceToHost);
                for (int q = 0; q < npairs; ++q)
                    cudaMemcpy(h_interf + (size_t)q * N_phsp + ev_cum,
                        d_intf + (size_t)q * ne, ne * sizeof(double),
                        cudaMemcpyDeviceToHost);
            }
            // 流式模式: host 结果已在分块循环内逐批拷出
            ev_cum += ne;
            cudaFree(d_nsl);
            cudaFree(d_total_integral);
            cudaFree(d_pair_list);
            if (d_total) cudaFree(d_total);
            if (d_partial) cudaFree(d_partial);
            if (d_intf) cudaFree(d_intf);
        }
        ctpwa::ensure_device(dev.index());

        // 与 writeResult 同口径：phsp_weights 进入逐事件 total/partial/interf
        // （saved_weight 树的总权重与逐分波权重都应带 phsp 权重）。
        if (!event_data_.phspWeights().empty()) {
            const std::vector<double> w_host =
                loadPhspWeightsToHost(event_data_.phspWeights(), events);
            if (w_host.size() == (size_t)N_phsp) {
                for (int i = 0; i < N_phsp; ++i) h_total[i] *= w_host[(size_t)i];
                for (int p = 0; p < npartials; ++p)
                    for (int i = 0; i < N_phsp; ++i)
                        h_partial[(size_t)p * (size_t)N_phsp + (size_t)i] *=
                            w_host[(size_t)i];
                for (int q = 0; q < npairs; ++q)
                    for (int i = 0; i < N_phsp; ++i)
                        h_interf[(size_t)q * (size_t)N_phsp + (size_t)i] *=
                            w_host[(size_t)i];
            }
            ctpwa::ensure_device(dev.index());
        }

        double h_phsp_integral = 0.0;
        for (int i = 0; i < N_phsp; ++i) h_phsp_integral += h_total[i];
        double dataIntegral = event_data_.dataTotalWeight() - event_data_.bkgIntegral();
        double normFactor = h_phsp_integral > 0
            ? dataIntegral / h_phsp_integral : 1.0;

        // 阶段 4.4b：树的写出交给 RootResultWriter（只吃 FitResult + 动量 + 干涉对）
        {
            ctpwa::FitResult wr;
            wr.resize(N_phsp, npartials);
            wr.total.assign(h_total, h_total + N_phsp);
            wr.partials.assign(h_partial, h_partial + (size_t)N_phsp * npartials);
            wr.norm_factor = normFactor;
            wr.data_integral = dataIntegral;
            wr.phsp_integral = h_phsp_integral;

            ctpwa::SavedWeightInputs sw;
            const auto& mom = event_data_.momenta();
            if (!mom.empty())
                for (const auto& kv : mom[0]) sw.mom_names.push_back(kv.first);
            sw.n_mom = (int)sw.mom_names.size();
            sw.mom_host.assign((size_t)N_phsp * (size_t)std::max(1, sw.n_mom),
                               LorentzVector{0, 0, 0, 0});
            {
                int off = 0;
                for (size_t g = 0; g < mom.size(); ++g) {
                    const int ne = events[g][0];
                    for (int m = 0; m < sw.n_mom; ++m) {
                        const auto& vec = mom[g].at(sw.mom_names[(size_t)m]);
                        for (int e = 0; e < ne; ++e)
                            sw.mom_host[(size_t)(off + e) * sw.n_mom + m] = vec[(size_t)e];
                    }
                    off += ne;
                }
            }
            std::vector<std::string> pnames;
            for (int i = 0; i < npartials; ++i) pnames.push_back(resonance_names_[(size_t)i]);
            std::vector<std::string> pairnames;
            for (int q = 0; q < npairs; ++q)
                pairnames.push_back("interf_" + std::to_string(pair_named[(size_t)q].first)
                                    + "_" + std::to_string(pair_named[(size_t)q].second));
            std::vector<double> interf(h_interf, h_interf + (size_t)npairs * N_phsp);

            ctpwa::RootResultWriter writer(filename);
            writer.writeInterfWeights(wr, sw, pnames, pairnames, interf);
        }
        // h_* 由 h_guard 统一释放（含异常路径）。
        std::cout << "writeInterfResult: " << filename
                  << " (pairs=" << npairs << ", events=" << N_phsp << ")" << std::endl;
}
