// src/ResultWriter.cu — analysis 的结果写出（P4：从 Analysis.h 内联定义搬出）
//
// 为什么要单独成 TU：这两个方法合计 ~1836 行，是 god class 里最大的一块**写文件**
// 逻辑。第 8 轮把 class analysis 搬进头文件之后，"类内内联定义 → 类内声明 + 本 TU 定义"
// 就是纯搬家：不改一行方法体、不动任何接口，却让头文件小三分之一。
//
// 这也是 P4 之后所有方法迁出的通用手法（比"改成自由函数 + ctx"省事得多，
// 只在真要把方法变成模块接口时才需要那一步）。
// 之后又把结果构建/直方图填充抽到 ResultBuilder.cu、矩阵积分抽到
// MatrixIntegrator.cu；本 TU 只剩参数展开与 ROOT 写出编排。
#include <Analysis.h>
#include <EventCounts.h>
#include <FitResult.h>
#include <RootResultWriter.h>
#include <OutputWorkspace.h>


#include <ResultBuilder.h>
#include <MatrixIntegrator.h>
#include <map>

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

void analysis::writeResult(torch::Tensor params, const std::string& filename,
                           const int is_saved_weight,
                           const std::vector<int>& waves,
                           torch::Tensor hessian_in)
{
        ctpwa::ensure_device(primary_dev_);   // 入口恢复主设备
        TORCH_CHECK(ctpwa_is_cuda_like(params), "params 必须位于当前后端的设备上（CPU 构建用 CPU 张量）");

        // 流式 phsp 分支会临时改写 offsets；异常时也要还原。
        auto wr_ev0 = event_layout_.events_offsets, wr_amp0 = event_layout_.amp_offsets;
        auto wr_guard = makeScopeExit([this, wr_ev0, wr_amp0]() {
            event_layout_.events_offsets = wr_ev0;
            event_layout_.amp_offsets = wr_amp0;
            ctpwa::ensure_device(primary_dev_);
        });

        int npartials_all = (int)amplitudes_.nSLvectors.size();
        std::vector<int> wave_mask_host(npartials_all, 0);
        bool has_waves = !waves.empty();
        if (has_waves) {
            for (int w : waves) {
                TORCH_CHECK(w >= 0 && w < npartials_all,
                    "waves 下标越界: ", w, " (partials = ", npartials_all, ")");
                wave_mask_host[w] = 1;
            }
        }

        torch::Device dev = params.device();
        torch::Tensor extended_vector;

        if (params_.hasCouplingMatrix()) {
            TORCH_CHECK(params.dtype() == torch::kFloat64, "params must be float64 with coupling matrix");
            const auto& cm = params_.couplingMatrix();
            int ncf = cm.n_free;
            int na  = cm.n_amps;
            int nt  = static_cast<int>(params.size(0)) - 2 * ncf;

            // Extend: [Re_p, Im_p, θ] → [Re_v, Im_v, θ]
            auto ext = torch::empty({2 * na + nt},
                torch::TensorOptions().dtype(torch::kFloat64).device(dev));
            params_.extendCouplingParams(
                params.data_ptr<double>(), ext.data_ptr<double>(), ncf, nt);

            // Build complex vector from extended format
            extended_vector = torch::complex(
                ext.slice(0, 0, na).to(TORCH_FLOAT),
                ext.slice(0, na, 2 * na).to(TORCH_FLOAT));

            // Recompute amplitudes if theta params present
            if (nt > 0) {
                auto theta = params.slice(0, 2 * ncf, params.size(0));
                fit_state_.theta = theta.detach().clone();
                amp_calc_.reComputeAmps(amplitudes_.d_all_amplitudes.data(),
                    reinterpret_cast<const double*>(theta.data_ptr()),
                    amplitudes_.n_amplitudes, event_layout_.events_offsets, event_layout_.amp_offsets, amplitudes_.n_polar,
                    primary_dev_);
                // θ 变了：常驻 B̄ 同步刷新（否则再算矩阵还是旧 θ 的）
                if (!amplitudes_.phsp_freed) rebuildPhspGram();
            }
        } else {
            TORCH_CHECK(params.dtype() == TORCH_COMPLEX, "params must be complex128 in legacy mode");
            extended_vector = params_.extendVector(params, dev);
        }

        const int target_dev = primary_dev_;
        const int npartials = npartials_all;

        // 结果构建（逐事件强度/分波、归一化、观测直方图填充）
        ctpwa::AnalysisContext actx = context();
        ctpwa::ResultBuilderOps rb_ops;
        rb_ops.output_workspace = [this](int gpu) -> ctpwa::OutputWorkspace& {
            return outputWorkspace(gpu);
        };
        rb_ops.calculate_amplitudes = [this](const ctpwa::ResultBuilderOps::Vp4All& vp4) {
            return calculateAmplitudes(vp4);
        };
        ctpwa::FitResult fit_result = ctpwa::buildFitResult(
            actx, rb_ops, extended_vector, wave_mask_host, has_waves);

        // 阶段 4.4b：ROOT 文件与 legends 树交给 RootResultWriter（析构保证关闭，
        // 异常路径也不留半成品文件）
        ctpwa::RootResultWriter root_writer(filename);
        root_writer.writeLegends(fit_result.legends);

        if (is_saved_weight == 1)
        {
            // 动量表按 phsp 事件展开（writer 只吃数据，不碰 analysis 状态）
            ctpwa::SavedWeightInputs sw;
            if (!Vp4_all_.empty())
                for (const auto& kv : Vp4_all_[0]) sw.mom_names.push_back(kv.first);
            sw.n_mom = static_cast<int>(sw.mom_names.size());
            sw.mom_host.assign((size_t)fit_result.n_phsp * (size_t)std::max(1, sw.n_mom),
                               LorentzVector{0, 0, 0, 0});
            {
                int off = 0;
                for (size_t gpu = 0; gpu < Vp4_all_.size(); ++gpu) {
                    const int ne = event_layout_.events[gpu][0];
                    for (int m = 0; m < sw.n_mom; ++m) {
                        const auto& vec = Vp4_all_[gpu].at(sw.mom_names[(size_t)m]);
                        // 目标布局是 [事件][粒子]（stride = n_mom），不能整段 copy
                        for (int e = 0; e < ne; ++e)
                            sw.mom_host[(size_t)(off + e) * sw.n_mom + m] = vec[e];
                    }
                    off += ne;
                }
            }
            root_writer.writeSavedWeight(fit_result, sw);
        }

        // 结果构建阶段只填 FitResult；ROOT 图对象由 writer 统一写出。
        {
            const ctpwa::EventCounts counts = ctpwa::countEvents(event_layout_.events);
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
        // 于是（与 doc/branching_fraction_recipe.md 一致）:
        //   文献拟合分数 F_i = interference_gen[i][i]，干涉项 I_ij = interference_gen[i][j]
        //   非相干份额   FF_i = diag / Σ diag           （本库 getFitFractions 的口径）
        //   ε̄ = W_rec / W_gen（两样本同源产生时）;  ε_i = (P_ii/N_rec)/(T_ii/N_gen)
        //   —— 需要"原始积分"时把矩阵乘回对应的 W（integrals 树里有 W_rec/W_gen）。
        // integrals 树给出 W_rec, W_gen, N_rec, N_gen（Σw）, npartials。
        // 矩阵行列顺序 = 分波顺序（与 getFitFractions / writeResult 的 h_<n> 一致）。
        // CTPWA_WR_NO_INTEGRALS=1 可跳过这两趟全样本扫描（不写矩阵与 integrals）。
        // =====================================================================
        ctpwa::MatrixIntegratorCtx mi_ctx;
        mi_ctx.npartials = npartials;
        mi_ctx.want_raw = (std::getenv("CTPWA_WR_NO_INTEGRALS") == nullptr);
        const auto& wr_data_files = config_parser_.getDataFiles();
        mi_ctx.has_phsp = wr_data_files.count("phsp") > 0;
        mi_ctx.has_phsp_truth = wr_data_files.count("phsp_truth") > 0;
        ctpwa::MatrixIntegratorOps mi_ops;
        mi_ops.phsp_matrix = [this](const torch::Tensor& v, double* W, double* N) {
            return phspMatrixFromGram(v, W, N);
        };
        mi_ops.file_integrals = [this](const std::string& key, const torch::Tensor& v,
                                       double* diag, double* off, int np) {
            return computeFileBatchIntegrals(key, v,
                std::vector<torch::Tensor>{}, std::vector<torch::Tensor>{},
                diag, off, nullptr, nullptr, nullptr, nullptr, nullptr, np);
        };
        auto mi = ctpwa::integrateInterferenceMatrices(mi_ctx, mi_ops, extended_vector);
        auto& P_diag = mi.P_diag;
        auto& P_off = mi.P_off;
        auto& T_diag = mi.T_diag;
        auto& T_off = mi.T_off;
        const double N_rec_w = mi.N_rec;
        const double N_gen_w = mi.N_gen;
        const double W_rec_raw = mi.W_rec;
        const double W_gen_raw = mi.W_gen;
        const bool have_truth = mi.have_truth;

        // 创建 ROOT 文件

        // 对称矩阵写出交给 RootResultWriter（只吃 host 数组）
        if (!P_diag.empty() && W_rec_raw > 0.0)
            root_writer.writeInterferenceMatrix("interference_rec", P_diag, P_off,
                                                npartials, W_rec_raw);
        if (have_truth && W_gen_raw > 0.0)
            root_writer.writeInterferenceMatrix("interference_gen", T_diag, T_off,
                                                npartials, W_gen_raw);

        // ---- 参数误差矩阵（线性化传播；MC 统计误差不在这里，属系统项）----
        // 需要统一参数 [Re p, Im p, θ]（legacy complex 模式没有 θ 布局，跳过）。
        if (!P_diag.empty() && params_.hasCouplingMatrix()
            && params.dtype() == torch::kFloat64
            && std::getenv("CTPWA_WR_NO_ERR") == nullptr)
        {
            auto t0 = std::chrono::high_resolution_clock::now();
            auto errs = computeMatrixErrors(params, hessian_in);
            bool wrote_err = false;
            if (errs.size() == 2) {
                // 误差矩阵也交给 writer：先把张量摊平成 host 数组（行主序）
                auto writeTensor = [&](const char* name, const torch::Tensor& E) {
                    std::vector<double> flat((size_t)npartials * (size_t)npartials, 0.0);
                    for (int i = 0; i < npartials; ++i)
                        for (int j = 0; j < npartials; ++j)
                            flat[(size_t)i * npartials + j] = E[i][j].item<double>();
                    root_writer.writeMatrix(name, flat, npartials);
                };
                // rec/gen 独立写：空 phsp 时 rec_err 为空但 gen_err 仍有效。
                if (errs[0].numel() > 0) {
                    writeTensor("interference_rec_err", errs[0]);
                    wrote_err = true;
                }
                if (errs[1].numel() > 0) {
                    writeTensor("interference_gen_err", errs[1]);
                    wrote_err = true;
                }
            }
            if (wrote_err) {
                auto t1 = std::chrono::high_resolution_clock::now();
                if (std::getenv("CTPWA_VERBOSE"))
                    std::printf("参数误差矩阵: %.1f ms\n",
                        std::chrono::duration<double, std::milli>(t1 - t0).count());
            } else {
                std::cerr << "参数误差矩阵未写出（Hessian 非正定/缺失，或对应样本为空）"
                          << std::endl;
            }
        }

        // 归一化/换算要用的样本量（Σw）与相干总额（乘回去就是原始积分）
        if (!P_diag.empty() || have_truth) {
            ctpwa::RootResultWriter::IntegralsSummary is;
            is.N_rec = N_rec_w; is.W_rec = W_rec_raw;
            is.N_gen = N_gen_w; is.W_gen = W_gen_raw;
            is.npartials = npartials;
            root_writer.writeIntegrals(is);
        }
        // 阶段 4.4b：ROOT 文件由 RootResultWriter 的析构关闭（正常/异常路径都走那里），
        // 这里**不能**再手动 Close+delete —— 双重关闭会让析构拿到已释放的 TFile。

        // std::cout << "Data written to ROOT file: " << filename << std::endl;

        ctpwa::ensure_device(target_dev);
}


void analysis::writeInterfResult(torch::Tensor params, const std::string& filename,
                           const std::vector<std::vector<int>>& pairs)
{
        TORCH_CHECK(ctpwa_is_cuda_like(params), "params 必须位于当前后端的设备上（CPU 构建用 CPU 张量）");
        TORCH_CHECK(!pairs.empty(), "pairs 不能为空");
        ctpwa::ensure_device(primary_dev_);
        auto wi_ev0 = event_layout_.events_offsets, wi_amp0 = event_layout_.amp_offsets;
        auto wi_guard = makeScopeExit([this, wi_ev0, wi_amp0]() {
            event_layout_.events_offsets = wi_ev0;
            event_layout_.amp_offsets = wi_amp0;
            ctpwa::ensure_device(primary_dev_);
        });
        int npartials = (int)amplitudes_.nSLvectors.size();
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
        torch::Tensor extended_vector;
        int nt = 0;
        if (params_.hasCouplingMatrix()) {
            TORCH_CHECK(params.dtype() == torch::kFloat64,
                "params must be float64 with coupling matrix");
            const auto& cm = params_.couplingMatrix();
            int ncf = cm.n_free, na = cm.n_amps;
            nt = (int)params.size(0) - 2 * ncf;
            auto ext = torch::empty({2 * na + nt},
                torch::TensorOptions().dtype(torch::kFloat64).device(dev));
            params_.extendCouplingParams(params.data_ptr<double>(),
                ext.data_ptr<double>(), ncf, nt);
            extended_vector = torch::complex(
                ext.slice(0, 0, na).to(TORCH_FLOAT),
                ext.slice(0, na, 2 * na).to(TORCH_FLOAT));
            if (nt > 0) {
                auto theta = params.slice(0, 2 * ncf, params.size(0));
                fit_state_.theta = theta.detach().clone();
                amp_calc_.reComputeAmps(amplitudes_.d_all_amplitudes.data(),
                    reinterpret_cast<const double*>(theta.data_ptr()),
                    amplitudes_.n_amplitudes, event_layout_.events_offsets, event_layout_.amp_offsets, amplitudes_.n_polar,
                    dev.index());
            }
        } else {
            TORCH_CHECK(params.dtype() == TORCH_COMPLEX,
                "params must be complex128 in legacy mode");
            extended_vector = params_.extendVector(params, dev);
        }
        std::vector<torch::Tensor> ev_per_gpu;
        for (size_t i = 0; i < amplitudes_.d_all_amplitudes.size(); ++i)
            ev_per_gpu.push_back(extended_vector.to(ctpwa_dev(i)));

        int N_phsp = 0;
        for (size_t gpu = 0; gpu < amplitudes_.d_all_amplitudes.size(); ++gpu)
            N_phsp += event_layout_.events[gpu][0];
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
        for (size_t gpu = 0; gpu < amplitudes_.d_all_amplitudes.size(); ++gpu) {
            int ne = event_layout_.events[gpu][0];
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
            cudaMemcpy(d_nsl, amplitudes_.nSLvectors.data(), npartials * sizeof(int),
                cudaMemcpyHostToDevice);
            double* d_total = nullptr;
            double* d_partial = nullptr;
            double* d_intf = nullptr;
            if (!amplitudes_.phsp_freed) {
                // phsp 驻留模式: 每 GPU 全尺寸结果缓冲
                cudaMalloc(&d_total, ne * sizeof(double));
                cudaMalloc(&d_partial, (size_t)ne * npartials * sizeof(double));
                cudaMemset(d_partial, 0, (size_t)ne * npartials * sizeof(double));
                cudaMalloc(&d_intf, (size_t)ne * npairs * sizeof(double));
            }
            // 本函数只用逐事例干涉项（d_intf）与 partial，矩阵传 nullptr
            cudaMemset(d_total_integral, 0, sizeof(double));

            if (!amplitudes_.phsp_freed) {
                const ctComplex* d_amp_res = amplitudes_.d_all_amplitudes[gpu];
                ctComplex* d_amp_dbl = nullptr;
                if (amplitudes_.float_amps && !ctIsFloatComplex) {
                    size_t nElem = (size_t)ne * amplitudes_.n_polar * amplitudes_.n_amplitudes;
                    d_amp_dbl = upcastAmpSegToDouble(d_amp_res, nElem);
                    d_amp_res = d_amp_dbl;
                }
                computeResults(d_amp_res,
                    reinterpret_cast<const ctComplex*>(ev_per_gpu[gpu].data_ptr()),
                    d_total, d_total_integral, d_partial, nullptr, d_intf,
                    nullptr, nullptr, nullptr,
                    d_pair_list, npairs,
                    d_nsl, npartials, ne, amplitudes_.n_amplitudes, amplitudes_.n_polar);
                if (d_amp_dbl) cudaFree(d_amp_dbl);
            } else {
                // phsp 流式模式: 按批重算 phsp 振幅 → computeResults 逐批累加
                const int PHSP_BATCH = 100000;
                long long per_ev_bytes = (long long)amplitudes_.n_polar * amplitudes_.n_amplitudes * 8;
                int batch_cap = PHSP_BATCH;
                if (per_ev_bytes > 0) {
                    long long cap = 200LL * 1024 * 1024 / per_ev_bytes;
                    if (cap < 2000) cap = 2000;
                    if (cap < batch_cap) batch_cap = (int)cap;
                }
                auto saved_ev = event_layout_.events_offsets, saved_amp = event_layout_.amp_offsets;
                for (int c0 = 0; c0 < ne; c0 += batch_cap) {
                    int nch = std::min(batch_cap, ne - c0);
                    std::vector<std::map<std::string, std::vector<LorentzVector>>> Vp4_chunk(event_layout_.n_gpus);
                    for (int g = 0; g < event_layout_.n_gpus; ++g) {
                        if (g == (int)gpu) {
                            for (const auto& [k, v] : Vp4_all_[gpu])
                                Vp4_chunk[g][k].assign(v.begin() + c0, v.begin() + c0 + nch);
                            event_layout_.events_offsets[g] = {0, nch};
                            event_layout_.amp_offsets[g] = {0, nch * amplitudes_.n_polar * amplitudes_.n_amplitudes};
                        } else {
                            for (const auto& [k, v] : Vp4_all_[g])
                                Vp4_chunk[g][k].assign(v.begin(), v.begin() + 1);
                            event_layout_.events_offsets[g] = {0, 1};
                            event_layout_.amp_offsets[g] = {0, amplitudes_.n_polar * amplitudes_.n_amplitudes};
                        }
                    }
                    ctpwa::MultiGpuStorage<ctComplex> d_chunk = calculateAmplitudes(Vp4_chunk);
                    ctpwa::ensure_device(gpu);
                    // 与 writeResult 共用同一套分块缓冲（够用就复用）
                    ctpwa::OutputWorkspace& outWs = outputWorkspace((int)gpu);
                    double* d_ct = outWs.chunkTotal((size_t)nch);
                    double* d_cp = outWs.chunkPartial((size_t)nch * npartials);
                    cudaMemset(d_cp, 0, (size_t)nch * npartials * sizeof(double));
                    double* d_cintf = outWs.chunkInterf((size_t)nch * npairs);
                    {
                    const ctComplex* d_chunk_res = d_chunk[gpu];
                    if (amplitudes_.float_amps && !ctIsFloatComplex) {
                        size_t nElem = (size_t)nch * amplitudes_.n_polar * amplitudes_.n_amplitudes;
                        d_chunk_res = upcastAmpSegToDouble(
                            d_chunk_res, nElem, outWs.ampUpcast(nElem));
                    }
                    computeResults(d_chunk_res,
                        reinterpret_cast<const ctComplex*>(ev_per_gpu[gpu].data_ptr()),
                        d_ct, d_total_integral, d_cp, nullptr, d_cintf,
                        nullptr, nullptr, nullptr,
                        d_pair_list, npairs,
                        d_nsl, npartials, nch, amplitudes_.n_amplitudes, amplitudes_.n_polar);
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
                    for (int g = 0; g < event_layout_.n_gpus; ++g)
                        if (d_chunk[g]) { ctpwa::ensure_device(g); cudaFree(d_chunk[g]); }
                    ctpwa::ensure_device(gpu);
                }
                event_layout_.events_offsets = saved_ev;
                event_layout_.amp_offsets = saved_amp;
            }

            if (!amplitudes_.phsp_freed) {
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
        if (!phsp_weights_.empty()) {
            const std::vector<double> w_host =
                loadPhspWeightsToHost(phsp_weights_, event_layout_.events);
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
        double dataIntegral = data_total_weight_ - bkg_integral_;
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
            if (!Vp4_all_.empty())
                for (const auto& kv : Vp4_all_[0]) sw.mom_names.push_back(kv.first);
            sw.n_mom = (int)sw.mom_names.size();
            sw.mom_host.assign((size_t)N_phsp * (size_t)std::max(1, sw.n_mom),
                               LorentzVector{0, 0, 0, 0});
            {
                int off = 0;
                for (size_t gpu = 0; gpu < Vp4_all_.size(); ++gpu) {
                    const int ne = event_layout_.events[gpu][0];
                    for (int m = 0; m < sw.n_mom; ++m) {
                        const auto& vec = Vp4_all_[gpu].at(sw.mom_names[(size_t)m]);
                        for (int e = 0; e < ne; ++e)
                            sw.mom_host[(size_t)(off + e) * sw.n_mom + m] = vec[e];
                    }
                    off += ne;
                }
            }
            std::vector<std::string> pnames;
            for (int i = 0; i < npartials; ++i) pnames.push_back(resonance_names_[i]);
            std::vector<std::string> pairnames;
            for (int q = 0; q < npairs; ++q)
                pairnames.push_back("interf_" + std::to_string(pair_named[q].first)
                                    + "_" + std::to_string(pair_named[q].second));
            std::vector<double> interf(h_interf, h_interf + (size_t)npairs * N_phsp);

            ctpwa::RootResultWriter writer(filename);
            writer.writeInterfWeights(wr, sw, pnames, pairnames, interf);
        }
        // h_* 由 h_guard 统一释放（含异常路径）。
        std::cout << "writeInterfResult: " << filename
                  << " (pairs=" << npairs << ", events=" << N_phsp << ")" << std::endl;
        return;
    
}
