// src/AnalysisMethods.cu — analysis 的剩余成员实现（M2 / Phase 2B 状态协议接入）
//
// 本文件是 Phase 2B 的 θ/A/Gram 协议装配层：
//   * getNLL / getHessian / reCalcAmp / computeMatrixErrors / computeFileBatchIntegrals
//     统一经 AnalysisState::ensureAmplitudes / ensureGram，不再写 fit_state_.theta，
//     也不再在 analysis 内重算/重建 A/Gram；
//   * 所有数据/权重/布局经 EventData；模型/∂A/∂θ 经唯一 fit runtime_；
//   * 批扫描（BatchIntegrals / MatrixErrors）走 runtime 的独立 batch 上下文
//     （evaluateBatchAmplitudes），不触碰 resident A/dF/state；
//   * B4 修复：getHessian 成功后 state θ/A/Gram 都在 params θ，不回退旧 θ。
//   * Phase 2C：batch A 分配消费 FitExecutionPlan；getNLL/getHessian/reCalcAmp 之后
//     刷新 MemoryLedger 并 verify（实际字节必须落在计划预算内，exact 必须相等）。
#include <Analysis.h>
#include <FitSnapshot.h>
#include <ToyMC.h>

#include <algorithm>
#include <complex>
#include <cstring>
#include <vector>

// ============================================================================
// release
// ============================================================================

void analysis::release()
{
        int saved_dev = 0;
        const bool ctx_ok = (cudaGetDevice(&saved_dev) == cudaSuccess &&
                             cudaFree(nullptr) == cudaSuccess);
        if (!ctx_ok) (void)cudaGetLastError();

        // state / EventData / runtime 各自在内部做“上下文已销毁则只 disarm”的
        // 探针；无论上下文是否可用都调用它们，保证 host 簿记清空且重复调用安全。
        state_.release();
        event_data_.release();
        runtime_.reset();
        runtime_resident_ok_ = false;
        // Phase 2C：释放后清空 plan/ledger/batch 峰值记（host 簿记；设备资源已由
        // state/EventData/runtime/workspace 的析构或 disarm 路径处理）。
        memory_ledger_ = ctpwa::MemoryLedger();
        fit_plan_ = ctpwa::FitExecutionPlan{};
        batch_a_peak_bytes_.clear();
        // Phase 2C 复审加固：各路径工作区峰值记账随 release 一并清空。
        output_full_peak_bytes_.clear();
        gram_workspace_peak_bytes_.clear();
        hessian_transient_peak_bytes_.clear();
        scan_workspace_peak_bytes_.clear();

        if (ctx_ok) {
            ctpwa::ensure_device(primary_dev_);
            // 这些表也按 primary_dev_ 分配，先切到主卡再释放。
            params_.freeCouplingData();
            // NLL 的跨 forward 缓存也必须随 analysis 生命周期释放；否则重复构造会
            // 让旧模型的梯度/phsp workspace 长期驻留在各 GPU 上。
            if (nll_ws_) { nll_ws_->release(); nll_ws_.reset(); }
            // Hessian 临时工作区同样随对象生命周期结束（DevBuffer 在自己的设备上释放）
            hess_ws_.reset();
            out_ws_.clear();
            // 析构/释放不能成为新的 current-device 污染源：恢复进入前的设备。
            ctpwa::ensure_device(saved_dev);
        } else {
            // 进程退出期 CUDA 上下文可能已销毁：workspace 的裸设备缓冲不能安全 free，
            // 沿用旧 release 的“只清 host 簿记、由驱动回收”约定（state/EventData/
            // runtime 已在上面按 disarm 语义处理；workspace 对象留待进程退出）。
        }
        fit_state_.initialized = false;
}

// ============================================================================
// Phase 2B 内部辅助
// ============================================================================

void analysis::prepareStateAtTheta(const torch::Tensor& params, bool need_gram,
                                   bool allow_skip)
{
        TORCH_CHECK(state_.initialized(), "analysis: state not initialized");
        const int n_cpl = getNVector();
        const int n_theta = state_.nTheta();
        torch::Tensor theta_dev;
        std::vector<double> theta_host;
        if (n_theta > 0) {
            theta_dev = params.slice(0, 2 * n_cpl, params.size(0))
                            .detach().contiguous();
            if (allow_skip) {
                torch::Tensor cpu = theta_dev.to(torch::kCPU).contiguous();
                theta_host.assign(cpu.data_ptr<double>(),
                                  cpu.data_ptr<double>() + n_theta);
            }
        }
        if (allow_skip && state_.thetaValid() && state_.amplitudesValid() &&
            state_.derivativesValid() && (!need_gram || state_.gramValid())) {
            // 冷路径去重：θ 逐值相等（exact，避免容差误跳）且 A/∂A/∂θ/(需要时)Gram
            // 都已就绪 → 状态已在同一参数点，直接复用。若 state 曾失效，上面任一
            // ready 标志为 false，不会跳过。
            const std::vector<double>& cur = state_.thetaHost();
            bool same = (cur.size() == theta_host.size());
            for (size_t i = 0; same && i < cur.size(); ++i)
                if (cur[i] != theta_host[i]) same = false;
            if (same) return;
        }
        if (n_theta > 0) {
            // 保守重算（不在热路径做逐轮比较；state 负责版本/失效语义）。
            state_.ensureAmplitudes(theta_dev);
        } else {
            state_.ensureAmplitudes(torch::Tensor());
        }
        if (need_gram) state_.ensureGram();
}

analysis::FreedResidentBatch analysis::makeFreedResidentBatch() const
{
        const auto& layout = event_data_.amplitudeLayout();
        const auto& events = event_data_.events();
        const auto& mom = event_data_.momenta();
        const int n_gpus = event_data_.nGpus();
        const int PA = layout.n_polar * layout.n_amplitudes;
        FreedResidentBatch out;
        out.momenta.resize(static_cast<size_t>(n_gpus));
        out.events_offsets.resize(static_cast<size_t>(n_gpus));
        out.amp_offsets.resize(static_cast<size_t>(n_gpus));
        for (int g = 0; g < n_gpus; ++g) {
            TORCH_CHECK(events[g].size() >= 2, "makeFreedResidentBatch: invalid events row");
            const int nP = events[g][0];
            const int nD = events[g][1];
            const int nB = events[g].size() > 2 ? events[g][2] : 0;
            // 与旧 Initialize 的 Vp4_db 一致：从全量四动量中取 data|bkg 段。
            TORCH_CHECK(g < static_cast<int>(mom.size()), "makeFreedResidentBatch: missing momenta");
            for (const auto& [name, v] : mom[g]) {
                TORCH_CHECK(static_cast<int>(v.size()) >= nP + nD + nB,
                    "makeFreedResidentBatch: momenta shorter than events");
                out.momenta[g][name].assign(v.begin() + nP, v.begin() + nP + nD + nB);
            }
            // 主表相对约定（phsp 不驻留）：data 在 0，bkg 在 nD·PA。
            out.events_offsets[g] = {0, nD, nD + nB};
            out.amp_offsets[g] = {0, nD * PA, (nD + nB) * PA};
        }
        return out;
}

ctpwa::MultiGpuStorage<ctComplex> analysis::evaluateBatchStorage(
    const std::vector<std::map<std::string, std::vector<LorentzVector>>>& vp4,
    const std::vector<std::vector<int>>& events_offsets,
    const std::vector<std::vector<int>>& amp_offsets,
    const double* theta_dev)
{
        TORCH_CHECK(runtime_ != nullptr, "analysis: runtime unavailable for batch evaluation");
        TORCH_CHECK(fit_plan_.n_gpus > 0,
            "analysis: FitExecutionPlan unavailable for batch evaluation");
        const auto& layout = event_data_.amplitudeLayout();
        TORCH_CHECK(vp4.size() == amp_offsets.size() && vp4.size() == events_offsets.size(),
            "evaluateBatchStorage: momenta/offsets size mismatch (momenta=", vp4.size(),
            ", events_offsets=", events_offsets.size(),
            ", amp_offsets=", amp_offsets.size(), ")");
        TORCH_CHECK(static_cast<int>(vp4.size()) <= fit_plan_.n_gpus,
            "evaluateBatchStorage: batch GPUs (", vp4.size(),
            ") exceed plan n_gpus (", fit_plan_.n_gpus, ")");
        // 输出 A 表由本层按 FitExecutionPlan 的 batch_a 预算分配（计划消费者）；
        // runtime 只写不拥有。超过计划预算在 allocateBatchAmplitudes 显式抛错。
        ctpwa::MultiGpuStorage<ctComplex> amps =
            ctpwa::ExecutionPlanApply::allocateBatchAmplitudes(
                fit_plan_, amp_offsets, layout.float_amps);
        // 记录本卡 batch A 峰值（budget region 对账；不参与尺寸公式）。
        for (std::size_t g = 0; g < amps.size(); ++g) {
            if (batch_a_peak_bytes_.size() <= g) batch_a_peak_bytes_.resize(g + 1, 0);
            const std::size_t bytes = amps.at(g).bytes();
            if (bytes > batch_a_peak_bytes_[g]) batch_a_peak_bytes_[g] = bytes;
        }
        ctpwa::ledgerRecordPerGpu(memory_ledger_, "batch_a", batch_a_peak_bytes_,
                                  fit_plan_.n_gpus);
        std::vector<ctComplex*> out_ptrs = amps.data();
        ctpwa::ResidentMomentaBatchView view{&vp4, &events_offsets, &amp_offsets};
        runtime_->evaluateBatchAmplitudes(view, theta_dev, out_ptrs);
        ctpwa::ensure_device(primary_dev_);
        return amps;
}

// ============================================================================
// Phase 2C：MemoryLedger 刷新（实际持有/峰值字节 → planned 对账）
// ============================================================================

void analysis::refreshMemoryLedger()
{
        if (fit_plan_.n_gpus <= 0 || memory_ledger_.rows().empty()) return;
        const int n_gpus = fit_plan_.n_gpus;
        // 把单卡字节放到指定 GPU 的 per-GPU 向量（其余卡记 0）；用于“仅某卡持有”
        // 的 region（gram/theta/hessian_workspace），保证 init 后 18 个 region
        // 全部有记录（未用路径记 0，verify 时 0 <= budget 恒成立）。
        auto perGpuOnly = [n_gpus](std::size_t bytes, int at) {
            std::vector<std::size_t> v(static_cast<std::size_t>(n_gpus), 0);
            if (at >= 0 && at < n_gpus) v[static_cast<std::size_t>(at)] = bytes;
            return v;
        };

        // ---- 计划管理的 exact / 状态缓存 region（来自 AnalysisState）----
        if (state_.initialized()) {
            if (state_.amplitudesValid()) {
                const auto& arcs = state_.amplitudes();
                std::vector<std::size_t> resident(static_cast<std::size_t>(n_gpus), 0);
                for (int g = 0; g < n_gpus; ++g) {
                    if (static_cast<std::size_t>(g) < arcs.d_all_amplitudes.size())
                        resident[static_cast<std::size_t>(g)] =
                            arcs.d_all_amplitudes.at(static_cast<std::size_t>(g)).bytes();
                }
                ctpwa::ledgerRecordPerGpu(memory_ledger_, "resident_a", resident, n_gpus);
            }
            if (state_.gramValid()) {
                const auto& gram = state_.gram();
                ctpwa::ledgerRecordPerGpu(
                    memory_ledger_, "gram",
                    perGpuOnly(gram.d_phsp_matrix.bytes(), fit_plan_.gram_device),
                    n_gpus);
                ctpwa::ledgerRecordPerGpu(
                    memory_ledger_, "gram_double",
                    perGpuOnly(gram.d_phsp_matrix_double.bytes(), fit_plan_.gram_device),
                    n_gpus);
            }
            if (state_.thetaValid()) {
                // 逻辑字节（不触发 D2H；NLL 热路径也不复制 θ）。
                const torch::Tensor& theta = state_.theta();
                const std::size_t theta_bytes =
                    theta.defined()
                        ? static_cast<std::size_t>(theta.numel()) * sizeof(double)
                        : 0u;
                ctpwa::ledgerRecordPerGpu(
                    memory_ledger_, "theta",
                    perGpuOnly(theta_bytes, fit_plan_.primary_device), n_gpus);
            }
        }

        // ---- input_weights：EventData 中实际存在的权重数组字节 ----
        // 计划按全样本 (nPhsp+nData+nBkg)*8 上界；无权重样本为 nullptr，实际更小。
        if (!event_data_.released() && event_data_.nGpus() > 0) {
            const auto& ev = event_data_.events();
            const auto& dw = event_data_.dataWeights();
            const auto& pw = event_data_.phspWeights();
            const auto& bw = event_data_.bkgWeights();
            std::vector<std::size_t> wbytes(static_cast<std::size_t>(n_gpus), 0);
            for (int g = 0; g < n_gpus; ++g) {
                if (static_cast<std::size_t>(g) >= ev.size()) continue;
                const auto& row = ev[static_cast<std::size_t>(g)];
                std::size_t b = 0;
                if (row.size() > 1 && static_cast<std::size_t>(g) < dw.size() &&
                    dw[static_cast<std::size_t>(g)] != nullptr)
                    b += static_cast<std::size_t>(row[1]) * sizeof(double);
                if (!row.empty() && static_cast<std::size_t>(g) < pw.size() &&
                    pw[static_cast<std::size_t>(g)] != nullptr)
                    b += static_cast<std::size_t>(row[0]) * sizeof(double);
                if (row.size() > 2 && static_cast<std::size_t>(g) < bw.size() &&
                    bw[static_cast<std::size_t>(g)] != nullptr)
                    b += static_cast<std::size_t>(row[2]) * sizeof(double);
                wbytes[static_cast<std::size_t>(g)] = b;
            }
            ctpwa::ledgerRecordPerGpu(memory_ledger_, "input_weights", wbytes, n_gpus);
        }

        // ---- runtime 报告的 SL 表 / aux / cache / scratch 峰值 ----
        // 峰值在 resident 物化与后续 reComputeAmps 期间可能上升，每次刷新重读。
        if (runtime_ != nullptr && runtime_->hasFitPlan()) {
            ctpwa::ledgerRecordPerGpu(memory_ledger_, "sl_table_peak",
                                      runtime_->fitSlTablePeakBytesPerGpu(), n_gpus);
            ctpwa::ledgerRecordPerGpu(memory_ledger_, "sl_table_aux",
                                      runtime_->fitCasAuxPeakBytesPerGpu(), n_gpus);
            ctpwa::ledgerRecordPerGpu(memory_ledger_, "sl_scratch_peak",
                                      runtime_->fitSlScratchPeakBytesPerGpu(), n_gpus);
            ctpwa::ledgerRecordPerGpu(memory_ledger_, "runtime_cache",
                                      runtime_->fitAmpCalcCacheBytesPerGpu(), n_gpus);
        }

        // ---- NLL / Hessian / Output workspace ----
        {
            std::vector<std::size_t> nll;
            if (nll_ws_) nll = nll_ws_->totalBytesPerGpu();
            ctpwa::ledgerRecordPerGpu(memory_ledger_, "nll_workspace", nll, n_gpus);
        }
        ctpwa::ledgerRecordPerGpu(
            memory_ledger_, "hessian_workspace",
            perGpuOnly(hess_ws_ ? hess_ws_->totalBytes() : 0u, fit_plan_.primary_device),
            n_gpus);
        {
            std::vector<std::size_t> outb(static_cast<std::size_t>(n_gpus), 0);
            for (int g = 0; g < n_gpus; ++g) {
                if (static_cast<std::size_t>(g) < out_ws_.size() &&
                    out_ws_[static_cast<std::size_t>(g)] != nullptr)
                    outb[static_cast<std::size_t>(g)] =
                        out_ws_[static_cast<std::size_t>(g)]->bytes();
            }
            ctpwa::ledgerRecordPerGpu(memory_ledger_, "output_workspace", outb, n_gpus);
        }

        // ---- batch scan / 流式写出 A 表峰值 ----
        ctpwa::ledgerRecordPerGpu(memory_ledger_, "batch_a", batch_a_peak_bytes_, n_gpus);

        // ---- Phase 2C 复审加固：write/Gram/Hessian/scan 实际峰值入账 ----
        // 各向量由对应写入者按 GPU 取 max 更新（Initialize 清零、release 清空）：
        //   output_full      : writeResult/writeInterfResult 全量写出缓冲（p2c-write 更新）；
        //   gram_workspace   : PhspGram* 构建/重建工作区（p2c-gram 输出参数）；
        //   hessian_transient: Full/CouplingHessianCtx.hessian_transient_peak（p2c-cache2）；
        //   scan_workspace   : BatchIntegrals workspace + primary 的 theta_dev（本层）；
        //   scan_runtime_cache: runtime 的唯一 scan context 上界报告（无 scan context
        //                       时为 0 向量 → 记录 0，验证 0 <= budget）；
        //   batch_api_cache  : fit runtime 的懒建 batch API 上下文（固定 1 GPU/device 0）
        //                       报告；未建/非 fit 返回空 → 按 0 补齐 n_gpus（验证 0 <= budget）。
        ctpwa::ledgerRecordPerGpu(memory_ledger_, "output_full",
                                  output_full_peak_bytes_, n_gpus);
        ctpwa::ledgerRecordPerGpu(memory_ledger_, "gram_workspace",
                                  gram_workspace_peak_bytes_, n_gpus);
        ctpwa::ledgerRecordPerGpu(memory_ledger_, "hessian_transient",
                                  hessian_transient_peak_bytes_, n_gpus);
        ctpwa::ledgerRecordPerGpu(memory_ledger_, "scan_workspace",
                                  scan_workspace_peak_bytes_, n_gpus);
        {
            std::vector<std::size_t> scan_cache(static_cast<std::size_t>(n_gpus), 0);
            if (runtime_ != nullptr && runtime_->hasFitPlan()) {
                const std::vector<std::size_t> reported =
                    runtime_->fitScanRuntimeCacheBytesPerGpu();
                for (int g = 0; g < n_gpus; ++g) {
                    if (static_cast<std::size_t>(g) < reported.size())
                        scan_cache[static_cast<std::size_t>(g)] =
                            reported[static_cast<std::size_t>(g)];
                }
            }
            ctpwa::ledgerRecordPerGpu(memory_ledger_, "scan_runtime_cache", scan_cache,
                                      n_gpus);
        }
        {
            std::vector<std::size_t> batch_api(static_cast<std::size_t>(n_gpus), 0);
            if (runtime_ != nullptr && runtime_->hasFitPlan()) {
                const std::vector<std::size_t> reported =
                    runtime_->fitBatchApiCachePeakBytesPerGpu();
                for (int g = 0; g < n_gpus; ++g) {
                    if (static_cast<std::size_t>(g) < reported.size())
                        batch_api[static_cast<std::size_t>(g)] =
                            reported[static_cast<std::size_t>(g)];
                }
            }
            ctpwa::ledgerRecordPerGpu(memory_ledger_, "batch_api_cache", batch_api,
                                      n_gpus);
        }

        // 对账：exact 必须精确相等、已记录 budget 不得超限；不满足显式抛错。
        memory_ledger_.verify();
}

void analysis::rebuildResidentGram(const ctpwa::AmplitudeCache& amps,
                                   ctpwa::GramCache& gram)
{
        const auto& layout = event_data_.amplitudeLayout();
        TORCH_CHECK(!layout.phsp_freed,
            "rebuildResidentGram: phsp_freed streaming Gram cannot be rebuilt from resident A");
        ctpwa::ensure_device(primary_dev_);
        ctpwa::rebuildPhspGram(
            amps.d_all_amplitudes.data(), event_data_.events(),
            event_data_.phspWeights(), layout.float_amps, layout.n_amplitudes,
            layout.n_polar, primary_dev_, gram.d_phsp_matrix.data(),
            [this]() { return phspGramBatchEvents(); },
            &gram_workspace_peak_bytes_);
        // Phase 2C 复审加固：rebuild 的实际工作区峰值由 rebuildPhspGram 写入
        // gram_workspace_peak_bytes_；随后由调用方/本层 refresh 入账。
}

// ============================================================================
// 批积分：显式 θ 版本（state θ 与 MatrixErrors 局部 θ 镜像共用）
// ============================================================================

double analysis::computeFileBatchIntegralsAtTheta(
    const std::string& file_key,
    const std::vector<double>& theta_host,
    const torch::Tensor& ev_center,
    const std::vector<torch::Tensor>& ev_perturbed_p,
    const std::vector<torch::Tensor>& ev_perturbed_m,
    double* out_partial,
    double* out_scattering,
    double* out_square,
    double* out_p_partial,
    double* out_p_scattering,
    double* out_m_partial,
    double* out_m_scattering,
    int npartials,
    std::vector<double>* gram_re,
    std::vector<double>* gram_im,
    std::vector<double>* theta_dI,
    const std::vector<std::complex<double>>* coupling_v)
{
        TORCH_CHECK(runtime_ != nullptr, "computeFileBatchIntegrals: runtime unavailable");
        const auto& layout = event_data_.amplitudeLayout();
        TORCH_CHECK(theta_host.empty() || static_cast<int>(theta_host.size()) == state_.nTheta(),
            "computeFileBatchIntegrals: theta_host length mismatch (got ",
            theta_host.size(), ", expected ", state_.nTheta(), ")");

        // 局部分批偏移：BatchIntegrals 内部会临时改写二者并还原；指向局部副本，
        // EventData 的 resident offsets 保持不可变。
        std::vector<std::vector<int>> local_ev_off = event_data_.eventsOffsets();
        std::vector<std::vector<int>> local_amp_off = event_data_.ampOffsets();

        // 显式 θ（host）→ 主设备一份小缓冲；批回调复用同一 device 指针，避免每批
        // 重传；runtime 的 batch eval 不 D2H。
        ctpwa::DevBuffer<double> theta_dev;
        const double* theta_ptr = nullptr;
        std::size_t theta_bytes = 0;
        if (!theta_host.empty()) {
            theta_dev.allocate(primary_dev_, theta_host.size());
            TORCH_CHECK(theta_dev.data() != nullptr,
                "computeFileBatchIntegrals: theta device allocation failed");
            theta_bytes = theta_dev.bytes();
            ctpwa::ensure_device(primary_dev_);
            const cudaError_t err = cudaMemcpy(
                theta_dev.data(), theta_host.data(),
                theta_host.size() * sizeof(double), cudaMemcpyHostToDevice);
            TORCH_CHECK(err == cudaSuccess,
                "computeFileBatchIntegrals: theta H2D failed: ", cudaGetErrorString(err));
            theta_ptr = theta_dev.data();
        }

        // Phase 2C 复审加固：批扫描 workspace 峰值统一由本层合并进
        // scan_workspace_peak_bytes_（取历次 max）：
        //   * BatchIntegrals 上报每卡 ws_complex/ws_matrix/(upcast)/(weights)；
        //   * primary 另加本函数持有的 theta_dev（n_theta*8），与 FitExecutionPlan
        //     的 scan_workspace primary 公式一致；
        //   * 用 scope-exit 合并，异常中断也保留已发生的保守峰值；refreshMemoryLedger
        //     入账并 verify（实际 <= 计划预算）。
        std::vector<std::size_t> local_peak(
            static_cast<std::size_t>(std::max(1, event_data_.nGpus())), 0);
        auto merge_scan_peak = [this, &local_peak, theta_bytes]() {
            std::vector<std::size_t> merged = local_peak;
            if (theta_bytes > 0 && primary_dev_ >= 0 &&
                static_cast<std::size_t>(primary_dev_) < merged.size()) {
                merged[static_cast<std::size_t>(primary_dev_)] += theta_bytes;
            }
            if (scan_workspace_peak_bytes_.size() < merged.size())
                scan_workspace_peak_bytes_.resize(merged.size(), 0);
            for (std::size_t g = 0; g < merged.size(); ++g) {
                if (merged[g] > scan_workspace_peak_bytes_[g])
                    scan_workspace_peak_bytes_[g] = merged[g];
            }
        };
        auto scan_peak_guard = makeScopeExit([&]() { merge_scan_peak(); });

        ctpwa::BatchIntegralCtx ctx;
        ctx.data_files = &config_parser_.getDataFiles();
        ctx.data_order = &config_parser_.getDataOrder();
        ctx.particles = &event_data_.particles();
        ctx.events_offsets = &local_ev_off;
        ctx.amp_offsets = &local_amp_off;
        ctx.n_slvectors = &layout.nSLvectors;
        ctx.n_amplitudes = layout.n_amplitudes;
        ctx.n_polar = layout.n_polar;
        ctx.n_gpus = event_data_.nGpus();
        ctx.primary_dev = primary_dev_;
        ctx.float_amps = layout.float_amps;
        // Phase 2C：批扫描 chunk 来自 FitExecutionPlan（CTPWA_TRUTH_BATCH 已在
        // buildFitExecutionPlan 构造期处理）；BatchIntegrals 不再自行查 env/空闲显存。
        ctx.batch_size = fit_plan_.batch_scan_events;
        // 显式 θ（不再读全局 fit_state_.theta）；每批振幅走 runtime batch eval。
        ctx.current_theta_host = [&theta_host]() { return theta_host; };
        // Phase 2C 复审加固：批扫描 workspace 峰值输出（本地收集后合并，见上）。
        ctx.workspace_peak_bytes = &local_peak;
        ctx.calculate_amplitudes =
            [this, &local_ev_off, &local_amp_off, theta_ptr](
                const std::vector<std::map<std::string, std::vector<LorentzVector>>>& Vp4,
                int /*active_gpus*/, const double* /*theta_host_ptr*/) {
                // BatchIntegrals 在调用回调前刚把 (*events_offsets)/(*amp_offsets)
                // 写成本批局部偏移（active_gpus 行）；回调读同一份局部副本。
                return evaluateBatchStorage(Vp4, local_ev_off, local_amp_off, theta_ptr);
            };
        ctx.gram_re = gram_re;
        ctx.gram_im = gram_im;
        if (theta_dI != nullptr && coupling_v != nullptr && !theta_host.empty()) {
            ctx.theta_dI = theta_dI;
            ctx.theta_cross =
                [this, &local_ev_off, &local_amp_off, &layout, coupling_v, theta_dI](
                    const ctpwa::MultiGpuStorage<ctComplex>& amps,
                    const std::vector<int>& nev,
                    int active_gpus,
                    const std::vector<double*>& weights) {
                    std::vector<ctComplex*> a_ptrs = amps.data();
                    runtime_->accumulateBatchThetaDI(
                        a_ptrs, nev, active_gpus, weights,
                        local_ev_off, local_amp_off, layout.nSLvectors,
                        *coupling_v, *theta_dI);
                };
        }
        return ctpwa::computeFileBatchIntegrals(
            ctx, file_key, ev_center, ev_perturbed_p, ev_perturbed_m,
            out_partial, out_scattering, out_square,
            out_p_partial, out_p_scattering, out_m_partial, out_m_scattering, npartials);
}

double analysis::computeFileBatchIntegrals(
    const std::string& file_key,
    const torch::Tensor& ev_center,
    const std::vector<torch::Tensor>& ev_perturbed_p,
    const std::vector<torch::Tensor>& ev_perturbed_m,
    double* out_partial,
    double* out_scattering,
    double* out_square,
    double* out_p_partial,
    double* out_p_scattering,
    double* out_m_partial,
    double* out_m_scattering,
    int npartials)
{
        TORCH_CHECK(state_.initialized(), "computeFileBatchIntegrals: state not initialized");
        TORCH_CHECK(state_.thetaValid(), "computeFileBatchIntegrals: state theta is not valid");
        // 显式取 state 当前记录 θ（快照语义：批量积分与 resident A/Gram 同一 θ 点）。
        const std::vector<double> theta_host = state_.thetaHost();
        const double result = computeFileBatchIntegralsAtTheta(
            file_key, theta_host, ev_center, ev_perturbed_p, ev_perturbed_m,
            out_partial, out_scattering, out_square,
            out_p_partial, out_p_scattering, out_m_partial, out_m_scattering, npartials);
        // Phase 2C 复审加固：批积分路径（getFitFractions/efficiency/matrixForSample
        // 的底层）完成后刷新账本，把 scan_workspace 峰值入账并 verify。
        refreshMemoryLedger();
        return result;
}

// ============================================================================
// 统一 params 接口：getNLL
// ============================================================================

torch::Tensor analysis::getNLL(torch::Tensor params)
{
        TORCH_CHECK(fit_state_.initialized && state_.initialized(),
            "analysis not initialized: invalid or missing config file");
        TORCH_CHECK(params.defined() && params.dtype() == torch::kFloat64,
            "params must be float64");
        TORCH_CHECK(ctpwa_on_primary(params, primary_dev_),
            "params 必须位于主设备 (primary=" + std::to_string(primary_dev_) + ")，"
            "当前在 " + params.device().str());
        TORCH_CHECK(params.dim() == 1 && params.numel() == getNParams(),
            "getNLL: params size mismatch: got ", params.numel(),
            ", expected ", getNParams());

        const int n_cpl = getNVector();
        const int n_theta = state_.nTheta();

        // free-θ：ensureAmplitudes（A + ∂A/∂θ 对应本次 θ；不 ensure Gram，保留 NLL
        // 热路径的融合扫描工作量）；fixed-θ（nθ==0）：ensureGram 让常驻 B̄ 就绪。
        if (n_theta > 0) {
            torch::Tensor theta_dev = params.slice(0, 2 * n_cpl, params.size(0))
                                          .detach().contiguous();
            state_.ensureAmplitudes(theta_dev);
        } else {
            state_.ensureAmplitudes(torch::Tensor());
            state_.ensureGram();
        }

        // 调用作用域只读视图（A/θ 来自 state；权重/事件/布局来自 EventData）。
        ctpwa::FitSnapshot snap = state_.snapshot(event_data_);
        const auto& amps = snap.amplitudes();
        std::vector<ctComplex*> amp_ptrs = amps.d_all_amplitudes.data();
        std::vector<double*> data_w = event_data_.dataWeights();
        std::vector<double*> phsp_w = event_data_.phspWeights();
        std::vector<double*> bkg_w = event_data_.bkgWeights();
        ctComplex* d_gram = nullptr;
        cuDoubleComplex* d_gram_double = nullptr;
        if (state_.gramValid()) {
            const auto& gram = snap.gram();
            d_gram = gram.d_phsp_matrix.data();
            d_gram_double = gram.d_phsp_matrix_double.data();
        }
        const auto& layout = event_data_.amplitudeLayout();

        // NLLFunction 已移除内部 reComputeAmps/rebuildPhspGram（P2B.3/P2B.5）；
        // 前置条件由上面的 ensureAmplitudes（+ fixed-θ 的 ensureGram）满足。
        torch::Tensor out = NLLFunction::apply(
            params, &params_, amp_ptrs, &runtime_->ampCalc(),
            d_gram, d_gram_double,
            event_data_.events(), event_data_.eventsOffsets(), event_data_.ampOffsets(),
            data_w, phsp_w, bkg_w, event_data_.bkgIntegral(),
            layout.n_amplitudes, layout.n_polar, &nllWorkspace());
        // Phase 2C：NLL workspace / runtime 峰值增长后刷新账本并 verify（budget ≤计划）。
        refreshMemoryLedger();
        return out;
}

// ============================================================================
// getHessian（B4 修复：更新 state θ/A/Gram，不回退旧缓存）
// ============================================================================

torch::Tensor analysis::getHessian(torch::Tensor params)
{
        TORCH_CHECK(fit_state_.initialized && state_.initialized(),
            "analysis not initialized: invalid or missing config file");
        TORCH_CHECK(ctpwa_is_cuda_like(params) && params.dtype() == torch::kFloat64,
            "params must be float64 on the backend device");
        TORCH_CHECK(ctpwa_on_primary(params, primary_dev_),
            "params 必须位于主设备 (primary=" + std::to_string(primary_dev_) + ")，"
            "当前在 " + params.device().str());
        TORCH_CHECK(params.dim() == 1 && params.numel() == getNParams(),
            "getHessian: params size mismatch: got ", params.numel(),
            ", expected ", getNParams());

        const int n_cpl = getNVector();
        const int n_theta = state_.nTheta();
        if (n_theta > 0) {
            torch::Tensor theta_dev = params.slice(0, 2 * n_cpl, params.size(0))
                                          .detach().contiguous();
            state_.ensureAmplitudes(theta_dev);
        } else {
            state_.ensureAmplitudes(torch::Tensor());
        }
        state_.ensureGram();

        // 调用作用域只读视图；成功后 state 的 θ/A/Gram 全部在 params θ 上（不恢复旧 θ）。
        ctpwa::FitSnapshot snap = state_.snapshot(event_data_);
        const auto& amps = snap.amplitudes();
        const auto& gram = snap.gram();
        std::vector<ctComplex*> amp_ptrs = amps.d_all_amplitudes.data();
        std::vector<double*> data_w = event_data_.dataWeights();
        std::vector<double*> phsp_w = event_data_.phspWeights();
        std::vector<double*> bkg_w = event_data_.bkgWeights();
        const auto& layout = event_data_.amplitudeLayout();

        ctpwa::FullHessianCtx ctx;
        ctx.d_all_amplitudes = &amp_ptrs;
        ctx.events = &event_data_.events();
        ctx.events_offsets = &event_data_.eventsOffsets();
        ctx.amp_offsets = &event_data_.ampOffsets();
        ctx.data_weights = &data_w;
        ctx.bkg_weights = &bkg_w;
        ctx.phsp_weights = &phsp_w;
        ctx.d_phsp_matrix = gram.d_phsp_matrix.data();
        ctx.params = &params_;
        ctx.amp_calc = &runtime_->ampCalc();
        ctx.n_amplitudes = layout.n_amplitudes;
        ctx.n_polar = layout.n_polar;
        ctx.primary_dev = primary_dev_;
        ctx.float_amps = layout.float_amps;
        ctx.phsp_freed = layout.phsp_freed;
        ctx.data_total_weight = event_data_.dataTotalWeight();
        ctx.bkg_integral = event_data_.bkgIntegral();
        // 跨调用复用 Hessian 临时缓冲；workspace 由 analysis 持有，多对象互不影响。
        ctx.hess_ws = &hessWorkspace(primary_dev_);
        ctx.nll_ws = &nllWorkspace();
        ctx.free_params_to_amplitudes =
            [this](const torch::Tensor& v) { return freeParamsToAmplitudes(v); };
        // Phase 2C 复审加固：Hessian 分块/快路径从冻结策略（计划）读取，不再查
        // env/空闲显存；瞬态峰值写入本对象成员 → refresh 记入 region
        // hessian_transient 并 verify。
        ctx.hessian_segment_chunk = fit_plan_.hessian_segment_chunk_events;
        ctx.hessian_unified_chunk = fit_plan_.hessian_unified_chunk_events;
        ctx.hessian_fast = fit_plan_.policy.hess_fast;
        ctx.hessian_transient_peak = &hessian_transient_peak_bytes_;
        // FullHessian 已移除内部 reComputeAmps/rebuildPhspGram：A/∂A/∂θ 与 Gram
        // 已由上面的 ensure 步骤对齐到 params θ。
        torch::Tensor out = ctpwa::getHessian(ctx, params);
        // Phase 2C：Hessian workspace 实际字节入账并 verify（仅 primary region）。
        refreshMemoryLedger();
        return out;
}

// ============================================================================
// reCalcAmp：θ/A/Gram 统一到 params（= 自由 θ 向量）
// ============================================================================

void analysis::reCalcAmp(torch::Tensor params)
{
        TORCH_CHECK(fit_state_.initialized && state_.initialized(),
            "reCalcAmp: analysis not initialized");
        TORCH_CHECK(ctpwa_is_cuda_like(params), "params 必须位于当前后端的设备上（CPU 构建用 CPU 张量）");
        TORCH_CHECK(params.dtype() == torch::kFloat64, "params must be float64");
        TORCH_CHECK(params.dim() == 1, "params must be 1-dimensional");
        TORCH_CHECK(params.numel() == state_.nTheta(),
            "params size mismatch: got ", params.numel(),
            ", expected ", state_.nTheta());

        if (state_.nTheta() > 0) {
            TORCH_CHECK(ctpwa_on_primary(params, primary_dev_),
                "reCalcAmp: params 必须位于主设备 (primary=" +
                std::to_string(primary_dev_) + ")");
            // θ 变了：ensureAmplitudes 重算 A + ∂A/∂θ 并把 Gram 标记为脏，随后
            // ensureGram 重建常驻 B̄（否则矩阵/份额会拿到过期值）。
            state_.ensureAmplitudes(params.contiguous());
        } else {
            state_.ensureAmplitudes(torch::Tensor());
        }
        state_.ensureGram();
        // Phase 2C：θ/A/Gram 变化后刷新账本（resident_a 等 exact 仍相等；峰值更新）。
        refreshMemoryLedger();
}

// ============================================================================
// computeCouplingHessian（耦合方向 Hessian；读 state A/Gram + EventData）
// ============================================================================

torch::Tensor analysis::computeCouplingHessian(torch::Tensor vector)
{
        TORCH_CHECK(state_.initialized(), "computeCouplingHessian: state not initialized");
        TORCH_CHECK(state_.gramValid(),
            "computeCouplingHessian: phsp Gram 尚未就绪（需要 ensureGram/getHessian/"
            "reCalcAmp/writeResult 之一先刷新）");
        const auto& layout = event_data_.amplitudeLayout();
        const auto& amps = state_.amplitudes();
        const auto& gram = state_.gram();
        std::vector<ctComplex*> amp_ptrs = amps.d_all_amplitudes.data();
        std::vector<double*> data_w = event_data_.dataWeights();
        std::vector<double*> bkg_w = event_data_.bkgWeights();
        ctpwa::CouplingHessianCtx ctx;
        ctx.d_all_amplitudes = &amp_ptrs;
        ctx.events = &event_data_.events();
        ctx.amp_offsets = &event_data_.ampOffsets();
        ctx.data_weights = &data_w;
        ctx.bkg_weights = &bkg_w;
        ctx.d_phsp_matrix = gram.d_phsp_matrix.data();
        ctx.params = &params_;
        ctx.n_amplitudes = layout.n_amplitudes;
        ctx.n_polar = layout.n_polar;
        ctx.float_amps = layout.float_amps;
        ctx.primary_dev = primary_dev_;
        ctx.data_total_weight = event_data_.dataTotalWeight();
        ctx.bkg_integral = event_data_.bkgIntegral();
        ctx.free_params_to_amplitudes =
            [this](const torch::Tensor& v) { return freeParamsToAmplitudes(v); };
        // Phase 2C 复审加固：与 getHessian 同源填 Hessian 分块/快路径/瞬态峰值。
        ctx.hessian_segment_chunk = fit_plan_.hessian_segment_chunk_events;
        ctx.hessian_unified_chunk = fit_plan_.hessian_unified_chunk_events;
        ctx.hessian_fast = fit_plan_.policy.hess_fast;
        ctx.hessian_transient_peak = &hessian_transient_peak_bytes_;
        torch::Tensor out = ctpwa::computeCouplingHessian(ctx, vector);
        // Phase 2C 复审加固：耦合 Hessian 的瞬态峰值也入账并 verify。
        refreshMemoryLedger();
        return out;
}

// ============================================================================
// computeMatrixErrors（MatrixErrors 的 set/get_theta 改为局部 θ 镜像）
// ============================================================================

std::vector<torch::Tensor> analysis::computeMatrixErrors(
    torch::Tensor params, torch::Tensor hessian_in,
    ctpwa::MatrixErrorTruthCenter* truth_center)
{
        TORCH_CHECK(fit_state_.initialized && state_.initialized(),
            "computeMatrixErrors: analysis not initialized");
        TORCH_CHECK(ctpwa_is_cuda_like(params) && params.dtype() == torch::kFloat64,
            "params 必须是当前后端设备上的 float64 统一参数 [Re p, Im p, θ]");
        TORCH_CHECK(ctpwa_on_primary(params, primary_dev_),
            "computeMatrixErrors: params 必须位于主设备");
        TORCH_CHECK(params.dim() == 1 && params.numel() == getNParams(),
            "computeMatrixErrors: params size mismatch: got ", params.numel(),
            ", expected ", getNParams());
        if (hessian_in.defined() && hessian_in.numel() > 0) {
            TORCH_CHECK(hessian_in.dtype() == torch::kFloat64, "hessian 必须是 float64");
            TORCH_CHECK(ctpwa_on_primary(hessian_in, primary_dev_),
                "hessian 必须位于主设备");
            TORCH_CHECK(hessian_in.dim() == 2 &&
                        hessian_in.size(0) == getNParams() &&
                        hessian_in.size(1) == getNParams(),
                "hessian 维度与 params 不一致: ", hessian_in.size(0), "x",
                hessian_in.size(1), " vs ", getNParams());
        }

        // 先 ensure A/Gram 到 params θ（B4：结束后 state 保持 params θ，不回退旧 θ）。
        prepareStateAtTheta(params, /*need_gram=*/true, /*allow_skip=*/true);

        const auto& layout = event_data_.amplitudeLayout();
        const auto& gram = state_.gram();

        // 局部 θ 镜像：MatrixErrors 的 set_theta/get_theta 只写这里（host vector），
        // 不触碰 AnalysisState / EventData；batch_integrals 用镜像 θ + 局部 offsets。
        std::vector<double> mirror_theta = state_.thetaHost();

        ctpwa::MatrixErrorCtx ctx;
        ctx.events = &event_data_.events();
        ctx.phsp_weights = &event_data_.phspWeights();
        ctx.n_slvectors = &layout.nSLvectors;
        ctx.d_phsp_matrix = gram.d_phsp_matrix.data();
        ctx.d_phsp_matrix_double = gram.d_phsp_matrix_double.data();
        ctx.n_amplitudes = layout.n_amplitudes;
        ctx.n_theta = state_.nTheta();
        ctx.primary_dev = primary_dev_;
        ctx.has_gen = config_parser_.getDataFiles().count("phsp_truth") > 0;
        ctx.n_vector = [this]() { return getNVector(); };
        ctx.free_params_to_amplitudes =
            [this](const torch::Tensor& cpl) { return freeParamsToAmplitudes(cpl); };
        if (!ctIsFloatComplex) {
            // 解析耦合导数：Parameters 的耦合矩阵按同一乘法序在 host 构造 ∂v/∂p_g；
            // MatrixErrors 用 Gram 二次型公式直接得到 dI/dW/dF，不再做 ±ε 差分。
            ctx.coupling_derivative = [this](const torch::Tensor& p, int64_t g) {
                auto pc = p.detach().to(torch::kCPU).contiguous();
                TORCH_CHECK(pc.scalar_type() == torch::kFloat64,
                    "MatrixErrors coupling_derivative: params must be float64");
                auto dv = params_.couplingDerivativeHost(pc.data_ptr<double>(), g);
                auto out = torch::empty({static_cast<int64_t>(dv.size())},
                    torch::TensorOptions().dtype(torch::kComplexDouble)
                                          .device(torch::kCPU));
                if (!dv.empty()) {
                    auto* dst = reinterpret_cast<std::complex<double>*>(out.data_ptr());
                    std::copy(dv.begin(), dv.end(), dst);
                }
                return out;
            };
        }
        ctx.hessian = [this](const torch::Tensor& p) { return getHessian(p); };
        ctx.set_theta = [&mirror_theta](const torch::Tensor& t) {
            if (!t.defined() || t.numel() == 0) { mirror_theta.clear(); return; }
            torch::Tensor cpu = t.detach().to(torch::kCPU).contiguous();
            TORCH_CHECK(cpu.scalar_type() == torch::kFloat64,
                "MatrixErrors set_theta: theta must be float64");
            const double* p = cpu.data_ptr<double>();
            mirror_theta.assign(p, p + cpu.numel());
        };
        ctx.get_theta = [&mirror_theta]() {
            return torch::tensor(mirror_theta,
                torch::TensorOptions().dtype(torch::kFloat64).device(torch::kCPU));
        };
        // θ 交叉导数需要 host 耦合向量 v 做分波投影；仅 double .so 可用。
        auto host_coupling = [&](const torch::Tensor& ev) {
            std::vector<std::complex<double>> out;
            if (ctIsFloatComplex) return out;
            auto vc = ev.detach().to(torch::kCPU).contiguous();
            if (vc.scalar_type() != torch::kComplexDouble) return out;
            const int64_t nv = vc.numel();
            const double* raw = reinterpret_cast<const double*>(vc.data_ptr());
            out.resize((size_t)nv);
            for (int64_t i = 0; i < nv; ++i)
                out[(size_t)i] = std::complex<double>(raw[2 * i], raw[2 * i + 1]);
            return out;
        };
        ctx.batch_integrals = [this, &mirror_theta](
            const std::string& sample, const torch::Tensor& ev,
            double* diag, double* off, int npart) {
            (void)computeFileBatchIntegralsAtTheta(
                sample, mirror_theta, ev, std::vector<torch::Tensor>{},
                std::vector<torch::Tensor>{}, diag, off, nullptr,
                nullptr, nullptr, nullptr, nullptr, npart);
        };
        ctx.batch_integrals_full = [this, &mirror_theta, &host_coupling](
            const std::string& sample, const torch::Tensor& ev,
            const std::vector<torch::Tensor>& ev_p,
            const std::vector<torch::Tensor>& ev_m,
            double* diag, double* off, double* sq,
            double* pp, double* ps, double* mp, double* ms, int npart,
            std::vector<double>* theta_dI) {
            std::vector<std::complex<double>> vh;
            const std::vector<std::complex<double>>* vptr = nullptr;
            if (theta_dI != nullptr) {
                vh = host_coupling(ev);
                if (!vh.empty()) vptr = &vh;
            }
            return computeFileBatchIntegralsAtTheta(
                sample, mirror_theta, ev, ev_p, ev_m,
                diag, off, sq, pp, ps, mp, ms, npart,
                nullptr, nullptr, theta_dI, vptr);
        };
        // Gram 模式：double .so 且 B（n_amp²）能复用 ws_matrix 时启用。phsp_truth
        // 一趟扫描只累加 B=Σw A A^H，中心与所有耦合方向 ±ε 的矩阵随后在 host
        // 用 B 收缩（O(n_free·n_amp²)），省掉 2·n_free 趟全样本 BF 收缩。
        {
            const int batch_scan = fit_plan_.batch_scan_events > 0
                                       ? fit_plan_.batch_scan_events
                                       : 100000;
            const std::size_t gram_elems =
                static_cast<std::size_t>(layout.n_amplitudes) *
                static_cast<std::size_t>(layout.n_amplitudes);
            const std::size_t ws_mat_elems =
                static_cast<std::size_t>(std::max(1, layout.n_amplitudes)) *
                static_cast<std::size_t>(batch_scan) *
                static_cast<std::size_t>(std::max(1, layout.n_polar));
            if (!ctIsFloatComplex && ws_mat_elems >= gram_elems) {
                ctx.batch_gram = [this, &mirror_theta, &host_coupling](
                    const std::string& sample, const torch::Tensor& ev,
                    std::vector<double>& gre, std::vector<double>& gim,
                    std::vector<double>* theta_dI) {
                    std::vector<std::complex<double>> vh;
                    const std::vector<std::complex<double>>* vptr = nullptr;
                    if (theta_dI != nullptr) {
                        vh = host_coupling(ev);
                        if (!vh.empty()) vptr = &vh;
                    }
                    return computeFileBatchIntegralsAtTheta(
                        sample, mirror_theta, ev, std::vector<torch::Tensor>{},
                        std::vector<torch::Tensor>{},
                        nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                        (int)event_data_.amplitudeLayout().nSLvectors.size(),
                        &gre, &gim, theta_dI, vptr);
                };
            }
        }
        // 重建侧 θ 交叉导数：直接消费 fit/resident 当前的 A 与 d_dF 表。
        ctx.resident_theta_dI = [this, &layout](const torch::Tensor& params,
                                                const std::vector<std::complex<double>>& v_host) {
            std::vector<double> out;
            if (state_.nTheta() <= 0 || !state_.amplitudesValid() ||
                !state_.derivativesValid())
                return out;
            const auto& amps = state_.amplitudes();
            std::vector<ctComplex*> amp_ptrs = amps.d_all_amplitudes.data();
            std::vector<double*> phsp_w = event_data_.phspWeights();
            out.assign((size_t)state_.nTheta() * layout.nSLvectors.size() *
                           layout.nSLvectors.size(), 0.0);
            runtime_->accumulateResidentPhspThetaDI(
                amp_ptrs, phsp_w, event_data_.eventsOffsets(),
                event_data_.ampOffsets(), layout.nSLvectors, v_host, out);
            return out;
        };
        std::vector<torch::Tensor> out =
            ctpwa::computeMatrixErrors(ctx, params, hessian_in, truth_center);
        // Phase 2C：矩阵误差扫描会刷新 A/Gram/Hessian 与 batch A；刷新账本并 verify。
        refreshMemoryLedger();
        return out;
}

// ============================================================================
// DIYMC 兼容包装（getIntensity 在 Initialize.cu；Phase 3：编排下沉到
// ctpwa::generateMC，内部走 GenbodPhaseSpaceSource + RejectionSampler，与本 analysis
// 的 intensity 回调；与独立 ToyMC 在同一 plan/seed/batch/source 下共用同一编排）
// ============================================================================

pybind11::dict analysis::generateMC(int64_t n, torch::Tensor params,
    uint64_t seed, std::string mode, int64_t batch,
    pybind11::object max_weight, pybind11::object max_trials)
{
        ctpwa::ToyMCContext tc;
        tc.config = &config_parser_;
        tc.n_params = getNParams();
        tc.initialized = fit_state_.initialized;
        tc.intensity = [this, &params](const torch::Tensor& ev) {
            return getIntensity(ev, params);
        };
        // Phase 3：把本 analysis 冻结的 plan 元信息传入兼容编排，供 stats 与独立
        // ToyMC 对齐（plan 本身仍由 getIntensity/ParameterPlan 唯一决定）。
        {
            const auto& plan =
                decay_info_.parameterPlan(fit_state_.frozen_fit_mode);
            tc.plan_spec_name = ctpwa::parameterizationSpecName(plan.spec);
            tc.n_vector = plan.nVector();
            tc.n_theta = plan.nTheta();
        }
        pybind11::dict result = ctpwa::generateMC(tc, n, params, seed, mode, batch,
                                                  max_weight, max_trials);
        // Phase 2C v2.2：generateMC 内部经 getIntensity 懒建 batch API 上下文；
        // 末尾刷新账本，把 batch_api_cache 峰值入账并 verify（无生成时保持 0）。
        refreshMemoryLedger();
        return result;
}

void analysis::writeMC(torch::Tensor events, const std::string& filename,
    pybind11::object weights) const
{
        ctpwa::writeMC(config_parser_, events, filename, weights);
}
