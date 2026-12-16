// src/AnalysisMethods.cu — analysis 的剩余成员实现（P4：从 Analysis.h 内联定义搬出）
//
// 这些方法此时都已经是"装配"形态（填 ctx + 调自由函数），搬出来只是为了让头文件
// 只留声明。方法体一字未改。
#include <Analysis.h>
#include <ToyMC.h>

void analysis::release()
{

        int saved_dev = 0;
        if (cudaGetDevice(&saved_dev) != cudaSuccess || cudaFree(nullptr) != cudaSuccess) {
            (void)cudaGetLastError();
            amplitudes_.d_all_amplitudes.clear();
            fit_state_.initialized = false;
            return;
        }

        amplitudes_.d_all_amplitudes.clear();

        ctpwa::ensure_device(primary_dev_);
        amplitudes_.d_phsp_matrix.reset();
        amplitudes_.d_phsp_matrix_double.reset();
        auto free_weights = [](std::vector<double*>& weights) {
            for (size_t g = 0; g < weights.size(); ++g) {
                ctpwa::ensure_device(static_cast<int>(g));
                if (weights[g]) cudaFree(weights[g]);
            }
            weights.clear();
        };
        free_weights(data_weights_);
        free_weights(phsp_weights_);
        free_weights(bkg_weights_);

        // 这些表也按 primary_dev_ 分配，先切到主卡再释放。
        params_.freeCouplingData();
        // NLL 的跨 forward 缓存也必须随 analysis 生命周期释放；否则重复构造会
        // 让旧模型的梯度/phsp workspace 长期驻留在各 GPU 上。
        if (nll_ws_) { nll_ws_->release(); nll_ws_.reset(); }
        // Hessian 临时工作区同样随对象生命周期结束（DevBuffer 在自己的设备上释放）
        hess_ws_.reset();
        out_ws_.clear();
        // 释放各 ResBlock、d_dF/static/JIT、slot 及 cas_list_ 的持久化资源。
        // AmpCalc::release 内部会保存并恢复 current device。
        amp_calc_.release();
        fit_state_.initialized = false;
        // 析构/释放不能成为新的 current-device 污染源：恢复进入前的设备。
        ctpwa::ensure_device(saved_dev);
    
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

        // P4：实现已搬到 ctpwa::computeFileBatchIntegrals（include/BatchIntegrals.h）。
        // 状态显式化 + 两个回调（θ 读取、按显式 θ 算振幅）。
        ctpwa::BatchIntegralCtx ctx;
        ctx.data_files = &config_parser_.getDataFiles();
        ctx.data_order = &config_parser_.getDataOrder();
        ctx.particles = &particles_;
        ctx.events_offsets = &event_layout_.events_offsets;
        ctx.amp_offsets = &event_layout_.amp_offsets;
        ctx.n_slvectors = &amplitudes_.nSLvectors;
        ctx.n_amplitudes = amplitudes_.n_amplitudes;
        ctx.n_polar = amplitudes_.n_polar;
        ctx.float_amps = amplitudes_.float_amps;
        ctx.n_polar = amplitudes_.n_polar;
        ctx.n_gpus = event_layout_.n_gpus;
        ctx.primary_dev = primary_dev_;
        ctx.float_amps = amplitudes_.float_amps;
        ctx.current_theta_host = [this]() { return currentThetaHost(); };
        ctx.calculate_amplitudes = [this](
            const std::vector<std::map<std::string, std::vector<LorentzVector>>>& Vp4,
            int active_gpus, const double* d_theta) {
            return calculateAmplitudes(Vp4, nullptr, active_gpus, d_theta);
        };
        return ctpwa::computeFileBatchIntegrals(
            ctx, file_key, ev_center, ev_perturbed_p, ev_perturbed_m,
            out_partial, out_scattering, out_square,
            out_p_partial, out_p_scattering, out_m_partial, out_m_scattering, npartials);
    
}

std::vector<torch::Tensor> analysis::computeMatrixErrors(
    torch::Tensor params, torch::Tensor hessian_in)
{

        // P4：计算在 ctpwa::computeMatrixErrors（include/MatrixErrors.h）。
        // 状态走 ctx 字段，算法走回调——本类只做装配。
        ctpwa::MatrixErrorCtx ctx;
        ctx.events = &event_layout_.events;
        ctx.phsp_weights = &phsp_weights_;
        ctx.n_slvectors = &amplitudes_.nSLvectors;
        ctx.d_phsp_matrix = amplitudes_.d_phsp_matrix.data();
        ctx.d_phsp_matrix_double = amplitudes_.d_phsp_matrix_double.data();
        ctx.n_amplitudes = amplitudes_.n_amplitudes;
        ctx.n_theta = params_.nFreeTheta();
        ctx.primary_dev = primary_dev_;
        ctx.has_gen = config_parser_.getDataFiles().count("phsp_truth") > 0;
        ctx.n_vector = [this]() { return getNVector(); };
        ctx.free_params_to_amplitudes =
            [this](const torch::Tensor& cpl) { return freeParamsToAmplitudes(cpl); };
        ctx.hessian = [this](const torch::Tensor& p) { return getHessian(p); };
        ctx.set_theta = [this](const torch::Tensor& t) { fit_state_.theta = t; };
        ctx.get_theta = [this]() { return fit_state_.theta; };
        ctx.batch_integrals_full =
            [this](const std::string& sample, const torch::Tensor& ev,
                   const std::vector<torch::Tensor>& ev_p,
                   const std::vector<torch::Tensor>& ev_m,
                   double* diag, double* off, double* sq,
                   double* pp, double* ps, double* mp, double* ms, int npart) {
                return computeFileBatchIntegrals(sample, ev, ev_p, ev_m,
                                                 diag, off, sq, pp, ps, mp, ms, npart);
            };
        return ctpwa::computeMatrixErrors(ctx, params, hessian_in);
    
}

void analysis::initializeMultiGPUs(std::vector<int> init_events)
{

        // 根据GPU个数分配evets给events_，每个元素都均匀分配
        if (event_layout_.n_gpus != 0)
        {
            event_layout_.events.clear();                         // 清空旧数据
            event_layout_.events.resize(event_layout_.n_gpus);                 // 为每个 GPU 预留一行

            // 为每个 GPU 的每一列（事件类型）预先分配空间
            for (int gpu = 0; gpu < event_layout_.n_gpus; ++gpu) {
                event_layout_.events[gpu].resize(init_events.size());
            }

            // 对每一种事件类型进行分配
            for (size_t j = 0; j < init_events.size(); ++j) {
                int val = init_events[j];            // 该类事件的总数
                int base = val / event_layout_.n_gpus;            // 每个 GPU 至少获得的数量
                int remainder = val % event_layout_.n_gpus;       // 余数，前 remainder 个 GPU 各多得 1

                for (int gpu = 0; gpu < event_layout_.n_gpus; ++gpu) {
                    event_layout_.events[gpu][j] = base + (gpu < remainder ? 1 : 0);
                }
            }
        }
        else
        {
            std::cerr << "No GPUs available. Running on CPU." << std::endl;
        }
    
}

torch::Tensor analysis::getHessian(torch::Tensor params)
{

        // P4：实现已搬到 ctpwa::getHessian（include/FullHessian.h）。
        // 十二轮的"先搬底层"到这里收口：它曾经的 12 个依赖只剩 1 个还需要回调。
        ctpwa::FullHessianCtx ctx;
        ctx.d_all_amplitudes = &amplitudes_.d_all_amplitudes.data();
        ctx.events = &event_layout_.events;
        ctx.events_offsets = &event_layout_.events_offsets;
        ctx.amp_offsets = &event_layout_.amp_offsets;
        ctx.data_weights = &data_weights_;
        ctx.bkg_weights = &bkg_weights_;
        ctx.phsp_weights = &phsp_weights_;
        ctx.d_phsp_matrix = amplitudes_.d_phsp_matrix.data();
        ctx.params = &params_;
        ctx.amp_calc = &amp_calc_;
        ctx.n_amplitudes = amplitudes_.n_amplitudes;
        ctx.n_polar = amplitudes_.n_polar;
        ctx.primary_dev = primary_dev_;
        ctx.float_amps = amplitudes_.float_amps;
        ctx.phsp_freed = amplitudes_.phsp_freed;
        ctx.data_total_weight = data_total_weight_;
        ctx.bkg_integral = bkg_integral_;
        // 跨调用复用 Hessian 临时缓冲；workspace 由 analysis 持有，多对象互不影响。
        ctx.hess_ws = &hessWorkspace(primary_dev_);
        ctx.nll_ws = &nllWorkspace();
        ctx.free_params_to_amplitudes =
            [this](const torch::Tensor& v) { return freeParamsToAmplitudes(v); };
        return ctpwa::getHessian(ctx, params);
    
}

torch::Tensor analysis::getNLL(torch::Tensor params)
{

        TORCH_CHECK(fit_state_.initialized, "analysis not initialized: invalid or missing config file");

        TORCH_CHECK(params.dtype() == torch::kFloat64, "params must be float64");
        TORCH_CHECK(ctpwa_on_primary(params, primary_dev_),
            "params 必须位于主设备 (primary=" + std::to_string(primary_dev_) + ")，"
            "当前在 " + params.device().str());

        // 记录当前 θ：真值/积分路径（getFitFractions/getEfficiency/矩阵）不读驻留
        // 振幅，必须显式带 θ；这里顺手记下，拟合循环里最后一次调用的 θ 就是最优点。
        if (params_.nFreeTheta() > 0) {
            const int n_cpl = getNVector();
            if (params.numel() == 2 * n_cpl + params_.nFreeTheta())
                fit_state_.theta = params.slice(0, 2 * n_cpl, params.size(0)).detach().clone();
        }

        return NLLFunction::apply(params, &params_, amplitudes_.d_all_amplitudes.data(), &amp_calc_,
            amplitudes_.d_phsp_matrix.data(), amplitudes_.d_phsp_matrix_double.data(), event_layout_.events, event_layout_.events_offsets, event_layout_.amp_offsets,
            data_weights_, phsp_weights_, bkg_weights_, bkg_integral_, amplitudes_.n_amplitudes, amplitudes_.n_polar,
            &nllWorkspace());
    
}

torch::Tensor analysis::computeCouplingHessian(torch::Tensor vector)
{

        // P4：实现已搬到 ctpwa::computeCouplingHessian（include/CouplingHessian.h）
        ctpwa::CouplingHessianCtx ctx;
        ctx.d_all_amplitudes = &amplitudes_.d_all_amplitudes.data();
        ctx.events = &event_layout_.events;
        ctx.amp_offsets = &event_layout_.amp_offsets;
        ctx.data_weights = &data_weights_;
        ctx.bkg_weights = &bkg_weights_;
        ctx.d_phsp_matrix = amplitudes_.d_phsp_matrix.data();
        ctx.params = &params_;
        ctx.n_amplitudes = amplitudes_.n_amplitudes;
        ctx.n_polar = amplitudes_.n_polar;
        ctx.float_amps = amplitudes_.float_amps;
        ctx.primary_dev = primary_dev_;
        ctx.data_total_weight = data_total_weight_;
        ctx.bkg_integral = bkg_integral_;
        ctx.free_params_to_amplitudes =
            [this](const torch::Tensor& v) { return freeParamsToAmplitudes(v); };
        return ctpwa::computeCouplingHessian(ctx, vector);
    
}

void analysis::reCalcAmp(torch::Tensor params)
{

        TORCH_CHECK(ctpwa_is_cuda_like(params), "params 必须位于当前后端的设备上（CPU 构建用 CPU 张量）");
        TORCH_CHECK(params.dtype() == torch::kFloat64, "params must be float64");
        TORCH_CHECK(params.dim() == 1, "params must be 1-dimensional");
        TORCH_CHECK(params.numel() == amp_calc_.nFreeResParams(),
            "params size mismatch: got ", params.numel(),
            ", expected ", amp_calc_.nFreeResParams());

        fit_state_.theta = params.detach().clone();
        amp_calc_.reComputeAmps(amplitudes_.d_all_amplitudes.data(),
            reinterpret_cast<const double*>(params.data_ptr()),
            amplitudes_.n_amplitudes, event_layout_.events_offsets, event_layout_.amp_offsets, amplitudes_.n_polar,
            primary_dev_);
        // θ 变了就要把 phsp 的 Gram 一起更新，否则常驻 B̄ 还是旧 θ 的
        //（此前只有 getHessian 会更新，reCalcAmp 之后矩阵/份额会拿到过期值）。
        if (!amplitudes_.phsp_freed) rebuildPhspGram();
    
}

pybind11::dict analysis::generateMC(int64_t n, torch::Tensor params,
    uint64_t seed, std::string mode, int64_t batch,
    pybind11::object max_weight, pybind11::object max_trials)
{
    ctpwa::AnalysisContext actx = context();
    ctpwa::ToyMCContext tc;
    tc.config = actx.config;
    tc.n_params = getNParams();
    tc.initialized = (actx.fit_state != nullptr) && actx.fit_state->initialized;
    tc.intensity = [this, &params](const torch::Tensor& ev) {
        return getIntensity(ev, params);
    };
    return ctpwa::generateMC(tc, n, params, seed, mode, batch,
                             max_weight, max_trials);
}

void analysis::writeMC(torch::Tensor events, const std::string& filename,
    pybind11::object weights) const
{
    ctpwa::writeMC(config_parser_, events, filename, weights);
}
