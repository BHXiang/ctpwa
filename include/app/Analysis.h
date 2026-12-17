// include/Analysis.h — `analysis` 类的定义（P4 迁移中间态）
//
// 历史：`src/Analysis.cu` 是一个 7624 行的文件，`class analysis` 的所有方法都写成
// 类内内联定义，而且没有头文件——main.cu 只能靠 `#include "Analysis.cu"` 把整个
// god class 文本内联进来，任何方法都无法拆到别的翻译单元去。
//
// P4 的第一步是**让它成为可被单独包含的类型**：本头保留类定义与必要工具，
// `src/Analysis.cu` 只剩一行 include。因为仍是同一个 TU、同一份代码，行为完全不变；
// 换来的是：
//
//   * 新模块可以 `#include <Analysis.h>` 看到 `analysis` 的声明；
//   * 后续每搬走一个方法，就把它从"类内定义"改成"类内声明 + 新 TU 定义"，
//     god class 可以**逐方法**缩小，而不必一次性重写 6000 行。
//
// P1.5 / INV-09：原先住在本头的 host support helper 已迁到 AppSupport.h，
// phsp 流式设备 helper 已迁到 PhspStreaming.h；本头 include 这两个头以保持
// 既有调用者的可见性，ResultBuilder.cu / PhspGramBuild.cu 不再反向 include 本头。
//
// 目标态（P4 完成时）：本文件只剩成员声明与少量 inline，实现分散到 io/ fit/ output/。
#pragma once

// #include <pybind11/pybind11.h>
#include <chrono>
#include <cstdio>
#include "ComplexType.h"
#include "PrecCpx.h"
#include <cublas_v2.h>
#include <fstream>
#include <iostream>
#include <map>
#include <omp.h>
#include <random>
#include <stdexcept>
#include <torch/extension.h>
#include "Backend.h"  // CTPWA_KERNEL / CTPWA_LAUNCH / ctpwa:: 原语
#include <DataReader.h>  // 数据文件读取（P4：从本文件抽出）
#include "DeviceGuard.h"  // ctpwa::ensure_device / DeviceGuard
#include <MatrixStats.h> // ctpwa::couplingCovariance（P4 抽出）
#include <PhspGram.h>   // ctpwa::phspMatrixFromGram（P4 抽出）
#include <MatrixErrors.h> // ctpwa::computeMatrixErrors（P4 抽出）
#include <SLAmpsIO.h>   // ctpwa::slAmpsTensor / saveSLAmpsToFile（P4 抽出）
#include <MixedPrecision.h> // upcastAmpSegToDouble（P4：从本头上移）
#include <TruthIntegrals.h> // ctpwa::computeTruthIntegrals（P4 抽出）
#include <BatchIntegrals.h> // ctpwa::computeFileBatchIntegrals（P4 抽出）
#include <FitFractions.h>   // fitFractions / efficiency / matrixForSample（P4 抽出）
#include <Polarization.h>   // initializePolarization（P4 抽出）
#include <HessianContrib.h> // hessianSegmentContrib（P4 抽出）
#include <CouplingHessian.h> // computeCouplingHessian（P4 抽出）
#include <FullHessian.h>    // getHessian（P4 抽出）
#include <AmplitudeStore.h>  // 阶段4.1：振幅表分组
#include <EventLayout.h>   // 阶段4.1：事件布局分组
#include <FitState.h>       // 阶段4.1：运行期拟合状态
#include <HessianWorkspace.h>   // 阶段3：Hessian 临时缓冲所有权
#include <OutputWorkspace.h>    // 阶段3：写出分块缓冲所有权
#include <AnalysisContext.h>    // 阶段4：新模块共享状态视图

// ---------------------------------------------------------------------------
// 后端无关的设备 helper：CPU 后端下所有张量都在 CPU 上，CUDA 后端保持原语义。
// 目的是让 7000 行的编排代码只有这一处知道"当前是哪个后端"。
// ---------------------------------------------------------------------------
#include <BackendHelpers.h>   // ctpwa_dev / ctpwa_is_cuda_like / makeScopeExit / CUDA_CHECK
#include <DevBuffer.h>        // phsp Gram 矩阵的设备所有权
#include <MultiGpuStorage.h>  // 每卡一份的振幅表及裸指针视图
#include <MemoryLayout.h>     // 事件分布与 A/SL 显存布局

#include <unordered_set>
#include <vector>

#include <AmpGen.cuh>
#include <DeviceManager.cuh>
// #include <ComputeGrad.cuh>
#include <ComputeNLL.cuh>
#include <ComputeResults.cuh>
#include <Config.cuh>
#include <Figure.cuh>
#include <ComputeHessian.cuh>
#include <Info.cuh>
#include <Parameters.cuh>
#include <ComputeBF.cuh>

#include <TFile.h>
#include <TLorentzVector.h>
#include <TMatrixD.h>
#include <TObjString.h>
#include <TTree.h>

#include <utility>


// ---------------------------------------------------------------------------
// P1.5 / INV-09：host support helper 与 phsp 流式设备 helper 已迁出到独立头。
// 这里 include 它们以保持既有调用者（Initialize.cu / Analysis*.cu / NLLFunction.h）
// 的符号可见性；ResultBuilder.cu 与 PhspGramBuild.cu 不再反向 include 本头。
// ---------------------------------------------------------------------------
#include <AppSupport.h>     // jpLabel / readWeightsFromFile / convertToLorentzVectors / mergeMaps / sanitizeROOTName
#include <PhspStreaming.h>  // castPhspBatchToDoubleKernel / scalePhspAmpsDouble / scalePhspSByWeightKernel / axpyZComplex

//////////////////////////////////////////////////////////////
/// NLLFunction 类定义
///////////////////////////////////////////////////////////////
///////////////////////////////////////////////////////////////
#include <NLLFunction.h>


////////////////////////////////////////
////////////////////////////////////////
////////////////////////////////////////
////////////////////////////////////////
// float2 A 段 → 新分配 double 临时（writeResult/hessian 输出等低频消费路径用；
// 调用方负责 cudaFree 返回值。返回 nullptr 表示非 float 模式）
// 只允许 double .so 的混合精度模式，原生 float .so 下 A 已经是 ctComplex，
// 再"上转"会按 16B/元素写进 8B/元素缓冲区（越界）并让下游按 float 错读。

class analysis
{
public:
    analysis(const std::string& config_file = "config.yml", int fit_mode = 0)
        : config_parser_(config_file), decay_info_(config_parser_)
    {
        // fit mode 必须在 initialize()（→ initializeDecayChains）之前定好：
        // params_ 的耦合映射在那里一次性构建，构造后再 setFitMode 改不动参数化。
        ctpwa::ParameterizationSpec spec = ctpwa::ParameterizationSpec::FREEPARAMS;
        if (!ctpwa::parameterizationSpecFromInt(fit_mode, &spec)) {
            throw std::runtime_error(
                "analysis: invalid fit_mode " + std::to_string(fit_mode) +
                " (expected 0=FREEPARAMS, 1=VSPACE)");
        }
        if (!decay_info_.isValid()) {
            std::string msg = "analysis: invalid config/model '" + config_file + "'";
            const auto& errs = decay_info_.errors();
            if (!errs.empty()) {
                msg += ":";
                for (const auto& e : errs) msg += "\n  - " + e;
            }
            throw std::runtime_error(msg);
        }
        fit_state_.fit_mode = fit_mode;
        fit_state_.frozen_fit_mode = fit_mode;
        initialize();
        fit_state_.initialized = true;
    }

    // 正常运行中显式释放本对象持有的设备资源；析构时也会调用。
    // 进程退出 GC 阶段 CUDA 上下文可能已销毁，此时只清空 host 簿记，
    // 让驱动在上下文销毁时统一回收，避免旧实现析构段错误（rc=139）。
    void release();

    // 析构函数，用于释放 CUDA 内存
    ~analysis() { release(); }

    bool isValid() const { return fit_state_.initialized; }

    // 本 analysis 共享的不可变静态模型（DecayInfo 内部 PImpl 可安全共享）。
    const DecayInfo& getDecayInfo() const { return decay_info_; }

    // 供 ResultBuilder / MatrixIntegrator 等新模块使用的统一状态视图。
    ctpwa::AnalysisContext context()
    {
        ctpwa::AnalysisContext c;
        c.config = &config_parser_;
        c.params = &params_;
        c.device_mgr = &device_mgr_;
        c.amp_calc = &amp_calc_;
        c.amplitudes = &amplitudes_;
        c.event_layout = &event_layout_;
        c.fit_state = &fit_state_;
        c.primary_dev = primary_dev_;
        c.legends = &legends_;
        c.resonance_names = &resonance_names_;
        c.data_weights = &data_weights_;
        c.phsp_weights = &phsp_weights_;
        c.bkg_weights = &bkg_weights_;
        c.data_total_weight = &data_total_weight_;
        c.bkg_integral = &bkg_integral_;
        c.particles = &particles_;
        c.Vp4_all = &Vp4_all_;
        return c;
    }

    torch::Tensor getNLL(torch::Tensor params);

    // ---- fit mode ----
    // 注意：参数化（params_ 的耦合映射）在构造期 initializeDecayChains() 里一次性
    // 决定。构造后调用 setFitMode 只能改 getNVector/getParamNames 的语义，改不了
    // 实际拟合——需要 VSPACE 请用 ctpwa.analysis(config, 1)。
    void setFitMode(int mode) {
        if (mode != fit_state_.frozen_fit_mode) {
            std::cerr << "[ctpwa] Warning: setFitMode(" << mode << ") 在构造后调用"
                         "无法改变参数化（构造期为 " << fit_state_.frozen_fit_mode << "，"
                         "params 结构已固定）；如需模式 " << mode
                      << " 请在构造时指定：ctpwa.analysis(config, " << mode << ")。"
                      << std::endl;
        }
        fit_state_.fit_mode = mode;
    }
    int getFitMode() const { return fit_state_.fit_mode; }

    // legends: config 的 legends 规则按展开后的链顺序解析出的图例名 (getLegends() 结果)
    std::vector<std::string> getLegends() const { return legends_; }

    // 参数向量/名字/theta 的唯一来源 = DecayInfo::ParameterPlan（构造期冻结）。
    int getNVector() const {
        return decay_info_.parameterPlan(fit_state_.frozen_fit_mode).nVector();
    }
    int getNFreeTheta() const {
        return decay_info_.parameterPlan(fit_state_.frozen_fit_mode).nTheta();
    }
    std::vector<std::string> getParamNames() const {
        return decay_info_.parameterPlan(fit_state_.frozen_fit_mode).paramNames();
    }
    int getNParams() const { return 2 * getNVector() + getNFreeTheta(); }
    const Parameters& getParams() const { return params_; }

    // 只读诊断：自由 block 的结构（SL 数、每个 SL 的 (L,S)、自由参数名）
    std::vector<AmpCalc::FreeBlockDesc> getFreeBlockInfo() const
    {
        return amp_calc_.describeFreeBlocks(0);
    }

    torch::Tensor getSLVectors() const
    {
        torch::Device dev = ctpwa_dev(0);
        torch::TensorOptions options = torch::TensorOptions().dtype(torch::kInt).device(dev);
        return torch::tensor(amplitudes_.nSLvectors, options);
    }

    // waves: 可选, 只画选中分波子集 |Σ_{i∈S} A_i·v_i|² 的分布（空=全部=现状）。
    // 实现: kernel 用 mask 覆盖每事件总值 + 子集积分, 下游(直方图/TTree/归一化)不变。
    void writeResult(torch::Tensor params, const std::string& filename,
                     const int is_saved_weight = 0,
                     const std::vector<int>& waves = {},
                     torch::Tensor hessian_in = torch::Tensor());

    // =====================================================================
    // writeInterfResult: 保存指定波对的逐事件干涉形状。
    //   输出 TTree saved_weight: totalweight / weight_<i>(全部分波) /
    //   interf_<i>_<j>(只含选中对) / 末态粒子四动量。
    //   容量 = len(pairs) × N_phsp（用户按需选择, 不会因全波数×大MC爆显存）。
    //   pairs: [[i,j], ...] 波对(partial 索引, 与 weight_<i> 分支序一致)。
    // =====================================================================
    // ---------------------------------------------------------------------
    // [可删 · 自 v0.3.22 标记] 或合并进 writeResult(..., pairs=[[i,j],...])
    // 逐事例干涉形状 TTree；而且它把树也命名成 "saved_weight"，与 writeResult
    // 的逐事例树重名，读文件时容易拿错。目前 example/ 与 tests/ 均无调用方。
    // ---------------------------------------------------------------------
    void writeInterfResult(torch::Tensor params, const std::string& filename,
                           const std::vector<std::vector<int>>& pairs);


    // data/bkg 段 Hessian 贡献（多 GPU 循环内逐卡调用）。float-A 模式按窗口上转
    // A 段（峰值 = 窗口×16B，而非整段 16B double 临时——大样本下整段临时可达
    // 数百 MB~GB，直接吃掉"省一半显存"的收益）；double 模式直读常驻表。
    // bkg 段权重取负（与调用点原语义一致）；weights 随窗口偏移传入。
    void hessianSegmentContrib(int gpu, int seg,
                               const ctComplex* d_v, double* d_hess,
                               int n_amp, bool fast)
    {
        // P4：实现已搬到 ctpwa::hessianSegmentContrib（include/HessianContrib.h）
        ctpwa::hessianSegmentContrib(amplitudes_.d_all_amplitudes.data(), event_layout_.events, event_layout_.amp_offsets,
                                     data_weights_, bkg_weights_,
                                     amplitudes_.float_amps, amplitudes_.n_amplitudes, amplitudes_.n_polar,
                                     gpu, seg, d_v, d_hess, n_amp, fast);
    }

    // ---- 内部 Hessian 计算 ----

    // 自由耦合参数 p (complex [n_free]) → 扩展振幅 v (complex [n_amps])
    // 乘法链耦合矩阵（trans 共享 / step 参数）时用 applyCouplingMatrix 映射；
    // 无耦合矩阵时 n_free == n_amps，恒等返回。
    // 注意: 不能用 params_.extendVector —— 它只处理 legacy 约束组，
    // 乘法链（hasCouplingMatrix）下是恒等，会把 p 误当振幅。
    // 布局: applyCouplingMatrix 期望 grouped 排列 [re0..re_{n-1}, im0..im_{n-1}]
    // （与 getNLL forward 的 params_tensor 一致），view_as_real 给的是
    // interleaved [re0,im0,re1,im1,...]，必须先转置。
    torch::Tensor freeParamsToAmplitudes(const torch::Tensor& p_vec) {
        if (!params_.hasCouplingMatrix()) return p_vec;
        const auto& cm = params_.couplingMatrix();
        torch::Device dev = p_vec.device();
        torch::Tensor v_ext = torch::empty({cm.n_amps},
            torch::TensorOptions().dtype(TORCH_COMPLEX).device(dev));
        torch::Tensor p64 = torch::view_as_real(p_vec).t().reshape({-1})
                                .to(torch::kFloat64).contiguous();
        params_.applyCouplingMatrix(p64.data_ptr<double>(),
            reinterpret_cast<ctComplex*>(v_ext.data_ptr()));
        return v_ext;
    }

    // 耦合参数 Hessian [2n × 2n]（被 getFitFractions 作为 hessian_in 缺省回退）
    // 输入: 自由耦合 p（complex [n_free]）；内部先映射为振幅 v 再对 v 求 Hessian。
    torch::Tensor computeCouplingHessian(torch::Tensor vector);

    // ========== 统一 params 接口 ==========

    // 完整 Hessian: 返回 (2n+P) × (2n+P)，params = [real(v), imag(v), θ] float64
    torch::Tensor getHessian(torch::Tensor params);

    // Helper: compute partial + scattering (+square) integrals from given amplitudes.
    // Accumulates into out_partial/out_scattering/out_square (caller must zero-init;
    // out_square may be nullptr when Σ|A_i|⁴ 不需要, e.g. 拟合分数).
    // d_weights_per_gpu: 可选逐 GPU 逐事件权重（空 vector 或元素 nullptr = 无权重）。
    //   加权语义见 ComputeBF.cuh: partial/scattering/total 累加 w·x, square 累加 (w·x)²。
    void computeTruthIntegrals(
        const torch::Tensor& extended_vector,
        const std::vector<ctComplex*>& d_amps,
        const std::vector<int>& ev_per_gpu,
        double* out_partial,
        double* out_scattering,
        double* out_square,
        int npartials,
        const std::vector<ctComplex*>& ws_complex,
        const std::vector<ctComplex*>& ws_matrix,
        const std::vector<ctComplex*>& ws_upcast,
        const std::vector<double*>& d_weights_per_gpu) const
    {
        // P4：实现已搬到 ctpwa::computeTruthIntegrals（include/TruthIntegrals.h）
        ctpwa::computeTruthIntegrals(extended_vector, d_amps, ev_per_gpu,
                                     out_partial, out_scattering, out_square, npartials,
                                     ws_complex, ws_matrix, ws_upcast, d_weights_per_gpu,
                                     amplitudes_.nSLvectors, amplitudes_.float_amps, amplitudes_.n_polar, amplitudes_.n_amplitudes, primary_dev_);
    }

    // =====================================================================
    // 通用: 在指定数据文件（phsp_truth/phsp 等）上分批积分
    //   out_partial [npartials]          Σ w·|A_i|²（中心）
    //   out_scattering [npartials²]      Σ w·2Re(A_i A_j*)（中心）
    //   out_square [npartials]           Σ (w·|A_i|²)²（中心, 可传 nullptr）
    //   out_p/m_partial/scattering        ±ε 扰动后的积分（可为 nullptr 跳过扰动）
    //
    // 权重（可选）: config 的 <file_key>_weights（如 phsp_truth_weights），写法同
    // data_weights/phsp_weights（常数 / dat 每行一个 / ROOT 分支）。权重语义与
    // 拟合 NLL 的归一化一致：I = Σ w·f 且 N = Σ w（w≡1 时逐位退化为事件数），
    // 所以"带少量模型产生的 truth 样本 + w∝1/|M_gen|²"可以直接当平坦 PHSP MC 用。
    // 返回该文件的 Σw（无权重时 = 事件数），供 getEfficiency 归一化。
    // =====================================================================
    double computeFileBatchIntegrals(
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
        int npartials);

    // =====================================================================
    // 从统一 Hessian 取"耦合自由方向"的协方差（误差传播用）。
    //
    //   H 维度 = 2n（仅耦合）或 2n+ntheta（联合 Hessian, 与 getHessian 同源）。
    //   联合时 **必须** 用边际协方差 inv(H_joint) 的耦合块，
    //   而不是 inv(H_coupling)（那是"θ 固定"的条件协方差，会系统性偏小）。
    //   参考方向 Re v0 / Im v0（下标 0, n）按约定固定，不进入自由块。
    //
    // 返回 [nf, nf] CPU 张量；nf = 耦合自由方向数。
    //   nf == 0        → 空张量, ok = true（没有参数误差可言）
    //   非正定/非有限 → 空张量, ok = false（调用方应跳过误差矩阵并说明原因）
    // =====================================================================
    // P4：数学部分已抽到 ctpwa::couplingCovariance（include/MatrixStats.h）
    torch::Tensor couplingCovariance(const torch::Tensor& H, int n,
                                     int& nf_out, bool& ok) const
    {
        return ctpwa::couplingCovariance(H, n, nf_out, ok);
    }

    // =====================================================================
    // 拟合分数: FF_i = truth_partial[i] / Σ_j truth_partial[j]
    //           = ∫|A_i|² / Σ_j ∫|A_j|²（无干涉项的分母, Σ_i FF_i = 1）。
    // 只用 phsp_truth（无效率 MC）→ 不依赖效率 MC 与数据归一化, 跨实验可比。
    // 配了 phsp_truth_weights 时积分为 Σ w·|A_i|²（权重在分子/分母中同源相消，
    // 等价于把带模型产生的 truth 样本重加权成平坦 PHSP MC）。
    // 注意: tfpwa 标准 fit fraction 分母用 ∫|ΣA|²（含干涉, Σ_i f_i ≠ 1），
    // 强干涉时两者略有差别, 报告时建议注明定义。
    // hessian_in: 可选统一 Hessian。分波误差与拟合 getHessian 同源。
    // 返回 [npartials, 2]: [center, error]
    // =====================================================================
    // ---------------------------------------------------------------------
    // [可删 · 自 v0.3.22 标记]
    // 中心值 = diag(interference_gen)/Σdiag，已经由 writeResult 写进
    //   weight_result.root（实测两条路径一致到 2e-15），脚本里一行就能算；
    // 误差是按"非相干分母"传播的，和 ROOT 里"相干分母"口径的
    //   interference_gen_err 不是同一个量（实测 0.0476 vs 0.2797），无法由 ROOT 复现；
    // 而非相干口径本身不是文献定义（Laura++/LHCb 用相干分母），去留待定。
    // 删除后：需要份额的人用 getFitFractionMatrix 或直接读 ROOT 表；
    //   或者给矩阵 API 加 denominator="coherent"|"incoherent" 开关。
    // 前置条件：example/fit.py 的 compute_fit_fractions 改掉再删。
    // ---------------------------------------------------------------------
    // 份额/效率/按样本取矩阵的共同输入（P4 抽出的三个模块函数共用）
    ctpwa::FitFractionCtx fitFractionCtx()
    {
        ctpwa::FitFractionCtx ctx;
        ctx.data_files = &config_parser_.getDataFiles();
        ctx.n_slvectors = &amplitudes_.nSLvectors;
        ctx.primary_dev = primary_dev_;
        ctx.free_params_to_amplitudes =
            [this](const torch::Tensor& cpl) { return freeParamsToAmplitudes(cpl); };
        ctx.batch_integrals = [this](const std::string& key, const torch::Tensor& ev,
                                     const std::vector<torch::Tensor>& ep,
                                     const std::vector<torch::Tensor>& em,
                                     double* a, double* b, double* c,
                                     double* d, double* e, double* f, double* g, int np) {
            return computeFileBatchIntegrals(key, ev, ep, em, a, b, c, d, e, f, g, np);
        };
        ctx.phsp_matrix_from_gram =
            [this](const torch::Tensor& v) { return phspMatrixFromGram(v); };
        ctx.coupling_hessian =
            [this](const torch::Tensor& v) { return computeCouplingHessian(v); };
        return ctx;
    }

    torch::Tensor getFitFractions(torch::Tensor vector)
    {
        return getFitFractions(vector, torch::Tensor());
    }
    torch::Tensor getFitFractions(torch::Tensor vector,
        torch::Tensor hessian_in)
    {
        // P4：实现已搬到 ctpwa::fitFractions（include/FitFractions.h）
        return ctpwa::fitFractions(fitFractionCtx(), vector, hessian_in);
    }

    // =====================================================================
    // 分波积分矩阵（原始值，未归一化；行/列顺序与 getFitFractions 一致）
    //   M[i][i] = Σ w|A_i|²            （= getFitFractions 的分子）
    //   M[i][j] = Σ w·2Re(A_i A_j*)    （i≠j, 对称）
    //
    // sample 选择在哪个人群上积分:
    //   "truth"（默认, = phsp_truth, 无效率 MC）: 文献里的拟合分数/干涉项分母
    //   "phsp"（带效率 MC）: 效率加权版本，与 writeResult 的 interference 矩阵同源
    //   两者都吃各自的权重（phsp_truth_weights / phsp_weights）。
    //
    // 两种拟合分数口径都从这里出:
    //   ctpwa（非相干分母）: FF_i = M[i][i] / Σ_j M[j][j]        （本库 getFitFractions）
    //   tf-pwa / 文献（相干分母, Laura++ Eq.22-23 / LHCb Eq.4）:
    //       W = Σ_i M[i][i] + Σ_{i<j} M[i][j]      （= ∫w|ΣA|²）
    //       FF_i = M[i][i] / W,  FF_ij = M[i][j] / W,  Σ_i FF_i + Σ_{i<j} FF_ij = 1
    //   两个样本的 W 之比 = 模型加权的平均效率 ε̄（BF 换算要用，见
    //   doc/branching_fraction_recipe.md）。
    // 缺对应数据键 → 返回空 [0,0]。不传 Hessian：这里只要积分，不要误差。
    // =====================================================================
    // 重建侧矩阵：常驻 B̄ = Σ_e (w_e/W_total) A_e A_e^H 与 v 的二次型。
    // B̄ 在构造期、reCalcAmp(θ)、getHessian 里都会刷新，所以这里不读文件、不跑逐事例 kernel，
    // 只做 n×n 收缩；返回 Σ w A A^H 口径（乘回 W_total）。
    torch::Tensor phspMatrixFromGram(const torch::Tensor& vector, double* W_out = nullptr,
                                     double* Wtotal_out = nullptr)
    {
        // P4：计算在 ctpwa::phspMatrixFromGram（include/PhspGram.h），这里只把状态显式化。
        ctpwa::PhspGramInputs in;
        in.events = &event_layout_.events;
        in.phsp_weights = &phsp_weights_;
        in.nSLvectors = &amplitudes_.nSLvectors;
        in.d_matrix = amplitudes_.d_phsp_matrix.data();
        in.d_matrix_double = amplitudes_.d_phsp_matrix_double.data();
        in.n_amplitudes = amplitudes_.n_amplitudes;
        in.primary_dev = primary_dev_;
        return ctpwa::phspMatrixFromGram(in, vector, W_out, Wtotal_out);
    }

    // 内部用：给定耦合向量算某样本的原始积分矩阵（rec 走常驻 B̄，truth 走一趟扫描）。
    torch::Tensor matrixForSample(torch::Tensor vector, std::string sample)
    {
        // P4：实现已搬到 ctpwa::matrixForSample（include/FitFractions.h）
        return ctpwa::matrixForSample(fitFractionCtx(), vector, std::move(sample));
    }

    // =====================================================================
    // 两张干涉矩阵的**参数误差**（只含拟合参数，不含 MC 统计——后者是系统项）
    //
    // 线性化传播：σ(F_ij) = sqrt( J_ij^T · Cov · J_ij )，
    //   F_ij = M_ij / W（与 writeResult 写出的归一化表同口径），
    //   J 的列 = 自由方向：耦合（去掉参考方向 Re v_0, Im v_0）+ θ（质量/宽度）。
    //   Cov = H[free, free]^{-1}，H 为统一 Hessian（与 getHessian 同源；不传则内部算）。
    //   耦合方向用 ±ε 差分（ε = 5e-6·max(|p|,1)），θ 用 ±ε（ε = 1e-4·max(|θ|,1e-3)）。
    //
    // 成本 = 2·n_free 趟积分（每趟 phsp + phsp_truth 各一次全样本扫描）。θ 全固定时
    // 只有 2n-2 趟；比 getFitFractions 的扰动多，因为这里要整张矩阵。
    //
    // 返回 {err_rec, err_gen}: 两个 [npartials, npartials] float64（未归一化误差为 0 的
    // 情况返回空张量）。缺 phsp_truth 时 err_gen 返回空。
    // =====================================================================
    // 内部用：两张矩阵的参数误差（耦合方向解析；θ 见下方 TODO）。
    std::vector<torch::Tensor> computeMatrixErrors(
        torch::Tensor params, torch::Tensor hessian_in);

    // =====================================================================
    // 效率: ε_i = (Σ_{phsp} w|A_i|² / Σ_{phsp} w)
    //          / (Σ_{phsp_truth} w|A_i|² / Σ_{phsp_truth} w)
    //   phsp（如 cut 后 MC）= 带效率样本; phsp_truth = 无效率 MC truth。
    //   ⇒ 分波加权的探测/选择效率: ∫|A_i|²ε(x)dΦ / ∫|A_i|²dΦ。
    //   ε 是拟合依赖的（振幅形状含共振参数）, 用拟合后 v 计算。
    //   权重来自 config 的 phsp_weights / phsp_truth_weights（缺省 w≡1）。
    // 误差 = 参数误差（Jacobian @ H⁻¹ @ Jᵀ, 与 getFitFractions 同机制）⊕
    //        MC 统计误差（tf-pwa add_int_error 同款: σ²/ε² = S_eff/I²_eff + S_tr/I²_tr,
    //        S = Σ(w|A_i|²)², I = Σ w|A_i|²；w≡1 时退回 Σ|A_i|⁴ / Σ|A_i|²）。
    // 返回 [npartials, 2]: [center, error]
    // =====================================================================
    // ---------------------------------------------------------------------
    // [暂留 · 到 v0.4 再评估]
    // 中心值可由 ROOT 直接算：ε_i = (P_ii/N_rec)/(T_ii/N_gen)；
    // 但**MC 统计误差只在这里**（σ²/ε² = S_eff/I² + S_tr/I² 那一项）。
    // 一旦把 MC 误差也写进 weight_result.root（integrals 树或单独一列），
    // 本函数即可与 getFitFractions 一起删。
    // ---------------------------------------------------------------------
    torch::Tensor getEfficiency(torch::Tensor vector)
    {
        return getEfficiency(vector, torch::Tensor());
    }
    torch::Tensor getEfficiency(torch::Tensor vector,
        torch::Tensor hessian_in)
    {
        // P4：实现已搬到 ctpwa::efficiency（include/FitFractions.h）
        return ctpwa::efficiency(fitFractionCtx(), vector, hessian_in);
    }

    ////////////////////////
    // 驻留振幅段（gpu0）→ double 复杂张量克隆。float 模式（A 存 float2, 8B/元素）
    // 时按 元素偏移 上转 double 再克隆——保持 double .so 的 complex128 契约,
    // 同时不改动双精度路径的任何字节。峰值瞬态 = 该段 float + double, 用完即释放。
    torch::Tensor ampSegmentToTensor(ctComplex* base, int64_t offset_el,
        int64_t nEl, int gpu = 0) const
    {
        // P4：实现已搬到 ctpwa::ampSegmentToTensor（include/SLAmpsIO.h）
        return ctpwa::ampSegmentToTensor(base, offset_el, nEl, gpu, amplitudes_.float_amps);
    }

    // ---------------------------------------------------------------------
    // [可删 · 零消费的调试接口] 三个张量 getter 只差 offset，可合并成
    //   getAmpTensor(sample="data"|"phsp"|"bkg")；目前 example/tests 均不用。
    // ---------------------------------------------------------------------
    torch::Tensor getDataTensor() const
    {
        return ampSegmentToTensor(amplitudes_.d_all_amplitudes[0], event_layout_.amp_offsets[0][1],
            (int64_t)event_layout_.events[0][1] * amplitudes_.n_polar * amplitudes_.n_amplitudes);
    }

    // 调试/验证：整段振幅 [nEv][nPol][nAmp] 拷回 CPU（不依赖 ampSegmentToTensor）
    torch::Tensor getAllAmpsTensor() const
    {
        const auto& ev = event_layout_.events[0];
        int64_t tot = 0;
        for (size_t s = 0; s < ev.size(); ++s) tot += ev[s];
        const int64_t n = tot * amplitudes_.n_polar * amplitudes_.n_amplitudes;
        auto opts = torch::TensorOptions().dtype(TORCH_COMPLEX).device(torch::kCPU);
        torch::Tensor out = torch::empty({ tot, amplitudes_.n_polar, amplitudes_.n_amplitudes }, opts);
        cudaMemcpy(out.data_ptr(), amplitudes_.d_all_amplitudes[0],
                   (size_t)n * sizeof(ctComplex), cudaMemcpyDeviceToHost);
        return out;
    }

    // 调试/验证：把自由耦合展开成 n_amps 列（coupling matrix），返回 CPU 张量
    torch::Tensor getFullVector(torch::Tensor params)
    {
        const int n_cpl = 2 * getNVector();
        auto p_slice = params.slice(0, 0, n_cpl).to(torch::kFloat64).contiguous();
        auto p_cpl = torch::view_as_complex(p_slice.view({ -1, 2 }));
        return freeParamsToAmplitudes(p_cpl).cpu();
    }

    // 调试/验证：某个 cas 的全部四动量 [nEv][nPart][4]（E,Px,Py,Pz）
    torch::Tensor getMomentaTensor(int cas_idx) const
    {
        auto& cas_list = const_cast<AmpCalc&>(amp_calc_).casList();
        TORCH_CHECK(cas_idx >= 0 && cas_idx < (int)cas_list.size(), "cas_idx 越界");
        DeviceMomenta* dm_dev = cas_list[cas_idx]->getMomenta()[0];
        TORCH_CHECK(dm_dev != nullptr, "momenta 不可用");
        DeviceMomenta dm;
        cudaMemcpy(&dm, dm_dev, sizeof(DeviceMomenta), cudaMemcpyDeviceToHost);
        TORCH_CHECK(dm.momenta != nullptr, "momenta 数据为空");
        const int64_t nEv = dm.n_events, np = dm.n_particles_per_event;
        auto opts = torch::TensorOptions().dtype(torch::kFloat64).device(torch::kCPU);
        torch::Tensor out = torch::empty({ nEv, np, 4 }, opts);
        cudaMemcpy(out.data_ptr(), dm.momenta,
                   (size_t)nEv * np * sizeof(LorentzVector), cudaMemcpyDeviceToHost);
        return out;
    }

    // 调试/验证：各类样本权重（设备 → CPU）
    torch::Tensor getWeightsTensor(const std::string& which) const
    {
        const std::vector<double*>* vp = nullptr;
        int64_t n = 0;
        if (which == "phsp") { vp = &phsp_weights_; n = event_layout_.events[0][0]; }
        else if (which == "data") { vp = &data_weights_; n = event_layout_.events[0][1]; }
        else if (which == "bkg") { vp = &bkg_weights_; n = event_layout_.events[0][2]; }
        else TORCH_CHECK(false, "which must be data/phsp/bkg");
        auto opts = torch::TensorOptions().dtype(torch::kFloat64).device(torch::kCPU);
        if (n <= 0 || vp == nullptr || vp->empty() || (*vp)[0] == nullptr)
            return torch::empty({0}, opts);
        torch::Tensor out = torch::empty({n}, opts);
        cudaMemcpy(out.data_ptr(), (*vp)[0], (size_t)n * sizeof(double), cudaMemcpyDeviceToHost);
        return out;
    }

    int getNDevices() const { return static_cast<int>(amplitudes_.d_all_amplitudes.size()); }

    torch::Tensor getPhspTensor() const { return getPhspTensor(0); }

    // 调试用：读取指定 GPU 的 phsp 振幅。默认无参版本仍只返回 GPU0，
    // 多卡独立重建必须由调用方遍历 [0,getNDevices()) 后拼接。
    torch::Tensor getPhspTensor(int gpu) const
    {
        TORCH_CHECK(!amplitudes_.phsp_freed,
            "Constraints.free_phsp_amplitudes=true 模式下 phsp 振幅不驻留（流式），"
            "getPhspTensor 不可用；请关闭该开关，或用 analysis.getNLL（C++ 路径）拟合");
        TORCH_CHECK(gpu >= 0 && gpu < static_cast<int>(amplitudes_.d_all_amplitudes.size()),
            "getPhspTensor: gpu=", gpu, " 超出设备数 ", amplitudes_.d_all_amplitudes.size());
        return ampSegmentToTensor(amplitudes_.d_all_amplitudes[gpu], 0,
            (int64_t)event_layout_.events[gpu][0] * amplitudes_.n_polar * amplitudes_.n_amplitudes, gpu);
    }

    // ---------------------------------------------------------------------
    // [可删 · 零消费] 见 getDataTensor 的说明。
    // ---------------------------------------------------------------------
    torch::Tensor getBkgTensor() const
    {
        if (event_layout_.events[0].size() <= 2 || event_layout_.events[0][2] == 0)
            return torch::empty({ 0 }, torch::TensorOptions().dtype(TORCH_COMPLEX).device(ctpwa_dev(0)));
        return ampSegmentToTensor(amplitudes_.d_all_amplitudes[0], event_layout_.amp_offsets[0][2],
            (int64_t)event_layout_.events[0][2] * amplitudes_.n_polar * amplitudes_.n_amplitudes);
    }

    // ---------------------------------------------------------------------
    // [可删 · 零消费] 返回 float32，与全库 float64 口径也不一致。
    // ---------------------------------------------------------------------
    torch::Tensor getBkgWeightsTensor() const
    {
        // if (bkg_weights_ != nullptr && bkg_length > 0)
        if (event_layout_.events[0].size() > 2 && event_layout_.events[0][2] > 0 && !bkg_weights_.empty() && bkg_weights_[0] != nullptr)
        {
            torch::Tensor output = torch::from_blob(bkg_weights_[0], { event_layout_.events[0][2] },
                torch::TensorOptions().dtype(torch::kFloat).device(ctpwa_dev(0))).clone();
            return output;
        }
        else
        {
            return torch::empty({ 0 }, torch::TensorOptions().dtype(torch::kFloat).device(ctpwa_dev(0)));
        }
    }
    // ---------------------------------------------------------------------
    // [可删 · 零消费的调试接口] 与 getSLAmpsTensor 合并或直接删。
    // ---------------------------------------------------------------------
    void saveSLAmps(const std::string& filename) const
    {
        // P4：实现已搬到 ctpwa::saveSLAmpsToFile（include/SLAmpsIO.h）
        ctpwa::saveSLAmpsToFile(amp_calc_, filename, amplitudes_.phsp_freed);
    }

    // 返回所有链拼接的 SLAmps tensor，shape [totalSL, nEv, nPol]
    // ---------------------------------------------------------------------
    // [可删 · 零消费的调试接口] 见 saveSLAmps。
    // ---------------------------------------------------------------------
    torch::Tensor getSLAmpsTensor() const
    {
        // P4：实现已搬到 ctpwa::slAmpsTensor（include/SLAmpsIO.h）
        return ctpwa::slAmpsTensor(amp_calc_, amplitudes_.phsp_freed);
    }
    /////////////////////////////

    std::vector<std::vector<int>> getConstraintsIndex() const
    {
        return params_.constraintsIndex();
    }

    std::vector<std::vector<std::pair<double, double>>> getConstraintsValues() const
    {
        std::vector<std::vector<std::pair<double, double>>> output;
        for (const auto& vec : params_.constraintsValues())
        {
            std::vector<std::pair<double, double>> temp;
            for (const auto& val : vec)
            {
                temp.emplace_back(std::make_pair(real(val), imag(val)));
            }
            output.push_back(temp);
        }
        return output;
    }

    int getNPolarizations() const { return amplitudes_.n_polar; }

    // 当前 θ 的 host 副本（空 = 无自由参数或尚未设置 → 用配置初值）
    std::vector<double> currentThetaHost() const
    {
        std::vector<double> h;
        const int nfree = amp_calc_.nFreeResParams();
        if (nfree <= 0 || !fit_state_.theta.defined() || fit_state_.theta.numel() != nfree)
            return h;
        auto cpu = fit_state_.theta.to(torch::kCPU).contiguous();
        h.assign(cpu.data_ptr<double>(), cpu.data_ptr<double>() + nfree);
        return h;
    }

    // phsp Gram 的 double 上转/缩放块不能超过 512 MiB，且至多占当前空闲显存的
    // 1/8。大 nPolar×nAmp 模型若仍按固定 150k 事件分批，单块可达数 GB。
    int phspGramBatchEvents() const
    {
        const size_t per_event = (size_t)amplitudes_.n_polar * amplitudes_.n_amplitudes * sizeof(ctComplex);
        size_t free_b = 0, total_b = 0;
        cudaError_t err = cudaMemGetInfo(&free_b, &total_b);
        TORCH_CHECK(err == cudaSuccess,
            "phspGramBatchEvents: cudaMemGetInfo 失败: ", cudaGetErrorString(err));
        const size_t cap = 512ULL * 1024ULL * 1024ULL;
        const size_t budget = std::min(cap, free_b / 8);
        size_t n = per_event > 0 ? budget / per_event : 150000;
        n = std::min<size_t>(150000, std::max<size_t>(1, n));
        return static_cast<int>(n);
    }

    // 从常驻振幅重算 phsp 的 Gram B̄ = Σ_e (w_e/W_total) A_e A_e^H。
    // 与 getHessian 里原来那段一致（分块 scalePhspAmpsKernel + CGEMM + 跨卡 axpy）；
    // 抽出来是为了让 reCalcAmp(θ) 之后 B̄ 也新鲜（此前只在 getHessian 里更新）。
    void rebuildPhspGram()
    {
        // P4：实现已搬到 ctpwa::rebuildPhspGram（include/PhspGram.h）
        ctpwa::rebuildPhspGram(amplitudes_.d_all_amplitudes.data(), event_layout_.events, phsp_weights_,
                               amplitudes_.float_amps, amplitudes_.n_amplitudes, amplitudes_.n_polar, primary_dev_,
                               amplitudes_.d_phsp_matrix.data(),
                               [this]() { return phspGramBatchEvents(); });
    }

    void reCalcAmp(torch::Tensor params);

    // ---- DIYMC: 任意四动量的逐事件强度 Σ_pol |Σ_i A_i v_i|² ----
    //
    // momenta: CPU float64 [N, n_final, 4] (E, px, py, pz)，末态顺序 = Data.order。
    // params:  当前后端设备上的统一参数 [Re(v), Im(v), θ]（与 getNLL 同布局）。
    //
    // 内部用局部 AmpCalc（不污染拟合用的 amp_calc_）：临时替换
    // event_layout_.events_offsets/event_layout_.amp_offsets → calculateAmplitudes → reComputeAmps(θ)
    // → computeTotalIntensity → 释放 + 恢复。返回 CPU float64 [N]。
    // 归一化任意（只保证相对值），供舍选/诊断使用。
    torch::Tensor getIntensity(torch::Tensor momenta, torch::Tensor params);

    // ---- DIYMC: 用当前模型参数产生振幅加权 MC ----
    //
    // mode="unweighted" / "weighted"；batch/max_weight/max_trials 语义见
    // include/io/ToyMC.h。实现已下沉到 ctpwa::generateMC（io/ToyMC），
    // analysis 只保留兼容入口；本方法仍使用 analysis 的 getIntensity。
    // 返回 {"events": [N,n_final,4], "weights": [N] 或空, "stats": {...}}。
    pybind11::dict generateMC(int64_t n, torch::Tensor params,
        uint64_t seed = 0, std::string mode = "unweighted",
        int64_t batch = 100000, pybind11::object max_weight = pybind11::none(),
        pybind11::object max_trials = pybind11::none());

    // 把 generateMC 的结果写成 DAT/ROOT（末态顺序 = Data.order；ROOT 分支 =
    // 粒子名，与 readMomentaFromDat 的约定一致）。weights 为空 = unweighted。
    void writeMC(torch::Tensor events, const std::string& filename,
        pybind11::object weights = pybind11::none()) const;

    torch::Tensor getFreeResParams() const
    {
        const auto& plan =
            decay_info_.parameterPlan(fit_state_.frozen_fit_mode);
        int n = plan.nTheta();
        auto options = torch::TensorOptions().dtype(torch::kFloat64).device(torch::kCPU);
        torch::Tensor result = torch::empty({ 3, n }, options);
        auto acc = result.accessor<double, 2>();
        for (int i = 0; i < n; ++i) {
            const auto& slot = plan.theta.slots[(size_t)i];
            acc[0][i] = slot.init_value;
            acc[1][i] = slot.lower;
            acc[2][i] = slot.upper;
        }
        return result;
    }

    std::vector<std::string> getAmplitudeNames() const
    {
        return amplitude_names_;
    }

private:
    int n_gls_;
    // 当前自由共振态参数（设备张量，最后调用者给的值）。真值积分
    // （getFitFractions/getEfficiency/矩阵/ writeResult 原始矩阵）从这里取 θ —— 那条
    // 路径重建振幅用的是配置粒子对象，不读驻留振幅，必须显式带上 θ。

    // 阶段 4.1：事件划分与每卡偏移分组
    ctpwa::EventLayout event_layout_;

    // 阶段 4.1：常驻振幅表与维度分组
    ctpwa::AmplitudeStore amplitudes_;

    // 阶段 4.1：运行期拟合状态分组
    ctpwa::FitState fit_state_;

    // 振幅数据，设备端
    // 双精度 phsp 矩阵（Constraints.free_phsp_amplitudes 流式模式用，主 GPU）：
    // phsp_sum = Re(v^H M_double v)，替代对原始 phsp 振幅的逐 forward 扫描
                                             // Double=全 double（hybrid/auto 记 Double + amplitudes_.float_amps）
    std::vector<double*> data_weights_;
    std::vector<double*> phsp_weights_;
    std::vector<double*> bkg_weights_;
    double bkg_integral_ = 0.0;
    double data_total_weight_ = 0.0;   // Σ data 权重（无权重时 = data 事件数）

    // 设备管理（GPU 枚举、内存预检；预留 CPU/双精度扩展）
    DeviceManager device_mgr_;
    ctpwa::MemoryLayout memory_layout_;

    // （事件数量/振幅偏移已搬进 event_layout_，见上方声明）

    // 四动量数据，主机端
    std::vector<std::map<std::string, std::vector<LorentzVector>>> Vp4_all_;

    // amplitude 信息
    std::vector<std::string> amplitude_names_;
    std::vector<std::string> resonance_names_;
    std::vector<std::string> legends_;

    // 参数管理器（统一管理 vector / theta / 约束 / 耦合矩阵）
    Parameters params_;

    // config 初始化
    ConfigParser config_parser_;
    // 唯一静态模型（物理链只展开一次；与其它消费者共享同一不可变 Plan）。
    DecayInfo decay_info_;
    std::vector<Particle> particles_;
    std::unordered_map<std::string, Resonance> resonances_;
    std::vector<ChainInfo> chains_info_;
    AmpCalc amp_calc_;
    // Hessian 的临时设备缓冲：按 analysis 持有 → 跨调用复用 + 多对象互不影响。
    // 惰性构造（构造 analysis 时可能还没探到设备）；release() 里 reset。
    std::unique_ptr<ctpwa::HessianWorkspace> hess_ws_;
    ctpwa::HessianWorkspace& hessWorkspace(int dev)
    {
        if (!hess_ws_) hess_ws_ = std::make_unique<ctpwa::HessianWorkspace>(dev);
        return *hess_ws_;
    }

    // NLL 的跨 forward/backward 持久缓存：**按 analysis 持有**。
    // 原来是 NLLFunction 里的函数内静态单例 —— 两个 analysis 会共享同一批设备
    // 缓冲（尺寸/设备互相对不上），正是方案 §4.4 禁止的"进程级静态缓冲"。
    std::unique_ptr<ctpwa::NLLPersistentWorkspace> nll_ws_;
    ctpwa::NLLPersistentWorkspace& nllWorkspace()
    {
        if (!nll_ws_) nll_ws_ = std::make_unique<ctpwa::NLLPersistentWorkspace>();
        return *nll_ws_;
    }

    // 写出路径的分块缓冲：**每张卡一份**（writeResult 在多卡上逐卡写），
    // 按 analysis 持有 → 跨调用复用 + 多对象互不影响。
    std::vector<std::unique_ptr<ctpwa::OutputWorkspace>> out_ws_;
    ctpwa::OutputWorkspace& outputWorkspace(int dev)
    {
        if ((int)out_ws_.size() <= dev) out_ws_.resize((size_t)dev + 1);
        if (!out_ws_[dev]) out_ws_[dev] = std::make_unique<ctpwa::OutputWorkspace>(dev);
        return *out_ws_[dev];
    }

    int primary_dev_ = 0;  // 主 GPU：构造时 torch 当前设备；amplitudes_.d_phsp_matrix 等跨 GPU 缓冲所在

    // fit mode: 0 = FREEPARAMS (chain×step, default), 1 = VSPACE (direct amplitudes)
    // 构造期冻结的 fit mode（参数化实际生效的模式）；构造后 setFitMode 只改语义

    void initialize(std::string config_file = "config.yml");

    void initializeMultiGPUs(std::vector<int> init_events);

    void initializeParticles()
    {
        const auto& config_particles = config_parser_.getParticles();
        for (const auto& particle_config : config_particles)
        {
            particles_.push_back(particle_config);
        }
    }

    void initializePolarization()
    {
        // P4：组合数学在 ctpwa::initializePolarization（include/Polarization.h）
        ctpwa::PolarizationInit pol = ctpwa::initializePolarization(particles_);
        amplitudes_.n_polar_total = pol.n_polar_total;
        amplitudes_.n_polar = pol.n_polar;
        amplitudes_.polarization_map = std::move(pol.map);
        std::cout << "polarization: " << amplitudes_.n_polar << std::endl;
    }

    void initializeDecayChains();

    // 是否能在主振幅构造时按 JP 组提前释放固定 SL 表。
    // trans/var_equal 的自由参数归属要等所有 block 注册后才能确定，必须保留到
    // 原来的统一释放阶段；CTPWA_KEEP_SLAMP=1 时同样禁用提前释放。
    bool earlyStaticSLReleaseEnabled() const
    {
        if (std::getenv("CTPWA_KEEP_SLAMP") != nullptr) return false;
        for (const auto& c : config_parser_.getConstraints())
            if (c.type == "trans" || c.type == "var_equal") return false;
        return true;
    }

    // theta_override: 自由共振态参数（按 amp_calc slots 顺序；nullptr = 用配置初始值）。
    // 必须在这里生效：本函数用新构造的 AmpCasDecay 从**配置粒子对象**重建振幅，
    // 那批对象里的 m0/Γ0 是配置初值；reComputeAmps 只改驻留振幅，管不到这里。
    // 映射靠 AmpCalc::slots_ 的 (block_idx, res_idx, param_idx) —— block_idx 与
    // 本函数里 addBlock 的调用顺序一致（每 chain×组合×共振组合一个 block）。
    ctpwa::MultiGpuStorage<ctComplex> calculateAmplitudes(
        const std::vector<std::map<std::string, std::vector<LorentzVector>>>& Vp4,
        AmpCalc* amp_calc = nullptr, int n_gpus_used = -1,
        const double* theta_override = nullptr) const
    {
        int block_cursor = 0;   // 与 AmpCalc::blocks_ 顺序一致的 block 计数器（θ 覆盖用）
        // n_gpus_used < 0 = 现有行为（全部 GPU）；getIntensity 在 N < event_layout_.n_gpus 时
        // 只启用前 N 个 GPU，避免空分片让 computeSLAmps 解引用空 map。
        const int n_gpu_eff = (n_gpus_used > 0)
            ? std::min(n_gpus_used, event_layout_.n_gpus) : event_layout_.n_gpus;

        // 多GPU支持：每卡一份带所有权的振幅缓冲，裸指针视图只供 kernel 使用
        ctpwa::MultiGpuStorage<ctComplex> d_all_amplitudes_vec;
        d_all_amplitudes_vec.resize(n_gpu_eff);

        // 计算每个GPU的总事件数
        // std::vector<int> nEvents_per_gpu(event_layout_.n_gpus, 0);
        // for (int gpu = 0; gpu < event_layout_.n_gpus; ++gpu) {
        //     for (size_t file_type = 0; file_type < event_layout_.events[gpu].size(); ++file_type) {
        //         nEvents_per_gpu[gpu] += event_layout_.events[gpu][file_type];
        //     }
        // }

        // 为每个GPU分配设备内存（amplitudes_.float_amps: A 存 float2 → 字节减半；元素偏移
        // amp_offsets 语义不变，消费端按 float2* reinterpret 读取）
        size_t amp_elem_bytes = amplitudes_.float_amps ? sizeof(float2) : sizeof(ctComplex);
        for (int gpu = 0; gpu < n_gpu_eff; ++gpu) {
            if (event_layout_.amp_offsets[gpu].back() > 0) {
                d_all_amplitudes_vec.at(gpu).allocate_bytes(gpu,
                    (size_t)event_layout_.amp_offsets[gpu].back() * amp_elem_bytes);
                TORCH_CHECK(d_all_amplitudes_vec[gpu],
                    "振幅表分配失败 gpu=", gpu, " bytes=",
                    (size_t)event_layout_.amp_offsets[gpu].back() * amp_elem_bytes);
            }
        }
        // ctpwa::ensure_device(0);

        // std::cout << "Calculating amplitudes for " << num_gpus << " GPUs..." << std::endl;

        auto chains = config_parser_.getDecayChains();

        // 参数语义（free/fix_var/trans/var_equal/bounds）来自 DecayInfo::ParameterPlan；
        // 本函数只保留 Phase 2A 前的旧 runtime 构造路径（AmpCasDecay/Amp2BD 物化），
        // 不再自行推导链链接或 free 参数列表。
        const auto& parameter_plan =
            decay_info_.parameterPlan(fit_state_.frozen_fit_mode);

        int gls_index = 0;
        for (auto chain : chains)
        {
            ChainInfo chain_info;
            for (auto chaininfo : chains_info_)
            {
                if (chaininfo.name == chain.name)
                {
                    chain_info = chaininfo;
                    break;
                }
            }
            auto intermediate_resonance_map = chain_info.intermediate_resonance_map;
            auto intermediate_combs = chain_info.intermediate_combs;

            // 跨链全同粒子: 收集链中出现的全同组（≥2 成员）→ cas 生成置换拓扑。
            // 全同组由 Constraints.identical 声明，自动检测；无全同粒子时结果为空，等效关闭。
            // coset 生成（子树感知、稳定子、费米子 sgn）在 computeSLAmps 内部完成，
            // 这里只需把 (成员名, is_boson) 传给 cas。
            std::vector<std::pair<std::vector<std::string>, bool>> identical_groups;
            {
                std::set<std::string> chain_particles;
                for (const auto& step : chain.decay_steps) {
                    chain_particles.insert(step.mother);
                    for (const auto& d : step.daughters) chain_particles.insert(d);
                }
                std::map<std::string, std::vector<std::string>> groups_by_name;
                std::map<std::string, bool> group_boson;
                for (const auto& p : particles_) {
                    if (p.identical_group.empty() ||
                        chain_particles.find(p.name) == chain_particles.end())
                        continue;
                    groups_by_name[p.identical_group].push_back(p.name);
                    group_boson[p.identical_group] = !p.is_fermion();
                }
                for (const auto& [gname, members] : groups_by_name) {
                    if (members.size() >= 2)
                        identical_groups.push_back({ members, group_boson[gname] });
                }
            }

            for (auto comb : intermediate_combs)
            {
                auto cas = std::make_shared<AmpCasDecay>(particles_);
                cas->setChainName(chain.name);
                cas->setNPolarizations(amplitudes_.n_polar);
                cas->setNPolarizationsTotal(amplitudes_.n_polar_total);
                cas->setPolarizationMap(amplitudes_.polarization_map);
                cas->setIdenticalGroups(identical_groups);
                for (const auto& step : chain.decay_steps)
                {
                    std::array<int, 3> spins = { 0 };
                    std::array<int, 3> parities = { 0 };
                    for (auto particle : particles_)
                    {
                        if (particle.name == step.mother)
                        {
                            spins[0] = particle.spin;
                            parities[0] = particle.parity;
                        }

                        for (int i = 0; i < step.daughters.size(); i++)
                        {
                            if (particle.name == step.daughters[i])
                            {
                                spins[i + 1] = particle.spin;
                                parities[i + 1] = particle.parity;
                            }
                        }
                    }
                    for (auto res_jp : comb)
                    {
                        if (res_jp.name == step.mother)
                        {
                            spins[0] = res_jp.spin;
                            parities[0] = res_jp.parity;
                        }

                        for (int i = 0; i < step.daughters.size(); i++)
                        {
                            if (res_jp.name == step.daughters[i])
                            {
                                spins[i + 1] = res_jp.spin;
                                parities[i + 1] = res_jp.parity;
                            }
                        }
                    }
                    // 检查两个子粒子是否全同（Constraints.identical 自动检测）
                    bool identical_daughters2 = false;
                    bool is_boson2 = true;
                    {
                        const Particle* p_d1 = nullptr, * p_d2 = nullptr;
                        for (const auto& p : particles_) {
                            if (p.name == step.daughters[0]) p_d1 = &p;
                            if (p.name == step.daughters[1]) p_d2 = &p;
                        }
                        if (p_d1 && p_d2 &&
                            !p_d1->identical_group.empty() &&
                            p_d1->identical_group == p_d2->identical_group) {
                            identical_daughters2 = true;
                            is_boson2 = !p_d1->is_fermion();
                        }
                    }
                    // 分波白名单: [[S, L], ...] → set<pair<int,int>>
                    std::set<std::pair<int, int>> sl_filter;
                    for (const auto& sf : step.sl_filter)
                        if (sf.size() >= 2) sl_filter.insert({ sf[0], sf[1] });
                    int maxL2 = config_parser_.getGlobalMaxL();
                    Amp2BD amp2bd(spins, parities, identical_daughters2, is_boson2, maxL2,
                                  step.p_break, step.has_bf, step.bf_d, std::move(sl_filter));
                    // 零-SL 诊断：该步无任何合法 (S,L) 分波时振幅恒为零。
                    // 原因通常是 [J,P] 物理禁戒（角动量/宇称不守恒）、全同粒子
                    // 选择定则排除、L > maxL，或 sl 白名单过滤掉了全部波。
                    if (amp2bd.getSL().empty()) {
                        std::cerr << "Warning: chain \"" << chain.name << "\" step "
                                  << step.mother << "[" << jpLabel(spins[0], parities[0])
                                  << "] -> " << step.daughters[0] << "["
                                  << jpLabel(spins[1], parities[1]) << "] + "
                                  << step.daughters[1] << "["
                                  << jpLabel(spins[2], parities[2]) << "]"
                                  << " has no valid (L,S) waves"
                                  << " (maxL=" << maxL2
                                  << (step.sl_filter.empty() ? "" : ", sl whitelist active")
                                  << "): amplitude will be identically zero. "
                                  << "Remove this [J,P] group or relax the constraints."
                                  << std::endl;
                    }
                    cas->addDecay(std::move(amp2bd), step.mother, step.daughters[0], step.daughters[1]);
                }

                auto slcombs = cas->getSLCombinations();
                // 链级诊断：任一步零-SL 都会使整条链的 SL 组合（笛卡尔积）为空，
                // 链内所有共振态振幅恒为零——这是比单步更严重的静默失败。
                if (slcombs.empty()) {
                    std::cerr << "Warning: chain \"" << chain.name << "\" has NO valid (L,S) wave "
                                 "combinations across its decay steps: all amplitudes of this "
                                 "chain will be identically zero. Check the per-step warnings above."
                              << std::endl;
                }

                std::vector<std::vector<Resonance>> resonance_combinations = {
                    {} };
                for (const auto& particle : comb)
                {
                    std::pair<std::string, std::vector<int>> key = {
                        particle.name, {particle.spin, particle.parity} };
                    std::vector<Resonance>& resonance_list =
                        intermediate_resonance_map[key];

                    std::vector<std::vector<Resonance>> temp;
                    for (const auto& res_comb : resonance_combinations)
                    {
                        for (const auto& resonance : resonance_list)
                        {
                            std::vector<Resonance> new_res_comb = res_comb;
                            new_res_comb.push_back(resonance);
                            temp.push_back(std::move(new_res_comb));
                        }
                    }
                    resonance_combinations = std::move(temp);
                }

                // Constraints.fix_var: 覆盖命名参数值（fix_var \ free_var）。
                // 作用于组合副本，不影响其他 chain 的共振态对象。
                {
                    const auto& fix_var_map = config_parser_.getFixVar();
                    const auto& free_var_set = config_parser_.getFreeVar();
                    if (!fix_var_map.empty()) {
                        for (auto& res_combo : resonance_combinations) {
                            for (auto& res : res_combo) {
                                const auto& pnames = res.getOrderedParamNames();
                                for (size_t pi = 0; pi < pnames.size(); ++pi) {
                                    std::string nm = res.getName() + "_" + pnames[pi];
                                    auto it = fix_var_map.find(nm);
                                    if (it != fix_var_map.end() && !free_var_set.count(nm))
                                        res.setParam(static_cast<int>(pi), it->second);
                                }
                            }
                        }
                    }
                }

                // 计算SL振幅（多GPU版本）
                // θ 覆盖：把当前自由参数写进本组的 Resonance 副本（不改 chains_info_）。
                // block_idx 顺序 = addBlock 调用顺序 = 本循环 (chain×comb×resonance_combo)。
                if (theta_override != nullptr) {
                    const AmpCalc* slot_src = (amp_calc != nullptr) ? amp_calc : &amp_calc_;
                    const int n_combo = static_cast<int>(resonance_combinations.size());
                    for (int q = 0; q < n_combo; ++q) {
                        const int bi = block_cursor + q;
                        for (const auto& b : slot_src->paramBindings(bi)) {
                            const int ri = b[0];
                            if (ri < 0 || ri >= static_cast<int>(resonance_combinations[q].size()))
                                continue;
                            resonance_combinations[q][ri].setParam(b[1], theta_override[b[2]]);
                        }
                    }
                }
                cas->computeSLAmps(Vp4);
                // int nSLcombs = cas->getNSLCombs();
                // int nEvents = cas->getNEvents();

                // 调用多GPU版本的getAmps函数
                for (size_t q = 0; q < resonance_combinations.size(); ++q)
                {
                    const auto& resonance = resonance_combinations[q];
                    const ctpwa::BlockBinding& pb = parameter_plan.blocks.at(
                        static_cast<size_t>(block_cursor) + q);
                    cas->getAmps(d_all_amplitudes_vec.data(), resonance, gls_index, amplitudes_.n_amplitudes, event_layout_.events_offsets, event_layout_.amp_offsets, amplitudes_.float_amps);

                    // 如果有 scan 配置且 amp_calc 非空，注册到 AmpCalc
                    if (amp_calc)
                    {
                        // 计划与运行期顺序必须逐块一致（显式失败，不静默错位）。
                        if (pb.chain_name != chain.name ||
                            pb.site != gls_index ||
                            pb.resonances.size() != resonance.size()) {
                            throw std::runtime_error(
                                "calculateAmplitudes: ParameterPlan block mismatch at block " +
                                std::to_string(block_cursor + static_cast<int>(q)));
                        }
                        std::vector<std::vector<int>> all_free;
                        std::vector<std::vector<std::vector<double>>> all_free_ranges;
                        std::set<std::string> skip_slots_for;
                        std::map<std::string, std::string> conjugate_name_map;
                        all_free.reserve(pb.resonances.size());
                        all_free_ranges.reserve(pb.resonances.size());
                        for (size_t ri = 0; ri < pb.resonances.size(); ++ri) {
                            const auto& rb = pb.resonances[ri];
                            if (resonance[ri].getName() != rb.name) {
                                throw std::runtime_error(
                                    "calculateAmplitudes: ParameterPlan resonance mismatch at block " +
                                    std::to_string(block_cursor + static_cast<int>(q)) +
                                    " idx " + std::to_string(ri) + " (plan=" + rb.name +
                                    ", runtime=" + resonance[ri].getName() + ")");
                            }
                            all_free.push_back(rb.free_params);
                            all_free_ranges.push_back(rb.free_ranges);
                            if (rb.skip_slot) {
                                skip_slots_for.insert(rb.name);
                                if (!rb.conjugate_to.empty())
                                    conjugate_name_map[rb.name] = rb.conjugate_to;
                            }
                        }
                        // Always add block — even without free params, its SL channels
                        // contribute to cross-block mixed Hessian (vθ).
                        const auto& var_range_map = config_parser_.getVarRange();
                        amp_calc->addBlock(cas, resonance, gls_index, all_free, all_free_ranges,
                                           skip_slots_for, conjugate_name_map, var_range_map);
                    }

                    gls_index += cas->getNSLCombs();
                }
                block_cursor += static_cast<int>(resonance_combinations.size());
                // 当前 JP 的全部共振组合已物化到 A。无跨块共享约束时，立即释放
                // 无自由参数的 SL 表，避免所有 JP 的表一直叠加到构造末尾。
                if (amp_calc && earlyStaticSLReleaseEnabled())
                    amp_calc->releaseStaticCasData();
            }
        }

        // Constraints.var_equal: 所有 block 注册完毕后合并共享参数槽
        // （必须在此处——setNFreeTheta 之前——以便参数数一致）
        if (amp_calc) amp_calc->applyVarEqual(config_parser_.getVarEqual());

        // 计划/运行期块数必须一致（Phase 2A 前兼容适配器的显式校验）。
        if (block_cursor != static_cast<int>(parameter_plan.blocks.size())) {
            throw std::runtime_error(
                "calculateAmplitudes: runtime block count (" +
                std::to_string(block_cursor) + ") != ParameterPlan block count (" +
                std::to_string(parameter_plan.blocks.size()) + ")");
        }

        return d_all_amplitudes_vec;
    }

};
