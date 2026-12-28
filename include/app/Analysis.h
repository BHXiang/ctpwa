// include/Analysis.h — `analysis` 类的定义（P4 迁移中间态；M2/Phase 2B 状态接入）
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
// M2 / Phase 2B（P2B.1–P2B.7）状态归属（doc/architecture-m2-phase2b-design.md §3）：
//   * `EventData event_data_`   —— 不可变数据侧状态（四动量、权重、Σw、resident
//                                  布局、AmplitudeLayout 几何）；构造完成后只读；
//   * `AnalysisState state_`    —— θ / 常驻 A / phsp Gram + 版本/就绪标志；A 与
//                                  Gram 的唯一更新入口是 ensureAmplitudes/ensureGram；
//   * `AmplitudeRuntime`        —— 本 analysis 独占的一份 fit runtime（resident
//                                  物化、∂A/∂θ、ampCalc()），另带独立 batch 上下文
//                                  供 getIntensity/generateMC；不再有第二套模型展开；
//   * 权重/Σw/四动量/布局读写一律经 EventData；analysis 不再持有裸权重或 offsets；
//   * FitSnapshot 只在 writeResult/writeInterfResult 的同步调用作用域内使用，
//     不进入公共 API / pybind / Writer（Writer 只消费 host FitResult）。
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
#include <FitState.h>       // 运行期拟合状态（2B：只留 prec_mode/fit_mode/initialized/frozen）
#include <HessianWorkspace.h>   // 阶段3：Hessian 临时缓冲所有权
#include <OutputWorkspace.h>    // 阶段3：写出分块缓冲所有权
// M2 / Phase 2B：状态层与 fit runtime
#include <EventData.h>          // 不可变数据侧状态（四动量/权重/Σw/resident 布局）
#include <AnalysisState.h>      // θ/A/Gram 两级同步状态
#include <runtime/Runtime.h>    // AmplitudeRuntime / RuntimeBuilder / ResidentMomentaBatch
// M2 / Phase 2C：Fit/Resident ExecutionPlan 与 MemoryLedger 的 app 层消费者
// （替代 Phase 2B TEMPORARY 的 FitAllocationAdapter；A/Gram/batch A 分配与诊断
//  dict 转换都在这里，尺寸唯一来自 FitExecutionPlan）。
#include <ExecutionPlanApply.h>

// ---------------------------------------------------------------------------
// 后端无关的设备 helper：CPU 后端下所有张量都在 CPU 上，CUDA 后端保持原语义。
// 目的是让 7000 行的编排代码只有这一处知道"当前是哪个后端"。
// ---------------------------------------------------------------------------
#include <BackendHelpers.h>   // ctpwa_dev / ctpwa_is_cuda_like / makeScopeExit / CUDA_CHECK
#include <DevBuffer.h>        // phsp Gram 矩阵的设备所有权
#include <MultiGpuStorage.h>  // 每卡一份的振幅表及裸指针视图

#include <unordered_set>
#include <vector>
#include <complex>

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
        // params_ 的耦合映射在那里一次性构建；构造后 setFitMode 只允许同模式
        // no-op，不同模式/非法值显式抛 std::runtime_error（参数化不可变）。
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

    torch::Tensor getNLL(torch::Tensor params);

    // ---- fit mode ----
    // 参数化（耦合映射 + θ 绑定）由构造期 ParameterPlan 一次性固定，构造后不可更改：
    //   * 同模式：no-op（幂等）；
    //   * 不同模式或非法 mode：显式抛 std::runtime_error（Python RuntimeError），
    //     不再出现“getFitMode() 已改但实际参数化没变”的不一致状态。
    // 需要 VSPACE 请在构造时指定：ctpwa.analysis(config, 1)。
    void setFitMode(int mode) {
        if (mode == fit_state_.frozen_fit_mode) return;
        ctpwa::ParameterizationSpec spec = ctpwa::ParameterizationSpec::FREEPARAMS;
        const bool valid_mode = ctpwa::parameterizationSpecFromInt(mode, &spec);
        std::string msg = "analysis::setFitMode(" + std::to_string(mode) + "): ";
        if (!valid_mode)
            msg += "非法 fit_mode（仅支持 0=FREEPARAMS, 1=VSPACE）；";
        msg += "fit_mode 在构造期已固定为 " +
               std::to_string(fit_state_.frozen_fit_mode) +
               "（参数化由构造期 ParameterPlan 决定，构造后不可更改）。";
        if (valid_mode)
            msg += "如需模式 " + std::to_string(mode) +
                   " 请在构造时指定：ctpwa.analysis(config, " +
                   std::to_string(mode) + ")";
        else
            msg += "如需切换参数化请在构造时指定：ctpwa.analysis(config, 0|1)";
        throw std::runtime_error(msg);
    }
    int getFitMode() const { return fit_state_.frozen_fit_mode; }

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

    // 只读诊断：自由 block 的结构（SL 数、每个 SL 的 (L,S)、自由参数名）。
    // 由本 analysis 的 fit runtime 的 AmpCalc 提供（模型只有一份展开）。
    std::vector<AmpCalc::FreeBlockDesc> getFreeBlockInfo() const
    {
        if (!runtime_) return {};
        return runtime_->ampCalc().describeFreeBlocks(0);
    }

    torch::Tensor getSLVectors() const
    {
        torch::Device dev = ctpwa_dev(0);
        torch::TensorOptions options = torch::TensorOptions().dtype(torch::kInt).device(dev);
        return torch::tensor(event_data_.amplitudeLayout().nSLvectors, options);
    }

    // waves: 可选, 只画选中分波子集 |Σ_{i∈S} A_i·v_i|² 的分布（空=全部=现状）。
    // 实现: kernel 用 mask 覆盖每事件总值 + 子集积分, 下游(直方图/saved_weight 树/归一化)不变。
    // schema_profile: 输出 schema 版本；默认 "1.0"（当前唯一支持值，默认输出/对象/
    //   顺序与 v1.0 冻结契约一致）。其他值在任何状态/文件变更前抛 std::runtime_error。
    void writeResult(torch::Tensor params, const std::string& filename,
                     const int is_saved_weight = 0,
                     const std::vector<int>& waves = {},
                     torch::Tensor hessian_in = torch::Tensor(),
                     const std::string& schema_profile = "1.0");

    // =====================================================================
    // writeInterfResult [deprecated]: 保存指定波对的逐事件干涉形状。
    //   输出 saved_weight 树: totalweight / weight_<i>(全部分波) /
    //   interf_<i>_<j>(只含选中对) / 末态粒子四动量。
    //   容量 = len(pairs) × N_phsp（用户按需选择, 不会因全波数×大MC爆显存）。
    //   pairs: [[i,j], ...] 波对(partial 索引, 与 weight_<i> 分支序一致)。
    //   schema_profile: 同 writeResult，默认 "1.0"；仅支持 "1.0"，其他值抛错。
    // =====================================================================
    // ---------------------------------------------------------------------
    // [deprecated · 自 v0.3.22 标记，M2/2B 起正式标 deprecated] 或合并进
    // writeResult(..., pairs=[[i,j],...])。逐事例干涉形状树；而且它把树也
    // 命名成 "saved_weight"，与 writeResult 的逐事例树重名，读文件时容易拿错。
    // M2/2B 保留功能（统一 ensure A/Gram + snapshot），删除另开兼容性 PR。
    // 目前 example/ 与 tests/ 仅 test_state_interleaving 作状态回归调用。
    // ---------------------------------------------------------------------
    void writeInterfResult(torch::Tensor params, const std::string& filename,
                           const std::vector<std::vector<int>>& pairs,
                           const std::string& schema_profile = "1.0");


    // data/bkg 段 Hessian 贡献（多 GPU 循环内逐卡调用）。float-A 模式按窗口上转
    // A 段（峰值 = 窗口×16B，而非整段 16B double 临时——大样本下整段临时可达
    // 数百 MB~GB，直接吃掉"省一半显存"的收益）；double 模式直读常驻表。
    // bkg 段权重取负（与调用点原语义一致）；weights 随窗口偏移传入。
    // 兼容入口：A/Gram/权重/布局全部来自 state + EventData（无第二真相）。
    void hessianSegmentContrib(int gpu, int seg,
                               const ctComplex* d_v, double* d_hess,
                               int n_amp, bool fast)
    {
        const auto& layout = event_data_.amplitudeLayout();
        const auto& amps = state_.amplitudes();
        ctpwa::hessianSegmentContrib(amps.d_all_amplitudes.data(),
                                     event_data_.events(),
                                     event_data_.ampOffsets(),
                                     event_data_.dataWeights(),
                                     event_data_.bkgWeights(),
                                     layout.float_amps, layout.n_amplitudes, layout.n_polar,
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
        const auto& layout = event_data_.amplitudeLayout();
        ctpwa::computeTruthIntegrals(extended_vector, d_amps, ev_per_gpu,
                                     out_partial, out_scattering, out_square, npartials,
                                     ws_complex, ws_matrix, ws_upcast, d_weights_per_gpu,
                                     layout.nSLvectors, layout.float_amps, layout.n_polar,
                                     layout.n_amplitudes, primary_dev_);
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
    //
    // Phase 2B：θ 显式取 AnalysisState 当前记录的 θ（thetaHost）；批振幅走
    // fit runtime 的独立 batch 上下文（evaluateBatchAmplitudes），不触碰
    // resident A/Gram/EventData layout；所有状态经函数参数传入，不读全局。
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
        ctx.n_slvectors = &event_data_.amplitudeLayout().nSLvectors;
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

    // M2/2B（D3）：份额/效率入口在缺显式 Hessian 且需要 B̄ 时先 ensureGram()，
    // 避免误差用陈旧 Gram；缺 phsp_truth（或 efficiency 缺 phsp_truth/phsp）时
    // 保持旧的早退语义（不触碰 state / 不因坏 tensor 报错）。
    torch::Tensor getFitFractions(torch::Tensor vector)
    {
        return getFitFractions(vector, torch::Tensor());
    }
    torch::Tensor getFitFractions(torch::Tensor vector,
        torch::Tensor hessian_in)
    {
        if (config_parser_.getDataFiles().count("phsp_truth") == 0)
            return torch::empty({0, 2}, torch::TensorOptions().dtype(torch::kFloat64));
        // 无显式 Hessian → 需要常驻 B̄ 计算耦合 Hessian；确保 Gram 对应当前 θ。
        if (!hessian_in.defined() || hessian_in.numel() == 0)
            state_.ensureGram();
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
    // B̄ 由 AnalysisState 统一维护（ensureGram / getHessian / reCalcAmp / writeResult
    // 刷新），这里只读当前 Gram，不再自行重建；返回 Σ w A A^H 口径（乘回 W_total）。
    torch::Tensor phspMatrixFromGram(const torch::Tensor& vector, double* W_out = nullptr,
                                     double* Wtotal_out = nullptr)
    {
        TORCH_CHECK(state_.gramValid(),
            "phspMatrixFromGram: phsp Gram 尚未就绪（需要 ensureGram / getHessian / "
            "reCalcAmp / writeResult 之一先刷新）");
        const auto& gram = state_.gram();
        const auto& layout = event_data_.amplitudeLayout();
        ctpwa::PhspGramInputs in;
        in.events = &event_data_.events();
        in.phsp_weights = &event_data_.phspWeights();
        in.nSLvectors = &layout.nSLvectors;
        in.d_matrix = gram.d_phsp_matrix.data();
        in.d_matrix_double = gram.d_phsp_matrix_double.data();
        in.n_amplitudes = layout.n_amplitudes;
        in.primary_dev = primary_dev_;
        return ctpwa::phspMatrixFromGram(in, vector, W_out, Wtotal_out);
    }

    // 内部用：给定耦合向量算某样本的原始积分矩阵（rec 走常驻 B̄，truth 走一趟扫描）。
    torch::Tensor matrixForSample(torch::Tensor vector, std::string sample)
    {
        if (sample == "phsp") state_.ensureGram();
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
    // 成本 = phsp 侧 0 趟（常驻 B̄ 收缩）+ phsp_truth 侧 1 趟全样本扫描（同一批
    // 振幅复用给中心和所有耦合方向 ±ε）；θ 方向暂不传播。writeResult 需要
    // interference_gen 时可把同一个中心积分顺手带出（truth_center 非空），
    // 从而省掉 MatrixIntegrator 对 phsp_truth 的那一趟重复扫描。
    //
    // 返回 {err_rec, err_gen}: 两个 [npartials, npartials] float64（未归一化误差为 0 的
    // 情况返回空张量）。缺 phsp_truth 时 err_gen 返回空。
    // =====================================================================
    // 内部用：两张矩阵的参数误差（耦合解析导数 + θ 交叉 Gram；全自由方向联合协方差）。
    // Phase 2B：进入前先 ensure A/Gram 到 params θ；batch_integrals 走 runtime batch
    // eval + 局部 offsets；θ 交叉导数在扫描/runtime 已有 d_dF 表上累加；结束后 state
    // 保持 params θ（不回退旧 θ）。
    std::vector<torch::Tensor> computeMatrixErrors(
        torch::Tensor params, torch::Tensor hessian_in,
        ctpwa::MatrixErrorTruthCenter* truth_center = nullptr);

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
        const auto& files = config_parser_.getDataFiles();
        if (files.count("phsp_truth") == 0 || files.count("phsp") == 0)
            return torch::empty({0, 2}, torch::TensorOptions().dtype(torch::kFloat64));
        if (!hessian_in.defined() || hessian_in.numel() == 0)
            state_.ensureGram();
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
        return ctpwa::ampSegmentToTensor(
            base, offset_el, nEl, gpu, event_data_.amplitudeLayout().float_amps);
    }

    // ---------------------------------------------------------------------
    // [可删 · 零消费的调试接口] 三个张量 getter 只差 offset，可合并成
    //   getAmpTensor(sample="data"|"phsp"|"bkg")；目前 example/tests 均不用。
    // ---------------------------------------------------------------------
    torch::Tensor getDataTensor() const
    {
        TORCH_CHECK(event_data_.nGpus() > 0, "getDataTensor: 没有事件/设备");
        const auto& layout = event_data_.amplitudeLayout();
        const auto& ev = event_data_.events()[0];
        const auto& off = event_data_.ampOffsets()[0];
        TORCH_CHECK(ev.size() > 1 && off.size() > 1, "getDataTensor: layout 缺少 data 段");
        return ampSegmentToTensor(state_.amplitudes().d_all_amplitudes[0], off[1],
            (int64_t)ev[1] * layout.n_polar * layout.n_amplitudes);
    }

    // 调试/验证：整段振幅 [nEv][nPol][nAmp] 拷回 CPU（不依赖 ampSegmentToTensor）
    torch::Tensor getAllAmpsTensor() const
    {
        TORCH_CHECK(event_data_.nGpus() > 0, "getAllAmpsTensor: 没有事件/设备");
        const auto& layout = event_data_.amplitudeLayout();
        const auto& ev = event_data_.events()[0];
        int64_t tot = 0;
        for (size_t s = 0; s < ev.size(); ++s) tot += ev[s];
        const int64_t n = tot * layout.n_polar * layout.n_amplitudes;
        auto opts = torch::TensorOptions().dtype(TORCH_COMPLEX).device(torch::kCPU);
        torch::Tensor out = torch::empty({ tot, layout.n_polar, layout.n_amplitudes }, opts);
        const auto& a = state_.amplitudes();
        TORCH_CHECK(!a.d_all_amplitudes.empty() && a.d_all_amplitudes[0] != nullptr,
            "getAllAmpsTensor: 驻留振幅不可用");
        cudaMemcpy(out.data_ptr(), a.d_all_amplitudes[0],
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
        TORCH_CHECK(runtime_ != nullptr, "getMomentaTensor: runtime 不可用（已 release？）");
        auto& cas_list = runtime_->ampCalc().casList();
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
        const std::vector<std::vector<int>>* evs = &event_data_.events();
        int slot = 0;
        if (which == "phsp") { vp = &event_data_.phspWeights(); slot = 0; }
        else if (which == "data") { vp = &event_data_.dataWeights(); slot = 1; }
        else if (which == "bkg") { vp = &event_data_.bkgWeights(); slot = 2; }
        else TORCH_CHECK(false, "which must be data/phsp/bkg");
        auto opts = torch::TensorOptions().dtype(torch::kFloat64).device(torch::kCPU);
        int64_t n = 0;
        if (!evs->empty() && (int)(*evs)[0].size() > slot) n = (*evs)[0][slot];
        if (n <= 0 || vp == nullptr || vp->empty() || (*vp)[0] == nullptr)
            return torch::empty({0}, opts);
        torch::Tensor out = torch::empty({n}, opts);
        cudaMemcpy(out.data_ptr(), (*vp)[0], (size_t)n * sizeof(double), cudaMemcpyDeviceToHost);
        return out;
    }

    int getNDevices() const { return event_data_.nGpus(); }

    torch::Tensor getPhspTensor() const { return getPhspTensor(0); }

    // 调试用：读取指定 GPU 的 phsp 振幅。默认无参版本仍只返回 GPU0，
    // 多卡独立重建必须由调用方遍历 [0,getNDevices()) 后拼接。
    torch::Tensor getPhspTensor(int gpu) const
    {
        const auto& layout = event_data_.amplitudeLayout();
        TORCH_CHECK(!layout.phsp_freed,
            "Constraints.free_phsp_amplitudes=true 模式下 phsp 振幅不驻留（流式），"
            "getPhspTensor 不可用；请关闭该开关，或用 analysis.getNLL（C++ 路径）拟合");
        TORCH_CHECK(gpu >= 0 && gpu < event_data_.nGpus(),
            "getPhspTensor: gpu=", gpu, " 超出设备数 ", event_data_.nGpus());
        const auto& a = state_.amplitudes();
        return ampSegmentToTensor(a.d_all_amplitudes[gpu], 0,
            (int64_t)event_data_.events()[gpu][0] * layout.n_polar * layout.n_amplitudes, gpu);
    }

    // ---------------------------------------------------------------------
    // [可删 · 零消费] 见 getDataTensor 的说明。
    // ---------------------------------------------------------------------
    torch::Tensor getBkgTensor() const
    {
        const auto& layout = event_data_.amplitudeLayout();
        if (event_data_.nGpus() == 0 || event_data_.events()[0].size() <= 2 ||
            event_data_.events()[0][2] == 0)
            return torch::empty({ 0 }, torch::TensorOptions().dtype(TORCH_COMPLEX).device(ctpwa_dev(0)));
        const auto& a = state_.amplitudes();
        return ampSegmentToTensor(a.d_all_amplitudes[0], event_data_.ampOffsets()[0][2],
            (int64_t)event_data_.events()[0][2] * layout.n_polar * layout.n_amplitudes);
    }

    // ---------------------------------------------------------------------
    // [可删 · 零消费] 返回 float32，与全库 float64 口径也不一致。
    // ---------------------------------------------------------------------
    torch::Tensor getBkgWeightsTensor() const
    {
        const auto& bw = event_data_.bkgWeights();
        if (event_data_.nGpus() > 0 && event_data_.events()[0].size() > 2 &&
            event_data_.events()[0][2] > 0 && !bw.empty() && bw[0] != nullptr)
        {
            torch::Tensor output = torch::from_blob(bw[0], { event_data_.events()[0][2] },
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
        TORCH_CHECK(runtime_ != nullptr, "saveSLAmps: runtime 不可用（已 release？）");
        // P4：实现已搬到 ctpwa::saveSLAmpsToFile（include/SLAmpsIO.h）
        ctpwa::saveSLAmpsToFile(runtime_->ampCalc(), filename,
                                event_data_.amplitudeLayout().phsp_freed);
    }

    // 返回所有链拼接的 SLAmps tensor，shape [totalSL, nEv, nPol]
    // ---------------------------------------------------------------------
    // [可删 · 零消费的调试接口] 见 saveSLAmps。
    // ---------------------------------------------------------------------
    torch::Tensor getSLAmpsTensor() const
    {
        TORCH_CHECK(runtime_ != nullptr, "getSLAmpsTensor: runtime 不可用（已 release？）");
        // P4：实现已搬到 ctpwa::slAmpsTensor（include/SLAmpsIO.h）
        return ctpwa::slAmpsTensor(runtime_->ampCalc(),
                                   event_data_.amplitudeLayout().phsp_freed);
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

    int getNPolarizations() const { return event_data_.amplitudeLayout().n_polar; }

    // 当前 θ 的 host 副本（来自 AnalysisState 当前记录 θ；空 = 无自由参数或
    // state 不可用）。兼容旧调试/辅助接口；内部路径直接使用 state_.thetaHost()。
    std::vector<double> currentThetaHost() const
    {
        if (!state_.thetaValid()) return {};
        try {
            return state_.thetaHost();
        } catch (...) {
            return {};
        }
    }

    // Phase 2C 内部诊断（不进入公共 API；main.cu 绑定为 _fit_plan /
    // _memory_ledger）：本 analysis 的 Fit/Resident 执行计划与内存账本。
    // plan 由 buildFitExecutionPlan 唯一派生；ledger 按 (region, device) 对账实际
    // 分配。release() 后 plan 清空、ledger 行清空。
    const ctpwa::FitExecutionPlan& fitPlan() const { return fit_plan_; }
    const ctpwa::MemoryLedger& memoryLedger() const { return memory_ledger_; }
    // Phase 2C 复审加固：各路径实际工作区峰值的只读诊断（每卡字节；不进入
    // 公共 API；与 ledger region output_full / gram_workspace /
    // hessian_transient / scan_workspace 一一对应）。
    const std::vector<std::size_t>& outputFullPeakBytes() const
    {
        return output_full_peak_bytes_;
    }
    const std::vector<std::size_t>& gramWorkspacePeakBytes() const
    {
        return gram_workspace_peak_bytes_;
    }
    const std::vector<std::size_t>& hessianTransientPeakBytes() const
    {
        return hessian_transient_peak_bytes_;
    }
    const std::vector<std::size_t>& scanWorkspacePeakBytes() const
    {
        return scan_workspace_peak_bytes_;
    }

    // phsp Gram 的分块事件数：唯一来源 = FitExecutionPlan::phsp_gram_batch_events
    // （由 ExecutionPlan.cu 的 512MB/150k 公式派生，不查询空闲显存）。plan 未建/
    // 已释放时回退 150000（兼容旧直接调用 rebuildPhspGram 的场景）。
    int phspGramBatchEvents() const
    {
        return fit_plan_.phsp_gram_batch_events > 0
                   ? fit_plan_.phsp_gram_batch_events
                   : 150000;
    }

    // 从常驻振幅重建 phsp 的 Gram B̄ = Σ_e (w_e/W_total) A_e A_e^H（唯一入口：
    // AnalysisState::ops.rebuild_gram；本方法作为兼容包装确保 state 的 Gram 最新）。
    void rebuildPhspGram()
    {
        if (!state_.initialized()) return;
        if (event_data_.amplitudeLayout().phsp_freed) return;
        const auto& amps = state_.amplitudes();
        ctpwa::rebuildPhspGram(amps.d_all_amplitudes.data(), event_data_.events(),
                               event_data_.phspWeights(),
                               event_data_.amplitudeLayout().float_amps,
                               event_data_.amplitudeLayout().n_amplitudes,
                               event_data_.amplitudeLayout().n_polar, primary_dev_,
                               state_.gram().d_phsp_matrix.data(),
                               [this]() { return phspGramBatchEvents(); },
                               &gram_workspace_peak_bytes_);
    }

    void reCalcAmp(torch::Tensor params);

    // ---- DIYMC: 任意四动量的逐事件强度 Σ_pol |Σ_i A_i v_i|² ----
    //
    // momenta: CPU float64 [N, n_final, 4] (E, px, py, pz)，末态顺序 = Data.order。
    // params:  当前后端设备上的统一参数 [Re(v), Im(v), θ]（与 getNLL 同布局）。
    //
    // Phase 2B：改走本 analysis 的 fit runtime 的**独立 batch 上下文**（不触碰
    // state/θ/A/Gram/EventData layout，也不创建第二套模型）；返回 CPU float64 [N]。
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
    // M2 / Phase 2B 状态归属（详见文件头与 doc/architecture-m2-phase2b-design.md §3）：
    //   * event_data_：数据侧不可变状态（四动量/权重/Σw/resident 布局/几何）；
    //   * state_     ：当前 θ / 常驻 A / phsp Gram + 版本（唯一同步协议）；
    //   * runtime_   ：本 analysis 独占的 fit runtime（模型只展开一次；batch 上下文
    //                  供 getIntensity/generateMC 与批扫描）。
    ctpwa::EventData event_data_;
    ctpwa::AnalysisState state_;
    std::unique_ptr<ctpwa::AmplitudeRuntime> runtime_;

    // 运行期拟合状态（2B：只剩静态/显示字段；θ 归 state_）。
    ctpwa::FitState fit_state_;

    // 设备管理（GPU 枚举、内存预检；预留 CPU/双精度扩展）
    DeviceManager device_mgr_;
    // Phase 2C 执行计划与内存账本：plan 由 buildFitExecutionPlan 在 Initialize 中
    // 唯一派生（预检/分配/分块/账本全部消费它）；ledger 记录实际分配并对账。
    ctpwa::FitExecutionPlan fit_plan_;
    ctpwa::MemoryLedger memory_ledger_;
    // 内部 batch scan / 流式写出 A 表的每卡峰值字节（evaluateBatchStorage 更新；
    // 供 ledger 的 batch_a region 对账，不参与任何尺寸公式）。
    std::vector<std::size_t> batch_a_peak_bytes_;
    // Phase 2C 复审加固：各路径实际设备工作区峰值的每卡记账（Initialize 中按
    // plan.n_gpus 清零；release() 清空；各写入者按 GPU 取 max 更新）：
    //   * output_full_peak_bytes_       writeResult / writeInterfResult 的全量写出
    //                                   （结果+四动量+干涉；ResultBuilderOps 与
    //                                   AnalysisWrite 写入）→ ledger region output_full；
    //   * gram_workspace_peak_bytes_    Gram 构建/重建工作区峰值（PhspGram* 输出参数）
    //                                   → ledger region gram_workspace；
    //   * hessian_transient_peak_bytes_ Hessian 瞬时工作区峰值（Full/Coupling
    //                                   HessianCtx.hessian_transient_peak 输出）
    //                                   → ledger region hessian_transient；
    //   * scan_workspace_peak_bytes_    BatchIntegrals/MatrixErrors 批扫描 workspace
    //                                   峰值（含 primary 的 theta_dev）→ ledger region
    //                                   scan_workspace（scan_runtime_cache 由 runtime
    //                                   report 提供）。
    std::vector<std::size_t> output_full_peak_bytes_;
    std::vector<std::size_t> gram_workspace_peak_bytes_;
    std::vector<std::size_t> hessian_transient_peak_bytes_;
    std::vector<std::size_t> scan_workspace_peak_bytes_;

    // amplitude 信息（静态模型只读视图；模型展开在 runtime_ 内唯一）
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

    int primary_dev_ = 0;  // 主 GPU：构造时 torch 当前设备；phsp Gram 等跨 GPU 缓冲所在
    // Fit runtime 的 resident 上下文是否可继续增量 recompute（false = 上次失败，
    // 下次 ensure 先重新物化 resident A 再重算 θ）。
    bool runtime_resident_ok_ = false;

    // fit mode: 0 = FREEPARAMS (chain×step, default), 1 = VSPACE (direct amplitudes)
    // 构造期冻结的 fit mode（参数化实际生效的模式）；getFitMode() 返回此值，
    // 构造后 setFitMode 只能同模式 no-op，不同模式/非法值抛 std::runtime_error。

    void initialize(std::string config_file = "config.yml");

    // 事件分卡（均分规则集中在 ExecutionPlan.cu 的 splitEventsAcrossGpus）。
    std::vector<std::vector<int>> initializeMultiGPUs(std::vector<int> init_events);

    void initializeParticles()
    {
        const auto& config_particles = config_parser_.getParticles();
        for (const auto& particle_config : config_particles)
        {
            particles_.push_back(particle_config);
        }
    }

    void initializePolarization(ctpwa::AmplitudeLayout& geometry)
    {
        // P4：组合数学在 ctpwa::initializePolarization（include/Polarization.h）
        ctpwa::PolarizationInit pol = ctpwa::initializePolarization(particles_);
        geometry.n_polar_total = pol.n_polar_total;
        geometry.n_polar = pol.n_polar;
        geometry.polarization_map = std::move(pol.map);
        std::cout << "polarization: " << geometry.n_polar << std::endl;
    }

    void initializeDecayChains(ctpwa::AmplitudeLayout& geometry);

    // ---- Phase 2B 内部状态/批求值辅助 ----

    // 冷路径同步：把 AnalysisState 的 A/Gram 对齐到 params 的 θ。
    //   need_gram=true 时确保 Gram 对应当前 θ；
    //   allow_skip=true 时若 state 已逐值同步（θ_host 相等且 A/dF/所需 Gram 就绪）
    //   则跳过重算——仅用于 writeResult/computeMatrixErrors 等会连续 ensure 的冷路径，
    //   NLL 热路径（getNLL）不使用 skip，保持每轮保守重算。
    // 前置：params 已通过 dtype/device/size 校验。
    void prepareStateAtTheta(const torch::Tensor& params, bool need_gram, bool allow_skip);

    // phsp_freed 初始 resident 物化所需的切片批（EventData 全量 momenta 中取
    // data|bkg 段；events_offsets 相对 {0,nD,nD+nB}、amp_offsets {0,nD·PA,(nD+nB)·PA}，
    // 与旧 Initialize 的 Vp4_db/相对偏移口径一致）。非流式模式无需本结构（直接用
    // EventData.momenta()/layout() 的零拷贝 view）。
    struct FreedResidentBatch {
        std::vector<std::map<std::string, std::vector<LorentzVector>>> momenta;
        std::vector<std::vector<int>> events_offsets;
        std::vector<std::vector<int>> amp_offsets;
    };
    FreedResidentBatch makeFreedResidentBatch() const;

    // 任意 batch 的 A 表求值（独立 batch 上下文；不触碰 resident A/dF/state）。
    // 返回的 MultiGpuStorage 拥有这批 A 表；调用方负责 clear()。
    ctpwa::MultiGpuStorage<ctComplex> evaluateBatchStorage(
        const std::vector<std::map<std::string, std::vector<LorentzVector>>>& vp4,
        const std::vector<std::vector<int>>& events_offsets,
        const std::vector<std::vector<int>>& amp_offsets,
        const double* theta_dev);

    // 用当前 resident A + EventData 权重重建 Gram（供 AnalysisState ops.rebuild_gram）。
    void rebuildResidentGram(const ctpwa::AmplitudeCache& amps, ctpwa::GramCache& gram);

    // Phase 2C：把当前实际持有的设备缓冲 / 峰值刷进 memory_ledger_（只记录计划中
    // 声明过的 region/device；未分配的 budget 记 0 或跳过；exact 必须精确相等）。
    // 在 Initialize 末尾与 getNLL/getHessian/writeResult/writeInterfResult 之后调用；
    // 不满足预算时由 memory_ledger_.verify() 显式抛 std::runtime_error。
    void refreshMemoryLedger();

    // 显式 θ（host）版本的批积分：供 fitFractionCtx/MatrixIntegrator（state θ）与
    // computeMatrixErrors（局部 θ 镜像）复用；不读 state θ（只经回调）。
    double computeFileBatchIntegralsAtTheta(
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
        // 可选：Gram 模式（矩阵误差用）。非空时只累加 B = Σw A A^H（host,
        // n_amplitudes²），跳过 BF 收缩；仅 double 精度 .so、且 n_amp² 放得进
        // ws_matrix 时由调用方启用。
        std::vector<double>* gram_re = nullptr,
        std::vector<double>* gram_im = nullptr,
        // 可选：θ 交叉导数矩阵（矩阵误差用）。非空时同一趟扫描内调用
        // runtime 的 dA/dθ 交叉核，累加 theta_dI（host [ntheta][np²] 原始 dI）；
        // coupling_v 为 host 扩展耦合向量 v（长度 n_amplitudes），用于分波投影。
        std::vector<double>* theta_dI = nullptr,
        const std::vector<std::complex<double>>* coupling_v = nullptr);
};
