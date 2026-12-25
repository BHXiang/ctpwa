// src/FullHessian.cu — 见 include/FullHessian.h
#include <FullHessian.h>

#include "BackendHelpers.h"
#include "CouplingHessian.h"
#include "DeviceGuard.h"
#include <DevBuffer.h>   // 每卡 Hessian 累加缓冲的所有权
#include <MultiGpuStorage.h>
#include <FitWorkspace.h>  // NLLDeviceScratch：低层 NLL kernel 的按 GPU 缓冲
#include <HessianWorkspace.h>
#include "HessianContrib.h"

#include "MixedPrecision.h"

#include <ComputeHessian.cuh>
#include <ComputeNLL.cuh>

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <memory>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace ctpwa {

torch::Tensor getHessian(FullHessianCtx& ctx, const torch::Tensor& params)
{

        // Float 档 getHessian 走 hybrid 同款路径（A float2 存储 + double 计算 +
        // 窗口上转）：数值 ≈ hybrid（~1e-8 对 double）；真 float 计算的 UH
        // 模板化属后续批次。hessian 链不读常驻 d_dF（其 float2 化不影响此处）。
        TORCH_CHECK(ctpwa_is_cuda_like(params) && params.dtype() == torch::kFloat64,
            "params must be float64 CUDA tensor");
        TORCH_CHECK(ctpwa_on_primary(params, ctx.primary_dev),
            "params 必须位于主设备 (primary=" + std::to_string(ctx.primary_dev) +
            ")，当前在 " + params.device().str());

        // 临时设备缓冲：优先用 analysis 持有的 workspace（跨调用复用、按对象隔离），
        // 没有则本次调用新建（一次性调用/单测路径）。
        std::unique_ptr<ctpwa::HessianWorkspace> ws_local;
        if (ctx.hess_ws == nullptr) {
            ws_local = std::make_unique<ctpwa::HessianWorkspace>(ctx.primary_dev);
        }
        ctpwa::HessianWorkspace& ws = (ctx.hess_ws != nullptr) ? *ctx.hess_ws : *ws_local;
        TORCH_CHECK(ctx.nll_ws != nullptr,
            "getHessian: 缺少 NLL workspace（由 analysis 提供；内部错误）");

        // ---- 1. Setup: determine nv, vector, theta ----
        bool is_coupling = (*ctx.params).hasCouplingMatrix();
        int ncf = 0;
        int nv, nt, n2, total;
        torch::Tensor vector, theta;

        if (is_coupling) {
            const auto& cm = (*ctx.params).couplingMatrix();
            ncf = cm.n_free;
            nv  = cm.n_amps;
            nt  = (*ctx.params).nFreeTheta();
            auto dev = params.device();
            auto v_ext = torch::empty({nv},
                torch::TensorOptions().dtype(TORCH_COMPLEX).device(dev));
            (*ctx.params).applyCouplingMatrix(params.data_ptr<double>(),
                reinterpret_cast<ctComplex*>(v_ext.data_ptr()));
            vector = v_ext;
            theta = (nt > 0) ? params.slice(0, 2*ncf, params.size(0))
                             : torch::Tensor();
        } else {
            nv = (*ctx.params).nFreeVector();
            nt = (*ctx.params).nFreeTheta();
            std::tie(vector, theta) = (*ctx.params).splitParams(params);
        }

        n2 = 2 * nv;
        total = n2 + nt;
        auto dev = params.device();
        torch::Tensor hessian = torch::zeros({total, total}, torch::kFloat64).to(dev);

        // Phase 2C 复审加固：Hessian chunk/瞬态峰值报告。
        //   * 分块由 analysis 从 FitExecutionPlan/ExecutionPolicy 冻结值填入 ctx
        //     （0 仅用于旧调用回退；执行路径不再读 env/查空闲显存）。
        //   * peak_out 记录每 GPU 本次 getHessian 的瞬态峰值（max 累计），与
        //     ExecutionPlan 的 hessian_transient 公式对齐（见下方各段注释）。
        const int n_gpu_all = static_cast<int>((*ctx.d_all_amplitudes).size());
        const int seg_chunk = ctx.hessian_segment_chunk;
        const int unified_chunk = ctx.hessian_unified_chunk;
        const bool hess_fast = ctx.hessian_fast;
        std::vector<std::size_t>* const peak_out = ctx.hessian_transient_peak;
        // coupling 模式：返回的是 hess_fit（变换后），hessian 是临时总 Hessian，
        // 必须计入瞬态；非 coupling 模式 hessian 直接返回（属输出张量，不计瞬态）。
        const std::size_t hessian_tmp_bytes =
            is_coupling ? static_cast<std::size_t>(total) *
                              static_cast<std::size_t>(total) * sizeof(double)
                        : 0u;

        // 可选的分阶段诊断：CTPWA_HESS_CHECK=1 时在每个 Hessian 子阶段后同步
        // 所有设备，把异步 sticky error 收敛到实际出错阶段。默认关闭，不改变
        // 正常生产路径。
        const bool hcheck = std::getenv("CTPWA_HESS_CHECK") != nullptr;
        auto hess_check = [&](const char* stage) {
            if (!hcheck) return;
            const int n_gpu = static_cast<int>((*ctx.d_all_amplitudes).size());
            for (int g = 0; g < n_gpu; ++g) {
                ctpwa::ensure_device(g);
                cudaError_t e = cudaDeviceSynchronize();
                if (e != cudaSuccess) {
                    std::fprintf(stderr,
                        "[H-check] stage=%s gpu=%d failed: %s\n",
                        stage, g, cudaGetErrorString(e));
                    TORCH_CHECK(false, "[H-check] ", stage, " gpu=", g,
                                ": ", cudaGetErrorString(e));
                }
            }
            ctpwa::ensure_device(ctx.primary_dev);
        };
        hess_check("entry");

        // 打印hessian全部元素
        // std::cout << "Hessian elements " << __LINE__ << ": \n" << hessian << std::endl;

        // ---- 2. 状态前置条件（Phase 2B / P2B.3、P2B.5）----
        // 本函数不再重算常驻振幅 A 或 phsp Gram：
        //   * analysis::getHessian 在进入前已通过 AnalysisState::ensureAmplitudes(theta)
        //     使 A 与 ∂A/∂θ 表（及 runtime AmpCalc 的 θ 派生参数）对应 params 的 θ，
        //     并通过 AnalysisState::ensureGram() 使 ctx.d_phsp_matrix 对应同一 θ；
        //   * phsp 流式模式（ctx.phsp_freed）下 Gram 在构造期固定（质量/宽度固定，
        //     且配置要求无自由 θ），ensureGram() 为 no-op；本函数直接使用该固定
        //     Gram（常驻表不含 phsp，不再重建）；
        //   * 直接调用本函数时，调用方必须自行保证 A/∂A/∂θ 与 Gram 已按 params 的 θ
        //     就绪。
        // 旧实现的 amp_calc->reComputeAmps() 与 rebuildPhspGram() 已移出到 state 的
        // ensure 步骤；Hessian 数值计算路径、ctx 字段与签名不变。
        // 保留 phsp 流式固定 Gram 语义：该模式 Gram 构造期固定、运行期不可重建，
        // 因此必须无自由 θ（A 不随调用改变）；正常配置由 Initialize 保证，这里显式校验。
        TORCH_CHECK(!ctx.phsp_freed || nt == 0,
            "getHessian: phsp 流式模式（phsp_freed）要求无自由 θ"
            "（Gram 构造期固定，无法重建）");
        bool hprof = getenv("CTPWA_PROF") != nullptr;
        auto hT0 = std::chrono::high_resolution_clock::now();
        // ---- Hessian 分段显存快照（CTPWA_PROF 下打印; 主卡视角）----
        size_t hmem[4] = {0, 0, 0, 0};
        int hmem_n = 0;
        auto hmem_snap = [&]() {
            if (!hprof || hmem_n >= 4) return;
            size_t free_b = 0, tot_b = 0;
            // Phase 2C（P2C.3）：统一走后端查询原语；仅诊断用，查询失败时不猜
            // 数值（不回退 total_memory），直接跳过本次快照。
            if (!ctpwa::query_device_memory(ctx.primary_dev, &free_b, &tot_b))
                return;
            hmem[hmem_n++] = (tot_b - free_b) / 1048576ULL;
        };
        hmem_snap();  // 基线（state 的 A/Gram 已就绪，vv 计算前）
        auto hT1 = hT0, hT2 = hT0, hT3 = hT0;

        // ---- 3. vv block [0:n2, 0:n2] ----
        // 这一段此前没有独立分段计时，保留 hv0/hv1/hv2 定位 vv 块耗时。
        auto hv0 = std::chrono::high_resolution_clock::now();
        if (n2 > 0) {
            torch::Tensor extended_vector = is_coupling ? vector : (*ctx.params).extendVector(vector, dev);
            const ctComplex* d_vec = reinterpret_cast<const ctComplex*>(extended_vector.data_ptr());
            const int n_ext = extended_vector.numel();
            auto hv1 = std::chrono::high_resolution_clock::now();

            // phsp factor
            ctpwa::ensure_device(ctx.primary_dev);
            ctComplex* d_P_vec = ws.quadraticVec((size_t)ctx.n_amplitudes);
            ctPhspReal* d_pr = ws.quadraticReal();
            ctPhspReal* d_pi = ws.quadraticImag();
            computeQuadraticForm(ctx.d_phsp_matrix, d_vec, d_P_vec, d_pr, d_pi, ctx.n_amplitudes);
            ctPhspReal phr, phi;
            cudaMemcpy(&phr, d_pr, sizeof(ctPhspReal), cudaMemcpyDeviceToHost);
            cudaMemcpy(&phi, d_pi, sizeof(ctPhspReal), cudaMemcpyDeviceToHost);
            double phsp_factor = (double)phr;

            auto hv2 = std::chrono::high_resolution_clock::now();
            // Extended Hessian (2·n_ext × 2·n_ext)
            torch::Tensor hess_ext = torch::zeros({2 * n_ext, 2 * n_ext}, torch::kDouble).to(dev);
            double* d_hess_ext = hess_ext.data_ptr<double>();
            if (hprof) {
                std::printf("[PROF] H.prep(vv 块前段) extend %.2f ms | quadForm %.2f ms\n",
                    std::chrono::duration<double, std::milli>(hv1 - hv0).count(),
                    std::chrono::duration<double, std::milli>(hv2 - hv1).count());
                std::fflush(stdout);
            }
            int hess_sz = (2 * n_ext) * (2 * n_ext);
            const std::size_t hess_vv_bytes = (std::size_t)hess_sz * sizeof(double);
            const std::size_t ext_vec_bytes =
                (std::size_t)std::max(0, n_ext) * sizeof(ctComplex);
            // 非 coupling：extended_vector 之外 setup 阶段的 free vector 也仍存活。
            const std::size_t vec_extra_primary =
                is_coupling ? 0u : (std::size_t)nv * sizeof(ctComplex);
            // 多卡才需要 P2P 归并 scratch；单卡直接写 hess_ext（峰值更低，仍 ≤ 计划）。
            ctpwa::DevBuffer<double> hess_peer_buf;
            if (n_gpu_all > 1) {
                hess_peer_buf.allocate(ctx.primary_dev, (size_t)hess_sz);
                TORCH_CHECK(hess_peer_buf.data() != nullptr, "hess_peer_buf 分配失败");
            }
            int totalDataEvents = 0;
            // 峰值口径（与 ExecutionPlan hessian_transient 对齐）：
            //   primary：hessian（coupling 临时总 Hessian）+ hess_ext + peer_buf
            //            + 扩展向量 + segment 瞬态（= 2×vv_hess + hessian_output +
            //            2*ext*16 + seg 工作区）；
            //   remote ：hess_gpu 临时 + vec_gpu 副本 + segment 瞬态
            //            （= 1×vv_hess + seg 工作区）。
            // primary 直接累加到 hess_ext（跳过本卡临时 + add_peer，数值等价）。
            const std::size_t vv_base_primary =
                hessian_tmp_bytes + ext_vec_bytes + vec_extra_primary + hess_vv_bytes +
                (n_gpu_all > 1 ? hess_peer_buf.bytes() : 0u);
            const std::size_t vv_base_remote = ext_vec_bytes + hess_vv_bytes;

            // Multi-GPU: data + bkg Hessian contributions
            for (int gpu = 0; gpu < n_gpu_all; ++gpu) {
                ctpwa::ensure_device(gpu);
                torch::Tensor vec_gpu = extended_vector.to(ctpwa_dev(gpu));
                const ctComplex* d_v_gpu = reinterpret_cast<const ctComplex*>(vec_gpu.data_ptr());

                // 每卡的累加缓冲：用 DevBuffer 管所有权（构造函数分配在 gpu 上，
                // 析构在**它自己的** gpu 上释放）。primary 直接写 hess_ext（已清零），
                // 免去一份与 hess_ext 等大的临时缓冲（计划 vv_hess 按 primary 2 份计）。
                ctpwa::DevBuffer<double> hess_gpu_buf;
                double* d_hess_gpu = nullptr;
                std::size_t base_live = 0;
                if (gpu == ctx.primary_dev) {
                    d_hess_gpu = d_hess_ext;
                    base_live = vv_base_primary;
                } else {
                    hess_gpu_buf.allocate(gpu, (size_t)hess_sz);
                    TORCH_CHECK(hess_gpu_buf.data() != nullptr, "d_hess_gpu 分配失败");
                    d_hess_gpu = hess_gpu_buf.data();
                    cudaMemset(d_hess_gpu, 0, (size_t)hess_sz * sizeof(double));
                    base_live = vv_base_remote;
                }

                int nData = (*ctx.events)[gpu][1];
                if (nData > 0) {
                    totalDataEvents += nData;
                    auto vvt0 = std::chrono::high_resolution_clock::now();
                    ctpwa::hessianSegmentContrib(
                        (*ctx.d_all_amplitudes), (*ctx.events), (*ctx.amp_offsets),
                        (*ctx.data_weights), (*ctx.bkg_weights), ctx.float_amps,
                        ctx.n_amplitudes, ctx.n_polar, gpu, 1,
                        d_v_gpu, d_hess_gpu, n_ext, hess_fast,
                        seg_chunk, peak_out, base_live);
                    if (hprof) {
                        auto vvt1 = std::chrono::high_resolution_clock::now();
                        printf("[PROF] H.vv-data(gpu%d): %.2f ms (nData=%d)\n", gpu,
                            std::chrono::duration<double, std::milli>(vvt1 - vvt0).count(), nData);
                        fflush(stdout);
                    }
                }

                // bkg 段（无本底事件则内部直接返回）
                {
                    auto vvt0 = std::chrono::high_resolution_clock::now();
                    ctpwa::hessianSegmentContrib(
                        (*ctx.d_all_amplitudes), (*ctx.events), (*ctx.amp_offsets),
                        (*ctx.data_weights), (*ctx.bkg_weights), ctx.float_amps,
                        ctx.n_amplitudes, ctx.n_polar, gpu, 2,
                        d_v_gpu, d_hess_gpu, n_ext, hess_fast,
                        seg_chunk, peak_out, base_live);
                    if (hprof) {
                        auto vvt1 = std::chrono::high_resolution_clock::now();
                        printf("[PROF] H.vv-bkg(gpu%d): %.2f ms\n", gpu,
                            std::chrono::duration<double, std::milli>(vvt1 - vvt0).count());
                        fflush(stdout);
                    }
                }

                if (gpu != ctx.primary_dev) {
                    ctpwa::multi_gpu_add_peer<double>(gpu, d_hess_gpu,
                        ctx.primary_dev, d_hess_ext, (size_t)hess_sz, 1.0, hess_peer_buf);
                    // multi_gpu_add_peer 的 daxpy 是异步的；下一位 remote 卡复用
                    // hess_peer_buf 前必须等本次累加完成，否则会覆盖仍在读取的
                    // scratch（3 卡时表现为 primary 上的异步 illegal access）。
                    ctpwa::ensure_device(ctx.primary_dev);
                    (void)cudaDeviceSynchronize();
                }
            }
            // vv 段结束：释放 P2P scratch，后续约束投影阶段 primary 上至多
            // hess_ext + hess_reduced（≤ 2×vv_hess），不会超出计划上界。
            hess_peer_buf.reset();
            ctpwa::ensure_device(ctx.primary_dev);
            hess_check("after_vv");

            // phsp Hessian contribution
            {
                auto vvt0 = std::chrono::high_resolution_clock::now();
                double phsp_weight = ctx.data_total_weight - ctx.bkg_integral;
                computePhspHessian(ctx.d_phsp_matrix, d_vec, phsp_factor, phsp_weight, d_hess_ext, n_ext);
                if (hprof) {
                    auto vvt1 = std::chrono::high_resolution_clock::now();
                    printf("[PROF] H.vv-phspHessian: %.2f ms\n",
                        std::chrono::duration<double, std::milli>(vvt1 - vvt0).count());
                    fflush(stdout);
                }
            }

            // Constraint projection (identity in coupling mode since nv=na=n_ext)
            if (is_coupling || n_ext == nv) {
                // Copy top-left n2×n2 (interleaved format from d_hess_ext)
                for (int i = 0; i < n2; ++i)
                    cudaMemcpy(hessian.data_ptr<double>() + i * total,
                               d_hess_ext + i * (2 * n_ext),
                               n2 * sizeof(double), cudaMemcpyDeviceToDevice);
            } else {
                // Legacy constraint projection
                int ncons = 0;
                for (const auto& g : (*ctx.params).constraintGroups())
                    for (size_t c = 0; c < g.ext_indices.size(); ++c)
                        if ((int)c != g.origin_idx_in_group) ++ncons;
                std::vector<int> h_oids, h_eids;
                std::vector<double> h_re, h_im;
                for (const auto& g : (*ctx.params).constraintGroups())
                    for (size_t c = 0; c < g.ext_indices.size(); ++c) {
                        if ((int)c == g.origin_idx_in_group) continue;
                        h_oids.push_back(g.origin_id);
                        h_eids.push_back(g.ext_indices[c]);
                        h_re.push_back((double)g.real_ratios[c]);
                        h_im.push_back((double)g.imag_ratios[c]);
                    }
                // 约束投影向量同样交给 workspace（它们原来是裸 cudaMalloc，
                // reduceHessianWithConstraints 之后立刻 cudaFree）
                int* d_oids = ws.consOids((size_t)ncons);
                int* d_eids = ws.consEids((size_t)ncons);
                double* d_re = ws.consRe((size_t)ncons);
                double* d_im = ws.consIm((size_t)ncons);
                cudaMemcpy(d_oids, h_oids.data(), ncons*sizeof(int), cudaMemcpyHostToDevice);
                cudaMemcpy(d_eids, h_eids.data(), ncons*sizeof(int), cudaMemcpyHostToDevice);
                cudaMemcpy(d_re, h_re.data(), ncons*sizeof(double), cudaMemcpyHostToDevice);
                cudaMemcpy(d_im, h_im.data(), ncons*sizeof(double), cudaMemcpyHostToDevice);
                torch::Tensor hess_reduced = torch::zeros({n2, n2}, torch::kDouble).to(dev);
                // 约束投影阶段：hess_ext + hess_reduced 同时存活（peer scratch 已释放）。
                ctpwa::reportTransientPeak(
                    peak_out, ctx.primary_dev,
                    hessian_tmp_bytes + ext_vec_bytes + vec_extra_primary +
                        hess_vv_bytes + (std::size_t)n2 * (std::size_t)n2 * sizeof(double));
                reduceHessianWithConstraints(d_hess_ext, hess_reduced.data_ptr<double>(), d_oids, d_eids, d_re, d_im, ncons, nv, n_ext);
                hessian.slice(0, 0, n2).slice(1, 0, n2).copy_(hess_reduced);
            }
        }

        // std::cout << "Hessian elements in line." << __LINE__ << ": \n" << hessian << std::endl;

        // Reorder vv block to grouped [Re0..Re_n, Im0..Im_n] BEFORE vθ assembly
        // reorderVVBlockInterleavedToGrouped(hessian.data_ptr<double>(), nv, total);

        // std::cout << "Hessian elements in line." << __LINE__ << ": \n" << hessian << std::endl;

        hT2 = std::chrono::high_resolution_clock::now();  // vv block 完成
        hmem_snap();

        // ---- 4. vθ/θθ block [n2:total, n2:total] ----
        if (nt > 0 && theta.numel() > 0) {
            int P = nt;
            int n_gpu = static_cast<int>((*ctx.d_all_amplitudes).size());
            int primary_dev = ctx.primary_dev;

            torch::Tensor extended_v = is_coupling ? vector : (*ctx.params).extendVector(vector, dev);
            int n_ext = extended_v.numel();
            // 瞬态峰值基座（调用方已持有、与 UH 瞬态同时存活）：
            //   primary: hessian（coupling 临时总 Hessian）+ extended_v + setup free
            //            vector（非 coupling）+ 每卡 v_il；remote: 每卡 v_il。
            //   db 权重按卡另加 (n_data+n_bkg)*8（仅 data+bkg 调用期间）。
            const std::size_t v_il_bytes =
                (std::size_t)std::max(0, n_ext) * 2 * sizeof(float);
            const std::size_t ext_v_bytes =
                (std::size_t)std::max(0, n_ext) * sizeof(ctComplex);
            const std::size_t vec_extra_uh =
                is_coupling ? 0u : (std::size_t)nv * sizeof(ctComplex);
            const std::size_t uh_primary_base =
                hessian_tmp_bytes + ext_v_bytes + vec_extra_uh + v_il_bytes;
            const std::size_t uh_remote_base = v_il_bytes;

            // Build per-GPU interleaved v arrays (avoid cross-device access)
            std::vector<torch::Tensor> v_il_tensors;  // keep tensors alive
            std::vector<ctComplex*> d_v_per_gpu(n_gpu, nullptr);
            for (int gpu = 0; gpu < n_gpu; ++gpu) {
                ctpwa::ensure_device(gpu);
                torch::Tensor v_gpu = extended_v.to(ctpwa_dev(gpu));
                // computeEffectiveCoupling 已停用（d_T 无消费者，见 forward 处注释）
                // ctx.amp_calc->computeEffectiveCoupling(
                //     reinterpret_cast<const ctComplex*>(v_gpu.data_ptr()), n_ext);
                // Build interleaved per-GPU（dtype 跟随编译精度：float32/float64）
                torch::Tensor vr = torch::real(v_gpu).to(TORCH_FLOAT);
                torch::Tensor vi = torch::imag(v_gpu).to(TORCH_FLOAT);
                torch::Tensor vil = torch::empty({n_ext * 2},
                    torch::TensorOptions().dtype(TORCH_FLOAT).device(ctpwa_dev(gpu)));
                vil.slice(0, 0, 2 * n_ext, 2).copy_(vr);
                vil.slice(0, 1, 2 * n_ext, 2).copy_(vi);
                d_v_per_gpu[gpu] = const_cast<ctComplex*>(reinterpret_cast<const ctComplex*>(vil.data_ptr()));
                v_il_tensors.push_back(vil);
            }
            // v_il 构建阶段瞬态（在 UH 调用之前）：每卡 v_gpu + vr + vi + vil
            // 临时张量（primary 约 16*n_ext B，remote 约 32*n_ext B；计划
            // uh_misc 的 ext*40 已覆盖）。report 计入以反映真实调用期峰值。
            for (int g = 0; g < n_gpu; ++g) {
                const std::size_t build_base =
                    (g == primary_dev
                         ? hessian_tmp_bytes + ext_v_bytes + vec_extra_uh
                         : 0u) +
                    (g == primary_dev ? 16u : 32u) *
                        static_cast<std::size_t>(std::max(0, n_ext));
                ctpwa::reportTransientPeak(peak_out, g, build_base);
            }
            ctpwa::ensure_device(primary_dev);

            double* d_hess = ws.hessian((size_t)P * P);
            cudaMemset(d_hess, 0, P * P * sizeof(double));
            double* d_mixed = ws.mixed((size_t)2 * ctx.n_amplitudes * P);
            cudaMemset(d_mixed, 0, 2 * ctx.n_amplitudes * P * sizeof(double));
            double* d_phsp_mixed_sum = ws.phspMixedSum((size_t)2 * ctx.n_amplitudes * P);
            double* d_phsp_mixed_t3 = ws.phspMixedT3((size_t)2 * ctx.n_amplitudes);
            cudaMemset(d_phsp_mixed_sum, 0, 2 * ctx.n_amplitudes * P * sizeof(double));
            cudaMemset(d_phsp_mixed_t3, 0, 2 * ctx.n_amplitudes * sizeof(double));

            // Data + Bkg：合并成一次 computeUnifiedHessian 调用
            //
            // 两者走同一条代码路径，只是符号不同（data +1、bkg -1），而振幅表里
            // 它们是**连续**的：bkg 紧接在 data 之后（bkg_off = data_off + nData）。
            // 拆成两次调用的代价是实打实的：实测每次 UH 调用有 ~6 ms 固定开销
            // （每块的临时 buffer 分配 + 多次 kernel 启动），100 事件的 bkg 段因此
            // 要 6.7 ms，而 1000 事件的 data 段只 11.2 ms。
            //
            // 合并后权重必须显式给出（一次调用只有一个 default_weight），所以在
            // host 侧拼一张 [w_data, -w_bkg] 的数组；数据量是每卡 nData+nBkg 个
            // double（千级），host 拼 + 一次 memcpy 完全无所谓。
            {
                std::vector<int> n_db_ev(n_gpu, 0), db_off(n_gpu, 0);
                std::vector<double*> db_weights(n_gpu, nullptr);
                std::vector<ctpwa::DevBuffer<double>> db_bufs(n_gpu);   // 所有权：每卡权重数组
                std::vector<std::size_t> db_w_bytes(n_gpu, 0);
                bool any_db = false;
                for (int g = 0; g < n_gpu; ++g) {
                    const auto& ev = (*ctx.events)[g];
                    const int n_data = ev.size() > 1 ? ev[1] : 0;
                    const int n_bkg = ev.size() > 2 ? ev[2] : 0;
                    n_db_ev[g] = n_data + n_bkg;
                    db_off[g] = ev.empty() ? 0 : ev[0];
                    if (n_db_ev[g] <= 0) continue;
                    any_db = true;
                    db_w_bytes[g] =
                        static_cast<std::size_t>(n_db_ev[g]) * sizeof(double);

                    std::vector<double> w(static_cast<size_t>(n_db_ev[g]), 1.0);
                    const double* src_data = (g < (int)(*ctx.data_weights).size()) ? (*ctx.data_weights)[g] : nullptr;
                    const double* src_bkg = (g < (int)(*ctx.bkg_weights).size()) ? (*ctx.bkg_weights)[g] : nullptr;
                    if (src_data) {
                        ctpwa::ensure_device(g);
                        cudaMemcpy(w.data(), src_data, n_data * sizeof(double), cudaMemcpyDeviceToHost);
                    }
                    if (n_bkg > 0) {
                        if (src_bkg) {
                            ctpwa::ensure_device(g);
                            cudaMemcpy(w.data() + n_data, src_bkg, n_bkg * sizeof(double), cudaMemcpyDeviceToHost);
                        }
                        for (int i = 0; i < n_bkg; ++i) w[n_data + i] = -w[n_data + i];
                    }
                    ctpwa::ensure_device(g);
                    db_bufs[g].allocate(g, (size_t)n_db_ev[g]);
                    db_weights[g] = db_bufs[g].data();
                    cudaMemcpy(db_weights[g], w.data(), n_db_ev[g] * sizeof(double), cudaMemcpyHostToDevice);
                }
                ctpwa::ensure_device(primary_dev);

                if (any_db) {
                    auto uT0 = std::chrono::high_resolution_clock::now();
                    std::vector<std::size_t> uh_peak(n_gpu, 0);
                    ctx.amp_calc->computeUnifiedHessian(ctx.primary_dev, n_db_ev, d_hess, P, db_off, 1.0,
                        d_v_per_gpu, (*ctx.d_all_amplitudes), ctx.n_amplitudes, db_weights,
                        nullptr, nullptr, nullptr, d_mixed, nullptr, nullptr,
                        unified_chunk, &uh_peak);
                    // 合并调用方基座 + UH 实际峰值（max 累计）：primary = 临时总
                    // Hessian + 扩展向量 + v_il + db 权重 + UH 瞬态；remote 同理。
                    for (int g = 0; g < n_gpu; ++g) {
                        const std::size_t base =
                            (g == primary_dev ? uh_primary_base : uh_remote_base) +
                            db_w_bytes[g];
                        const std::size_t up =
                            g < (int)uh_peak.size() ? uh_peak[g] : 0u;
                        ctpwa::reportTransientPeak(peak_out, g, base + up);
                    }
                    if (hprof) {
                        auto uT1 = std::chrono::high_resolution_clock::now();
                        printf("[PROF] UH-call data+bkg: %.2f ms\n",
                            std::chrono::duration<double, std::milli>(uT1 - uT0).count());
                        fflush(stdout);
                    }
                } else {
                    for (int g = 0; g < n_gpu; ++g) {
                        ctpwa::reportTransientPeak(
                            peak_out, g,
                            g == primary_dev ? uh_primary_base : uh_remote_base);
                    }
                }
                ctpwa::ensure_device(primary_dev);
            }
            hess_check("after_uh_data_bkg");

            // Phsp
            double phsp_pf = 1.0, phsp_A = 0.0; int phsp_np = 1; double* phsp_h_pg = nullptr;
            {
                double* d_pI = ws.phspI();
                double* d_pg = ws.phspGrad((size_t)P);
                double* d_phA = ws.phspHess((size_t)P * P);
                cudaMemset(d_pI, 0, sizeof(double)); cudaMemset(d_pg, 0, P*sizeof(double)); cudaMemset(d_phA, 0, P*P*sizeof(double));
                std::vector<int> n_phsp_ev(n_gpu,0), phsp_off(n_gpu,0);
                for (int g=0; g<n_gpu; ++g) { n_phsp_ev[g]=(*ctx.events)[g][0]; phsp_off[g]=0; }
                auto uT0 = std::chrono::high_resolution_clock::now();
                std::vector<std::size_t> uh_peak_phsp(n_gpu, 0);
                ctx.amp_calc->computeUnifiedHessian(ctx.primary_dev, n_phsp_ev, d_hess, P, phsp_off, 0.0,
                    d_v_per_gpu, (*ctx.d_all_amplitudes), ctx.n_amplitudes, {},
                    d_pI, d_pg, d_phA, d_mixed, d_phsp_mixed_sum, d_phsp_mixed_t3,
                    unified_chunk, &uh_peak_phsp);
                for (int g = 0; g < n_gpu; ++g) {
                    const std::size_t base =
                        g == primary_dev ? uh_primary_base : uh_remote_base;
                    const std::size_t up =
                        g < (int)uh_peak_phsp.size() ? uh_peak_phsp[g] : 0u;
                    ctpwa::reportTransientPeak(peak_out, g, base + up);
                }
                if (hprof) {
                    auto uT1 = std::chrono::high_resolution_clock::now();
                    printf("[PROF] UH-call phsp: %.2f ms\n",
                        std::chrono::duration<double, std::milli>(uT1 - uT0).count());
                    fflush(stdout);
                }
                hess_check("after_uh_phsp");
                double h_pI; cudaMemcpy(&h_pI, d_pI, sizeof(double), cudaMemcpyDeviceToHost);
                phsp_h_pg = new double[P];
                cudaMemcpy(phsp_h_pg, d_pg, P*sizeof(double), cudaMemcpyDeviceToHost);
                std::vector<double> h_ph(P*P), h_dh(P*P);
                cudaMemcpy(h_ph.data(), d_phA, P*P*sizeof(double), cudaMemcpyDeviceToHost);
                cudaMemcpy(h_dh.data(), d_hess, P*P*sizeof(double), cudaMemcpyDeviceToHost);
                double A = ctx.data_total_weight - ctx.bkg_integral;
                int npt=0; for(int g=0;g<n_gpu;++g) npt+=(*ctx.events)[g][0];
                // 所有块被跳过时（无自由参数块）h_pI=0 → pf=0 → c1/c2=inf，
                // 0·inf = NaN；此时 h_ph/pg 全 0，跳过该修正即可
                double pf = (npt > 0) ? h_pI/npt : 0.0;
                if (pf > 0.0) {
                    double c1=A/(pf*npt), c2=-A/(pf*pf*npt*npt);
                    for(int j=0;j<P;++j) for(int k=0;k<P;++k) h_dh[j*P+k] += c1*h_ph[j*P+k] + c2*phsp_h_pg[j]*phsp_h_pg[k];
                }
                cudaMemcpy(d_hess, h_dh.data(), P*P*sizeof(double), cudaMemcpyHostToDevice);
                phsp_pf=pf; phsp_A=A; phsp_np=npt;
            }

            // Mixed Hessian post-processing + constraint projection
            {
                std::vector<double> h_mixed(2*ctx.n_amplitudes*P);
                cudaMemcpy(h_mixed.data(), d_mixed, 2*ctx.n_amplitudes*P*sizeof(double), cudaMemcpyDeviceToHost);
                if (phsp_h_pg) {
                    std::vector<double> h_sum(2*ctx.n_amplitudes*P), h_t3(2*ctx.n_amplitudes);
                    cudaMemcpy(h_sum.data(), d_phsp_mixed_sum, 2*ctx.n_amplitudes*P*sizeof(double), cudaMemcpyDeviceToHost);
                    cudaMemcpy(h_t3.data(), d_phsp_mixed_t3, 2*ctx.n_amplitudes*sizeof(double), cudaMemcpyDeviceToHost);
                    if (phsp_pf > 0.0) {
                        double c1m=2.0*phsp_A/(phsp_pf*phsp_np), c2m=2.0*phsp_A/(phsp_pf*phsp_pf*phsp_np*phsp_np);
                        for(int a=0;a<ctx.n_amplitudes;++a) for(int j=0;j<P;++j) {
                            h_mixed[a*P+j] += c1m*h_sum[a*P+j] + c2m*h_t3[a]*phsp_h_pg[j];
                            h_mixed[(ctx.n_amplitudes+a)*P+j] += -c1m*h_sum[(ctx.n_amplitudes+a)*P+j] - c2m*h_t3[ctx.n_amplitudes+a]*phsp_h_pg[j];
                        }
                    }
                    delete[] phsp_h_pg;
                }
                // Constraint projection on mixed Hessian
                if (!is_coupling) {
                    for (const auto& g : (*ctx.params).constraintGroups()) {
                        int oid=g.origin_id;
                        for (size_t c=0;c<g.ext_indices.size();++c) {
                            if((int)c==g.origin_idx_in_group) continue;
                            int eid=g.ext_indices[c];
                            double rr=(double)g.real_ratios[c], ir=(double)g.imag_ratios[c];
                            for(int j=0;j<P;++j) {
                                h_mixed[oid*P+j] += rr*h_mixed[eid*P+j] + ir*h_mixed[(ctx.n_amplitudes+eid)*P+j];
                                h_mixed[(ctx.n_amplitudes+oid)*P+j] += -ir*h_mixed[eid*P+j] + rr*h_mixed[(ctx.n_amplitudes+eid)*P+j];
                            }
                        }
                    }
                }
                std::vector<double> h_proj(2*nv*P, 0.0);
                for(int i=0;i<nv;++i) for(int j=0;j<P;++j) {
                    h_proj[i*P+j] = h_mixed[i*P+j];
                    h_proj[(nv+i)*P+j] = h_mixed[(ctx.n_amplitudes+i)*P+j];
                }
                // Row-by-row copy to avoid sliced-tensor stride issues
                double* d_hess = hessian.data_ptr<double>();
                for (int i = 0; i < n2; ++i)
                    cudaMemcpy(d_hess + i * total + n2, h_proj.data() + i * P,
                               P * sizeof(double), cudaMemcpyHostToDevice);
                // θv block = vθ^T  (copy full block)
                std::vector<double> h_theta_v(n2 * P);
                for (int i = 0; i < n2; ++i)
                    for (int j = 0; j < P; ++j)
                        h_theta_v[j * n2 + i] = h_proj[i * P + j];
                for (int j = 0; j < P; ++j)
                    cudaMemcpy(d_hess + (n2 + j) * total, h_theta_v.data() + j * n2,
                               n2 * sizeof(double), cudaMemcpyHostToDevice);
        }

            // Copy theta-theta result
            torch::Tensor res_hess = torch::empty({P, P}, torch::TensorOptions().dtype(torch::kFloat64).device(dev));
            ctpwa::reportTransientPeak(
                peak_out, primary_dev,
                uh_primary_base + (std::size_t)P * (std::size_t)P * sizeof(double));
            cudaMemcpy(res_hess.data_ptr(), d_hess, P*P*sizeof(double), cudaMemcpyDeviceToDevice);
            hessian.slice(0,n2,total).slice(1,n2,total).copy_(res_hess);
        }
        hT3 = std::chrono::high_resolution_clock::now();  // vθ/θθ 段完成
        hmem_snap();

        // std::cout << "Hessian elements in line." << __LINE__ << ": \n" << hessian << std::endl;

        // std::cout << "Coupling: " << is_coupling << std::endl;

        // ---- 5. Coupling transform ----
        if (is_coupling) {
            // Precompute Jacobian for Hessian transform (J^T · H_ext · J + Σ g_v · ∇²v)
            // 注：precomputeJacobian 只写 ctx.params 内部的 Jacobian 临时缓存，供下方
            // transformExtendedHessian 立即消费；由显式 params 推导，不读写分析状态
            // θ/A/Gram（Parameters 接口属跨文件事项，2B 保持现状）。
            (*ctx.params).precomputeJacobian(params.data_ptr<double>());
            // precomputeJacobian 在 Parameters 内新分配的持久 Jacobian 缓冲
            // （d_jac_*/d_jac_p_*/d_v_*；跨 getHessian 复用，但本次调用新分配）。
            std::size_t jac_step_len = 0;
            {
                const auto& cm_j = (*ctx.params).couplingMatrix();
                for (const auto& v : cm_j.amp_step_params) jac_step_len += v.size();
            }
            const std::size_t jac_bytes =
                (2 * (jac_step_len + (std::size_t)std::max(0, nv)) +
                 2 * (std::size_t)std::max(0, ncf) +
                 2 * (std::size_t)std::max(0, nv)) * sizeof(double);

            // ---- compute gradient g_v = ∂NLL/∂v in extended amplitude space ----
            // Uses the same computeFactorNLL as the NLL forward pass for data/bkg.
            // Phsp: g_phsp = N_eff / phsp_factor * (M × v)
            double* d_g_v = nullptr;
            {
                int n_gpu = static_cast<int>((*ctx.d_all_amplitudes).size());
            int primary_dev = ctx.primary_dev;
                const auto& cm = (*ctx.params).couplingMatrix();
                int na = cm.n_amps;
                // 耦合梯度段瞬态峰值（含 hessian 临时总 Hessian）：
                //   primary：hessian + setup vector + v_ext_tensor + d_v_p[primary]
                //            + d_g_gpu + d_tmp(2*na*8)（+ bkg 权重若有）；
                //   remote ：d_v_p[remote] + d_g_gpu（+ bkg 权重若有）。
                // 该段不持有 vv hess 缓冲（hess_ext 已析构），故单独按段上报。
                const std::size_t v_ext_bytes =
                    static_cast<std::size_t>(std::max(0, na)) * sizeof(ctComplex);
                const std::size_t vec_setup_bytes =
                    static_cast<std::size_t>(std::max(0, nv)) * sizeof(ctComplex);
                const std::size_t cpl_primary_peak =
                    hessian_tmp_bytes + vec_setup_bytes + 3 * v_ext_bytes +
                    static_cast<std::size_t>(std::max(0, 2 * na)) * sizeof(double) +
                    jac_bytes;
                const std::size_t cpl_remote_peak = 2 * v_ext_bytes;
                for (int gpu = 0; gpu < n_gpu; ++gpu) {
                    const int nBkg = ((*ctx.events)[gpu].size() > 2)
                                         ? (*ctx.events)[gpu][2]
                                         : 0;
                    const bool has_bkg_w =
                        gpu < (int)(*ctx.bkg_weights).size() &&
                        (*ctx.bkg_weights)[gpu] != nullptr;
                    const std::size_t w_bytes =
                        has_bkg_w
                            ? static_cast<std::size_t>(std::max(0, nBkg)) *
                                  sizeof(double)
                            : 0u;
                    ctpwa::reportTransientPeak(
                        peak_out, gpu,
                        (gpu == primary_dev ? cpl_primary_peak : cpl_remote_peak) +
                            w_bytes);
                }

                // Build extended vector v_ext
                auto v_ext_tensor = torch::empty({na}, torch::TensorOptions().dtype(TORCH_COMPLEX).device(dev));
                (*ctx.params).applyCouplingMatrix(params.data_ptr<double>(),
                    reinterpret_cast<ctComplex*>(v_ext_tensor.data_ptr()));
                const ctComplex* d_v_ext = reinterpret_cast<const ctComplex*>(v_ext_tensor.data_ptr());

                // d_v_ext 在主 GPU，需每 GPU 副本——跨设备传入 computeFactorNLL
                // 的 cublas gemv 会非法访问（实测 2×A100 getHessian 必现）。
                ctpwa::MultiGpuStorage<ctComplex> d_v_per_gpu;
                d_v_per_gpu.resize(static_cast<std::size_t>(n_gpu));
                d_v_per_gpu.broadcast_from_pointer(primary_dev, d_v_ext,
                                                   static_cast<std::size_t>(na));

                // ⚠ 这里必须用**外层**已声明的 d_g_v（它在块外被后续代码使用）：
                // 写成 `double* d_g_v = ...` 会遮蔽外层变量，块外仍是 nullptr。
                d_g_v = ws.gradVec((size_t)2 * na);
                cudaMemset(d_g_v, 0, 2 * na * sizeof(double));

                // --- Data gradient: g = ∂(-log I)/∂conj(v) via computeFactorNLL ---
                for (int gpu = 0; gpu < n_gpu; ++gpu) {
                    int nEv = (*ctx.events)[gpu][1];
                    if (nEv == 0) continue;
                    ctpwa::ensure_device(gpu);
                    // 每卡缓冲：DevBuffer 在分配它的设备上释放，不再依赖调用方的
                    // ensure_device 配对（原来这里 malloc 在副卡、free 前要切回去）
                    ctpwa::DevBuffer<ctComplex> d_g_gpu_buf(gpu, (size_t)na);
                    ctComplex* d_g_gpu = d_g_gpu_buf.data();
                    ctComplex* d_v_gpu = d_v_per_gpu[static_cast<std::size_t>(gpu)];
                    const double* d_w_data = (gpu < (int)(*ctx.data_weights).size()) ? (*ctx.data_weights)[gpu] : nullptr;
                    if (ctx.float_amps) {
                        const float2* d_ampF = reinterpret_cast<const float2*>((*ctx.d_all_amplitudes)[gpu])
                            + (*ctx.amp_offsets)[gpu][1];
                        computeFactorNLLF(d_ampF, d_v_gpu, d_g_gpu, nEv, ctx.n_polar, na,
                            &ctx.nll_ws->scratch(gpu), d_w_data, nullptr);
                    } else {
                        computeFactorNLL((*ctx.d_all_amplitudes)[gpu] + (*ctx.amp_offsets)[gpu][1],
                            d_v_gpu, d_g_gpu, nEv, ctx.n_polar, na,
                            &ctx.nll_ws->scratch(gpu), d_w_data, nullptr);
                    }
                    // Convert ctComplex [Re,Im,Re,Im,...] → double [Re...,Im...] layout
                    std::vector<ctComplex> h_g_tmp(na);
                    cudaMemcpy(h_g_tmp.data(), d_g_gpu, na * sizeof(ctComplex), cudaMemcpyDeviceToHost);
                    std::vector<double> h_g(2 * na);
                    for (int a = 0; a < na; ++a) {
                        h_g[a]      = (double)h_g_tmp[a].x;
                        h_g[na + a] = (double)h_g_tmp[a].y;
                    }
                    ctpwa::ensure_device(primary_dev);
                    ctpwa::DevBuffer<double> d_tmp_buf(primary_dev, (size_t)2 * na);
                    double* d_tmp = d_tmp_buf.data();
                    cudaMemcpy(d_tmp, h_g.data(), 2 * na * sizeof(double), cudaMemcpyHostToDevice);
                    int grid = (2 * na + 255) / 256;
                    CTPWA_LAUNCH(daxpy_kernel, grid, 256, 0, d_g_v, d_tmp, 1.0, 2 * na);
                }

                // --- Bkg gradient: contribution to loss = data_nll - bkg_nll ---
                // computeFactorNLL with weight=-bkg_weight gives gradient for -(-log(I)*bkg_weight)
                // which adds to data gradient correctly in the loss formula.
                for (int gpu = 0; gpu < n_gpu; ++gpu) {
                    if ((*ctx.events)[gpu].size() <= 2 || (*ctx.events)[gpu][2] == 0) continue;
                    int nEv = (*ctx.events)[gpu][2];
                    ctpwa::ensure_device(gpu);
                    ctpwa::DevBuffer<ctComplex> d_g_gpu_buf(gpu, (size_t)na);
                    ctComplex* d_g_gpu = d_g_gpu_buf.data();
                    // Negate bkg weights (same as in NLL forward)
                    ctpwa::DevBuffer<double> d_neg_w_buf;   // 空 = 无本底权重
                    double* d_neg_w = nullptr;
                    if (gpu < (int)(*ctx.bkg_weights).size() && (*ctx.bkg_weights)[gpu] != nullptr) {
                        d_neg_w_buf.allocate(gpu, (size_t)nEv);
                        d_neg_w = d_neg_w_buf.data();
                        int grid = (nEv + 255) / 256;
                        CTPWA_LAUNCH(negateWeightsKernel, grid, 256, 0, d_neg_w, (*ctx.bkg_weights)[gpu], nEv);
                    }
                    ctComplex* d_v_gpu = d_v_per_gpu[static_cast<std::size_t>(gpu)];
                    if (ctx.float_amps) {
                        const float2* d_ampF = reinterpret_cast<const float2*>((*ctx.d_all_amplitudes)[gpu])
                            + (*ctx.amp_offsets)[gpu][2];
                        computeFactorNLLF(d_ampF, d_v_gpu, d_g_gpu, nEv, ctx.n_polar, na,
                            &ctx.nll_ws->scratch(gpu), d_neg_w, nullptr);
                    } else {
                        computeFactorNLL((*ctx.d_all_amplitudes)[gpu] + (*ctx.amp_offsets)[gpu][2],
                            d_v_gpu, d_g_gpu, nEv, ctx.n_polar, na,
                            &ctx.nll_ws->scratch(gpu), d_neg_w, nullptr);
                    }
                    // Convert ctComplex [Re,Im,Re,Im,...] → double [Re...,Im...] layout
                    std::vector<ctComplex> h_g_tmp(na);
                    cudaMemcpy(h_g_tmp.data(), d_g_gpu, na * sizeof(ctComplex), cudaMemcpyDeviceToHost);
                    std::vector<double> h_g(2 * na);
                    for (int a = 0; a < na; ++a) {
                        h_g[a]      = (double)h_g_tmp[a].x;
                        h_g[na + a] = (double)h_g_tmp[a].y;
                    }
                    ctpwa::ensure_device(primary_dev);
                    ctpwa::DevBuffer<double> d_tmp_buf(primary_dev, (size_t)2 * na);
                    double* d_tmp = d_tmp_buf.data();
                    cudaMemcpy(d_tmp, h_g.data(), 2 * na * sizeof(double), cudaMemcpyHostToDevice);
                    int grid = (2 * na + 255) / 256;
                    // bkg 的 g_v 符号分两种情况（很容易翻错）:
                    //  * 有 bkg_weights: d_neg_w = -w，computeFactorNLL 对权重
                    //    线性 → 已翻一次；这里 +1。
                    //  * 无 bkg_weights: d_neg_w=nullptr，kernel 用单位正权重 →
                    //    没翻；这里 -1（loss = data - bkg）。
                    // 旧代码无条件 -1：无权重时正确，带权重时把二阶项
                    // Σ g_v·∂²v 的 bkg 贡献加反（J/psi→ωηη' 69 振幅案例）。
                    const double bkg_axpy = (d_neg_w != nullptr) ? 1.0 : -1.0;
                    CTPWA_LAUNCH(daxpy_kernel, grid, 256, 0, d_g_v, d_tmp, bkg_axpy, 2 * na);
                }

                // --- Phsp gradient: g_phsp = N_eff / phsp_factor * (M × v) ---
                {
                    double N_eff = ctx.data_total_weight - ctx.bkg_integral;
                    ctpwa::ensure_device(primary_dev);

                    // Compute phsp_factor and P_vec = M × v
                    ctComplex* d_P_vec = ws.quadraticVec((size_t)na);
                    {
                        cublasHandle_t h; cublasCreate(&h);
                        ctComplex alpha = ctMake(1,0), beta = ctMake(0,0);
                        CUBLAS_CGEMV(h, CUBLAS_OP_N, na, na, &alpha, ctx.d_phsp_matrix, na,
                                    d_v_ext, 1, &beta, d_P_vec, 1);
                        cublasDestroy(h);
                    }
                    ctPhspReal phr;
                    {
                        auto v_conj = v_ext_tensor.conj();
                        const ctComplex* d_vc = reinterpret_cast<const ctComplex*>(v_conj.data_ptr());
                        ctPhspReal* d_pr = ws.quadraticReal();
                        ctPhspReal* d_pi = ws.quadraticImag();
                        computeQuadraticForm(ctx.d_phsp_matrix, d_vc, d_P_vec, d_pr, d_pi, na);
                        cudaMemcpy(&phr, d_pr, sizeof(ctPhspReal), cudaMemcpyDeviceToHost);
                    }
                    double phsp_factor = (double)phr;

                    if (phsp_factor > 1e-30) {
                        double scale = N_eff / phsp_factor;
                        std::vector<ctComplex> h_P(na);
                        cudaMemcpy(h_P.data(), d_P_vec, na * sizeof(ctComplex), cudaMemcpyDeviceToHost);
                        std::vector<double> h_g(2 * na, 0.0);
                        for (int a = 0; a < na; ++a) {
                            h_g[a]      = scale * (double)h_P[a].x;
                            h_g[na + a] = scale * (double)h_P[a].y;
                        }
                        ctpwa::DevBuffer<double> d_tmp_buf(primary_dev, (size_t)2 * na);
                        double* d_tmp = d_tmp_buf.data();
                        cudaMemcpy(d_tmp, h_g.data(), 2 * na * sizeof(double), cudaMemcpyHostToDevice);
                        int grid = (2 * na + 255) / 256;
                        CTPWA_LAUNCH(daxpy_kernel, grid, 256, 0, d_g_v, d_tmp, 1.0, 2 * na);  // accumulate!
                    }
                }

                // Convert d_g_v from ∂NLL/∂conj(v) (Wirtinger) to real gradient:
                //   ∂NLL/∂Re(v_a) = 2 * Re(∂NLL/∂conj(v_a))
                //   ∂NLL/∂Im(v_a) = 2 * Im(∂NLL/∂conj(v_a))
                // Both are simply ×2 (no sign flip — the conj flip cancels with
                // the minus in ∂/∂Im = -2 Im(∂/∂v)).
                {
                    std::vector<double> h_g(2 * na);
                    cudaMemcpy(h_g.data(), d_g_v, 2 * na * sizeof(double), cudaMemcpyDeviceToHost);
                    for (int a = 0; a < 2 * na; ++a) h_g[a] *= 2.0;
                    cudaMemcpy(d_g_v, h_g.data(), 2 * na * sizeof(double), cudaMemcpyHostToDevice);
                }
            }
            hess_check("after_grad_v");

            int n_fit = 2 * ncf + nt;
            auto hess_fit = torch::zeros({n_fit, n_fit}, torch::kFloat64).to(dev);
            (*ctx.params).transformExtendedHessian(
                hessian.data_ptr<double>(),
                params.data_ptr<double>(), d_g_v,
                hess_fit.data_ptr<double>(),
                nv, ncf, nt);
            // Constraints.gauss_constr: 罚项 Hessian 对角 1/σ²（θ 块起点 = 2*ncf；
            // transform 对 θθ 块是直接拷贝，变换前后追加等价）
            if ((*ctx.params).nGaussConstr() > 0)
                (*ctx.params).addGaussHessianDiag(hess_fit, 2 * ncf);
            hess_check("after_coupling_transform");

            if (hprof) {
                auto hTend = std::chrono::high_resolution_clock::now();
                hmem_snap();
                auto hms = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
                printf("[PROF] H.vv: %.2f | H.vth+thth+cpl: %.2f | H.total: %.2f\n",
                    hms(hT1, hT2), hms(hT2, hT3), hms(hT0, hTend));
                printf("[PROF] H.mem(MiB): 基=%zu | vv后=%zu | theta后=%zu | 返回前=%zu\n",
                    hmem[0], hmem[1], hmem[2], hmem[3]);
                fflush(stdout);
            }
            return hess_fit;
        }

        // std::cout << "Hessian elements in line." << __LINE__ << ": \n" << hessian << std::endl;

        // Constraints.gauss_constr: 罚项 Hessian 对角 1/σ²（θ 块起点 = n2）
        if ((*ctx.params).nGaussConstr() > 0)
            (*ctx.params).addGaussHessianDiag(hessian, n2);

        // vv / θθ 对角块强制对称化：两块的数学形式必须对称（Gram 矩阵 / ∂²/∂θ²），
        // 但双卡路径是"每 GPU 先累积再归并"，与单卡顺序累积的浮点路径不同，
        // 会引入 ~1e-7~1e-6 的不对称（实测 9.9e-7，压测试容差 1e-6）。
        // (H+H^T)/2 消除浮点噪声，不改变物理。vθ/θv 块本来就是转置复制，无需处理。
        {
            if (n2 > 0) {
                std::vector<double> h_vv((size_t)n2 * n2);
                cudaMemcpy(h_vv.data(), hessian.data_ptr<double>(),
                           (size_t)n2 * n2 * sizeof(double), cudaMemcpyDeviceToHost);
                for (int i = 0; i < n2; ++i)
                    for (int j = i + 1; j < n2; ++j) {
                        double m = 0.5 * (h_vv[(size_t)i * n2 + j] + h_vv[(size_t)j * n2 + i]);
                        h_vv[(size_t)i * n2 + j] = m; h_vv[(size_t)j * n2 + i] = m;
                    }
                cudaMemcpy(hessian.data_ptr<double>(), h_vv.data(),
                           (size_t)n2 * n2 * sizeof(double), cudaMemcpyHostToDevice);
            }
            int nt = total - n2;
            if (nt > 0) {
                std::vector<double> h_th((size_t)nt * nt);
                for (int i = 0; i < nt; ++i)
                    cudaMemcpy(h_th.data() + (size_t)i * nt,
                               hessian.data_ptr<double>() + (size_t)(n2 + i) * total + n2,
                               (size_t)nt * sizeof(double), cudaMemcpyDeviceToHost);
                for (int i = 0; i < nt; ++i)
                    for (int j = i + 1; j < nt; ++j) {
                        double m = 0.5 * (h_th[(size_t)i * nt + j] + h_th[(size_t)j * nt + i]);
                        h_th[(size_t)i * nt + j] = m; h_th[(size_t)j * nt + i] = m;
                    }
                for (int i = 0; i < nt; ++i)
                    cudaMemcpy(hessian.data_ptr<double>() + (size_t)(n2 + i) * total + n2,
                               h_th.data() + (size_t)i * nt,
                               (size_t)nt * sizeof(double), cudaMemcpyHostToDevice);
            }
        }

        // 恢复主 GPU 为当前设备：内部 per-GPU 循环会把它留在最后一个设备，
        // 导致后续 torch.device('cuda')（index=None → 当前设备）的 tensor 落在
        // 非主 GPU，触发 getNLL/getHessian 的 params 位置检查（测试套件实测）。
        ctpwa::ensure_device(ctx.primary_dev);
        hess_check("before_return");

        if (hprof) {
            auto hTend = std::chrono::high_resolution_clock::now();
            hmem_snap();
            auto hms = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
            printf("[PROF] H.vv: %.2f | H.vth+thth+cpl: %.2f | H.total: %.2f\n",
                hms(hT1, hT2), hms(hT2, hT3), hms(hT0, hTend));
            printf("[PROF] H.mem(MiB): 基=%zu | vv后=%zu | theta后=%zu | 返回前=%zu\n",
                hmem[0], hmem[1], hmem[2], hmem[3]);
            fflush(stdout);
        }
        return hessian;
    
}

}  // namespace ctpwa
