// src/CouplingHessian.cu — 见 include/CouplingHessian.h
//
// Phase 2C 复审加固：
//   * 耦合 Hessian 的 vv 段分块（hessian_segment_chunk）与 fast/legacy 选择由
//     CouplingHessianCtx（来自 FitExecutionPlan/ExecutionPolicy 冻结值）传入，
//     不再懒读 env / 查空闲显存；
//   * primary 直接累加到 hessian（跳过 per-GPU 临时 + add_peer），使 primary vv
//     峰值 ≤ 2×vv_hess（hessian + peer scratch 或 hessian + reduced），与计划一致；
//   * 全部临时缓冲改 DevBuffer RAII（异常/早退不泄漏）；
//   * 实际瞬态峰值经 ctx.hessian_transient_peak 回报（max 累计）。
#include <CouplingHessian.h>

#include "BackendHelpers.h"
#include "DeviceGuard.h"
#include "HessianContrib.h"
#include <DevBuffer.h>
#include <MultiGpuStorage.h>

#include <ComputeHessian.cuh>
#include <ComputeNLL.cuh>

#include <cublas_v2.h>

#include <algorithm>
#include <cstddef>
#include <cstdio>
#include <vector>

namespace ctpwa {

torch::Tensor computeCouplingHessian(const CouplingHessianCtx& ctx,
                                     const torch::Tensor& vector)
{
        TORCH_CHECK(ctpwa_is_cuda_like(vector),
            "vector 必须位于当前后端的设备上（CPU 构建用 CPU 张量）");
        TORCH_CHECK(vector.dtype() == TORCH_COMPLEX, "vector dtype must match .so complex precision (double/float 编译)");
        TORCH_CHECK(vector.dim() == 1, "vector must be 1-dimensional");
        TORCH_CHECK(ctpwa_on_primary(vector, ctx.primary_dev),
            "vector 必须位于主设备 (primary=" + std::to_string(ctx.primary_dev) +
            ")，当前在 " + vector.device().str());

        const bool fast_path = ctx.hessian_fast;
        const int seg_chunk = ctx.hessian_segment_chunk;
        std::vector<std::size_t>* const peak_out = ctx.hessian_transient_peak;

        // 自由耦合 p → 振幅 v（乘法链映射；无耦合矩阵时恒等）
        torch::Tensor extended_vector = ctx.free_params_to_amplitudes(vector);
        const int n = extended_vector.numel();  // = n_amps
        torch::Device dev = vector.device();
        torch::Tensor extended_vector_conj = extended_vector.conj();
        const ctComplex* d_vec = reinterpret_cast<const ctComplex*>(extended_vector.data_ptr());
        const ctComplex* d_vec_conj = reinterpret_cast<const ctComplex*>(extended_vector_conj.data_ptr());

        // 计算phsp量 (与forward pass一致)
        ctpwa::ensure_device(ctx.primary_dev);
        const int primary_dev = ctx.primary_dev;
        const int n_gpu = static_cast<int>((*ctx.d_all_amplitudes).size());
        const int na_ctx = ctx.n_amplitudes;
        ctpwa::DevBuffer<ctComplex> d_P_vec_b(primary_dev, (std::size_t)std::max(0, na_ctx));
        ctpwa::DevBuffer<ctPhspReal> d_pr_b(primary_dev, 1);
        ctpwa::DevBuffer<ctPhspReal> d_pi_b(primary_dev, 1);
        TORCH_CHECK(d_P_vec_b.data() != nullptr && d_pr_b.data() != nullptr &&
                        d_pi_b.data() != nullptr,
                    "computeCouplingHessian: phsp 缓冲分配失败");
        ctComplex* d_P_vec = d_P_vec_b.data();
        ctPhspReal* d_pr = d_pr_b.data();
        ctPhspReal* d_pi = d_pi_b.data();
        // 用d_vec（非共轭）与phspHessianKernel的Pu/tildeP约定保持一致
        computeQuadraticForm(ctx.d_phsp_matrix, d_vec, d_P_vec, d_pr, d_pi, ctx.n_amplitudes);
        ctPhspReal phr, phi;
        cudaMemcpy(&phr, d_pr, sizeof(ctPhspReal), cudaMemcpyDeviceToHost);
        cudaMemcpy(&phi, d_pi, sizeof(ctPhspReal), cudaMemcpyDeviceToHost);
        double phsp_factor = (double)phr;

        // 扩展Hessian (2·n_ext × 2·n_ext, primary)
        const int n_ext = extended_vector.numel();  // = ctx.n_amplitudes
        torch::Tensor hessian = torch::zeros({ 2 * n_ext, 2 * n_ext }, torch::kDouble).to(dev);
        double* d_hessian = hessian.data_ptr<double>();

        // 每卡 vv 累加缓冲与 primary 侧 P2P scratch：
        //   * primary 直接累加到 hessian（免一份等大临时缓冲）；
        //   * 仅 remote 分配 d_hess_gpu；多卡时才需要 hess_peer_buf；
        //   * 约化阶段会把 peer scratch 释放，primary 峰值 ≤ 2×vv_hess。
        const int hess_sz = (2 * n_ext) * (2 * n_ext);
        const std::size_t hess_vv_bytes = (std::size_t)hess_sz * sizeof(double);
        const std::size_t ext_vec_bytes =
            (std::size_t)std::max(0, n_ext) * sizeof(ctComplex);
        // primary 上的小缓冲基座：extended_vector + d_P_vec + d_pr/d_pi。
        const std::size_t cpl_small_bytes = 2 * ext_vec_bytes + 2 * sizeof(ctPhspReal);
        ctpwa::DevBuffer<double> hess_peer_buf;
        if (n_gpu > 1) {
            hess_peer_buf.allocate(primary_dev, (std::size_t)hess_sz);
            TORCH_CHECK(hess_peer_buf.data() != nullptr, "hess_peer_buf 分配失败");
        }
        // vv 段基座（与段内临时分配同时存活）：
        //   primary = hessian（累加缓冲）+ peer scratch + 小缓冲
        //   remote  = d_hess_gpu 临时 + vec_gpu 副本
        const std::size_t vv_base_primary =
            hess_vv_bytes + (n_gpu > 1 ? hess_peer_buf.bytes() : 0u) + cpl_small_bytes;
        const std::size_t vv_base_remote = hess_vv_bytes + ext_vec_bytes;

        int totalDataEvents = 0;
        for (int gpu = 0; gpu < n_gpu; ++gpu) {
            ctpwa::ensure_device(gpu);
            torch::Tensor vec_gpu = extended_vector.to(ctpwa_dev(gpu));
            const ctComplex* d_v_gpu = reinterpret_cast<const ctComplex*>(vec_gpu.data_ptr());

            ctpwa::DevBuffer<double> d_hess_gpu_buf;
            double* d_hess_gpu = nullptr;
            std::size_t base_live = 0;
            if (gpu == primary_dev) {
                d_hess_gpu = d_hessian;
                base_live = vv_base_primary;
            } else {
                d_hess_gpu_buf.allocate(gpu, (std::size_t)hess_sz);
                TORCH_CHECK(d_hess_gpu_buf.data() != nullptr, "d_hess_gpu 分配失败");
                d_hess_gpu = d_hess_gpu_buf.data();
                cudaMemset(d_hess_gpu, 0, (std::size_t)hess_sz * sizeof(double));
                base_live = vv_base_remote;
            }

            // --- data ---
            if ((*ctx.events)[gpu][1] > 0) {
                totalDataEvents += (*ctx.events)[gpu][1];
                ctpwa::hessianSegmentContrib(
                    (*ctx.d_all_amplitudes), (*ctx.events), (*ctx.amp_offsets),
                    (*ctx.data_weights), (*ctx.bkg_weights), ctx.float_amps,
                    ctx.n_amplitudes, ctx.n_polar, gpu, 1,
                    d_v_gpu, d_hess_gpu, n_ext, fast_path,
                    seg_chunk, peak_out, base_live);
            }

            // --- bkg ---
            ctpwa::hessianSegmentContrib(
                (*ctx.d_all_amplitudes), (*ctx.events), (*ctx.amp_offsets),
                (*ctx.data_weights), (*ctx.bkg_weights), ctx.float_amps,
                ctx.n_amplitudes, ctx.n_polar, gpu, 2,
                d_v_gpu, d_hess_gpu, n_ext, fast_path,
                seg_chunk, peak_out, base_live);

            // P2P累加到主 GPU 的 hessian（primary 已直接累加，无需归并）
            if (gpu != primary_dev) {
                ctpwa::multi_gpu_add_peer<double>(gpu, d_hess_gpu, primary_dev,
                    d_hessian, (size_t)hess_sz, 1.0, hess_peer_buf);
            }
        }
        // 释放 P2P scratch：后续约化阶段 primary 仅 hessian + hessian_reduced。
        hess_peer_buf.reset();
        ctpwa::ensure_device(primary_dev);

        // phsp Hessian贡献
        double phsp_weight = ctx.data_total_weight - ctx.bkg_integral;
        ctpwa::ensure_device(primary_dev);
        computePhspHessian(ctx.d_phsp_matrix, d_vec, phsp_factor, phsp_weight, d_hessian, n_ext);

        // 按约束Jacobian投影: H_orig (2n×2n) = J^T * H_ext (2·n_ext×2·n_ext) * J
        // J是diagonal blocks: J[2*eid][2*oid]=real_ratio, J[2*eid+1][2*oid+1]=imag_ratio
        if (n_ext > n) {
            std::vector<int> h_oids, h_eids;
            std::vector<double> h_re, h_im;
            for (const auto& g : (*ctx.params).constraintGroups()) {
                for (size_t j = 0; j < g.ext_indices.size(); ++j) {
                    if (static_cast<int>(j) == g.origin_idx_in_group) continue;
                    h_oids.push_back(g.origin_id);
                    h_eids.push_back(g.ext_indices[j]);
                    h_re.push_back(static_cast<double>(g.real_ratios[j]));
                    h_im.push_back(static_cast<double>(g.imag_ratios[j]));
                }
            }
            int ncons = h_oids.size();
            ctpwa::DevBuffer<int> d_oids_b(primary_dev, (std::size_t)std::max(0, ncons));
            ctpwa::DevBuffer<int> d_eids_b(primary_dev, (std::size_t)std::max(0, ncons));
            ctpwa::DevBuffer<double> d_re_b(primary_dev, (std::size_t)std::max(0, ncons));
            ctpwa::DevBuffer<double> d_im_b(primary_dev, (std::size_t)std::max(0, ncons));
            TORCH_CHECK(d_oids_b.data() != nullptr && d_eids_b.data() != nullptr &&
                            d_re_b.data() != nullptr && d_im_b.data() != nullptr,
                        "computeCouplingHessian: 约束投影缓冲分配失败");
            int* d_oids = d_oids_b.data();
            int* d_eids = d_eids_b.data();
            double* d_re = d_re_b.data();
            double* d_im = d_im_b.data();
            cudaMemcpy(d_oids, h_oids.data(), ncons * sizeof(int), cudaMemcpyHostToDevice);
            cudaMemcpy(d_eids, h_eids.data(), ncons * sizeof(int), cudaMemcpyHostToDevice);
            cudaMemcpy(d_re, h_re.data(), ncons * sizeof(double), cudaMemcpyHostToDevice);
            cudaMemcpy(d_im, h_im.data(), ncons * sizeof(double), cudaMemcpyHostToDevice);

            // 分配输出Hessian (2n × 2n)，避免就地修改导致读写冲突
            torch::Tensor hessian_reduced = torch::zeros({ 2 * n, 2 * n }, torch::kDouble).to(dev);
            double* d_hessian_reduced = hessian_reduced.data_ptr<double>();
            // 约化阶段峰值：hessian + hessian_reduced + 小缓冲 + 约束表（+ 返回张量按计划 misc）。
            ctpwa::reportTransientPeak(
                peak_out, primary_dev,
                hess_vv_bytes +
                    (std::size_t)(2 * n) * (std::size_t)(2 * n) * sizeof(double) +
                    cpl_small_bytes +
                    (std::size_t)std::max(0, ncons) * (2 * sizeof(int) + 2 * sizeof(double)));

            reduceHessianWithConstraints(d_hessian, d_hessian_reduced, d_oids, d_eids, d_re, d_im, ncons, n, n_ext);
            return hessian_reduced;
        }

        // 无约束：直接截取（clone 与新 hessian 并存 → 约化阶段峰值 2×vv_hess + 小缓冲）
        torch::Tensor hessian_reduced = hessian.slice(0, 0, 2 * n).slice(1, 0, 2 * n).clone();
        ctpwa::reportTransientPeak(
            peak_out, primary_dev,
            hess_vv_bytes +
                (std::size_t)(2 * n) * (std::size_t)(2 * n) * sizeof(double) +
                cpl_small_bytes);
        return hessian_reduced;
}

}  // namespace ctpwa
