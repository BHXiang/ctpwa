// AmpKernel.cuh — 生产振幅 kernel 的**同一份源码**（供独立 nvcc 测试程序包含）
// 从 src/amplitude/AmpGen.cu 原样搬出，未改一行逻辑；AmpGen.cu 也包含本头文件。
#pragma once

#include "Backend.h"          // CTPWA_KERNEL / CTPWA_TID
#include <AmpGen.cuh>         // ADBlockDesc / DeviceMomenta / SL / DecayNode / DeviceResonance
#include <CustomExpr.cuh>     // evalCustomAll
#include <ResModel.cuh>       // Bf / bwrSpecEval / bwrVertexBv / interpEval / ...
#include <ForwardAD.cuh>      // 模型专用 forward AD（Flatte）
#include <cuda_runtime.h>
#include <type_traits>

// 破缺动量 q(m, m1, m2)（与 AmpGen.cu 中的定义逐字相同，见 sync_check.py）
__device__ inline double breakup_momentum(double m, double m1, double m2) {
    double q_sq = (m*m - (m1+m2)*(m1+m2)) * (m*m - (m1-m2)*(m1-m2));
    if (q_sq <= 0.0) return 0.0;
    return sqrt(q_sq) / (2.0 * m);
}

// DeviceMomenta::getMomentum 的定义在生产 AmpGen.cu 里；独立 TU 需要同一份实现
// （逐字相同，见 sync_check.py）。
__device__ inline LorentzVector DeviceMomenta::getMomentum(int event_idx, int particle_idx) const
{
    if (event_idx >= 0 && event_idx < n_events && particle_idx >= 0 &&
        particle_idx < n_particles_per_event)
    {
        return momenta[event_idx * n_particles_per_event + particle_idx];
    }
    return LorentzVector();
}


template<typename Out>
__device__ inline Out cplxOut(double re, double im) {
    if constexpr (std::is_same_v<Out, ctComplex>) {
        return ctMake(re, im);
    } else {
        return make_float2((float)re, (float)im);  // Out = float2（仅 double .so 的 float 存储用）
    }
}

// ==== KERNEL BEGIN（由 sync_check.py 从 AmpGen.cu 自动同步，勿手改）====
template<int CHUNK, int MAXPOL, typename Out = ctComplex, typename OutF = Out, int ABL = 0>
CTPWA_KERNEL void computeCustomAmpsKernelT(
    Out* amplitudes,
    const ADBlockDesc* desc, int nblocks, int nSL_total, int n_evt_max,
    const int* amp_offsets, const int* event_offsets, int num_offsets,
    int n_amplitudes, int k_start)
{
    const int tid = CTPWA_TID();
    const int slg = tid / n_evt_max;
    const int event_idx = tid - slg * n_evt_max;

    int bi = 0;
    while (bi + 1 < nblocks && desc[bi + 1].sl_start <= slg) ++bi;
    const ADBlockDesc& B = desc[bi];
    int sl_idx = slg - B.sl_start;
    if (sl_idx >= B.nSL || event_idx >= B.nEvents) return;

    int offset_idx = 0;
    for (size_t i = 0; i < (size_t)num_offsets - 1; ++i)
        if (event_idx < event_offsets[i + 1]) { offset_idx = i; break; }

    int R = B.resonance_count;
    if (R > 8) R = 8;
    const double* all_params = B.d_all_params;
    const double* aux = B.d_all_channels;

    // Nfree-based d_dF 布局（R==1 与 R>1 统一，与分配/消费端一致）：
    // Nfree = 本 block 自由参数条目数 = B.nFree —— 消费端
    // (resonanceGradientKernelRuntime) 的 Nlocal 就是 block.nFree，两者必须相同。
    // 所有 block 的本地布局都是"本块自己的槽 ∪ var_equal ghost ∪ 广播 owner 槽"
    // 的并集（构造期 rebuildBlockThetaLayouts 派生）；广播成员的 res_dF_count
    // 镜像 owner 在同一共振态上的条目数。
    int Nfree = B.nFree;
    if (Nfree < 1) Nfree = 1;
    if (Nfree > 64) Nfree = 64;

    size_t slamp_row = (size_t)B.nSL * B.nPolar * B.nEvents;
    const int MAX_POL = MAXPOL;
    if (CHUNK == 0 && B.nPolar > MAX_POL) {
        // auto 分派保证不触发；触发即档位选择错误（调试覆盖 CTPWA_POL_MODE）
        if (tid == 0)
            printf("[ctpwa] computeCustomAmpsKernel: nPolar=%d > MAXPOL=%d —— 档位选择错误\n",
                   B.nPolar, MAX_POL);
        return;
    }
    // 分块区间 [k0, k1)：CHUNK=0 → 全部；CHUNK>0 → 本 launch 的子区间
    int k0 = k_start;
    int k1 = (CHUNK > 0) ? ((k_start + CHUNK < B.nPolar) ? k_start + CHUNK : B.nPolar)
                         : B.nPolar;
    double R_re[MAX_POL], R_im[MAX_POL];
    for (int k = k0; k < k1; ++k) { R_re[k - k0] = 0.0; R_im[k - k0] = 0.0; }

    for (int s = 0; s < B.nSigma; ++s) {
        const DeviceMomenta* dm = (s == 0 || !B.d_mom_tab) ? B.d_momenta : &B.d_mom_tab[s];
        double sg = (s == 0) ? 1.0 : B.d_sign_tab[s];
        const thrust::complex<double>* slam = B.d_slamp_tab + (size_t)s * slamp_row;

        // ================================================================
        // R == 1: 与 P4a 单共振态逻辑逐字一致（保持兼容）
        // ================================================================
        if (R == 1) {
            const DeviceResonance& target_res = B.d_res[0];
            const double* target_rp = all_params + target_res.param_offset;
            int P = target_res.param_count;
            if (P < 1) P = 1;
            if (P > kCustomMaxParams) P = kCustomMaxParams;

            double Or = 1.0, Oi = 0.0;
            double dlnO_dm0 = 0.0;
            double Fr = 1.0, Fi = 0.0;
            double dFr[kCustomMaxParams], dFi[kCustomMaxParams], d2Fr[1], d2Fi[1];
            bool custom_eval = false;

            for (int nodeIdx = 0; nodeIdx < B.decayChain_size; ++nodeIdx) {
                // 固定节点预算：静态节点因子已折进 d_static，热循环只跑自由节点
                if (B.d_static && !((B.node_free_mask >> nodeIdx) & 1u)) continue;
                const DecayNode& node = B.d_decayNodes[nodeIdx];
                const SL& sl = B.d_slComb[nodeIdx + sl_idx * B.decayChain_size];
                int L = sl.L;

                bool is_target = (node.mother_idx == target_res.particle_idx && node.mass[0] <= 0);
                // 运动学标量：有表读表（θ 无关，每 (node,evt) 一次），否则现算
                const bool need_mom1 = is_target && !target_res.bwr_flag;
                double mm, qq, md1, md2;
                LorentzVector pD1, pD2;
                const double* kp1 = B.d_kin
                    ? (B.d_kin + (((size_t)s * B.nEvents + event_idx) * B.kin_nNodes + nodeIdx) * 4)
                    : nullptr;
                if (kp1) {
                    mm = kp1[0]; qq = kp1[1]; md1 = kp1[2]; md2 = kp1[3];
                    if (need_mom1) {
                        pD1 = dm->getMomentum(event_idx, node.daug1_idx);
                        pD2 = dm->getMomentum(event_idx, node.daug2_idx);
                    }
                } else {
                    LorentzVector pM = dm->getMomentum(event_idx, node.mother_idx);
                    pD1 = dm->getMomentum(event_idx, node.daug1_idx);
                    pD2 = dm->getMomentum(event_idx, node.daug2_idx);
                    mm = pM.M();
                    qq = breakup_momentum(mm, pD1.M(), pD2.M());
                    md1 = pD1.M(); md2 = pD2.M();
                }

                double m0_q0 = is_target
                    ? ((target_res.param_count > 0) ? target_rp[0] : 1.0)
                    : ((node.mass[0] > 0) ? node.mass[0] : 1.0);
                double md1_q0 = (node.mass[1] > 0) ? node.mass[1]
                    : ((node.daug1_idx == target_res.particle_idx && target_res.param_count > 0)
                           ? target_rp[0] : md1);
                double md2_q0 = (node.mass[2] > 0) ? node.mass[2]
                    : ((node.daug2_idx == target_res.particle_idx && target_res.param_count > 0)
                           ? target_rp[0] : md2);
                double q0 = breakup_momentum(m0_q0, md1_q0, md2_q0);

                if constexpr (ABL == 3) { continue; }   // 消融：跳过模型/导数（动量+q0 保留）
                if (is_target) {
                    if (!custom_eval) {
                        // SL 复用：读传播子表（每事例每共振态只算一次），
                        // 本 SL 只补顶点 Bv/lB —— 与下面的闭式逐项同源。
                        if (target_res.bwr_flag && target_res.param_count == 2
                            && B.d_prop6 && B.nPropRes > 0) {
                            const double* p8 = B.d_prop6
                                + ((((size_t)0 * B.nSigma + s) * B.nEvents
                                    + event_idx) * 8);
                            double q0v, q0pv, q0ppv;
                            bwrQ0Derivs(m0_q0, md1_q0, md2_q0, q0v, q0pv, q0ppv);
                            double Bv, lB, lBp;
                            if constexpr (ABL == 7) {
                                const double* vp = B.d_vtx + (((size_t)nodeIdx * B.nSL + sl_idx) * B.nEvents + event_idx) * 2;
                                Bv = vp[0]; lB = vp[1]; lBp = 0.0;
                            } else {
                                bwrVertexBv(L, qq, q0v, q0pv, q0ppv, target_res.bwr_d,
                                            target_res.bwr_has_bf != 0, Bv, lB, lBp);
                            }
                            Fr = p8[0] * Bv;
                            Fi = p8[1] * Bv;
                            dFr[0] = (p8[2] + p8[0] * lB) * Bv;
                            dFi[0] = (p8[3] + p8[1] * lB) * Bv;
                            dFr[1] = p8[4] * Bv;
                            dFi[1] = p8[5] * Bv;
                        } else if (target_res.type == ResModelType::Interp) {
                            // (原 256 元素清零会越界写 d2Fr[1]/d2Fi[1]——R==1 值路径
                            //  不产出二阶导，d2Fr/d2Fi 只传给 want_2nd=false 的调用，无需清零)
                            interpEval(aux + target_res.aux_offset, mm,
                                       Fr, Fi, dFr, dFi, P);
                        } else if (target_res.bwr_flag && target_res.param_count == 2) {
                            // BWR 解析快路径：原生函数代替字节码解释器（math 与
                            // buildModelAST 逐项一致，见 bwrSpecEval 注释/回归）
                            bwrSpecEval(target_rp[0], target_rp[1], mm, qq,
                                        md1_q0, md2_q0, target_res.bwr_d,
                                        target_res.bwr_lmin, L,
                                        target_res.bwr_has_bf != 0,
                                        Fr, Fi, dFr, dFi, d2Fr, d2Fi,
                                        /*want_2nd=*/false);
                        } else if (target_res.ad_flag && target_res.type == ResModelType::Flatte
                                   && ((B.node_free_daughter_mask >> nodeIdx) & 1u) == 0
                                   && target_res.param_count >= 2 && target_res.param_count <= 5
                                   && L >= 0 && L <= 3) {
                            const double* adch = B.d_all_channels + target_res.channel_offset;
                            ctpwa::ad::flatteFdf(target_rp, target_res.n_channels, adch,
                                                 mm, qq, md1_q0, md2_q0, L, node.bf_d,
                                                 node.has_bf != 0, Fr, Fi, dFr, dFi);
                        } else if (target_res.ad_flag && target_res.type == ResModelType::GS
                                   && ((B.node_free_daughter_mask >> nodeIdx) & 1u) == 0
                                   && target_res.param_count == 2 && target_res.n_channels >= 1
                                   && L >= 0 && L <= 3) {
                            const double* adch = B.d_all_channels + target_res.channel_offset;
                            ctpwa::ad::gsFdf(target_rp, adch[0], mm, qq, md1_q0, md2_q0,
                                             L, node.bf_d, node.has_bf != 0, Fr, Fi, dFr, dFi);
                        } else {
                            // JIT 物化读取（pass-1 已算 F/dF；nvals = 2+2P，同流顺序保证）
                            int joff = B.d_jit_slice ? B.d_jit_slice[nodeIdx] : -1;
                            if (B.d_jit_out && joff >= 0) {
                                const double* jb = B.d_jit_out + joff
                                    + ((size_t)s * B.nEvents + event_idx) * B.nSL * (2 + 2 * P)
                                    + (size_t)sl_idx * (2 + 2 * P);
                                Fr = jb[0]; Fi = jb[1];
                                for (int j = 0; j < P; ++j) {
                                    dFr[j] = jb[2 + 2 * j];
                                    dFi[j] = jb[2 + 2 * j + 1];
                                }
                            } else {
                                // 极角量只有 Custom/Interp 的 DSL 引用；内置模型的
                                // AST 不含这些变量，无条件算 atan2 会拖成延迟受限
                                const bool need_polar =
                                    (target_res.type == ResModelType::Custom
                                     || target_res.type == ResModelType::Interp);
                                double p1_P = 0.0, p1_E = 0.0, p1_ct = 0.0, p1_phi = 0.0;
                                double p2_P = 0.0, p2_E = 0.0, p2_ct = 0.0, p2_phi = 0.0;
                                if (need_polar) {
                                    p1_P = pD1.P(); p1_E = pD1.E;
                                    p1_ct = (p1_P > 0) ? pD1.Pz / p1_P : 0.0;
                                    p1_phi = atan2(pD1.Py, pD1.Px);
                                    p2_P = pD2.P(); p2_E = pD2.E;
                                    p2_ct = (p2_P > 0) ? pD2.Pz / p2_P : 0.0;
                                    p2_phi = atan2(pD2.Py, pD2.Px);
                                }
                                evalCustomAll<false>(aux, target_res.aux_offset, mm, qq, q0, L, node.bf_d,
                                    md1_q0, md2_q0,
                                    p1_P, p1_E, p1_ct, p1_phi,
                                    p2_P, p2_E, p2_ct, p2_phi,
                                    target_rp, P, Fr, Fi, dFr, dFi, d2Fr, d2Fi,
                                    /*compute_2nd=*/false);
                            }
                        }
                        custom_eval = true;
                    }
                } else if (node.has_bf) {
                    double bf = Bf<double>(L, qq, q0, node.bf_d);
                    Or *= bf; Oi *= bf;
                    double dq0_dm = 0.0;
                    if (md1_q0 == target_rp[0]) dq0_dm += breakup_dq_dm(1, m0_q0, md1_q0, md2_q0);
                    if (md2_q0 == target_rp[0]) dq0_dm += breakup_dq_dm(2, m0_q0, md1_q0, md2_q0);
                    dlnO_dm0 += dlnBf_dq0(L, q0, node.bf_d) * dq0_dm;
                }
            }

            // 固定节点预算：静态链因子（复数）——dF 与振幅同乘
            double sfr = 1.0, sfi = 0.0;
            if (B.d_static) {
                const double* sp = B.d_static
                    + (((size_t)s * B.nEvents + event_idx) * B.nSL + sl_idx) * 2;
                sfr = sp[0]; sfi = sp[1];
            }
            double Ftr = Or * Fr - Oi * Fi, Fti = Or * Fi + Oi * Fr;
            {
                const double tr = Ftr * sfr - Fti * sfi;
                const double ti = Ftr * sfi + Fti * sfr;
                Ftr = tr; Fti = ti;
            }
            double dO_dm0 = Or * dlnO_dm0;

            if (B.d_dF_tab) {
                int base = (event_idx * B.nSL + sl_idx) * Nfree
                         + (int)((size_t)s * ((size_t)B.nEvents * B.nSL * Nfree));
                for (int j = 0; j < ((ABL == 2 || ABL == 4) ? 0 : Nfree); ++j) {
                    int p = B.d_param_map[j];
                    if (p < 0 || p >= P) continue;
                    double dtr = Or * dFr[p] - Oi * dFi[p];
                    double dti = Or * dFi[p] + Oi * dFr[p];
                    if (p == 0) { dtr += dO_dm0 * Fr; dti += dO_dm0 * Fi; }
                    if (B.d_static) {
                        const double tr2 = dtr * sfr - dti * sfi;
                        dti = dtr * sfi + dti * sfr;
                        dtr = tr2;
                    }
                    // dF 存储类型 = Out（A 同款; Float 档 float2, 其余 ctComplex）
                    reinterpret_cast<OutF*>(B.d_dF_tab)[base + j] = cplxOut<OutF>(dtr, dti);
                }
            }

            for (int k = k0; k < k1; ++k) {
                size_t idx = (size_t)sl_idx * B.nPolar * B.nEvents + event_idx * B.nPolar + k;
                auto sl_amp = slam[idx];
                R_re[k - k0] += sg * (Ftr * sl_amp.real() - Fti * sl_amp.imag());
                R_im[k - k0] += sg * (Ftr * sl_amp.imag() + Fti * sl_amp.real());
            }
        } else {
        // ================================================================
        // R > 1: 多共振态通用路径 — log-derivative 累积
        // F_total = Π_n F_n,  ∂F_total/∂θ_j = F_total × Σ ∂ln(contrib)/∂θ_j
        // ================================================================
            double Ftr = 1.0, Fti = 0.0;
            constexpr int DLN = (ABL == 1 || ABL == 4) ? 8 : 64;
            double dln_re[DLN], dln_im[DLN];
            for (int i = 0; i < DLN; ++i) { dln_re[i] = 0.0; dln_im[i] = 0.0; }

            for (int nodeIdx = 0; nodeIdx < B.decayChain_size; ++nodeIdx) {
                // 固定节点预算：静态节点因子已折进 d_static，热循环只跑自由节点
                if (B.d_static && !((B.node_free_mask >> nodeIdx) & 1u)) continue;
                const DecayNode& node = B.d_decayNodes[nodeIdx];
                const SL& sl = B.d_slComb[nodeIdx + sl_idx * B.decayChain_size];
                int L = sl.L;

                int match_r = -1;
                for (int r = 0; r < R; ++r) {
                    if (node.mother_idx == B.d_res[r].particle_idx && node.mass[0] <= 0) {
                        match_r = r; break;
                    }
                }
                // 运动学标量：有表读表（θ 无关，每 (node,evt) 一次），否则现算
                const bool need_momR = (match_r >= 0) && !B.d_res[match_r].bwr_flag;
                double mm, qq, md1, md2;
                LorentzVector pD1, pD2;
                const double* kpR = B.d_kin
                    ? (B.d_kin + (((size_t)s * B.nEvents + event_idx) * B.kin_nNodes + nodeIdx) * 4)
                    : nullptr;
                if (kpR) {
                    mm = kpR[0]; qq = kpR[1]; md1 = kpR[2]; md2 = kpR[3];
                    if (need_momR) {
                        pD1 = dm->getMomentum(event_idx, node.daug1_idx);
                        pD2 = dm->getMomentum(event_idx, node.daug2_idx);
                    }
                } else {
                    LorentzVector pM = dm->getMomentum(event_idx, node.mother_idx);
                    pD1 = dm->getMomentum(event_idx, node.daug1_idx);
                    pD2 = dm->getMomentum(event_idx, node.daug2_idx);
                    mm = pM.M();
                    qq = breakup_momentum(mm, pD1.M(), pD2.M());
                    md1 = pD1.M(); md2 = pD2.M();
                }

                double m0_q0;
                if (match_r >= 0)
                    m0_q0 = (B.d_res[match_r].param_count > 0)
                        ? all_params[B.d_res[match_r].param_offset + 0] : 1.0;
                else if (node.mass[0] > 0)
                    m0_q0 = node.mass[0];
                else
                    m0_q0 = 1.0;

                double md1_q0 = node.mass[1];
                double md2_q0 = node.mass[2];
                if (md1_q0 <= 0)
                    for (int r = 0; r < R; ++r)
                        if (node.daug1_idx == B.d_res[r].particle_idx && B.d_res[r].param_count > 0)
                            { md1_q0 = all_params[B.d_res[r].param_offset + 0]; break; }
                if (md1_q0 <= 0) md1_q0 = md1;
                if (md2_q0 <= 0)
                    for (int r = 0; r < R; ++r)
                        if (node.daug2_idx == B.d_res[r].particle_idx && B.d_res[r].param_count > 0)
                            { md2_q0 = all_params[B.d_res[r].param_offset + 0]; break; }
                if (md2_q0 <= 0) md2_q0 = md2;
                double q0 = breakup_momentum(m0_q0, md1_q0, md2_q0);

                if constexpr (ABL == 3) { continue; }   // 消融：跳过模型/导数（动量+q0 保留）
                if (match_r >= 0) {
                    const DeviceResonance& res = B.d_res[match_r];
                    const double* rp = all_params + res.param_offset;
                    int P_r = res.param_count;
                    if (P_r < 1) P_r = 1;
                    if (P_r > kCustomMaxParams) P_r = kCustomMaxParams;

                    double Fr, Fi, dFr[kCustomMaxParams], dFi[kCustomMaxParams], d2Fr_tmp[1], d2Fi_tmp[1];
                    // SL 复用表：传播子（与 L 无关）每事例每共振态算一次，
                    // 本 SL 只算顶点 Bv/lB 后组装。
                    bool used_prop6 = false;
                    double prop_q0v = 0.0, prop_q0r = 0.0, prop_q0i = 0.0;
                    if (res.bwr_flag && res.param_count == 2
                        && B.d_prop6 && B.nPropRes > 0) {
                        const double* p8 = B.d_prop6
                            + ((((size_t)match_r * B.nSigma + s) * B.nEvents
                                + event_idx) * 8);
                        double q0pv, q0ppv;
                        bwrQ0Derivs(m0_q0, md1_q0, md2_q0, prop_q0v, q0pv, q0ppv);
                        double Bv, lB, lBp;
                        if constexpr (ABL == 7) {
                            const double* vp = B.d_vtx + (((size_t)nodeIdx * B.nSL + sl_idx) * B.nEvents + event_idx) * 2;
                            Bv = vp[0]; lB = vp[1]; lBp = 0.0;
                        } else {
                            bwrVertexBv(L, qq, prop_q0v, q0pv, q0ppv, res.bwr_d,
                                        res.bwr_has_bf != 0, Bv, lB, lBp);
                        }
                        Fr = p8[0] * Bv;
                        Fi = p8[1] * Bv;
                        dFr[0] = (p8[2] + p8[0] * lB) * Bv;
                        dFi[0] = (p8[3] + p8[1] * lB) * Bv;
                        dFr[1] = p8[4] * Bv;
                        dFi[1] = p8[5] * Bv;
                        prop_q0r = p8[6];
                        prop_q0i = p8[7];
                        used_prop6 = true;
                    } else if (res.type == ResModelType::Interp) {
                        // (原 256 元素清零会越界写 d2Fr_tmp[1]/d2Fi_tmp[1]——Interp 值路径
                        //  不产出二阶导，d2Fr_tmp/d2Fi_tmp 只传给 want_2nd=false 的调用，无需清零)
                        interpEval(aux + res.aux_offset, mm, Fr, Fi, dFr, dFi, P_r);
                    } else if (res.bwr_flag && res.param_count == 2) {
                        // BWR 解析快路径（同 R==1 分支）
                        bwrSpecEval(rp[0], rp[1], mm, qq, md1_q0, md2_q0,
                                    res.bwr_d, res.bwr_lmin, L,
                                    res.bwr_has_bf != 0,
                                    Fr, Fi, dFr, dFi, d2Fr_tmp, d2Fi_tmp,
                                    /*want_2nd=*/false);
                    } else if (res.ad_flag && res.type == ResModelType::Flatte
                               && ((B.node_free_daughter_mask >> nodeIdx) & 1u) == 0
                               && res.param_count >= 2 && res.param_count <= 5
                               && L >= 0 && L <= 3) {
                        const double* adch = B.d_all_channels + res.channel_offset;
                        ctpwa::ad::flatteFdf(rp, res.n_channels, adch,
                                             mm, qq, md1_q0, md2_q0, L, node.bf_d,
                                             node.has_bf != 0, Fr, Fi, dFr, dFi);
                    } else if (res.ad_flag && res.type == ResModelType::GS
                               && ((B.node_free_daughter_mask >> nodeIdx) & 1u) == 0
                               && res.param_count == 2 && res.n_channels >= 1
                               && L >= 0 && L <= 3) {
                        const double* adch = B.d_all_channels + res.channel_offset;
                        ctpwa::ad::gsFdf(rp, adch[0], mm, qq, md1_q0, md2_q0,
                                         L, node.bf_d, node.has_bf != 0, Fr, Fi, dFr, dFi);
                    } else {
                        // JIT 物化读取（pass-1 已算 F/dF；nvals = 2+2P_r）
                        int joff = B.d_jit_slice ? B.d_jit_slice[nodeIdx] : -1;
                        if (B.d_jit_out && joff >= 0) {
                            const double* jb = B.d_jit_out + joff
                                + ((size_t)s * B.nEvents + event_idx) * B.nSL * (2 + 2 * P_r)
                                + (size_t)sl_idx * (2 + 2 * P_r);
                            Fr = jb[0]; Fi = jb[1];
                            for (int j = 0; j < P_r; ++j) {
                                dFr[j] = jb[2 + 2 * j];
                                dFi[j] = jb[2 + 2 * j + 1];
                            }
                        } else {
                            // 极角量只有 Custom/Interp 的 DSL 引用；内置模型的 AST
                            // 不含这些变量，无条件算 atan2 会拖成延迟受限
                            const bool need_polar =
                                (res.type == ResModelType::Custom
                                 || res.type == ResModelType::Interp);
                            double p1_P = 0.0, p1_E = 0.0, p1_ct = 0.0, p1_phi = 0.0;
                            double p2_P = 0.0, p2_E = 0.0, p2_ct = 0.0, p2_phi = 0.0;
                            if (need_polar) {
                                p1_P = pD1.P(); p1_E = pD1.E;
                                p1_ct = (p1_P > 0) ? pD1.Pz / p1_P : 0.0;
                                p1_phi = atan2(pD1.Py, pD1.Px);
                                p2_P = pD2.P(); p2_E = pD2.E;
                                p2_ct = (p2_P > 0) ? pD2.Pz / p2_P : 0.0;
                                p2_phi = atan2(pD2.Py, pD2.Px);
                            }
                            evalCustomAll<false>(aux, (res.use_aux2_grad && res.aux2_size > 0 ? res.aux2_offset : res.aux_offset), mm, qq, q0, L, node.bf_d,
                                md1_q0, md2_q0,
                                p1_P, p1_E, p1_ct, p1_phi,
                                p2_P, p2_E, p2_ct, p2_phi,
                                rp, P_r, Fr, Fi, dFr, dFi, d2Fr_tmp, d2Fi_tmp,
                                /*compute_2nd=*/false);
                        }
                    }
                    if constexpr (ABL != 5) {   // 消融：跳过导数装配（模型求值保留）
                    double den = Fr * Fr + Fi * Fi;
                    int off = B.res_dF_offset[match_r];
                    int cnt = B.res_dF_count[match_r];
                    for (int j_loc = 0; j_loc < cnt; ++j_loc) {
                        int j_glob = off + j_loc;
                        int p = B.d_param_map[j_glob];
                        if (p < 0 || p >= P_r) continue;
                        dln_re[(ABL == 1 || ABL == 4) ? (j_glob & 7) : j_glob] += (dFr[p] * Fr + dFi[p] * Fi) / den;
                        dln_im[(ABL == 1 || ABL == 4) ? (j_glob & 7) : j_glob] += (dFi[p] * Fr - dFr[p] * Fi) / den;
                    }

                    if (B.dbg && event_idx == 0 && sl_idx == 0 && s == 0)
                        printf("[FD] node=%d match=%d R=%d mask=0x%x hasbf=%d type=%d pcnt=%d nFree=%d\n",
                               nodeIdx, match_r, R, B.node_free_daughter_mask,
                               (int)node.has_bf, (int)res.type, res.param_count, B.nFree);
                    if constexpr (ABL != 6) {   // 消融：跳过跨共振项（atan2/扰动），保留 dln 累加
                    // 门控：子粒子不是本块内自由共振态时，这些修正项恒为 0。
                    if ((B.node_free_daughter_mask >> nodeIdx) & 1u) {
                    // 跨共振 q0 项（**模型线形内部**）:
                    // BWR/GS/Flatte 的线形里 γ = g0·(q/q0)^(2L+1)·(m0/m)·Bf²，
                    // q0 = breakup(m0, md1, md2) 依赖"子粒子是另一个自由共振态"的
                    // 质量参数；但 aux 里 md1/md2 是 CVAR_MD1/2（VAR，对参数导数为 0），
                    // 于是 ∂F_this/∂m_child 整项缺失（该子共振态的质量梯度与 θθ
                    // Hessian 因此错）。这里对子质量做两次数值扰动求导（解释器与 JIT
                    // 数值一致），补进该子共振态的 mass 槽位。
                    // 只在"本节点确有自由共振态子粒子"时触发，代价是多两次模型求值。
                    if (res.type != ResModelType::BW && res.type != ResModelType::ONE) {
                        for (int r2 = 0; r2 < R; ++r2) {
                            if (r2 == match_r || B.d_res[r2].param_count <= 0) continue;
                            const bool d1_free = (node.mass[1] <= 0
                                && node.daug1_idx == B.d_res[r2].particle_idx);
                            const bool d2_free = (node.mass[2] <= 0
                                && node.daug2_idx == B.d_res[r2].particle_idx);
                            if (!d1_free && !d2_free) continue;
                            const int off2 = B.res_dF_offset[r2];
                            const int cnt2 = B.res_dF_count[r2];
                            bool slot_free = false;
                            for (int j_loc = 0; j_loc < cnt2; ++j_loc)
                                if (B.d_param_map[off2 + j_loc] == 0) { slot_free = true; break; }
                            if (B.dbg && event_idx == 0 && sl_idx == 0 && s == 0)
                                printf("[FD]   r2=%d d1f=%d d2f=%d off2=%d cnt2=%d slotfree=%d\n",
                                       r2, (int)d1_free, (int)d2_free, off2, cnt2, (int)slot_free);
                            if (!slot_free) continue;

                            const double m_child = d1_free ? md1_q0 : md2_q0;
                            // BWR 闭式：∂lnF/∂q0 已含"传播子经 γ"和"顶点 Bf"两条链，
                            // 一次求值即可，不必 ±h 扰动两次（数值与扰动一致到 h²）
                            if (res.bwr_flag && res.param_count == 2) {
                                double dlq0_r = 0.0, dlq0_i = 0.0;
                                if (used_prop6) {
                                    // 表里只有传播子部分；顶点项依赖本 SL 的 Lvtx=L
                                    dlq0_r = prop_q0r;
                                    dlq0_i = prop_q0i;
                                    if (res.bwr_has_bf != 0)
                                        dlq0_r += dlnBf_dq0(L, prop_q0v, res.bwr_d);
                                } else {
                                    double Fv_r, Fv_i, dFr_v[kCustomMaxParams], dFi_v[kCustomMaxParams], d2r_v[1], d2i_v[1];
                                    double dlq_r = 0.0, dlq_i = 0.0;
                                    bwrSpecEval(rp[0], rp[1], mm, qq, md1_q0, md2_q0,
                                                res.bwr_d, res.bwr_lmin, L,
                                                res.bwr_has_bf != 0,
                                                Fv_r, Fv_i, dFr_v, dFi_v, d2r_v, d2i_v,
                                                /*want_2nd=*/false,
                                                &dlq_r, &dlq_i, &dlq0_r, &dlq0_i);
                                    (void)dlq_r; (void)dlq_i;
                                }
                                const double dq0_dm = breakup_dq_dm(d1_free ? 1 : 2,
                                                                    m0_q0, md1_q0, md2_q0);
                                for (int j_loc = 0; j_loc < cnt2; ++j_loc) {
                                    const int j_glob = off2 + j_loc;
                                    if (B.d_param_map[j_glob] == 0) {
                                        dln_re[(ABL == 1 || ABL == 4) ? (j_glob & 7) : j_glob] += dlq0_r * dq0_dm;
                                        dln_im[(ABL == 1 || ABL == 4) ? (j_glob & 7) : j_glob] += dlq0_i * dq0_dm;
                                    }
                                }
                                continue;      // 跳过数值扰动
                            }
                            const double hh = 1e-6 * (m_child > 0.05 ? m_child : 0.05);
                            const double md1p = md1_q0 + (d1_free ? hh : 0.0);
                            const double md2p = md2_q0 + (d2_free ? hh : 0.0);
                            const double md1m = md1_q0 - (d1_free ? hh : 0.0);
                            const double md2m = md2_q0 - (d2_free ? hh : 0.0);
                            double Fp_r, Fp_i, Fm_r, Fm_i;
                            double dFr2[kCustomMaxParams], dFi2[kCustomMaxParams], d2Fr2[1], d2Fi2[1];
                            // 极角量只有数值扰动路径（Custom/Interp）用；BWR 闭式
                            // 分支已 continue，不必为它付 atan2/sqrt。
                            const double e1_P = pD1.P(), e1_E = pD1.E;
                            const double e1_ct = (e1_P > 0) ? pD1.Pz / e1_P : 0.0;
                            const double e1_phi = atan2(pD1.Py, pD1.Px);
                            const double e2_P = pD2.P(), e2_E = pD2.E;
                            const double e2_ct = (e2_P > 0) ? pD2.Pz / e2_P : 0.0;
                            const double e2_phi = atan2(pD2.Py, pD2.Px);
                            evalCustomAll<false>(aux, (res.use_aux2_grad && res.aux2_size > 0 ? res.aux2_offset : res.aux_offset), mm, qq, q0, L, node.bf_d,
                                md1p, md2p, e1_P, e1_E, e1_ct, e1_phi,
                                e2_P, e2_E, e2_ct, e2_phi,
                                rp, P_r, Fp_r, Fp_i, dFr2, dFi2, d2Fr2, d2Fi2, false);
                            evalCustomAll<false>(aux, (res.use_aux2_grad && res.aux2_size > 0 ? res.aux2_offset : res.aux_offset), mm, qq, q0, L, node.bf_d,
                                md1m, md2m, e1_P, e1_E, e1_ct, e1_phi,
                                e2_P, e2_E, e2_ct, e2_phi,
                                rp, P_r, Fm_r, Fm_i, dFr2, dFi2, d2Fr2, d2Fi2, false);
                            const double dF_dm_re = (Fp_r - Fm_r) / (2.0 * hh);
                            const double dF_dm_im = (Fp_i - Fm_i) / (2.0 * hh);
                            const double lq_re = (dF_dm_re * Fr + dF_dm_im * Fi) / den;
                            const double lq_im = (dF_dm_im * Fr - dF_dm_re * Fi) / den;
                            for (int j_loc = 0; j_loc < cnt2; ++j_loc) {
                                const int j_glob = off2 + j_loc;
                                if (B.d_param_map[j_glob] == 0) {
                                    dln_re[(ABL == 1 || ABL == 4) ? (j_glob & 7) : j_glob] += lq_re;
                                    dln_im[(ABL == 1 || ABL == 4) ? (j_glob & 7) : j_glob] += lq_im;
                                }
                            }
                        }
                    }

                    if (B.dbg && event_idx == 0 && sl_idx == 0 && s == 0 && node.has_bf
                        && res.type != ResModelType::BW)
                        printf("[FD]   enter Bf block node=%d R=%d\n", nodeIdx, R);
                    // 跨共振 Bf 项: 匹配节点 aux 内含的 Bf 因子其 q0 链含共振态子粒子
                    // 质量（CVAR_MD1/2 为 VAR，aux 无该导数）→ 补 ∂lnBf/∂q0·∂q0/∂m
                    // （仅 mass 参数受影响；BW 的 aux 不含 Bf，与 K0 固定路径一致）
                    if (node.has_bf && res.type != ResModelType::BW) {
                        const bool model_q0_term = (res.type != ResModelType::ONE);
                        for (int r = 0; r < R; ++r) {
                            if (B.d_res[r].param_count <= 0) continue;
                            // 该子粒子若是本块内的自由共振态，上面"跨共振 q0 项"已经用
                            // 数值扰动把 ∂F/∂m **整项**（含 aux 里的 Bf 与 γ 的 q0 链）
                            // 补齐了；这里再加 Bf 那一半就重复计数。
                            if (model_q0_term) {
                                bool covered = false;
                                for (int side = 0; side < 2 && !covered; ++side) {
                                    const double dmass = (side == 0) ? node.mass[1] : node.mass[2];
                                    const int didx = (side == 0) ? node.daug1_idx : node.daug2_idx;
                                    if (dmass > 0.0 || didx != B.d_res[r].particle_idx) continue;
                                    const int o2 = B.res_dF_offset[r], c2 = B.res_dF_count[r];
                                    for (int j2 = 0; j2 < c2; ++j2)
                                        if (B.d_param_map[o2 + j2] == 0) { covered = true; break; }
                                }
                                if (covered) continue;
                            }
                            double dq0_dm = 0.0;
                            if (node.mass[1] <= 0 && node.daug1_idx == B.d_res[r].particle_idx)
                                dq0_dm += breakup_dq_dm(1, m0_q0, md1_q0, md2_q0);
                            if (node.mass[2] <= 0 && node.daug2_idx == B.d_res[r].particle_idx)
                                dq0_dm += breakup_dq_dm(2, m0_q0, md1_q0, md2_q0);
                            double dlnO = dlnBf_dq0(L, q0, node.bf_d) * dq0_dm;
                            int off2 = B.res_dF_offset[r];
                            int cnt2 = B.res_dF_count[r];
                            for (int j_loc = 0; j_loc < cnt2; ++j_loc) {
                                int j_glob = off2 + j_loc;
                                if (B.d_param_map[j_glob] == 0) dln_re[(ABL == 1 || ABL == 4) ? (j_glob & 7) : j_glob] += dlnO;
                            }
                        }
                    }

                    }   // node_free_daughter_mask
                    }   // ABL != 6
                    }   // ABL != 5
                    double nr = Ftr * Fr - Fti * Fi;
                    double ni = Ftr * Fi + Fti * Fr;
                    Ftr = nr; Fti = ni;
                } else if (node.has_bf) {
                    double bf = Bf<double>(L, qq, q0, node.bf_d);
                    Ftr *= bf; Fti *= bf;

                    for (int r = 0; r < R; ++r) {
                        if (B.d_res[r].param_count <= 0) continue;
                        double dq0_dm = 0.0;
                        if (node.mass[1] <= 0 && node.daug1_idx == B.d_res[r].particle_idx)
                            dq0_dm += breakup_dq_dm(1, m0_q0, md1_q0, md2_q0);
                        if (node.mass[2] <= 0 && node.daug2_idx == B.d_res[r].particle_idx)
                            dq0_dm += breakup_dq_dm(2, m0_q0, md1_q0, md2_q0);
                        double dlnO = dlnBf_dq0(L, q0, node.bf_d) * dq0_dm;
                        int off = B.res_dF_offset[r];
                        int cnt = B.res_dF_count[r];
                        for (int j_loc = 0; j_loc < cnt; ++j_loc) {
                            int j_glob = off + j_loc;
                            if (B.d_param_map[j_glob] == 0) dln_re[(ABL == 1 || ABL == 4) ? (j_glob & 7) : j_glob] += dlnO;
                        }
                    }
                }
            }

            // 固定节点预算：静态链因子乘进 F_total（dln 不含静态节点，
            // 故 dF = F_total × dln 仍成立）
            if (B.d_static) {
                const double* sp = B.d_static
                    + (((size_t)s * B.nEvents + event_idx) * B.nSL + sl_idx) * 2;
                const double tr = Ftr * sp[0] - Fti * sp[1];
                const double ti = Ftr * sp[1] + Fti * sp[0];
                Ftr = tr; Fti = ti;
            }

            if (B.d_dF_tab) {
                int base = (event_idx * B.nSL + sl_idx) * Nfree
                         + (int)((size_t)s * ((size_t)B.nEvents * B.nSL * Nfree));
                for (int j = 0; j < ((ABL == 2 || ABL == 4) ? 0 : Nfree); ++j) {
                    const int jj = (ABL == 1 || ABL == 4) ? (j & 7) : j;
                    double dtr = Ftr * dln_re[jj] - Fti * dln_im[jj];
                    double dti = Ftr * dln_im[jj] + Fti * dln_re[jj];
                    // dF 存储类型 = Out（同 A; Float 档 float2）
                    reinterpret_cast<OutF*>(B.d_dF_tab)[base + j] = cplxOut<OutF>(dtr, dti);
                }
            }

            for (int k = k0; k < k1; ++k) {
                size_t idx = (size_t)sl_idx * B.nPolar * B.nEvents + event_idx * B.nPolar + k;
                auto sl_amp = slam[idx];
                R_re[k - k0] += sg * (Ftr * sl_amp.real() - Fti * sl_amp.imag());
                R_im[k - k0] += sg * (Ftr * sl_amp.imag() + Fti * sl_amp.real());
            }
        }
    }

    // 输出振幅（分块模式: 只写本 launch 负责的 [k0, k1)）
    for (int k = k0; k < k1; ++k) {
        int idx = sl_idx * B.nPolar * B.nEvents + event_idx * B.nPolar + k;
        if (offset_idx < num_offsets) {
            int nEv_seg = event_offsets[offset_idx + 1] - event_offsets[offset_idx];
            int amp_idx = amp_offsets[offset_idx]
                        + (event_idx - event_offsets[offset_idx]) * n_amplitudes * B.nPolar
                        + k * n_amplitudes + sl_idx + B.site;
            amplitudes[amp_idx] = cplxOut<Out>(R_re[k - k0], R_im[k - k0]);
        }
        (void)idx;
    }
}
// ==== KERNEL END ====
