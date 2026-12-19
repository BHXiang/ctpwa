// tests/cpu_backend/test_fit_workspace_bytes.cpp — Phase 2C 实际内存报告/工作区字节单测
//
// 覆盖（纯 host / CPU 后端，无 torch 运行库、无 CUDA、无 GPU）：
//   [1] HessianWorkspace：分配、容量复用、totalBytes 单调、breakdown 求和、
//       peakBytes 口径、clear 归零；
//   [2] OutputWorkspace：ampUpcast/chunkTotal/chunkPartial/chunkInterf 字节、
//       bytes()/breakdown()/peakBytes()、复用不重复分配、writeResultWindowEvents
//       的 CTPWA_WR_BATCH/env 优先级与查询失败时降级静态上限；
//   [3] FitWorkspace：bytes()/clear()；
//   [4] NLLDeviceScratch::bytes() 与 NLLPersistentWorkspace::totalBytes()/
//       totalBytesPerGpu()（含 device_scratch、d_S_bufs、MultiGpuStorage、
//       d_grad_global/d_grad_res 按实际设备归属、reduce scratch 归卡、
//       totalBytes()==sum(totalBytesPerGpu()) 不变量、release() 归零）；
//   [5] MultiGpuStorage peer 原语迁移（Phase 2C P2C.3）：broadcast_from_pointer /
//       reduce_sum_to / reduce_scaled_to（peer_copy + 持久 reduce scratch + 本地
//       add；不逐次 malloc）/ multi_gpu_add_peer 的数值语义；
//   [6] AmpCasDecay/AmpCalc 的报告接口由 amp_cache_bytes 相关测试/分析侧集成覆盖；
//       Hessian 瞬态峰值报告辅助 reportTransientPeak（max 累计/扩容/nullptr）、
//       CPU hessianFastPathEnabled 默认语义；本文件只验证 Fit 工作区与
//       MultiGpuStorage（无需模型/数据文件）。
//
// 构建/运行：见 tests/cpu_backend/build_and_run.sh 中 test_fit_workspace_bytes
// target（g++ -std=c++17 -O2 -fopenmp -DCTPWA_BACKEND_CPU -DCTPWA_DOUBLE_COMPLEX，
// 包含 torch 头路径，链接 Backend.cpp/AllocLedger.cu/OutputWorkspace.cu）。

#include "Backend.h"
#include "DevBuffer.h"
#include "FitWorkspace.h"
#include "HessianContrib.h"
#include "HessianWorkspace.h"
#include "MultiGpuStorage.h"
#include "OutputWorkspace.h"

#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static int g_failures = 0;
static int g_checks = 0;

#define B_CHECK(cond)                                                          \
    do {                                                                     \
        ++g_checks;                                                          \
        if (!(cond)) {                                                       \
            std::printf("  [FAIL] %s:%d  %s\n", __FILE__, __LINE__, #cond);  \
            ++g_failures;                                                    \
        }                                                                    \
    } while (0)

#define B_CHECK_EQ(a, b)                                                       \
    do {                                                                     \
        ++g_checks;                                                          \
        const unsigned long long _a = (unsigned long long)(a);               \
        const unsigned long long _b = (unsigned long long)(b);               \
        if (_a != _b) {                                                      \
            std::printf("  [FAIL] %s:%d  %s=%llu != %s=%llu\n", __FILE__,    \
                        __LINE__, #a, _a, #b, _b);                           \
            ++g_failures;                                                    \
        }                                                                    \
    } while (0)

#define B_CHECK_NEAR(a, b, tol)                                                \
    do {                                                                     \
        ++g_checks;                                                          \
        const double _a = (double)(a), _b = (double)(b);                     \
        if (!(std::fabs(_a - _b) <= (tol))) {                                \
            std::printf("  [FAIL] %s:%d  %s=%.17g != %s=%.17g\n", __FILE__,  \
                        __LINE__, #a, _a, #b, _b);                           \
            ++g_failures;                                                    \
        }                                                                    \
    } while (0)

// ---------------------------------------------------------------------------
// [1] HessianWorkspace
// ---------------------------------------------------------------------------
static void test_hessian_workspace()
{
    std::printf("[1] HessianWorkspace bytes / reuse / clear\n");
    ctpwa::HessianWorkspace ws(0);
    B_CHECK_EQ(ws.totalBytes(), 0u);
    B_CHECK_EQ(ws.peakBytes(), 0u);
    B_CHECK_EQ(ws.breakdown().total(), 0u);

    // 全部缓冲各分配一次；元素类型/大小见 HessianWorkspace.h。
    ws.hessian(16);        // 16 * 8 = 128
    ws.mixed(8);           // 8 * 8 = 64
    ws.phspMixedSum(8);    // 64
    ws.phspMixedT3(4);     // 32
    ws.phspI();            // 1 * 8 = 8
    ws.phspGrad(4);        // 32
    ws.phspHess(16);       // 128
    ws.quadraticVec(4);    // 4 * 16 = 64
    ws.quadraticReal();    // ctPhspReal=double 1*8 = 8
    ws.quadraticImag();    // 8
    ws.gradVec(8);         // 64
    ws.consOids(4);        // 16
    ws.consEids(4);        // 16
    ws.consRe(4);          // 32
    ws.consIm(4);          // 32
    const std::size_t expect = 128 + 64 + 64 + 32 + 8 + 32 + 128 + 64 + 8 + 8 +
                               64 + 16 + 16 + 32 + 32;
    B_CHECK_EQ(ws.totalBytes(), expect);
    B_CHECK_EQ(ws.peakBytes(), expect);
    B_CHECK_EQ(ws.breakdown().total(), expect);
    B_CHECK_EQ(ws.breakdown().hessian, 128u);
    B_CHECK_EQ(ws.breakdown().mixed, 64u);
    B_CHECK_EQ(ws.breakdown().phsp_I, 8u);
    B_CHECK_EQ(ws.breakdown().cons_ids, 32u);
    B_CHECK_EQ(ws.breakdown().cons_vals, 64u);
    B_CHECK_EQ(ws.breakdown().quadratic, 80u);
    B_CHECK_EQ(ws.breakdown().grad_vec, 64u);

    // 容量复用：再次以更小 n 调用不改变已分配字节。
    ws.hessian(4);
    ws.phspHess(2);
    ws.consRe(1);
    B_CHECK_EQ(ws.totalBytes(), expect);
    B_CHECK_EQ(ws.peakBytes(), expect);

    // 扩容：单调增加。
    ws.mixed(10);   // 80 > 64
    B_CHECK_EQ(ws.totalBytes(), expect + 16);
    B_CHECK_EQ(ws.peakBytes(), expect + 16);
    B_CHECK_EQ(ws.breakdown().total(), ws.totalBytes());

    ws.clear();
    B_CHECK_EQ(ws.totalBytes(), 0u);
    B_CHECK_EQ(ws.peakBytes(), 0u);
    B_CHECK_EQ(ws.breakdown().total(), 0u);
}

// ---------------------------------------------------------------------------
// [2] OutputWorkspace + writeResultWindowEvents
// ---------------------------------------------------------------------------
static void test_output_workspace()
{
    std::printf("[2] OutputWorkspace bytes / window query\n");
    ctpwa::OutputWorkspace ws(0);
    B_CHECK_EQ(ws.bytes(), 0u);
    B_CHECK_EQ(ws.peakBytes(), 0u);

    ws.ampUpcast(10);     // 10 * 16 = 160
    ws.chunkTotal(5);     // 5 * 8 = 40
    ws.chunkPartial(8);   // 8 * 8 = 64
    ws.chunkInterf(3);    // 3 * 8 = 24
    B_CHECK_EQ(ws.bytes(), 288u);
    B_CHECK_EQ(ws.peakBytes(), 288u);
    B_CHECK_EQ(ws.breakdown().total(), 288u);
    B_CHECK_EQ(ws.breakdown().amp_upcast, 160u);
    B_CHECK_EQ(ws.breakdown().chunk_total, 40u);
    B_CHECK_EQ(ws.breakdown().chunk_partial, 64u);
    B_CHECK_EQ(ws.breakdown().chunk_interf, 24u);

    // 复用：更小尺寸不缩容。
    ws.ampUpcast(2);
    ws.chunkTotal(1);
    B_CHECK_EQ(ws.bytes(), 288u);
    // 扩容：只增不减。
    ws.chunkTotal(100);   // 800
    B_CHECK_EQ(ws.bytes(), 288u - 40u + 800u);
    B_CHECK_EQ(ws.breakdown().total(), ws.bytes());
    B_CHECK_EQ(ws.peakBytes(), ws.bytes());

    // writeResultWindowEvents：env 优先；CPU 查询成功但 free/4 通常 > 200MB，
    // 静态 cap=100000 生效；查询失败（CPU 伪设备 1）降级静态上限（不回退 total）。
    unsetenv("CTPWA_WR_BATCH");
    unsetenv("CTPWA_PROF");
    const int cap_default = ctpwa::writeResultWindowEvents(0, 1000, 2);
    B_CHECK(cap_default >= 2000 && cap_default <= 100000);
    setenv("CTPWA_WR_BATCH", "1234", 1);
    B_CHECK_EQ(ctpwa::writeResultWindowEvents(0, 1000, 2), 1234);
    unsetenv("CTPWA_WR_BATCH");

    // dev=1 在 CPU 上 query_device_memory 失败 → 显式降级到静态上限，不读取 total。
    const int cap_bad_dev = ctpwa::writeResultWindowEvents(1, 1000, 2);
    B_CHECK_EQ(cap_bad_dev, 100000);
}

// ---------------------------------------------------------------------------
// [3] FitWorkspace
// ---------------------------------------------------------------------------
static void test_fit_workspace()
{
    std::printf("[3] FitWorkspace bytes\n");
    ctpwa::FitWorkspace ws;
    B_CHECK_EQ(ws.bytes(), 0u);
    ws.d_P_vec.allocate(0, 10);       // 10 * 16 = 160
    ws.d_phsp_r.allocate(0, 1);       // 8
    ws.d_phsp_i.allocate(0, 1);       // 8
    B_CHECK_EQ(ws.bytes(), 176u);
    ws.clear();
    B_CHECK_EQ(ws.bytes(), 0u);
}

// ---------------------------------------------------------------------------
// [4] NLLPersistentWorkspace
// ---------------------------------------------------------------------------
static void test_nll_workspace()
{
    std::printf("[4] NLLPersistentWorkspace totalBytes / per-GPU attribution\n");
    // device 1 用 DevBuffer::view 包装宿主数组（验证多卡归属与归约 scratch 归卡，
    // 不触发 CPU 伪设备分配告警；view 不拥有内存，数组寿命覆盖整个测试段）。
    std::vector<double> aux_double_out(7, 0.0);
    std::vector<ctComplex> aux_s1(5, ctMake(0.0, 0.0));
    std::vector<ctComplex> aux_w1(4, ctMake(0.0, 0.0));
    std::vector<ctComplex> aux_wb1(2, ctMake(0.0, 0.0));
    std::vector<ctComplex> aux_pp0(30, ctMake(0.0, 0.0));
    std::vector<ctComplex> aux_pp1(30, ctMake(0.0, 0.0));
    std::vector<ctComplex> aux_gp0(12, ctMake(0.0, 0.0));
    std::vector<ctComplex> aux_gp1(12, ctMake(0.0, 0.0));
    std::vector<ctComplex> aux_gb0(6, ctMake(0.0, 0.0));
    std::vector<ctComplex> aux_gb1(6, ctMake(0.0, 0.0));

    ctpwa::NLLPersistentWorkspace ws;
    B_CHECK_EQ(ws.totalBytes(), 0u);
    B_CHECK(ws.totalBytesPerGpu().empty());

    // device_scratch[0]：两个缓冲。
    ws.scratch(0).factor_s.allocate(0, 100);        // 100 * 16 = 1600
    ws.scratch(0).factor_nll.allocate(0, 50);       // 50 * 8 = 400
    ws.scratch(0).factorf_s.allocate(0, 10);        // 10 * 8 = 80 (float2)
    B_CHECK_EQ(ws.scratch(0).bytes(), 2080u);
    // device_scratch[1]：一个 view 缓冲（7 * 8 = 56）。
    ws.scratch(1).double_out =
        ctpwa::DevBuffer<double>::view(1, aux_double_out.data(), 7);
    B_CHECK_EQ(ws.scratch(1).bytes(), 56u);

    // 持久缓冲：d_S_bufs / d_w_bufs 按 gpu 下标；d_P_part/d_grad_* 为 MultiGpuStorage。
    ws.d_S_bufs.resize(2);
    ws.d_S_bufs[0].allocate(0, 20);                 // 20 * 16 = 320
    ws.d_S_bufs[1] =
        ctpwa::DevBuffer<ctComplex>::view(1, aux_s1.data(), 5);  // 80
    ws.d_P_part.set_views({aux_pp0.data(), aux_pp1.data()}, {30, 30});
    ws.d_grad_global.allocate(0, 40);               // 40 * 16 = 640 (primary_dev=0)
    ws.d_grad_res.allocate(0, 8);                   // 8 * 8 = 64
    ws.d_grad_per_gpu.set_views({aux_gp0.data(), aux_gp1.data()}, {12, 12});
    ws.d_grad_bkg_per_gpu.set_views({aux_gb0.data(), aux_gb1.data()}, {6, 6});
    ws.d_w_bufs.resize(2);
    ws.d_w_bufs[0].allocate(0, 9);                  // 9 * 16 = 144
    ws.d_w_bufs[1] =
        ctpwa::DevBuffer<ctComplex>::view(1, aux_w1.data(), 4);  // 64
    ws.d_w_bkg_bufs.resize(2);
    ws.d_w_bkg_bufs[0].allocate(0, 3);              // 3 * 16 = 48
    ws.d_w_bkg_bufs[1] =
        ctpwa::DevBuffer<ctComplex>::view(1, aux_wb1.data(), 2);  // 32

    // 触发跨卡归约，产生 3 个 MultiGpuStorage 的 reduce 中转缓冲
    //（dst_dev=0；按容量复用）：d_P_part(30×16B) + d_grad_per_gpu(12×16B)
    // + d_grad_bkg_per_gpu(6×16B) —— 三者 scratch 全部归 primary(0)。
    // 这正是 FitExecutionPlan nll_workspace 在 primary 且 n_gpus>1 时
    // +3*n_amp*16 的实际报告口径。
    std::vector<ctComplex> dst(30, ctMake(0.0, 0.0));
    ws.d_P_part.reduce_scaled_to(0, dst.data(), 30, ctMake(0.5, 1.0));
    const std::size_t p_scratch = ws.d_P_part.scratchBytes();
    B_CHECK_EQ(p_scratch, 30u * sizeof(ctComplex));
    B_CHECK_EQ(ws.d_P_part.scratchDevice(), 0);
    std::vector<ctComplex> dst_g(12, ctMake(0.0, 0.0));
    std::vector<ctComplex> dst_gb(6, ctMake(0.0, 0.0));
    ws.d_grad_per_gpu.reduce_sum_to(0, dst_g.data(), 12);
    ws.d_grad_bkg_per_gpu.reduce_scaled_to(0, dst_gb.data(), 6, ctMake(-1.0, 0.0));
    const std::size_t gp_scratch = ws.d_grad_per_gpu.scratchBytes();
    const std::size_t gb_scratch = ws.d_grad_bkg_per_gpu.scratchBytes();
    B_CHECK_EQ(gp_scratch, 12u * sizeof(ctComplex));
    B_CHECK_EQ(gb_scratch, 6u * sizeof(ctComplex));
    B_CHECK_EQ(ws.d_grad_per_gpu.scratchDevice(), 0);
    B_CHECK_EQ(ws.d_grad_bkg_per_gpu.scratchDevice(), 0);

    const std::size_t per0 = 2080 + 320 + 480 + 640 + 64 + 192 + 96 + 144 + 48 +
                             p_scratch + gp_scratch + gb_scratch;
    const std::size_t per1 = 56 + 80 + 480 + 192 + 96 + 64 + 32;

    auto per = ws.totalBytesPerGpu();
    B_CHECK_EQ(per.size(), 2u);
    if (per.size() == 2) {
        B_CHECK_EQ(per[0], per0);
        B_CHECK_EQ(per[1], per1);
    }
    B_CHECK_EQ(ws.totalBytes(), per0 + per1);
    {
        std::size_t sum = 0;
        for (auto v : per) sum += v;
        B_CHECK_EQ(sum, ws.totalBytes());
    }

    ws.release();
    B_CHECK_EQ(ws.totalBytes(), 0u);
    B_CHECK(ws.totalBytesPerGpu().empty());
}

// ---------------------------------------------------------------------------
// [5] MultiGpuStorage peer primitives migration
// ---------------------------------------------------------------------------
static void test_multigpu_peer()
{
    std::printf("[5] MultiGpuStorage peer_copy / peer_reduce_sum paths\n");
    // 两卡数据用非 owning view 包装宿主数组：CPU 后端同一地址空间，跨卡路径仍
    // 走 peer_copy 原语 + 持久 scratch 本地加，语义等价且不触发伪设备分配告警。
    std::vector<double> a0(4, 0.0), a1(4, 0.0);
    ctpwa::MultiGpuStorage<double> s;
    s.set_views({a0.data(), a1.data()}, {4, 4});

    // broadcast_from_pointer：dev0 -> 所有卡。
    std::vector<double> src = {1.0, 2.0, 3.0, 4.0};
    s.broadcast_from_pointer(0, src.data(), 4);
    for (std::size_t g = 0; g < 2; ++g) {
        for (int i = 0; i < 4; ++i) {
            B_CHECK_NEAR(s[g][i], src[i], 1e-15);
        }
    }

    // reduce_sum_to：dst = Σ 各卡。
    double out[4] = {0.0, 0.0, 0.0, 0.0};
    s.reduce_sum_to(0, out, 4);
    for (int i = 0; i < 4; ++i) B_CHECK_NEAR(out[i], 2.0 * src[i], 1e-15);

    // reduce_scaled_to 实数 alpha：peer_copy 到持久 scratch 后本地乘加。
    double out2[4] = {0.0, 0.0, 0.0, 0.0};
    s.reduce_scaled_to(0, out2, 4, 0.5);
    for (int i = 0; i < 4; ++i) B_CHECK_NEAR(out2[i], src[i], 1e-15);
    B_CHECK_EQ(s.scratchBytes(), 4u * sizeof(double));

    // 另一个存储独立分配 reduce scratch。
    std::vector<double> b0(4, 0.0), b1(4, 0.0);
    ctpwa::MultiGpuStorage<double> s2;
    s2.set_views({b0.data(), b1.data()}, {4, 4});
    s2.broadcast_from_pointer(0, src.data(), 4);
    double out3[4] = {1.0, 1.0, 1.0, 1.0};
    s2.reduce_scaled_to(0, out3, 4, -2.0);
    for (int i = 0; i < 4; ++i)
        B_CHECK_NEAR(out3[i], 1.0 - 4.0 * src[i], 1e-14);

    // multi_gpu_add_peer：src(dev1) += 到 dst(dev0)，alpha=1.0（调用方 scratch）。
    ctpwa::DevBuffer<double> scratch(0, 4);
    ctpwa::DevBuffer<double> dst(0, 4);
    double d0[4] = {10.0, 20.0, 30.0, 40.0};
    std::memcpy(dst.data(), d0, sizeof(d0));
    for (int i = 0; i < 4; ++i) s[1][i] = src[i] * 2.0;
    ctpwa::multi_gpu_add_peer<double>(1, s[1], 0, dst.data(), 4, 1.0, scratch);
    for (int i = 0; i < 4; ++i)
        B_CHECK_NEAR(dst.data()[i], d0[i] + 2.0 * src[i], 1e-15);

    // 复数存储：复数 alpha 走 peer_copy+scratch 本地乘加路径。
    std::vector<ctComplex> c0(3, ctMake(0.0, 0.0)), c1(3, ctMake(0.0, 0.0));
    ctpwa::MultiGpuStorage<ctComplex> cs;
    cs.set_views({c0.data(), c1.data()}, {3, 3});
    const ctComplex alpha = ctMake(0.0, 2.0);   // 纯虚 alpha
    for (int i = 0; i < 3; ++i) {
        cs[0][i] = ctMake(1.0, 2.0);
        cs[1][i] = ctMake(3.0, -1.0);
    }
    ctComplex cbuf[3] = {ctMake(1.0, 1.0), ctMake(1.0, 1.0), ctMake(1.0, 1.0)};
    cs.reduce_scaled_to(0, cbuf, 3, alpha);
    // cbuf += i*2 * (cs[0] + cs[1]) = i*2*(4 + i) = -2 + 8i
    for (int i = 0; i < 3; ++i) {
        B_CHECK_NEAR(cbuf[i].x, 1.0 - 2.0, 1e-15);
        B_CHECK_NEAR(cbuf[i].y, 1.0 + 8.0, 1e-15);
    }
    B_CHECK_EQ(cs.scratchBytes(), 3u * sizeof(ctComplex));

    // 实数 alpha 的复数归约同样走 peer_copy+scratch（按容量复用）。
    std::vector<ctComplex> c2_0(2, ctMake(0.0, 0.0)), c2_1(2, ctMake(0.0, 0.0));
    ctpwa::MultiGpuStorage<ctComplex> cs2;
    cs2.set_views({c2_0.data(), c2_1.data()}, {2, 2});
    for (int i = 0; i < 2; ++i) {
        cs2[0][i] = ctMake(1.0, 0.0);
        cs2[1][i] = ctMake(2.0, 0.0);
    }
    ctComplex cbuf2[2] = {ctMake(0.0, 0.0), ctMake(0.0, 0.0)};
    cs2.reduce_scaled_to(0, cbuf2, 2, ctMake(3.0, 0.0));
    for (int i = 0; i < 2; ++i) {
        B_CHECK_NEAR(cbuf2[i].x, 9.0, 1e-14);
        B_CHECK_NEAR(cbuf2[i].y, 0.0, 1e-14);
    }
    B_CHECK_EQ(cs2.scratchBytes(), 2u * sizeof(ctComplex));

    // 单卡存储 reduce 不需要中转 scratch（need_scratch=false）→ 0 字节；
    // 对应计划中 primary&&n_gpus>1 才加 reduce scratch 的条件。
    std::vector<double> solo(4, 2.0);
    ctpwa::MultiGpuStorage<double> single;
    single.set_views({solo.data()}, {4});
    double out_solo[4] = {0.0, 0.0, 0.0, 0.0};
    single.reduce_sum_to(0, out_solo, 4);
    for (int i = 0; i < 4; ++i) B_CHECK_NEAR(out_solo[i], 2.0, 1e-15);
    B_CHECK_EQ(single.scratchBytes(), 0u);
}

// ---------------------------------------------------------------------------
// [6] Hessian 瞬态峰值报告辅助（Phase 2C 复审加固）
// ---------------------------------------------------------------------------
static void test_hessian_transient_report()
{
    std::printf("[6] Hessian transient peak reporting helpers\n");
    // reportTransientPeak：max 累计、按需扩容、nullptr 无操作（与 FullHessian/
    // CouplingHessian/AmpCalc::computeUnifiedHessian 的报告口径一致）。
    std::vector<std::size_t> peak;
    ctpwa::reportTransientPeak(&peak, 1, 100);
    B_CHECK_EQ(peak.size(), 2u);
    if (peak.size() == 2) {
        B_CHECK_EQ(peak[0], 0u);
        B_CHECK_EQ(peak[1], 100u);
    }
    ctpwa::reportTransientPeak(&peak, 1, 50);   // 较小值不覆盖高水位
    if (peak.size() == 2) B_CHECK_EQ(peak[1], 100u);
    ctpwa::reportTransientPeak(&peak, 0, 4096);
    if (peak.size() == 2) B_CHECK_EQ(peak[0], 4096u);
    ctpwa::reportTransientPeak(nullptr, 0, 123456);  // 未请求报告时无操作
    ctpwa::reportTransientPeak(&peak, -1, 123456);   // 非法 gpu 忽略
    if (peak.size() == 2) B_CHECK_EQ(peak[1], 100u);

    // 预置尺寸（analysis 预分配 n_gpus 个 0）下同样 max 累计。
    std::vector<std::size_t> pre(2, 7);
    ctpwa::reportTransientPeak(&pre, 0, 3);
    ctpwa::reportTransientPeak(&pre, 1, 9);
    B_CHECK_EQ(pre[0], 7u);
    B_CHECK_EQ(pre[1], 9u);

    // CPU 后端 hessianFastPathEnabled 恒 true（即便 CTPWA_HESS_FAST=0 只告警）；
    // 仅作为计划构建期兼容默认，执行路径已改用 ctx.hessian_fast（冻结值）。
    setenv("CTPWA_HESS_FAST", "0", 1);
    B_CHECK(ctpwa::hessianFastPathEnabled());
    unsetenv("CTPWA_HESS_FAST");
    B_CHECK(ctpwa::hessianFastPathEnabled());
}

int main()
{
    std::printf("[test_fit_workspace_bytes] backend=%s\n", ctpwa::backend_name());
    test_hessian_workspace();
    test_output_workspace();
    test_fit_workspace();
    test_nll_workspace();
    test_multigpu_peer();
    test_hessian_transient_report();

    if (g_failures == 0) {
        std::printf("\n[test_fit_workspace_bytes] all %d checks passed\n", g_checks);
        return 0;
    }
    std::printf("\n[test_fit_workspace_bytes] %d/%d checks FAILED\n", g_failures,
                g_checks);
    return 1;
}
