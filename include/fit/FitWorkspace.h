// include/FitWorkspace.h — NLL 单次 forward 的临时设备工作区
//
// 这里包含两类东西：
//   * FitWorkspace：一次 forward 内的短生命周期 buffer；
//   * NLLPersistentWorkspace：按 analysis 持有、跨 forward/backward 复用的
//     buffer、cublas handle 与每个 GPU 的 scratch。
// 原先散在 ComputeNLL.cu 里的函数级 static 设备缓存现在全部挂在
// NLLDeviceScratch 上，随 analysis 创建/释放，不再进程级共享。
#pragma once

#include <DevBuffer.h>
#include <ComplexType.h>
#include <cublas_v2.h>

#include <vector>

namespace ctpwa {

struct FitWorkspace {
    DevBuffer<ctComplex> d_P_vec;
    DevBuffer<ctPhspReal> d_phsp_r;
    DevBuffer<ctPhspReal> d_phsp_i;

    void clear()
    {
        d_phsp_i.reset();
        d_phsp_r.reset();
        d_P_vec.reset();
    }
};

// 每个 GPU 一份的低层 NLL kernel scratch。原来这些指针是 ComputeNLL.cu
// 里 7 组函数级 static vector（按 dev 索引）；两个 analysis 交替或销毁后
// 无法释放。现在由 analysis 持有一份 NLLPersistentWorkspace 来管理。
struct NLLDeviceScratch {
    // computeFactorNLL (double)
    DevBuffer<ctComplex> factor_s;
    DevBuffer<double> factor_nll;
    cublasHandle_t factor_handle = nullptr;
    int factor_nchunks = 0;

    // computePhspMeanSum / computePhspMeanSumAndGradP (double)
    DevBuffer<ctComplex> phsp_s;
    DevBuffer<double> phsp_sum;
    cublasHandle_t phsp_handle = nullptr;
    DevBuffer<ctComplex> gradp_s;
    DevBuffer<double> gradp_sum;
    cublasHandle_t gradp_handle = nullptr;

    // computeDoublePhspSum
    DevBuffer<double> double_vr;
    DevBuffer<double> double_vi;
    DevBuffer<double> double_out;

    // computeFactorNLLF (float2 A)
    DevBuffer<float2> factorf_s;
    DevBuffer<float2> factorf_v;
    DevBuffer<float2> factorf_g;
    DevBuffer<double> factorf_nll;
    cublasHandle_t factorf_handle = nullptr;

    // computePhspMeanSumF / computePhspMeanSumAndGradPF (float2 A)
    DevBuffer<float2> phspf_s;
    DevBuffer<float2> phspf_v;
    DevBuffer<double> phspf_sum;
    cublasHandle_t phspf_handle = nullptr;
    DevBuffer<float2> gradpf_s;
    DevBuffer<float2> gradpf_v;
    DevBuffer<float2> gradpf_p;
    DevBuffer<double> gradpf_sum;
    cublasHandle_t gradpf_handle = nullptr;

    // 调用方先 ensure_device(dev)，本函数只销毁 handle 并清空 buffer。
    void release()
    {
        auto drop = [](cublasHandle_t& h) {
            if (h) { cublasDestroy(h); h = nullptr; }
        };
        drop(factor_handle);
        drop(phsp_handle);
        drop(gradp_handle);
        drop(factorf_handle);
        drop(phspf_handle);
        drop(gradpf_handle);

        factor_s.reset(); factor_nll.reset();
        phsp_s.reset(); phsp_sum.reset();
        gradp_s.reset(); gradp_sum.reset();
        double_vr.reset(); double_vi.reset(); double_out.reset();
        factorf_s.reset(); factorf_v.reset(); factorf_g.reset(); factorf_nll.reset();
        phspf_s.reset(); phspf_v.reset(); phspf_sum.reset();
        gradpf_s.reset(); gradpf_v.reset(); gradpf_p.reset(); gradpf_sum.reset();
        factor_nchunks = 0;
    }
};

// NLL 跨 forward 复用的缓存。对象本身不在析构中调用 CUDA；正常生命周期由
// analysis::release() 调 NLLPersistentWorkspace::release() 显式结束，
// 避免进程退出时 CUDA runtime 已销毁。
struct NLLPersistentWorkspace {
    std::vector<cublasHandle_t> phsp_handles;
    std::vector<NLLDeviceScratch> device_scratch;

    // 持久缓冲（跨 forward/backward 复用 —— 拟合内循环里**不能**每次重新分配）。
    // DevBuffer 的 allocate() 是"重置 + 新分配"，所以复用判断要用 size()：
    //   if (buf.size() < n) buf.allocate(dev, n);   // 只在变大时分配
    // 这保住了原来 dX_alloc_sz 的"够用就不动"语义。
    std::vector<DevBuffer<ctComplex>> d_S_bufs;    // 每卡 S 缓冲（θ 段 CGEMV）
    std::vector<DevBuffer<ctComplex>> d_P_part;    // 每卡 phsp P 部分和
    DevBuffer<ctComplex> d_P_peer;                 // 对端归并缓冲

    DevBuffer<ctComplex> d_grad_global;
    DevBuffer<ctComplex> d_grad_buf;
    DevBuffer<double> d_grad_res;
    std::vector<DevBuffer<ctComplex>> d_grad_per_gpu;
    std::vector<DevBuffer<ctComplex>> d_w_bufs;
    std::vector<DevBuffer<ctComplex>> d_w_bkg_bufs;
    int alloc_n = 0;

    NLLDeviceScratch& scratch(int dev)
    {
        if (dev < 0) dev = 0;
        if ((int)device_scratch.size() <= dev)
            device_scratch.resize((size_t)dev + 1);
        return device_scratch[(size_t)dev];
    }

    void release()
    {
        int saved_dev = ctpwa::current_device();
        if (saved_dev < 0) return;
        for (std::size_t g = 0; g < phsp_handles.size(); ++g) {
            ctpwa::ensure_device(static_cast<int>(g));
            if (phsp_handles[g]) cublasDestroy(phsp_handles[g]);
        }
        phsp_handles.clear();

        for (std::size_t g = 0; g < device_scratch.size(); ++g) {
            ctpwa::ensure_device(static_cast<int>(g));
            device_scratch[g].release();
        }
        device_scratch.clear();

        // DevBuffer 在自己的设备上释放，不需要调用方切设备
        d_S_bufs.clear();
        d_P_part.clear();
        d_P_peer.reset();

        d_grad_per_gpu.clear();
        d_w_bufs.clear();
        d_w_bkg_bufs.clear();

        ctpwa::ensure_device(0);
        d_grad_global.reset();
        d_grad_buf.reset();
        d_grad_res.reset();
        alloc_n = 0;
        ctpwa::ensure_device(saved_dev);
    }
};

}  // namespace ctpwa
