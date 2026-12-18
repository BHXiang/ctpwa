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
#include <MultiGpuStorage.h>
#include <ComplexType.h>
#include <cublas_v2.h>

#include <vector>

namespace ctpwa {

struct FitWorkspace {
    DevBuffer<ctComplex> d_P_vec;
    DevBuffer<ctPhspReal> d_phsp_r;
    DevBuffer<ctPhspReal> d_phsp_i;

    // Phase 2C（P2C.2）：当前已分配字节（P_vec + phsp 标量；只读、无设备调用）。
    std::size_t bytes() const
    {
        return d_P_vec.bytes() + d_phsp_r.bytes() + d_phsp_i.bytes();
    }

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

    // Phase 2C（P2C.2）：本节（单卡）已分配 scratch 字节；cublas handle 为不透明
    // 句柄，不在此计数（见 NLLPersistentWorkspace::totalBytes 注释）。
    std::size_t bytes() const
    {
        return factor_s.bytes() + factor_nll.bytes() + phsp_s.bytes() +
               phsp_sum.bytes() + gradp_s.bytes() + gradp_sum.bytes() +
               double_vr.bytes() + double_vi.bytes() + double_out.bytes() +
               factorf_s.bytes() + factorf_v.bytes() + factorf_g.bytes() +
               factorf_nll.bytes() + phspf_s.bytes() + phspf_v.bytes() +
               phspf_sum.bytes() + gradpf_s.bytes() + gradpf_v.bytes() +
               gradpf_p.bytes() + gradpf_sum.bytes();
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
    MultiGpuStorage<ctComplex> d_P_part;           // 每卡 phsp P 部分和

    DevBuffer<ctComplex> d_grad_global;
    DevBuffer<double> d_grad_res;
    MultiGpuStorage<ctComplex> d_grad_per_gpu;     // data 梯度
    MultiGpuStorage<ctComplex> d_grad_bkg_per_gpu; // bkg 梯度（归并时取 -1）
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

    // ---- Phase 2C（P2C.2）：NLL 持久工作区实际字节报告（只读、幂等、无设备调用）----
    // 范围：
    //   * device_scratch[dev] 的全部 DevBuffer（computeFactorNLL/PhspMean 等 scratch）；
    //   * 持久缓冲：d_S_bufs / d_P_part / d_w_bufs / d_w_bkg_bufs /
    //     d_grad_global / d_grad_res / d_grad_per_gpu / d_grad_bkg_per_gpu；
    //   * MultiGpuStorage 的 reduce 中转缓冲（scratchBytes）计入 total，并按
    //     scratchDevice() 归卡。
    // 不含：phsp_handles / scratch(NLLDeviceScratch) 里的 cublasHandle_t 句柄
    //   （不透明库对象，大小不可知，通常远小于数据缓冲）；torch 张量（extended_vector
    //   等由 NLLFunction 局部持有，不属于 NLLPersistentWorkspace）。
    // 不变量：totalBytes() == sum(totalBytesPerGpu())。
    std::size_t totalBytes() const
    {
        std::size_t out = 0;
        for (const auto& s : device_scratch) out += s.bytes();
        for (const auto& b : d_S_bufs) out += b.bytes();
        out += d_P_part.bytes() + d_P_part.scratchBytes();
        out += d_grad_global.bytes() + d_grad_res.bytes();
        out += d_grad_per_gpu.bytes() + d_grad_per_gpu.scratchBytes();
        out += d_grad_bkg_per_gpu.bytes() + d_grad_bkg_per_gpu.scratchBytes();
        for (const auto& b : d_w_bufs) out += b.bytes();
        for (const auto& b : d_w_bkg_bufs) out += b.bytes();
        return out;
    }

    // 每卡字节（按 DevBuffer::device() / MultiGpuStorage 下标与 scratchDevice()
    // 归属；d_grad_global/d_grad_res 归到其实际分配设备）。容器大小取所有来源的
    // 最大设备号+1；未分配的设备为 0。
    std::vector<std::size_t> totalBytesPerGpu() const
    {
        std::size_t ng = 0;
        auto bump = [&ng](std::size_t n) {
            if (n > ng) ng = n;
        };
        bump(device_scratch.size());
        bump(d_S_bufs.size());
        bump(d_P_part.size());
        bump(d_grad_per_gpu.size());
        bump(d_grad_bkg_per_gpu.size());
        bump(d_w_bufs.size());
        bump(d_w_bkg_bufs.size());
        auto bump_dev = [&](const auto& buf) {
            if (buf.device() >= 0)
                bump(static_cast<std::size_t>(buf.device()) + 1);
        };
        bump_dev(d_grad_global);
        bump_dev(d_grad_res);
        if (ng == 0) return {};
        std::vector<std::size_t> out(ng, 0);
        auto add_at = [&out](std::size_t g, std::size_t bytes) {
            if (g < out.size()) out[g] += bytes;
        };
        for (std::size_t g = 0; g < device_scratch.size(); ++g)
            add_at(g, device_scratch[g].bytes());
        for (std::size_t g = 0; g < d_S_bufs.size(); ++g)
            add_at(g, d_S_bufs[g].bytes());
        {
            const auto per = d_P_part.bytesPerDevice();
            for (std::size_t g = 0; g < per.size(); ++g) add_at(g, per[g]);
            if (d_P_part.scratchDevice() >= 0)
                add_at(static_cast<std::size_t>(d_P_part.scratchDevice()),
                       d_P_part.scratchBytes());
        }
        if (d_grad_global.device() >= 0)
            add_at(static_cast<std::size_t>(d_grad_global.device()),
                   d_grad_global.bytes());
        if (d_grad_res.device() >= 0)
            add_at(static_cast<std::size_t>(d_grad_res.device()),
                   d_grad_res.bytes());
        {
            const auto per = d_grad_per_gpu.bytesPerDevice();
            for (std::size_t g = 0; g < per.size(); ++g) add_at(g, per[g]);
            if (d_grad_per_gpu.scratchDevice() >= 0)
                add_at(static_cast<std::size_t>(d_grad_per_gpu.scratchDevice()),
                       d_grad_per_gpu.scratchBytes());
        }
        {
            const auto per = d_grad_bkg_per_gpu.bytesPerDevice();
            for (std::size_t g = 0; g < per.size(); ++g) add_at(g, per[g]);
            if (d_grad_bkg_per_gpu.scratchDevice() >= 0)
                add_at(static_cast<std::size_t>(d_grad_bkg_per_gpu.scratchDevice()),
                       d_grad_bkg_per_gpu.scratchBytes());
        }
        for (std::size_t g = 0; g < d_w_bufs.size(); ++g)
            add_at(g, d_w_bufs[g].bytes());
        for (std::size_t g = 0; g < d_w_bkg_bufs.size(); ++g)
            add_at(g, d_w_bkg_bufs[g].bytes());
        return out;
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

        d_grad_per_gpu.clear();
        d_grad_bkg_per_gpu.clear();
        d_w_bufs.clear();
        d_w_bkg_bufs.clear();

        ctpwa::ensure_device(0);
        d_grad_global.reset();
        d_grad_res.reset();
        alloc_n = 0;
        ctpwa::ensure_device(saved_dev);
    }
};

}  // namespace ctpwa
