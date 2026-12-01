// include/FitWorkspace.h — NLL 单次 forward 的临时设备工作区
//
// 目前只收纳 d_P_vec 与二次型标量；跨 analysis 复用的静态梯度缓冲仍由原路径管理。
// 这样先把异常路径的手动释放收拢，后续再迁移持久 workspace。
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

// NLL 跨 forward 复用的缓存。对象本身不在析构中调用 CUDA；正常生命周期由
// NLLFunction::releaseWorkspace() 显式结束，避免进程退出时 CUDA runtime 已销毁。
struct NLLPersistentWorkspace {
    std::vector<cublasHandle_t> phsp_handles;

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

    void release()
    {
        int saved_dev = ctpwa::current_device();
        if (saved_dev < 0) return;
        for (std::size_t g = 0; g < phsp_handles.size(); ++g) {
            ctpwa::ensure_device(static_cast<int>(g));
            if (phsp_handles[g]) cublasDestroy(phsp_handles[g]);
        }
        phsp_handles.clear();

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
