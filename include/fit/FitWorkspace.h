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
    std::vector<ctComplex*> d_S_bufs;
    std::vector<int> dS_alloc_sz;
    std::vector<ctComplex*> d_P_part;
    std::vector<int> d_P_part_sz;
    ctComplex* d_P_peer = nullptr;
    int d_P_peer_sz = 0;

    ctComplex* d_grad_global = nullptr;
    ctComplex* d_grad_buf = nullptr;
    double* d_grad_res = nullptr;
    int grad_res_sz = 0;
    std::vector<ctComplex*> d_grad_per_gpu;
    std::vector<ctComplex*> d_w_bufs;
    std::vector<ctComplex*> d_w_bkg_bufs;
    std::vector<int> w_buf_sizes;
    std::vector<int> w_bkg_buf_sizes;
    int alloc_n = 0;

    static void freePtr(ctComplex*& p)
    {
        if (p) ctpwa::dealloc(p);
        p = nullptr;
    }

    static void freeDoublePtr(double*& p)
    {
        if (p) ctpwa::dealloc(p);
        p = nullptr;
    }

    static void freePerGpu(std::vector<ctComplex*>& ptrs)
    {
        for (std::size_t g = 0; g < ptrs.size(); ++g) {
            ctpwa::ensure_device(static_cast<int>(g));
            freePtr(ptrs[g]);
        }
        ptrs.clear();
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

        freePerGpu(d_S_bufs);
        dS_alloc_sz.clear();
        freePerGpu(d_P_part);
        d_P_part_sz.clear();
        freePerGpu(d_grad_per_gpu);
        freePerGpu(d_w_bufs);
        freePerGpu(d_w_bkg_bufs);
        w_buf_sizes.clear();
        w_bkg_buf_sizes.clear();

        ctpwa::ensure_device(0);
        freePtr(d_P_peer);
        d_P_peer_sz = 0;
        freePtr(d_grad_global);
        freePtr(d_grad_buf);
        freeDoublePtr(d_grad_res);
        grad_res_sz = 0;
        alloc_n = 0;
        ctpwa::ensure_device(saved_dev);
    }
};

}  // namespace ctpwa
