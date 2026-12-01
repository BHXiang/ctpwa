// include/fit/HessianWorkspace.h — 一次 getHessian 调用期间的临时设备缓冲
//
// 这些缓冲原来散在 FullHessian.cu 里：裸 ctpwaCheckedMalloc + 在后面的某个位置
// cudaFree。问题不是"漏 free"（大部分路径确实 free 了），而是：
//
//   * 谁释放、在哪个设备上释放，要靠调用方维持当前设备；
//   * 中间任何一条提前 return（早退、TORCH_CHECK 抛出）就会漏；
//   * 失败时的错误信息（哪个缓冲、多大、哪张卡）依附在调用点，搬代码就丢。
//
// DevBuffer 已经保证"在哪张卡分配、就在哪张卡释放"。这里把一整套缓冲按用途
// 聚成一个对象，作用域结束自动回收。
//
// 说明：本类**不做跨调用复用**（每次 getHessian 新建）。复用要在 analysis 层做
// ——那是阶段 3 的后半段，需要同时处理"多 analysis 交替调用不互相影响"。
#pragma once

#include <DevBuffer.h>
#include <ComplexType.h>

#include <cstddef>

namespace ctpwa {

class HessianWorkspace {
public:
    explicit HessianWorkspace(int dev = 0) : dev_(dev) {}

    HessianWorkspace(const HessianWorkspace&) = delete;
    HessianWorkspace& operator=(const HessianWorkspace&) = delete;

    int device() const { return dev_; }

    // 全 Hessian 累加区 [(2n+P)²]
    double* hessian(std::size_t n) { hess_.allocate(dev_, n); return hess_.data(); }
    // 混合块 (2·n_amp×P)
    double* mixed(std::size_t n) { mixed_.allocate(dev_, n); return mixed_.data(); }
    // phsp 混合块累加器
    double* phspMixedSum(std::size_t n) { phsp_mixed_sum_.allocate(dev_, n); return phsp_mixed_sum_.data(); }
    double* phspMixedT3(std::size_t n) { phsp_mixed_t3_.allocate(dev_, n); return phsp_mixed_t3_.data(); }
    // phsp 归一化积分：标量 / 梯度 / Hessian
    double* phspI() { phsp_I_.allocate(dev_, 1); return phsp_I_.data(); }
    double* phspGrad(std::size_t n) { phsp_grad_.allocate(dev_, n); return phsp_grad_.data(); }
    double* phspHess(std::size_t n) { phsp_hess_.allocate(dev_, n); return phsp_hess_.data(); }

    // 二次型 matvec：P_vec(n_amp) + 两个标量（phsp_factor 的实部/虚部）
    ctComplex* quadraticVec(std::size_t n) { quad_vec_.allocate(dev_, n); return quad_vec_.data(); }
    ctPhspReal* quadraticReal() { quad_pr_.allocate(dev_, 1); return quad_pr_.data(); }
    ctPhspReal* quadraticImag() { quad_pi_.allocate(dev_, 1); return quad_pi_.data(); }

    // 耦合分支的梯度累加器（2·n_amp）
    double* gradVec(std::size_t n) { grad_vec_.allocate(dev_, n); return grad_vec_.data(); }

    // 约束投影（trans 约束的 id/实部/虚部）
    int* consOids(std::size_t n) { cons_oids_.allocate(dev_, n); return cons_oids_.data(); }
    int* consEids(std::size_t n) { cons_eids_.allocate(dev_, n); return cons_eids_.data(); }
    double* consRe(std::size_t n) { cons_re_.allocate(dev_, n); return cons_re_.data(); }
    double* consIm(std::size_t n) { cons_im_.allocate(dev_, n); return cons_im_.data(); }

    // 显式清空（一般不需要：析构即释放）
    void clear()
    {
        cons_im_.reset(); cons_re_.reset();
        cons_eids_.reset(); cons_oids_.reset();
        quad_pi_.reset(); quad_pr_.reset(); quad_vec_.reset(); grad_vec_.reset();
        phsp_hess_.reset(); phsp_grad_.reset(); phsp_I_.reset();
        phsp_mixed_t3_.reset(); phsp_mixed_sum_.reset();
        mixed_.reset(); hess_.reset();
    }

    std::size_t totalBytes() const
    {
        return hess_.bytes() + mixed_.bytes() + phsp_mixed_sum_.bytes() + phsp_mixed_t3_.bytes()
             + phsp_I_.bytes() + phsp_grad_.bytes() + phsp_hess_.bytes()
             + cons_oids_.bytes() + cons_eids_.bytes() + cons_re_.bytes() + cons_im_.bytes()
             + quad_vec_.bytes() + quad_pr_.bytes() + quad_pi_.bytes() + grad_vec_.bytes();
    }

private:
    int dev_ = 0;
    DevBuffer<double> hess_;
    DevBuffer<double> mixed_;
    DevBuffer<double> phsp_mixed_sum_;
    DevBuffer<double> phsp_mixed_t3_;
    DevBuffer<double> phsp_I_;
    DevBuffer<double> phsp_grad_;
    DevBuffer<double> phsp_hess_;
    DevBuffer<double> grad_vec_;
    DevBuffer<ctComplex> quad_vec_;
    DevBuffer<ctPhspReal> quad_pr_;
    DevBuffer<ctPhspReal> quad_pi_;
    DevBuffer<int> cons_oids_;
    DevBuffer<int> cons_eids_;
    DevBuffer<double> cons_re_;
    DevBuffer<double> cons_im_;
};

}  // namespace ctpwa
