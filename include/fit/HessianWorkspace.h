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
// 说明：本类按"容量够了就复用"管理缓冲；analysis 持有一份实例，因此可在
// 多次 getHessian 之间复用（多 analysis 仍各自独立）。每次调用只保证
// [0, n) 范围被调用方初始化/覆盖，超出本次 n 的旧内容不读取。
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
    double* hessian(std::size_t n) { return ensure(hess_, n); }
    // 混合块 (2·n_amp×P)
    double* mixed(std::size_t n) { return ensure(mixed_, n); }
    // phsp 混合块累加器
    double* phspMixedSum(std::size_t n) { return ensure(phsp_mixed_sum_, n); }
    double* phspMixedT3(std::size_t n) { return ensure(phsp_mixed_t3_, n); }
    // phsp 归一化积分：标量 / 梯度 / Hessian
    double* phspI() { return ensure(phsp_I_, 1); }
    double* phspGrad(std::size_t n) { return ensure(phsp_grad_, n); }
    double* phspHess(std::size_t n) { return ensure(phsp_hess_, n); }

    // 二次型 matvec：P_vec(n_amp) + 两个标量（phsp_factor 的实部/虚部）
    ctComplex* quadraticVec(std::size_t n) { return ensure(quad_vec_, n); }
    ctPhspReal* quadraticReal() { return ensure(quad_pr_, 1); }
    ctPhspReal* quadraticImag() { return ensure(quad_pi_, 1); }

    // 耦合分支的梯度累加器（2·n_amp）
    double* gradVec(std::size_t n) { return ensure(grad_vec_, n); }

    // 约束投影（trans 约束的 id/实部/虚部）
    int* consOids(std::size_t n) { return ensure(cons_oids_, n); }
    int* consEids(std::size_t n) { return ensure(cons_eids_, n); }
    double* consRe(std::size_t n) { return ensure(cons_re_, n); }
    double* consIm(std::size_t n) { return ensure(cons_im_, n); }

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

    // Phase 2C（P2C.2）：分类明细（每项为 DevBuffer::bytes()；含 0 长度缓冲按
    // DevBuffer 约定分配的 1 元素占位）。各分类之和 == totalBytes()。
    struct Breakdown {
        std::size_t hessian = 0;         // hess_：[(2n+P)^2] double
        std::size_t mixed = 0;           // mixed_：(2*n_amp × P) double
        std::size_t phsp_mixed_sum = 0;
        std::size_t phsp_mixed_t3 = 0;
        std::size_t phsp_I = 0;
        std::size_t phsp_grad = 0;
        std::size_t phsp_hess = 0;
        std::size_t cons_ids = 0;        // cons_oids_ + cons_eids_
        std::size_t cons_vals = 0;       // cons_re_ + cons_im_
        std::size_t quadratic = 0;       // quad_vec_ + quad_pr_ + quad_pi_
        std::size_t grad_vec = 0;
        std::size_t total() const
        {
            return hessian + mixed + phsp_mixed_sum + phsp_mixed_t3 + phsp_I +
                   phsp_grad + phsp_hess + cons_ids + cons_vals + quadratic +
                   grad_vec;
        }
    };
    Breakdown breakdown() const
    {
        Breakdown b;
        b.hessian = hess_.bytes();
        b.mixed = mixed_.bytes();
        b.phsp_mixed_sum = phsp_mixed_sum_.bytes();
        b.phsp_mixed_t3 = phsp_mixed_t3_.bytes();
        b.phsp_I = phsp_I_.bytes();
        b.phsp_grad = phsp_grad_.bytes();
        b.phsp_hess = phsp_hess_.bytes();
        b.cons_ids = cons_oids_.bytes() + cons_eids_.bytes();
        b.cons_vals = cons_re_.bytes() + cons_im_.bytes();
        b.quadratic = quad_vec_.bytes() + quad_pr_.bytes() + quad_pi_.bytes();
        b.grad_vec = grad_vec_.bytes();
        return b;
    }
    // 峰值口径：本 workspace 按"容量够就复用、只扩不缩"管理，已分配总量即
    // 一次 getHessian 期间的高水位（clear() 后归零）。供 FitExecutionPlan
    // hessian_workspace 预算对账（实际 ≤ 计划）。
    std::size_t peakBytes() const { return totalBytes(); }

private:
    // 容量复用：只有"没分配/设备变了/容量不够"才重新分配。
    // 注意 n==0 时也会分配一个占位元素，保持旧行为（返回非空指针）。
    template <class T>
    T* ensure(DevBuffer<T>& buf, std::size_t n)
    {
        if (buf.device() != dev_ || buf.size() < n)
            buf.allocate(dev_, n);
        return buf.data();
    }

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
