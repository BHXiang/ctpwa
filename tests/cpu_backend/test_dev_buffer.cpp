#include <DevBuffer.h>
#include <MultiGpuStorage.h>
#include <FitWorkspace.h>
#include <HessianWorkspace.h>

#include <cassert>
#include <cstddef>
#include <utility>

int main() {
    // allocate_bytes 可能不是元素宽度的整数倍；move 后必须保留原始分配字节数。
    ctpwa::DevBuffer<double> a;
    a.allocate_bytes(0, 5);
    assert(a);
    assert(a.bytes() == 5);
    assert(a.device() == 0);

    ctpwa::DevBuffer<double> b(std::move(a));
    assert(!a);
    assert(b);
    assert(b.bytes() == 5);   // 回归：移动构造曾丢 bytes_，退化为 0
    assert(b.device() == 0);

    ctpwa::DevBuffer<double> c;
    c = std::move(b);
    assert(!b);
    assert(c);
    assert(c.bytes() == 5);
    c.reset();
    assert(!c);
    assert(c.bytes() == 0);
    assert(c.device() == -1);
    c.reset();               // reset 必须幂等

    // 零长度表沿用旧 cudaMalloc(0) 非空约定，并保留一个元素的分配宽度。
    ctpwa::DevBuffer<double> z;
    z.allocate(0, 0);
    assert(z);
    assert(z.size() == 0);
    assert(z.bytes() == sizeof(double));
    z.disarm();
    assert(!z);
    assert(z.device() == -1);

    // MultiGpuStorage 的视图与所有权分离：move 后仍能按卡访问，clear 后视图失效。
    ctpwa::MultiGpuStorage<double> mg;
    mg.resize(2);
    for (int g = 0; g < 2; ++g) {
        mg.at(g).allocate(g, 3);
        assert(mg[g] != nullptr);
        assert(mg.data()[g] == mg[g]);
    }
    ctpwa::MultiGpuStorage<double> moved(std::move(mg));
    assert(mg.empty());
    assert(moved.size() == 2);
    for (int g = 0; g < 2; ++g) {
        assert(moved[g] != nullptr);
        assert(moved.data()[g] == moved[g]);
    }
    moved.clear();
    assert(moved.empty());
    assert(moved.data().empty());

    ctpwa::FitWorkspace fw;
    fw.d_P_vec.allocate(0, 4);
    fw.d_phsp_r.allocate(0, 1);
    fw.d_phsp_i.allocate(0, 1);
    assert(fw.d_P_vec.bytes() == 4 * sizeof(ctComplex));
    assert(fw.d_phsp_r.bytes() == sizeof(ctPhspReal));
    assert(fw.d_phsp_i.bytes() == sizeof(ctPhspReal));
    fw.clear();
    assert(!fw.d_P_vec && !fw.d_phsp_r && !fw.d_phsp_i);

    // NLL 持久工作区：缓冲改成 DevBuffer 之后，"是否已分配"由 size() 表达，
    // 不再有 dX_alloc_sz 这类与指针分离的大小变量（那类变量不同步正是
    // "每轮都重新 cudaMalloc" 的根源）。
    ctpwa::NLLPersistentWorkspace persistent;
    persistent.d_P_peer.allocate(0, 1);
    persistent.d_grad_global.allocate(0, 1);
    persistent.d_grad_buf.allocate(0, 1);
    persistent.d_grad_res.allocate(0, 1);
    persistent.d_P_part.resize(1);
    persistent.d_P_part[0].allocate(0, 4);
    persistent.d_S_bufs.resize(1);
    persistent.d_S_bufs[0].allocate(0, 8);
    persistent.d_grad_per_gpu.resize(1);
    persistent.d_grad_per_gpu[0].allocate(0, 2);
    persistent.d_w_bufs.resize(1);
    persistent.d_w_bufs[0].allocate(0, 3);
    persistent.d_w_bkg_bufs.resize(1);
    persistent.d_w_bkg_bufs[0].allocate(0, 3);
    persistent.alloc_n = 1;

    // 复用判据：size() 反映真实分配量（而不是另一份大小变量）
    assert(persistent.d_grad_global.size() == 1);
    assert(persistent.d_P_part[0].size() == 4);
    assert(persistent.d_S_bufs[0].size() == 8);

    persistent.release();
    assert(!persistent.d_P_peer && !persistent.d_grad_global && !persistent.d_grad_buf);
    assert(!persistent.d_grad_res);
    assert(persistent.d_P_part.empty() && persistent.d_S_bufs.empty());
    assert(persistent.d_grad_per_gpu.empty() && persistent.d_w_bufs.empty());
    assert(persistent.d_w_bkg_bufs.empty() && persistent.alloc_n == 0);
    persistent.release();  // 重复释放应为空操作

    // Hessian 工作区：容量够就复用（不再每次 getHessian 重新分配），
    // 变大才扩容，变小继续用大缓冲；零长度也保持非空占位语义。
    ctpwa::HessianWorkspace hw(0);
    double* h1 = hw.hessian(10);
    assert(h1 != nullptr);
    const std::size_t bytes10 = hw.totalBytes();
    double* h1_again = hw.hessian(10);
    assert(h1_again == h1);
    assert(hw.totalBytes() == bytes10);
    double* h20 = hw.hessian(20);
    assert(h20 != nullptr);
    assert(h20 != h1);
    assert(hw.totalBytes() > bytes10);
    double* h5 = hw.hessian(5);
    assert(h5 == h20);  // 变小不重新分配
    int* c0 = hw.consOids(0);
    assert(c0 != nullptr);
    assert(hw.consOids(0) == c0);
    hw.clear();
    assert(hw.hessian(0) != nullptr);  // 重新分配后仍是有效占位
    hw.clear();
    assert(hw.totalBytes() == 0);

    return 0;
}
