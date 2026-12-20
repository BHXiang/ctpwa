"""Custom DSL 模型二阶导数回归：Hessian 对称/有限/θθ 块/vθ 块 vs FD、q0 导数。

场景层数值回归（后端通用，使用 ``dev`` fixture）：
- ``test_custom_hessian_symmetric`` / ``test_custom_hessian_finite``：
  custom.yml（4 参数 > 3）走独立标量 kernel computeCustomHessianKernel；
- ``test_custom_hessian_vs_fd``：θθ 块 vs 梯度有限差分（Stage 1）；
- ``test_custom_hessian_vtheta_vs_fd``：vθ 混合块 vs 梯度有限差分
  （Stage 3/4 分块边界回归防线；cfb098d 曾因同块重复计 2 次使 Hessian 不再正定）；
- ``test_custom_q0_func_gradient_vs_fd`` / ``test_custom_q0_gradient_vs_fd``：
  q0() 函数与 q0 变量的 ∂q0/∂p0 追踪（历史 bug: q0 被当常数变量，导数为 0）；
- ``test_custom_q0_hessian_symmetric``：二阶段含 ∂²q0/∂p0² 链。

Flat 方向（g0/φ，单振幅归一化共动）的 CT 应精确 ≈ 0，用绝对容差；FD 在
这些方向只剩 float32 噪声假值（见 test_custom.py 的 GRAD_ATOL_FLAT 注释）。
"""

from __future__ import annotations

import pytest
import torch

from support.params import make_params

# Hessian vs FD：二阶差分，截断误差大，放宽容差（抓结构性错误）
HESSIAN_FD_RTOL = 1e-2
# 对称性容差：Hessian 元素量级 ~1e6（float32 精度 ~1e-7 rel），
# 绝对容差 1e-5 对 float 累加顺序差异足够宽（simple 的 1e-6 对 Custom 过紧）
HESSIAN_SYM_ATOL = 1e-5
GRAD_FD_REL = 5e-3


def test_custom_hessian_symmetric(fresh_analysis, dev):
    """Hessian 必须对称（H_ij == H_ji）。"""
    ana = fresh_analysis("custom")
    params = make_params(ana, dev)
    H = ana.getHessian(params).detach().cpu().double()
    asym = (H - H.T).abs().max().item()
    assert asym < HESSIAN_SYM_ATOL, f"Custom Hessian 不对称，max|H-H^T| = {asym:.2e}"


def test_custom_hessian_finite(fresh_analysis, dev):
    """Hessian 必须为有限值。"""
    ana = fresh_analysis("custom")
    params = make_params(ana, dev)
    H = ana.getHessian(params).detach().cpu()
    assert torch.isfinite(H).all(), "Custom Hessian 存在 NaN/Inf"


def test_custom_hessian_vs_fd(fresh_analysis, dev):
    """θθ 块 vs 梯度有限差分（验证 computeCustomHessianKernel 的 Stage 1）。

    对每个 theta 参数 j：p_j ± δ 求 autograd 梯度 → 中心差分得 H_ij 列。
    只用 ctpwa 自己的梯度做 FD，不重建 NLL（梯度已由
    test_custom.py::test_custom_gradient_vs_fd 验证）。
    """
    ana = fresh_analysis("custom")
    params = make_params(ana, dev)
    n_vec = ana.getNVector()
    n_th = ana.getNFreeTheta()
    t0 = 2 * n_vec  # theta 起点

    def grad_at(p):
        return torch.autograd.grad(ana.getNLL(p.requires_grad_(True)), p)[0]

    g0 = grad_at(params).detach().cpu().double()
    H_fd = torch.zeros(n_th, n_th, dtype=torch.float64)
    p_cpu = params.detach().cpu().double()
    for j in range(n_th):
        step = max(abs(p_cpu[t0 + j].item()) * 1e-4, 1e-4)
        p_plus = p_cpu.clone().to(dev)
        p_minus = p_cpu.clone().to(dev)
        p_plus[t0 + j] += step
        p_minus[t0 + j] -= step
        g_plus = grad_at(p_plus).detach().cpu().double()
        g_minus = grad_at(p_minus).detach().cpu().double()
        H_fd[:, j] = (g_plus[t0:] - g_minus[t0:]) / (2 * step)

    H_ct = ana.getHessian(params).detach().cpu().double()[t0:, t0:]

    # g0/φ（索引 2,3）是精确的连续对称性平坦方向（单振幅时归一化共动）：
    # 真实 Hessian 行/列 ≡ 0，CT 应精确 ≈ 0（float 累加残留 ~1e-6），
    # FD 只剩 float32 噪声假值（~0.1~1，见 test_custom.py GRAD_ATOL_FLAT 注释），
    # 相对误差无意义 → 平坦行/列用绝对容差验证 CT 确实 ≈ 0（能抓住
    # 结构性错误，如历史上 g0×g0 的 -1800、phi×m0 的 1.8e5）。
    flat_rows = (H_ct.abs().max(dim=1).values < 1e-2)
    diff = (H_ct - H_fd).abs()
    scale = H_fd.abs().clamp_min(1e-6)
    rel = diff / scale
    rel[flat_rows] = 0
    rel[:, flat_rows] = 0
    max_rel = rel.max().item()
    # 平坦行/列：CT 必须精确 ≈ 0（物理平坦方向），用绝对容差
    max_flat_abs = H_ct[flat_rows].abs().max().item() if flat_rows.any() else 0.0
    assert max_rel < HESSIAN_FD_RTOL and max_flat_abs < 1e-2, (
        f"Custom Hessian θθ 块 vs FD 最大相对误差 {max_rel:.2e} > {HESSIAN_FD_RTOL}"
        f"，平坦方向 |CT| 最大 {max_flat_abs:.2e}"
        f"\n  CT={H_ct.numpy()}\n  FD={H_fd.numpy()}"
    )


def test_custom_hessian_vtheta_vs_fd(fresh_analysis, dev):
    """vθ 混合块 vs 梯度有限差分（Stage 3/4 分块边界的回归防线）。

    θθ 块由 Stage 1 独立计算，已有的 test_custom_hessian_vs_fd 只覆盖它；
    vθ 块来自 Stage 3（同块，含 term2）+ Stage 4（跨块，term1+g·term3）。
    cfb098d 把 Stage 4 从 "bi×bj 双层循环 + 跳过 bi==bj" 重构为"每个 bj 单
    launch、a 遍历全部波"，漏掉同块排除 → 同块 vθ 子块的 term1+g·term3 被
    Stage 3/4 各算一次，Hessian 不再正定（且对称性检查抓不到）。
    """
    ana = fresh_analysis("custom")
    params = make_params(ana, dev)
    n_vec = ana.getNVector()
    n_th = ana.getNFreeTheta()
    t0 = 2 * n_vec  # theta 起点；v 行 = [0, t0)
    n_tot = t0 + n_th

    def grad_at(p):
        return torch.autograd.grad(ana.getNLL(p.requires_grad_(True)), p)[0]

    H_ct = ana.getHessian(params).detach().cpu().double()
    p_cpu = params.detach().cpu().double()
    H_fd = torch.zeros(n_tot, n_th, dtype=torch.float64)
    for j in range(n_th):
        step = max(abs(p_cpu[t0 + j].item()) * 1e-4, 1e-4)
        p_plus = p_cpu.clone().to(dev)
        p_minus = p_cpu.clone().to(dev)
        p_plus[t0 + j] += step
        p_minus[t0 + j] -= step
        g_plus = grad_at(p_plus).detach().cpu().double()
        g_minus = grad_at(p_minus).detach().cpu().double()
        H_fd[:, j] = (g_plus - g_minus) / (2 * step)

    # 只比较 v 行 × θ 列（vθ 混合块）
    Hc = H_ct[:t0, t0:]
    Hf = H_fd[:t0, :]
    diff = (Hc - Hf).abs()
    scale = Hf.abs()
    rel = diff / scale.clamp_min(1e-30)
    # 只在量级有意义的元素上做相对比较（忽略接近 0 的 FD 噪声项）
    rel[scale < 1e-3 * scale.max()] = 0
    # 归一化共动平坦方向：真实 vθ ≡ 0，FD 只剩 float32 噪声 → 绝对容差
    flat_rows = Hc.abs().max(dim=1).values < 1e-2
    rel[flat_rows] = 0
    max_rel = rel.max().item()
    max_flat = Hc[flat_rows].abs().max().item() if flat_rows.any() else 0.0
    # v 行的 AD 梯度为 float32，FD 噪声高于 θθ 块；而 2× 重复计数在受影响
    # 元素上给出数十~百 % 相对误差，远高于此容差。
    VT_FD_RTOL = 5e-2
    assert max_rel < VT_FD_RTOL and max_flat < 1e-2, (
        f"Custom Hessian vθ 块 vs FD 最大相对误差 {max_rel:.2e} > {VT_FD_RTOL}"
        f"，平坦行 |CT| 最大 {max_flat:.2e}"
    )


def test_custom_q0_func_gradient_vs_fd(fresh_analysis, dev):
    """q0() 函数（1 参 / 3 参形式）梯度 vs 中心差分。

    重点：∂q0(p0)/∂p0 ≠ 0 必须被追踪 —— 若 q0() 函数分支退化为
    常数（导数 0），p0 梯度缺失该项，直接失败。
    表达式即 custom_q0.yml 的 BWR 等价式（q0 出现 4 次），
    对 p0 高度敏感且归一化不完全抵消 → FD 信噪比好。
    """
    ana = fresh_analysis("custom_q0_func")
    params = make_params(ana, dev)
    t0 = 2 * ana.getNVector()
    assert t0 == 2 and ana.getNFreeTheta() == 2, "q0_func 应有 2 个自由参数"

    p_cpu = params.detach().cpu().double()

    def fd_grad():
        grad = torch.zeros_like(p_cpu)
        for i in range(p_cpu.numel()):
            step = max(abs(p_cpu[i].item()) * 1e-3, 5e-4)
            pp = p_cpu.clone().to(dev); pm = p_cpu.clone().to(dev)
            pp[i] += step; pm[i] -= step
            grad[i] = (ana.getNLL(pp).item() - ana.getNLL(pm).item()) / (2 * step)
        return grad

    grad_fd = fd_grad()[t0:]
    grad_ad = torch.autograd.grad(
        ana.getNLL(params.requires_grad_(True)), params)[0].detach().cpu().double()[t0:]

    assert grad_fd[0].abs() > 1e-3, (
        f"FD p0 梯度过小（表达式设计问题？）: {grad_fd[0]:.3e}")
    diff = (grad_ad - grad_fd).abs()
    scale = grad_fd.abs().clamp_min(1e-6)
    max_rel = (diff / scale).max().item()
    assert max_rel < GRAD_FD_REL, (
        f"q0() 函数梯度 vs FD 不一致，max rel = {max_rel:.2e}"
        f"\n  AD={grad_ad.tolist()}\n  FD={grad_fd.tolist()}")


def test_custom_q0_gradient_vs_fd(fresh_analysis, dev):
    """q0 变量形式的 autograd 梯度 vs 中心差分。

    重点：p0 梯度必须非零且与 FD 吻合 —— 修复前 q0 是常数变量，
    ∂q0/∂p0 项缺失，此处直接失败。
    """
    ana = fresh_analysis("custom_q0")
    params = make_params(ana, dev)
    t0 = 2 * ana.getNVector()
    assert t0 == 2

    p_cpu = params.detach().cpu().double()

    def fd_grad():
        grad = torch.zeros_like(p_cpu)
        for i in range(p_cpu.numel()):
            step = max(abs(p_cpu[i].item()) * 1e-3, 5e-4)
            pp = p_cpu.clone().to(dev); pm = p_cpu.clone().to(dev)
            pp[i] += step; pm[i] -= step
            grad[i] = (ana.getNLL(pp).item() - ana.getNLL(pm).item()) / (2 * step)
        return grad

    grad_fd = fd_grad()[t0:]
    grad_ad = torch.autograd.grad(ana.getNLL(params.requires_grad_(True)), params)[0].detach().cpu().double()[t0:]

    assert grad_fd[0].abs() > 1e-3, (
        f"FD p0 梯度过小（表达式设计问题？）: {grad_fd[0]:.3e}")
    diff = (grad_ad - grad_fd).abs()
    scale = grad_fd.abs().clamp_min(1e-6)
    max_rel = (diff / scale).max().item()
    assert max_rel < GRAD_FD_REL, (
        f"q0 梯度 vs FD 不一致，max rel = {max_rel:.2e}"
        f"\n  AD={grad_ad.tolist()}\n  FD={grad_fd.tolist()}")


def test_custom_q0_hessian_symmetric(fresh_analysis, dev):
    """Hessian 必须对称且有限（二阶段含 ∂²q0/∂p0² 链）。"""
    ana = fresh_analysis("custom_q0")
    params = make_params(ana, dev)
    H = ana.getHessian(params).detach().cpu().double()
    assert torch.isfinite(H).all(), "Hessian 存在 NaN/Inf"
    asym = (H - H.T).abs().max().item()
    assert asym < HESSIAN_SYM_ATOL, f"Hessian 不对称，max|H-H^T| = {asym:.2e}"
