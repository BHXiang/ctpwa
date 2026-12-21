"""数值核心：NLL 可复现/有限、autograd 梯度、基础 Hessian 与 golden 回归。

功能层数值核心回归（后端通用，使用 ``dev`` fixture）：
- NLL 可复现性（防 GPU 缓冲/同步 bug）与有限性；
- 异常参数保护（耦合全 0 / 极大，真实拟合边界输入）；
- autograd 梯度 vs 中心差分（simple/with_trans/flatte/gs/interp/baryon_cp）；
- 基础 Hessian 对称性/有限性；
- golden value 回归（固定输入 → 固定输出）。

多因子（>=3 因子）Hessian / 大 n phsp Hessian 回退等慢场景见
``tests/scenarios/test_numerical_slow.py``；deep trans 与重子 CP 共轭对见
``tests/scenarios/test_trans.py``。

注意：所有测试都是确定性的（固定 seed + 固定数据 + 固定参数），
同一 commit 下应稳定通过。
"""

from __future__ import annotations

import pytest
import torch

from support.golden import load_golden
from support.params import make_params
from support.paths import GOLDEN_DIR

# 数值容差（GPU 双精度计算；FD 有截断+舍入误差，
# 实测 rel ~1e-3~2e-3，放宽到 5e-3 抓结构性错误）
GRAD_RTOL = 5e-3
HESSIAN_SYM_ATOL = 1e-6


# ============================================================
# NLL 基础性质
# ============================================================

@pytest.mark.parametrize(
    "config_key",
    ["simple", "no_trans", "with_trans", "interp", "baryon_cp", "static_nodes"],
)
def test_nll_reproducible(make_analysis, dev, config_key):
    """同一参数两次计算 NLL，结果必须完全一致（防 GPU 状态残留）。"""
    ana = make_analysis(config_key)
    params = make_params(ana, dev)

    nll1 = ana.getNLL(params).item()
    nll2 = ana.getNLL(params).item()
    assert nll1 == pytest.approx(nll2, abs=1e-12), (
        f"{config_key}: NLL 不可复现 {nll1} vs {nll2}"
    )


@pytest.mark.parametrize(
    "config_key",
    ["simple", "no_trans", "with_trans", "interp", "baryon_cp", "hess_mult", "static_nodes"],
)
def test_nll_finite(make_analysis, dev, config_key):
    """NLL 必须为有限实数。"""
    ana = make_analysis(config_key)
    params = make_params(ana, dev)
    nll = ana.getNLL(params).item()
    assert torch.isfinite(torch.tensor(nll)), f"{config_key}: NLL 非有限: {nll}"


def test_nll_autograd_tensor(make_analysis, dev):
    """getNLL 返回值应能参与 autograd 求梯度。"""
    ana = make_analysis("simple")
    params = make_params(ana, dev).requires_grad_(True)
    nll = ana.getNLL(params)
    grad = torch.autograd.grad(nll, params, retain_graph=True)[0]
    assert grad.shape == params.shape
    assert torch.isfinite(grad).all(), "梯度存在 NaN/Inf"
    assert grad.abs().max() > 0, "梯度不应全为 0"


# ============================================================
# 梯度 vs 有限差分
# ============================================================

def _fd_gradient(ana, params):
    """中心差分梯度（在 CPU 上做扰动）。

    步长用 rel=1e-3（经验最优：BWR 传播子非线性下
    rel=1e-2 截断误差 ~2%，rel=1e-4 舍入误差 ~0.6%）；小耦合参数
    (|p|~0.005) 时 rel=1e-3 的绝对步长太小 (5e-6) 会引入舍入误差，需绝对下限。
    """
    p_cpu = params.detach().cpu().double()
    grad = torch.zeros_like(p_cpu)
    for i in range(p_cpu.numel()):
        step = max(abs(p_cpu[i].item()) * 1e-3, 5e-4)
        p_plus = p_cpu.clone()
        p_minus = p_cpu.clone()
        p_plus[i] += step
        p_minus[i] -= step
        nll_plus = ana.getNLL(p_plus.to(params.device)).item()
        nll_minus = ana.getNLL(p_minus.to(params.device)).item()
        grad[i] = (nll_plus - nll_minus) / (2 * step)
    return grad


@pytest.mark.parametrize(
    "config_key", ["simple", "with_trans", "flatte", "gs", "interp", "baryon_cp"]
)
def test_gradient_vs_fd(fresh_analysis, dev, config_key):
    """autograd 梯度 vs 中心差分，相对误差 < 5e-3。

    注意：这一步较慢（每个参数 2 次 forward），只测这些 config。
    """
    # 中心差分逐个扰动 θ → 不能复用 session 共享 analysis（会留下被改写的 recorded θ）
    ana = fresh_analysis(config_key)
    params = make_params(ana, dev).requires_grad_(True)

    nll = ana.getNLL(params)
    grad_ad = torch.autograd.grad(nll, params)[0].detach().cpu().double()
    grad_fd = _fd_gradient(ana, params)

    # 排除固定参考参数 (v_0 实部=1 固定，虚部=0 固定)，它们不应有梯度依赖
    n_vec = ana.getNVector()
    mask = torch.ones_like(grad_ad, dtype=torch.bool)
    mask[0] = False      # v_0 实部固定
    mask[n_vec] = False  # v_0 虚部固定

    if mask.any():
        diff = (grad_ad - grad_fd).abs()
        scale = grad_ad.abs().clamp_min(1e-6)
        rel = diff[mask] / scale[mask]
        max_rel = rel.max().item()
        assert max_rel < GRAD_RTOL, (
            f"{config_key}: 梯度 vs FD 最大相对误差 {max_rel:.2e} > {GRAD_RTOL}"
            f"\n  AD={grad_ad[mask][rel.argmax()].item():.6e}"
            f"\n  FD={grad_fd[mask][rel.argmax()].item():.6e}"
        )


# ============================================================
# Hessian 性质
# ============================================================

def test_hessian_symmetric(make_analysis, dev):
    """Hessian 必须对称（H_ij == H_ji）。"""
    ana = make_analysis("simple")
    params = make_params(ana, dev)
    H = ana.getHessian(params).detach().cpu().double()
    asym = (H - H.T).abs().max().item()
    assert asym < HESSIAN_SYM_ATOL, f"Hessian 不对称，max|H-H^T| = {asym:.2e}"


def test_hessian_finite(make_analysis, dev):
    """Hessian 必须为有限值。"""
    ana = make_analysis("simple")
    params = make_params(ana, dev)
    H = ana.getHessian(params).detach().cpu()
    assert torch.isfinite(H).all(), "Hessian 存在 NaN/Inf"


# ============================================================
# 异常参数保护（真实拟合场景）
# ============================================================
# 设计原则：只测真实场景下可能出现的参数。
#   - 耦合 → 0：拟合中某个振幅耦合可能收敛到 0（factor==0 保护路径）
#   - 耦合极大：优化器试探大值
# 不测 theta=0 等非法输入（theta 由物理 bounds 约束，正常流程不会出现）。

@pytest.mark.parametrize("config_key", ["no_trans", "with_trans"])
def test_nll_coupling_zero_protection(make_analysis, dev, config_key):
    """自由耦合全 0（边界输入）时：NLL 与梯度必须有限。

    注意：v0=1 固定参考振幅使 factor 恒非零，通常不触发 1e30 保护；
    本测试验证的是边界输入不产生 NaN——保护机制（factor==0 → log(1e-10)
    兜底、loss 重置清零梯度）的回归防线。
    """
    ana = make_analysis(config_key)
    n_vec = ana.getNVector()
    assert n_vec > 1, f"{config_key}: 应有自由耦合参数"
    n_th = ana.getNFreeTheta()

    p = torch.zeros(2 * n_vec + n_th, dtype=torch.float64, device=dev)
    p[0] = 1.0
    p[n_vec] = 0.0
    # 自由耦合全 0（v0=1 固定参考除外），theta 用标称值（合法输入）
    p[2 * n_vec :] = ana.getFreeResParams()[0].to(device=dev, dtype=torch.float64)
    p.requires_grad_(True)

    nll = ana.getNLL(p)
    assert torch.isfinite(nll), f"{config_key}: 耦合=0 时 NLL 非有限"
    g = torch.autograd.grad(nll, p)[0]
    assert torch.isfinite(g).all(), f"{config_key}: 耦合=0 时梯度含 NaN/Inf"


@pytest.mark.parametrize("config_key", ["simple", "with_trans"])
def test_nll_large_coupling_finite(make_analysis, dev, config_key):
    """耦合极大（优化器试探）时：NLL 与梯度必须有限。"""
    ana = make_analysis(config_key)
    n_vec = ana.getNVector()
    n_th = ana.getNFreeTheta()

    p = torch.zeros(2 * n_vec + n_th, dtype=torch.float64, device=dev)
    p[0] = 1.0
    p[n_vec] = 0.0
    p[1:n_vec] = 1e6
    p[n_vec + 1 : 2 * n_vec] = 1e6
    p[2 * n_vec :] = ana.getFreeResParams()[0].to(device=dev, dtype=torch.float64)
    p.requires_grad_(True)

    nll = ana.getNLL(p)
    assert torch.isfinite(nll), f"{config_key}: 耦合极大时 NLL 非有限"
    g = torch.autograd.grad(nll, p)[0]
    assert torch.isfinite(g).all(), f"{config_key}: 耦合极大时梯度含 NaN/Inf"


# ============================================================
# Golden value 回归
# ============================================================

def test_golden_nll(make_analysis, dev, base_params):
    """固定参数 → NLL 必须等于 golden 记录值（防数值回归）。"""
    ana = make_analysis("simple")
    # base_params 是 session 共享 fixture：只读使用（不原地 requires_grad_）
    params = base_params.detach().clone()
    nll = ana.getNLL(params).item()
    expected = load_golden("nll_simple.txt")
    assert nll == pytest.approx(expected, rel=1e-6), (
        f"NLL 偏离 golden: got {nll:.10f}, expected {expected:.10f}"
    )


def test_golden_gradient(make_analysis, dev, base_params):
    """固定参数 → 梯度必须等于 golden 记录值。

    排除固定参考参数（v0=1+0i）：其梯度是数值噪声（应≈0），
    float/double 编译精度不同时噪声值不同，不参与对比。
    """
    ana = make_analysis("simple")
    n_vec = ana.getNVector()
    # base_params 是 session 共享 fixture：先 clone 再 requires_grad_，勿原地改
    params = base_params.detach().clone().requires_grad_(True)
    nll = ana.getNLL(params)
    grad = torch.autograd.grad(nll, params)[0].detach().cpu().double()
    p = GOLDEN_DIR / "grad_simple.txt"
    if not p.exists():
        pytest.skip("缺少 golden 梯度文件（先跑 tests/update_golden.py）")
    expected = torch.tensor(
        [float(v) for v in p.read_text().split()], dtype=torch.float64
    )
    assert grad.shape == expected.shape, "golden 梯度维度不匹配"

    mask = torch.ones_like(grad, dtype=torch.bool)
    mask[0] = False      # v0 实部固定
    mask[n_vec] = False  # v0 虚部固定
    if not mask.any():
        pytest.skip("无自由参数可比")

    scale = grad[mask].abs().clamp_min(1e-6)
    max_rel = ((grad[mask] - expected[mask]).abs() / scale).max().item()
    assert max_rel < GRAD_RTOL, f"梯度偏离 golden，max rel = {max_rel:.2e}"
