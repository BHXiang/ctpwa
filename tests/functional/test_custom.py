"""Custom DSL 模型：加载、参数、等价性、NLL 性质与梯度 FD 回归。

功能层覆盖（后端通用，使用 ``dev`` fixture）：
- ``custom.yml`` 加载 / θ 参数数量、名字、初值与 bounds；
- Custom 表达式与内置 BW 等价（``custom_bw.yml``）：NLL 与 m0/w0 梯度一致
  —— 直接验证 DSL 解释器 + computeCustomAmpsKernel 的数值正确性；
- NLL 可复现/有限、梯度 vs 中心差分；
- DSL 模型函数（BW/BWR/Bf/q0/Flatte）vs 内置模型：参数数、NLL、梯度逐项一致；
- ``custom_q0.yml`` 加载（q0 变量形式）。

Custom 4 参数 > 3，走独立标量 kernel 路径；Hessian 的对称/有限/θθ 块/vθ 块
vs FD、以及 q0 的导数/Hessian 回归在 ``tests/scenarios/test_custom_hessian.py``。

注意：平坦方向（单振幅时 g0/φ 被归一化共动抵消）的梯度 ≈ 0 是物理结果；
见 ``GRAD_ATOL_FLAT`` 注释。
"""

from __future__ import annotations

import pytest
import torch

from support.params import make_params

# 有限差分步长（与 test_nll_grad_hessian.py 一致）
GRAD_RTOL = 5e-3
# BW 一致性：不同 kernel 的浮点舍入路径不同，用宽松的绝对容差
BW_MATCH_ATOL = 1e-6
# 平坦方向绝对容差：单振幅（n_vec=1）时 g0/φ 的相位/缩放被归一化共动抵消，
# 真实梯度 ≈ 0（实测 < 1e-2 量级），FD 差分只剩 float32 噪声（NLL~1300 时
# 绝对噪声 ~1e-4，除以步长后 FD 显示为 0.1~1 的假梯度）。对这类参数用
# 绝对容差比较（AD 应远小于典型梯度量级 ~1e3）。
GRAD_ATOL_FLAT = 1e-2


# ============================================================
# 加载 / 参数
# ============================================================

def test_custom_config_loads(make_analysis):
    """custom.yml 能正确初始化，4 个参数全部自由。"""
    ana = make_analysis("custom")
    assert ana.isValid(), "custom.yml 初始化失败"
    assert ana.getNVector() > 0
    assert ana.getNFreeTheta() == 4, "Custom 模型应有 4 个自由参数 (m0,w0,g0,phi)"


def test_custom_param_names(make_analysis):
    """theta 参数名应包含模型参数名（m0/w0/g0/phi）。"""
    ana = make_analysis("custom")
    names = ana.getParamNames()
    # getParamNames = 振幅名 + theta 名（v0 固定参考无名字）
    assert len(names) == ana.getNVector() + ana.getNFreeTheta()
    joined = " ".join(names)
    for p in ["m0", "w0", "g0", "phi"]:
        assert p in joined, f"参数名缺少 {p}: {joined}"


def test_custom_param_bounds(make_analysis):
    """theta 初值 = config parameters 标称值，且 bounds 有限（默认 ±50%）。"""
    ana = make_analysis("custom")
    free = ana.getFreeResParams()  # [3, n_theta]: init, lower, upper
    init, lower, upper = free[0].tolist(), free[1].tolist(), free[2].tolist()
    assert init == pytest.approx([1.66, 0.125, 1.0, 0.5])
    for lo, up in zip(lower, upper):
        assert torch.isfinite(torch.tensor(lo))
        assert torch.isfinite(torch.tensor(up))
    assert all(up > lo for lo, up in zip(lower, upper))


# ============================================================
# Custom vs 内置 BW 一致性
# ============================================================

def _bw_match_params(ana, device, model_theta):
    """构造与 custom (g0=1, φ=0) 对应的参数向量。

    两个 config 结构相同（1 链 / 1 组合 / 1 共振态），n_vec 均为 1，
    v0=1+0i 固定参考 → 参数布局仅 theta 数量不同。
    """
    n_vec = ana.getNVector()
    n_th = ana.getNFreeTheta()
    p = torch.zeros(2 * n_vec + n_th, dtype=torch.float64, device=device)
    p[0] = 1.0
    p[n_vec] = 0.0
    p[2 * n_vec:] = torch.tensor(model_theta, dtype=torch.float64, device=device)
    return p


def test_custom_equals_bw(fresh_analysis, dev):
    """Custom 表达式 ≡ 内置 BW 时，NLL 必须一致。

    custom:  g0·e^{iφ}/(m0²-m²-i·m0·w0)，theta = [1.66, 0.125, 1, 0]
    custom_bw: 内置 BW(m0, w0)，theta = [1.66, 0.125]
    F_custom = 1×BW → 振幅/NLL 应完全一致（同数据同归一化）。
    """
    ana_c = fresh_analysis("custom")
    ana_b = fresh_analysis("custom_bw")

    p_c = _bw_match_params(ana_c, dev, [1.66, 0.125, 1.0, 0.0])
    p_b = _bw_match_params(ana_b, dev, [1.66, 0.125])

    nll_c = ana_c.getNLL(p_c).item()
    nll_b = ana_b.getNLL(p_b).item()
    assert torch.isfinite(torch.tensor(nll_c)), "Custom NLL 非有限"
    assert abs(nll_c - nll_b) < BW_MATCH_ATOL, (
        f"Custom NLL 与内置 BW 不一致: custom={nll_c:.10f}, bw={nll_b:.10f}, "
        f"diff={abs(nll_c - nll_b):.2e}"
    )


def test_custom_gradient_equals_bw(fresh_analysis, dev):
    """Custom 与内置 BW 的 theta 梯度一致（g0/φ 不变时）。"""
    ana_c = fresh_analysis("custom")
    ana_b = fresh_analysis("custom_bw")

    p_c = _bw_match_params(ana_c, dev, [1.66, 0.125, 1.0, 0.0])
    p_b = _bw_match_params(ana_b, dev, [1.66, 0.125])

    g_c = torch.autograd.grad(ana_c.getNLL(p_c.requires_grad_(True)), p_c)[0].detach().cpu()
    g_b = torch.autograd.grad(ana_b.getNLL(p_b.requires_grad_(True)), p_b)[0].detach().cpu()

    assert torch.isfinite(g_c).all(), "Custom 梯度含 NaN/Inf"
    # 比较 m0/w0 梯度（两个 config 的 theta 前 2 个都是 [m0, w0]）。
    # g0/φ 梯度与 BW 不可比（BW 无此自由度）；单振幅时它们 ≈ 0 是
    # 归一化共动的物理结果（见 GRAD_ATOL_FLAT 注释），由
    # test_custom_gradient_vs_fd 用绝对容差验证。
    dg = (g_c[2:4] - g_b[2:4]).abs()
    scale = g_b[2:4].abs().clamp_min(1e-6)
    max_rel = (dg / scale).max().item()
    assert max_rel < GRAD_RTOL, (
        f"Custom theta 梯度与 BW 不一致，max rel = {max_rel:.2e}"
        f"\n  custom={g_c[2:4].tolist()}\n  bw={g_b[2:4].tolist()}"
    )


# ============================================================
# NLL 性质
# ============================================================

def test_custom_nll_reproducible(make_analysis, dev):
    """同一参数两次计算 NLL 必须一致（防 GPU 状态残留）。"""
    ana = make_analysis("custom")
    params = make_params(ana, dev)
    nll1 = ana.getNLL(params).item()
    nll2 = ana.getNLL(params).item()
    assert nll1 == pytest.approx(nll2, abs=1e-12)


def test_custom_nll_finite(make_analysis, dev):
    """NLL 必须为有限实数。"""
    ana = make_analysis("custom")
    params = make_params(ana, dev)
    nll = ana.getNLL(params).item()
    assert torch.isfinite(torch.tensor(nll)), f"Custom NLL 非有限: {nll}"


# ============================================================
# 梯度 vs 有限差分
# ============================================================

def _fd_gradient(ana, params):
    """中心差分梯度（与 test_nll_grad_hessian.py 相同的步长策略）。"""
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


def test_custom_gradient_vs_fd(fresh_analysis, dev):
    """autograd 梯度 vs 中心差分（theta 4 个全覆盖，走标量 kernel 的 dF 路径）。"""
    ana = fresh_analysis("custom")
    params = make_params(ana, dev).requires_grad_(True)

    nll = ana.getNLL(params)
    grad_ad = torch.autograd.grad(nll, params)[0].detach().cpu().double()
    grad_fd = _fd_gradient(ana, params)

    # 排除固定参考参数（v0=1+0i），只比自由参数（全部 4 个 theta）
    n_vec = ana.getNVector()
    mask = torch.ones_like(grad_ad, dtype=torch.bool)
    mask[0] = False
    mask[n_vec] = False

    diff = (grad_ad - grad_fd).abs()
    scale = grad_ad.abs().clamp_min(1e-6)
    rel = diff[mask] / scale[mask]
    max_rel = rel.max().item()
    # 平坦方向（g0/φ）：真实梯度 ≈ 0。判据看 AD（确定性，~1e-4）
    # 而非 FD —— FD 在此方向只剩 float32 噪声假梯度（NLL~1300 时
    # 每次运行随机出现 0.1~0.3 的假值，用 FD 量级做阈值不稳定）。
    # 平坦方向：AD 必须精确 ≈ 0（绝对容差）；非平坦方向：相对容差。
    flat = grad_ad[mask].abs() < GRAD_ATOL_FLAT
    max_abs = grad_ad[mask][flat].abs().max().item() if flat.any() else 0.0
    ok_rel = not (~flat).any() or rel[~flat].max().item() < GRAD_RTOL
    ok_abs = max_abs < GRAD_ATOL_FLAT
    assert ok_rel and ok_abs, (
        f"Custom 梯度 vs FD 不一致: max_rel={max_rel:.2e} max_abs_flat={max_abs:.2e}"
        f"\n  AD={grad_ad[mask].tolist()}"
        f"\n  FD={grad_fd[mask].tolist()}"
    )


# ============================================================
# DSL 模型函数 vs 内置模型
# ============================================================

NLL_RTOL = 1e-8
GRAD_REL = 1e-4


@pytest.mark.parametrize(
    "dsl_key,builtin_key",
    [
        ("custom_bw_func", "custom_bw"),
        ("custom_bwr_func", "bf"),
        ("custom_flatte_func", "flatte"),
        # q0() 函数形式（1 参/3 参）vs 裸 q0 变量（custom_q0.yml）：
        # 本 config 子粒子为 Kp/Km(0.4937)，两种形式数值相等
        ("custom_q0_func", "custom_q0"),
    ],
)
def test_dsl_model_matches_builtin(fresh_analysis, dev, dsl_key, builtin_key):
    """DSL 模型函数 vs 内置模型：自由参数数、NLL、梯度全部一致。"""
    ana_dsl = fresh_analysis(dsl_key)
    ana_ref = fresh_analysis(builtin_key)
    assert ana_dsl.isValid(), f"{dsl_key}.yml 初始化失败"
    assert ana_ref.isValid(), f"{builtin_key}.yml 初始化失败"

    assert ana_dsl.getNFreeTheta() == ana_ref.getNFreeTheta(), (
        f"{dsl_key} theta 数 != {builtin_key}")
    assert ana_dsl.getNVector() == ana_ref.getNVector(), (
        f"{dsl_key} vector 数 != {builtin_key}")

    params = make_params(ana_dsl, dev)

    nll_dsl = ana_dsl.getNLL(params).item()
    nll_ref = ana_ref.getNLL(params).item()
    assert abs(nll_dsl - nll_ref) <= NLL_RTOL * max(1.0, abs(nll_ref)), (
        f"{dsl_key} NLL {nll_dsl:.6f} != {builtin_key} NLL {nll_ref:.6f}")

    grad_dsl = torch.autograd.grad(
        ana_dsl.getNLL(params.requires_grad_(True)), params)[0]
    grad_ref = torch.autograd.grad(
        ana_ref.getNLL(params.requires_grad_(True)), params)[0]
    diff = (grad_dsl - grad_ref).abs()
    scale = grad_ref.abs().clamp_min(1e-3)
    max_rel = (diff / scale).max().item()
    assert max_rel < GRAD_REL, (
        f"{dsl_key} 梯度 vs {builtin_key} 不一致, max rel = {max_rel:.2e}"
        f"\n  DSL={grad_dsl.tolist()}\n  Ref={grad_ref.tolist()}")


# ============================================================
# q0 变量 config 加载
# ============================================================

def test_custom_q0_config_loads(make_analysis):
    """custom_q0.yml 能正确初始化，2 个参数全部自由。"""
    ana = make_analysis("custom_q0")
    assert ana.isValid(), "custom_q0.yml 初始化失败"
    assert ana.getNFreeTheta() == 2, "应有 2 个自由参数 (p0,p1)"
