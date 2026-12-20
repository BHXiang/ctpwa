"""L1 debug 层：NLL / autograd 梯度 / FD 比对 / Hessian 对称性最小 smoke。

层：debug（debug_core）。抓的 bug：NLL 出 NaN/1e30 哨兵、autograd 图断裂或梯度
非有限/全零、解析梯度与中心差分不一致（链式法则/符号错）、Hessian 非有限或
不对称（耦合块/θ 块装配错）。
环境：后端通用（``dev`` fixture；config=simple/eff2，CPU/CUDA 构建都应运行）。
时间目标 ≤10s；完整 NLL/梯度/Hessian/FD 矩阵在 functional/test_nll_grad_hessian.py。
"""

import math

import pytest
import torch

import ctpwa
from support.asserts import assert_all, assert_finite
from support.params import make_params

pytestmark = pytest.mark.debug_core

SMOKE_CONFIGS = ["simple", "eff2"]

# 与 test_numerical.py 一致：中心差分步长 / 梯度相对容差。
FD_REL_STEP = 1e-3
FD_ABS_STEP = 5e-4
GRAD_RTOL = 5e-3
HESSIAN_SYM_ATOL = 1e-6


def _ctx(config_key: str, ana, params) -> dict:
    return {
        "backend": ctpwa.backend(),
        "config": config_key,
        "nVector": ana.getNVector(),
        "nTheta": ana.getNFreeTheta(),
        "params_shape": tuple(params.shape),
        "device": str(params.device),
    }


def _fd_gradient(ana, params) -> torch.Tensor:
    """中心差分梯度（CPU 扰动，再搬到 params 设备求 NLL）。"""
    p_cpu = params.detach().cpu().double()
    grad = torch.zeros_like(p_cpu)
    for i in range(p_cpu.numel()):
        # 小耦合参数 (|p|~0.005) 时 rel=1e-3 的绝对步长太小，需绝对下限。
        step = max(abs(p_cpu[i].item()) * FD_REL_STEP, FD_ABS_STEP)
        p_plus = p_cpu.clone()
        p_minus = p_cpu.clone()
        p_plus[i] += step
        p_minus[i] -= step
        nll_plus = ana.getNLL(p_plus.to(params.device)).item()
        nll_minus = ana.getNLL(p_minus.to(params.device)).item()
        grad[i] = (nll_plus - nll_minus) / (2 * step)
    return grad


@pytest.mark.parametrize("config_key", SMOKE_CONFIGS)
def test_nll_and_autograd_grad_smoke(make_analysis, dev, config_key):
    """NLL 有限（非 NaN/哨兵），且 autograd 梯度形状正确、有限、非全零。"""
    ana = make_analysis(config_key)
    p = make_params(ana, dev)
    ctx = _ctx(config_key, ana, p)

    nll = ana.getNLL(p)
    val = float(nll.item())
    assert math.isfinite(val), f"NLL 非有限: {val!r}; {ctx}"
    assert abs(val) < 1e11, f"NLL={val!r} 落到 NaN 哨兵 (1e30); {ctx}"

    q = p.detach().clone().requires_grad_(True)
    nll_q = ana.getNLL(q)
    assert nll_q.requires_grad, f"getNLL 应保留 autograd 图; {ctx}"
    grad = torch.autograd.grad(nll_q, q)[0]
    assert grad.shape == p.shape, (
        f"autograd 梯度形状 {tuple(grad.shape)} != params {tuple(p.shape)}; {ctx}"
    )
    assert_finite(grad, name="autograd grad", context=ctx)
    assert_all(
        float(grad.abs().max()) > 0.0,
        msg="autograd 梯度不应全为 0",
        context=ctx,
    )


@pytest.mark.parametrize("config_key", SMOKE_CONFIGS)
def test_hessian_symmetric_finite_smoke(make_analysis, dev, config_key):
    """Hessian 形状正确、有限且对称（H_ij == H_ji）。"""
    ana = make_analysis(config_key)
    p = make_params(ana, dev)
    ctx = _ctx(config_key, ana, p)

    H = ana.getHessian(p).detach().cpu().double()
    n = ana.getNParams()
    assert tuple(H.shape) == (n, n), (
        f"Hessian 形状 {tuple(H.shape)} != ({n}, {n}); {ctx}"
    )
    assert_finite(H, name="Hessian", context=ctx)
    asym = float((H - H.T).abs().max())
    scale = max(1.0, float(H.abs().max()))
    assert_all(
        asym <= HESSIAN_SYM_ATOL * scale,
        msg=(
            f"Hessian 不对称: max|H-H^T|={asym:.3e} > "
            f"{HESSIAN_SYM_ATOL * scale:.3e} (tol={HESSIAN_SYM_ATOL:g}*scale)"
        ),
        context=ctx,
    )


@pytest.mark.parametrize("config_key", SMOKE_CONFIGS)
def test_gradient_matches_fd_smoke(fresh_analysis, dev, config_key):
    """autograd 梯度 vs 中心差分（排除固定参考位 v_0 的 Re/Im）。"""
    # FD 会扰动 θ 并改写 recorded theta → 用函数级 fresh_analysis，避免污染共享实例
    ana = fresh_analysis(config_key)
    p = make_params(ana, dev)
    ctx = _ctx(config_key, ana, p)
    q = p.detach().clone().requires_grad_(True)
    nll = ana.getNLL(q)
    grad_ad = torch.autograd.grad(nll, q)[0].detach().cpu().double()
    grad_fd = _fd_gradient(ana, p)

    n_vec = ana.getNVector()
    mask = torch.ones_like(grad_ad, dtype=torch.bool)
    mask[0] = False      # v_0 实部固定
    mask[n_vec] = False  # v_0 虚部固定
    assert mask.any(), f"{config_key}: 没有可比较的自由坐标; {ctx}"

    diff = (grad_ad - grad_fd).abs()
    scale = grad_ad.abs().clamp_min(1e-6)
    rel = diff[mask] / scale[mask]
    max_rel = float(rel.max())
    worst = int(rel.argmax())
    assert_all(
        max_rel < GRAD_RTOL,
        msg=(
            f"梯度 vs FD 最大相对误差 {max_rel:.3e} > {GRAD_RTOL:g}; "
            f"AD={grad_ad[mask][worst].item():.6e}, "
            f"FD={grad_fd[mask][worst].item():.6e}"
        ),
        context=ctx,
    )
    # 同时保证 FD 数值本身有限。
    assert_finite(grad_fd, name="FD grad", context=ctx)
