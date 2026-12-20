"""L1 debug 层：Objective 公开入口与合成项 value/grad/Hessian 最小 smoke。

层：debug（debug_core）。抓的 bug：``analysis.getObjective()`` 入口缺失/与 NLL 不
一致、value 破坏 autograd 图、合成项（QuadraticPenaltyTerm / GaussianConstraintTerm）
的 value/gradient/Hessian 解析公式错、term 管理（增删/重名/空目标/非法参数）不
fail-fast。
环境：后端通用（``dev`` fixture；config=simple；合成项为纯解析二次型）。
完整 Objective/nuisance/FD/writeResult 不变在 functional/test_objective_api.py 与
scenarios/test_objective_process.py。
"""

import pytest
import torch

import ctpwa
from support.asserts import assert_all, assert_close, assert_finite
from support.params import make_params

pytestmark = pytest.mark.debug_core


def _ctx(ana, p) -> dict:
    return {
        "backend": ctpwa.backend(),
        "config": "simple",
        "nParams": ana.getNParams(),
        "params_shape": tuple(p.shape),
    }


def test_objective_public_entry_smoke(make_analysis, dev):
    """analysis.getObjective() 默认 NLL 项：value/gradient/Hessian 与 NLL/autograd 一致。"""
    ana = make_analysis("simple")
    p = make_params(ana, dev)
    ctx = _ctx(ana, p)
    n = ana.getNParams()

    obj = ana.getObjective()
    assert obj.hasNll is True, f"默认 Objective 应含 NLL 项; {ctx}"
    assert list(obj.termNames) == ["nll"], f"默认 termNames={list(obj.termNames)}; {ctx}"
    assert obj.nParams == n and obj.nModelParams == n and obj.nNuisanceParams == 0, (
        f"Objective 参数布局异常: nParams={obj.nParams}, nModel={obj.nModelParams}, "
        f"nNuisance={obj.nNuisanceParams}; {ctx}"
    )
    assert len(obj.paramNames) == n, f"paramNames 长度 {len(obj.paramNames)} != {n}; {ctx}"

    nll_ref = ana.getNLL(p).detach()
    p_grad = p.detach().clone().requires_grad_(True)
    value = obj.value(p_grad)
    assert value.requires_grad, f"Objective.value 应保持可微图; {ctx}"
    assert_close(
        value.detach(), nll_ref, rtol=1e-9, atol=1e-8,
        name="Objective.value vs getNLL", context=ctx,
    )
    value.backward()
    grad_back = p_grad.grad.detach()
    assert grad_back.shape == p.shape, (
        f"value.backward 梯度形状 {tuple(grad_back.shape)} != {tuple(p.shape)}; {ctx}"
    )
    assert_finite(grad_back, name="value.backward grad", context=ctx)

    grad = obj.gradient(p)
    assert grad.shape == p.shape, (
        f"Objective.gradient 形状 {tuple(grad.shape)} != {tuple(p.shape)}; {ctx}"
    )
    assert_close(
        grad, grad_back, rtol=1e-9, atol=1e-8,
        name="Objective.gradient vs value.backward", context=ctx,
    )

    hess = obj.hessian(p)
    assert tuple(hess.shape) == (n, n), (
        f"Objective.hessian 形状 {tuple(hess.shape)} != ({n}, {n}); {ctx}"
    )
    assert_finite(hess, name="Objective.hessian", context=ctx)
    h_cpu = hess.detach().cpu().double()
    asym = float((h_cpu - h_cpu.T).abs().max())
    assert_all(
        asym <= 1e-6 * max(1.0, float(h_cpu.abs().max())),
        msg=f"Objective.hessian 不对称: max|H-H^T|={asym:.3e}",
        context=ctx,
    )


@pytest.mark.internal
def test_quadratic_penalty_term_smoke(make_analysis, dev):
    """QuadraticPenaltyTerm: 解析 value/gradient/Hessian 与闭式公式一致，且可 backward。"""
    ana = make_analysis("simple")
    p = make_params(ana, dev)
    ctx = _ctx(ana, p)
    n = ana.getNParams()
    idx = [0, 2]
    center = [1.25, -0.4]
    weight = [2.0, 3.0]

    obj = ana.getObjective(include_nll=False)
    assert obj.hasNll is False and list(obj.termNames) == [], (
        f"include_nll=False 应无 term; hasNll={obj.hasNll}, terms={list(obj.termNames)}"
    )
    quad = ctpwa._internal.QuadraticPenaltyTerm(idx, center, weight)
    assert quad.name == "quadratic", f"term name={quad.name!r}"
    assert list(quad.indices) == idx, f"indices={list(quad.indices)}"
    assert list(quad.center) == [pytest.approx(c) for c in center]
    assert list(quad.weight) == [pytest.approx(w) for w in weight]
    obj.addTerm(quad, "quad")
    assert list(obj.termNames) == ["quad"] and obj.hasNll is False

    idx_t = torch.tensor(idx, dtype=torch.long, device=dev)
    c_t = torch.tensor(center, dtype=torch.float64, device=dev)
    w_t = torch.tensor(weight, dtype=torch.float64, device=dev)
    diff = p.detach()[idx_t] - c_t
    exp_val = 0.5 * (w_t * diff * diff).sum()
    exp_grad = torch.zeros_like(p.detach())
    exp_grad.index_add_(0, idx_t, w_t * diff)
    exp_hess = torch.zeros((n, n), dtype=torch.float64, device=dev)
    diag = torch.zeros(n, dtype=torch.float64, device=dev)
    diag.index_add_(0, idx_t, w_t)
    exp_hess.diagonal().copy_(diag)

    assert_close(obj.value(p), exp_val, rtol=1e-12, atol=1e-12,
                 name="quad value", context=ctx)
    assert_close(obj.gradient(p), exp_grad, rtol=1e-12, atol=1e-12,
                 name="quad gradient", context=ctx)
    assert_close(obj.hessian(p), exp_hess, rtol=1e-12, atol=1e-12,
                 name="quad hessian", context=ctx)

    # 合成项 value 必须可微（无 NLL 也能喂给拟合器闭包）
    pr = p.detach().clone().requires_grad_(True)
    v = obj.value(pr)
    assert v.requires_grad, f"quad value 应保持可微图; {ctx}"
    v.backward()
    assert_close(pr.grad, exp_grad, rtol=1e-12, atol=1e-12,
                 name="quad value.backward", context=ctx)


@pytest.mark.internal
def test_gaussian_constraint_term_smoke(make_analysis, dev):
    """GaussianConstraintTerm + 公开便捷入口：合成项可叠加，value/grad/Hessian 精确。"""
    ana = make_analysis("simple")
    p = make_params(ana, dev)
    ctx = _ctx(ana, p)
    n = ana.getNParams()

    obj = ana.getObjective(include_nll=False)
    gauss = ctpwa._internal.GaussianConstraintTerm([2], 0.1, 0.25)
    assert gauss.name == "gaussian", f"term name={gauss.name!r}"
    assert list(gauss.mean) == [pytest.approx(0.1)]
    assert list(gauss.sigma) == [pytest.approx(0.25)]
    obj.addTerm(gauss, "g")
    obj.addQuadraticPenalty([1], -0.5, 3.0, "q1")
    obj.addGaussianConstraint([0], 0.25, 2.0, "g0")
    assert list(obj.termNames) == ["g", "q1", "g0"], f"termNames={list(obj.termNames)}"

    # 闭式期望：g: 0.5*((p2-0.1)/0.25)^2; q1: 0.5*3*(p1+0.5)^2; g0: 0.5*((p0-0.25)/2)^2
    d0, d1, d2 = p[0] - 0.25, p[1] + 0.5, p[2] - 0.1
    exp_val = 0.5 * (d2 / 0.25) ** 2 + 0.5 * 3.0 * d1**2 + 0.5 * (d0 / 2.0) ** 2
    exp_grad = torch.zeros_like(p.detach())
    exp_grad[0] = d0 / 4.0
    exp_grad[1] = 3.0 * d1
    exp_grad[2] = d2 / (0.25**2)
    exp_hess = torch.zeros((n, n), dtype=torch.float64, device=dev)
    exp_hess[0, 0] = 1.0 / 4.0
    exp_hess[1, 1] = 3.0
    exp_hess[2, 2] = 1.0 / (0.25**2)

    assert_close(obj.value(p), exp_val, rtol=1e-12, atol=1e-12,
                 name="mixed synthetic value", context=ctx)
    assert_close(obj.gradient(p), exp_grad, rtol=1e-12, atol=1e-12,
                 name="mixed synthetic gradient", context=ctx)
    assert_close(obj.hessian(p), exp_hess, rtol=1e-12, atol=1e-12,
                 name="mixed synthetic hessian", context=ctx)

    # removeTerm / clearTerms：移除后只剩两项，再清空后显式报错。
    obj.removeTerm("g")
    assert list(obj.termNames) == ["q1", "g0"], f"removeTerm 后 terms={list(obj.termNames)}"
    exp_val_after = exp_val - 0.5 * (d2 / 0.25) ** 2
    assert_close(obj.value(p), exp_val_after, rtol=1e-12, atol=1e-12,
                 name="value after removeTerm", context=ctx)
    obj.clearTerms()
    assert list(obj.termNames) == [] and obj.hasNll is False
    with pytest.raises(RuntimeError, match="no likelihood terms"):
        obj.value(p)


@pytest.mark.internal
def test_objective_synthetic_errors_smoke(make_analysis, dev):
    """空目标/非法 term 名/非法构造/越界下标/参数形状错误均显式 fail-fast。"""
    ana = make_analysis("simple")
    p = make_params(ana, dev)
    ctx = _ctx(ana, p)

    # 无 term 时显式报错
    empty = ana.getObjective(include_nll=False)
    for fn in (empty.value, empty.gradient, empty.hessian):
        with pytest.raises(RuntimeError, match="no likelihood terms"):
            fn(p)
    with pytest.raises(RuntimeError, match="no likelihood terms"):
        empty.evaluate(p)

    # 显式重名报错 / 删除不存在 term 报错
    obj = ana.getObjective(include_nll=False)
    obj.addTerm(ctpwa._internal.QuadraticPenaltyTerm([0], 0.0, 1.0), "quad")
    with pytest.raises(RuntimeError, match="duplicate term name"):
        obj.addTerm(ctpwa._internal.QuadraticPenaltyTerm([0], 0.0, 1.0), "quad")
    with pytest.raises(RuntimeError, match="no term named"):
        obj.removeTerm("does_not_exist")

    # 非法构造：sigma<=0 / 负下标
    with pytest.raises((ValueError, RuntimeError)):
        ctpwa._internal.GaussianConstraintTerm([0], 0.0, 0.0)
    with pytest.raises((ValueError, RuntimeError)):
        ctpwa._internal.GaussianConstraintTerm([0], 0.0, -1.0)
    with pytest.raises((ValueError, RuntimeError)):
        ctpwa._internal.QuadraticPenaltyTerm([-1], 0.0, 1.0)

    # 越界下标在求值时显式报错
    n = ana.getNParams()
    bad = ana.getObjective(include_nll=False)
    bad.addTerm(ctpwa._internal.QuadraticPenaltyTerm([n], 0.0, 1.0))
    with pytest.raises((RuntimeError, IndexError), match="out of range"):
        bad.value(p)

    # 参数校验：float32 / 维度 / 长度
    ok = ana.getObjective()
    with pytest.raises(RuntimeError):
        ok.value(p.float())
    with pytest.raises(RuntimeError):
        ok.value(p.reshape(2, -1))
    with pytest.raises(RuntimeError):
        ok.value(p[:-1])
    with pytest.raises(RuntimeError):
        ok.gradient(p[:-1])
    with pytest.raises(RuntimeError):
        ok.hessian(p[:-1])
