"""L2 功能合同：Objective 公共/内部 API、合成项、nuisance 布局、坐标与生命周期。

抓什么 bug：
  * Objective 参数布局（[全部 Re | 全部 Im | θ | nuisance]）与 ``getParamNames`` 顺序/
    坐标映射错位；合成项解析 value/grad/Hessian 或加和/增删/替换/非法下标错误；
  * nuisance 只扩展 Objective 布局，不得进入 DecayInfo/ParameterPlan/getParamNames；
  * Python 侧 keep_alive 缺失导致 Objective 悬空 backend 或 keep_alive 环泄漏；
  * 公共面只应通过 ``analysis.getObjective()`` 使用目标，内部类留在 ``ctpwa._internal``。

所需环境：后端通用（``dev``）；无 ROOT 依赖；使用内部 Objective/term 类或
``_fit_plan`` 的用例标 ``internal``。

来源：``tests/test_phase4_objective.py`` 的 API/合成项/nuisance/坐标/keep_alive 用例。
基线/FD/writeResult 过程用例在 ``tests/scenarios/test_objective_process.py``；静态分层
在 ``tests/contracts/test_objective_static.py``。
"""

from __future__ import annotations

import gc
import sys
import weakref

import pytest
import torch

import ctpwa
from support.asserts import assert_close
from support.ledger import fit_plan
from support.params import make_params
from support.paths import config_path


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _is_cpu():
    return str(ctpwa.backend()) == "cpu"


def _tol(cpu_value, gpu_value):
    return cpu_value if _is_cpu() else gpu_value


def _assert_close(actual, expected, what, *, rtol=None, atol=None):
    """与旧测试同口径的容差（CPU 更紧、GPU 放宽）委托给 support.asserts。"""
    rtol = _tol(1e-10, 1e-7) if rtol is None else rtol
    atol = _tol(1e-9, 1e-6) if atol is None else atol
    assert_close(actual, expected, rtol=rtol, atol=atol, name=what)


def _ad_grad(ana, p):
    q = p.detach().clone().requires_grad_(True)
    nll = ana.getNLL(q)
    return nll.detach(), torch.autograd.grad(nll, q)[0].detach()


def _plan_snapshot(ana):
    import json

    return json.dumps(fit_plan(ana), sort_keys=True, default=str)


def _full_model_names(ana):
    """Objective 完整模型参数布局名：[全部 Re | 全部 Im | θ]。

    ana.getParamNames() 的公共约定是「每自由复耦合 1 名 + 每自由 θ 1 名」
    （长度 nVector+nTheta）；Objective 参数布局是 [Re_0..Re_{n-1},
    Im_0..Im_{n-1}, θ...]（长度 2*nVector+nTheta），所以 AnalysisModelBackend
    按顺序展开为全部 Re(raw[i])、全部 Im(raw[i])、theta 名（不是逐耦合交错）。
    """
    raw = list(ana.getParamNames())
    nv = ana.getNVector()
    nt = ana.getNFreeTheta()
    n = ana.getNParams()
    if len(raw) == n:
        return raw
    assert len(raw) == nv + nt, (
        f"unexpected getParamNames size {len(raw)} (nVector={nv}, nTheta={nt}, "
        f"nParams={n})"
    )
    out = [f"Re({raw[i]})" for i in range(nv)]
    out += [f"Im({raw[i]})" for i in range(nv)]
    out += raw[nv:]
    assert len(out) == n
    return out


# ---------------------------------------------------------------------------
# 1) 构造与 VSPACE 基线
# ---------------------------------------------------------------------------
@pytest.mark.internal
def test_objective_module_constructor_and_vspace(fresh_analysis, dev):
    """ctpwa._internal.Objective(analysis, ...) 构造与 fit_mode=VSPACE 基线一致。"""
    ana = fresh_analysis("simple", fit_mode=1)  # VSPACE
    n = ana.getNParams()
    p = make_params(ana, dev)
    nll_ref, grad_ref = _ad_grad(ana, p)
    hess_ref = ana.getHessian(p)

    obj = ctpwa._internal.Objective(ana)
    assert obj.nParams == n and obj.nModelParams == n
    assert obj.nNuisanceParams == 0 and bool(obj.hasNll) is True
    assert list(obj.termNames) == ["nll"]
    assert list(obj.paramNames) == _full_model_names(ana)
    assert len(obj.paramNames) == n
    _assert_close(obj.value(p), nll_ref, "VSPACE Objective value", atol=_tol(1e-10, 1e-6))
    _assert_close(obj.gradient(p), grad_ref, "VSPACE Objective gradient")
    _assert_close(obj.hessian(p), hess_ref, "VSPACE Objective Hessian")

    obj_nuis = ctpwa._internal.Objective(ana, ["nuis"], False)
    assert obj_nuis.nParams == n + 1 and obj_nuis.nNuisanceParams == 1
    assert obj_nuis.hasNll is False and list(obj_nuis.termNames) == []
    assert obj_nuis.paramNames[-1] == "nuis"
    assert len(obj_nuis.paramNames) == n + 1

    obj_nll_nuis = ctpwa._internal.Objective(ana, nuisance_names=["nuis"], include_nll=True)
    assert obj_nll_nuis.hasNll is True and list(obj_nll_nuis.termNames) == ["nll"]
    assert obj_nll_nuis.paramNames[-1] == "nuis"


# ---------------------------------------------------------------------------
# 2) 多耦合 paramNames 顺序（[全部 Re | 全部 Im | θ]）与坐标映射
# ---------------------------------------------------------------------------
@pytest.mark.internal
@pytest.mark.parametrize("config_key", ["with_trans", "eff2", "constraints_free"])
def test_objective_param_names_multi_coupling_order_and_coordinates(
    fresh_analysis, dev, config_key
):
    """多耦合（nVector>=2）时 paramNames 必须是 [全部 Re | 全部 Im | θ]，
    并通过独立 name→坐标映射与合成项梯度/Hessian 验证名字与参数下标对应。
    """
    ana = fresh_analysis(config_key)
    raw = list(ana.getParamNames())
    nv = ana.getNVector()
    nt = ana.getNFreeTheta()
    n = ana.getNParams()
    assert nv >= 2, f"{config_key}: 本回归要求 nVector>=2，实际 {nv}"
    assert len(raw) == nv + nt
    assert n == 2 * nv + nt

    # 独立于 _full_model_names 的显式顺序断言：先全部 Re，再全部 Im，最后 θ。
    expected = (
        [f"Re({raw[i]})" for i in range(nv)]
        + [f"Im({raw[i]})" for i in range(nv)]
        + raw[nv:]
    )
    assert len(expected) == n

    obj = ana.getObjective(include_nll=False)
    assert list(obj.paramNames) == expected
    assert list(obj.paramNames[:nv]) == [f"Re({raw[i]})" for i in range(nv)]
    assert list(obj.paramNames[nv : 2 * nv]) == [f"Im({raw[i]})" for i in range(nv)]
    assert list(obj.paramNames[2 * nv :]) == raw[nv:]
    assert list(ana.getParamNames()) == raw  # 公共 API 顺序/内容不变
    assert list(ana.getObjective().paramNames) == expected  # 默认 NLL Objective 同布局

    # 独立 name→全局下标映射：Re(raw_i)->i, Im(raw_i)->nv+i, theta raw_j->nv+j。
    name_to_idx = {}
    for i in range(nv):
        name_to_idx[f"Re({raw[i]})"] = i
        name_to_idx[f"Im({raw[i]})"] = nv + i
    for j in range(nv, nv + nt):
        name_to_idx[raw[j]] = nv + j
    assert set(name_to_idx) == set(expected)
    for k in range(n):
        assert name_to_idx[obj.paramNames[k]] == k, (
            f"{config_key}: paramNames[{k}]={obj.paramNames[k]} 与坐标映射不符"
        )

    # 用合成项在全局下标 1 / nv+1 / 2*nv 上验证「名字 ↔ 值/梯度/Hessian 坐标」。
    i_re, i_im, i_th = 1, nv + 1, 2 * nv
    assert obj.paramNames[i_re] == f"Re({raw[1]})"
    assert obj.paramNames[i_im] == f"Im({raw[1]})"
    assert obj.paramNames[i_th] == raw[nv]
    obj.addTerm(ctpwa._internal.GaussianConstraintTerm([i_re], 0.25, 2.0), "g_re")
    obj.addTerm(ctpwa._internal.QuadraticPenaltyTerm([i_im], -0.5, 3.0), "q_im")
    obj.addTerm(ctpwa._internal.QuadraticPenaltyTerm([i_th], 0.75, 5.0), "q_th")

    p = torch.zeros(n, dtype=torch.float64, device=dev)
    for k in range(n):
        p[k] = 0.1 * (k + 1)
    p[i_re] = 0.8
    p[i_im] = 0.2
    p[i_th] = 1.5

    expected_v = (
        0.5 * ((0.8 - 0.25) / 2.0) ** 2
        + 0.5 * 3.0 * (0.2 + 0.5) ** 2
        + 0.5 * 5.0 * (1.5 - 0.75) ** 2
    )
    expected_g = torch.zeros(n, dtype=torch.float64, device=dev)
    expected_g[i_re] = (0.8 - 0.25) / 4.0
    expected_g[i_im] = 3.0 * (0.2 + 0.5)
    expected_g[i_th] = 5.0 * (1.5 - 0.75)
    expected_H = torch.zeros((n, n), dtype=torch.float64, device=dev)
    expected_H[i_re, i_re] = 1.0 / 4.0
    expected_H[i_im, i_im] = 3.0
    expected_H[i_th, i_th] = 5.0

    _assert_close(obj.value(p), expected_v, f"{config_key} synthetic value")
    _assert_close(obj.gradient(p), expected_g, f"{config_key} synthetic gradient")
    _assert_close(obj.hessian(p), expected_H, f"{config_key} synthetic hessian")
    nz = torch.nonzero(expected_g != 0).flatten().tolist()
    assert nz == [i_re, i_im, i_th]
    assert [obj.paramNames[k] for k in nz] == [
        f"Re({raw[1]})",
        f"Im({raw[1]})",
        raw[nv],
    ]

    # nuisance 追加在完整模型布局之后，不扰动 [Re|Im|θ]。
    obj_nuis = ana.getObjective(nuisance_names=["nuis"], include_nll=False)
    assert list(obj_nuis.paramNames) == expected + ["nuis"]
    assert len(obj_nuis.paramNames) == obj_nuis.nParams == n + 1
    assert obj_nuis.paramNames[2 * nv] == raw[nv]
    assert obj_nuis.paramNames[-1] == "nuis"


# ---------------------------------------------------------------------------
# 3) keep_alive 生命周期
# ---------------------------------------------------------------------------
@pytest.mark.internal
def test_objective_keep_alive_analysis_lifetime(dev):
    """Python Objective 必须持有 analysis 生命周期（keep_alive），避免悬空 backend。

    同时覆盖两条 Python 入口：
      * analysis.getObjective()  → main.cu 绑定 keep_alive<0, 1>()（Objective 持有 self/analysis）
      * ctpwa._internal.Objective(analysis) → ObjectiveBindings.cu 手工 __init__ 的 keep_alive<1, 2>()
    并验证全部 Objective 释放后 analysis 可正常回收（无 keep_alive 环泄漏）。
    """
    ana = ctpwa.analysis(str(config_path("simple")))
    p = make_params(ana, dev)
    nll_ref, grad_ref = _ad_grad(ana, p)

    rc0 = sys.getrefcount(ana)
    obj_get = ana.getObjective()
    rc1 = sys.getrefcount(ana)
    obj_ctor = ctpwa._internal.Objective(ana)
    rc2 = sys.getrefcount(ana)
    # 先断言 keep_alive 已生效，再 del ana；若未生效则在此清晰失败而非悬空求值。
    assert rc1 >= rc0 + 1, (
        "analysis.getObjective 必须通过 keep_alive<0,1> 让 Objective 持有 analysis: "
        f"refcount {rc0} -> {rc1}"
    )
    assert rc2 >= rc0 + 2, (
        "ctpwa._internal.Objective(ana) 必须通过 keep_alive<1,2> 持有 analysis: "
        f"refcount {rc0} -> {rc2}"
    )

    ref = weakref.ref(ana)
    del ana
    gc.collect()
    assert ref() is not None, "Objective 仍存活时 analysis 不应被回收"

    # del ana 后两个 Objective 仍可安全 value/gradient（backend 未悬空）。
    _assert_close(
        obj_get.value(p), nll_ref, "getObjective value after del ana",
        atol=_tol(1e-10, 1e-6),
    )
    _assert_close(
        obj_get.gradient(p), grad_ref, "getObjective gradient after del ana"
    )
    _assert_close(
        obj_ctor.value(p), nll_ref, "Objective(ana) value after del ana",
        atol=_tol(1e-10, 1e-6),
    )
    _assert_close(
        obj_ctor.gradient(p), grad_ref, "Objective(ana) gradient after del ana"
    )

    # 释放一个 Objective：analysis 仍由另一个持有；全部释放后可回收。
    del obj_get
    gc.collect()
    assert ref() is not None, "仍有 Objective 存活时 analysis 不应被回收"
    _assert_close(
        obj_ctor.value(p), nll_ref, "Objective(ana) value after del obj_get",
        atol=_tol(1e-10, 1e-6),
    )

    del obj_ctor
    gc.collect()
    gc.collect()
    assert ref() is None, "所有 Objective 释放后 analysis 应可回收"


# ---------------------------------------------------------------------------
# 4) 合成项：解析 value/grad/Hessian、可替换、与 NLL 精确加和
# ---------------------------------------------------------------------------
@pytest.mark.internal
def test_synthetic_terms_only_and_replacement(fresh_analysis, dev):
    ana = fresh_analysis("simple")
    n = ana.getNParams()
    p = make_params(ana, dev)

    obj = ana.getObjective(include_nll=False)
    assert obj.hasNll is False
    assert obj.nParams == n and obj.nModelParams == n and obj.nNuisanceParams == 0
    assert list(obj.termNames) == []

    # 无 term 时显式报错
    for fn in (obj.value, obj.gradient, obj.hessian):
        with pytest.raises(RuntimeError, match="no likelihood terms"):
            fn(p)
    with pytest.raises(RuntimeError, match="no likelihood terms"):
        obj.evaluate(p)

    idx = [0, 2]
    center = [1.25, -0.4]
    weight = [2.0, 3.0]
    idx_t = torch.tensor(idx, dtype=torch.long, device=dev)
    c_t = torch.tensor(center, dtype=torch.float64, device=dev)
    w_t = torch.tensor(weight, dtype=torch.float64, device=dev)

    quad = ctpwa._internal.QuadraticPenaltyTerm(idx, center, weight)
    assert quad.name == "quadratic"
    assert list(quad.indices) == idx
    assert list(quad.center) == [pytest.approx(c) for c in center]
    assert list(quad.weight) == [pytest.approx(w) for w in weight]
    obj.addTerm(quad, "quad")
    assert list(obj.termNames) == ["quad"]
    assert obj.hasNll is False

    def q_expected():
        diff = p[idx_t] - c_t
        return 0.5 * (w_t * diff * diff).sum()

    def q_grad_expected():
        g = torch.zeros_like(p)
        diff = p[idx_t] - c_t
        g.index_add_(0, idx_t, w_t * diff)
        return g

    def q_hess_expected():
        H = torch.zeros((n, n), dtype=torch.float64, device=dev)
        diag = torch.zeros(n, dtype=torch.float64, device=dev)
        diag.index_add_(0, idx_t, w_t)
        H.diagonal().copy_(diag)
        return H

    _assert_close(obj.value(p), q_expected(), "quad value")
    _assert_close(obj.gradient(p), q_grad_expected(), "quad gradient")
    _assert_close(obj.hessian(p), q_hess_expected(), "quad hessian")

    # 合成项 value 必须可微（无 NLL 也能喂给拟合器闭包）
    pr = p.clone().requires_grad_(True)
    v = obj.value(pr)
    assert v.requires_grad
    v.backward()
    _assert_close(pr.grad, q_grad_expected(), "quad value.backward")

    # 标量广播：center/weight 标量
    q1 = ctpwa._internal.QuadraticPenaltyTerm([1], 0.75, 4.0)
    assert list(q1.center) == [pytest.approx(0.75)]
    assert list(q1.weight) == [pytest.approx(4.0)]
    obj.addTerm(q1)
    assert list(obj.termNames) == ["quad", "quadratic"]

    # 高斯约束项：等价 weight = 1/sigma^2
    gauss = ctpwa._internal.GaussianConstraintTerm([2], 0.1, 0.25)
    assert gauss.name == "gaussian"
    assert list(gauss.mean) == [pytest.approx(0.1)]
    assert list(gauss.sigma) == [pytest.approx(0.25)]
    obj.addTerm(gauss, "g")
    assert list(obj.termNames) == ["quad", "quadratic", "g"]

    extra_val = 0.5 * (4.0 * (p[1] - 0.75) ** 2) + 0.5 * ((p[2] - 0.1) / 0.25) ** 2
    extra_grad = torch.zeros_like(p)
    extra_grad[1] = 4.0 * (p[1] - 0.75)
    extra_grad[2] = (p[2] - 0.1) / (0.25**2)
    extra_hess = torch.zeros((n, n), dtype=torch.float64, device=dev)
    extra_hess[1, 1] = 4.0
    extra_hess[2, 2] = 1.0 / (0.25**2)

    _assert_close(obj.value(p), q_expected() + extra_val, "mixed value")
    _assert_close(obj.gradient(p), q_grad_expected() + extra_grad, "mixed gradient")
    _assert_close(obj.hessian(p), q_hess_expected() + extra_hess, "mixed hessian")

    # remove / clear / 重名 / 非法项
    obj.removeTerm("quadratic")
    assert list(obj.termNames) == ["quad", "g"]
    _assert_close(obj.value(p), q_expected() + 0.5 * ((p[2] - 0.1) / 0.25) ** 2, "after remove")
    with pytest.raises(RuntimeError, match="no term named"):
        obj.removeTerm("does_not_exist")

    # 显式重名报错；默认名自动去重
    with pytest.raises(RuntimeError, match="duplicate term name"):
        obj.addTerm(ctpwa._internal.QuadraticPenaltyTerm([0], 0.0, 1.0), "quad")

    obj.clearTerms()
    assert list(obj.termNames) == [] and obj.hasNll is False
    with pytest.raises(RuntimeError, match="no likelihood terms"):
        obj.value(p)

    # 移除基础 NLL 项后 hasNll 变 False；再仅用合成项仍可工作
    obj_rm = ana.getObjective()
    assert obj_rm.hasNll is True and list(obj_rm.termNames) == ["nll"]
    obj_rm.removeTerm("nll")
    assert obj_rm.hasNll is False and list(obj_rm.termNames) == []

    with pytest.raises(RuntimeError, match="no likelihood terms"):
        obj_rm.value(p)
    obj_rm.addTerm(ctpwa._internal.QuadraticPenaltyTerm([0], 0.5, 2.0), "q")
    _assert_close(obj_rm.value(p), 0.5 * 2.0 * (p[0] - 0.5) ** 2, "after removing nll term")

    # addGaussianConstraint 便捷入口 + 默认名去重
    obj.addGaussianConstraint([0], 0.0, 1.0)
    obj.addGaussianConstraint([1], 0.0, 2.0)
    assert list(obj.termNames) == ["gaussian", "gaussian_2"]
    _assert_close(
        obj.value(p),
        0.5 * (p[0] / 1.0) ** 2 + 0.5 * (p[1] / 2.0) ** 2,
        "addGaussianConstraint value",
    )

    # 非法构造/非法下标
    with pytest.raises((ValueError, RuntimeError)):
        ctpwa._internal.GaussianConstraintTerm([0], 0.0, 0.0)
    with pytest.raises((ValueError, RuntimeError)):
        ctpwa._internal.GaussianConstraintTerm([0], 0.0, -1.0)
    with pytest.raises((ValueError, RuntimeError)):
        ctpwa._internal.QuadraticPenaltyTerm([-1], 0.0, 1.0)

    obj_bad_idx = ana.getObjective(include_nll=False)
    obj_bad_idx.addTerm(ctpwa._internal.QuadraticPenaltyTerm([n], 0.0, 1.0))
    with pytest.raises((RuntimeError, IndexError), match="out of range"):
        obj_bad_idx.value(p)

    # 参数校验：float32 / 维度 / 长度
    obj_ok = ana.getObjective()
    with pytest.raises(RuntimeError):
        obj_ok.value(p.float())
    with pytest.raises(RuntimeError):
        obj_ok.value(p.reshape(2, -1))
    with pytest.raises(RuntimeError):
        obj_ok.value(p[:-1])
    with pytest.raises(RuntimeError):
        obj_ok.gradient(p[:-1])
    with pytest.raises(RuntimeError):
        obj_ok.hessian(p[:-1])


# ---------------------------------------------------------------------------
# 5) nuisance：只属于 Objective 参数布局
# ---------------------------------------------------------------------------
@pytest.mark.internal
def test_objective_nuisance_layout_and_constraints(fresh_analysis, dev):
    ana = fresh_analysis("simple")
    n_model = ana.getNParams()
    model_names = _full_model_names(ana)
    raw_names = list(ana.getParamNames())
    plan_before = _plan_snapshot(ana)
    base = ana.getObjective()
    obj = ana.getObjective(nuisance_names=["nuis_a", "nuis_b"])

    assert obj.nModelParams == n_model
    assert obj.nNuisanceParams == 2
    assert obj.nParams == n_model + 2
    assert list(obj.nuisanceNames) == ["nuis_a", "nuis_b"]
    assert list(obj.paramNames) == model_names + ["nuis_a", "nuis_b"]
    assert len(obj.paramNames) == obj.nParams
    assert obj.paramNames[n_model] == "nuis_a"
    assert obj.paramNames[-1] == "nuis_b"
    assert list(obj.termNames) == ["nll"] and obj.hasNll is True
    # nuisance 不进入静态模型/参数计划/getParamNames
    assert "nuis_a" not in ana.getParamNames()
    assert list(ana.getParamNames()) == raw_names
    assert ana.getNParams() == n_model
    assert _plan_snapshot(ana) == plan_before

    p_model = make_params(ana, dev)
    nuis = torch.tensor([0.3, -0.7], dtype=torch.float64, device=dev)
    p_full = torch.cat([p_model, nuis])

    nll_ref, grad_model_ref = _ad_grad(ana, p_model)
    hess_ref = ana.getHessian(p_model)

    # 基础（含 nuisance）目标：value 与 NLL 相同；model 块与无 nuisance 相同；
    # nuisance 梯度/Hessian 行列为 0。
    _assert_close(obj.value(p_full), nll_ref, "nuisance base value")
    _assert_close(base.value(p_model), nll_ref, "base value")
    _assert_close(obj.gradient(p_full)[:n_model], grad_model_ref, "nuisance base grad model")
    _assert_close(
        obj.gradient(p_full)[n_model:],
        torch.zeros(2, dtype=torch.float64, device=dev),
        "nuisance base grad zero",
    )
    H_full = obj.hessian(p_full)
    _assert_close(H_full[:n_model, :n_model], hess_ref, "nuisance base H model block")
    _assert_close(
        H_full[n_model:, :],
        torch.zeros(2, n_model + 2, dtype=torch.float64, device=dev),
        "nuisance base H nuisance rows",
    )
    _assert_close(
        H_full[:, n_model:],
        torch.zeros(n_model + 2, 2, dtype=torch.float64, device=dev),
        "nuisance base H nuisance cols",
    )

    # nuisance 高斯约束项：解析加到 nuisance 行/列
    mean = [0.1, -0.2]
    sigma = [0.5, 2.0]
    obj.addTerm(ctpwa._internal.GaussianConstraintTerm([n_model, n_model + 1], mean, sigma), "prior")
    assert list(obj.termNames) == ["nll", "prior"]

    def prior_parts(x):
        d = x - torch.tensor(mean, dtype=torch.float64, device=dev)
        s = torch.tensor(sigma, dtype=torch.float64, device=dev)
        return 0.5 * ((d / s) ** 2).sum(), d / (s * s), 1.0 / (s * s)

    pv, pg, ph = prior_parts(nuis)
    _assert_close(obj.value(p_full), nll_ref + pv, "nuisance+gauss value")
    g_full = obj.gradient(p_full)
    _assert_close(g_full[:n_model], grad_model_ref, "nuisance+gauss grad model")
    _assert_close(g_full[n_model:], pg, "nuisance+gauss grad nuisance")
    H_gauss = obj.hessian(p_full)
    _assert_close(H_gauss[:n_model, :n_model], hess_ref, "nuisance+gauss H model block")
    _assert_close(
        H_gauss[n_model:, n_model:],
        torch.diag(ph),
        "nuisance+gauss H nuisance block",
    )
    _assert_close(
        H_gauss[:n_model, n_model:],
        torch.zeros(n_model, 2, dtype=torch.float64, device=dev),
        "nuisance+gauss H offdiag",
    )

    # 再加一个 model 参数上的约束项：三块都可解析核对
    obj.addGaussianConstraint([0], 0.5, 2.0, name="c0")
    c0 = 0.5 * ((p_full[0] - 0.5) / 2.0) ** 2
    c0_g = torch.zeros_like(p_full)
    c0_g[0] = (p_full[0] - 0.5) / 4.0
    c0_H = torch.zeros_like(H_gauss)
    c0_H[0, 0] = 1.0 / 4.0
    _assert_close(obj.value(p_full), nll_ref + pv + c0, "nuisance+gauss+c0 value")
    _assert_close(obj.gradient(p_full), g_full + c0_g, "nuisance+gauss+c0 grad")
    _assert_close(obj.hessian(p_full), H_gauss + c0_H, "nuisance+gauss+c0 H")

    # value 对完整 [model|nuisance] params 可微：backward 的 model 块为 AD 梯度，
    # nuisance 块为解析约束梯度（验证 NLLTerm 切 model slice + nuisance 项可微）。
    p_req = p_full.clone().requires_grad_(True)
    v = obj.value(p_req)
    assert v.requires_grad
    v.backward()
    expected_grad = torch.cat([grad_model_ref, pg]) + c0_g
    _assert_close(p_req.grad, expected_grad, "nuisance full backward grad")
    _assert_close(p_req.grad, obj.gradient(p_full), "nuisance backward vs analytic")

    # valueAndGrad / evaluate 也遵循完整参数布局
    v2, g2 = obj.valueAndGrad(p_full)
    _assert_close(v2, obj.value(p_full), "nuisance valueAndGrad value")
    _assert_close(g2, obj.gradient(p_full), "nuisance valueAndGrad grad")
    ev = obj.evaluate(p_full)
    _assert_close(ev.hessian, obj.hessian(p_full), "nuisance evaluate H")

    # 参数长度/dtype 校验（缺 nuisance 或多余）
    with pytest.raises(RuntimeError, match="size mismatch"):
        obj.value(p_model)
    with pytest.raises(RuntimeError, match="size mismatch"):
        obj.gradient(torch.cat([p_full, nuis[:1]]))
    with pytest.raises(RuntimeError):
        obj.hessian(p_full.float())
    if dev.type == "cuda":
        with pytest.raises(RuntimeError, match="device"):
            obj.value(p_full.cpu())

    # nuisance 名非法：空/重复/与 model 参数冲突
    with pytest.raises(RuntimeError):
        ana.getObjective(nuisance_names=[""])
    with pytest.raises(RuntimeError, match="duplicate nuisance"):
        ana.getObjective(nuisance_names=["n", "n"])
    with pytest.raises(RuntimeError, match="collides"):
        ana.getObjective(nuisance_names=[model_names[0]])
    with pytest.raises(RuntimeError, match="collides"):
        ana.getObjective(nuisance_names=[model_names[-1]])

    # 多次 Objective 互不影响；plan/参数名始终不变
    _assert_close(ana.getNLL(p_model), nll_ref, "analysis NLL after nuisance objective")
    assert _plan_snapshot(ana) == plan_before
    assert ana.getNParams() == n_model


def test_objective_nuisance_without_nll_synthetic(fresh_analysis, dev):
    """include_nll=False + nuisance：只用合成项（不触发后端 NLL）。"""
    ana = fresh_analysis("simple")
    n_model = ana.getNParams()
    obj = ana.getObjective(nuisance_names=["nuis_a"], include_nll=False)
    assert obj.hasNll is False and list(obj.termNames) == []
    assert len(obj.paramNames) == obj.nParams
    assert obj.paramNames[-1] == "nuis_a"
    obj.addGaussianConstraint([n_model], 0.0, 2.0, name="nuis_prior")
    obj.addGaussianConstraint([0], 1.0, 1.0, name="c0")
    p_model = make_params(ana, dev)
    nuis_val = 0.6
    p_full = torch.cat(
        [p_model, torch.tensor([nuis_val], dtype=torch.float64, device=dev)]
    )
    expected = 0.5 * (nuis_val / 2.0) ** 2 + 0.5 * (p_model[0] - 1.0) ** 2
    _assert_close(obj.value(p_full), expected, "nuisance-only value")
    g = obj.gradient(p_full)
    expected_g = torch.zeros_like(p_full)
    expected_g[n_model] = nuis_val / 4.0
    expected_g[0] = p_model[0] - 1.0
    _assert_close(g, expected_g, "nuisance-only grad")
    H = obj.hessian(p_full)
    expected_H = torch.zeros_like(H)
    expected_H[n_model, n_model] = 0.25
    expected_H[0, 0] = 1.0
    _assert_close(H, expected_H, "nuisance-only hessian")


# ---------------------------------------------------------------------------
# 6) 公共 API：只经 analysis.getObjective() 使用目标
# ---------------------------------------------------------------------------
def test_public_objective_via_analysis_only(fresh_analysis, dev):
    """公共 API：只经 analysis.getObjective() 使用目标；合成项用便捷方法，
    不需要顶层 Objective/term 类。"""
    ana = fresh_analysis("simple")
    n = ana.getNParams()
    obj = ana.getObjective(include_nll=False)
    assert list(obj.termNames) == []
    obj.addGaussianConstraint([0], 0.25, 2.0, "g0")
    obj.addQuadraticPenalty([1], -0.5, 3.0, "q1")
    assert list(obj.termNames) == ["g0", "q1"]
    p = torch.zeros(n, dtype=torch.float64, device=dev)
    p[0] = 0.8
    p[1] = 0.2
    p.requires_grad_(True)
    _assert_close(val := obj.value(p),
                  0.5 * ((0.8 - 0.25) / 2.0) ** 2 + 0.5 * 3.0 * (0.2 + 0.5) ** 2,
                  "public objective value")
    assert val.requires_grad
    g = obj.gradient(p)
    exp_g = torch.zeros(n, dtype=torch.float64, device=dev)
    exp_g[0] = (0.8 - 0.25) / 4.0
    exp_g[1] = 3.0 * (0.2 + 0.5)
    _assert_close(g, exp_g, "public objective gradient")
    H = obj.hessian(p)
    exp_H = torch.zeros((n, n), dtype=torch.float64, device=dev)
    exp_H[0, 0] = 1.0 / 4.0
    exp_H[1, 1] = 3.0
    _assert_close(H, exp_H, "public objective hessian")
    # 默认含 NLL 项仍经 public 入口可用
    obj_nll = ana.getObjective()
    assert obj_nll.hasNll is True and list(obj_nll.termNames) == ["nll"]
    p0 = make_params(ana, dev)
    _assert_close(obj_nll.value(p0), ana.getNLL(p0), "public default objective value",
                  atol=_tol(1e-10, 1e-6))
