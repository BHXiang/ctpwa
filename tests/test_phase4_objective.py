"""Phase 4 / G4：Objective / LikelihoodTerm 统一接口验收测试。

覆盖（对应 ARCHITECTURE_REFACTOR_PLAN Phase 4 / Gate G4 与 task-41）：
  * 基线一致：Objective 默认 NLL 项的 value/gradient/hessian 与
    analysis.getNLL / autograd / getHessian 一致；value 可微（backward）。
  * 合成项：QuadraticPenaltyTerm / GaussianConstraintTerm 解析 value/grad/Hessian，
    可增删/替换；NLL + 合成项精确加和；no-term / 非法参数/非法下标显式报错。
  * nuisance：只扩展 Objective 参数布局（nModelParams + nNuisanceParams），
    NLL 块与无 nuisance 相同、nuisance 行/列为 0；约束项进入 nuisance 行/列；
    DecayInfo / ParameterPlan / getParamNames 不含 nuisance。
  * 兼容性：ana.getNLL/getHessian、_fit_plan()、getParamNames 在构造/加项/求值
    前后不变；writeResult 的 ROOT 键与主要矩阵不变。
  * 分层静态检查：Objective 头/实现不含振幅求值层/∂A/∂θ 相关符号；
    amplitudeDerivatives 仍在 AmplitudeRuntime（内部 API），不在 Objective 或
    AmpEvaluator 的公共窄接口。
"""

import gc
import json
import sys
import weakref
from pathlib import Path

import numpy as np
import pytest
import torch

from conftest import CONFIGS_DIR, make_params

ROOT = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _is_cpu():
    import ctpwa

    return str(ctpwa.backend()) == "cpu"


def _tol(cpu_value, gpu_value):
    return cpu_value if _is_cpu() else gpu_value


def _assert_close(actual, expected, what, *, rtol=None, atol=None):
    a = torch.as_tensor(actual, dtype=torch.float64).detach()
    b = torch.as_tensor(expected, dtype=torch.float64).detach()
    rtol = _tol(1e-10, 1e-7) if rtol is None else rtol
    atol = _tol(1e-9, 1e-6) if atol is None else atol
    scale = max(1.0, float(b.abs().max())) if b.numel() else 1.0
    assert a.shape == b.shape, f"{what}: shape {tuple(a.shape)} != {tuple(b.shape)}"
    err = float((a - b).abs().max()) if a.numel() else 0.0
    assert err <= atol * scale + rtol * float(b.abs().max() if b.numel() else 0.0), (
        f"{what}: max_abs_err={err:.3e} (rtol={rtol:g}, atol={atol:g}, scale={scale:.3e})"
    )


def _ad_grad(ana, p):
    q = p.detach().clone().requires_grad_(True)
    nll = ana.getNLL(q)
    return nll.detach(), torch.autograd.grad(nll, q)[0].detach()


def _plan_snapshot(ana):
    return json.dumps(ana._fit_plan(), sort_keys=True, default=str)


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


def _root_signature(path):
    """读 writeResult 输出的键集合与主要数值对象（用于前后一致性比对）。"""
    import uproot

    keys = []
    mats = {}
    with uproot.open(str(path)) as f:
        keys = sorted({k.split(";")[0] for k in f.keys()})
        for name in (
            "interference_rec",
            "interference_gen",
            "interference_rec_err",
            "interference_gen_err",
        ):
            if name in keys:
                obj = f[name]
                mats[name] = np.asarray(obj.member("fElements"), dtype=float).reshape(
                    int(obj.member("fNrows")), int(obj.member("fNcols"))
                )
        if "integrals" in keys:
            arr = f["integrals"].arrays(library="np")
            if isinstance(arr, dict):
                mats["integrals"] = {k: float(v[0]) for k, v in arr.items()}
            else:
                mats["integrals"] = {k: float(arr[k][0]) for k in arr.fields}
    return keys, mats


# ---------------------------------------------------------------------------
# 1) 基线一致：simple / eff2
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("config_key", ["simple", "eff2"])
def test_objective_baseline_matches_analysis(make_analysis, dev, config_key):
    ana = make_analysis(config_key)
    plan_before = _plan_snapshot(ana)
    names_before = list(ana.getParamNames())
    n_vector = ana.getNVector()
    n_theta = ana.getNFreeTheta()
    n_params = ana.getNParams()
    assert n_params == 2 * n_vector + n_theta

    obj = ana.getObjective()
    expected_names = _full_model_names(ana)
    assert obj.nParams == n_params
    assert obj.nModelParams == n_params
    assert obj.nNuisanceParams == 0
    assert obj.nVector == n_vector
    assert obj.nTheta == n_theta
    assert list(obj.paramNames) == expected_names
    assert len(obj.paramNames) == obj.nParams
    raw_names = list(ana.getParamNames())
    # 顺序必须是 [全部 Re(raw[0..n-1]) | 全部 Im(raw[0..n-1]) | θ]；eff2(nVector=2)
    # 专门区分全 Re→全 Im 与错误的逐耦合交错 [Re0, Im0, Re1, Im1, ...]。
    assert list(obj.paramNames[:n_vector]) == [
        f"Re({raw_names[i]})" for i in range(n_vector)
    ]
    assert list(obj.paramNames[n_vector : 2 * n_vector]) == [
        f"Im({raw_names[i]})" for i in range(n_vector)
    ]
    assert list(obj.paramNames[2 * n_vector :]) == raw_names[n_vector:]
    assert list(obj.nuisanceNames) == []
    assert bool(obj.hasNll) is True
    assert list(obj.termNames) == ["nll"]

    p = make_params(ana, dev)

    nll_ref, grad_ref = _ad_grad(ana, p)
    hess_ref = ana.getHessian(p)

    v = obj.value(p)
    assert isinstance(v, torch.Tensor) and v.ndim == 0
    _assert_close(v, nll_ref, f"{config_key} obj.value vs getNLL", atol=_tol(1e-10, 1e-6))
    assert v.dtype == torch.float64 and v.device == p.device

    g = obj.gradient(p)
    assert g.shape == p.shape and g.dtype == torch.float64 and g.device == p.device
    _assert_close(g, grad_ref, f"{config_key} obj.gradient vs autograd")

    H = obj.hessian(p)
    assert H.shape == (n_params, n_params)
    assert H.dtype == torch.float64 and H.device == p.device
    _assert_close(H, hess_ref, f"{config_key} obj.hessian vs getHessian")

    # valueAndGrad / evaluate 与逐项调用一致
    q = p.clone().requires_grad_(True)
    v2, g2 = obj.valueAndGrad(q)
    _assert_close(v2, nll_ref, f"{config_key} valueAndGrad value", atol=_tol(1e-10, 1e-6))
    _assert_close(g2, grad_ref, f"{config_key} valueAndGrad gradient")
    assert g2.requires_grad is False

    ev = obj.evaluate(p)
    assert set(ev.keys()) == {"value", "gradient", "hessian"}
    _assert_close(ev.value, nll_ref, f"{config_key} evaluate.value")
    _assert_close(ev["value"], nll_ref, f"{config_key} evaluate['value']")
    _assert_close(ev.gradient, grad_ref, f"{config_key} evaluate.gradient")
    _assert_close(ev["gradient"], grad_ref, f"{config_key} evaluate['gradient']")
    _assert_close(ev.hessian, hess_ref, f"{config_key} evaluate.hessian")
    _assert_close(ev["hessian"], hess_ref, f"{config_key} evaluate['hessian']")
    d = ev.to_dict()
    _assert_close(d["hessian"], hess_ref, f"{config_key} evaluate.to_dict")

    ev_no_h = obj.evaluate(p, need_hessian=False)
    assert ev_no_h.hessian is None and ev_no_h["hessian"] is None
    _assert_close(ev_no_h.value, nll_ref, f"{config_key} evaluate(need_hessian=False).value")
    _assert_close(ev_no_h.gradient, grad_ref, f"{config_key} evaluate(need_hessian=False).grad")

    # 评估 Objective 后，原有 getNLL/getHessian/参数名/计划不变
    _assert_close(ana.getNLL(p), nll_ref, f"{config_key} getNLL unchanged", atol=_tol(1e-10, 1e-6))
    _assert_close(ana.getHessian(p), hess_ref, f"{config_key} getHessian unchanged")
    assert list(ana.getParamNames()) == names_before
    assert _plan_snapshot(ana) == plan_before


@pytest.mark.parametrize("config_key", ["simple", "eff2"])
def test_objective_value_is_differentiable(make_analysis, dev, config_key):
    """value 保持对 params 的可微 torch 图（拟合器闭包/backward 依赖）。"""
    ana = make_analysis(config_key)
    obj = ana.getObjective()
    p = make_params(ana, dev).clone().requires_grad_(True)

    v = obj.value(p)
    assert v.requires_grad, "Objective.value 应保持可微图"
    v.backward()
    assert p.grad is not None
    _, grad_ref = _ad_grad(ana, p.detach())
    _assert_close(p.grad, grad_ref, f"{config_key} value.backward grad")
    # 清空图后再次求值仍可重复 backward（不残留状态依赖）
    p.grad = None
    v2 = obj.value(p)
    v2.backward()
    _assert_close(p.grad, grad_ref, f"{config_key} repeated value.backward grad")

    # obj.gradient / valueAndGrad 不污染调用方图与 p.grad；返回的 value 仍可 backward
    p.grad = None
    _ = obj.gradient(p)
    assert p.grad is None, "objective.gradient 不应累积到调用方 p.grad"
    vg, gg = obj.valueAndGrad(p)
    assert p.grad is None and vg.requires_grad and not gg.requires_grad
    vg.backward()
    assert p.grad is not None and bool(torch.isfinite(p.grad).all())


def test_objective_module_constructor_and_vspace(dev):
    """ctpwa._internal.Objective(analysis, ...) 构造与 fit_mode=VSPACE 基线一致。"""
    import ctpwa

    ana = ctpwa.analysis(str(CONFIGS_DIR / "simple.yml"), 1)  # VSPACE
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
# 1b) 多耦合 paramNames 顺序（[全部 Re | 全部 Im | θ]）与坐标映射
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("config_key", ["with_trans", "eff2", "constraints_free"])
def test_objective_param_names_multi_coupling_order_and_coordinates(
    make_analysis, dev, config_key
):
    """多耦合（nVector>=2）时 paramNames 必须是 [全部 Re | 全部 Im | θ]，
    并通过独立 name→坐标映射与合成项梯度/Hessian 验证名字与参数下标对应。
    """
    ctpwa = __import__("ctpwa")
    ana = make_analysis(config_key)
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


def test_objective_keep_alive_analysis_lifetime(dev):
    """Python Objective 必须持有 analysis 生命周期（keep_alive），避免悬空 backend。

    同时覆盖两条 Python 入口：
      * analysis.getObjective()  → main.cu 绑定 keep_alive<0, 1>()（Objective 持有 self/analysis）
      * ctpwa._internal.Objective(analysis) → ObjectiveBindings.cu 手工 __init__ 的 keep_alive<1, 2>()
    并验证全部 Objective 释放后 analysis 可正常回收（无 keep_alive 环泄漏）。
    """
    ctpwa = __import__("ctpwa")
    ana = ctpwa.analysis(str(CONFIGS_DIR / "simple.yml"))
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
# 2) 合成项：解析 value/grad/Hessian、可替换、与 NLL 精确加和
# ---------------------------------------------------------------------------
def test_synthetic_terms_only_and_replacement(make_analysis, dev):
    ana = make_analysis("simple")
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

    quad = __import__("ctpwa")._internal.QuadraticPenaltyTerm(idx, center, weight)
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
    q1 = __import__("ctpwa")._internal.QuadraticPenaltyTerm([1], 0.75, 4.0)
    assert list(q1.center) == [pytest.approx(0.75)]
    assert list(q1.weight) == [pytest.approx(4.0)]
    obj.addTerm(q1)
    assert list(obj.termNames) == ["quad", "quadratic"]

    # 高斯约束项：等价 weight = 1/sigma^2
    gauss = __import__("ctpwa")._internal.GaussianConstraintTerm([2], 0.1, 0.25)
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
        obj.addTerm(__import__("ctpwa")._internal.QuadraticPenaltyTerm([0], 0.0, 1.0), "quad")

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
    obj_rm.addTerm(__import__("ctpwa")._internal.QuadraticPenaltyTerm([0], 0.5, 2.0), "q")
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
        __import__("ctpwa")._internal.GaussianConstraintTerm([0], 0.0, 0.0)
    with pytest.raises((ValueError, RuntimeError)):
        __import__("ctpwa")._internal.GaussianConstraintTerm([0], 0.0, -1.0)
    with pytest.raises((ValueError, RuntimeError)):
        __import__("ctpwa")._internal.QuadraticPenaltyTerm([-1], 0.0, 1.0)

    obj_bad_idx = ana.getObjective(include_nll=False)
    obj_bad_idx.addTerm(__import__("ctpwa")._internal.QuadraticPenaltyTerm([n], 0.0, 1.0))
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


def test_objective_gradient_matches_fd(make_analysis, dev):
    """NLL + 合成项的组合目标梯度对中心差分（按后端选步长/容差）。

    诊断记录（RTX 5060，simple.yml，与本测试相同的 p0）：
    - GPU 构建 NLL 绝对数值噪声使固定参考坐标的 FD 在小步长下失真：index 0/1 上
      NLL 数学梯度为 0（规范不变），h=1e-5 时 FD 噪声被放大到 rel~1e-1；
      本测试对固定参考只断言 AD == 合成项解析梯度（实测 GPU 差 ~8.1e-5，
      CPU ~2e-11）。
    - 自由坐标 θ_mass / θ_width：GPU h=3e-3 时 FD rel = 7.5e-4 / 2.4e-4；
      CPU h=1e-5 时 rel = 6.9e-9 / 2.7e-9。仍保留真实自由坐标 FD 校验。
    """
    ctpwa = __import__("ctpwa")
    ana = make_analysis("simple")
    n = ana.getNParams()
    n_vec = ana.getNVector()
    p0 = make_params(ana, dev)

    obj = ana.getObjective()
    obj.addTerm(ctpwa._internal.GaussianConstraintTerm([0], 0.5, 2.0), "c0")
    obj.addTerm(ctpwa._internal.QuadraticPenaltyTerm([1], -0.25, 1.5), "c1")
    g = obj.gradient(p0)

    # 合成项解析梯度（与 NLL 无关）：
    #   index 0: 0.5*((p-0.5)/2)^2        → d/dp = (p-0.5)/4
    #   index 1: 0.5*1.5*(p+0.25)^2       → d/dp = 1.5*(p+0.25)
    syn_g = torch.zeros_like(p0)
    syn_g[0] = (p0[0] - 0.5) / 4.0
    syn_g[1] = 1.5 * (p0[1] + 0.25)

    # 拟合约定固定参考（Re_0=1, Im_0=0）位于 index 0 与 nVector；NLL 对它们规范不变，
    # 不参与 NLL 的 FD；只断言 AD ≈ 合成项解析梯度（GPU NLL 数值残留 ~1e-4）。
    fixed_idx = sorted({i for i in (0, n_vec) if 0 <= i < n})
    free_idx = [i for i in range(n) if i not in set(fixed_idx)]
    assert free_idx, "simple 应存在自由 θ 坐标供 FD 校验"

    fixed_atol = _tol(1e-8, 1e-3)
    for i in fixed_idx:
        assert abs(float(g[i]) - float(syn_g[i])) <= fixed_atol, (
            f"fixed ref [{i}] AD={float(g[i]):.9g} vs synthetic analytic "
            f"{float(syn_g[i]):.9g} (atol={fixed_atol:g})"
        )

    # 自由坐标做真实中心差分：GPU 小 h 会被 NLL 数值噪声放大，取 h=3e-3
    # （实测 1e-4~3e-3 均可，3e-3 更抗 hybrid/float 噪声）；CPU 取 h=1e-5。
    h = _tol(1e-5, 3e-3)
    rel_tol = _tol(1e-4, 1e-2)
    for i in free_idx:
        pp = p0.clone()
        pm = p0.clone()
        pp[i] += h
        pm[i] -= h
        fd = (float(obj.value(pp)) - float(obj.value(pm))) / (2 * h)
        ad = float(g[i])
        rel = abs(ad - fd) / max(abs(fd), 1e-7)
        assert rel < rel_tol, (
            f"FD mismatch at free [{i}] (h={h:g}): AD={ad:.8g} FD={fd:.8g} "
            f"rel={rel:.2e} (tol={rel_tol:g})"
        )


# ---------------------------------------------------------------------------
# 3) nuisance：只属于 Objective 参数布局
# ---------------------------------------------------------------------------
def test_objective_nuisance_layout_and_constraints(make_analysis, dev):
    ctpwa = __import__("ctpwa")
    ana = make_analysis("simple")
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


def test_objective_nuisance_without_nll_synthetic(make_analysis, dev):
    """include_nll=False + nuisance：只用合成项（不触发后端 NLL）。"""
    ctpwa = __import__("ctpwa")
    ana = make_analysis("simple")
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
# 4) NLL + 合成项混合；分析接口/计划/ROOT 输出不变
# ---------------------------------------------------------------------------
def test_mixed_objective_does_not_change_analysis_or_plan(make_analysis, dev):
    ctpwa = __import__("ctpwa")
    ana = make_analysis("simple")
    n = ana.getNParams()
    p = make_params(ana, dev)
    plan_before = _plan_snapshot(ana)
    names_before = list(ana.getParamNames())
    nll0, grad_ad = _ad_grad(ana, p)
    H0 = ana.getHessian(p)

    obj = ana.getObjective()
    idx = [0, 2]
    center = [0.5, -0.2]
    sigma = [2.0, 0.5]
    obj.addTerm(ctpwa._internal.GaussianConstraintTerm(idx, center, sigma), "g")

    idx_t = torch.tensor(idx, dtype=torch.long, device=dev)
    d = p[idx_t] - torch.tensor(center, dtype=torch.float64, device=dev)
    s = torch.tensor(sigma, dtype=torch.float64, device=dev)
    extra_v = 0.5 * ((d / s) ** 2).sum()
    extra_g = torch.zeros_like(p)
    extra_g[idx_t] = d / (s * s)
    extra_H = torch.zeros((n, n), dtype=torch.float64, device=dev)
    extra_H[idx_t, idx_t] = 1.0 / (s * s)

    _assert_close(obj.value(p), nll0 + extra_v, "mixed objective value")
    _assert_close(obj.gradient(p), grad_ad + extra_g, "mixed objective gradient")
    _assert_close(obj.hessian(p), H0 + extra_H, "mixed objective hessian")
    _assert_close(obj.valueAndGrad(p)[0], nll0 + extra_v, "mixed valueAndGrad value")
    _assert_close(obj.valueAndGrad(p)[1], grad_ad + extra_g, "mixed valueAndGrad grad")

    # 分析本身的目标/计划/参数名完全不变
    assert _plan_snapshot(ana) == plan_before
    assert list(ana.getParamNames()) == names_before
    _assert_close(ana.getNLL(p), nll0, "mixed analysis NLL unchanged")
    _assert_close(ana.getHessian(p), H0, "mixed analysis Hessian unchanged")

    # 显式 replacement：删掉 NLL（clearTerms）后只剩合成项，Objective 可独立工作
    obj.clearTerms()
    assert list(obj.termNames) == [] and obj.hasNll is False
    obj.addTerm(ctpwa._internal.QuadraticPenaltyTerm([0], 0.5, 2.0), "q")
    _assert_close(obj.value(p), 0.5 * 2.0 * (p[0] - 0.5) ** 2, "replaced objective value")
    assert _plan_snapshot(ana) == plan_before


def test_write_result_compatible_before_after_objective(make_analysis, dev, tmp_path):
    """Objective 求值前后 writeResult 的 ROOT 键/主要矩阵不变。"""
    uproot = pytest.importorskip("uproot")
    ana = make_analysis("simple")
    p = make_params(ana, dev)
    before = tmp_path / "before.root"
    after = tmp_path / "after.root"

    ana.writeResult(p, str(before), 0)

    obj = ana.getObjective()
    _ = obj.value(p)
    _ = obj.gradient(p)
    _ = obj.hessian(p)
    obj.addGaussianConstraint([0], 0.5, 2.0, name="c0")
    _ = obj.evaluate(p)
    _ = obj.valueAndGrad(p)

    ana.writeResult(p, str(after), 0)
    assert before.stat().st_size > 0 and after.stat().st_size > 0

    keys_before, mats_before = _root_signature(before)
    keys_after, mats_after = _root_signature(after)
    assert keys_before == keys_after, f"ROOT keys changed: {keys_before} vs {keys_after}"
    for name in ("interference_rec", "interference_gen"):
        if name in mats_before:
            _assert_close(
                torch.tensor(mats_after[name]),
                torch.tensor(mats_before[name]),
                f"ROOT {name} unchanged",
                rtol=_tol(1e-11, 1e-7),
                atol=_tol(1e-10, 1e-6),
            )
    if "integrals" in mats_before:
        for k, v in mats_before["integrals"].items():
            assert mats_after["integrals"][k] == pytest.approx(
                v, rel=_tol(1e-11, 1e-7), abs=_tol(1e-10, 1e-6)
            )


# ---------------------------------------------------------------------------
# 5) 分层静态检查：∂A/∂θ 不进入 Objective；振幅导数仍在 runtime 内部 API
# ---------------------------------------------------------------------------
def test_objective_layering_static():
    forbidden = [
        "Analysis",
        "analysis",
        "AmpGen",
        "AmpCalc",
        "AmpProgram",
        "AmpEvaluator",
        "AmplitudeRuntime",
        "Runtime",
        "runtime",
        "DecayInfo",
        "Initialize",
        "amplitudeDerivatives",
        "computeResonanceGradient",
        "dA",
        "dθ",
        "∂A",
    ]
    for rel in ("include/fit/Objective.h", "src/fit/Objective.cu"):
        text = (ROOT / rel).read_text(encoding="utf-8")
        hits = [tok for tok in forbidden if tok in text]
        assert not hits, f"{rel} 不应包含分层禁词: {hits}"
        # 只允许 torch 与标准库包含
        incs = [ln.strip() for ln in text.splitlines() if ln.strip().startswith("#include")]
        bad_inc = [
            ln
            for ln in incs
            if any(
                tok in ln
                for tok in (
                    "app/",
                    "Analysis",
                    "AmpGen",
                    "AmpCalc",
                    "Runtime",
                    "runtime/",
                    "Info.cuh",
                    "Config",
                )
            )
        ]
        assert not bad_inc, f"{rel} 包含上层/模型头: {bad_inc}"

    # 后端适配器不直接构造/调用模型或求值层
    for rel in ("include/app/AnalysisObjective.h", "src/app/AnalysisObjective.cu"):
        text = (ROOT / rel).read_text(encoding="utf-8")
        bad = [
            tok
            for tok in (
                "Initialize",
                "RuntimeBuilder",
                "AmpProgram",
                "AmpGen",
                "AmpCalc",
                "DecayInfo",
                "amplitudeDerivatives",
                "computeResonanceGradient",
            )
            if tok in text
        ]
        assert not bad, f"{rel} 不应直接依赖 {bad}"

    # ∂A/∂θ 仍由 AmplitudeRuntime 提供（内部/不稳定测试 API）；Objective 不暴露它，
    # 公共窄接口 AmpEvaluator 也不暴露它。公共顶层不再暴露 Objective/terms 类，
    # 统一在 ctpwa._internal；用户经 analysis.getObjective() 拿到目标对象。
    import ctpwa

    for public_only in ("Objective", "LikelihoodTerm", "GaussianConstraintTerm",
                        "QuadraticPenaltyTerm", "ObjectiveEvaluation",
                        "AmplitudeRuntime", "AmpEvaluator"):
        assert not hasattr(ctpwa, public_only), (
            f"{public_only} 不应是顶层公共 API（请用 ctpwa._internal.{public_only}）"
        )
        assert hasattr(ctpwa._internal, public_only)
    assert hasattr(ctpwa.analysis, "getObjective")
    assert hasattr(ctpwa._internal.AmplitudeRuntime, "amplitudeDerivatives")
    assert not hasattr(ctpwa._internal.AmpEvaluator, "amplitudeDerivatives")
    for name in (
        "amplitudeDerivatives",
        "computeResonanceGradient",
        "getAmplitudeDerivatives",
    ):
        assert not hasattr(ctpwa._internal.Objective, name), f"Objective 不应暴露 {name}"


def test_public_objective_via_analysis_only(make_analysis, dev):
    """公共 API：只经 analysis.getObjective() 使用目标；合成项用便捷方法，
    不需要顶层 Objective/term 类。"""
    import ctpwa

    ana = make_analysis("simple")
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
