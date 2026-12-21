"""L3 场景：example/fit.py 拟合驱动器经统一 Objective 驱动的行为回归。

抓什么 bug：
  * fit.py 的默认 objective、reparam/LBFGS/projected 三条优化路径、混合目标与
    纯合成目标绕过 Objective 直接调 ``analysis.getNLL/getHessian``；
  * polish 首步与解析二次型不一致、detached value 未回退 analytic gradient；
  * 旧 analysis（无 getObjective）兼容适配器失效，或带 nuisance 的目标未在构造时
    清晰拒绝（留 F1）；
  * Objective 驱动改变 analysis 的 fit plan。

所需环境：后端通用（``dev``）；通过加载 ``example/fit.py`` 并 stub 掉其模块级
``ctpwa.analysis()`` 构造来测试驱动逻辑。加载器在 ``finally`` 恢复
``sys.modules`` 与 cwd，并用模块级锁串行保护；fixture 校验恢复成功，避免污染
其他测试。使用 ``_fit_plan``/``ctpwa._internal`` 的用例标 ``internal``。

来源：``tests/test_phase4_fit_driver.py`` 的 8 个行为用例（10 collected，含
optimizer_kind 三参数化）。AST 静态检查在 ``tests/contracts/test_fit_driver_static.py``。
"""

from __future__ import annotations

import contextlib
import importlib
import importlib.util
import io
import json
import os
import sys
import threading
import types

import pytest
import torch

import ctpwa
from support.asserts import assert_close
from support.ledger import fit_plan
from support.params import make_params
from support.paths import REPO_ROOT

FIT_PY = REPO_ROOT / "example" / "fit.py"

_LOAD_LOCK = threading.RLock()


# ---------------------------------------------------------------------------
# 加载 example/fit.py：stub 掉模块级 ctpwa.analysis()，但保留真实后端信息。
# 说明：fit.py 在 import 期即调用 ctpwa.analysis()（旧测试用桩对象替代），并且
# 可能按 argv/config 切换 cwd；加载器保存/恢复 sys.modules 与 cwd，外层锁保护
# 整个执行期，保证不污染其他测试。
# ---------------------------------------------------------------------------
class _DummyModuleAnalysis:
    def getConstraintsIndex(self):
        return []

    def getParamNames(self):
        return []

    def getNVector(self):
        return 1

    def getFreeResParams(self):
        return torch.zeros(3, 0, dtype=torch.float64)


def _load_fit_module():
    import ctpwa as real_ctpwa

    diag = importlib.import_module("ctpwa.diagnostics")
    stub = types.ModuleType("ctpwa")
    stub.analysis = lambda *a, **k: _DummyModuleAnalysis()
    stub.backend = real_ctpwa.backend
    stub.build_info = getattr(real_ctpwa, "build_info", lambda: {})
    stub.dev = getattr(real_ctpwa, "dev", None)
    stub.__version__ = getattr(real_ctpwa, "__version__", "0")
    stub.__file__ = getattr(real_ctpwa, "__file__", "stub")
    stub.diagnostics = diag

    old = sys.modules.get("ctpwa")
    old_diag = sys.modules.get("ctpwa.diagnostics")
    old_cwd = os.getcwd()
    sys.modules["ctpwa"] = stub
    sys.modules["ctpwa.diagnostics"] = diag
    try:
        spec = importlib.util.spec_from_file_location(
            "ctpwa_example_fit_phase4", FIT_PY
        )
        mod = importlib.util.module_from_spec(spec)
        # fit.py 在 import 期会打印初始化日志；捕获避免污染 pytest 输出。
        sink = io.StringIO()
        with contextlib.redirect_stdout(sink), contextlib.redirect_stderr(sink):
            spec.loader.exec_module(mod)
    finally:
        if old is not None:
            sys.modules["ctpwa"] = old
        else:
            sys.modules.pop("ctpwa", None)
        if old_diag is not None:
            sys.modules["ctpwa.diagnostics"] = old_diag
        else:
            sys.modules.pop("ctpwa.diagnostics", None)
        os.chdir(old_cwd)
    assert sys.modules.get("ctpwa") is real_ctpwa, (
        "加载 example/fit.py 后 sys.modules['ctpwa'] 未恢复为真实 ctpwa"
    )
    return mod


@pytest.fixture(scope="module")
def fitmod():
    with _LOAD_LOCK:
        return _load_fit_module()


@pytest.fixture(autouse=True)
def _serialize_fit_driver():
    """串行保护：fit.py 加载/运行会临时替换 sys.modules['ctpwa']。"""
    with _LOAD_LOCK:
        yield


# ---------------------------------------------------------------------------
# stub 分析对象
# ---------------------------------------------------------------------------
class _GuardedAnalysis:
    """代理真实 analysis；若 fit.py 直接调 getNLL/getHessian 就立即失败。"""

    def __init__(self, ana):
        object.__setattr__(self, "_ana", ana)
        object.__setattr__(self, "direct_target_calls", [])

    def getNLL(self, *args, **kwargs):
        self.direct_target_calls.append("getNLL")
        raise AssertionError(
            "fit.py 不应直接调用 analysis.getNLL（目标求值必须经 objective）"
        )

    def getHessian(self, *args, **kwargs):
        self.direct_target_calls.append("getHessian")
        raise AssertionError(
            "fit.py 不应直接调用 analysis.getHessian（Hessian 必须经 objective）"
        )

    def __getattr__(self, name):
        return getattr(self._ana, name)


class _LegacyAnalysis:
    """模拟没有 getObjective 的旧 analysis（保留 getNLL/getHessian）。"""

    def __init__(self, ana):
        self._ana = ana

    def __getattr__(self, name):
        if name == "getObjective":
            raise AttributeError(name)
        return getattr(self._ana, name)


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _tol(cpu_value, gpu_value):
    return cpu_value if str(ctpwa.backend()) == "cpu" else gpu_value


def _assert_close(actual, expected, what, *, rtol=None, atol=None):
    rtol = _tol(1e-10, 1e-7) if rtol is None else rtol
    atol = _tol(1e-9, 1e-6) if atol is None else atol
    assert_close(actual, expected, rtol=rtol, atol=atol, name=what)


def _root_plan(ana):
    return json.dumps(fit_plan(ana), sort_keys=True, default=str)


def _build_quadratic_objective(ana, dev):
    """构造解析可验证的纯合成 Objective（无 NLL，自由坐标上的对角二次型）。

    固定参考坐标（0 与 n_coupling_free）不纳入目标；返回 target/weights 供
    解析值、梯度、Hessian 与 polish 首步核对。
    """
    nc = ana.getNVector()
    n = ana.getNParams()
    n_theta = ana.getNFreeTheta()
    p0 = make_params(ana, dev)
    free_res = ana.getFreeResParams()
    free_idx = [i for i in range(n) if i not in (0, nc)]
    target = p0.clone()
    for i in free_idx:
        if i < 2 * nc:
            target[i] = p0[i] + (0.05 if (i % 2) else -0.05)
        else:
            j = i - 2 * nc
            lo = float(free_res[1, j].item())
            hi = float(free_res[2, j].item())
            width = hi - lo
            t = float(p0[i].item()) + 0.15 * width
            if t > hi - 0.1 * width:
                t = float(p0[i].item()) - 0.15 * width
            t = min(max(t, lo + 0.05 * width), hi - 0.05 * width)
            target[i] = t
    weights = [2.0 if i < 2 * nc else 5.0 for i in free_idx]
    obj = ana.getObjective(include_nll=False)
    obj.addTerm(
        ctpwa._internal.QuadraticPenaltyTerm(
            free_idx, target[free_idx].detach().cpu().tolist(), weights
        ),
        "quad",
    )
    assert obj.nParams == n
    return obj, p0, target, free_idx, weights


def _quadratic_parts(p, target, indices, weights):
    idx = torch.tensor(indices, dtype=torch.long, device=p.device)
    t = target.to(device=p.device, dtype=torch.float64)[idx]
    w = torch.tensor(weights, dtype=torch.float64, device=p.device)
    d = p[idx] - t
    val = 0.5 * (w * d * d).sum()
    g = torch.zeros_like(p)
    g.index_add_(0, idx, w * d)
    n = p.numel()
    H = torch.zeros((n, n), dtype=torch.float64, device=p.device)
    diag = torch.zeros(n, dtype=torch.float64, device=p.device)
    diag.index_add_(0, idx, w)
    H.diagonal().copy_(diag)
    return val, g, H


# ---------------------------------------------------------------------------
# 1) 默认 objective / 混合目标 / stub 抛错证明只经 Objective
# ---------------------------------------------------------------------------
def test_fit_driver_default_objective_matches_baseline(fresh_analysis, dev, fitmod):
    ana = fresh_analysis("simple")
    free_res_info = ana.getFreeResParams()
    names = ana.getParamNames()
    guard = _GuardedAnalysis(ana)

    opt = fitmod.UnifiedPWAOptimizer(guard, free_res_info, names)
    assert opt.analysis is guard
    assert opt.objective is not None
    assert opt.objective.nParams == ana.getNParams()
    assert list(opt.objective.termNames) == ["nll"]
    assert guard.direct_target_calls == []

    p = make_params(ana, dev)
    nll, grad = opt.compute_loss_and_grad(p.clone())

    # 基线 NLL / 梯度（固定参考坐标梯度被 fit.py 清零）
    q = p.clone().requires_grad_(True)
    nll_ref = ana.getNLL(q)
    grad_ref = torch.autograd.grad(nll_ref, q)[0].detach().clone()
    nc = ana.getNVector()
    grad_ref[0] = 0.0
    grad_ref[nc] = 0.0

    _assert_close(nll, nll_ref, "default objective NLL", atol=_tol(1e-10, 1e-6))
    _assert_close(grad, grad_ref, "default objective grad")
    H = opt._objective_hessian(p)
    _assert_close(H, ana.getHessian(p), "default objective Hessian")
    assert guard.direct_target_calls == []


@pytest.mark.internal
@pytest.mark.parametrize("optimizer_kind", ["reparam", "lbfgs", "projected"])
def test_fit_driver_all_optimizer_kinds_use_objective(
    fresh_analysis, dev, fitmod, optimizer_kind
):
    """reparam / legacy LBFGS / projected 三条拟合物路径都只经 Objective。"""
    ana = fresh_analysis("simple")
    free_res_info = ana.getFreeResParams()
    names = ana.getParamNames()
    plan_before = _root_plan(ana)
    p0 = make_params(ana, dev)
    guard = _GuardedAnalysis(ana)
    opt = fitmod.UnifiedPWAOptimizer(
        guard, free_res_info, names, optimizer_kind=optimizer_kind
    )
    res = opt.optimize_single_run(p0.clone(), run_id=0, max_iter=2, lr=0.5)
    assert guard.direct_target_calls == []
    final_params = res["final_params"]
    assert float(res["final_nll"]) == pytest.approx(
        float(opt.objective.value(final_params).item()),
        rel=_tol(1e-10, 1e-6),
        abs=_tol(1e-9, 1e-6),
    )
    _assert_close(
        res["hessian_full"],
        opt.objective.hessian(final_params),
        f"{optimizer_kind} final Hessian",
    )
    assert _root_plan(ana) == plan_before


@pytest.mark.internal
def test_fit_driver_mixed_nll_plus_constraints(fresh_analysis, dev, fitmod):
    """NLL + 合成约束项：stub 的 getNLL/getHessian 抛错，拟合步只经 Objective。"""
    ana = fresh_analysis("simple")
    free_res_info = ana.getFreeResParams()
    names = ana.getParamNames()
    plan_before = _root_plan(ana)
    p0 = make_params(ana, dev)
    n_model = ana.getNParams()
    nc = ana.getNVector()

    obj = ana.getObjective()
    obj.addTerm(
        ctpwa._internal.GaussianConstraintTerm([0, 2], [0.5, 1.6], [2.0, 0.5]), "prior"
    )
    assert list(obj.termNames) == ["nll", "prior"]

    guard = _GuardedAnalysis(ana)
    opt = fitmod.UnifiedPWAOptimizer(
        guard, free_res_info, names, objective=obj, optimizer_kind="reparam"
    )
    assert opt.objective is obj

    # compute_loss_and_grad 包含约束项，且固定参考坐标梯度清零
    nll, grad = opt.compute_loss_and_grad(p0.clone())
    v_obj = float(obj.value(p0).item())
    g_obj = obj.gradient(p0).clone()
    g_obj[0] = 0.0
    g_obj[nc] = 0.0
    assert float(nll.item()) == pytest.approx(v_obj, rel=_tol(1e-10, 1e-6), abs=_tol(1e-9, 1e-6))
    _assert_close(grad, g_obj, "mixed compute_loss_and_grad grad")
    assert guard.direct_target_calls == []

    # 跑若干优化步：最终 NLL/Hessian 字段必须由同一 Objective 产生
    res = opt.optimize_single_run(p0.clone(), run_id=0, max_iter=3, lr=0.5)
    assert guard.direct_target_calls == [], (
        f"fit 驱动绕过了 Objective，直接调用: {guard.direct_target_calls}"
    )
    final_params = res["final_params"]
    assert float(res["final_nll"]) == pytest.approx(
        float(obj.value(final_params).item()),
        rel=_tol(1e-10, 1e-6),
        abs=_tol(1e-9, 1e-6),
    )
    _assert_close(res["hessian_full"], obj.hessian(final_params), "mixed final Hessian")
    assert _root_plan(ana) == plan_before, "Objective 驱动不应重建模型/执行计划"


@pytest.mark.internal
def test_fit_driver_synthetic_objective_only(fresh_analysis, dev, fitmod):
    """include_nll=False + 合成项：从零拟合目标驱动优化/误差字段。"""
    ana = fresh_analysis("with_trans")
    free_res_info = ana.getFreeResParams()
    names = ana.getParamNames()
    plan_before = _root_plan(ana)

    obj, p0, target, free_idx, weights = _build_quadratic_objective(ana, dev)
    val0, grad0, H0 = _quadratic_parts(p0, target, free_idx, weights)

    _assert_close(obj.value(p0), val0, "synthetic obj value")
    _assert_close(obj.gradient(p0), grad0, "synthetic obj gradient")
    _assert_close(obj.hessian(p0), H0, "synthetic obj Hessian")

    guard = _GuardedAnalysis(ana)
    opt = fitmod.UnifiedPWAOptimizer(
        guard, free_res_info, names, objective=obj, optimizer_kind="reparam"
    )
    assert opt.objective is obj

    nll0, grad_opt = opt.compute_loss_and_grad(p0.clone())
    _assert_close(nll0, val0, "synthetic compute_loss_and_grad value")
    _assert_close(grad_opt, grad0, "synthetic compute_loss_and_grad grad")
    assert guard.direct_target_calls == []

    # 若干优化步应显著降低目标；终态 NLL/Hessian 均由该 Objective 计算
    res = opt.optimize_single_run(p0.clone(), run_id=0, max_iter=15, lr=0.5)
    assert guard.direct_target_calls == []
    assert float(res["final_nll"]) <= float(val0) + 1e-9
    assert float(res["final_nll"]) < 0.5 * float(val0), (
        f"合成目标未被优化器有效下降: init={float(val0):.6f}, "
        f"final={float(res['final_nll']):.6f}"
    )
    _assert_close(
        res["hessian_full"],
        obj.hessian(res["final_params"]),
        "synthetic final Hessian",
    )
    assert _root_plan(ana) == plan_before


@pytest.mark.internal
def test_fit_driver_polish_first_step_exact(fresh_analysis, dev, fitmod):
    """polish_damped_newton 的首个 Newton/LM 步与解析值/梯度/Hessian 一致。"""
    ana = fresh_analysis("with_trans")
    free_res_info = ana.getFreeResParams()
    names = ana.getParamNames()
    obj, p0, target, free_idx, weights = _build_quadratic_objective(ana, dev)

    guard = _GuardedAnalysis(ana)
    opt = fitmod.UnifiedPWAOptimizer(
        guard, free_res_info, names, objective=obj, optimizer_kind="lbfgs"
    )

    max_steps = 1
    x_ret, f_ret, pd_ret = opt.polish_damped_newton(
        p0.clone(), max_steps=max_steps, verbose=False
    )
    assert guard.direct_target_calls == []
    assert pd_ret is True
    # 1 次循环内 Hessian + 终态 Hessian
    assert opt._polish_stats["n_hess"] == 2
    assert opt._polish_stats["n_evals"] == 2

    # 复现 polish 首个 LM 步（Maxwell 缩放阻尼 + 步长帽 + Armijo 接受）
    x0 = p0.clone().detach()
    opt._project_params(x0)
    lo, hi = opt.bounds(x0)
    w_width = (hi - lo).clamp(min=1e-30)
    mask = torch.ones(opt.n_params, dtype=torch.bool, device=x0.device)
    mask[0] = False
    mask[opt.n_coupling_free] = False
    free = mask
    f0, g0, H0 = _quadratic_parts(x0, target, free_idx, weights)
    H_free = H0[free][:, free]
    g_free = g0[free]
    lam = 0.01  # lam0
    dg = torch.diag(H_free).abs()
    dg = dg.clamp(min=max(1e-3 * float(torch.linalg.eigvalsh(H_free)[-1].item()), 1e-30))
    M = H_free.clone()
    M.diagonal().add_(lam * dg)
    d = torch.linalg.solve(M, -g_free)
    t = min(
        1.0,
        float((0.5 * w_width[free] / d.abs().clamp(min=1e-30)).min().item()),
    )
    expected_x = x0.clone()
    expected_x[free] = x0[free] + t * d
    opt._project_params(expected_x)
    f_expected, _, _ = _quadratic_parts(expected_x, target, free_idx, weights)

    _assert_close(x_ret, expected_x, "polish first-step params", rtol=_tol(1e-10, 1e-7))
    assert float(f_ret) == pytest.approx(
        float(f_expected.item()), rel=_tol(1e-10, 1e-6), abs=_tol(1e-9, 1e-6)
    )


def test_fit_driver_detached_value_uses_analytic_gradient(fresh_analysis, dev, fitmod):
    """自定义 Objective（value 不带图）也能经统一接口驱动梯度回退路径。"""
    ana = fresh_analysis("simple")
    free_res_info = ana.getFreeResParams()
    names = ana.getParamNames()
    p0 = make_params(ana, dev)
    n = ana.getNParams()
    nc = ana.getNVector()
    free_idx = [i for i in range(n) if i not in (0, nc)]
    target = p0.clone()
    target[free_idx] = target[free_idx] + 0.05
    weights = [2.0] * len(free_idx)
    val0, grad0, H0 = _quadratic_parts(p0, target, free_idx, weights)

    class _DetachedObjective:
        nParams = n
        nModelParams = n
        nNuisanceParams = 0
        nVector = ana.getNVector()
        nTheta = ana.getNFreeTheta()
        paramNames = names
        termNames = ["quad"]
        nuisanceNames = []
        hasNll = False

        def value(self, p):
            # 故意 detach：验证 fit.py 在 value 不可微时回退 objective.gradient
            return _quadratic_parts(p, target, free_idx, weights)[0].detach()

        def gradient(self, p):
            return _quadratic_parts(p, target, free_idx, weights)[1]

        def hessian(self, p):
            return _quadratic_parts(p, target, free_idx, weights)[2]

    guard = _GuardedAnalysis(ana)
    opt = fitmod.UnifiedPWAOptimizer(
        guard, free_res_info, names, objective=_DetachedObjective()
    )
    nll, grad = opt.compute_loss_and_grad(p0.clone())
    _assert_close(nll, val0, "detached-value objective nll")
    _assert_close(grad, grad0, "detached-value objective grad (fallback)")
    assert guard.direct_target_calls == []
    _assert_close(opt._objective_hessian(p0), H0, "detached-value objective Hessian")


# ---------------------------------------------------------------------------
# 2) 默认/旧版路径与 nuisance 拒绝
# ---------------------------------------------------------------------------
def test_fit_driver_legacy_adapter_and_default_getObjective(fresh_analysis, dev, fitmod):
    ana = fresh_analysis("simple")
    free_res_info = ana.getFreeResParams()
    names = ana.getParamNames()
    p = make_params(ana, dev)
    q = p.clone().requires_grad_(True)
    nll_ref = ana.getNLL(q)
    grad_ref = torch.autograd.grad(nll_ref, q)[0].detach().clone()
    nc = ana.getNVector()
    grad_ref[0] = 0.0
    grad_ref[nc] = 0.0

    # 默认：带 getObjective 的 analysis 走 Objective
    opt_new = fitmod.UnifiedPWAOptimizer(
        _GuardedAnalysis(ana), free_res_info, names
    )
    assert not isinstance(opt_new.objective, fitmod._LegacyAnalysisObjective)
    nll, grad = opt_new.compute_loss_and_grad(p.clone())
    _assert_close(nll, nll_ref, "default getObjective NLL", atol=_tol(1e-10, 1e-6))
    _assert_close(grad, grad_ref, "default getObjective grad")

    # 旧 analysis（无 getObjective）：退回只调用旧 getNLL/getHessian 的适配器
    opt_old = fitmod.UnifiedPWAOptimizer(
        _LegacyAnalysis(ana), free_res_info, names
    )
    assert isinstance(opt_old.objective, fitmod._LegacyAnalysisObjective)
    nll_old, grad_old = opt_old.compute_loss_and_grad(p.clone())
    _assert_close(nll_old, nll_ref, "legacy adapter NLL", atol=_tol(1e-10, 1e-6))
    _assert_close(grad_old, grad_ref, "legacy adapter grad")
    _assert_close(opt_old._objective_hessian(p), ana.getHessian(p), "legacy adapter Hessian")


def test_fit_driver_rejects_nuisance_and_mismatch(fresh_analysis, dev, fitmod):
    ana = fresh_analysis("simple")
    free_res_info = ana.getFreeResParams()
    names = ana.getParamNames()

    obj_n = ana.getObjective(nuisance_names=["nuis_a"])
    with pytest.raises(ValueError, match="nuisance") as ei:
        fitmod.UnifiedPWAOptimizer(
            _GuardedAnalysis(ana), free_res_info, names, objective=obj_n
        )
    msg = str(ei.value)
    assert "F1" in msg and "nNuisanceParams=1" in msg, msg

    class _WrongCount:
        nParams = 999
        nNuisanceParams = 0

        def value(self, p):
            raise AssertionError

        def gradient(self, p):
            raise AssertionError

        def hessian(self, p):
            raise AssertionError

    with pytest.raises(ValueError, match="nParams"):
        fitmod.UnifiedPWAOptimizer(
            _GuardedAnalysis(ana), free_res_info, names, objective=_WrongCount()
        )

    class _MissingHessian:
        nParams = ana.getNParams()
        nNuisanceParams = 0

        def value(self, p):
            return torch.zeros((), dtype=torch.float64)

        def gradient(self, p):
            return torch.zeros_like(p)

    with pytest.raises(TypeError, match="hessian"):
        fitmod.UnifiedPWAOptimizer(
            _GuardedAnalysis(ana), free_res_info, names, objective=_MissingHessian()
        )
