"""Phase 4 / G4：拟合器驱动目标替换测试。

验证 example/fit.py 的目标求值、梯度、Hessian 全部经统一 Objective 接口：
  * 默认 objective = analysis.getObjective()；支持 objective= 注入；
  * 旧对象（无 getObjective）退回兼容适配器，test_reparam 桩仍可导入；
  * 合成 Objective（include_nll=False + Quadratic/Gaussian 项）可驱动优化步，
    且 stub analysis 的 getNLL/getHessian 抛错也不会被调用；
  * NLL + 合成项混合目标同样只经 Objective 驱动；
  * 带 nuisance/profile 参数的 Objective 在 fit.py 构造时清晰报错（留 F1）；
  * 静态检查：除兼容适配器外，fit.py 不再直接调用 analysis.getNLL/getHessian。
"""

import ast
import importlib
import importlib.util
import inspect
import json
import sys
import types
from pathlib import Path

import pytest
import torch

from conftest import make_params

ROOT = Path(__file__).resolve().parent.parent
FIT_PY = ROOT / "example" / "fit.py"


# ---------------------------------------------------------------------------
# 加载 example/fit.py：stub 掉模块级 ctpwa.analysis()，但保留真实后端信息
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
    stub.__version__ = getattr(real_ctpwa, "__version__", "0")
    stub.__file__ = getattr(real_ctpwa, "__file__", "stub")
    stub.diagnostics = diag

    old = sys.modules.get("ctpwa")
    old_diag = sys.modules.get("ctpwa.diagnostics")
    sys.modules["ctpwa"] = stub
    sys.modules["ctpwa.diagnostics"] = diag
    try:
        spec = importlib.util.spec_from_file_location(
            "ctpwa_example_fit_phase4", FIT_PY
        )
        mod = importlib.util.module_from_spec(spec)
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
    return mod


@pytest.fixture(scope="module")
def fitmod():
    return _load_fit_module()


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
    import ctpwa

    return cpu_value if str(ctpwa.backend()) == "cpu" else gpu_value


def _assert_close(actual, expected, what, *, rtol=None, atol=None):
    a = torch.as_tensor(actual, dtype=torch.float64).detach()
    b = torch.as_tensor(expected, dtype=torch.float64).detach()
    rtol = _tol(1e-10, 1e-7) if rtol is None else rtol
    atol = _tol(1e-9, 1e-6) if atol is None else atol
    scale = max(1.0, float(b.abs().max())) if b.numel() else 1.0
    assert a.shape == b.shape, f"{what}: shape {tuple(a.shape)} != {tuple(b.shape)}"
    err = float((a - b).abs().max()) if a.numel() else 0.0
    assert err <= atol * scale + rtol * float(b.abs().max() if b.numel() else 0.0), (
        f"{what}: max_abs_err={err:.3e} rtol={rtol:g} atol={atol:g}"
    )


def _root_plan(ana):
    return json.dumps(ana._fit_plan(), sort_keys=True, default=str)


def _build_quadratic_objective(ana, dev):
    """构造解析可验证的纯合成 Objective（无 NLL，自由坐标上的对角二次型）。

    固定参考坐标（0 与 n_coupling_free）不纳入目标；返回 target/weights 供
    解析值、梯度、Hessian 与 polish 首步核对。
    """
    import ctpwa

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
def test_fit_driver_default_objective_matches_baseline(make_analysis, dev, fitmod):
    ana = make_analysis("simple")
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


@pytest.mark.parametrize("optimizer_kind", ["reparam", "lbfgs", "projected"])
def test_fit_driver_all_optimizer_kinds_use_objective(
    make_analysis, dev, fitmod, optimizer_kind
):
    """reparam / legacy LBFGS / projected 三条拟合物路径都只经 Objective。"""
    ana = make_analysis("simple")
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


def test_fit_driver_mixed_nll_plus_constraints(make_analysis, dev, fitmod):
    """NLL + 合成约束项：stub 的 getNLL/getHessian 抛错，拟合步只经 Objective。"""
    import ctpwa

    ana = make_analysis("simple")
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


def test_fit_driver_synthetic_objective_only(make_analysis, dev, fitmod):
    """include_nll=False + 合成项：从零拟合目标驱动优化/误差字段。"""
    ana = make_analysis("with_trans")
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


def test_fit_driver_polish_first_step_exact(make_analysis, dev, fitmod):
    """polish_damped_newton 的首个 Newton/LM 步与解析值/梯度/Hessian 一致。"""
    ana = make_analysis("with_trans")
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


def test_fit_driver_detached_value_uses_analytic_gradient(make_analysis, dev, fitmod):
    """自定义 Objective（value 不带图）也能经统一接口驱动梯度回退路径。"""
    import ctpwa

    ana = make_analysis("simple")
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
def test_fit_driver_legacy_adapter_and_default_getObjective(make_analysis, dev, fitmod):
    ana = make_analysis("simple")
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


def test_fit_driver_rejects_nuisance_and_mismatch(make_analysis, dev, fitmod):
    ana = make_analysis("simple")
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


# ---------------------------------------------------------------------------
# 3) 静态检查：fit.py 目标调用统一经 Objective
# ---------------------------------------------------------------------------
def test_fit_py_target_calls_go_through_objective_static():
    src = FIT_PY.read_text(encoding="utf-8")
    tree = ast.parse(src)

    # 目标相关调用（getNLL/getHessian）只允许出现在 _LegacyAnalysisObjective 兼容
    # 适配器内部（旧 analysis/桩）；其余 fit 驱动路径不得直接调用。
    def _attr_call_names(node):
        return [
            n.func.attr
            for n in ast.walk(node)
            if isinstance(n, ast.Call)
            and isinstance(n.func, ast.Attribute)
            and n.func.attr in ("getNLL", "getHessian")
        ]

    all_calls = _attr_call_names(tree)
    assert set(all_calls) == {"getNLL", "getHessian"}, (
        f"fit.py 中除兼容适配器外仍直接调用 getNLL/getHessian: {all_calls}"
    )

    legacy_cls = next(
        n
        for n in tree.body
        if isinstance(n, ast.ClassDef) and n.name == "_LegacyAnalysisObjective"
    )
    legacy_calls = _attr_call_names(legacy_cls)
    assert set(legacy_calls) == {"getNLL", "getHessian"}
    assert len(legacy_calls) == len(all_calls), (
        "fit.py 在 _LegacyAnalysisObjective 之外仍存在 getNLL/getHessian 调用"
    )

    opt_cls = next(
        n
        for n in tree.body
        if isinstance(n, ast.ClassDef) and n.name == "UnifiedPWAOptimizer"
    )
    opt_attrs = {
        n.attr
        for n in ast.walk(opt_cls)
        if isinstance(n, ast.Attribute)
        and isinstance(n.value, ast.Attribute)
        and n.value.attr == "objective"
    }
    assert {"value", "gradient", "hessian"} <= opt_attrs, (
        f"UnifiedPWAOptimizer 应通过 self.objective 接口求值，实际属性={opt_attrs}"
    )

    # 不得出现 self.analysis.getNLL / self.analysis.getHessian / optimizer.analysis.*
    for n in ast.walk(tree):
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute):
            if n.func.attr not in ("getNLL", "getHessian"):
                continue
            owner = n.func.value
            if isinstance(owner, ast.Attribute) and owner.attr == "analysis":
                raise AssertionError(
                    f"fit.py 仍直接调用 {owner.attr}.{n.func.attr} (line {n.lineno})"
                )

    # 构造签名必须支持 objective=None 注入
    init_fn = next(
        n
        for n in ast.walk(opt_cls)
        if isinstance(n, ast.FunctionDef) and n.name == "__init__"
    )
    args = [a.arg for a in init_fn.args.args]
    assert "objective" in args, "UnifiedPWAOptimizer.__init__ 缺少 objective 参数"
    idx = args.index("objective")
    defaults = init_fn.args.defaults
    default_offset = len(args) - len(defaults)
    assert idx >= default_offset and isinstance(
        defaults[idx - default_offset], ast.Constant
    ) and defaults[idx - default_offset].value is None, (
        "objective 参数默认值应为 None"
    )

    # 适配器仅在 analysis 没有 getObjective 时启用
    resolve_fn = next(
        n
        for n in ast.walk(opt_cls)
        if isinstance(n, ast.FunctionDef) and n.name == "_resolve_objective"
    )
    resolve_src = ast.get_source_segment(src, resolve_fn)
    assert "getObjective" in resolve_src and "nNuisanceParams" in resolve_src
