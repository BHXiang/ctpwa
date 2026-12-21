"""Contracts：example/fit.py 的拟合目标调用必须统一经 Objective。

来源：``tests/test_phase4_fit_driver.py::test_fit_py_target_calls_go_through_objective_static``。
行为/过程测试在 ``tests/scenarios/test_fit_driver.py``。
"""

from __future__ import annotations

import ast

from support.paths import REPO_ROOT

FIT_PY = REPO_ROOT / "example" / "fit.py"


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
