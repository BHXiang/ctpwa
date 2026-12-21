"""Contracts：Objective 分层边界（∂A/∂θ 不进入 Objective；公共面不暴露内部类）。

来源：``tests/test_phase4_objective.py::test_objective_layering_static``。
行为/API 合同在 ``tests/functional/test_objective_api.py`` 与
``tests/scenarios/test_objective_process.py``。
"""

from __future__ import annotations

import pytest

from support.static_audit import read_repo


@pytest.mark.internal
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
        text = read_repo(rel)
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
        text = read_repo(rel)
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
