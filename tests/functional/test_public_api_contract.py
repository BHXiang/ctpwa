"""L2 公共 API 合同：顶层门面、`_internal` 转发、静态模型 / analysis API 面。

抓的 bug：
- 顶层公共命名空间泄漏内部类型（旧 CamelCase 名、state/result/pybind 调试类型）；
- `_internal` 漏转发后端符号，旧 CamelCase 别名失效；
- 公共静态模型（``decayinfo``）与 ``analysis.getDecayInfo()`` 暴露的模型/计划不一致；
- 公共 analysis 方法被误删，或内部 viewer（getEventData/getRuntime/...）被绑成公共 API。

环境：后端通用；`test_public_facade...` 检查实际加载的 `ctpwa._<backend>` 模块，
其余用例只需 host 静态模型或轻量 analysis 构造。
"""

from __future__ import annotations

import importlib
import inspect

import pytest

import ctpwa
from support.paths import CONFIGS_DIR

pytestmark = pytest.mark.internal

#: 顶层公共 API：4 个小写类 + backend/build_info。
PUBLIC_API = {
    "decayinfo": "class",
    "dev": "class",
    "analysis": "class",
    "toymc": "class",
    "backend": "function",
    "build_info": "function",
}

#: 这些历史/内部名字**不得**再出现在顶层公共命名空间；统一在 ``ctpwa._internal``。
INTERNAL_NOT_PUBLIC = (
    "DecayInfo", "DeviceManager", "devicemanager", "ToyMC",
    "RuntimeBuilder", "RuntimeSpec", "AmpEvaluator", "AmplitudeRuntime",
    "ParameterizationSpec", "ParameterPlan", "CouplingMap",
    "PhaseSpaceGenerator", "PhaseSpaceSource", "GenbodPhaseSpaceSource",
    "TGenPhaseSpaceSource", "PhaseSpaceBatch",
    "Objective", "LikelihoodTerm", "GaussianConstraintTerm",
    "QuadraticPenaltyTerm", "ObjectiveEvaluation", "writeMC",
)

#: 不得泄漏进公共命名空间 / `_internal` 绑定的 state / result 类型。
STATE_RESULT_TYPES = [
    "AnalysisState",
    "FitSnapshot",
    "EventData",
    "FitResult",
    "FitAmplitudeOps",
    "AmplitudeCache",
    "GramCache",
    "EventDataBuilder",
    "StateEpoch",
]


def test_public_facade_is_minimal_and_internal_namespace_forwards_backend():
    """顶层公共 API 只有 4 个小写类 + backend/build_info；其余在 `_internal`。

    历史教训（0.3.15→0.3.16）是“漏转发”；现在公共门面刻意保持精简：
      * `__all__` 精确等于 6 个公共名字；
      * 4 个公共类均为小写（decayinfo/dev/analysis/toymc）；
      * 旧 CamelCase/调试类型不再出现在顶层；
      * 后端模块的全部非下划线符号仍通过 `ctpwa._internal` 可访问（测试/高级用途）。
    """
    assert set(ctpwa.__all__) == set(PUBLIC_API), (
        f"ctpwa.__all__ 应精确为公共 API {sorted(PUBLIC_API)}，实际 {ctpwa.__all__}"
    )
    for name, kind in PUBLIC_API.items():
        assert hasattr(ctpwa, name), f"ctpwa.{name} 缺失"
        obj = getattr(ctpwa, name)
        if kind == "class":
            assert inspect.isclass(obj), f"ctpwa.{name} 应为类"
        else:
            assert callable(obj), f"ctpwa.{name} 应为可调用"
        assert name == name.lower(), f"公共名字应小写: {name}"

    for old in INTERNAL_NOT_PUBLIC:
        assert not hasattr(ctpwa, old), (
            f"{old} 不应再是顶层公共 API（请用 ctpwa._internal.{old}）"
        )

    impl = importlib.import_module(f"ctpwa._{ctpwa.backend()}")
    missing = [
        n for n in dir(impl)
        if not n.startswith("_") and not hasattr(ctpwa._internal, n)
    ]
    assert not missing, f"_internal 未转发后端符号: {missing}"
    # 内部命名空间保留旧 CamelCase 别名，方便旧测试/调试代码指向同一 pybind 类型。
    assert ctpwa._internal.DecayInfo is ctpwa.decayinfo
    assert ctpwa._internal.DeviceManager is ctpwa.dev
    assert ctpwa._internal.devicemanager is ctpwa.dev
    assert ctpwa._internal.ToyMC is ctpwa.toymc


def test_public_model_api_surface():
    """公共静态模型只有小写 `decayinfo`；计划/绑定类型仅在 `_internal`，内部 Plan/ModelPlan 不导出。"""
    assert hasattr(ctpwa, "decayinfo")
    assert not hasattr(ctpwa, "DecayInfo"), "CamelCase 旧名不应是公共 API"
    Spec = getattr(ctpwa._internal, "ParameterizationSpec", None)
    assert Spec is not None, "ctpwa._internal.ParameterizationSpec 未暴露"
    assert Spec.FREEPARAMS != Spec.VSPACE
    for cls_name in ("ParameterPlan", "CouplingMap", "ThetaBindings", "ThetaSlot", "Profile"):
        assert hasattr(ctpwa._internal, cls_name), f"ctpwa._internal.{cls_name} 未暴露（内部合同）"
        assert not hasattr(ctpwa, cls_name), f"{cls_name} 不应是顶层公共 API"
    assert not hasattr(ctpwa._internal, "ModelPlan"), "内部实现名 ModelPlan 不得成为公共类型"
    assert not hasattr(ctpwa._internal, "Plan"), "内部 PImpl 类型 Plan 不得成为公共类型"

    info = ctpwa.decayinfo(str(CONFIGS_DIR / "simple.yml"))
    assert info.isValid(), info.errors()
    for attr in ("errors", "isValid", "profile", "parameterPlan",
                 "paramNames", "resonanceParamNames", "nFreeParams"):
        assert callable(getattr(info, attr, None)), f"decayinfo 缺少 API {attr}"

    for mode in (0, 1):
        plan = info.parameterPlan(mode)
        assert isinstance(plan, ctpwa._internal.ParameterPlan)
        assert isinstance(plan.coupling, ctpwa._internal.CouplingMap)
        assert isinstance(plan.theta, ctpwa._internal.ThetaBindings)
        assert isinstance(plan.profile, ctpwa._internal.Profile)
        for slot in plan.theta.slots:
            assert isinstance(slot, ctpwa._internal.ThetaSlot)


def test_analysis_get_decay_info_exposes_same_static_model(fresh_analysis):
    """analysis 新增 getDecayInfo()：返回共享不可变模型的 DecayInfo，计划与 analysis 一致。"""
    cfg = str(CONFIGS_DIR / "simple.yml")
    standalone = ctpwa.decayinfo(cfg)
    ana = fresh_analysis("simple")
    gi = ana.getDecayInfo()
    assert isinstance(gi, ctpwa.decayinfo), "getDecayInfo() 应返回 DecayInfo"
    assert gi.isValid(), f"analysis 的 DecayInfo 应有效: {gi.errors()}"
    # 共享同一静态模型：与独立构造的 DecayInfo 逐项一致。
    assert gi.exactchains() == standalone.exactchains()
    assert gi.amplitudeNames() == standalone.amplitudeNames()
    assert gi.paramNames() == standalone.paramNames()
    assert gi.resonanceParamNames() == standalone.resonanceParamNames()
    for mode in (0, 1):
        assert (gi.parameterPlan(mode).paramNames()
                == standalone.parameterPlan(mode).paramNames())
        assert gi.parameterPlan(mode).profile.nAmplitudes == standalone.profile().nAmplitudes
    # analysis 的参数向量/名字来自该静态模型计划。
    assert list(ana.getParamNames()) == gi.parameterPlan(0).paramNames()
    assert ana.getNVector() == gi.parameterPlan(0).nVector()
    assert ana.getNFreeTheta() == gi.parameterPlan(0).nTheta()


def test_public_namespace_does_not_export_state_or_result_types():
    """公共命名空间与 `_internal` 都不导出内部 state/result 类型，`__all__` 也不泄漏。"""
    for name in STATE_RESULT_TYPES:
        assert not hasattr(ctpwa, name), (
            f"ctpwa public namespace must not export internal state/result type {name}"
        )
        assert not hasattr(ctpwa._internal, name), (
            f"ctpwa._internal must not bind internal state/result type {name}"
        )
    exported = set(getattr(ctpwa, "__all__", []))
    leaked = sorted(exported & set(STATE_RESULT_TYPES))
    assert not leaked, f"ctpwa.__all__ leaks internal state/result types: {leaked}"


def test_public_analysis_api_surface_preserved():
    """P2B.6: public analysis API stays available; internal viewers stay C++-only."""
    expected = [
        "getNLL",
        "getHessian",
        "reCalcAmp",
        "writeResult",
        "writeInterfResult",
        "getFitFractions",
        "getEfficiency",
        "getIntensity",
        "generateMC",
        "getPhspTensor",
        "getDataTensor",
        "getBkgTensor",
        "getSLVectors",
        "getFreeBlockInfo",
        "getDecayInfo",
        "getNVector",
        "getNFreeTheta",
        "getParamNames",
        "getFreeResParams",
        "release",
        "isValid",
    ]
    for name in expected:
        assert callable(getattr(ctpwa.analysis, name, None)), (
            f"public analysis API {name} disappeared (P2B.6 requires keeping the public API)"
        )
    for forbidden in (
        "getEventData",
        "getAnalysisState",
        "getRuntime",
        "snapshot",
        "getFitSnapshot",
        "getFitResult",
    ):
        assert not hasattr(ctpwa.analysis, forbidden), (
            f"analysis.{forbidden} must not be part of the public Python API"
        )
