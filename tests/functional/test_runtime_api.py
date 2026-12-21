"""L2 运行时 API / owning 生命周期 / 设备容量的行为窄面（6 例）。

来源：``tests/test_runtime_boundaries.py`` 的行为/API 窄面 6 例；其余 27 个
include/依赖/源码静态审计用例移到 ``tests/contracts/test_runtime_boundaries.py``。

覆盖：
- Python 顶层公共 API 窄面：只保留小写公共类；运行期内部类型统一在
  ``ctpwa._internal``；AmpEvaluator/AmplitudeRuntime 的公开方法面收敛；
- ``AmplitudeRuntime``/``makeRuntime`` 在 Python docstring 中标注为内部/不稳定
  测试 API，内部稳定窄接口是 ``AmpEvaluator.intensity``；
- RuntimeBuilder 非单例、两次构造/两组 runtime 结果一致（无全局缓存污染）；
- 同一 DecayInfo 被多 runtime 共享且保持不可变（含 VSPACE/FREEPARAMS 两种
  参数计划并存的强度一致与销毁隔离）；
- RuntimeSpec mode/streaming/batchMode 语义、ToyMC 计划、FitResident 守卫；
- DeviceManager 的 free_memory_known 查询语义与 plan-based capacity 标量入口。

不构造 analysis、不读 data/phsp 文件；是否 internal 按用例标注（使用
``ctpwa._internal`` 的 5 例标 ``internal``；DeviceManager 用例只走公开
``ctpwa.dev()``，不标）。共享 helper 集中在 ``test_runtime_semantics.py``。
"""

from __future__ import annotations

import gc
import re

import pytest
import torch

import ctpwa
from support.paths import config_path
from support.runtime import (
    CASE_FILES,
    _assert_same,
    _decay_info,
    _load_momenta,
    _make_params,
    _requested_spec,
    _runtime_backend,
)


# ---------------------------------------------------------------------------
# 1) Python 公共 API 窄面
# ---------------------------------------------------------------------------

@pytest.mark.internal
def test_python_runtime_api_surface_is_narrow():
    # 公共顶层只保留 4 个小写类（+ backend/build_info）；运行期内部类型统一在 _internal。
    for name in ("decayinfo", "dev", "analysis", "toymc"):
        assert hasattr(ctpwa, name), f"ctpwa 缺少公共类型 {name}"
    for old in ("RuntimeSpec", "RuntimeBuilder", "AmpEvaluator",
                "AmplitudeRuntime", "AmplitudeDerivativeBlock",
                "ParameterizationSpec", "DecayInfo", "ParameterPlan"):
        assert not hasattr(ctpwa, old), f"{old} 不应是顶层公共 API（请用 ctpwa._internal.{old}）"
        assert hasattr(ctpwa._internal, old), f"ctpwa._internal 缺少内部测试类型 {old}"
    # AmpProgram / AmpCalc / 设备缓冲 / 状态快照既不是公共 API，也不应被绑定。
    for internal in ("AmpProgram", "AmpCalc", "DevBuffer", "MultiGpuStorage",
                     "FitSnapshot", "ExecutionBackend"):
        assert not hasattr(ctpwa, internal), f"内部实现类型 {internal} 不应暴露为公共 API"
        assert not hasattr(ctpwa._internal, internal), (
            f"内部实现类型 {internal} 不应被 pybind 绑定"
        )
    # RuntimeBuilder 无单例类属性/方法。
    rb_public = {n for n in dir(ctpwa._internal.RuntimeBuilder) if not n.startswith("_")}
    leaked = [n for n in rb_public if re.search(r"instance|singleton|global", n, flags=re.I)]
    assert not leaked, f"RuntimeBuilder 暴露单例式入口: {leaked}"
    # AmpEvaluator 是窄 facade；AmplitudeRuntime 仅供内部隔离测试。
    ev_public = {n for n in dir(ctpwa._internal.AmpEvaluator) if not n.startswith("_")}
    assert "intensity" in ev_public
    assert "evaluateAmplitudes" not in ev_public
    assert "amplitudeDerivatives" not in ev_public


@pytest.mark.internal
def test_internal_runtime_api_is_marked_unstable_in_python_docs():
    """AmplitudeRuntime/makeRuntime 是内部/不稳定测试 API；内部稳定窄接口是 AmpEvaluator.intensity。"""
    rt_doc = ctpwa._internal.AmplitudeRuntime.__doc__ or ""
    assert "内部" in rt_doc and "不稳定" in rt_doc, (
        "AmplitudeRuntime 类 docstring 未标注“内部/不稳定测试 API”"
    )
    assert "AmpEvaluator.intensity" in rt_doc, (
        "AmplitudeRuntime docstring 未指向内部稳定窄接口 AmpEvaluator.intensity"
    )
    for name in ("intensity", "evaluateAmplitudes", "amplitudeDerivatives"):
        doc = getattr(ctpwa._internal.AmplitudeRuntime, name).__doc__ or ""
        assert "内部" in doc and "不稳定" in doc, (
            f"AmplitudeRuntime.{name} docstring 未标注内部/不稳定测试 API"
        )
        assert "AmpEvaluator.intensity" in doc, (
            f"AmplitudeRuntime.{name} docstring 未指向 AmpEvaluator.intensity"
        )
    mk_doc = ctpwa._internal.RuntimeBuilder.makeRuntime.__doc__ or ""
    assert "内部" in mk_doc and "不稳定" in mk_doc, (
        "RuntimeBuilder.makeRuntime docstring 未标注内部/不稳定测试 API"
    )
    assert "AmpEvaluator.intensity" in mk_doc, (
        "RuntimeBuilder.makeRuntime docstring 未指向 AmpEvaluator.intensity"
    )
    ev_doc = ctpwa._internal.AmpEvaluator.intensity.__doc__ or ""
    assert "内部稳定窄接口" in ev_doc, (
        "AmpEvaluator.intensity docstring 未标明内部稳定窄接口"
    )


# ---------------------------------------------------------------------------
# 2) 行为：RuntimeBuilder 非单例；同一 DecayInfo 共享不可变
# ---------------------------------------------------------------------------

@pytest.mark.internal
def test_runtime_builder_is_not_a_singleton_and_instances_are_independent():
    info = _decay_info("simple")
    plan = info.parameterPlan(0)
    spec = _requested_spec()

    b1 = ctpwa._internal.RuntimeBuilder(info)
    b2 = ctpwa._internal.RuntimeBuilder(info)
    assert b1 is not b2, "RuntimeBuilder 每次构造应为独立对象（非单例）"
    assert b1.programSummary == b2.programSummary, "同一模型的 program 内容应一致"

    ev1 = b1.makeEvaluator(spec)
    rt1 = b1.makeRuntime(spec)
    ev2 = b2.makeEvaluator(spec)
    rt2 = b2.makeRuntime(spec)
    assert ev1 is not ev2 and rt1 is not rt2 and ev1 is not rt1
    assert ev1.programSummary == b1.programSummary

    mom = _load_momenta(5)
    params = _make_params(plan, seed=701, theta_shift=0.04, v0=0.9 - 0.1j)
    precision = ev1.resolvedSpec["precision"]
    I1 = ev1.intensity(mom, params)
    I_rt1 = rt1.intensity(mom, params)
    I2 = ev2.intensity(mom, params)
    I_rt2 = rt2.intensity(mom, params)
    for got, ctx in ((I_rt1, "rt1"), (I2, "ev2"), (I_rt2, "rt2")):
        _assert_same(got, I1, precision, f"independent builder/runtime {ctx}")

    # 后建实例/后建 builder 不得改变既有实例结果（无全局缓存污染）。
    b3 = ctpwa._internal.RuntimeBuilder(info)
    _ = b3.makeEvaluator(spec).intensity(mom, params)
    I1_again = ev1.intensity(mom, params)
    _assert_same(I1_again, I1, precision, "ev1 after later builder/evaluator creation")
    assert ev1.lastPlan["nEvents"] == 5


@pytest.mark.internal
def test_decay_info_shared_by_multiple_runtimes_is_immutable():
    cfg = str(config_path(CASE_FILES["simple"]))
    info = ctpwa.decayinfo(cfg)
    assert info.isValid(), info.errors()
    plan0 = info.parameterPlan(0)
    plan1 = info.parameterPlan(1)
    assert plan0.nVector() == plan1.nVector() and plan0.nTheta() == plan1.nTheta()

    snap = {
        "paramNames": list(info.paramNames()),
        "resonanceParamNames": list(info.resonanceParamNames()),
        "amplitudeNames": list(info.amplitudeNames()),
        "exactchains": list(info.exactchains()),
        "nChains": info.profile().nChains,
        "nAmplitudes": info.profile().nAmplitudes,
        "nTheta": info.profile().nTheta,
        "plan0_paramNames": plan0.paramNames(),
        "plan1_paramNames": plan1.paramNames(),
        "theta0": [(s.name, s.blockIndex, s.initValue, s.lower, s.upper)
                   for s in plan0.theta.slots],
        "theta1": [(s.name, s.blockIndex, s.initValue, s.lower, s.upper)
                   for s in plan1.theta.slots],
    }
    assert plan0.paramNames()[:plan0.nVector()] == plan0.couplingParamNames()
    assert snap["theta0"] == snap["theta1"], "VSPACE 不应改变 theta 绑定"
    assert snap["plan0_paramNames"] != snap["plan1_paramNames"], (
        "simple 的 FREEPARAMS/VSPACE 耦合参数名应不同（VSPACE 为逐振幅名）"
    )

    # DecayInfo 对外只读：不能赋值覆盖；返回列表是副本；Plan/Profile 只读。
    with pytest.raises(AttributeError):
        info.paramNames = lambda: []
    with pytest.raises(AttributeError):
        info.parameters = []
    names = info.paramNames()
    names.append("__mutated__")
    assert "__mutated__" not in info.paramNames()
    with pytest.raises(AttributeError):
        plan0.profile.nChains = 99
    with pytest.raises(AttributeError):
        plan0.theta.slots[0].name = "hacked"
    slots = list(plan0.theta.slots)
    slots.clear()
    assert len(plan0.theta.slots) == len(snap["theta0"])

    # 同一 DecayInfo 构造不同参数计划的两个 runtime（FREEPARAMS / VSPACE），共享静态模型。
    spec = _requested_spec()
    b_fp = ctpwa._internal.RuntimeBuilder(info, 0)
    b_vs = ctpwa._internal.RuntimeBuilder(info, 1)
    assert b_fp.programSummary["paramNames"] == snap["plan0_paramNames"]
    assert b_vs.programSummary["paramNames"] == snap["plan1_paramNames"]
    assert b_fp.programSummary["nAmplitudes"] == b_vs.programSummary["nAmplitudes"]
    assert b_fp.programSummary["nTheta"] == b_vs.programSummary["nTheta"]

    ev_fp = b_fp.makeEvaluator(spec)
    ev_vs = b_vs.makeEvaluator(spec)
    mom = _load_momenta(5)
    params = _make_params(plan0, seed=801, theta_shift=0.05, v0=0.9 - 0.1j)
    precision = ev_fp.resolvedSpec["precision"]
    I_fp = ev_fp.intensity(mom, params)
    I_vs = ev_vs.intensity(mom, params)
    assert torch.isfinite(I_fp).all() and torch.isfinite(I_vs).all()
    _assert_same(I_vs, I_fp, precision, "shared DecayInfo FREEPARAMS vs VSPACE")

    # 销毁其中一个 runtime/builder 不影响另一个，也不修改 DecayInfo。
    del ev_fp, b_fp
    gc.collect()
    I_vs_again = ev_vs.intensity(mom, params)
    _assert_same(I_vs_again, I_vs, precision, "survivor after shared-info sibling destroyed")
    assert ev_vs.lastPlan["nEvents"] == 5

    # 共享静态模型全程未被运行期改写。
    assert list(info.paramNames()) == snap["paramNames"]
    assert list(info.resonanceParamNames()) == snap["resonanceParamNames"]
    assert list(info.amplitudeNames()) == snap["amplitudeNames"]
    assert list(info.exactchains()) == snap["exactchains"]
    assert info.profile().nChains == snap["nChains"]
    assert info.profile().nAmplitudes == snap["nAmplitudes"]
    assert info.profile().nTheta == snap["nTheta"]
    assert info.parameterPlan(0).paramNames() == snap["plan0_paramNames"]
    assert info.parameterPlan(1).paramNames() == snap["plan1_paramNames"]
    assert [(s.name, s.blockIndex, s.initValue, s.lower, s.upper)
            for s in info.parameterPlan(0).theta.slots] == snap["theta0"]
    assert [(s.name, s.blockIndex, s.initValue, s.lower, s.upper)
            for s in info.parameterPlan(1).theta.slots] == snap["theta1"]


# ---------------------------------------------------------------------------
# 3) RuntimeSpec mode/streaming、ToyMC 计划、FitResident 守卫与 DeviceManager 行为
# ---------------------------------------------------------------------------

@pytest.mark.internal
def test_runtime_spec_modes_toymc_plan_and_fitresident_guard():
    info = _decay_info("simple")
    plan = info.parameterPlan(0)
    builder = ctpwa._internal.RuntimeBuilder(info)

    # 默认/兼容属性
    s0 = ctpwa._internal.RuntimeSpec()
    assert s0.mode == "batch" and s0.streaming is False
    assert s0.hasEventLayout is False and s0.batchMode is True
    assert ctpwa._internal.RuntimeSpec("cpu", 0, "double", 32, 1).mode == "batch"

    # mode/streaming/batchMode 语义（batchMode 只读 = mode != fit_resident）
    s_fit = ctpwa._internal.RuntimeSpec(backend=_runtime_backend(), mode="fit_resident",
                              n_gpus=2, device=1, streaming=True)
    assert s_fit.mode == "fit_resident" and s_fit.streaming is True
    assert s_fit.batchMode is False and s_fit.hasEventLayout is False
    s_toy = ctpwa._internal.RuntimeSpec(backend=_runtime_backend(), mode="toymc",
                              streaming=True)
    assert s_toy.mode == "toymc" and s_toy.streaming is True
    assert s_toy.batchMode is True
    with pytest.raises(ValueError):
        ctpwa._internal.RuntimeSpec(mode="bogus")

    # 运行时属性只读
    for attr, value in (("mode", "batch"), ("streaming", False),
                        ("hasEventLayout", True)):
        with pytest.raises(AttributeError):
            setattr(s_toy, attr, value)

    # ToyMC 计划独立构建：普通 runtime 接受 toymc 单设备，lastPlan 保留 mode/streaming
    rt = builder.makeRuntime(s_toy)
    mom = _load_momenta(5)
    params = _make_params(plan, seed=901, theta_shift=0.04)
    out = rt.intensity(mom, params)
    assert out.shape == (5,) and torch.isfinite(out).all()
    lp = rt.lastPlan
    assert lp["spec"].mode == "toymc" and lp["spec"].streaming is True
    assert lp["nEvents"] == 5 and lp["nGpus"] == 1
    assert rt.spec.mode == "toymc" and rt.spec.streaming is True
    # 普通 batch/ToyMC runtime 不持有 FitExecutionPlan，fit 报告为空
    assert rt.hasFitPlan is False and rt.fitPlan is None
    assert list(rt.fitRuntimeCacheBytesPerGpu) == []
    assert list(rt.fitSlTablePeakBytesPerGpu) == []
    # 普通 batch/ToyMC runtime 无 fit scan context → 全部 scan 报告为空。
    for name in ("fitScanRuntimeCacheBytesPerGpu", "fitScanSlTablePeakBytesPerGpu",
                 "fitScanSlAuxPeakBytesPerGpu", "fitScanSlScratchPeakBytesPerGpu",
                 "fitScanAmpCalcCacheBytesPerGpu", "fitScanReduceScratchBytesPerGpu",
                 "fitBatchApiCachePeakBytesPerGpu"):
        assert list(getattr(rt, name)) == [], f"普通 runtime {name} 应为空"

    # FitResident 需 C++ 内部 makeFitRuntime(plan)；普通 makeRuntime/makeEvaluator 显式拒绝
    for maker in (builder.makeRuntime, builder.makeEvaluator):
        with pytest.raises(RuntimeError):
            maker(ctpwa._internal.RuntimeSpec(backend=_runtime_backend(),
                                    mode="fit_resident", n_gpus=1, device=0))
        with pytest.raises(RuntimeError):
            maker(ctpwa._internal.RuntimeSpec(backend=_runtime_backend(),
                                    mode="fit_resident", n_gpus=2, device=1))
    # Batch/ToyMC 仍限单设备
    with pytest.raises(RuntimeError):
        builder.makeRuntime(ctpwa._internal.RuntimeSpec(backend=_runtime_backend(),
                                              mode="toymc", n_gpus=2))
    with pytest.raises(RuntimeError):
        builder.makeRuntime(ctpwa._internal.RuntimeSpec(backend=_runtime_backend(),
                                              mode="batch", device=1))


def test_device_manager_free_memory_known_and_capacity_b3():
    dm = ctpwa.dev()
    dm.detect()
    assert dm.numDevices() >= 1
    for i in range(dm.numDevices()):
        known = dm.deviceFreeMemoryKnown(i)
        assert isinstance(known, bool)
        if known:
            assert dm.deviceMemoryFree(i) > 0
            assert dm.deviceMemoryFree(i) <= dm.deviceMemoryTotal(i)
    # 旧标量入口行为保持：小样本 OK、超大 FAIL
    status, *_ = dm.checkCapacity([1000], 4, 3, 1, 3, True)
    assert status == 0
    status, *_ = dm.checkCapacity([1000000000], 28, 3, 2, 3, True)
    assert status == 2
