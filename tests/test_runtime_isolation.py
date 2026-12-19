"""M2 / G2A — 运行时实例隔离验收：独立 runtime/evaluator、无共享可变状态。

对应 ARCHITECTURE_REFACTOR_PLAN.md：
- §1.3（决定 3/4/5/6）：analysis/ToyMC 共享不可变 DecayInfo/AmpProgram，但各自
  持有独立的 AmplitudeRuntime 与 workspace；RuntimeBuilder 每次 makeRuntime/
  makeEvaluator 创建新 runtime，不设进程级单例、不依赖全局缓存；AmpEvaluator 是
  owning facade；
- §3.3.2：共享静态模型，不共享可变 runtime；
- §5 Phase 2A（P2A.2/P2A.5）与 Gate G2A：两个 runtime 实例交替使用不互相污染；
- §7.1 运行时层测试。

覆盖：
1. 同一 RuntimeBuilder 两次 makeEvaluator：不同 params/不同 batch 尺寸交替调用，
   结果与“只调用一次的独立实例”逐值一致；各自 lastPlan 只反映自己的 batch；
2. 同一 RuntimeBuilder 两次 makeRuntime（AmplitudeRuntime 内部接口）交替使用，
   evaluateAmplitudes/amplitudeDerivatives/intensity 互相不污染；销毁其一不影响另一个；
3. 两个独立 RuntimeBuilder / 两个不同静态模型交替调用，无跨模型全局缓存；
4. 销毁一个 evaluator 不影响另一个；builder 仍可创建新实例；
5. builder 与 Python DecayInfo 被销毁后，evaluator/runtime 仍可独立求值（owning
   生命周期，不反向依赖外部对象）；
6. 单实例跨 batch 尺寸（5/12/23）复用内部缓冲/偏移时，逐事件结果与更大 batch 的
   前缀一致，不残留旧 batch offset；lastPlan 的 workspace 布局（theta|v_ext|upcast）
   与 intensity 独立输出预算随各 batch 计划正确刷新。

全部测试不构造 analysis、不读 data/phsp 文件（momenta 由测试自行读取后显式传入）。

运行：
    PYTHONPATH=.. CTPWA_QUIET=1 python3 -m pytest tests/test_runtime_isolation.py -v
"""

from __future__ import annotations

import gc
from pathlib import Path

import numpy as np
import pytest
import torch

import ctpwa

TESTS_DIR = Path(__file__).resolve().parent
CONFIGS_DIR = TESTS_DIR / "configs"
DATA_DIR = TESTS_DIR / "data"

CASE_FILES = {
    "simple": "simple.yml",
    "constraints_fix": "constraints_fix.yml",
}
FINAL_STATE_ORDER = ["Kp", "Km", "eta"]


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _runtime_backend() -> str:
    return "cpu" if ctpwa.backend() == "cpu" else "cuda"


def _requested_spec(**overrides):
    kw = dict(backend=_runtime_backend(), device=0, precision="auto",
              batch_size=0, n_gpus=1)
    kw.update(overrides)
    return ctpwa._internal.RuntimeSpec(**kw)


_INFO_CACHE: dict[str, ctpwa.decayinfo] = {}


def _decay_info(case: str) -> ctpwa.decayinfo:
    if case not in _INFO_CACHE:
        info = ctpwa.decayinfo(str(CONFIGS_DIR / CASE_FILES[case]))
        assert info.isValid(), f"{case}: DecayInfo 无效: {info.errors()}"
        _INFO_CACHE[case] = info
    return _INFO_CACHE[case]


_MOMENTA_CACHE: dict[int, torch.Tensor] = {}


def _load_momenta(n: int) -> torch.Tensor:
    assert tuple(FINAL_STATE_ORDER) == ("Kp", "Km", "eta")
    if n not in _MOMENTA_CACHE:
        raw = np.loadtxt(DATA_DIR / "test_phsp.dat", dtype=np.float64)
        assert raw.shape[0] % 3 == 0
        mom = torch.from_numpy(raw.reshape(-1, 3, 4)[:n].copy())
        assert mom.dtype == torch.float64 and mom.shape == (n, 3, 4)
        _MOMENTA_CACHE[n] = mom
    return _MOMENTA_CACHE[n]


def _make_params(plan, *, seed: int = 0, theta_shift: float = 0.0,
                 v0: complex = 1.0 + 0.0j, coupling_scale: float = 0.35) -> torch.Tensor:
    nv, nt = plan.nVector(), plan.nTheta()
    p = torch.zeros(2 * nv + nt, dtype=torch.float64)
    if nv:
        p[0] = float(v0.real)
        p[nv] = float(v0.imag)
        if nv > 1:
            g = torch.Generator().manual_seed(seed)
            p[1:nv] = torch.rand(nv - 1, generator=g) * coupling_scale
            p[nv + 1:2 * nv] = (torch.rand(nv - 1, generator=g) - 0.5) * coupling_scale
    for i, slot in enumerate(plan.theta.slots):
        span = float(slot.upper) - float(slot.lower)
        value = float(slot.initValue) + theta_shift * span
        assert float(slot.lower) - 1e-12 <= value <= float(slot.upper) + 1e-12
        p[2 * nv + i] = value
    return p


def _tolerance(precision: str, ref: torch.Tensor) -> tuple[float, float]:
    """“逐值一致”容差：double/hybrid 用 1e-12 级；原生 float 用 1e-5 级。"""
    rel = 1e-12 if precision in ("double", "hybrid") else 1e-5
    scale = max(1.0, float(ref.abs().max())) if ref.numel() else 1.0
    return rel, rel * scale


def _assert_same(got: torch.Tensor, ref: torch.Tensor, precision: str, ctx: str) -> None:
    assert isinstance(got, torch.Tensor), f"{ctx}: 应返回 torch.Tensor"
    assert got.device.type == "cpu", f"{ctx}: 返回应在 CPU"
    assert got.dtype == torch.float64, f"{ctx}: 返回 dtype 应为 float64"
    assert got.shape == ref.shape, f"{ctx}: shape {tuple(got.shape)} != {tuple(ref.shape)}"
    assert torch.isfinite(got).all(), f"{ctx}: got 含非有限值"
    assert (got >= -1e-12).all(), f"{ctx}: got 出现负值"
    rtol, atol = _tolerance(precision, ref)
    try:
        torch.testing.assert_close(got, ref, rtol=rtol, atol=atol)
    except AssertionError as exc:  # noqa: PERF203
        diff = (got - ref).abs()
        raise AssertionError(
            f"{ctx}: 交错/复用后结果不一致 (precision={precision}, rtol={rtol}, atol={atol}); "
            f"max_abs={diff.max().item():.3e}\n{exc}"
        ) from exc


def _align256(n: int) -> int:
    return (n + 255) & ~255


def _expected_workspace_layout(p: dict) -> dict:
    """独立复算 workspace=theta+v_ext+upcast 三区口径（不引用生产实现）。"""
    theta_region = _align256(p["nTheta"] * 8)
    v_ext_elem = 8 if (p["floatAmps"] and p["dFFloat"]) else 16
    v_ext_region = _align256(p["nAmplitudes"] * v_ext_elem)
    needs_upcast = p["floatAmps"] and not p["dFFloat"]
    upcast_region = (
        _align256(p["nEvents"] * p["nPolar"] * p["nAmplitudes"] * 16)
        if needs_upcast else 0
    )
    v_ext_off = theta_region
    upcast_off = v_ext_off + v_ext_region
    return {
        "thetaOff": 0,
        "vExtOff": v_ext_off,
        "upcastOff": upcast_off,
        "total": upcast_off + upcast_region,
    }


def _assert_workspace_layout(p: dict, ctx: str) -> None:
    """校验 lastPlan 的 workspaceLayoutsPerGpu 与 workspaceBytes*/intensityBytes* 自洽。"""
    layouts = p["workspaceLayoutsPerGpu"]
    assert isinstance(layouts, list) and len(layouts) == p["nGpus"] == 1, (
        f"{ctx}: workspaceLayoutsPerGpu 应为长度 nGpus=1 的 list，实际 {layouts!r}"
    )
    lay = layouts[0]
    assert isinstance(lay, dict) and set(lay) == {"thetaOff", "vExtOff", "upcastOff", "total"}, (
        f"{ctx}: workspaceLayoutsPerGpu[0] 键集合异常: {sorted(lay)}"
    )
    assert 0 <= lay["thetaOff"] <= lay["vExtOff"] <= lay["upcastOff"] <= lay["total"]
    expected = _expected_workspace_layout(p)
    assert lay == expected, (
        f"{ctx}: workspace layout {lay} != 期望 {expected} (theta+v_ext+upcast; intensity 独立)"
    )
    assert p["workspaceBytes"] == lay["total"] == p["workspaceBytesPerGpu"][0]
    assert p["intensityBytes"] == p["nEvents"] * 8
    assert p["intensityBytesPerGpu"] == [p["nEvents"] * 8]


def _build_evaluator_only(cfg: Path, spec) -> ctpwa._internal.AmpEvaluator:
    """返回 owning AmpEvaluator；局部 DecayInfo/RuntimeBuilder 在返回时销毁。"""
    info = ctpwa.decayinfo(str(cfg))
    assert info.isValid(), info.errors()
    builder = ctpwa._internal.RuntimeBuilder(info, 0)
    return builder.makeEvaluator(spec)


def _build_runtime_only(cfg: Path, spec) -> ctpwa._internal.AmplitudeRuntime:
    """返回独立 AmplitudeRuntime；局部 DecayInfo/RuntimeBuilder 在返回时销毁。"""
    info = ctpwa.decayinfo(str(cfg))
    assert info.isValid(), info.errors()
    builder = ctpwa._internal.RuntimeBuilder(info, 0)
    return builder.makeRuntime(spec)


# ---------------------------------------------------------------------------
# 1) 同一 RuntimeBuilder 的多个 AmpEvaluator 交替使用
# ---------------------------------------------------------------------------

def test_two_evaluators_from_same_builder_are_independent():
    info = _decay_info("constraints_fix")
    plan = info.parameterPlan(0)
    builder = ctpwa._internal.RuntimeBuilder(info, plan)
    spec = _requested_spec()
    assert list(builder.finalStateOrder) == FINAL_STATE_ORDER

    p_a = _make_params(plan, seed=101, theta_shift=-0.10, v0=1.0 + 0.0j)
    p_b = _make_params(plan, seed=202, theta_shift=0.12, v0=0.7 - 0.35j)
    mom_small = _load_momenta(9)
    mom_large = _load_momenta(27)

    # 基线：两个只求值一次的独立 evaluator 作为参考；随后立即销毁。
    ref_a_ev = builder.makeEvaluator(spec)
    ref_b_ev = builder.makeEvaluator(spec)
    precision = ref_a_ev.resolvedSpec["precision"]
    I_ref_a = ref_a_ev.intensity(mom_small, p_a)
    I_ref_b = ref_b_ev.intensity(mom_large, p_b)
    assert ref_a_ev.lastPlan["nEvents"] == 9
    assert ref_b_ev.lastPlan["nEvents"] == 27
    del ref_a_ev, ref_b_ev
    gc.collect()

    e1 = builder.makeEvaluator(spec)
    e2 = builder.makeEvaluator(spec)
    assert e1 is not e2, "makeEvaluator 每次应返回独立实例"

    # 交错：不同 params + 不同批大小，交替驱动两个 evaluator。
    I1_a = e1.intensity(mom_small, p_a)
    assert e1.lastPlan["nEvents"] == 9
    I2_b = e2.intensity(mom_large, p_b)
    assert e2.lastPlan["nEvents"] == 27
    # e2 的求值绝不能改写 e1 的 batch 计划/偏移。
    assert e1.lastPlan["nEvents"] == 9, "e2 的调用污染了 e1 的 lastPlan"
    assert e1.lastPlan["ampTableBytes"] == 9 * builder.nPolarizations * builder.nAmplitudes * (
        8 if precision != "double" else 16
    )

    I1_b = e1.intensity(mom_large, p_b)
    assert e1.lastPlan["nEvents"] == 27
    I2_a = e2.intensity(mom_small, p_a)
    assert e2.lastPlan["nEvents"] == 9

    # 再切回最初的 (params, batch)，确认没有残留的上一轮计划/缓冲。
    I1_a2 = e1.intensity(mom_small, p_a)
    I2_b2 = e2.intensity(mom_large, p_b)
    assert e1.lastPlan["nEvents"] == 9
    assert e2.lastPlan["nEvents"] == 27

    for got, ref, ctx in (
        (I1_a, I_ref_a, "e1/a/small"),
        (I1_a2, I_ref_a, "e1/a/small(again)"),
        (I2_a, I_ref_a, "e2/a/small"),
        (I1_b, I_ref_b, "e1/b/large"),
        (I2_b, I_ref_b, "e2/b/large"),
        (I2_b2, I_ref_b, "e2/b/large(again)"),
    ):
        _assert_same(got, ref, precision, ctx)
    # 两个实例对同一输入逐值一致。
    _assert_same(I1_a, I2_a, precision, "e1 vs e2 (small)")
    _assert_same(I1_b, I2_b, precision, "e1 vs e2 (large)")

    # 销毁 e2 后 e1 仍可用；e1 的结果不因旁观者销毁而变化。
    del e2
    gc.collect()
    I1_a3 = e1.intensity(mom_small, p_a)
    _assert_same(I1_a3, I_ref_a, precision, "e1 after e2 destroyed")
    assert e1.lastPlan["nEvents"] == 9


# ---------------------------------------------------------------------------
# 2) 同一 RuntimeBuilder 的多个 AmplitudeRuntime 交替使用
# ---------------------------------------------------------------------------

def test_two_amplitude_runtime_instances_interleaved():
    info = _decay_info("constraints_fix")
    plan = info.parameterPlan(0)
    builder = ctpwa._internal.RuntimeBuilder(info, plan)
    spec = _requested_spec()

    p_a = _make_params(plan, seed=211, theta_shift=-0.08, v0=0.9 - 0.15j)
    p_b = _make_params(plan, seed=223, theta_shift=0.10, v0=0.75 + 0.25j)
    mom_small = _load_momenta(6)
    mom_large = _load_momenta(17)

    # 参考强度来自独立 evaluator（AmpEvaluator 与 AmplitudeRuntime 同内核）。
    ev_ref = builder.makeEvaluator(spec)
    precision = ev_ref.resolvedSpec["precision"]
    I_ref_a = ev_ref.intensity(mom_small, p_a)
    I_ref_b = ev_ref.intensity(mom_large, p_b)

    rt1 = builder.makeRuntime(spec)
    rt2 = builder.makeRuntime(spec)
    assert rt1 is not rt2, "makeRuntime 每次应返回独立 AmplitudeRuntime"
    assert rt1.nVector() == rt2.nVector() == builder.nVector
    assert rt1.nTheta() == rt2.nTheta() == builder.nTheta

    # 交错 eA/导数；导数布局应只依赖模型/theta 绑定，与实例无关。
    assert rt1.evaluateAmplitudes(mom_small, p_a) is None
    blocks1 = rt1.amplitudeDerivatives(mom_small, p_a)
    assert rt1.lastPlan["nEvents"] == 6
    assert rt2.evaluateAmplitudes(mom_large, p_b) is None
    blocks2 = rt2.amplitudeDerivatives(mom_large, p_b)
    assert rt2.lastPlan["nEvents"] == 17
    assert rt1.lastPlan["nEvents"] == 6, "rt2 的求值改写了 rt1 的 lastPlan"
    layout1 = [(b.blockIndex, b.site, b.nSl, b.nFree, tuple(b.freeGlobalIndices)) for b in blocks1]
    layout2 = [(b.blockIndex, b.site, b.nSl, b.nFree, tuple(b.freeGlobalIndices)) for b in blocks2]
    assert layout1 == layout2, "同一模型的 derivative 布局应跨实例一致"
    assert len(blocks1) == builder.profile.nBlocks

    I1_a = rt1.intensity(mom_small, p_a)
    I2_b = rt2.intensity(mom_large, p_b)
    assert rt1.lastPlan["nEvents"] == 6 and rt2.lastPlan["nEvents"] == 17
    _assert_same(I1_a, I_ref_a, precision, "rt1/a/small")
    _assert_same(I2_b, I_ref_b, precision, "rt2/b/large")

    # 交叉 batch/params：rt1 跑 large/p_b，rt2 跑 small/p_a。
    I1_b = rt1.intensity(mom_large, p_b)
    I2_a = rt2.intensity(mom_small, p_a)
    assert rt1.lastPlan["nEvents"] == 17 and rt2.lastPlan["nEvents"] == 6
    _assert_same(I1_b, I_ref_b, precision, "rt1/b/large")
    _assert_same(I2_a, I_ref_a, precision, "rt2/a/small")

    # 销毁 rt2 不影响 rt1；销毁 rt1 后再建新 runtime 仍与参考一致（builder 无缓存污染）。
    del rt2
    gc.collect()
    I1_a2 = rt1.intensity(mom_small, p_a)
    _assert_same(I1_a2, I_ref_a, precision, "rt1 after rt2 destroyed")
    assert rt1.lastPlan["nEvents"] == 6

    del rt1
    gc.collect()
    rt3 = builder.makeRuntime(spec)
    I3 = rt3.intensity(mom_large, p_b)
    _assert_same(I3, I_ref_b, precision, "fresh runtime after both destroyed")
    assert rt3.lastPlan["nEvents"] == 17


# ---------------------------------------------------------------------------
# 3) 两个独立 RuntimeBuilder / 两个不同模型交替使用
# ---------------------------------------------------------------------------

def test_two_independent_builders_and_models_do_not_share():
    info_s = _decay_info("simple")
    info_c = _decay_info("constraints_fix")
    plan_s = info_s.parameterPlan(0)
    plan_c = info_c.parameterPlan(0)
    builder_s = ctpwa._internal.RuntimeBuilder(info_s, plan_s)
    builder_c = ctpwa._internal.RuntimeBuilder(info_c, plan_c)
    assert builder_s is not builder_c
    assert builder_s.nAmplitudes == 1 and builder_c.nAmplitudes == 2
    assert builder_s.programSummary["nBlocks"] == 1
    assert builder_c.programSummary["nBlocks"] == 2

    spec = _requested_spec()
    mom_s = _load_momenta(7)
    mom_c = _load_momenta(19)
    p_s = _make_params(plan_s, seed=301, theta_shift=0.08, v0=0.9 - 0.1j)
    p_c = _make_params(plan_c, seed=302, theta_shift=-0.07, v0=0.85 + 0.2j)

    # 独立参考（各自只跑一次）。
    ref_ev_s = builder_s.makeEvaluator(spec)
    ref_ev_c = builder_c.makeEvaluator(spec)
    precision = ref_ev_s.resolvedSpec["precision"]
    assert ref_ev_c.resolvedSpec["precision"] == precision
    I_ref_s = ref_ev_s.intensity(mom_s, p_s)
    I_ref_c = ref_ev_c.intensity(mom_c, p_c)
    del ref_ev_s, ref_ev_c
    gc.collect()

    e_s = builder_s.makeEvaluator(spec)
    e_c = builder_c.makeEvaluator(spec)
    assert e_s is not e_c

    # 交错：不同模型、不同 batch 大小、不同参数。
    I_s1 = e_s.intensity(mom_s, p_s)
    assert e_s.lastPlan["nEvents"] == 7
    assert e_s.lastPlan["nAmplitudes"] == 1
    I_c1 = e_c.intensity(mom_c, p_c)
    assert e_c.lastPlan["nEvents"] == 19
    assert e_c.lastPlan["nAmplitudes"] == 2
    # 另一模型的调用不得改写本实例的 batch/模型计划。
    assert e_s.lastPlan["nEvents"] == 7
    assert e_s.lastPlan["nAmplitudes"] == 1
    assert e_c.lastPlan["nEvents"] == 19
    assert e_c.lastPlan["nAmplitudes"] == 2

    I_s2 = e_s.intensity(mom_s, p_s)
    I_c2 = e_c.intensity(mom_c, p_c)
    assert e_s.lastPlan["nEvents"] == 7 and e_c.lastPlan["nEvents"] == 19

    for got, ref, ctx in (
        (I_s1, I_ref_s, "simple/builders/interleaved#1"),
        (I_s2, I_ref_s, "simple/builders/interleaved#2"),
        (I_c1, I_ref_c, "constraints/builders/interleaved#1"),
        (I_c2, I_ref_c, "constraints/builders/interleaved#2"),
    ):
        _assert_same(got, ref, precision, ctx)


# ---------------------------------------------------------------------------
# 4) 销毁一个 evaluator 不影响另一个；builder 仍可继续创建实例
# ---------------------------------------------------------------------------

def test_destroying_one_evaluator_keeps_other_usable():
    info = _decay_info("simple")
    plan = info.parameterPlan(0)
    builder = ctpwa._internal.RuntimeBuilder(info, plan)
    spec = _requested_spec()

    p_a = _make_params(plan, seed=401, theta_shift=0.05)
    p_b = _make_params(plan, seed=402, theta_shift=0.10, v0=0.8 - 0.2j)
    mom_small = _load_momenta(8)
    mom_large = _load_momenta(20)

    e_keep = builder.makeEvaluator(spec)
    e_drop = builder.makeEvaluator(spec)
    precision = e_keep.resolvedSpec["precision"]
    I_keep_a = e_keep.intensity(mom_small, p_a)
    I_drop_b = e_drop.intensity(mom_large, p_b)
    assert e_keep.lastPlan["nEvents"] == 8
    assert e_drop.lastPlan["nEvents"] == 20

    del e_drop
    gc.collect()

    # survivor 结果不变、lastPlan 不受影响；仍可继续跑别的 batch/params。
    I_keep_a2 = e_keep.intensity(mom_small, p_a)
    _assert_same(I_keep_a2, I_keep_a, precision, "survivor unchanged after sibling destroyed")
    assert e_keep.lastPlan["nEvents"] == 8
    I_keep_b = e_keep.intensity(mom_large, p_b)
    _assert_same(I_keep_b, I_drop_b, precision, "survivor computes former dropped batch")
    assert e_keep.lastPlan["nEvents"] == 20

    # builder 未受影响：销毁后新建 evaluator 与 survivor/参考一致。
    e_new = builder.makeEvaluator(spec)
    I_new = e_new.intensity(mom_small, p_a)
    _assert_same(I_new, I_keep_a, precision, "new evaluator after sibling destroyed")
    ref = builder.makeEvaluator(spec).intensity(mom_small, p_a)
    _assert_same(I_new, ref, precision, "independent reference")


# ---------------------------------------------------------------------------
# 5) owning 生命周期：builder / DecayInfo 销毁后 evaluator/runtime 仍可用
# ---------------------------------------------------------------------------

def test_evaluator_and_runtime_survive_builder_and_decay_info_destruction():
    info_ref = _decay_info("simple")
    plan = info_ref.parameterPlan(0)
    spec = _requested_spec()

    p_a = _make_params(plan, seed=501, theta_shift=0.07)
    p_b = _make_params(plan, seed=502, theta_shift=-0.05, v0=0.85 + 0.2j)
    mom = _load_momenta(6)
    mom2 = _load_momenta(13)

    # 构造返回后，Python 侧 DecayInfo/RuntimeBuilder 引用均已销毁。
    ev = _build_evaluator_only(CONFIGS_DIR / CASE_FILES["simple"], spec)
    rt = _build_runtime_only(CONFIGS_DIR / CASE_FILES["simple"], spec)
    gc.collect()
    precision = ev.resolvedSpec["precision"]

    I_ev = ev.intensity(mom, p_a)
    I_rt = rt.intensity(mom, p_a)
    assert ev.lastPlan["nEvents"] == 6
    assert rt.lastPlan["nEvents"] == 6
    _assert_same(I_rt, I_ev, precision, "standalone runtime vs evaluator")

    # owning 对象仍可提供只读元信息，不依赖已销毁的 Python 对象。
    assert ev.nVector() == rt.nVector() == 1
    assert ev.nTheta() == rt.nTheta() == 2
    assert ev.resolvedSpec["backend"] == ctpwa.backend()
    assert rt.resolvedSpec["backend"] == ctpwa.backend()
    assert ev.spec.backend == _runtime_backend()
    assert rt.spec.backend == _runtime_backend()
    assert ev.programSummary["paramNames"] == plan.paramNames()
    assert rt.lastPlan["nEvents"] == 6

    # 不同 batch/params 仍可求值。
    I_ev2 = ev.intensity(mom2, p_b)
    assert ev.lastPlan["nEvents"] == 13
    I_rt2 = rt.intensity(mom2, p_b)
    assert rt.lastPlan["nEvents"] == 13
    _assert_same(I_rt2, I_ev2, precision, "standalone after second batch")

    # 绝对参考：新建 evaluator 的一次性结果。
    ref = ctpwa._internal.RuntimeBuilder(info_ref, plan).makeEvaluator(spec).intensity(mom, p_a)
    _assert_same(I_ev, ref, precision, "standalone evaluator vs fresh reference")


# ---------------------------------------------------------------------------
# 6) 单实例跨 batch 尺寸：复用内部缓冲/偏移不残留旧 batch
# ---------------------------------------------------------------------------

def test_batch_plan_isolation_across_batch_sizes():
    info = _decay_info("constraints_fix")
    plan = info.parameterPlan(0)
    builder = ctpwa._internal.RuntimeBuilder(info, plan)
    spec = _requested_spec()

    p = _make_params(plan, seed=601, theta_shift=0.06, v0=0.95 - 0.15j)
    mom5 = _load_momenta(5)
    mom12 = _load_momenta(12)
    mom23 = _load_momenta(23)

    # 独立参考：只跑一次 N=23 的 fresh evaluator。
    ref_ev = builder.makeEvaluator(spec)
    precision = ref_ev.resolvedSpec["precision"]
    I_ref23 = ref_ev.intensity(mom23, p)
    del ref_ev
    gc.collect()

    e = builder.makeEvaluator(spec)
    # 大 → 小 → 大 → 中：反复重建 batch 计划，同时复用内部 workspace。
    I23 = e.intensity(mom23, p)
    _assert_same(I23, I_ref23, precision, "N=23")
    assert e.lastPlan["nEvents"] == 23
    assert e.lastPlan["eventsPerGpu"] == [23]
    assert e.lastPlan["ampTableBytes"] == 23 * builder.nPolarizations * builder.nAmplitudes * (
        8 if precision != "double" else 16
    )
    _assert_workspace_layout(e.lastPlan, "isolation N=23")
    assert e.lastPlan["intensityBytes"] == 23 * 8
    lay23 = e.lastPlan["workspaceLayoutsPerGpu"][0]

    I5 = e.intensity(mom5, p)
    assert e.lastPlan["nEvents"] == 5
    assert e.lastPlan["eventsPerGpu"] == [5]
    _assert_workspace_layout(e.lastPlan, "isolation N=5")
    assert e.lastPlan["intensityBytes"] == 5 * 8
    lay5 = e.lastPlan["workspaceLayoutsPerGpu"][0]
    _assert_same(I5, I_ref23[:5], precision, "N=5 应为 N=23 的前缀")

    I23b = e.intensity(mom23, p)
    _assert_same(I23b, I_ref23, precision, "N=23 再次求值")
    assert e.lastPlan["nEvents"] == 23
    _assert_workspace_layout(e.lastPlan, "isolation N=23 再次求值")
    assert e.lastPlan["workspaceLayoutsPerGpu"][0] == lay23

    I12 = e.intensity(mom12, p)
    assert e.lastPlan["nEvents"] == 12
    assert e.lastPlan["eventsPerGpu"] == [12]
    _assert_workspace_layout(e.lastPlan, "isolation N=12")
    assert e.lastPlan["intensityBytes"] == 12 * 8
    lay12 = e.lastPlan["workspaceLayoutsPerGpu"][0]
    _assert_same(I12, I_ref23[:12], precision, "N=12 应为 N=23 的前缀")

    I23c = e.intensity(mom23, p)
    _assert_same(I23c, I_ref23, precision, "N=23 第三次求值")
    assert e.lastPlan["nEvents"] == 23
    assert e.lastPlan["workspaceBytes"] > 0
    _assert_workspace_layout(e.lastPlan, "isolation N=23 第三次求值")
    assert e.lastPlan["workspaceLayoutsPerGpu"][0] == lay23

    # 不同 batch 下布局/预算随计划正确变化：
    #   - double/原生 float：无 upcast 区，workspace 仅 theta+v_ext，与 N 无关；
    #   - hybrid（double .so + float2 A）：upcast 区随 N 增长，total 随 N 增大；
    #   - intensity 输出预算独立于 workspace，始终等于 8*N。
    if e.lastPlan["floatAmps"] and not e.lastPlan["dFFloat"]:
        assert lay5["upcastOff"] < lay5["total"]
        assert lay23["upcastOff"] < lay23["total"]
        assert lay5["total"] < lay12["total"] < lay23["total"]
        assert lay5["thetaOff"] == lay12["thetaOff"] == lay23["thetaOff"] == 0
        assert lay5["vExtOff"] == lay12["vExtOff"] == lay23["vExtOff"]
    else:
        assert lay5 == lay12 == lay23
