"""L2 运行时语义与实例隔离（无 analysis/数据文件；CPU/CUDA 后端自适应）。

来源：``tests/test_runtime_core.py``（6 例）+ ``tests/test_runtime_isolation.py``
（6 例）合并去重。聚焦 Runtime 自身容易写错的语义与隔离契约：

1. 未调用任何求值前 ``lastPlan`` 已返回带 spec/resolved 的零事件计划，且
   workspace 布局（theta|v_ext|upcast）来自计划并自洽；
2. ``amplitudeDerivatives`` 的 ``freeGlobalIndices`` 在 var_equal 下必须 =
   自身槽位（升序）+ ghost 的 owner 槽；
3. 空 batch 不触发求值、返回空 CPU float64 ``[0]``、参数校验与 derivative
   布局仍生效；
4. 同一 runtime 跨 batch 尺寸/不同 momenta（var_equal 模型）与 fresh evaluator
   逐值一致；
5. ``batch_size`` 上限对空 batch 不误伤、超限报错后状态可恢复；
6. ``n_theta=0`` 时 workspace 仅由 v_ext（+混合精度 upcast）组成，空 batch
   仍 >0，intensity 输出预算独立于 workspace；
7. 同一 RuntimeBuilder 的多个 AmpEvaluator / AmplitudeRuntime 交替使用互不污染；
8. 两个独立 builder / 不同静态模型无跨模型全局缓存；
9. 销毁一个 evaluator/runtime 不影响其余；owning 生命周期（builder 与 Python
   DecayInfo 销毁后 evaluator/runtime 仍可用）；
10. 单实例跨 batch 尺寸复用内部缓冲不残留旧 batch offset。

共享 helper（momenta/params/RuntimeSpec/workspace 布局/强度断言/plan keys）在
``tests/support/runtime.py``，本文件与 ``test_runtime_evaluator.py`` /
``test_runtime_api.py`` 均从 support 导入，不跨测试模块 import。

marker：层 ``functional`` 由目录自动附加；本文件全部用例通过
``ctpwa._internal``（RuntimeSpec/RuntimeBuilder/AmplitudeRuntime/AmpEvaluator）
测试内部不稳定运行时 API，故整文件标 ``internal``；不使用私有诊断
``_fit_plan``/``_memory_ledger``。
"""

from __future__ import annotations

import gc

import pytest
import torch

import ctpwa
from support.paths import config_path
from support.runtime import (
    CASE_FILES,
    FINAL_STATE_ORDER,
    PARITY_CASES,
    _align256,
    _assert_close_with,
    _assert_intensity_tensor,
    _assert_same,
    _assert_workspace_layout,
    _build_evaluator_only,
    _build_runtime_only,
    _decay_info,
    _expected_workspace_layout,
    _load_momenta,
    _make_params,
    _requested_spec,
    _runtime_backend,
    _tolerance,
)

pytestmark = pytest.mark.internal

# ===========================================================================
# 第一部分：Runtime 核心语义（来自 tests/test_runtime_core.py）
# ===========================================================================

# ---------------------------------------------------------------------------
# 1) 未求值前 lastPlan 为零事件计划
# ---------------------------------------------------------------------------

def test_last_plan_before_any_evaluation_is_zero_event_plan():
    info = _decay_info("simple")
    plan = info.parameterPlan(0)
    builder = ctpwa._internal.RuntimeBuilder(info, plan)
    ev = builder.makeEvaluator(_requested_spec())

    lp = ev.lastPlan
    assert lp["nEvents"] == 0
    assert lp["nGpus"] == 1
    assert lp["nAmplitudes"] == builder.nAmplitudes
    assert lp["nPolar"] == builder.nPolarizations
    assert lp["nTheta"] == plan.nTheta()
    assert lp["eventsPerGpu"] == [0]
    assert lp["eventsOffsets"] == [[0, 0]]
    assert lp["ampOffsets"] == [[0, 0]]
    assert lp["ampBytesPerGpu"] == [0]
    assert lp["ampTableBytes"] == 0
    assert lp["intensityBytes"] == 0
    assert lp["intensityBytesPerGpu"] == [0]
    assert lp["workspaceBytes"] > 0
    _assert_workspace_layout(lp, "zero-event plan")
    # 空 batch 无 upcast 区：workspace 仅 theta+v_ext（不含旧 intensity/offsets 尾部区）。
    lay0 = lp["workspaceLayoutsPerGpu"][0]
    assert lay0["upcastOff"] == lay0["total"] == lp["workspaceBytes"]
    assert lp["resolved"] == ev.resolvedSpec
    assert lp["spec"].backend == ev.spec.backend
    assert lp["spec"].precision == ev.spec.precision

    # 同一个 runtime 的 lastPlan 是只读快照：调用方改返回的 dict 不影响内部。
    lp["nEvents"] = -1
    assert ev.lastPlan["nEvents"] == 0


# ---------------------------------------------------------------------------
# 2) var_equal：derivative 布局包含 ghost owner 槽（d_dF 局部下标映射）
# ---------------------------------------------------------------------------

def test_amplitude_derivatives_var_equal_ghost_mapping():
    info = _decay_info("constraints_equal")
    plan = info.parameterPlan(0)
    assert plan.nTheta() == 3, "constraints_equal 预期 3 个合并后的 theta 槽"
    assert len(plan.theta.varEqualGhosts) == 1
    ghost = plan.theta.varEqualGhosts[0]
    assert (ghost.memberBlock, ghost.ownerSlot) == (1, 0)

    builder = ctpwa._internal.RuntimeBuilder(info, plan)
    rt = builder.makeRuntime(_requested_spec())
    mom = _load_momenta(6)
    params = _make_params(plan, seed=7, theta_shift=0.05)

    blocks = rt.amplitudeDerivatives(mom, params)
    assert len(blocks) == builder.profile.nBlocks == 2
    own_by_block = {}
    for gi, slot in enumerate(plan.theta.slots):
        own_by_block.setdefault(int(slot.blockIndex), []).append(gi)

    for b in blocks:
        free = list(b.freeGlobalIndices)
        assert b.nFree == len(free)
        assert len(free) == len(set(free))
        assert free[:len(own_by_block.get(b.blockIndex, []))] == own_by_block.get(
            b.blockIndex, []
        )

    # block 0：r1_mass / r1_width；block 1：r2_width（自身）+ r1_mass（ghost owner）。
    assert list(blocks[0].freeGlobalIndices) == [0, 1]
    assert list(blocks[1].freeGlobalIndices) == [2, 0]
    assert blocks[1].nFree == 2
    covered = {i for b in blocks for i in b.freeGlobalIndices}
    assert covered == {0, 1, 2}


# ---------------------------------------------------------------------------
# 3) 空 batch：no-op、返回空、校验仍生效、derivative 仍返回布局
# ---------------------------------------------------------------------------

def test_empty_batch_semantics_and_validation():
    info = _decay_info("constraints_equal")
    plan = info.parameterPlan(0)
    builder = ctpwa._internal.RuntimeBuilder(info, plan)
    ev = builder.makeEvaluator(_requested_spec())
    params = _make_params(plan, seed=9)

    # 先跑一个非空 batch，确认空 batch 后 lastPlan 反映零事件。
    out5 = ev.intensity(_load_momenta(5), params)
    assert out5.shape == (5,)
    assert ev.lastPlan["nEvents"] == 5

    z = torch.zeros((0, len(builder.finalStateOrder), 4), dtype=torch.float64)
    out_empty = ev.intensity(z, params)
    assert out_empty.shape == (0,) and out_empty.dtype == torch.float64
    assert ev.lastPlan["nEvents"] == 0
    assert ev.lastPlan["eventsPerGpu"] == [0]
    assert ev.lastPlan["workspaceBytes"] > 0
    _assert_workspace_layout(ev.lastPlan, "empty batch")

    # 空嵌套 list（绑定得到 n_final=0）同样接受。
    out_empty_list = ev.intensity([], params)
    assert out_empty_list.shape == (0,)

    # 参数长度校验对空 batch 仍生效。
    with pytest.raises((RuntimeError, ValueError)):
        ev.intensity([], params[:-1])

    # 空 batch 后 amplitudeDerivatives 仍返回完整布局（不依赖 A 表）。
    rt = builder.makeRuntime(_requested_spec())
    blocks = rt.amplitudeDerivatives([], params)
    assert len(blocks) == builder.profile.nBlocks
    assert rt.lastPlan["nEvents"] == 0
    assert all(b.blockIndex == i for i, b in enumerate(blocks))

    # 空 batch 后同一 evaluator 继续对非空 batch 正确求值（与前缀一致）。
    out5_again = ev.intensity(_load_momenta(5), params)
    _assert_same(out5_again, out5, ev.resolvedSpec["precision"],
                 "non-empty after empty batch")


# ---------------------------------------------------------------------------
# 4) 跨 batch 尺寸/动量复用：var_equal 模型与 fresh evaluator 逐值一致
# ---------------------------------------------------------------------------

def test_cross_batch_reuse_matches_fresh_evaluator_var_equal():
    info = _decay_info("constraints_equal")
    plan = info.parameterPlan(0)
    builder = ctpwa._internal.RuntimeBuilder(info, plan)
    spec = _requested_spec()
    p = _make_params(plan, seed=11, theta_shift=0.07)

    mom23 = _load_momenta(23)
    ref_ev = builder.makeEvaluator(spec)
    precision = ref_ev.resolvedSpec["precision"]
    ref = ref_ev.intensity(mom23, p)
    ev = builder.makeEvaluator(spec)

    # 大 → 小 → 大 → 中 → 小：每次都要重建/失效批次缓存，结果与 fresh 参考一致。
    for n, ms in ((23, mom23), (5, mom23[:5]), (23, mom23), (12, mom23[:12]), (3, mom23[:3])):
        got = ev.intensity(ms, p)
        assert ev.lastPlan["nEvents"] == n
        _assert_same(got, ref[:n], precision, f"var_equal reused N={n}")

    # 不同动量 + 不同参数：与 fresh evaluator 单次结果一致。
    p2 = _make_params(plan, seed=12, theta_shift=-0.08)
    mom9 = _load_momenta(9)
    fresh = builder.makeEvaluator(spec).intensity(mom9, p2)
    reused = ev.intensity(mom9, p2)
    _assert_same(reused, fresh, precision, "var_equal new momenta/params after reuse")


# ---------------------------------------------------------------------------
# 5) batch_size 上限：空 batch 不误伤；超限报错后状态恢复
# ---------------------------------------------------------------------------

def test_batch_size_cap_with_empty_batch_and_recovery():
    info = _decay_info("simple")
    plan = info.parameterPlan(0)
    builder = ctpwa._internal.RuntimeBuilder(info, plan)
    ev = builder.makeEvaluator(_requested_spec(batch_size=4))
    params = _make_params(plan, seed=13, theta_shift=0.03)

    # N=0 不超过上限，允许。
    out0 = ev.intensity([], params)
    assert out0.shape == (0,)

    # N=4 允许；N=5 显式报错。
    out4 = ev.intensity(_load_momenta(4), params)
    assert out4.shape == (4,)
    assert ev.lastPlan["nEvents"] == 4
    with pytest.raises(RuntimeError):
        ev.intensity(_load_momenta(5), params)
    # 超限失败后 lastPlan/缓冲区仍可用于合法 batch。
    out4_again = ev.intensity(_load_momenta(4), params)
    _assert_same(out4_again, out4, ev.resolvedSpec["precision"],
                 "recover after batch_size violation")
    assert ev.lastPlan["nEvents"] == 4


# ---------------------------------------------------------------------------
# 6) n_theta=0：workspace 仅 v_ext 区（+混合精度 upcast）；空 batch 仍 >0
# ---------------------------------------------------------------------------

def test_zero_theta_workspace_is_vector_region_only():
    info = _decay_info("free_phsp")
    plan = info.parameterPlan(0)
    assert plan.nTheta() == 0, "free_phsp 预期无自由 theta（n_theta=0）"
    builder = ctpwa._internal.RuntimeBuilder(info, plan)
    assert builder.nTheta == 0 and builder.nAmplitudes == 2
    ev = builder.makeEvaluator(_requested_spec())
    params = _make_params(plan, seed=31)

    # 零事件计划：theta 区长度 0 → thetaOff == vExtOff == 0；v_ext 区仍 >0。
    lp = ev.lastPlan
    assert lp["nEvents"] == 0 and lp["nTheta"] == 0
    _assert_workspace_layout(lp, "zero-theta zero-event plan")
    lay0 = lp["workspaceLayoutsPerGpu"][0]
    assert lay0["thetaOff"] == lay0["vExtOff"] == 0
    assert lay0["upcastOff"] == lay0["total"] > 0
    assert lp["workspaceBytes"] == lay0["total"]

    # 空 batch：不触发 kernel；workspace 仍由 v_ext 区 >0；intensity 预算为 0。
    out0 = ev.intensity([], params)
    assert out0.shape == (0,)
    assert ev.lastPlan["nEvents"] == 0
    assert ev.lastPlan["workspaceBytes"] > 0
    assert ev.lastPlan["intensityBytes"] == 0
    _assert_workspace_layout(ev.lastPlan, "zero-theta empty batch")

    # 非空 batch：intensity 有限；布局/预算按计划刷新，intensity 仍是独立输出预算。
    out5 = ev.intensity(_load_momenta(5), params)
    assert out5.shape == (5,) and torch.isfinite(out5).all() and (out5 >= -1e-12).all()
    p5 = ev.lastPlan
    assert p5["nEvents"] == 5 and p5["nTheta"] == 0
    _assert_workspace_layout(p5, "zero-theta N=5")
    assert p5["intensityBytes"] == 5 * 8


# ===========================================================================
# 第二部分：运行时实例隔离（来自 tests/test_runtime_isolation.py）
# ===========================================================================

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
    cfg = config_path(CASE_FILES["simple"])
    ev = _build_evaluator_only(cfg, spec)
    rt = _build_runtime_only(cfg, spec)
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
