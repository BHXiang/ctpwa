"""M2 / G2A — Runtime.cu 核心语义补充测试（var_equal ghost、零事件计划、边界）。

与 m2-verify 的验收文件（test_runtime_evaluator / test_runtime_isolation /
test_runtime_boundaries）互补，聚焦 Runtime.cu 自身容易写错的语义：

1. 未调用任何求值前 `lastPlan` 已返回带 spec/resolved 的零事件计划（lead 口径），
   且 workspace 布局（theta|v_ext|upcast）来自计划并自洽；
2. `amplitudeDerivatives` 的 free_global_indices 在 var_equal（constraints_equal）下
   必须 = 自身槽位（升序） + ghost 的 owner 槽（d_dF 局部下标映射）；
3. 空 batch 不触发求值、`amplitudeDerivatives` 仍返回布局、参数校验仍生效；
4. 同一 runtime 跨 batch 尺寸 / 不同 momenta（var_equal 模型）与 fresh evaluator
   逐值一致（验证 BatchExecutionPlan 复用 + invalidateBatchCaches 路径）；
5. `batch_size` 上限对空 batch 不误伤、超限报错后状态可恢复；
6. n_theta=0 时 workspace 仅由 v_ext（+混合精度 upcast）组成，空 batch 仍 >0，
   intensity 输出预算独立于 workspace。

不读 analysis、不构造 analysis；momenta 由测试直接读 tests/data/test_phsp.dat。

运行（CPU 构建）：
    PYTHONPATH=.. CTPWA_QUIET=1 python3 -m pytest tests/test_runtime_core.py -v
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

import ctpwa

TESTS_DIR = Path(__file__).resolve().parent
CONFIGS_DIR = TESTS_DIR / "configs"
DATA_DIR = TESTS_DIR / "data"
FINAL_STATE_ORDER = ["Kp", "Km", "eta"]


def _backend() -> str:
    return "cpu" if ctpwa.backend() == "cpu" else "cuda"


def _spec(**overrides):
    kw = dict(backend=_backend(), device=0, precision="auto", batch_size=0, n_gpus=1)
    kw.update(overrides)
    return ctpwa._internal.RuntimeSpec(**kw)


def _info(name: str) -> ctpwa.decayinfo:
    info = ctpwa.decayinfo(str(CONFIGS_DIR / name))
    assert info.isValid(), f"{name}: {info.errors()}"
    return info


def _momenta(n: int) -> torch.Tensor:
    raw = np.loadtxt(DATA_DIR / "test_phsp.dat", dtype=np.float64)
    assert raw.shape[0] % 3 == 0
    return torch.from_numpy(raw.reshape(-1, 3, 4)[:n].copy())


def _params(plan, *, seed: int = 0, theta_shift: float = 0.0) -> torch.Tensor:
    nv, nt = plan.nVector(), plan.nTheta()
    p = torch.zeros(2 * nv + nt, dtype=torch.float64)
    if nv:
        g = torch.Generator().manual_seed(seed)
        p[0] = 1.0
        if nv > 1:
            p[1:nv] = torch.rand(nv - 1, generator=g) * 0.3
            p[nv + 1:2 * nv] = (torch.rand(nv - 1, generator=g) - 0.5) * 0.3
    for i, slot in enumerate(plan.theta.slots):
        span = float(slot.upper) - float(slot.lower)
        p[2 * nv + i] = float(slot.initValue) + theta_shift * span
    return p


def _assert_close(got, ref, ctx: str):
    assert got.shape == ref.shape and got.dtype == torch.float64
    assert torch.isfinite(got).all() and (got >= -1e-12).all()
    scale = max(1.0, float(ref.abs().max())) if ref.numel() else 1.0
    torch.testing.assert_close(got, ref, rtol=1e-12, atol=1e-12 * scale, msg=ctx)


def _align256(n: int) -> int:
    return (n + 255) & ~255


def _expected_workspace_layout(p: dict) -> dict:
    """独立复算 workspace=theta+v_ext+upcast 三区口径（不引用生产实现）。

    - theta 区：align256(n_theta * 8)；
    - v_ext 区：align256(n_amps * sizeof(ctComplex))；原生 float .so 为 8B，其余 16B；
    - upcast 区：仅 double .so 的 hybrid/auto（floatAmps && !dFFloat）需要；
    - intensity 输出 double[n] 是独立预算，不计入 workspace。
    """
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


# ---------------------------------------------------------------------------
# 1) 未求值前 lastPlan 为零事件计划
# ---------------------------------------------------------------------------

def test_last_plan_before_any_evaluation_is_zero_event_plan():
    info = _info("simple.yml")
    plan = info.parameterPlan(0)
    builder = ctpwa._internal.RuntimeBuilder(info, plan)
    ev = builder.makeEvaluator(_spec())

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
    info = _info("constraints_equal.yml")
    plan = info.parameterPlan(0)
    assert plan.nTheta() == 3, "constraints_equal 预期 3 个合并后的 theta 槽"
    assert len(plan.theta.varEqualGhosts) == 1
    ghost = plan.theta.varEqualGhosts[0]
    assert (ghost.memberBlock, ghost.ownerSlot) == (1, 0)

    builder = ctpwa._internal.RuntimeBuilder(info, plan)
    rt = builder.makeRuntime(_spec())
    mom = _momenta(6)
    params = _params(plan, seed=7, theta_shift=0.05)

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
    info = _info("constraints_equal.yml")
    plan = info.parameterPlan(0)
    builder = ctpwa._internal.RuntimeBuilder(info, plan)
    ev = builder.makeEvaluator(_spec())
    params = _params(plan, seed=9)

    # 先跑一个非空 batch，确认空 batch 后 lastPlan 反映零事件。
    out5 = ev.intensity(_momenta(5), params)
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
    rt = builder.makeRuntime(_spec())
    blocks = rt.amplitudeDerivatives([], params)
    assert len(blocks) == builder.profile.nBlocks
    assert rt.lastPlan["nEvents"] == 0
    assert all(b.blockIndex == i for i, b in enumerate(blocks))

    # 空 batch 后同一 evaluator 继续对非空 batch 正确求值（与前缀一致）。
    out5_again = ev.intensity(_momenta(5), params)
    _assert_close(out5_again, out5, "non-empty after empty batch")


# ---------------------------------------------------------------------------
# 4) 跨 batch 尺寸/动量复用：var_equal 模型与 fresh evaluator 逐值一致
# ---------------------------------------------------------------------------

def test_cross_batch_reuse_matches_fresh_evaluator_var_equal():
    info = _info("constraints_equal.yml")
    plan = info.parameterPlan(0)
    builder = ctpwa._internal.RuntimeBuilder(info, plan)
    spec = _spec()
    p = _params(plan, seed=11, theta_shift=0.07)

    mom23 = _momenta(23)
    ref = builder.makeEvaluator(spec).intensity(mom23, p)
    ev = builder.makeEvaluator(spec)

    # 大 → 小 → 大 → 中 → 小：每次都要重建/失效批次缓存，结果与 fresh 参考一致。
    for n, ms in ((23, mom23), (5, mom23[:5]), (23, mom23), (12, mom23[:12]), (3, mom23[:3])):
        got = ev.intensity(ms, p)
        assert ev.lastPlan["nEvents"] == n
        _assert_close(got, ref[:n], f"var_equal reused N={n}")

    # 不同动量 + 不同参数：与 fresh evaluator 单次结果一致。
    p2 = _params(plan, seed=12, theta_shift=-0.08)
    mom9 = _momenta(9)
    fresh = builder.makeEvaluator(spec).intensity(mom9, p2)
    reused = ev.intensity(mom9, p2)
    _assert_close(reused, fresh, "var_equal new momenta/params after reuse")


# ---------------------------------------------------------------------------
# 5) batch_size 上限：空 batch 不误伤；超限报错后状态恢复
# ---------------------------------------------------------------------------

def test_batch_size_cap_with_empty_batch_and_recovery():
    info = _info("simple.yml")
    plan = info.parameterPlan(0)
    builder = ctpwa._internal.RuntimeBuilder(info, plan)
    ev = builder.makeEvaluator(_spec(batch_size=4))
    params = _params(plan, seed=13, theta_shift=0.03)

    # N=0 不超过上限，允许。
    out0 = ev.intensity([], params)
    assert out0.shape == (0,)

    # N=4 允许；N=5 显式报错。
    out4 = ev.intensity(_momenta(4), params)
    assert out4.shape == (4,)
    assert ev.lastPlan["nEvents"] == 4
    with pytest.raises(RuntimeError):
        ev.intensity(_momenta(5), params)
    # 超限失败后 lastPlan/缓冲区仍可用于合法 batch。
    out4_again = ev.intensity(_momenta(4), params)
    _assert_close(out4_again, out4, "recover after batch_size violation")
    assert ev.lastPlan["nEvents"] == 4


# ---------------------------------------------------------------------------
# 6) n_theta=0：workspace 仅 v_ext 区（+混合精度 upcast）；空 batch 仍 >0
# ---------------------------------------------------------------------------

def test_zero_theta_workspace_is_vector_region_only():
    info = _info("free_phsp.yml")
    plan = info.parameterPlan(0)
    assert plan.nTheta() == 0, "free_phsp 预期无自由 theta（n_theta=0）"
    builder = ctpwa._internal.RuntimeBuilder(info, plan)
    assert builder.nTheta == 0 and builder.nAmplitudes == 2
    ev = builder.makeEvaluator(_spec())
    params = _params(plan, seed=31)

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
    out5 = ev.intensity(_momenta(5), params)
    assert out5.shape == (5,) and torch.isfinite(out5).all() and (out5 >= -1e-12).all()
    p5 = ev.lastPlan
    assert p5["nEvents"] == 5 and p5["nTheta"] == 0
    _assert_workspace_layout(p5, "zero-theta N=5")
    assert p5["intensityBytes"] == 5 * 8
