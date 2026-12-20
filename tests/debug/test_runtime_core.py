"""L1 debug 层：Runtime 核心语义的轻量 smoke（零事件计划 / 空 batch / batch 复用）。

层：debug（extended，internal）。抓的 bug：未求值前 lastPlan 缺失或 workspace
布局口径错（theta+v_ext+upcast）；空 batch 触发求值/参数校验失效/破坏后续非空
batch；跨 batch 尺寸复用 evaluator 时结果与 fresh evaluator 不一致（缓存失效
路径错）。
环境：CPU 构建即可；不构造 analysis，momenta 直接读 ``tests/data/test_phsp.dat``。

与 functional/test_runtime_semantics.py 的分工：完整 6 例（var_equal ghost
mapping / batch_size 上限 / n_theta=0 workspace）在 L2；这里只保留 3 个秒级入口。
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

import ctpwa
from support.asserts import assert_close
from support.paths import CONFIGS_DIR, DATA_DIR

pytestmark = pytest.mark.internal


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


def _assert_intensity_close(got, ref, ctx: str):
    assert got.shape == ref.shape and got.dtype == torch.float64, (
        f"{ctx}: shape/dtype 异常 got=({tuple(got.shape)}, {got.dtype}) "
        f"ref=({tuple(ref.shape)}, {ref.dtype}); backend={ctpwa.backend()}"
    )
    assert torch.isfinite(got).all(), f"{ctx}: intensity 出现非有限值; backend={ctpwa.backend()}"
    assert (got >= -1e-12).all(), f"{ctx}: intensity 出现负值 min={got.min().item():.3e}"
    assert_close(
        got, ref, rtol=1e-12, atol=1e-12, name=f"{ctx} intensity",
        context={"backend": ctpwa.backend(), "device": str(got.device)},
    )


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

def test_zero_event_plan_smoke():
    """未调用任何求值前 lastPlan 已返回带 spec/resolved 的零事件计划，布局自洽。"""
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
# 2) 空 batch：no-op、返回空、校验仍生效、后续非空 batch 正常
# ---------------------------------------------------------------------------

def test_empty_batch_smoke():
    """空 batch 不触发求值、参数校验仍生效、后续非空 batch 与之前结果一致。"""
    info = _info("constraints_equal.yml")
    plan = info.parameterPlan(0)
    builder = ctpwa._internal.RuntimeBuilder(info, plan)
    ev = builder.makeEvaluator(_spec())
    params = _params(plan, seed=9)

    # 先跑一个非空 batch，确认空 batch 后 lastPlan 反映零事件。
    out5 = ev.intensity(_momenta(5), params)
    assert out5.shape == (5,), f"intensity(5) shape={tuple(out5.shape)}"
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
    _assert_intensity_close(out5_again, out5, "non-empty after empty batch")


# ---------------------------------------------------------------------------
# 3) 最小 batch 复用：同一 evaluator 跨尺寸结果与 fresh evaluator 一致
# ---------------------------------------------------------------------------

def test_batch_reuse_smoke():
    """同一 evaluator 跨 batch 尺寸复用（大→小→中），结果与 fresh evaluator 前缀一致。"""
    info = _info("constraints_equal.yml")
    plan = info.parameterPlan(0)
    builder = ctpwa._internal.RuntimeBuilder(info, plan)
    spec = _spec()
    p = _params(plan, seed=11, theta_shift=0.07)

    mom23 = _momenta(23)
    ref = builder.makeEvaluator(spec).intensity(mom23, p)
    ev = builder.makeEvaluator(spec)

    for n in (23, 5, 12):
        got = ev.intensity(mom23[:n], p)
        assert ev.lastPlan["nEvents"] == n, (
            f"N={n}: lastPlan nEvents={ev.lastPlan['nEvents']}"
        )
        _assert_intensity_close(got, ref[:n], f"reused batch N={n}")
