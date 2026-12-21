"""L2 功能：任意 θ 的 forward-only（value 路径）强度与全量 AD 路径独立对照。

抓什么 bug：
  * forward-only 值路径与全量 `reComputeAmps`（AD）数值不一致（尤其 GS/Custom
    等 value kernel 此前不完整的模型）；
  * θ != initValue 时没有真正按新参数重算 A；
  * 无自由参数（nTheta==0）时误触发重算或改变结果；
  * ToyMC 默认 forward-only 后与独立全量参考不一致。

独立参考：同一输入的 `AmpEvaluator.intensity`（全量 AD 路径，仍会分配/写 dF），
与 `AmpEvaluator.intensityForwardOnly`（value 路径，不分配/不写 dF）对比。
CPU 上的分配台账另证明 forward-only 不分配 dF（full 峰值明显更高）。
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

import ctpwa
from support.ledger import alloc_ledger, ledger_disable, ledger_reset
from support.paths import DATA_DIR, config_path
from support.runtime import (
    _assert_close_with,
    _build_evaluator_only,
    _decay_info,
    _make_params,
    _requested_spec,
)

# 3-body configs use tests/data/test_phsp.dat; hess_mult is 4-body.
_CASES = {
    "simple": ("simple.yml", 3, "test_phsp.dat"),
    "eff2": ("eff2.yml", 3, "test_phsp.dat"),
    "with_trans": ("with_trans.yml", 3, "test_phsp.dat"),
    "custom": ("custom.yml", 3, "test_phsp.dat"),
    "custom_q0": ("custom_q0.yml", 3, "test_phsp.dat"),
    "custom_p17": ("custom_p17.yml", 3, "test_phsp.dat"),
    "gs": ("gs.yml", 3, "test_phsp.dat"),
    "flatte": ("flatte.yml", 3, "test_phsp.dat"),
    "hess_mult": ("hess_mult.yml", 4, "test_4body_phsp.dat"),
    "ident4": ("ident4.yml", 3, "ident4_phsp.dat"),
}


def _precision_modes():
    return ["auto", "double"] if ctpwa.build_info()["precision"] == "double" else ["auto", "float"]


def _momenta(case: str, n: int = 64) -> torch.Tensor:
    _cfg, nfinal, fname = _CASES[case]
    raw = np.loadtxt(DATA_DIR / fname, dtype=np.float64)
    ev = torch.from_numpy(raw.copy()).reshape(-1, nfinal, 4)[:n]
    assert ev.shape == (n, nfinal, 4)
    return ev


def _evaluator(case: str, precision: str):
    return _build_evaluator_only(
        config_path(_CASES[case][0]), _requested_spec(precision=precision)
    )


def _params(case: str) -> torch.Tensor:
    info = _decay_info(_CASES[case][0])
    return _make_params(info.parameterPlan(0), seed=23, theta_shift=0.25)


def _tol(precision: str) -> tuple[float, float]:
    # 两路径内部都是 double 数学；差异来自 AD 闭式 vs value 标量/字节码顺序。
    # double .so 下即使 hybrid A 存 float2，两条路径读同一 A 存储，容差取 1e-9。
    if ctpwa.build_info()["precision"] == "double":
        return 1e-9, 1e-10
    return 1e-4, 1e-5


@pytest.mark.internal
@pytest.mark.parametrize("precision", _precision_modes())
@pytest.mark.parametrize("case", list(_CASES))
def test_forward_only_matches_full_any_theta(case, precision):
    """任意 θ（theta_shift≠0）forward-only 与全量 AD 路径数值一致。"""
    ev = _evaluator(case, precision)
    mom = _momenta(case)
    params = _params(case)
    # 先 forward-only（fresh evaluator，未经 full 预热），再 full 参考；避免
    # “full 先写设备参数，forward-only 即使漏上传也能通过”的假绿。
    fwd = ev.intensityForwardOnly(mom, params)
    full = ev.intensity(mom, params)
    assert torch.isfinite(full).all() and torch.isfinite(fwd).all()
    assert (full >= -1e-12).all() and (fwd >= -1e-12).all()
    rtol, atol = _tol(precision)
    scale = max(1.0, float(full.abs().max()))
    _assert_close_with(fwd, full, rtol, atol * scale, f"forward-only[{case}/{precision}]",
                       precision=precision)


@pytest.mark.internal
def test_forward_only_theta_zero_is_identity():
    """nTheta==0 的模型不触发参数重算，两路径应与同一 value 路径逐位一致。"""
    ev = _evaluator("hess_mult", "auto")
    mom = _momenta("hess_mult")
    params = _params("hess_mult")
    fwd = ev.intensityForwardOnly(mom, params)
    full = ev.intensity(mom, params)
    assert torch.equal(fwd, full)


@pytest.mark.internal
def test_toymc_default_matches_full_reference():
    """独立 ToyMC 默认 forward-only 后，其强度与独立全量参考一致。"""
    cfg = str(config_path("eff2.yml"))
    info = ctpwa.decayinfo(cfg)
    params = _make_params(info.parameterPlan(0), seed=5, theta_shift=0.15)
    tmc = ctpwa.toymc(cfg)
    ev = _build_evaluator_only(cfg, _requested_spec(precision="auto"))
    mom = _momenta("eff2")
    got = tmc.intensity(mom, params)
    ref = ev.intensity(mom, params)
    assert torch.isfinite(got).all()
    rtol, atol = _tol("auto")
    scale = max(1.0, float(ref.abs().max()))
    _assert_close_with(got, ref, rtol, atol * scale, "ToyMC forward-only intensity",
                       precision="auto")


@pytest.mark.cpu_only
@pytest.mark.internal
def test_forward_only_does_not_allocate_df_on_cpu():
    """CPU 分配台账：forward-only 的峰值应低于会建 dF/prop6 等的全量路径。"""
    cfg = config_path("simple.yml")
    info = ctpwa.decayinfo(str(cfg))
    params = _make_params(info.parameterPlan(0), seed=23, theta_shift=0.2)
    mom = _momenta("simple")

    ev_full = _build_evaluator_only(cfg, _requested_spec(precision="auto"))
    ev_fwd = _build_evaluator_only(cfg, _requested_spec(precision="auto"))

    ledger_reset()
    try:
        ev_full.intensity(mom, params)
        full_snap = alloc_ledger()
    finally:
        ledger_disable()

    ledger_reset()
    try:
        ev_fwd.intensityForwardOnly(mom, params)
        fwd_snap = alloc_ledger()
    finally:
        ledger_disable()

    assert sum(ev_full.batchDfPeakBytesPerGpu()) > 0, "全量路径应分配 dF 表"
    assert sum(ev_fwd.batchDfPeakBytesPerGpu()) == 0, "forward-only 不应分配 dF 表"
    assert fwd_snap["total_allocs"] < full_snap["total_allocs"], (
        "forward-only 应减少分配次数（dF/prop6/kin/static 等）: "
        f"full={full_snap['total_allocs']} fwd={fwd_snap['total_allocs']}"
    )
    assert fwd_snap["live_bytes"] < full_snap["live_bytes"], (
        f"forward-only 存活字节应更低: full={full_snap['live_bytes']} "
        f"fwd={fwd_snap['live_bytes']}"
    )


@pytest.mark.internal
@pytest.mark.cuda_required
@pytest.mark.parametrize("case", ["simple", "eff2", "gs", "custom_q0"])
def test_device_intensity_view_matches_full_cpu(case):
    """device 强度视图（不 D2H）与全量 CPU 强度一致。"""
    ev = _evaluator(case, "auto")
    mom = _momenta(case)
    params = _params(case)
    got = ev.intensityForwardOnlyDevice(mom, params)
    assert got.is_cuda and got.dtype == torch.float64
    assert got.shape == (mom.size(0),)
    # 必须在 full 求值覆写同一 intensity buffer 之前取走副本；否则本测试可能
    # 把 full 的结果与它自己比较（view 生命周期到下一次求值）。
    got_cpu = got.cpu().clone()
    ref = ev.intensity(mom, params)
    rtol, atol = _tol("auto")
    scale = max(1.0, float(ref.abs().max()))
    _assert_close_with(got_cpu, ref, rtol, atol * scale,
                       f"device intensity[{case}]", precision="auto")


@pytest.mark.internal
@pytest.mark.cuda_required
@pytest.mark.parametrize("case", ["simple", "eff2", "with_trans", "custom_q0",
                                  "gs", "hess_mult", "ident4"])
def test_device_momenta_path_matches_host(case):
    """device 末态动量输入（含 σ 置换/中间态展开）与 host 输入全量参考一致。"""
    _cfg, nfinal, fname = _CASES[case]
    raw = np.loadtxt(DATA_DIR / fname, dtype=np.float64)
    mom_host = torch.from_numpy(raw.copy()).reshape(-1, nfinal, 4)[:64]
    ev = _evaluator(case, "auto")
    params = _params(case)
    mom_dev = mom_host.cuda()
    got = ev.intensityForwardOnlyDeviceFromDevice(mom_dev, params)
    assert got.is_cuda and got.shape == (mom_host.size(0),)
    got_cpu = got.cpu().clone()
    ref = ev.intensity(mom_host, params)
    rtol, atol = _tol("auto")
    scale = max(1.0, float(ref.abs().max()))
    _assert_close_with(got_cpu, ref, rtol, atol * scale,
                       f"device momenta[{case}]", precision="auto")


@pytest.mark.internal
@pytest.mark.parametrize("case", ["simple", "eff2", "gs", "custom_q0"])
def test_forward_only_theta_sequence_without_full(case):
    """同一 evaluator 连续 θ1→θ2 forward-only（中间不调用 full）必须都按新 θ 计算。"""
    ev = _evaluator(case, "auto")
    ev_ref = _evaluator(case, "auto")
    mom = _momenta(case)
    info = _decay_info(_CASES[case][0])
    plan = info.parameterPlan(0)
    p1 = _make_params(plan, seed=31, theta_shift=0.05)
    p2 = _make_params(plan, seed=37, theta_shift=0.35)
    f1 = ev.intensityForwardOnly(mom, p1)
    f2 = ev.intensityForwardOnly(mom, p2)
    r1 = ev_ref.intensity(mom, p1)
    r2 = ev_ref.intensity(mom, p2)
    rtol, atol = _tol("auto")
    scale = max(1.0, float(r1.abs().max()), float(r2.abs().max()))
    _assert_close_with(f1, r1, rtol, atol * scale,
                       f"theta1 forward-only[{case}]", precision="auto")
    _assert_close_with(f2, r2, rtol, atol * scale,
                       f"theta2 forward-only[{case}]", precision="auto")


@pytest.mark.internal
@pytest.mark.cuda_required
def test_device_view_keeps_evaluator_alive():
    """device 视图 Tensor 必须持住 evaluator；临时 evaluator 析构后仍可读取。"""
    import gc

    mom = _momenta("simple")
    params = _params("simple")
    ref = _evaluator("simple", "auto").intensity(mom, params)

    def _make_view():
        ev = _evaluator("simple", "auto")
        return ev.intensityForwardOnlyDevice(mom, params)

    view = _make_view()
    gc.collect()
    got = view.cpu().clone()
    rtol, atol = _tol("auto")
    scale = max(1.0, float(ref.abs().max()))
    _assert_close_with(got, ref, rtol, atol * scale,
                       "device view lifetime", precision="auto")


@pytest.mark.internal
@pytest.mark.cuda_required
def test_device_momenta_empty_batch():
    """空 device batch 不启动求值、返回空强度视图。"""
    ev = _evaluator("simple", "auto")
    params = _params("simple")
    empty = torch.empty((0, 3, 4), dtype=torch.float64, device="cuda")
    got = ev.intensityForwardOnlyDeviceFromDevice(empty, params)
    assert got.numel() == 0
