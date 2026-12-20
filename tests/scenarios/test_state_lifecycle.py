"""L3 场景：analysis 状态生命周期（θ / 驻留 A / Gram / 多实例 / 输出后状态）。

抓什么 bug：
  * 输入校验（错 dtype/size/rank/device、坏 Hessian）在修改 θ/A/Gram 之前失败，
    失败后状态仍与失败前一致、可恢复；
  * 两个 analysis 实例通过任意 API（NLL/Hessian/FF/writeResult/getIntensity）交错
    调用时不得共享 θ/A/Gram 状态；
  * ``getNLL`` / ``getHessian`` / ``reCalcAmp`` / ``writeResult`` /
    ``writeInterfResult`` / ``getEfficiency`` 交错后不混 θ、不读旧 Gram（G1/G2/G3）；
  * ``getHessian`` 同步 recorded θ（B4 回归，原 strict xfail 已删除）；
  * ``getIntensity`` / ``generateMC`` 不触碰 fit 状态（recorded θ/A/Gram），
    intensity 与 ``writeResult`` 的 ``saved_weight.totalweight`` 同口径；
  * 动态交错 NLL/梯度/Hessian 不混 θ（``test_fit_state_purity`` 的动态用例）。

参考点：``eff2``（2 分波 + 4 个 θ；``phsp_truth`` == ``phsp``，CPU 上 FF 可用），
耦合 seed=2、theta1=名义值、theta2=0.95×名义值——两个 θ 点的耦合 Hessian 均正定，
FF 误差列非零且对 Gram 敏感（旧 Gram 会让误差列偏 7–28%），公开 API 可观测。
``simple`` 用于 getIntensity/generateMC 与纯度动态回归。

所需环境：后端通用（``dev``）；outputs 写 ``tmp_path``；读 saved_weight 的用例需
uproot（缺失 skip）。本文件状态/写/多实例实例一律由 ``fresh_analysis`` 创建并在
teardown 释放；只读参考状态用模块级 ``eff2_refs``（``make_analysis(reuse=False)``
私有实例）。相关行为拆在 ``tests/scenarios/test_write_state.py``、故障注入在
``tests/functional/test_write_robustness.py``、静态纯度高在
``tests/contracts/test_fit_purity.py``。
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pytest
import torch

import ctpwa
from support.configs import read_config
from support.params import coupling_from_params, make_params
from support.paths import DATA_DIR

# 注：本文件是状态生命周期的核心 L3 过程验证（并非重统计/40GB 项），不整文件标
# slow，确保默认 `scenarios` profile（-m "not slow"）覆盖状态生命周期与写出状态。

CONFIG = "eff2"
SIMPLE_CONFIG = "simple"
SEED = 2
THETA_SCALE_1 = 1.0
THETA_SCALE_2 = 0.95

NLL_RTOL = 1e-12
HESS_RTOL = 1e-10
TENSOR_RTOL = 1e-10
TENSOR_ATOL = 1e-12
FF_CENTER_RTOL = 1e-10
FF_CENTER_ATOL = 1e-12
# Fit-fraction/FD-derived error columns: ~1e-10 repeatability on CPU; CUDA
# reduction order is less repeatable, so allow 1e-6 (stale-Gram signal is
# 7-28 % relative).
_IS_CPU = ctpwa.backend() == "cpu"
FF_ERR_RTOL = 1e-8 if _IS_CPU else 1e-6
FF_ERR_ATOL = 1e-11
# getEfficiency errors (MC-statistics dominated for eff2) also vary ~1e-10 rel.
EFF_ERR_RTOL = 1e-8 if _IS_CPU else 1e-6
EFF_ERR_ATOL = 1e-11
# A positive-definite joint Hessian used to exercise the explicit-Hessian fast
# path (getFitFractions(..., hessian_in) must not depend on the Gram).
PD_HESSIAN_SCALE = 100.0

_PHSP_FILE = "test_phsp.dat"
_ORDER_RE = re.compile(r"^\s*order:\s*\[([^\]]+)\]", flags=re.M)
_PHSP_RE = re.compile(r'^\s*phsp:\s*\[\s*[^,\]]+\s*,\s*"([^"]+)"\s*\]', flags=re.M)

# Expected generateMC stats keys (compatibility wrapper contract, see ToyMC.h).
_MC_STATS_KEYS = (
    "mode",
    "n_requested",
    "n_events",
    "n_flat",
    "n_genbod_trials",
    "n_accepted",
    "acceptance",
    "flat_acceptance",
    "max_weight",
    "truncated",
    "seed",
)


# ---------------------------------------------------------------------------
# Config / data helpers（尺寸由配置/数据动态推导，不硬编码 2 分波 / 3 粒子）
# ---------------------------------------------------------------------------
def _data_order(config_key: str) -> list[str]:
    m = _ORDER_RE.search(read_config(config_key))
    assert m, f"{config_key} 配置缺少 Data.order"
    return [x.strip().strip("'\"") for x in m.group(1).split(",") if x.strip()]


def _config_phsp_events(config_key: str) -> int:
    """config 指向的 phsp 文件事件数（行数 / 末态粒子数）。"""
    n_final = len(_data_order(config_key))
    m = _PHSP_RE.search(read_config(config_key))
    assert m, f"{config_key} 配置缺少 Data.phsp 文件"
    path = Path(m.group(1))
    if not path.is_absolute():
        path = (DATA_DIR.parent / path).resolve()
    lines = [ln for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert lines, f"phsp 文件为空: {path}"
    assert len(lines) % n_final == 0, (
        f"{path}: 行数 {len(lines)} 不能被末态粒子数 {n_final} 整除"
    )
    return len(lines) // n_final


def _read_phsp_events(n_final: int, n: int) -> torch.Tensor:
    """First ``n`` events of tests/data/test_phsp.dat as CPU float64 [n, n_final, 4].

    test_phsp.dat stores one particle per line (``n_final`` lines per event, 4
    columns E px py pz) in Data.order.
    """
    raw = np.loadtxt(DATA_DIR / _PHSP_FILE, max_rows=n_final * n, ndmin=2)
    return torch.from_numpy(raw.reshape(-1, n_final, 4)).double()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _params(ana, device, seed: int = SEED, theta_scale: float = 1.0):
    """Deterministic unified parameters [Re p, Im p, theta] generated on CPU."""
    nv, nt = ana.getNVector(), ana.getNFreeTheta()
    p = torch.zeros(2 * nv + nt, dtype=torch.float64)
    p[0] = 1.0
    g = torch.Generator().manual_seed(seed)
    if nv > 1:
        p[1:nv] = torch.rand(nv - 1, generator=g) * 0.4
        p[nv + 1 : 2 * nv] = (torch.rand(nv - 1, generator=g) - 0.5) * 0.4
    if nt:
        p[2 * nv :] = ana.getFreeResParams()[0].detach().cpu().double() * theta_scale
    return p.to(device)


def _coupling(ana, p, device):
    return coupling_from_params(ana, p, device)


def _assert_tensor_close(got, want, label: str, *, rtol=TENSOR_RTOL, atol=TENSOR_ATOL):
    got = got.detach().cpu()
    want = want.detach().cpu()
    if got.is_complex() or want.is_complex():
        got = got.to(torch.complex128)
        want = want.to(torch.complex128)
    else:
        got = got.double()
        want = want.double()
    assert got.shape == want.shape, f"{label}: shape {tuple(got.shape)} != {tuple(want.shape)}"
    if not torch.allclose(got, want, rtol=rtol, atol=atol):
        diff = float((got - want).abs().max())
        scale = float(want.abs().max())
        raise AssertionError(f"{label}: max|Δ|={diff:.3e} (scale {scale:.3e})")


def _assert_nll_close(got, want, label: str):
    assert abs(got - want) <= NLL_RTOL * max(1.0, abs(want)), (
        f"{label}: NLL {got!r} != {want!r}"
    )


def _assert_state_same(got, want, label: str):
    """State-isolation check: exact bitwise equality on CPU, tight closeness on CUDA."""
    got = got.detach().cpu()
    want = want.detach().cpu()
    if got.is_complex() or want.is_complex():
        got = got.to(torch.complex128)
        want = want.to(torch.complex128)
    else:
        got = got.double()
        want = want.double()
    if _IS_CPU:
        assert torch.equal(got, want), (
            f"{label}: state tensor changed (CPU expects bitwise identical); "
            f"max|Δ|={float((got - want).abs().max()):.3e}"
        )
    else:
        _assert_tensor_close(got, want, label)


def _assert_nll_state_same(got, want, label: str):
    if _IS_CPU:
        assert torch.equal(got.detach().cpu(), want.detach().cpu()), (
            f"{label}: NLL tensor not bitwise identical on CPU "
            f"({float(got):.12g} vs {float(want):.12g})"
        )
    else:
        _assert_nll_close(float(got), float(want), label)


def _assert_two_col_close(
    got,
    want,
    label: str,
    *,
    center_rtol,
    center_atol,
    err_rtol,
    err_atol,
):
    """Compare a [n, 2] = [center, error] result column by column."""
    got = got.detach().cpu().double()
    want = want.detach().cpu().double()
    assert got.shape == want.shape, f"{label}: shape {tuple(got.shape)} != {tuple(want.shape)}"
    assert got.shape[1] == 2, f"{label}: expected [n, 2], got {tuple(got.shape)}"
    _assert_tensor_close(
        got[:, 0], want[:, 0], f"{label} center", rtol=center_rtol, atol=center_atol
    )
    _assert_tensor_close(
        got[:, 1], want[:, 1], f"{label} error", rtol=err_rtol, atol=err_atol
    )


def _assert_ff_close(got, want, label: str):
    _assert_two_col_close(
        got,
        want,
        label,
        center_rtol=FF_CENTER_RTOL,
        center_atol=FF_CENTER_ATOL,
        err_rtol=FF_ERR_RTOL,
        err_atol=FF_ERR_ATOL,
    )


def _assert_eff_close(got, want, label: str):
    _assert_two_col_close(
        got,
        want,
        label,
        center_rtol=FF_CENTER_RTOL,
        center_atol=FF_CENTER_ATOL,
        err_rtol=EFF_ERR_RTOL,
        err_atol=EFF_ERR_ATOL,
    )


def _wrong_device_tensor(t: torch.Tensor, dev: torch.device):
    """Tensor on the *other* backend device, or None if no other device exists."""
    if dev.type == "cuda":
        return t.detach().cpu()
    if torch.cuda.is_available():
        return t.detach().to("cuda:0")
    return None


def _ratio_spread(a, b) -> float:
    r = np.asarray(a, dtype=np.float64) / np.asarray(b, dtype=np.float64)
    return float(np.ptp(r) / np.mean(r))


def _nll_and_grad(ana, params):
    q = params.detach().clone().requires_grad_(True)
    nll = ana.getNLL(q)
    grad = torch.autograd.grad(nll, q)[0].detach()
    return nll.detach(), grad


# ---------------------------------------------------------------------------
# Reference state at two theta points（只读参考，模块级；被测实例一律 fresh_analysis）
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def eff2_refs(dev, make_analysis):
    """Reference A / full FF / explicit-H FF / NLL / Hessian at theta1, theta2.

    References are produced by ``reCalcAmp`` (which synchronizes recorded theta
    + resident A + Gram) so they describe a consistent parameter point.  The
    per-sample error column of the no-Hessian fit fractions is included: with
    seed 2 it is non-zero at both theta points and therefore detects a stale
    Gram.  The reference instance is private (``make_analysis(..., reuse=False)``)
    and released at session end; every state-mutating test instance comes from
    ``fresh_analysis``.
    """
    ana = make_analysis(CONFIG, reuse=False)
    p1 = _params(ana, dev, seed=SEED, theta_scale=THETA_SCALE_1)
    p2 = _params(ana, dev, seed=SEED, theta_scale=THETA_SCALE_2)
    nv, nt = ana.getNVector(), ana.getNFreeTheta()
    n_params = 2 * nv + nt
    assert nt > 0, f"{CONFIG} 参考点需要 free θ（当前 nTheta={nt}）"
    assert nv >= 2, (
        f"{CONFIG} 需要 >=2 个分波才能构造 Gram-sensitive 的 FF 误差列（当前 nVec={nv}）"
    )
    assert p1.numel() == p2.numel() == n_params
    t1 = p1[2 * nv :].contiguous()
    t2 = p2[2 * nv :].contiguous()
    cpl1 = _coupling(ana, p1, dev)
    cpl2 = _coupling(ana, p2, dev)
    # Positive-definite joint Hessian for the explicit-Hessian fast path.
    H_pd = torch.eye(n_params, dtype=torch.float64, device=dev) * PD_HESSIAN_SCALE

    refs = {
        "p1": p1,
        "p2": p2,
        "cpl1": cpl1,
        "cpl2": cpl2,
        "t1": t1,
        "t2": t2,
        "H_pd": H_pd,
    }

    ana.reCalcAmp(t1)
    refs["A1"] = ana.getPhspTensor().cpu().to(torch.complex128).clone()
    refs["ff1_full"] = ana.getFitFractions(cpl1).detach().cpu().double().clone()
    refs["ff1"] = refs["ff1_full"][:, 0].clone()
    refs["ff1_full_H"] = ana.getFitFractions(cpl1, H_pd).detach().cpu().double().clone()
    refs["nll1"] = float(ana.getNLL(p1))
    H1_dev = ana.getHessian(p1)
    refs["H1_dev"] = H1_dev.detach().clone()
    refs["H1"] = H1_dev.detach().cpu().double().clone()

    ana.reCalcAmp(t2)
    refs["A2"] = ana.getPhspTensor().cpu().to(torch.complex128).clone()
    refs["ff2_full"] = ana.getFitFractions(cpl1).detach().cpu().double().clone()
    refs["ff2"] = refs["ff2_full"][:, 0].clone()
    refs["ff2_full_H"] = ana.getFitFractions(cpl1, H_pd).detach().cpu().double().clone()
    refs["nll2"] = float(ana.getNLL(p2))
    H2_dev = ana.getHessian(p2)
    refs["H2_dev"] = H2_dev.detach().clone()
    refs["H2"] = H2_dev.detach().cpu().double().clone()

    # Dynamic shape contracts (no hard-coded 2-partial / 4-theta sizes).
    assert refs["A1"].shape == refs["A2"].shape
    assert refs["H1"].shape == refs["H2"].shape == (n_params, n_params)
    assert refs["H1_dev"].shape == refs["H2_dev"].shape == (n_params, n_params)
    assert refs["ff1_full"].shape == refs["ff2_full"].shape == (nv, 2)
    assert refs["ff1_full_H"].shape == refs["ff2_full_H"].shape == (nv, 2)

    # Sanity: the two theta points really are distinguishable, and the
    # fit-fraction errors are non-zero + theta-sensitive (otherwise the
    # stale-Gram regressions below would be vacuous).
    assert not torch.allclose(refs["A1"], refs["A2"], rtol=1e-9, atol=1e-12)
    assert not torch.allclose(refs["ff1"], refs["ff2"], rtol=1e-6, atol=1e-8)
    assert abs(refs["nll1"] - refs["nll2"]) > 1e-6
    err1, err2 = refs["ff1_full"][:, 1], refs["ff2_full"][:, 1]
    assert torch.isfinite(err1).all() and torch.isfinite(err2).all()
    assert torch.all(err1 > 1e-6) and torch.all(err2 > 1e-6), (
        "eff2 seed/theta choice must yield non-zero, PD coupling-Hessian errors "
        f"for a meaningful stale-Gram test (err1={err1.tolist()}, err2={err2.tolist()})"
    )
    assert not torch.allclose(err1, err2, rtol=1e-3, atol=1e-6), (
        "fit-fraction errors must depend on theta for the stale-Gram test"
    )
    err1_h, err2_h = refs["ff1_full_H"][:, 1], refs["ff2_full_H"][:, 1]
    assert torch.all(err1_h > 1e-6) and torch.all(err2_h > 1e-6), (
        "explicit-Hessian fast-path reference must yield non-zero errors"
    )
    yield refs
    try:
        ana.release()  # 参考实例模块末释放（会话末 make_analysis 再释放一次，幂等）
    except Exception:  # noqa: BLE001 — 清理失败不掩盖测试结论
        pass


# ---------------------------------------------------------------------------
# 1) Validation errors leave state intact + recovery
# ---------------------------------------------------------------------------
def test_state_entry_validation_errors_leave_state_intact(
    eff2_refs, dev, fresh_analysis
):
    """Bad params/Hessian inputs must fail before mutating theta/A/Gram; recovery works."""
    refs = eff2_refs
    p1, p2 = refs["p1"], refs["p2"]
    t1, t2 = refs["t1"], refs["t2"]
    cpl1 = refs["cpl1"]
    N = p2.numel()  # 2*nVector + nTheta
    assert refs["H2"].shape == (N, N)

    ana = fresh_analysis(CONFIG)
    # Known, fully synchronized baseline at theta2.
    ana.getNLL(p2)
    ana.getHessian(p2)
    _assert_state_same(ana.getPhspTensor(), refs["A2"], "baseline resident A(theta2)")
    _assert_ff_close(ana.getFitFractions(cpl1), refs["ff2_full"], "baseline FF(theta2)")

    bad_dtype = p2.to(torch.float32)
    bad_size = p2[:-1]
    bad_dim = p2.reshape(1, -1)
    bad_t_dtype = t2.to(torch.float32)
    bad_t_size = t2[:-1]
    bad_t_dim = t2.reshape(1, -1)
    wrong_dev = _wrong_device_tensor(p2, dev)
    wrong_t_dev = _wrong_device_tensor(t2, dev)

    cases = [
        ("getNLL(dtype)", lambda: ana.getNLL(bad_dtype)),
        ("getNLL(size)", lambda: ana.getNLL(bad_size)),
        ("getNLL(rank)", lambda: ana.getNLL(bad_dim)),
        ("getHessian(dtype)", lambda: ana.getHessian(bad_dtype)),
        ("getHessian(size)", lambda: ana.getHessian(bad_size)),
        ("getHessian(rank)", lambda: ana.getHessian(bad_dim)),
        ("reCalcAmp(dtype)", lambda: ana.reCalcAmp(bad_t_dtype)),
        ("reCalcAmp(size)", lambda: ana.reCalcAmp(bad_t_size)),
        ("reCalcAmp(rank)", lambda: ana.reCalcAmp(bad_t_dim)),
        (
            "getFitFractions(bad hessian dtype)",
            lambda: ana.getFitFractions(
                cpl1, torch.eye(N, dtype=torch.float32, device=dev)
            ),
        ),
        (
            "getEfficiency(bad hessian dtype)",
            lambda: ana.getEfficiency(
                cpl1, torch.eye(N, dtype=torch.float32, device=dev)
            ),
        ),
    ]
    if wrong_dev is not None:
        cases.append(("getNLL(wrong device)", lambda: ana.getNLL(wrong_dev)))
        cases.append(("getHessian(wrong device)", lambda: ana.getHessian(wrong_dev)))
    if wrong_t_dev is not None:
        cases.append(("reCalcAmp(wrong device)", lambda: ana.reCalcAmp(wrong_t_dev)))

    for label, fn in cases:
        with pytest.raises((RuntimeError, ValueError, TypeError)):
            fn()
        # Validation happens before any state mutation: resident A is still
        # the theta2 cache (getPhspTensor reads state A without recomputing).
        _assert_state_same(
            ana.getPhspTensor(), refs["A2"], f"resident A unchanged after {label}"
        )

    # Gram/theta must be unchanged as well: no-H FF still gives the theta2
    # error column (which is Gram-sensitive), and theta2 NLL/Hessian match.
    _assert_ff_close(
        ana.getFitFractions(cpl1),
        refs["ff2_full"],
        "FF(theta2) after validation errors",
    )
    _assert_nll_close(
        float(ana.getNLL(p2)), refs["nll2"], "NLL(theta2) after validation errors"
    )
    _assert_tensor_close(
        ana.getHessian(p2).cpu().double(),
        refs["H2"],
        "Hessian(theta2) after validation errors",
        rtol=HESS_RTOL,
    )
    _assert_ff_close(
        ana.getFitFractions(cpl1),
        refs["ff2_full"],
        "FF(theta2) final after validation errors",
    )

    # Recovery across theta: getNLL(theta1) -> FF(theta1), then reCalcAmp(theta2).
    _assert_nll_close(
        float(ana.getNLL(p1)), refs["nll1"], "NLL(theta1) recovery after errors"
    )
    _assert_tensor_close(
        ana.getPhspTensor(), refs["A1"], "resident A(theta1) recovery after errors"
    )
    _assert_ff_close(
        ana.getFitFractions(cpl1),
        refs["ff1_full"],
        "FF(theta1) recovery after errors",
    )
    ana.reCalcAmp(t2)
    _assert_tensor_close(
        ana.getPhspTensor(), refs["A2"], "resident A(theta2) after reCalcAmp recovery"
    )
    _assert_ff_close(
        ana.getFitFractions(cpl1),
        refs["ff2_full"],
        "FF(theta2) after reCalcAmp recovery",
    )


# ---------------------------------------------------------------------------
# 2) Two instances keep independent state
# ---------------------------------------------------------------------------
def test_two_instances_state_isolated(eff2_refs, dev, tmp_path, fresh_analysis):
    """Two analysis instances must not share theta/A/Gram through any API call."""
    refs = eff2_refs
    p1, p2 = refs["p1"], refs["p2"]
    cpl1 = refs["cpl1"]
    H2_dev = refs["H2_dev"]

    a = fresh_analysis(CONFIG)
    b = fresh_analysis(CONFIG)
    a.getNLL(p1)
    b.getNLL(p2)
    _assert_nll_close(float(a.getNLL(p1)), refs["nll1"], "instance A NLL(theta1)")
    _assert_nll_close(float(b.getNLL(p2)), refs["nll2"], "instance B NLL(theta2)")
    a.getHessian(p1)
    b.getHessian(p2)
    _assert_ff_close(a.getFitFractions(cpl1), refs["ff1_full"], "instance A FF(theta1)")
    _assert_ff_close(b.getFitFractions(cpl1), refs["ff2_full"], "instance B FF(theta2)")
    _assert_tensor_close(a.getPhspTensor(), refs["A1"], "instance A resident A(theta1)")
    _assert_tensor_close(b.getPhspTensor(), refs["A2"], "instance B resident A(theta2)")

    # Swap theta points on both instances.
    a.getNLL(p2)
    b.getNLL(p1)
    _assert_nll_close(float(a.getNLL(p2)), refs["nll2"], "instance A NLL(theta2) after swap")
    _assert_nll_close(float(b.getNLL(p1)), refs["nll1"], "instance B NLL(theta1) after swap")
    _assert_ff_close(a.getFitFractions(cpl1), refs["ff2_full"], "instance A FF(theta2) after swap")
    _assert_ff_close(b.getFitFractions(cpl1), refs["ff1_full"], "instance B FF(theta1) after swap")
    _assert_tensor_close(a.getPhspTensor(), refs["A2"], "instance A resident A(theta2)")
    _assert_tensor_close(b.getPhspTensor(), refs["A1"], "instance B resident A(theta1)")

    # writeResult on A must not perturb B.
    a.writeResult(p2, str(tmp_path / "instance_a.root"), 0, [], H2_dev)
    _assert_ff_close(a.getFitFractions(cpl1), refs["ff2_full"], "instance A FF after writeResult")
    _assert_tensor_close(a.getPhspTensor(), refs["A2"], "instance A resident A after writeResult")
    _assert_ff_close(
        b.getFitFractions(cpl1), refs["ff1_full"], "instance B FF unaffected by A writeResult"
    )
    _assert_tensor_close(
        b.getPhspTensor(), refs["A1"], "instance B resident A unaffected by A writeResult"
    )

    # getIntensity on A with B's theta/couplings must not perturb either instance.
    n_final = len(_data_order(CONFIG))
    mom = _read_phsp_events(n_final, 256)
    I = a.getIntensity(mom, p1)
    assert I.shape == (mom.shape[0],) and I.dtype == torch.float64 and I.device.type == "cpu"
    assert torch.isfinite(I).all()
    _assert_ff_close(
        a.getFitFractions(cpl1), refs["ff2_full"], "instance A FF after getIntensity"
    )
    _assert_tensor_close(a.getPhspTensor(), refs["A2"], "instance A resident A after getIntensity")
    _assert_ff_close(
        b.getFitFractions(cpl1), refs["ff1_full"], "instance B FF after A getIntensity"
    )
    _assert_tensor_close(
        b.getPhspTensor(), refs["A1"], "instance B resident A after A getIntensity"
    )


# ---------------------------------------------------------------------------
# 3) getIntensity / generateMC state isolation and contracts
# ---------------------------------------------------------------------------
def test_get_intensity_does_not_touch_recorded_theta_or_state(
    eff2_refs, fresh_analysis
):
    """getIntensity at a different theta must not move recorded theta/A/Gram."""
    refs = eff2_refs
    p1, p2 = refs["p1"], refs["p2"]
    cpl1 = refs["cpl1"]
    n_final = len(_data_order(CONFIG))
    mom = _read_phsp_events(n_final, 512)

    ana = fresh_analysis(CONFIG)
    # Synchronized state at theta2.
    ana.getNLL(p2)
    ana.getHessian(p2)
    nll_before = ana.getNLL(p2).detach().clone()
    _assert_state_same(ana.getPhspTensor(), refs["A2"], "baseline resident A(theta2)")
    _assert_ff_close(ana.getFitFractions(cpl1), refs["ff2_full"], "baseline FF(theta2)")

    # Evaluate intensity at the *other* theta point (p1).
    I_other = ana.getIntensity(mom, p1)
    assert isinstance(I_other, torch.Tensor)
    assert I_other.dtype == torch.float64 and I_other.device.type == "cpu"
    assert I_other.shape == (mom.shape[0],)
    assert torch.isfinite(I_other).all()
    assert float(I_other.min()) >= 0.0 and float(I_other.max()) > 0.0

    # State isolation: A stays at theta2, recorded theta stays theta2 (the
    # no-H fit fractions read recorded theta + Gram, so a mixed state would
    # show up in the center/error column).
    _assert_state_same(
        ana.getPhspTensor(), refs["A2"], "resident A after getIntensity(theta1)"
    )
    _assert_ff_close(
        ana.getFitFractions(cpl1),
        refs["ff2_full"],
        "FF after getIntensity(theta1) [state isolation]",
    )
    _assert_nll_state_same(
        ana.getNLL(p2), nll_before, "NLL(theta2) after getIntensity(theta1)"
    )

    # Same theta through getIntensity gives a theta-dependent result, and
    # still leaves the state untouched.
    I_same = ana.getIntensity(mom, p2)
    assert I_same.shape == I_other.shape and I_same.dtype == torch.float64
    assert torch.isfinite(I_same).all()
    assert not torch.allclose(I_other, I_same, rtol=1e-6, atol=1e-12), (
        "getIntensity must depend on the theta component of params"
    )
    _assert_state_same(
        ana.getPhspTensor(), refs["A2"], "resident A after getIntensity(theta2)"
    )
    _assert_ff_close(
        ana.getFitFractions(cpl1),
        refs["ff2_full"],
        "FF after getIntensity(theta2)",
    )


def test_get_intensity_contract_and_write_result_ratio(dev, tmp_path, fresh_analysis):
    """getIntensity returns CPU float64 [N], depends on theta, ratio == writeResult totalweight."""
    uproot = pytest.importorskip("uproot")
    ana = fresh_analysis(SIMPLE_CONFIG)
    p1 = _params(ana, dev, seed=5, theta_scale=1.0)
    p2 = _params(ana, dev, seed=5, theta_scale=1.1)
    assert p2[2 * ana.getNVector() :].numel() > 0
    n_final = len(_data_order(SIMPLE_CONFIG))
    n_phsp = _config_phsp_events(SIMPLE_CONFIG)
    n_events = min(2000, n_phsp)
    mom = _read_phsp_events(n_final, n_events)

    I1 = ana.getIntensity(mom, p1)
    assert isinstance(I1, torch.Tensor)
    assert I1.dtype == torch.float64 and I1.device.type == "cpu"
    assert I1.shape == (mom.shape[0],)
    assert torch.isfinite(I1).all()
    assert float(I1.min()) >= 0.0 and float(I1.max()) > 0.0

    I2 = ana.getIntensity(mom, p2)
    assert I2.shape == I1.shape and I2.dtype == torch.float64 and I2.device.type == "cpu"
    assert torch.isfinite(I2).all()
    assert not torch.allclose(I1, I2, rtol=1e-6, atol=1e-12), (
        "getIntensity must depend on the theta component of params"
    )

    # writeResult's per-event totalweight must be proportional to getIntensity
    # for the same params (same normalization for every event).
    out = tmp_path / "simple_saved.root"
    ana.writeResult(p2, str(out), 1)
    with uproot.open(str(out)) as f:
        tw = np.asarray(f["saved_weight"]["totalweight"].array(), dtype=np.float64)
    assert tw.shape == (n_phsp,), f"unexpected saved_weight entries: {tw.shape}"
    assert np.isfinite(tw).all()

    ratio2 = I2.numpy() / tw[: I2.numel()]
    assert _ratio_spread(I2.numpy(), tw[: I2.numel()]) < 1e-8, (
        "getIntensity(theta2) is not proportional to writeResult totalweight(theta2)"
    )
    # The theta1 intensity is *not* proportional to the theta2 totalweight:
    # the theta component really entered writeResult's amplitude evaluation.
    assert _ratio_spread(I1.numpy(), tw[: I1.numel()]) > 1e-3, (
        "writeResult totalweight did not follow the theta component of params"
    )
    assert np.isfinite(ratio2).all()

    # State after writeResult is consistent at theta2 and recoverable after
    # switching to theta1 and back.
    nll2 = float(ana.getNLL(p2))
    assert np.isfinite(nll2)
    nll1 = float(ana.getNLL(p1))
    assert np.isfinite(nll1)
    _assert_nll_close(float(ana.getNLL(p2)), nll2, "NLL(theta2) reproducible after writeResult")


def test_generate_mc_still_works_and_preserves_state(dev, fresh_analysis):
    """generateMC (compat wrapper over getIntensity) works and does not disturb fit state."""
    ana = fresh_analysis(SIMPLE_CONFIG)
    p = _params(ana, dev, seed=9, theta_scale=1.0)
    nll0 = ana.getNLL(p).detach().clone()
    A0 = ana.getPhspTensor().detach().cpu().clone()
    n_final = len(_data_order(SIMPLE_CONFIG))

    res = ana.generateMC(60, p, seed=123, mode="weighted", batch=2000)
    assert isinstance(res, dict)
    ev, w, st = res["events"], res["weights"], res["stats"]
    assert ev.shape == (60, n_final, 4) and ev.dtype == torch.float64 and ev.device.type == "cpu"
    assert w.shape == (60,) and torch.isfinite(w).all() and (w >= 0).all()
    for key in _MC_STATS_KEYS:
        assert key in st, f"generateMC stats missing key {key}"

    res_u = ana.generateMC(40, p, seed=123, mode="unweighted", batch=2000)
    assert res_u["events"].shape == (40, n_final, 4)
    assert res_u["events"].dtype == torch.float64
    assert res_u["events"].device.type == "cpu"
    assert res_u["stats"]["truncated"] is False

    # State preserved: resident A unchanged, NLL bit-for-bit stable (1e-12 rel).
    _assert_state_same(
        ana.getPhspTensor(), A0, "resident A after generateMC [state isolation]"
    )
    nll1 = ana.getNLL(p).detach().clone()
    _assert_nll_state_same(nll1, nll0, "NLL after generateMC [state isolation]")

    # Same seed is reproducible (compat wrapper semantics unchanged).
    res_u2 = ana.generateMC(40, p, seed=123, mode="unweighted", batch=2000)
    assert torch.equal(res_u["events"], res_u2["events"]), (
        "generateMC is not reproducible for the same seed/mode/batch"
    )


# ---------------------------------------------------------------------------
# 4) Interleaved NLL/Hessian/reCalcAmp/writeResult state reproducibility
# ---------------------------------------------------------------------------
def test_interleaved_nll_hessian_outputs_are_reproducible(eff2_refs, tmp_path, fresh_analysis):
    """Interleave NLL/Hessian/reCalcAmp/writeResult/writeInterfResult at two theta points."""
    refs = eff2_refs
    p1, p2 = refs["p1"], refs["p2"]
    cpl1 = refs["cpl1"]
    t2 = refs["t2"]
    ana = fresh_analysis(CONFIG)

    # Base point theta1.
    nll1 = float(ana.getNLL(p1))
    H1 = ana.getHessian(p1).cpu().double()
    _assert_nll_close(nll1, refs["nll1"], "NLL(theta1)")
    _assert_tensor_close(H1, refs["H1"], "Hessian(theta1)", rtol=HESS_RTOL)
    _assert_tensor_close(ana.getPhspTensor(), refs["A1"], "resident A(theta1)")

    # Switch to theta2 and back; getNLL records the theta used by getFitFractions.
    nll2 = float(ana.getNLL(p2))
    _assert_nll_close(nll2, refs["nll2"], "NLL(theta2)")
    _assert_tensor_close(ana.getPhspTensor(), refs["A2"], "resident A after getNLL(theta2)")
    _assert_ff_close(
        ana.getFitFractions(cpl1), refs["ff2_full"], "FF (center+error) after getNLL(theta2)"
    )

    # Interleave output routines at the *other* theta point.
    out_a = tmp_path / "inter_a.root"
    out_b = tmp_path / "inter_b.root"
    ana.writeResult(p2, str(out_a), 0, [], refs["H2_dev"])
    _assert_tensor_close(
        ana.getPhspTensor(), refs["A2"], "resident A after writeResult(theta2)"
    )
    _assert_ff_close(
        ana.getFitFractions(cpl1), refs["ff2_full"], "FF after writeResult(theta2)"
    )
    nll1b = float(ana.getNLL(p1))
    _assert_nll_close(nll1b, refs["nll1"], "NLL(theta1) after writeResult(theta2)")
    _assert_tensor_close(
        ana.getPhspTensor(), refs["A1"], "resident A after writeResult(theta2)->NLL(theta1)"
    )
    _assert_ff_close(
        ana.getFitFractions(cpl1),
        refs["ff1_full"],
        "FF (center+error) after writeResult(theta2)->NLL(theta1)",
    )

    ana.writeInterfResult(p2, str(out_b), [[0, 1]])
    _assert_tensor_close(
        ana.getPhspTensor(), refs["A2"], "resident A after writeInterfResult(theta2)"
    )
    _assert_ff_close(
        ana.getFitFractions(cpl1),
        refs["ff2_full"],
        "FF (center+error) after writeInterfResult(theta2)",
    )
    nll1c = float(ana.getNLL(p1))
    _assert_nll_close(nll1c, refs["nll1"], "NLL(theta1) after writeInterfResult(theta2)")
    H1c = ana.getHessian(p1).cpu().double()
    _assert_tensor_close(H1c, refs["H1"], "Hessian(theta1) after interleaving", rtol=HESS_RTOL)
    _assert_ff_close(
        ana.getFitFractions(cpl1),
        refs["ff1_full"],
        "FF after getHessian(theta1) following interleaving",
    )

    # reCalcAmp(theta2), then NLL/Hessian back at theta1.
    ana.reCalcAmp(t2)
    nll2b = float(ana.getNLL(p2))
    _assert_nll_close(nll2b, refs["nll2"], "NLL(theta2) after reCalcAmp")
    H2b = ana.getHessian(p2).cpu().double()
    _assert_tensor_close(H2b, refs["H2"], "Hessian(theta2)", rtol=HESS_RTOL)
    _assert_ff_close(
        ana.getFitFractions(cpl1), refs["ff2_full"], "FF after getHessian(theta2)"
    )

    nll1d = float(ana.getNLL(p1))
    H1d = ana.getHessian(p1).cpu().double()
    _assert_nll_close(nll1d, refs["nll1"], "NLL(theta1) final")
    _assert_tensor_close(H1d, refs["H1"], "Hessian(theta1) final", rtol=HESS_RTOL)
    _assert_ff_close(
        ana.getFitFractions(cpl1), refs["ff1_full"], "FF(theta1) final"
    )


def test_recalc_amp_and_nll_theta_sync(eff2_refs, fresh_analysis):
    """Operations that update theta (reCalcAmp / getNLL / getHessian) keep A + FF aligned."""
    refs = eff2_refs
    p1, p2 = refs["p1"], refs["p2"]
    t1, t2 = refs["t1"], refs["t2"]
    cpl1 = refs["cpl1"]
    ana = fresh_analysis(CONFIG)

    # reCalcAmp(theta2): recorded theta + resident A + Gram all at theta2.
    ana.reCalcAmp(t2)
    _assert_tensor_close(ana.getPhspTensor(), refs["A2"], "resident A after reCalcAmp(theta2)")
    _assert_ff_close(
        ana.getFitFractions(cpl1),
        refs["ff2_full"],
        "FF (center+error) after reCalcAmp(theta2)",
    )

    # getNLL(theta1): recorded theta + resident A switch to theta1.  Phase 2B
    # (D3) refreshes the Gram when getFitFractions reads it, so the error
    # column is at theta1 as well (previously it could use theta2's Gram).
    _assert_nll_close(float(ana.getNLL(p1)), refs["nll1"], "NLL(theta1)")
    _assert_tensor_close(ana.getPhspTensor(), refs["A1"], "resident A after getNLL(theta1)")
    _assert_ff_close(
        ana.getFitFractions(cpl1),
        refs["ff1_full"],
        "FF after getNLL(theta1) [G1 stale-Gram regression]",
    )

    # G2: getHessian(theta2) leaves A/Gram at theta2; getNLL(theta1) moves
    # recorded theta + A to theta1.  getFitFractions must use theta1's Gram.
    ana.getHessian(p2)
    _assert_nll_close(float(ana.getNLL(p1)), refs["nll1"], "NLL(theta1) after getHessian(theta2)")
    _assert_tensor_close(
        ana.getPhspTensor(), refs["A1"], "resident A after Hessian(theta2)->NLL(theta1)"
    )
    _assert_ff_close(
        ana.getFitFractions(cpl1),
        refs["ff1_full"],
        "FF after Hessian(theta2)->NLL(theta1) [G2 stale-Gram regression]",
    )

    # reCalcAmp(theta1) restores the theta1 point deterministically.
    ana.reCalcAmp(t1)
    _assert_tensor_close(ana.getPhspTensor(), refs["A1"], "resident A after reCalcAmp(theta1)")
    _assert_ff_close(
        ana.getFitFractions(cpl1),
        refs["ff1_full"],
        "FF (center+error) after reCalcAmp(theta1)",
    )


def test_two_instances_keep_theta_state_isolated(eff2_refs, fresh_analysis):
    """Two analysis instances must not share theta / resident A / Gram / fit fractions."""
    refs = eff2_refs
    p1, p2 = refs["p1"], refs["p2"]
    cpl1, cpl2 = refs["cpl1"], refs["cpl2"]
    a = fresh_analysis(CONFIG)
    b = fresh_analysis(CONFIG)
    a.getNLL(p1)
    b.getNLL(p2)
    _assert_nll_close(float(a.getNLL(p1)), refs["nll1"], "instance A NLL(theta1)")
    _assert_nll_close(float(b.getNLL(p2)), refs["nll2"], "instance B NLL(theta2)")
    Ha = a.getHessian(p1).cpu().double()
    Hb = b.getHessian(p2).cpu().double()
    _assert_tensor_close(Ha, refs["H1"], "instance A Hessian(theta1)", rtol=HESS_RTOL)
    _assert_tensor_close(Hb, refs["H2"], "instance B Hessian(theta2)", rtol=HESS_RTOL)
    # Last NLL/Hessian on each instance still matches the theta used by
    # getFitFractions (center + error).
    _assert_ff_close(
        a.getFitFractions(cpl1), refs["ff1_full"], "instance A FF(theta1)"
    )
    _assert_ff_close(
        b.getFitFractions(cpl2), refs["ff2_full"], "instance B FF(theta2)"
    )
    _assert_tensor_close(a.getPhspTensor(), refs["A1"], "instance A resident A")
    _assert_tensor_close(b.getPhspTensor(), refs["A2"], "instance B resident A")
    # Cross-use: switch instance A to theta2 while B stays at theta2, then back.
    a.getHessian(p2)
    _assert_ff_close(
        a.getFitFractions(cpl1), refs["ff2_full"], "instance A FF(theta2) after getHessian"
    )
    _assert_ff_close(
        b.getFitFractions(cpl2), refs["ff2_full"], "instance B FF unchanged by instance A"
    )


# ---------------------------------------------------------------------------
# 5) B4: getHessian synchronizes the recorded theta (strict xfail removed)
# ---------------------------------------------------------------------------
def test_get_hessian_synchronizes_recorded_theta(eff2_refs, fresh_analysis):
    """After getNLL(p1)->getHessian(p2), A/Gram/recorded theta and FF are all at theta2.

    Replaces the M1 strict xfail ``test_hessian_leaves_state_consistent_xfail_B4``:
    Phase 2B decision D2 makes getHessian update the recorded theta to ``params``'
    theta (A and Gram are rebuilt there anyway), so the public combination
    ``getNLL(p1) -> getHessian(p2) -> getFitFractions`` describes one theta point.
    """
    refs = eff2_refs
    p1, p2 = refs["p1"], refs["p2"]
    cpl1 = refs["cpl1"]
    ana = fresh_analysis(CONFIG)
    ana.getNLL(p1)            # records theta1
    ana.getHessian(p2)        # Phase 2B: updates recorded theta + A + Gram to theta2

    A = ana.getPhspTensor()
    ff = ana.getFitFractions(cpl1)   # [npartials, 2] = [center, error], no hessian_in

    _assert_tensor_close(
        A, refs["A2"], "resident A after getNLL(p1)->getHessian(p2)"
    )
    _assert_ff_close(
        ff,
        refs["ff2_full"],
        "getFitFractions (center+error) after getNLL(p1)->getHessian(p2) [B4]",
    )

    # Discriminating check: the result must not be the theta1 point.
    assert not torch.allclose(
        ff[:, 0].detach().cpu().double(), refs["ff1"], rtol=1e-6, atol=1e-8
    ), "getFitFractions center after getNLL(p1)->getHessian(p2) still at theta1 (B4)"
    assert not torch.allclose(
        ff[:, 1].detach().cpu().double(),
        refs["ff1_full"][:, 1],
        rtol=1e-3,
        atol=1e-6,
    ), "getFitFractions error after getNLL(p1)->getHessian(p2) still at theta1's Gram (B4)"

    # State is internally consistent afterwards: theta2 computations agree
    # with fresh references and getFitFractions still tracks theta2.
    _assert_nll_close(
        float(ana.getNLL(p2)),
        refs["nll2"],
        "NLL(theta2) after getNLL(p1)->getHessian(p2)",
    )
    _assert_tensor_close(
        ana.getPhspTensor(), refs["A2"], "resident A after getHessian(p2)->getNLL(p2)"
    )
    _assert_ff_close(
        ana.getFitFractions(cpl1),
        refs["ff2_full"],
        "FF after getHessian(p2)->getNLL(p2)",
    )
    _assert_tensor_close(
        ana.getHessian(p2).cpu().double(),
        refs["H2"],
        "Hessian(theta2) after synchronization",
        rtol=HESS_RTOL,
    )
    _assert_ff_close(
        ana.getFitFractions(cpl1),
        refs["ff2_full"],
        "FF after getHessian(p2) (final state theta2)",
    )


# ---------------------------------------------------------------------------
# 6) Gram freshness (D3): G1 / G2 / explicit-H / reCalcAmp paths
# ---------------------------------------------------------------------------
def test_gram_staleness_regressions(eff2_refs, tmp_path, fresh_analysis):
    """getNLL/getHessian/reCalcAmp paths must present a fresh Gram to getFitFractions."""
    refs = eff2_refs
    p1, p2 = refs["p1"], refs["p2"]
    t2 = refs["t2"]
    cpl1 = refs["cpl1"]
    H_pd = refs["H_pd"]
    ana = fresh_analysis(CONFIG)

    # G1: getNLL(theta2) records theta2 + rebuilds A, but not the Gram; the
    # no-Hessian getFitFractions must rebuild the Gram at theta2 (D3).
    ana.getNLL(p2)
    _assert_tensor_close(ana.getPhspTensor(), refs["A2"], "G1: resident A(theta2)")
    _assert_ff_close(
        ana.getFitFractions(cpl1),
        refs["ff2_full"],
        "G1: FF after getNLL(theta2) without hessian_in",
    )

    # G2: getHessian(theta2) -> getNLL(theta1) leaves the Gram at theta2;
    # getFitFractions at theta1 must refresh it before the error column.
    ana.getHessian(p2)
    ana.getNLL(p1)
    _assert_tensor_close(ana.getPhspTensor(), refs["A1"], "G2: resident A(theta1)")
    _assert_ff_close(
        ana.getFitFractions(cpl1),
        refs["ff1_full"],
        "G2: FF after getHessian(theta2)->getNLL(theta1) [fresh-Gram check]",
    )

    # Explicit-Hessian fast path: when hessian_in is given, getFitFractions
    # does not need to rebuild the Gram, but center/error must still match the
    # fresh theta reference (theta + A are at theta1, Gram still reads whatever
    # state holds).
    ana.getHessian(p2)
    ana.getNLL(p1)
    _assert_ff_close(
        ana.getFitFractions(cpl1, H_pd),
        refs["ff1_full_H"],
        "explicit-H FF after getHessian(theta2)->getNLL(theta1)",
    )

    # G1 variant with explicit H: getNLL(theta2) -> FF(..., H_pd) matches fresh theta2.
    ana.getNLL(p2)
    _assert_ff_close(
        ana.getFitFractions(cpl1, H_pd),
        refs["ff2_full_H"],
        "explicit-H FF after getNLL(theta2)",
    )

    # reCalcAmp(theta2) refreshes A, Gram and recorded theta together.
    ana.reCalcAmp(t2)
    _assert_tensor_close(ana.getPhspTensor(), refs["A2"], "reCalcAmp: resident A(theta2)")
    _assert_ff_close(
        ana.getFitFractions(cpl1),
        refs["ff2_full"],
        "FF after reCalcAmp(theta2)",
    )

    # getNLL(theta2) -> getHessian(theta2): Hessian re-initializes the Gram.
    ana.getNLL(p2)
    ana.getHessian(p2)
    _assert_ff_close(
        ana.getFitFractions(cpl1),
        refs["ff2_full"],
        "FF after getNLL(theta2)->getHessian(theta2)",
    )

    # writeResult(theta2) leaves a fresh Gram at theta2 (checked via no-H FF).
    out = tmp_path / "gram_fresh.root"
    ana.writeResult(p2, str(out), 0, [], refs["H2_dev"])
    _assert_tensor_close(
        ana.getPhspTensor(), refs["A2"], "writeResult: resident A(theta2)"
    )
    _assert_ff_close(
        ana.getFitFractions(cpl1),
        refs["ff2_full"],
        "FF after writeResult(theta2) [no-H FF error column]",
    )


def test_efficiency_tracks_current_theta(eff2_refs, tmp_path, fresh_analysis):
    """getEfficiency follows the recorded theta/A state across NLL/Hessian/reCalcAmp/writeResult."""
    refs = eff2_refs
    p1, p2 = refs["p1"], refs["p2"]
    t2 = refs["t2"]
    cpl1 = refs["cpl1"]

    # Fresh efficiency references (consistent theta/A/Gram) at both points.
    fresh = fresh_analysis(CONFIG)
    n_partials = fresh.getNVector()
    fresh.reCalcAmp(refs["t1"])
    eff1 = fresh.getEfficiency(cpl1).detach().cpu().double().clone()
    fresh.reCalcAmp(t2)
    eff2 = fresh.getEfficiency(cpl1).detach().cpu().double().clone()

    assert eff1.shape == eff2.shape == (n_partials, 2)
    assert torch.isfinite(eff1).all() and torch.isfinite(eff2).all()
    # theta1 and theta2 must be distinguishable through getEfficiency (for eff2
    # this is the MC-statistics error term; the parameter-error Jacobian vanishes
    # because phsp_truth == phsp and there is one amplitude per partial wave).
    assert not torch.allclose(eff1[:, 1], eff2[:, 1], rtol=1e-3, atol=1e-8), (
        "getEfficiency error must depend on theta for this regression test"
    )

    ana = fresh_analysis(CONFIG)
    # getNLL(theta2) records theta2; efficiency uses theta2 A/theta.
    ana.getNLL(p2)
    _assert_eff_close(
        ana.getEfficiency(cpl1), eff2, "efficiency after getNLL(theta2)"
    )

    # getHessian(theta2) -> getNLL(theta1): A/theta at theta1; efficiency
    # must follow theta1 (not stay on the previous theta2).
    ana.getHessian(p2)
    ana.getNLL(p1)
    _assert_eff_close(
        ana.getEfficiency(cpl1),
        eff1,
        "efficiency after getHessian(theta2)->getNLL(theta1)",
    )

    # reCalcAmp(theta2) refreshes A/Gram/theta to theta2.
    ana.reCalcAmp(t2)
    _assert_eff_close(
        ana.getEfficiency(cpl1), eff2, "efficiency after reCalcAmp(theta2)"
    )

    # writeResult(theta1) ends with theta/A/Gram at theta1.
    out = tmp_path / "eff_state_theta1.root"
    ana.writeResult(p1, str(out), 0, [], refs["H1_dev"])
    _assert_eff_close(
        ana.getEfficiency(cpl1),
        eff1,
        "efficiency after writeResult(theta1)",
    )
    _assert_ff_close(
        ana.getFitFractions(cpl1),
        refs["ff1_full"],
        "FF after writeResult(theta1) (state consistency)",
    )


# ---------------------------------------------------------------------------
# 7) Dynamic G2B guard: interleaved NLL/gradient and Hessian must not mix theta
# ---------------------------------------------------------------------------
def test_interleaved_nll_gradient_and_hessian_do_not_mix_theta(dev, fresh_analysis):
    """getNLL/getHessian at different theta points must not reuse stale A/dF/Gram.

    The tested instance is first moved to theta2 (via getHessian) and then asked
    for the NLL/gradient at theta1; afterwards it is moved by getNLL(theta2) and
    asked for the Hessian at theta1.  Both results must match a fresh instance
    evaluated directly at theta1.  With the internal recompute blocks removed
    from NLLFunction/FullHessian this only passes when the analysis wrapper
    ensures A(+dF)/Gram for the requested theta before calling the fit kernels.
    """
    ana = fresh_analysis(SIMPLE_CONFIG)
    ref = fresh_analysis(SIMPLE_CONFIG)
    nv, nt = ana.getNVector(), ana.getNFreeTheta()
    assert nt > 0, "本测试需要 free θ 配置（simple）"
    p1 = make_params(ana, dev)
    p2 = p1.clone()
    p2[2 * nv :] = p1[2 * nv :] * 1.15

    # Fresh reference point: NLL + gradient at theta1, Hessian at theta1.
    nll_ref, grad_ref = _nll_and_grad(ref, p1)
    H_ref = ref.getHessian(p1).detach().cpu().double()

    # 1) getHessian(theta2) -> getNLL/gradient(theta1)
    ana.getHessian(p2)
    nll1, grad1 = _nll_and_grad(ana, p1)
    torch.testing.assert_close(
        nll1.cpu().double(), nll_ref.cpu().double(), rtol=1e-12, atol=1e-12
    )
    torch.testing.assert_close(
        grad1.cpu().double(), grad_ref.cpu().double(), rtol=1e-9, atol=1e-11
    )

    # 2) getNLL(theta2) -> getHessian(theta1)
    ana.getNLL(p2)
    H1 = ana.getHessian(p1).detach().cpu().double()
    # CUDA double .so 默认 hybrid（A 存 float2）：不同实例/不同重算顺序间的
    # Hessian 舍入差实测 ~5e-11（近零元素相对差可 >1）；混参错误会带来
    # 1e-3 级以上的偏差，因此 hybrid 用 1e-7/1e-9、double 仍用 1e-9/1e-11。
    if ctpwa.backend() == "cuda":
        torch.testing.assert_close(H1, H_ref, rtol=1e-7, atol=1e-9)
    else:
        torch.testing.assert_close(H1, H_ref, rtol=1e-9, atol=1e-11)
