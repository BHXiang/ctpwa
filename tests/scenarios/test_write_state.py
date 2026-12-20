"""L3 场景：writeResult / writeInterfResult 的写出状态与口径对账。

抓什么 bug：
  * ``writeInterfResult`` 与 ``writeResult(..., is_saved_weight=1)`` 口径不一致
    （totalweight / 分波权重 / ``interf_*`` / 动量分支缺失或不匹配），或
    ``writeInterfResult`` 不把 θ/A/Gram 同步到 ``params`` 的 θ（G3 stale-Gram）；
  * 流式写出（``CTPWA_WR_BATCH`` 分块 / ``free_phsp_amplitudes``）改动 EventData
    驻留布局（A/data/bkg 漂移、FF/NLL 不再一致），或流式路径误分配全量缓冲；
  * ``writeResult`` 显式正定 Hessian / 无 Hessian 内算两条路径写出的
    ``interference_*`` / ``interference_*_err`` 与独立 fresh 参考不一致，或
    ``computeMatrixErrors`` 的 θ 扫描扰动 recorded θ/A/Gram；
  * 全量写出缓冲（output_full）未按 FitExecutionPlan 分配/上报峰值，或流式路径
    的 output_full 入账错误。

来源与拆分（``tests/test_m2_write_interf.py`` 14 例）：
  * 行为/写出 6 例 → 本文件（同口径、分块流式、free_phsp 流式、矩阵误差/无 Hessian
    状态、output_full 峰值对账 ×2）；
  * 快速异常恢复/故障注入 5 例 → ``tests/functional/test_write_robustness.py``；
  * 3 个静态源审 → ``tests/contracts/test_write_state_static.py``。

所需环境：后端通用（``dev``）；写 ROOT/读矩阵与 saved_weight 需 uproot（缺失 skip）；
使用内部 ``_fit_plan`` / ``_memory_ledger`` 的 2 个用例标 ``internal``（缺绑定
自动 skip）；输出一律 ``tmp_path``；``CTPWA_WR_BATCH`` 在 analysis / ``FitExecutionPlan``
构造期读取，须先 ``monkeypatch.setenv`` 再 ``fresh_analysis``。参考状态为模块级只读
私有实例（``make_analysis(reuse=False)``），被测实例一律 ``fresh_analysis``。
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pytest
import torch

import ctpwa
from support.configs import read_config
from support.ledger import fit_plan, ledger_rows, require_internal_plan
from support.params import coupling_from_params
from support.paths import DATA_DIR
from support.root_io import read_root_matrices, read_saved_weight, root_keys

# 注：写出状态是核心 L3 过程验证；不整文件标 slow，默认 scenarios profile 覆盖。

CONFIG = "eff2"
FREE_PHSP_CONFIG = "free_phsp"
SEED = 2
THETA_SCALE_1 = 1.0
THETA_SCALE_2 = 0.95

NLL_RTOL = 1e-12
TENSOR_RTOL = 1e-10
TENSOR_ATOL = 1e-12
FF_CENTER_RTOL = 1e-10
FF_CENTER_ATOL = 1e-12
# FD/covariance-derived error column: ~1e-10 repeatability on CPU; CUDA
# reduction order is less repeatable, so allow 1e-6 (stale-Gram signal is
# 7-28 % relative, see test_state_lifecycle.py).
FF_ERR_RTOL = 1e-8 if ctpwa.backend() == "cpu" else 1e-6
FF_ERR_ATOL = 1e-11
PD_HESSIAN_SCALE = 100.0

# Response matrices (interference_rec/gen) are direct weighted integrals;
# error matrices come from a finite-difference theta scan and vary at ~1e-7
# relative between runs (see tests/test_matrix_errors.py).
MATRIX_RTOL = 1e-8
MATRIX_ATOL = 1e-10
ERR_MATRIX_RTOL = 1e-6
ERR_MATRIX_ATOL = 1e-12

FAIL_WRITE_INTERF_ENV = "CTPWA_TEST_FAIL_WRITE_INTERF"
FAIL_WRITE_RESULT_ENV = "CTPWA_TEST_FAIL_WRITE_RESULT"

_ORDER_RE = re.compile(r"^\s*order:\s*\[([^\]]+)\]", flags=re.M)
_PHSP_RE = re.compile(r'^\s*phsp:\s*\[\s*[^,\]]+\s*,\s*"([^"]+)"\s*\]', flags=re.M)

# 写出计划/注入相关 env（每个用例自行声明；autouse 每例清掉外部遗留值）。
_PLAN_ENV_VARS = (
    "CTPWA_WR_BATCH",
    "CTPWA_WR_NO_ERR",
    "CTPWA_WR_NO_INTEGRALS",
    "CTPWA_TRUTH_BATCH",
    FAIL_WRITE_RESULT_ENV,
    FAIL_WRITE_INTERF_ENV,
)


@pytest.fixture(autouse=True)
def _clean_plan_env(monkeypatch):
    for var in _PLAN_ENV_VARS:
        monkeypatch.delenv(var, raising=False)
    yield


# ---------------------------------------------------------------------------
# Config / data helpers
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


def _interf_pairs(n_vec: int) -> list[tuple[int, int]]:
    return [(i, j) for i in range(n_vec) for j in range(i + 1, n_vec)]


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


def _assert_ff_close(got, want, label: str):
    got = got.detach().cpu().double()
    want = want.detach().cpu().double()
    assert got.shape == want.shape, f"{label}: shape {tuple(got.shape)} != {tuple(want.shape)}"
    assert got.shape[1] == 2, f"{label}: expected [n, 2], got {tuple(got.shape)}"
    _assert_tensor_close(
        got[:, 0], want[:, 0], f"{label} center", rtol=FF_CENTER_RTOL, atol=FF_CENTER_ATOL
    )
    _assert_tensor_close(
        got[:, 1], want[:, 1], f"{label} error", rtol=FF_ERR_RTOL, atol=FF_ERR_ATOL
    )


# ---------------------------------------------------------------------------
# Reference state at theta1 / theta2（只读参考，模块级私有实例）
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def eff2_write_refs(dev, make_analysis):
    """Fresh consistent references for the writeResult/writeInterfResult tests."""
    ana = make_analysis(CONFIG, reuse=False)
    p1 = _params(ana, dev, seed=SEED, theta_scale=THETA_SCALE_1)
    p2 = _params(ana, dev, seed=SEED, theta_scale=THETA_SCALE_2)
    nv, nt = ana.getNVector(), ana.getNFreeTheta()
    n_params = 2 * nv + nt
    assert nt > 0, f"{CONFIG} 参考点需要 free θ（当前 nTheta={nt}）"
    assert nv >= 2, f"{CONFIG} 需要 >=2 个分波才能写出 interf_* 分支（当前 nVec={nv}）"
    assert p1.numel() == p2.numel() == n_params
    t1 = p1[2 * nv :].contiguous()
    t2 = p2[2 * nv :].contiguous()
    cpl1 = _coupling(ana, p1, dev)
    H_pd = torch.eye(n_params, dtype=torch.float64, device=dev) * PD_HESSIAN_SCALE

    refs = {"p1": p1, "p2": p2, "t1": t1, "t2": t2, "cpl1": cpl1, "H_pd": H_pd}
    ana.reCalcAmp(t1)
    refs["A1"] = ana.getPhspTensor().cpu().to(torch.complex128).clone()
    refs["ff1_full"] = ana.getFitFractions(cpl1).detach().cpu().double().clone()
    refs["nll1"] = float(ana.getNLL(p1))
    refs["H1_dev"] = ana.getHessian(p1).detach().clone()

    ana.reCalcAmp(t2)
    refs["A2"] = ana.getPhspTensor().cpu().to(torch.complex128).clone()
    refs["ff2_full"] = ana.getFitFractions(cpl1).detach().cpu().double().clone()
    refs["nll2"] = float(ana.getNLL(p2))
    refs["H2_dev"] = ana.getHessian(p2).detach().clone()

    assert refs["A1"].shape == refs["A2"].shape
    assert refs["H1_dev"].shape == refs["H2_dev"].shape == (n_params, n_params)
    assert refs["ff1_full"].shape == refs["ff2_full"].shape == (nv, 2)
    assert not torch.allclose(refs["A1"], refs["A2"], rtol=1e-9, atol=1e-12)
    assert not torch.allclose(refs["ff1_full"][:, 0], refs["ff2_full"][:, 0], rtol=1e-6, atol=1e-8)
    err1, err2 = refs["ff1_full"][:, 1], refs["ff2_full"][:, 1]
    assert torch.all(err1 > 1e-6) and torch.all(err2 > 1e-6), (
        f"refs must have non-zero PD coupling-Hessian errors (err1={err1.tolist()}, err2={err2.tolist()})"
    )
    assert not torch.allclose(err1, err2, rtol=1e-3, atol=1e-6)
    yield refs
    try:
        ana.release()  # 参考实例模块末释放（会话末 make_analysis 再释放一次，幂等）
    except Exception:  # noqa: BLE001 — 清理失败不掩盖测试结论
        pass


# ---------------------------------------------------------------------------
# 1) writeInterfResult: availability + same caliber as writeResult + G3 sync
# ---------------------------------------------------------------------------
def test_write_interf_result_available_and_same_caliber(
    tmp_path, eff2_write_refs, fresh_analysis
):
    """writeInterfResult still works, matches writeResult's saved_weight caliber, syncs theta."""
    pytest.importorskip("uproot")
    refs = eff2_write_refs
    p1, p2 = refs["p1"], refs["p2"]
    cpl1 = refs["cpl1"]
    H2_dev = refs["H2_dev"]

    ana = fresh_analysis(CONFIG)
    ana.getNLL(p2)
    ana.getHessian(p2)

    n_vec = ana.getNVector()
    pairs = _interf_pairs(n_vec)
    assert pairs, "writeInterfResult 需要 >=2 个分波"
    pairs_arg = [[i, j] for i, j in pairs]

    wr_path = tmp_path / "wr_saved.root"
    wi_path = tmp_path / "wi_saved.root"
    ana.writeResult(p2, str(wr_path), 1, [], H2_dev)
    ana.writeInterfResult(p2, str(wi_path), pairs_arg)

    # State remains at theta2 after both writers.
    _assert_tensor_close(ana.getPhspTensor(), refs["A2"], "resident A after writeResult+writeInterfResult")
    _assert_ff_close(
        ana.getFitFractions(cpl1), refs["ff2_full"], "FF after writeResult+writeInterfResult"
    )

    assert wr_path.exists() and wr_path.stat().st_size > 0
    assert wi_path.exists() and wi_path.stat().st_size > 0

    wr_keys = root_keys(wr_path)
    wi_keys = root_keys(wi_path)
    wr_sw = read_saved_weight(wr_path)
    wi_sw = read_saved_weight(wi_path)
    wr_tw = wr_sw["totalweight"]
    wi_tw = wi_sw["totalweight"]
    branch_names = list(wi_sw["branches"])
    wr_weights = wr_sw["weights"]
    wi_weights = wi_sw["weights"]
    wr_weight_names = sorted(wr_weights)
    wi_weight_names = sorted(wi_weights)

    # File/tree structure: writeResult writes legends/integrals/matrices; the
    # deprecated writer emits the same tree name and per-event branches.
    assert {"saved_weight", "legends", "integrals", "interference_rec", "interference_gen"} <= wr_keys
    assert "saved_weight" in wi_keys
    for particle in _data_order(CONFIG):
        for comp in ("px", "py", "pz", "E"):
            name = f"{particle}_{comp}"
            assert name in branch_names, f"writeInterfResult saved_weight missing momentum branch {name}"
    for i, j in pairs:
        key = f"interf_{i}_{j}"
        assert key in branch_names, f"writeInterfResult saved_weight missing {key}"

    # Same event count and same totalweight caliber as writeResult.
    n_phsp = _config_phsp_events(CONFIG)
    assert wr_tw.size == n_phsp, f"unexpected phsp event count {wr_tw.size}"
    assert wi_tw.shape == wr_tw.shape
    np.testing.assert_allclose(wi_tw, wr_tw, rtol=1e-10, atol=1e-12)
    for i, j in pairs:
        interf = wi_sw[f"interf_{i}_{j}"]
        assert np.isfinite(interf).all() and interf.shape == wi_tw.shape

    # Per-partial weight branches are a bijection of writeResult's weight_i.
    assert wr_weight_names == [f"weight_{i}" for i in range(n_vec)]
    assert len(wi_weight_names) == n_vec, f"expected {n_vec} weight branches, got {wi_weight_names}"
    remaining = list(wr_weight_names)
    for name in wi_weight_names:
        arr = wi_weights[name]
        assert arr.shape == wr_weights[wr_weight_names[0]].shape
        hits = [
            n
            for n in remaining
            if np.allclose(arr, wr_weights[n], rtol=1e-10, atol=1e-12)
        ]
        assert hits, "writeInterfResult weight branch does not match any writeResult weight_i"
        remaining.remove(hits[0])
    assert remaining == []

    # totalweight == sum(weight_i) + sum(interf_i_j) event-wise
    # (|ΣA_i|^2 = Σ|A_i|^2 + 2Re(A_i A_j*)); same event weights applied.
    total = sum(wi_weights.values())
    for i, j in pairs:
        total = total + wi_sw[f"interf_{i}_{j}"]
    np.testing.assert_allclose(wi_tw, total, rtol=1e-8, atol=1e-10)

    # G3: writeInterfResult(theta1) from a theta2 state must synchronize
    # theta/A/Gram to theta1 (no-H fit fractions use theta1's Gram).
    wi1_path = tmp_path / "wi_theta1.root"
    ana.getHessian(p2)  # ensure starting from theta2
    ana.writeInterfResult(p1, str(wi1_path), pairs_arg)
    _assert_tensor_close(
        ana.getPhspTensor(), refs["A1"], "resident A after writeInterfResult(theta1)"
    )
    _assert_ff_close(
        ana.getFitFractions(cpl1),
        refs["ff1_full"],
        "FF after writeInterfResult(theta1) [G3 stale-Gram regression]",
    )
    tw1 = read_saved_weight(wi1_path)["totalweight"]
    assert tw1.shape == wi_tw.shape
    assert not np.allclose(tw1, wi_tw, rtol=1e-6, atol=1e-12), (
        "writeInterfResult(theta1) wrote identical totalweight to theta2"
    )


# ---------------------------------------------------------------------------
# 2) writeResult streaming branches keep EventData resident layout immutable
# ---------------------------------------------------------------------------
def test_write_result_streaming_chunks_preserve_resident_layout(
    tmp_path, monkeypatch, eff2_write_refs, fresh_analysis
):
    """Chunked writeResult must not mutate EventData resident layout.

    ``CTPWA_WR_BATCH`` is set before ``fresh_analysis()`` because Phase 2C reads
    it when the analysis / ``FitExecutionPlan`` is constructed.
    """
    pytest.importorskip("uproot")
    refs = eff2_write_refs
    p2 = refs["p2"]
    cpl1 = refs["cpl1"]

    n_phsp = _config_phsp_events(CONFIG)
    batch = n_phsp // 2  # 至少 2 个输出 chunk
    assert batch > 0 and n_phsp > batch
    monkeypatch.setenv("CTPWA_WR_BATCH", str(batch))
    ana = fresh_analysis(CONFIG)
    ana.getNLL(p2)
    ana.getHessian(p2)
    A_before = ana.getPhspTensor().detach().cpu().clone()
    data_before = ana.getDataTensor().detach().cpu().clone()
    bkg_before = ana.getBkgTensor().detach().cpu().clone()
    ff_before = ana.getFitFractions(cpl1).detach().cpu().double().clone()
    nll_before = float(ana.getNLL(p2))

    out = tmp_path / "chunked.root"
    ana.writeResult(p2, str(out), 1, [], refs["H2_dev"])

    # Resident layout & amplitudes must be unchanged by the streaming chunks.
    _assert_tensor_close(ana.getPhspTensor(), A_before, "resident A after chunked writeResult")
    _assert_tensor_close(ana.getPhspTensor(), refs["A2"], "resident A vs fresh theta2")
    _assert_tensor_close(ana.getDataTensor(), data_before, "resident data A after chunked writeResult")
    _assert_tensor_close(ana.getBkgTensor(), bkg_before, "resident bkg A after chunked writeResult")
    _assert_ff_close(
        ana.getFitFractions(cpl1), ff_before, "FF after chunked writeResult (no drift)"
    )
    _assert_ff_close(
        ana.getFitFractions(cpl1), refs["ff2_full"], "FF after chunked writeResult vs fresh theta2"
    )
    _assert_nll_close(
        float(ana.getNLL(p2)), nll_before, "NLL(theta2) after chunked writeResult (no drift)"
    )

    assert out.exists() and out.stat().st_size > 0
    keys = root_keys(out)
    tw = read_saved_weight(out)["totalweight"]
    assert {"saved_weight", "interference_rec", "interference_gen", "integrals"} <= keys
    assert tw.size == n_phsp
    assert np.isfinite(tw).all()

    # Consecutive chunked calls must not accumulate layout drift either.
    out2 = tmp_path / "chunked_again.root"
    ana.writeResult(p2, str(out2), 0, [], refs["H2_dev"])
    _assert_tensor_close(ana.getPhspTensor(), A_before, "resident A after 2nd chunked writeResult")
    _assert_tensor_close(ana.getDataTensor(), data_before, "resident data A after 2nd chunked writeResult")
    _assert_tensor_close(ana.getBkgTensor(), bkg_before, "resident bkg A after 2nd chunked writeResult")
    _assert_ff_close(
        ana.getFitFractions(cpl1), refs["ff2_full"], "FF after 2nd chunked writeResult"
    )
    _assert_nll_close(
        float(ana.getNLL(p2)), nll_before, "NLL(theta2) after 2nd chunked writeResult"
    )


def test_write_result_free_phsp_streaming_keeps_state(tmp_path, dev, fresh_analysis):
    """free_phsp (phsp_freed) streaming writeResult keeps state + layout semantics."""
    pytest.importorskip("uproot")
    ana = fresh_analysis(FREE_PHSP_CONFIG)
    p = _params(ana, dev, seed=11)  # no free theta in free_phsp
    nll0 = float(ana.getNLL(p))
    data_before = ana.getDataTensor().detach().cpu().clone()
    bkg_before = ana.getBkgTensor().detach().cpu().clone()
    with pytest.raises(RuntimeError):
        ana.getPhspTensor()  # streaming mode: phsp amplitudes not resident

    out = tmp_path / "free_phsp.root"
    ana.writeResult(p, str(out), 1)

    # State preserved: NLL unchanged, resident data/bkg A unchanged, phsp still
    # not resident (no layout rewrite leaked into EventData).
    _assert_nll_close(float(ana.getNLL(p)), nll0, "NLL after free_phsp writeResult")
    _assert_tensor_close(
        ana.getDataTensor(), data_before, "resident data A after free_phsp writeResult"
    )
    _assert_tensor_close(
        ana.getBkgTensor(), bkg_before, "resident bkg A after free_phsp writeResult"
    )
    with pytest.raises(RuntimeError):
        ana.getPhspTensor()

    # No phsp_truth -> fractions/efficiency return empty without touching state.
    cpl = _coupling(ana, p, dev)
    ff = ana.getFitFractions(cpl)
    eff = ana.getEfficiency(cpl)
    assert tuple(ff.shape) == (0, 2) and tuple(eff.shape) == (0, 2)
    _assert_nll_close(float(ana.getNLL(p)), nll0, "NLL after free_phsp FF/efficiency")

    assert out.exists() and out.stat().st_size > 0
    keys = root_keys(out)
    tw = read_saved_weight(out)["totalweight"]
    assert {"saved_weight", "interference_rec", "integrals"} <= keys
    n_phsp = _config_phsp_events(FREE_PHSP_CONFIG)
    assert tw.size == n_phsp and np.isfinite(tw).all()


# ---------------------------------------------------------------------------
# 3) writeResult matrix errors / no-Hessian state consistency
# ---------------------------------------------------------------------------
def test_write_result_matrix_errors_and_no_hessian_state(
    tmp_path, eff2_write_refs, fresh_analysis
):
    """Error matrices + no-Hessian path keep theta/A/Gram consistent and match fresh refs."""
    pytest.importorskip("uproot")
    refs = eff2_write_refs
    p1, p2 = refs["p1"], refs["p2"]
    cpl1 = refs["cpl1"]
    H_pd = refs["H_pd"]

    ana = fresh_analysis(CONFIG)
    fresh = fresh_analysis(CONFIG)

    # ---- A) Explicit PD Hessian: start at theta1, write at theta2 ----
    ana.getNLL(p1)
    ana.getHessian(p1)
    out_pd = tmp_path / "interleaved_pd.root"
    ana.writeResult(p2, str(out_pd), 0, [], H_pd)

    # writeResult synchronized theta/A/Gram to theta2 (Gram-sensitive FF error).
    _assert_tensor_close(ana.getPhspTensor(), refs["A2"], "A after writeResult(p2, H_pd)")
    _assert_ff_close(
        ana.getFitFractions(cpl1),
        refs["ff2_full"],
        "FF after writeResult(p2, H_pd) [fresh Gram at theta2]",
    )
    _assert_nll_close(float(ana.getNLL(p2)), refs["nll2"], "NLL(theta2) after writeResult(p2, H_pd)")

    # Independent fresh reference at theta2 with the same Hessian.
    fresh.getHessian(p2)
    ref_pd = tmp_path / "fresh_pd.root"
    fresh.writeResult(p2, str(ref_pd), 0, [], H_pd)
    A = read_root_matrices(out_pd)
    B = read_root_matrices(ref_pd)
    for key, rtol, atol in (
        ("rec", MATRIX_RTOL, MATRIX_ATOL),
        ("gen", MATRIX_RTOL, MATRIX_ATOL),
        ("rec_err", ERR_MATRIX_RTOL, ERR_MATRIX_ATOL),
        ("gen_err", ERR_MATRIX_RTOL, ERR_MATRIX_ATOL),
    ):
        assert key in A and key in B, f"missing matrix {key}: got {sorted(A['_keys'])}"
        np.testing.assert_allclose(
            A[key],
            B[key],
            rtol=rtol,
            atol=atol,
            err_msg=f"writeResult {key} differs from fresh theta2 reference",
        )
    assert {"N_rec", "W_rec", "N_gen", "W_gen"} <= set(A.get("integrals", {}))
    assert {"N_rec", "W_rec", "N_gen", "W_gen"} <= set(B.get("integrals", {}))

    # The theta scan inside computeMatrixErrors must not perturb the state.
    _assert_tensor_close(
        ana.getPhspTensor(), refs["A2"], "A after computeMatrixErrors scan"
    )
    _assert_ff_close(
        ana.getFitFractions(cpl1),
        refs["ff2_full"],
        "FF after computeMatrixErrors scan (theta/A/Gram unperturbed)",
    )
    _assert_nll_close(float(ana.getNLL(p2)), refs["nll2"], "NLL(theta2) after error scan")

    # ---- B) No hessian_in: internal getHessian(params) + state sync ----
    ana.getNLL(p1)
    ana.getHessian(p1)
    out_noh = tmp_path / "interleaved_noh.root"
    ana.writeResult(p2, str(out_noh), 0)  # no hessian argument

    _assert_tensor_close(ana.getPhspTensor(), refs["A2"], "A after no-H writeResult(p2)")
    _assert_ff_close(
        ana.getFitFractions(cpl1),
        refs["ff2_full"],
        "FF after no-H writeResult(p2) [Gram fresh at theta2]",
    )
    _assert_nll_close(float(ana.getNLL(p2)), refs["nll2"], "NLL(theta2) after no-H writeResult(p2)")

    fresh.getHessian(p2)
    ref_noh = tmp_path / "fresh_noh.root"
    fresh.writeResult(p2, str(ref_noh), 0)
    A2m = read_root_matrices(out_noh)
    B2m = read_root_matrices(ref_noh)
    for key in ("rec", "gen"):
        assert key in A2m and key in B2m, f"missing matrix {key}: {sorted(A2m['_keys'])}"
        np.testing.assert_allclose(
            A2m[key],
            B2m[key],
            rtol=MATRIX_RTOL,
            atol=MATRIX_ATOL,
            err_msg=f"no-H writeResult {key} differs from fresh theta2 reference",
        )
    # Error matrices are written only when the joint Hessian is positive
    # definite; both paths compute the same Hessian, so they must agree.
    assert ("rec_err" in A2m) == ("rec_err" in B2m)
    assert ("gen_err" in A2m) == ("gen_err" in B2m)
    for key in ("rec_err", "gen_err"):
        if key in A2m:
            np.testing.assert_allclose(
                A2m[key], B2m[key], rtol=ERR_MATRIX_RTOL, atol=ERR_MATRIX_ATOL
            )

    # State stays consistent at theta2 after the no-H error path.
    _assert_ff_close(
        ana.getFitFractions(cpl1),
        refs["ff2_full"],
        "FF final after no-H writeResult(p2)",
    )


# ---------------------------------------------------------------------------
# 4) Phase 2C hardening: output_full plan fields / observed peak / streaming
# ---------------------------------------------------------------------------
def _write_needs_upcast(plan) -> bool:
    # 原生 float .so（complex_bytes=8）不需要 float2→double 上转；double .so 的
    # hybrid/auto/float 档（floatAmps=True）需要。
    return bool(plan["resolved"]["floatAmps"]) and int(
        ctpwa.build_info()["complex_bytes"]
    ) != 8


def _assert_output_full_plan_fields(plan, n_partials: int):
    """Independent re-derivation of the plan's output_* fields (per GPU)."""
    n_amp = plan["nAmplitudes"]
    n_polar = plan["nPolar"]
    npairs_max = n_partials * (n_partials - 1) // 2
    upcast = _write_needs_upcast(plan)
    exp_misc = n_partials * 8 + npairs_max * 4 + n_amp * 32 + 80
    for g, gpu in enumerate(plan["perGpu"]):
        ev_row = plan["eventLayout"]["events"][g]
        n_phsp = ev_row[0]
        n_total = sum(ev_row)  # phsp + data + bkg（EventData.momenta 全样本）
        assert gpu["outputParticles"] == plan["nConfigParticles"]
        assert gpu["outputResultFinalBytes"] == n_phsp * 8
        assert gpu["outputResultPartialBytes"] == n_phsp * n_partials * 8
        # 四动量事件数 = 全部样本；粒子数 = config Particles 全量（非 cas n_particles）。
        assert gpu["outputMomentaBytes"] == n_total * plan["nConfigParticles"] * 32
        assert gpu["outputInterfTotalBytes"] == n_phsp * 8
        assert gpu["outputInterfPartialBytes"] == n_phsp * n_partials * 8
        assert gpu["outputInterfPairsBytes"] == n_phsp * npairs_max * 8
        assert gpu["outputInterfUpcastBytes"] == (
            n_phsp * n_polar * n_amp * 16 if upcast else 0
        )
        assert gpu["outputMiscBytes"] == exp_misc
        result_full = (
            gpu["outputResultFinalBytes"]
            + gpu["outputResultPartialBytes"]
            + gpu["outputMomentaBytes"]
        )
        interf_full = (
            gpu["outputInterfTotalBytes"]
            + gpu["outputInterfPartialBytes"]
            + gpu["outputInterfPairsBytes"]
            + gpu["outputInterfUpcastBytes"]
        )
        assert gpu["outputFullBytes"] == max(result_full, interf_full) + exp_misc
        regs = {r["name"]: r for r in gpu["regions"]}
        assert regs["output_full"]["bytes"] == gpu["outputFullBytes"]
        assert regs["output_full"]["exact"] is False
    return exp_misc, npairs_max, upcast


def _write_result_misc_actual(n_partials: int, n_amp: int) -> int:
    # writeResultObservedMiscBytes(has_waves=false, n_partials, n_amp):
    # d_nSLvectors(4*npart) + d_total_integral(8) + 2x extended torch vector(16*n_amp*2).
    return max(1, n_partials) * 4 + 8 + 2 * max(0, n_amp) * 16


def _write_interf_misc_actual(n_partials: int, n_pairs: int, n_amp: int) -> int:
    # writeInterfObservedMiscBytes: d_nsl(4*npart) + d_pair_list(4*npairs) +
    # d_total_integral(8) + 2x extended torch vector.
    return (
        max(1, n_partials) * 4
        + max(1, n_pairs) * 4
        + 8
        + 2 * max(0, n_amp) * 16
    )


@pytest.mark.internal
def test_output_full_peak_matches_plan_eff2_chunked(
    tmp_path, monkeypatch, dev, fresh_analysis
):
    """eff2 + CTPWA_WR_BATCH=500（N_phsp > chunk）：全量写出缓冲严格按计划分配，
    output_full 峰值 = 计划大缓冲 + 实际 misc，账本 actual <= planned 且 verify。"""
    require_internal_plan("需要 _fit_plan()/_memory_ledger() 内部诊断绑定")
    monkeypatch.setenv("CTPWA_WR_BATCH", "500")
    monkeypatch.setenv("CTPWA_WR_NO_ERR", "1")
    monkeypatch.setenv("CTPWA_WR_NO_INTEGRALS", "1")
    monkeypatch.delenv(FAIL_WRITE_RESULT_ENV, raising=False)
    monkeypatch.delenv(FAIL_WRITE_INTERF_ENV, raising=False)
    ana = fresh_analysis(CONFIG)
    plan = fit_plan(ana)
    assert plan["writeResultBatchEvents"] == 500
    n_phsp_total = sum(g["nPhsp"] for g in plan["perGpu"])
    assert n_phsp_total > 500, f"need N_phsp > chunk, got {n_phsp_total}"
    n_partials = int(ana.getSLVectors().numel())
    n_amp = plan["nAmplitudes"]
    exp_misc, npairs_max, _ = _assert_output_full_plan_fields(plan, n_partials)
    assert exp_misc == plan["perGpu"][0]["outputMiscBytes"]

    rows0, _ = ledger_rows(ana)
    for g in range(plan["nGpus"]):
        assert rows0[(g, "output_full")]["recorded"] is True
        assert rows0[(g, "output_full")]["actual"] == 0, (
            "output_full must be 0 after init (no write yet)"
        )

    p = _params(ana, dev)
    out = tmp_path / "chunked_output_full.root"
    ana.writeResult(p, str(out), 0, [])
    assert out.exists() and out.stat().st_size > 0
    rows, _ = ledger_rows(ana)
    wr_misc = _write_result_misc_actual(n_partials, n_amp)
    wr_expected = {}
    for g, gpu in enumerate(plan["perGpu"]):
        r = rows[(g, "output_full")]
        assert r["recorded"] is True
        assert r["planned"] == gpu["outputFullBytes"]
        expected = (
            gpu["outputResultFinalBytes"]
            + gpu["outputResultPartialBytes"]
            + gpu["outputMomentaBytes"]
            + wr_misc
        )
        wr_expected[g] = expected
        assert r["actual"] == expected, (
            f"gpu {g}: writeResult output_full actual={r['actual']} expected="
            f"{expected} (big={gpu['outputResultFinalBytes']}+"
            f"{gpu['outputResultPartialBytes']}+{gpu['outputMomentaBytes']}, "
            f"misc={wr_misc})"
        )
        assert r["actual"] <= r["planned"]

    # writeInterfResult resident: d_total/d_partial/d_intf/upcast by plan bytes;
    # peak is the high-water max of the two write paths.
    pairs = _interf_pairs(int(ana.getNVector()))
    assert pairs, "需要 >=2 个分波"
    pairs_arg = [[i, j] for i, j in pairs]
    out2 = tmp_path / "chunked_output_full_interf.root"
    ana.writeInterfResult(p, str(out2), pairs_arg)
    assert out2.exists() and out2.stat().st_size > 0
    rows2, _ = ledger_rows(ana)
    npairs = len(pairs)
    assert npairs <= npairs_max
    interf_misc = _write_interf_misc_actual(n_partials, npairs, n_amp)
    for g, gpu in enumerate(plan["perGpu"]):
        r = rows2[(g, "output_full")]
        assert r["recorded"] is True
        assert r["planned"] == gpu["outputFullBytes"]
        interf_expected = (
            gpu["outputInterfTotalBytes"]
            + gpu["outputInterfPartialBytes"]
            + gpu["outputInterfPairsBytes"]
            + gpu["outputInterfUpcastBytes"]
            + interf_misc
        )
        assert r["actual"] == max(wr_expected[g], interf_expected), (
            f"gpu {g}: output_full high-water {r['actual']} != "
            f"max(writeResult={wr_expected[g]}, writeInterf={interf_expected})"
        )
        assert r["actual"] <= r["planned"]


@pytest.mark.internal
def test_output_full_streaming_free_phsp_paths(
    tmp_path, monkeypatch, dev, fresh_analysis
):
    """free_phsp streaming：writeInterfResult 不分配全量缓冲（output_full 不更新）；
    writeResult 仍分配全量结果+四动量缓冲并按计划字节上报。"""
    require_internal_plan("需要 _fit_plan()/_memory_ledger() 内部诊断绑定")
    monkeypatch.setenv("CTPWA_WR_NO_ERR", "1")
    monkeypatch.setenv("CTPWA_WR_NO_INTEGRALS", "1")
    monkeypatch.delenv("CTPWA_WR_BATCH", raising=False)
    monkeypatch.delenv(FAIL_WRITE_RESULT_ENV, raising=False)
    monkeypatch.delenv(FAIL_WRITE_INTERF_ENV, raising=False)
    ana = fresh_analysis(FREE_PHSP_CONFIG)
    plan = fit_plan(ana)
    assert plan["streaming"] is True and plan["phspFreed"] is True
    n_partials = int(ana.getSLVectors().numel())
    n_amp = plan["nAmplitudes"]
    _assert_output_full_plan_fields(plan, n_partials)
    p = _params(ana, dev, seed=11)

    rows0, _ = ledger_rows(ana)
    for g in range(plan["nGpus"]):
        assert rows0[(g, "output_full")]["actual"] == 0

    # 1) streaming writeInterfResult: only OutputWorkspace chunk + batch_a;
    #    no full-size output buffers -> output_full stays 0.
    pairs = _interf_pairs(int(ana.getNVector()))
    assert pairs, "需要 >=2 个分波"
    pairs_arg = [[i, j] for i, j in pairs]
    interf0 = tmp_path / "free_phsp_interf_only.root"
    ana.writeInterfResult(p, str(interf0), pairs_arg)
    assert interf0.exists() and interf0.stat().st_size > 0
    rows_i0, _ = ledger_rows(ana)
    for g in range(plan["nGpus"]):
        r = rows_i0[(g, "output_full")]
        assert r["recorded"] is True
        assert r["actual"] == 0, (
            "streaming writeInterfResult must not allocate full-size buffers"
        )

    # 2) streaming writeResult: full result + momenta buffers are still
    #    allocated (by plan bytes, momenta = all samples × config particles).
    out = tmp_path / "free_phsp_write_full.root"
    ana.writeResult(p, str(out), 0)
    assert out.exists() and out.stat().st_size > 0
    rows_w, _ = ledger_rows(ana)
    wr_misc = _write_result_misc_actual(n_partials, n_amp)
    wr_expected = {}
    for g, gpu in enumerate(plan["perGpu"]):
        r = rows_w[(g, "output_full")]
        expected = (
            gpu["outputResultFinalBytes"]
            + gpu["outputResultPartialBytes"]
            + gpu["outputMomentaBytes"]
            + wr_misc
        )
        wr_expected[g] = expected
        assert r["actual"] == expected
        assert r["actual"] <= r["planned"]

    # 3) streaming writeInterfResult after writeResult: high-water unchanged
    #    (no full-size buffers allocated on the streaming path).
    interf1 = tmp_path / "free_phsp_interf_after.root"
    ana.writeInterfResult(p, str(interf1), pairs_arg)
    assert interf1.exists() and interf1.stat().st_size > 0
    rows_i1, _ = ledger_rows(ana)
    for g in range(plan["nGpus"]):
        r = rows_i1[(g, "output_full")]
        assert r["actual"] == wr_expected[g]
        assert r["actual"] <= r["planned"]
