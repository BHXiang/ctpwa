"""功能层（functional）：写出路径的故障注入与错误恢复（PR 级健壮性）。

抓什么 bug（写出失败不能污染 analysis / 不能留下坏 ROOT 文件 / 不能泄漏设备分配）：

  * ``writeResult`` 的坏 Hessian dtype/shape 必须在修改状态/打开文件前失败；
    writer 阶段失败（输出目录不存在）后状态必须一致地停在**请求的 θ**（不能
    半新半旧），且不留下 partial 文件；随后用合法路径重试必须恢复。
  * ``writeInterfResult`` 的坏 pair/params 校验与 writer 失败同样要可恢复；
  * 计算阶段异常安全（``CTPWA_TEST_FAIL_WRITE_INTERF/RESULT=<stage>`` 注入
    ``std::runtime_error``）：异常不得泄漏设备缓冲（``_alloc_ledger`` live 归零/
    不增长）、不得留下 partial ROOT、状态一致，清掉注入后重试与正常路径同口径；
  * 边界输入：空 truth 写 rec 并跳过 gen；空 phsp 跳过 rec_err 但 gen 正常；
    ``release()`` 幂等且 ``isValid()`` 置假。

来源（拆分/合并）：
  * ``tests/test_write_result_robustness.py`` 的 5 个 CPU 用例（3 个双卡用例归
    HARDWARE 任务 ``tests/hardware/multigpu/test_write_restore.py``，不在此文件）；
  * ``tests/test_m2_write_interf.py`` 的 5 个快速异常恢复/故障注入用例（行为/账本
    对账在 ``tests/scenarios/test_write_state.py``，3 个静态源审在
    ``tests/contracts/test_write_state_static.py``）。

所需环境：后端通用（``dev``）；执行故障注入的用例使用内部 ``_alloc_ledger``
（标 ``internal``）；输出/派生配置一律 ``tmp_path``；ROOT 读取统一走
``support.root_io``（uproot 缺失自动 skip）；env 用 ``monkeypatch``，每例前后
清理计划/注入 env 并关闭台账。
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pytest
import torch

import ctpwa
from support.configs import derive_config, read_config
from support.ledger import alloc_ledger, ledger_disable, ledger_reset
from support.params import coupling_from_params, make_params
from support.paths import DATA_DIR
from support.root_io import read_root_matrices, read_saved_weight, root_keys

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
FF_ERR_RTOL = 1e-8 if ctpwa.backend() == "cpu" else 1e-6
FF_ERR_ATOL = 1e-11

FAIL_WRITE_INTERF_ENV = "CTPWA_TEST_FAIL_WRITE_INTERF"
FAIL_WRITE_RESULT_ENV = "CTPWA_TEST_FAIL_WRITE_RESULT"

_ORDER_RE = re.compile(r"^\s*order:\s*\[([^\]]+)\]", flags=re.M)
_PHSP_RE = re.compile(r'^\s*phsp:\s*\[\s*[^,\]]+\s*,\s*"([^"]+)"\s*\]', flags=re.M)

# 测试内会读写/注入的 env；autouse fixture 每例清理并关闭分配台账。
_ENV_VARS = (
    "CTPWA_WR_BATCH",
    "CTPWA_WR_NO_ERR",
    "CTPWA_WR_NO_INTEGRALS",
    "CTPWA_TRUTH_BATCH",
    FAIL_WRITE_INTERF_ENV,
    FAIL_WRITE_RESULT_ENV,
)


@pytest.fixture(autouse=True)
def _clean_env_and_ledger(monkeypatch):
    """清计划/注入相关 env；测试前关闭台账（避免其它模块遗留 enabled）；测试后关闭。"""
    for var in _ENV_VARS:
        monkeypatch.delenv(var, raising=False)
    ledger_disable()
    try:
        yield
    finally:
        ledger_disable()


# ---------------------------------------------------------------------------
# Helpers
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


def _assert_state_consistent(ana, p, cpl1, A_ref, ff_ref, nll_ref, label):
    _assert_tensor_close(ana.getPhspTensor(), A_ref, f"resident A {label}")
    _assert_ff_close(ana.getFitFractions(cpl1), ff_ref, f"FF {label}")
    _assert_nll_close(float(ana.getNLL(p)), nll_ref, f"NLL {label}")


def _interf_pairs(n_vec: int) -> list[tuple[int, int]]:
    return [(i, j) for i in range(n_vec) for j in range(i + 1, n_vec)]


# ---------------------------------------------------------------------------
# Shared reference state at theta1 / theta2（只读参考，模块级私有实例）
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def eff2_refs(dev, make_analysis):
    """Fresh consistent references for error recovery / exception-safety tests.

    The reference instance is private (``make_analysis(..., reuse=False)``) and
    every state-mutating test instance comes from ``fresh_analysis``.
    """
    ana = make_analysis(CONFIG, reuse=False)
    p1 = _params(ana, dev, seed=SEED, theta_scale=THETA_SCALE_1)
    p2 = _params(ana, dev, seed=SEED, theta_scale=THETA_SCALE_2)
    nv, nt = ana.getNVector(), ana.getNFreeTheta()
    n_params = 2 * nv + nt
    assert nt > 0, f"{CONFIG} 参考点需要 free θ（当前 nTheta={nt}）"
    assert p1.numel() == p2.numel() == n_params
    t1 = p1[2 * nv :].contiguous()
    t2 = p2[2 * nv :].contiguous()
    cpl1 = _coupling(ana, p1, dev)

    refs = {"p1": p1, "p2": p2, "t1": t1, "t2": t2, "cpl1": cpl1}
    ana.reCalcAmp(t1)
    refs["A1"] = ana.getPhspTensor().cpu().to(torch.complex128).clone()
    refs["ff1_full"] = ana.getFitFractions(cpl1).detach().cpu().double().clone()
    refs["nll1"] = float(ana.getNLL(p1))
    H1_dev = ana.getHessian(p1)
    refs["H1_dev"] = H1_dev.detach().clone()
    refs["H1"] = H1_dev.detach().cpu().double().clone()

    ana.reCalcAmp(t2)
    refs["A2"] = ana.getPhspTensor().cpu().to(torch.complex128).clone()
    refs["ff2_full"] = ana.getFitFractions(cpl1).detach().cpu().double().clone()
    refs["nll2"] = float(ana.getNLL(p2))
    H2_dev = ana.getHessian(p2)
    refs["H2_dev"] = H2_dev.detach().clone()
    refs["H2"] = H2_dev.detach().cpu().double().clone()

    assert refs["A1"].shape == refs["A2"].shape
    assert refs["H1"].shape == refs["H2"].shape == (n_params, n_params)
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
# 1) Boundary inputs: bad Hessian / empty truth / empty phsp / release
# ---------------------------------------------------------------------------
def test_bad_hessian_then_recover(tmp_path, fresh_analysis, dev):
    """坏 Hessian dtype 在 computeMatrixErrors 抛错后不能污染状态/留下坏文件。"""
    pytest.importorskip("uproot")
    ana = fresh_analysis(CONFIG)
    p = make_params(ana, dev)
    n, nt = ana.getNVector(), ana.getNFreeTheta()
    N = 2 * n + nt
    assert N == p.numel()
    nll0 = float(ana.getNLL(p))

    # 错误 dtype：writeResult 已经写了矩阵后才在 computeMatrixErrors 抛错。
    # root_guard 必须关闭文件，且 analysis 的 NLL/后续 writeResult 仍可用。
    bad = torch.eye(N, dtype=torch.float32, device=dev)
    with pytest.raises(RuntimeError):
        ana.writeResult(p, str(tmp_path / "bad.root"), 0, [], bad)

    assert np.isfinite(float(ana.getNLL(p)))
    assert abs(float(ana.getNLL(p)) - nll0) < 1e-9

    good = torch.eye(N, dtype=torch.float64, device=dev) * 1e2
    out = tmp_path / "good.root"
    ana.writeResult(p, str(out), 0, [], good)
    keys = root_keys(out)
    assert {"interference_rec", "interference_rec_err", "integrals"} <= keys
    assert np.isfinite(float(ana.getNLL(p)))


def test_wrong_hessian_shape_then_recover(tmp_path, fresh_analysis, dev):
    """错 Hessian shape 被拒绝后，同一实例仍能正常写出。"""
    pytest.importorskip("uproot")
    ana = fresh_analysis(CONFIG)
    p = make_params(ana, dev)
    n, nt = ana.getNVector(), ana.getNFreeTheta()
    N = 2 * n + nt
    assert N == p.numel()
    bad = torch.eye(N - 1, dtype=torch.float64, device=dev)
    with pytest.raises(RuntimeError):
        ana.writeResult(p, str(tmp_path / "badshape.root"), 0, [], bad)

    out = tmp_path / "ok.root"
    ana.writeResult(p, str(out), 0)
    assert "interference_rec" in root_keys(out)


def test_empty_truth_writes_rec_and_skips_gen(tmp_path, fresh_analysis, dev):
    """空 truth 是可用 rec 结果，不应让整个 writeResult 失败。"""
    pytest.importorskip("uproot")
    empty = tmp_path / "empty.dat"
    empty.write_text("")
    cfg = derive_config(
        tmp_path,
        CONFIG,
        name="empty_truth.yml",
        replacements=[
            (
                '  phsp_truth: [dat, "./data/test_phsp.dat"]',
                f'  phsp_truth: [dat, "{empty}"]',
            )
        ],
    )
    ana = fresh_analysis(str(cfg))
    p = make_params(ana, dev)
    H = torch.eye(p.numel(), dtype=torch.float64, device=dev) * 100.0
    out = tmp_path / "empty_truth.root"
    ana.writeResult(p, str(out), 0, [], H)

    keys = root_keys(out)
    mats = read_root_matrices(out)
    meta = mats["integrals"]
    assert {"interference_rec", "interference_rec_err", "integrals"} <= keys
    assert "interference_gen" not in keys and "interference_gen_err" not in keys
    assert float(meta["N_gen"]) == 0.0 and float(meta["W_gen"]) == 0.0
    assert torch.isfinite(ana.getNLL(p))

    # 空 truth 对份额/效率也必须与"缺 phsp_truth"一致返回空，而不是 FF=0。
    cpl = _coupling(ana, p, dev)
    assert tuple(ana.getFitFractions(cpl).shape) == (0, 2)
    assert tuple(ana.getEfficiency(cpl).shape) == (0, 2)


def test_empty_phsp_skips_rec_errors(tmp_path, fresh_analysis, dev):
    """空 phsp：没有 rec 矩阵，就不该写 rec_err；gen 侧仍可正常写。"""
    pytest.importorskip("uproot")
    empty = tmp_path / "empty_phsp.dat"
    empty.write_text("")
    cfg = derive_config(
        tmp_path,
        CONFIG,
        name="empty_phsp.yml",
        replacements=[
            (
                '  phsp: [dat, "./data/test_phsp.dat"]',
                f'  phsp: [dat, "{empty}"]',
            )
        ],
    )
    ana = fresh_analysis(str(cfg))
    p = make_params(ana, dev)
    H = torch.eye(p.numel(), dtype=torch.float64, device=dev) * 100.0
    out = tmp_path / "empty_phsp.root"
    ana.writeResult(p, str(out), 0, [], H)

    keys = root_keys(out)
    assert "interference_rec" not in keys
    assert "interference_rec_err" not in keys
    assert "interference_gen" in keys
    assert "interference_gen_err" in keys


def test_release_is_idempotent_and_marks_invalid(fresh_analysis):
    """release() 幂等；释放后 isValid() 为假；析构/teardown 再释放也安全。"""
    ana = fresh_analysis(CONFIG)
    ana.release()
    assert not ana.isValid()
    ana.release()  # 重复释放也必须安全，析构时还会再走一次


# ---------------------------------------------------------------------------
# 2) writeInterfResult / writeResult error recovery（来自 m2_write_interf）
# ---------------------------------------------------------------------------
def test_write_interf_result_errors_then_recover(tmp_path, eff2_refs, fresh_analysis):
    """writeInterfResult validates before state/file changes; failures are recoverable."""
    pytest.importorskip("uproot")
    refs = eff2_refs
    p1, p2 = refs["p1"], refs["p2"]
    cpl1 = refs["cpl1"]

    ana = fresh_analysis(CONFIG)
    # Start from a synchronized theta1 state.
    ana.getNLL(p1)
    ana.getHessian(p1)

    # (a) Invalid pairs: rejected during validation, state stays at theta1.
    for bad_pairs in ([], [[0, 0]], [[0, 5]], [[0]]):
        with pytest.raises((RuntimeError, ValueError)):
            ana.writeInterfResult(
                p1, str(tmp_path / "bad_pairs.root"), bad_pairs
            )
        _assert_tensor_close(
            ana.getPhspTensor(), refs["A1"], f"A after bad pairs {bad_pairs}"
        )

    # (b) Invalid params dtype/size: rejected before ensure; theta1 state intact.
    with pytest.raises((RuntimeError, ValueError)):
        ana.writeInterfResult(p2.to(torch.float32), str(tmp_path / "bad_dtype.root"), [[0, 1]])
    with pytest.raises((RuntimeError, ValueError)):
        ana.writeInterfResult(p2[:-1], str(tmp_path / "bad_size.root"), [[0, 1]])
    _assert_tensor_close(
        ana.getPhspTensor(), refs["A1"], "A after bad writeInterfResult params"
    )
    _assert_ff_close(
        ana.getFitFractions(cpl1),
        refs["ff1_full"],
        "FF after bad writeInterfResult params (state stayed theta1)",
    )

    # (c) Writer-stage failure: valid params p2 -> A/Gram synchronized to theta2,
    # then RootResultWriter fails to open the missing directory.  State must be
    # consistently at theta2 (not half theta1/theta2), with no partial file.
    missing = tmp_path / "missing_dir" / "wi.root"
    with pytest.raises((RuntimeError, OSError)):
        ana.writeInterfResult(p2, str(missing), [[0, 1]])
    assert not missing.exists(), "failed writeInterfResult must not leave a partial file"
    _assert_tensor_close(ana.getPhspTensor(), refs["A2"], "A after writeInterfResult writer failure")
    _assert_ff_close(
        ana.getFitFractions(cpl1),
        refs["ff2_full"],
        "FF after writeInterfResult writer failure (consistent at theta2, fresh Gram)",
    )
    _assert_nll_close(
        float(ana.getNLL(p2)),
        refs["nll2"],
        "NLL(theta2) after writeInterfResult writer failure",
    )

    # Recovery: same call to a valid path succeeds.
    good = tmp_path / "wi_recovered.root"
    ana.writeInterfResult(p2, str(good), [[0, 1]])
    assert good.exists() and good.stat().st_size > 0
    assert "saved_weight" in root_keys(good)
    _assert_tensor_close(ana.getPhspTensor(), refs["A2"], "A after writeInterfResult recovery")
    _assert_ff_close(
        ana.getFitFractions(cpl1),
        refs["ff2_full"],
        "FF after writeInterfResult recovery",
    )


def test_write_result_errors_then_recover(tmp_path, eff2_refs, dev, fresh_analysis):
    """Bad Hessian inputs fail before state change; a writer failure leaves consistent state."""
    pytest.importorskip("uproot")
    refs = eff2_refs
    p1, p2 = refs["p1"], refs["p2"]
    cpl1 = refs["cpl1"]
    N = p2.numel()
    assert refs["H2_dev"].shape == (N, N)

    ana = fresh_analysis(CONFIG)
    # Start from a synchronized theta2 state.
    ana.getNLL(p2)
    ana.getHessian(p2)

    # (0) Bad params dtype/size (valid Hessian): validation fails before state change.
    with pytest.raises((RuntimeError, ValueError)):
        ana.writeResult(p2.to(torch.float32), str(tmp_path / "bad_params_dtype.root"), 0, [], refs["H2_dev"])
    with pytest.raises((RuntimeError, ValueError)):
        ana.writeResult(p2[:-1], str(tmp_path / "bad_params_size.root"), 0, [], refs["H2_dev"])
    _assert_tensor_close(ana.getPhspTensor(), refs["A2"], "A after bad-params writeResult")
    _assert_ff_close(
        ana.getFitFractions(cpl1),
        refs["ff2_full"],
        "FF after bad-params writeResult (state stayed theta2)",
    )

    # (a) Bad Hessian dtype (valid params p2): validation fails before state change.
    bad_dtype = torch.eye(N, dtype=torch.float32, device=dev)
    with pytest.raises((RuntimeError, ValueError)):
        ana.writeResult(p2, str(tmp_path / "bad_dtype.root"), 0, [], bad_dtype)
    _assert_tensor_close(ana.getPhspTensor(), refs["A2"], "A after bad-H dtype failure")
    _assert_ff_close(
        ana.getFitFractions(cpl1),
        refs["ff2_full"],
        "FF after bad-H dtype failure (no stale/mixed state)",
    )
    _assert_nll_close(float(ana.getNLL(p2)), refs["nll2"], "NLL(theta2) after bad-H dtype failure")

    # (b) Bad Hessian shape while asking for a *different* theta (p1): must
    # fail validation before moving state to theta1.
    ana.getHessian(p2)
    ana.getNLL(p2)
    bad_shape = torch.eye(N - 1, dtype=torch.float64, device=dev)
    with pytest.raises((RuntimeError, ValueError)):
        ana.writeResult(p1, str(tmp_path / "bad_shape.root"), 0, [], bad_shape)
    _assert_tensor_close(ana.getPhspTensor(), refs["A2"], "A after bad-H shape failure")
    _assert_ff_close(
        ana.getFitFractions(cpl1),
        refs["ff2_full"],
        "FF after bad-H shape failure (state stayed at theta2)",
    )

    # (c) Writer-stage failure: valid inputs, missing output directory.  State
    # is synchronized to the requested theta1 before the writer is opened; the
    # failure must leave A/Gram/theta consistent at theta1 (not half new/old).
    ana.getHessian(p2)
    missing = tmp_path / "missing_dir" / "out.root"
    with pytest.raises((RuntimeError, OSError)):
        ana.writeResult(p1, str(missing), 0, [], refs["H1_dev"])
    assert not missing.exists(), "failed writer must not leave a partial output file"
    _assert_tensor_close(ana.getPhspTensor(), refs["A1"], "A after writer-stage failure")
    _assert_ff_close(
        ana.getFitFractions(cpl1),
        refs["ff1_full"],
        "FF after writer-stage failure (consistent at theta1)",
    )
    _assert_nll_close(float(ana.getNLL(p1)), refs["nll1"], "NLL(theta1) after writer-stage failure")

    # Recovery: the same write to a valid path succeeds and state stays at theta1.
    good = tmp_path / "recovered.root"
    ana.writeResult(p1, str(good), 0, [], refs["H1_dev"])
    assert good.exists() and good.stat().st_size > 0
    keys = root_keys(good)
    assert {"legends", "interference_rec", "interference_gen", "integrals"} <= keys
    _assert_tensor_close(ana.getPhspTensor(), refs["A1"], "A after recovery writeResult")
    _assert_ff_close(
        ana.getFitFractions(cpl1), refs["ff1_full"], "FF after recovery writeResult"
    )

    # And a subsequent theta2 write still works.
    good2 = tmp_path / "recovered_t2.root"
    ana.writeResult(p2, str(good2), 0, [], refs["H2_dev"])
    assert {"interference_rec", "interference_gen"} <= root_keys(good2)
    _assert_ff_close(
        ana.getFitFractions(cpl1), refs["ff2_full"], "FF after theta2 recovery writeResult"
    )


# ---------------------------------------------------------------------------
# 3) Compute-stage exception safety（故障注入；使用内部 _alloc_ledger）
# ---------------------------------------------------------------------------
@pytest.mark.internal
def test_write_interf_result_compute_failure_is_exception_safe(
    tmp_path, monkeypatch, eff2_refs, fresh_analysis
):
    """Injected compute-stage failures must not leak, must keep state consistent
    at params theta, and must be recoverable with the same output caliber."""
    pytest.importorskip("uproot")
    refs = eff2_refs
    p2 = refs["p2"]
    cpl1 = refs["cpl1"]

    monkeypatch.delenv(FAIL_WRITE_INTERF_ENV, raising=False)
    ana = fresh_analysis(CONFIG)
    # State at theta2; warm every lazily-created cache/workspace first so the
    # ledger measures only the failing call's own allocations.
    ana.getNLL(p2)
    ana.getHessian(p2)
    A2 = ana.getPhspTensor().detach().cpu().to(torch.complex128).clone()
    ff2 = ana.getFitFractions(cpl1).detach().cpu().double().clone()
    nll2 = float(ana.getNLL(p2))

    warm = tmp_path / "wi_warm.root"
    ana.writeInterfResult(p2, str(warm), [[0, 1]])
    wr_path = tmp_path / "wr_ref.root"
    ana.writeResult(p2, str(wr_path), 1, [], refs["H2_dev"])
    wr = read_saved_weight(wr_path)

    for stage in ("after_buffers", "before_writer"):
        ledger_reset()   # reset + enable
        monkeypatch.setenv(FAIL_WRITE_INTERF_ENV, stage)
        bad = tmp_path / f"wi_fail_{stage}.root"
        with pytest.raises(RuntimeError, match=FAIL_WRITE_INTERF_ENV):
            ana.writeInterfResult(p2, str(bad), [[0, 1]])
        live = alloc_ledger()["live_count"]
        assert live == 0, (
            f"writeInterfResult failure at {stage!r} leaked device allocations "
            f"(live_count={live})"
        )
        assert not bad.exists(), (
            f"writeInterfResult failure at {stage!r} left a partial ROOT file"
        )
        _assert_state_consistent(
            ana, p2, cpl1, A2, ff2, nll2, f"after writeInterfResult {stage} failure"
        )

    # Clear injection and retry the same call: succeeds with same caliber.
    monkeypatch.delenv(FAIL_WRITE_INTERF_ENV)
    ledger_reset()
    good = tmp_path / "wi_recovered.root"
    ana.writeInterfResult(p2, str(good), [[0, 1]])
    live = alloc_ledger()["live_count"]
    assert live == 0, f"successful writeInterfResult leaked device allocations (live={live})"
    _assert_state_consistent(ana, p2, cpl1, A2, ff2, nll2, "after writeInterfResult recovery")

    n_vec = ana.getNVector()
    pairs = _interf_pairs(n_vec)
    assert pairs, "writeInterfResult 需要 >=2 个分波"
    wi = read_saved_weight(good)
    n_phsp = _config_phsp_events(CONFIG)
    assert wi["totalweight"].shape == wr["totalweight"].shape == (n_phsp,)
    np.testing.assert_allclose(
        wi["totalweight"], wr["totalweight"], rtol=1e-10, atol=1e-12
    )
    interf_total = 0.0
    for i, j in pairs:
        key = f"interf_{i}_{j}"
        assert key in wi, f"missing {key} branch: {wi['branches']}"
        interf = wi[key]
        assert np.isfinite(interf).all()
        interf_total = interf_total + interf
    assert len(wi["weights"]) == len(wr["weights"]) == n_vec
    for arr in wi["weights"].values():
        assert any(
            np.allclose(arr, ref, rtol=1e-10, atol=1e-12)
            for ref in wr["weights"].values()
        ), "recovered writeInterfResult weight branch does not match writeResult"
    np.testing.assert_allclose(
        wi["totalweight"], sum(wi["weights"].values()) + interf_total,
        rtol=1e-8, atol=1e-10,
    )

    # Reading the recovered file must not have altered the state.
    _assert_state_consistent(ana, p2, cpl1, A2, ff2, nll2, "after reading recovered file")


@pytest.mark.internal
def test_write_interf_result_streaming_failure_is_exception_safe(
    tmp_path, monkeypatch, dev, fresh_analysis
):
    """Streaming (phsp_freed) path: injected failures in per-GPU allocation,
    chunk evaluation and pre-writer stages are leak-free and recoverable."""
    pytest.importorskip("uproot")
    monkeypatch.delenv(FAIL_WRITE_INTERF_ENV, raising=False)
    ana = fresh_analysis(FREE_PHSP_CONFIG)
    p = _params(ana, dev, seed=11)   # free_phsp has no free theta
    nll0 = float(ana.getNLL(p))
    data_before = ana.getDataTensor().detach().cpu().clone()
    bkg_before = ana.getBkgTensor().detach().cpu().clone()
    with pytest.raises(RuntimeError):
        ana.getPhspTensor()

    # 台账从 warm 之前开启并持续跟踪（不 reset）：这样 warm 建立的持久缓冲
    # 计入 baseline，失败调用中既有持久缓冲的 free+realloc 不会造成假的 live
    # 增长；若失败路径残留任何临时/部分分配，live_count/live_bytes 会相对
    # 调用前增长，从而被严格抓住。
    ledger_reset()
    warm = tmp_path / "wi_stream_warm.root"
    ana.writeInterfResult(p, str(warm), [[0, 1]])
    warm_sw = read_saved_weight(warm)

    def _check_state(label):
        _assert_nll_close(float(ana.getNLL(p)), nll0, f"NLL {label}")
        _assert_tensor_close(ana.getDataTensor(), data_before, f"data A {label}")
        _assert_tensor_close(ana.getBkgTensor(), bkg_before, f"bkg A {label}")
        with pytest.raises(RuntimeError):
            ana.getPhspTensor()

    for stage in ("after_buffers", "in_stream_chunk", "before_writer"):
        before = alloc_ledger()
        monkeypatch.setenv(FAIL_WRITE_INTERF_ENV, stage)
        bad = tmp_path / f"wi_stream_fail_{stage}.root"
        with pytest.raises(RuntimeError, match=FAIL_WRITE_INTERF_ENV):
            ana.writeInterfResult(p, str(bad), [[0, 1]])
        after = alloc_ledger()
        assert (after["live_count"], after["live_bytes"]) == (
            before["live_count"], before["live_bytes"]
        ), (
            f"streaming writeInterfResult failure at {stage!r} leaked device "
            f"allocations (live_count/live_bytes {before['live_count']}/"
            f"{before['live_bytes']} -> {after['live_count']}/"
            f"{after['live_bytes']})"
        )
        assert not bad.exists(), f"failed streaming write left partial file ({stage})"
        _check_state(f"after streaming writeInterfResult {stage} failure")

    monkeypatch.delenv(FAIL_WRITE_INTERF_ENV)
    before = alloc_ledger()
    good = tmp_path / "wi_stream_recovered.root"
    ana.writeInterfResult(p, str(good), [[0, 1]])
    after = alloc_ledger()
    assert (after["live_count"], after["live_bytes"]) == (
        before["live_count"], before["live_bytes"]
    ), (
        f"successful streaming writeInterfResult changed live set "
        f"({before['live_count']}/{before['live_bytes']} -> "
        f"{after['live_count']}/{after['live_bytes']})"
    )
    _check_state("after streaming writeInterfResult recovery")

    n_vec = ana.getNVector()
    pairs = _interf_pairs(n_vec)
    assert pairs, "streaming writeInterfResult 需要 >=2 个分波"
    rec = read_saved_weight(good)
    n_phsp = _config_phsp_events(FREE_PHSP_CONFIG)
    assert rec["totalweight"].shape == warm_sw["totalweight"].shape == (n_phsp,)
    np.testing.assert_allclose(
        rec["totalweight"], warm_sw["totalweight"], rtol=1e-12, atol=1e-14
    )
    for i, j in pairs:
        key = f"interf_{i}_{j}"
        assert key in rec
        np.testing.assert_allclose(
            rec[key], warm_sw[key], rtol=1e-12, atol=1e-14
        )

    # release() 后不得有存活设备分配（teardown 还会再 release 一次，幂等）。
    ana.release()
    snap = alloc_ledger()
    assert (snap["live_count"], snap["live_bytes"]) == (0, 0), (
        f"release() 后仍有存活设备分配: live_count={snap['live_count']} "
        f"live_bytes={snap['live_bytes']}"
    )


@pytest.mark.internal
def test_write_result_compute_failure_is_exception_safe(
    tmp_path, monkeypatch, eff2_refs, fresh_analysis
):
    """ResultBuilder RAII: injected failures (after buffers / in GPU loop /
    before release / before writer) leak nothing and leave state consistent."""
    pytest.importorskip("uproot")
    refs = eff2_refs
    p2 = refs["p2"]
    cpl1 = refs["cpl1"]

    monkeypatch.delenv(FAIL_WRITE_RESULT_ENV, raising=False)
    ana = fresh_analysis(CONFIG)
    ana.getNLL(p2)
    ana.getHessian(p2)
    A2 = ana.getPhspTensor().detach().cpu().to(torch.complex128).clone()
    ff2 = ana.getFitFractions(cpl1).detach().cpu().double().clone()
    nll2 = float(ana.getNLL(p2))

    warm = tmp_path / "wr_warm.root"
    # 台账从 warm 之前开启并持续跟踪（不 reset）：warm 建立的持久缓冲计入
    # baseline；失败调用中既有持久缓冲的 free+realloc 净变化为 0，而残留的
    # 临时/部分分配会使 live_count/live_bytes 相对调用前增长。
    ledger_reset()
    ana.writeResult(p2, str(warm), 0, [], refs["H2_dev"])

    for stage in ("after_buffers", "in_gpu_loop", "before_release", "before_writer"):
        before = alloc_ledger()
        monkeypatch.setenv(FAIL_WRITE_RESULT_ENV, stage)
        bad = tmp_path / f"wr_fail_{stage}.root"
        with pytest.raises(RuntimeError, match=FAIL_WRITE_RESULT_ENV):
            ana.writeResult(p2, str(bad), 0, [], refs["H2_dev"])
        after = alloc_ledger()
        assert (after["live_count"], after["live_bytes"]) == (
            before["live_count"], before["live_bytes"]
        ), (
            f"writeResult failure at {stage!r} leaked device allocations "
            f"(live_count/live_bytes {before['live_count']}/"
            f"{before['live_bytes']} -> {after['live_count']}/"
            f"{after['live_bytes']})"
        )
        assert not bad.exists(), f"writeResult failure at {stage!r} left a partial file"
        _assert_state_consistent(
            ana, p2, cpl1, A2, ff2, nll2, f"after writeResult {stage} failure"
        )

    monkeypatch.delenv(FAIL_WRITE_RESULT_ENV)
    before = alloc_ledger()
    good = tmp_path / "wr_recovered.root"
    ana.writeResult(p2, str(good), 0, [], refs["H2_dev"])
    after = alloc_ledger()
    assert (after["live_count"], after["live_bytes"]) == (
        before["live_count"], before["live_bytes"]
    ), (
        f"successful writeResult changed live set "
        f"({before['live_count']}/{before['live_bytes']} -> "
        f"{after['live_count']}/{after['live_bytes']})"
    )
    keys = root_keys(good)
    assert {"legends", "interference_rec", "interference_gen", "integrals"} <= keys
    _assert_state_consistent(ana, p2, cpl1, A2, ff2, nll2, "after writeResult recovery")

    # release() 后不得有存活设备分配（teardown 还会再 release 一次，幂等）。
    ana.release()
    snap = alloc_ledger()
    assert (snap["live_count"], snap["live_bytes"]) == (0, 0), (
        f"release() 后仍有存活设备分配: live_count={snap['live_count']} "
        f"live_bytes={snap['live_bytes']}"
    )
