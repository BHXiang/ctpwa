"""L3 场景：θ（自由共振态参数）传播到真值/积分重算与 writeResult。

抓什么 bug：``computeFileBatchIntegrals`` 走 ``calculateAmplitudes`` 时从配置粒子对象
重建振幅，其中 m0/Γ0 是配置初值；``reCalcAmp(θ)`` 只改驻留振幅。修复前拿 θ 扰动
10%，``getFitFractionMatrix`` 变化 <1e-14（完全没反应）。

判据：重算路径给的矩阵必须等于**驻留振幅**重建出来的矩阵（驻留振幅由
``reComputeAmps`` 按 θ 更新，是同一 θ 下的独立实现）。

三个配置覆盖三种参数共享机制：
  * eff2              单链、无共享
  * with_trans        双链 + trans 约束 + 同名/共轭共振态广播
  * constraints_equal  Constraints.var_equal（ghost 槽）

所需环境：后端通用（``dev``）；读取 ROOT 干涉矩阵/验证 writeResult 需 uproot（缺失
自动 skip）。本模块按 config 共享 analysis 实例（减少重复 init），每个用例用完后
``reCalcAmp`` 复位到名义 θ；输出一律在 ``tmp_path`` 或临时目录。
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

import ctpwa
from support.paths import config_path
from support.root_io import fit_fraction_matrix, read_interference_matrix, resident_phsp_numpy

uproot = pytest.importorskip("uproot")


# ---------------------------------------------------------------------------
# 共享 analysis（module scope）+ 每用例 θ 复位
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def _analyses(dev):
    cache: dict[str, tuple] = {}

    def get(key: str):
        if key not in cache:
            ana = ctpwa.analysis(str(config_path(key)), 0)
            th0 = (
                ana.getFreeResParams()[0]
                .detach()
                .to(dtype=torch.float64, device=dev)
                .clone()
            )
            cache[key] = (ana, th0)
        return cache[key]

    yield get
    for ana, _ in cache.values():
        try:
            ana.release()
        except Exception:  # noqa: BLE001 — 清理失败不掩盖结论
            pass
    cache.clear()


@pytest.fixture
def eff2(_analyses):
    ana, th0 = _analyses("eff2")
    yield ana
    ana.reCalcAmp(th0)


@pytest.fixture
def with_trans_ana(_analyses):
    ana, th0 = _analyses("with_trans")
    yield ana
    ana.reCalcAmp(th0)


@pytest.fixture
def equal_ana(_analyses):
    ana, th0 = _analyses("constraints_equal")
    yield ana
    ana.reCalcAmp(th0)


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _coupling(ana, dev, seed=5):
    n = ana.getNVector()
    g = torch.Generator().manual_seed(seed)
    p = torch.zeros(n, dtype=torch.complex128)
    p[0] = 1.0
    if n > 1:
        p[1:] = (
            torch.rand(n - 1, generator=g, dtype=torch.float64) * 0.5
            + 1j * ((torch.rand(n - 1, generator=g, dtype=torch.float64) - 0.5) * 0.5)
        ).to(dev)
    return p.contiguous().to(dev)


def _matrix_from_resident(ana, cpl):
    """用驻留（device）振幅重建 Σw·(|A_i|², 2Re A_iA_j*)。"""
    nsl = ana.getSLVectors().tolist()
    off = np.concatenate([[0], np.cumsum(nsl)])
    A = resident_phsp_numpy(ana).reshape(-1, sum(nsl))
    v = ana.getExtendedVector(cpl).cpu().numpy().astype(np.complex128).reshape(-1)
    S = A * v
    parts = [S[:, off[i]:off[i + 1]].sum(1) for i in range(len(nsl))]
    M = np.zeros((len(nsl), len(nsl)))
    for i in range(len(nsl)):
        M[i, i] = float((abs(parts[i]) ** 2).sum())
        for j in range(i + 1, len(nsl)):
            M[i, j] = M[j, i] = float((2 * (parts[i] * parts[j].conj()).real).sum())
    return M


def _check(ana, dev, scales):
    cpl = _coupling(ana, dev)
    th0 = (
        ana.getFreeResParams()[0]
        .detach()
        .to(dtype=torch.float64, device=dev)
        .clone()
    )
    n, nθ = ana.getNVector(), ana.getNFreeTheta()
    assert nθ > 0, "该配置没有自由 θ，测不出问题"
    try:
        for scale in scales:
            theta = th0 * scale
            ana.reCalcAmp(theta)
            # 必须传完整 unified params。只传 cpl 会让测试 helper 从配置
            # 初值重建 θ，把这里的 scale 悄悄撤销，形成假绿。
            p = torch.zeros(2 * n + nθ, dtype=torch.float64, device=dev)
            p[:n], p[n:2 * n] = cpl.real.double(), cpl.imag.double()
            p[2 * n:] = theta
            M_api = fit_fraction_matrix(ana, p, sample="phsp").cpu().numpy()
            M_res = _matrix_from_resident(ana, cpl)
            rel = np.abs(M_api - M_res).max() / np.abs(M_res).max()
            assert rel < 1e-8, f"θ×{scale}: 重算路径与驻留振幅不一致 rel={rel:.2e}"
    finally:
        ana.reCalcAmp(th0)          # 复原，避免污染实例状态


def _unified(ana, dev, seed=5, scale=1.0):
    n, nθ = ana.getNVector(), ana.getNFreeTheta()
    cpl = _coupling(ana, dev, seed)
    p = torch.zeros(2 * n + nθ, dtype=torch.float64, device=dev)
    p[:n] = cpl.real.double()
    p[n:2 * n] = cpl.imag.double()
    if nθ:
        p[2 * n:] = ana.getFreeResParams()[0].detach().to(
            dtype=torch.float64, device=dev
        ) * scale
    return p


# ---------------------------------------------------------------------------
# tests
# ---------------------------------------------------------------------------
def test_theta_propagates_single_chain(eff2, dev):
    _check(eff2, dev, (1.0, 1.10, 1.30))


def test_theta_propagates_multichain_trans(with_trans_ana, dev):
    """双链 + trans：同名/共轭共振态的参数是广播的，绑定表要覆盖到伙伴。"""
    _check(with_trans_ana, dev, (1.0, 1.05, 1.20))


def test_theta_propagates_var_equal(equal_ana, dev):
    """var_equal ghost：r1_mass 与 r2_mass 共享一个 θ 槽，两个共振态都要被写。"""
    _check(equal_ana, dev, (1.0, 1.05, 1.20))


def test_fit_fractions_follow_theta(eff2, dev):
    """拟合分数必须随 θ 变（修复前恒等于初始 θ 的值）。"""
    ana = eff2
    cpl = _coupling(ana, dev, seed=11)
    th0 = (
        ana.getFreeResParams()[0]
        .detach()
        .to(dtype=torch.float64, device=dev)
        .clone()
    )
    try:
        ff0 = ana.getFitFractions(cpl)[:, 0].clone()
        ana.reCalcAmp(th0 * 1.30)
        ff1 = ana.getFitFractions(cpl)[:, 0].clone()
        assert not torch.allclose(ff0, ff1, rtol=1e-6, atol=1e-8), (ff0, ff1)

        # 与矩阵口径自洽：FF = diag(T)/Σ diag(T)（θ 用 reCalcAmp 之后的 1.30 倍）
        n_, nq_ = ana.getNVector(), ana.getNFreeTheta()
        pu = torch.zeros(2 * n_ + nq_, dtype=torch.float64, device=dev)
        pu[:n_] = cpl.real.double()
        pu[n_:2 * n_] = cpl.imag.double()
        if nq_:
            pu[2 * n_:] = (th0 * 1.30).double()
        M = fit_fraction_matrix(ana, pu).cpu().numpy()
        d = np.diag(M)
        assert np.allclose(ff1.cpu().numpy(), d / d.sum(), rtol=1e-8, atol=1e-10)
    finally:
        ana.reCalcAmp(th0)


def test_theta_from_nll_reaches_fractions(eff2, dev):
    """getNLL(params) 记录 θ：之后 getFitFractions 必须用这个 θ，而不是配置初值。"""
    ana = eff2
    n = ana.getNVector()
    cpl = _coupling(ana, dev, seed=13)
    p = _unified(ana, dev, seed=13)

    ff0 = ana.getFitFractions(cpl)[:, 0].clone()
    p2 = p.clone()
    p2[2 * n:] = p[2 * n:] * 1.3
    ana.getNLL(p2)                     # 只求值一次，副作用是记录 θ

    ff1 = ana.getFitFractions(cpl)[:, 0].clone()
    assert not torch.allclose(ff0, ff1, rtol=1e-6, atol=1e-8), (ff0, ff1)

    M = fit_fraction_matrix(ana, p2).cpu().numpy()      # 显式带上 p2 的 θ
    d = np.diag(M)
    assert np.allclose(ff1.cpu().numpy(), d / d.sum(), rtol=1e-8, atol=1e-10)


def test_write_result_raw_matrices_use_current_theta(eff2, dev, tmp_path):
    """writeResult 里的原始矩阵必须用传入 params 的 θ（不是配置初值）。"""
    ana = eff2
    n = ana.getNVector()
    p = _unified(ana, dev, seed=17, scale=1.25)
    cpl = torch.complex(p[:n], p[n:2 * n]).contiguous().to(dev)

    out = tmp_path / "theta_wr.root"
    ana.writeResult(p, str(out), 0)

    # ROOT 里是归一化表：M/W_rec（用 support.root_io 统一读取）。
    P = read_interference_matrix(out, "interference_rec")

    # 与驻留振幅重建一致（θ 生效的独立判据）
    P_res = _matrix_from_resident(ana, cpl)

    def _total(M):
        return M.diagonal().sum() + np.triu(M, 1).sum()

    np.testing.assert_allclose(P, P_res / _total(P_res), rtol=1e-10, atol=1e-10)
