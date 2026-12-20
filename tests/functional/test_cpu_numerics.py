"""CPU 后端数值正确性：梯度/Hessian 对有限差分、对称性与 bkg 符号回归。

仅 CPU 后端构建运行（``cpu_only``）；CUDA 构建由 conftest 自动 skip。

判据（与 doc/cpu-backend-plan.md 的验收口径一致）:
- 梯度 vs FD：θ 分量相对差 < 1e-6
- Hessian θ 块 vs FD：相对差 < 1e-6；矩阵对称到 1e-10·|H|max
- Hessian 整块 vs FD：support.fd.compare_hessian（显著 + 双 h 自洽过滤）
- bkg 权重回归：bkg_weights 放大后解析 Hessian 仍与 FD 一致

权重（phsp_weights / data_weights）对 NLL/梯度/Hessian 的端到端回归在
``tests/scenarios/test_weights_write.py``。
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from support.configs import derive_config
from support.fd import analysis_grad_fn, analysis_hessian_block, compare_hessian
from support.params import make_params

pytestmark = pytest.mark.cpu_only

CPU = torch.device("cpu")
FD_H = 1e-5


def _grad(ana, p):
    pp = p.clone().requires_grad_(True)
    return torch.autograd.grad(ana.getNLL(pp), pp)[0].detach()


def _fd_gradient_row(ana, p0, i, h=FD_H):
    """Hessian 的第 i 行：对解析梯度做中心差分 d(g)/dp_i。"""
    pp, pm = p0.clone(), p0.clone()
    pp[i] += h
    pm[i] -= h
    return (_grad(ana, pp) - _grad(ana, pm)) / (2.0 * h)


def _fd_scalar_grad(ana, p0, i, h=FD_H):
    """标量 NLL 对 p_i 的中心差分（与上面的 Hessian 行不同，别混用）。"""
    pp, pm = p0.clone(), p0.clone()
    pp[i] += h
    pm[i] -= h
    return (ana.getNLL(pp).item() - ana.getNLL(pm).item()) / (2.0 * h)


# ---------------------------------------------------------------- 梯度
@pytest.mark.parametrize("key", ["simple", "flatte", "gs"])
def test_gradient_matches_fd(fresh_analysis, key):
    """θ 分量的解析梯度对中心差分（v 分量信号低于 FD 噪声，不参与判定）。"""
    ana = fresh_analysis(key)
    p0 = make_params(ana, CPU)
    nv, nt = ana.getNVector(), ana.getNFreeTheta()
    if nt == 0:
        pytest.skip(f"{key} 无自由共振态参数")
    g = _grad(ana, p0)
    for i in range(2 * nv, 2 * nv + nt):
        fd = float(_fd_scalar_grad(ana, p0, i))
        ad = float(g[i])
        rel = abs(ad - fd) / max(abs(fd), 1e-8)
        assert rel < 1e-6, f"{key}[{i}]: AD={ad:.8g} FD={fd:.8g} rel={rel:.2e}"


# ---------------------------------------------------------------- Hessian
@pytest.mark.parametrize("key", ["simple", "flatte"])
def test_hessian_symmetric(fresh_analysis, key):
    ana = fresh_analysis(key)
    p = make_params(ana, CPU)
    H = ana.getHessian(p).double()
    scale = float(H.abs().max())
    assert float((H - H.T).abs().max()) <= 1e-10 * scale, f"{key}: Hessian 不对称"


@pytest.mark.parametrize("key", ["simple", "flatte", "hess_mult"])
def test_hessian_full_matches_fd(fresh_analysis, key):
    """整块 Hessian 对有限差分（用 support.fd 的显著性过滤）。

    为什么不能直接取 max|Δ|/max|H|：v 方向存在近乎零的模式（NLL 对 v 的整体
    标度不敏感），FD 在这些元上是纯噪声，直接比会被小分母放大成假失配。
    ``compare_hessian`` 只判定"显著且 FD 自洽"的元。

    hess_mult 是回归用例：它 n_amps 大且带耦合矩阵，曾因 ``axpyComplexKernel``
    被从 stride 循环改成"一线程一元素"而只更新前 64 个元素 → 梯度截断、
    Hessian 错，而 NLL 完全正常（只有这个用例抓得住）。
    """
    ana = fresh_analysis(key)
    p0 = make_params(ana, CPU)
    # 只比较自由坐标：解析 Hessian 在固定参考位 (0, nVec) 按约定为 0，而 FD 对
    # 规范方向的扰动没有物理意义（纯噪声，并发/负载下可被放大成假 FAIL）。
    H, idxs = analysis_hessian_block(ana, p0)
    grad_fn = analysis_grad_fn(ana)
    rep = compare_hessian(H, grad_fn, p0, idxs)
    assert rep.verdict != "FAIL", f"{key}: {rep.summary()}"
    if rep.verdict == "INCONCLUSIVE":
        pytest.skip(f"{key}: FD 无法判定（{rep.note}）")


@pytest.mark.parametrize("key", ["simple", "flatte"])
def test_hessian_theta_block_matches_fd(fresh_analysis, key):
    """θ-θ 块（拟合真正用到的部分）对有限差分。"""
    ana = fresh_analysis(key)
    p0 = make_params(ana, CPU)
    nv, nt = ana.getNVector(), ana.getNFreeTheta()
    if nt == 0:
        pytest.skip(f"{key} 无自由共振态参数")
    H = ana.getHessian(p0).double()
    n = len(p0)
    th0 = 2 * nv

    Hfd = torch.zeros((n, n), dtype=torch.float64)
    for i in range(n):
        Hfd[i] = _fd_gradient_row(ana, p0, i)

    ad = H[th0:, th0:]
    fd = Hfd[th0:, th0:]
    scale = float(fd.abs().max())
    rel = float((ad - fd).abs().max()) / max(scale, 1e-30)
    assert rel < 1e-6, f"{key}: Hessian θ 块 AD vs FD rel={rel:.2e}"


def test_hessian_shape(fresh_analysis):
    ana = fresh_analysis("simple")
    p = make_params(ana, CPU)
    n = len(p)
    assert tuple(ana.getHessian(p).shape) == (n, n)


# ---------------------------------------------------------------- 数值自洽
def test_hessian_eigenvalues_real(fresh_analysis):
    """Hessian 对称 → 特征值应为实数（用 eigvalsh 不报错即可）。"""
    ana = fresh_analysis("simple")
    H = ana.getHessian(make_params(ana, CPU)).double()
    w = torch.linalg.eigvalsh(H)
    assert w.numel() == H.shape[0]
    assert np.isfinite(w.numpy()).all()


def test_bkg_sign_in_coupling_hessian(tmp_path, fresh_analysis):
    """回归：bkg 在耦合变换二阶项里的符号。

    旧 `getHessian` 对 bkg 无条件 `axpy(-1)`：有 `bkg_weights` 时
    `d_neg_w=-w` 已翻一次符号，再乘 -1 → `Σ g_v·∂²v` 的 bkg 项整体反号；
    无权重时 kernel 用单位正权重，-1 反而正确。
    无 bkg 或 bkg 很小时 FD 测试看不出来；把 bkg 权重放大到 20 后，
    hess_mult（3 因子振幅 + 耦合变换）旧代码解析 Hessian 与 FD 的
    最大相对差 ~1.3，新代码 <1e-2。
    """
    # 300 个 bkg 事例（1200 行 / 4 粒子），权重 20 → bkg 项与 data 同量级
    wpath = tmp_path / "bkgw.dat"
    wpath.write_text("\n".join(["20.0"] * 300) + "\n")
    bkg_line = '  bkg:  [dat, "./data/test_4body_sideband.dat"]'
    cfg = derive_config(
        tmp_path,
        "hess_mult",
        name="hess_mult_bkgw.yml",
        replacements=[(bkg_line, bkg_line + f'\n  bkg_weights: [dat, "{wpath}"]')],
    )
    ana = fresh_analysis(str(cfg))
    p = make_params(ana, CPU)
    H, idxs = analysis_hessian_block(ana, p)
    rep = compare_hessian(
        H, analysis_grad_fn(ana), p, idxs,
        h_judge=1e-3, rtol=0.05)
    assert rep.verdict != "FAIL", rep.summary()
