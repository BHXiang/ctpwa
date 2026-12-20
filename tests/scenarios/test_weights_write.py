"""权重写入回归：phsp_weights / data_weights 必须同源进入 NLL、梯度与 Hessian。

仅 CPU 后端构建运行（``cpu_only``）；CUDA 构建由 conftest 自动 skip。

用 hess_mult（4 体、nt=0、纯耦合、含 3 因子振幅）覆盖用户
J/psi→γ KsKs pi0pi0 的结构：
- ``test_phsp_weights_nll_grad_hessian``：旧 forward 的固定 θ 分支用
  `computePhspMeanSum`（无权重）算 phsp_factor，但 `d_phsp_matrix_` / d_P_vec
  用 w 加权 → NLL 与梯度/Hessian 非同一条函数；表现是 gradient vs FD 差 ~30%，
  Hessian vs FD 差 ~15%。
- ``test_data_weights_nll_grad_hessian``：data_weights + bkg_weights 的
  NLL/梯度/Hessian 必须同源（data 权重从一开始就同时进入 computeFactorNLL、
  data Hessian 和 N_eff；这里做回归保护）。
"""

from __future__ import annotations

import pytest
import torch

from support.configs import derive_config
from support.fd import analysis_grad_fn, analysis_hessian_block, compare_hessian
from support.params import make_params

pytestmark = pytest.mark.cpu_only

CPU = torch.device("cpu")
# CPU 后端梯度 kernel 仍用 atomicAdd 归约，并发/负载下自由坐标可偶发 ~1e-4 相对抖动
# （实测 hess_mult data_weights [5]: AD=123.764 vs FD=123.7306, rel=2.7e-4）。
# 本回归要抓的是"权重只进 NLL 不进梯度/Hessian"（旧 bug 误差 ~15–30%），
# 故与其它 CPU 梯度 FD 测试一致用 5e-3 相对容差；不放松 Hessian/同源结构断言。
GRAD_RTOL = 5e-3


def test_phsp_weights_nll_grad_hessian(tmp_path, fresh_analysis):
    """回归：phsp_weights 必须同时进入 NLL 归一化、梯度和 Hessian。"""
    wpath = tmp_path / "phspw.dat"
    wpath.write_text("".join("0.5\n" if i % 2 == 0 else "1.0\n"
                             for i in range(10000)))
    phsp_line = '  phsp: [dat, "./data/test_4body_phsp.dat"]'
    cfg = derive_config(
        tmp_path,
        "hess_mult",
        name="hess_mult_phspw.yml",
        replacements=[(phsp_line, phsp_line + f'\n  phsp_weights: [dat, "{wpath}"]')],
    )
    ana = fresh_analysis(str(cfg))
    p = make_params(ana, CPU)
    grad_fn = analysis_grad_fn(ana)
    g = grad_fn(p)
    for i in (1, 2, 5, 7, 8):
        h = 1e-5 * max(abs(float(p[i])), 1.0)
        pp, pm = p.clone(), p.clone()
        pp[i] += h
        pm[i] -= h
        fd = (float(ana.getNLL(pp)) - float(ana.getNLL(pm))) / (2 * h)
        rel = abs(float(g[i]) - fd) / max(abs(fd), 1e-8)
        assert rel < GRAD_RTOL, f"phsp_weights 梯度 [{i}]: AD={float(g[i]):.8g} FD={fd:.8g} rel={rel:.2e}"

    H, idxs = analysis_hessian_block(ana, p)
    rep = compare_hessian(H, grad_fn, p, idxs,
                          h_judge=1e-3, rtol=0.05)
    assert rep.verdict != "FAIL", rep.summary()


def test_data_weights_nll_grad_hessian(tmp_path, fresh_analysis):
    """data_weights + bkg_weights 的 NLL/梯度/Hessian 必须同源。"""
    wdata = tmp_path / "dataw.dat"
    wdata.write_text("".join("0.5\n" if i % 2 == 0 else "1.0\n"
                             for i in range(1000)))
    wbkg = tmp_path / "bkgw.dat"
    wbkg.write_text("0.8\n" * 300)
    data_line = '  data: [dat, "./data/test_4body_data.dat"]'
    bkg_line = '  bkg:  [dat, "./data/test_4body_sideband.dat"]'
    cfg = derive_config(
        tmp_path,
        "hess_mult",
        name="hess_mult_dataw.yml",
        replacements=[
            (data_line, data_line + f'\n  data_weights: [dat, "{wdata}"]'),
            (bkg_line, bkg_line + f'\n  bkg_weights: [dat, "{wbkg}"]'),
        ],
    )
    ana = fresh_analysis(str(cfg))
    p = make_params(ana, CPU)
    grad_fn = analysis_grad_fn(ana)
    g = grad_fn(p)
    for i in (1, 2, 5, 7, 8):
        h = 1e-5 * max(abs(float(p[i])), 1.0)
        pp, pm = p.clone(), p.clone()
        pp[i] += h
        pm[i] -= h
        fd = (float(ana.getNLL(pp)) - float(ana.getNLL(pm))) / (2 * h)
        rel = abs(float(g[i]) - fd) / max(abs(fd), 1e-8)
        assert rel < GRAD_RTOL, f"data_weights 梯度 [{i}]: AD={float(g[i]):.8g} FD={fd:.8g} rel={rel:.2e}"

    H, idxs = analysis_hessian_block(ana, p)
    rep = compare_hessian(H, grad_fn, p, idxs,
                          h_judge=1e-3, rtol=0.05)
    assert rep.verdict != "FAIL", rep.summary()
