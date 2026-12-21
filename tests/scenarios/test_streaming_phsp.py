"""L3 场景：``Constraints.free_phsp_amplitudes`` 流式 phsp 模式回归。

抓什么 bug：
  1. 流式（double 矩阵）与驻留（逐事例 computePhspMeanSum）的 NLL 不一致；
  2. 流式梯度与有限差分不一致；
  3. ``writeResult`` 在流式模式下按批重算 phsp 振幅，不能漏写/写空；
  4. 流式模式 phsp 不驻留，``getPhspTensor`` 必须明确报错；
  5. 有 free 参数时开关被忽略（保持驻留）；
  6. 流式 double Gram 忘记乘 ``sqrt(w/W_total)``（旧版 W_rec 大 N 倍、加权矩阵退化
     为无权重矩阵）——用驻留模式作独立参考逐值比较。

所需环境：后端通用（``dev``，CPU/CUDA 均可）；写 ROOT/读矩阵的用例需要 uproot。
输出一律写 ``tmp_path``，不写仓库。
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

import ctpwa
from support.configs import derive_config
from support.params import make_params
from support.paths import DATA_DIR
from support.root_io import read_root_matrices


def _tolerances():
    """原生 float .so 的 A 是 float32（复数 8B）；double .so 可更紧。"""
    is_float_build = int(ctpwa.build_info()["complex_bytes"]) == 8
    return {
        "W": 1e-5 if is_float_build else 1e-9,
        "M": 1e-5 if is_float_build else 1e-8,
        "NLL": 1e-5 if is_float_build else 1e-7,
    }


def _nll_at(ana, device, seed=42, n_points=4):
    """在几个随机参数点上计算 NLL（固定参考振幅约定同 make_params）。"""
    vals = []
    for i in range(n_points):
        params = make_params(ana, device, seed=seed + i)
        vals.append(ana.getNLL(params).item())
    return vals


# ---------------------------------------------------------------------------
# free_phsp 基础不变量
# ---------------------------------------------------------------------------
def test_free_phsp_nll_matches_baseline(fresh_analysis, dev):
    """流式（double 矩阵）与驻留（computePhspMeanSum）的 NLL 必须一致。"""
    ana_free = fresh_analysis("free_phsp")
    ana_base = fresh_analysis("free_phsp_off")
    # 两个 analysis 用同一批参数点（参数布局一致：单链单共振、无 theta）
    free_vals = _nll_at(ana_free, dev)
    base_vals = _nll_at(ana_base, dev)
    for i, (fv, bv) in enumerate(zip(free_vals, base_vals)):
        assert abs(fv - bv) < 1e-3, (
            f"点 {i}: 流式 NLL={fv:.8f} vs 驻留 NLL={bv:.8f}，偏差过大"
        )


def test_free_phsp_gradient_vs_fd(fresh_analysis, dev):
    """流式模式梯度 vs 有限差分（数值导数自洽性）。"""
    ana = fresh_analysis("free_phsp")
    params = make_params(ana, dev).requires_grad_(True)
    nll = ana.getNLL(params)
    grad_ad = torch.autograd.grad(nll, params)[0].detach().cpu().double()

    n_vec = ana.getNVector()
    p = params.detach().cpu().double()
    for i in range(p.numel()):
        if i == 0 or i == n_vec:  # 固定参考振幅 Re=1 / Im=0（约定不参与求导）
            continue
        h = max(abs(p[i].item()) * 1e-3, 5e-4)
        pp = p.clone()
        pm = p.clone()
        pp[i] += h
        pm[i] -= h
        fd = (
            ana.getNLL(pp.to(dev)).item() - ana.getNLL(pm.to(dev)).item()
        ) / (2 * h)
        rel = abs(grad_ad[i].item() - fd) / max(abs(grad_ad[i].item()), 1e-6)
        assert rel < 1e-2, (
            f"参数[{i}]: AD={grad_ad[i].item():.4e} FD={fd:.4e} rel={rel:.2e}"
        )


def test_free_phsp_write_result(fresh_analysis, dev, tmp_path):
    """流式模式 writeResult 按批重算 phsp 振幅，正常出文件。"""
    ana = fresh_analysis("free_phsp")
    params = make_params(ana, dev)
    out_file = tmp_path / "test_free_phsp_result.root"
    ana.writeResult(params, str(out_file), 0)
    assert out_file.exists(), "writeResult 未生成文件"
    assert out_file.stat().st_size > 0, "writeResult 输出为空文件"


def test_free_phsp_getPhspTensor_raises(fresh_analysis):
    """流式模式 phsp 振幅不驻留，getPhspTensor 必须明确报错。"""
    ana = fresh_analysis("free_phsp")
    with pytest.raises(RuntimeError):
        ana.getPhspTensor()


def test_free_phsp_flag_ignored_with_free_params(fresh_analysis, dev):
    """有 free 参数时开关被忽略（保持驻留）: getNLL 与 getPhspTensor 均正常。"""
    ana = fresh_analysis("free_phsp_ignored")
    params = make_params(ana, dev)
    nll = ana.getNLL(params)
    assert torch.isfinite(nll), "NLL 非有限"
    # phsp 驻留 → getPhspTensor 可用
    phsp = ana.getPhspTensor()
    assert phsp.numel() > 0


# ---------------------------------------------------------------------------
# free_phsp 流式矩阵回归（旧版 W_rec 大 N 倍 / 加权矩阵错）
# ---------------------------------------------------------------------------
def _read(path):
    """读 integrals(W_rec/N_rec) 与归一化 interference_rec（经 support.root_io）。"""
    mats = read_root_matrices(path)
    return {
        "N_rec": mats["integrals"]["N_rec"],
        "W_rec": mats["integrals"]["W_rec"],
        "rec": mats["rec"],
    }


def _weighted_configs(tmp_path):
    """复制 free_phsp(_off) 配置，加一串非平凡 phsp_weights。"""
    wpath = tmp_path / "phsp_w.dat"
    rng = np.random.default_rng(7)
    # test_phsp.dat 每行 4 列（单粒子），每个事例 3 行 → 权重按事例数给。
    n_events = np.loadtxt(DATA_DIR / "test_phsp.dat").shape[0] // 3
    w = 0.2 + rng.random(n_events) * 2.0
    np.savetxt(wpath, w)
    needle = '  phsp: [dat, "./data/test_phsp.dat"]'
    paths = {}
    for key in ("free_phsp", "free_phsp_off"):
        cfg = derive_config(
            tmp_path,
            key,
            name=f"{key}_w.yml",
            replacements=[(needle, needle + f'\n  phsp_weights: [dat, "{wpath}"]')],
        )
        paths[key] = str(cfg)
    return paths


def _run(ana, params, path):
    ana.writeResult(params, str(path), 0)
    return _read(path)


def test_free_phsp_matrix_matches_resident(fresh_analysis, dev, tmp_path):
    """流式与驻留：N_rec/W_rec/归一化 interference_rec/NLL 逐值一致。"""
    pytest.importorskip("uproot")
    free = fresh_analysis("free_phsp")
    base = fresh_analysis("free_phsp_off")
    p = make_params(base, dev)
    Rf = _run(free, p, tmp_path / "free.root")
    Rb = _run(base, p, tmp_path / "base.root")

    tol = _tolerances()
    assert Rb["N_rec"] == Rf["N_rec"]
    np.testing.assert_allclose(Rf["W_rec"], Rb["W_rec"], rtol=tol["W"])
    np.testing.assert_allclose(Rf["rec"], Rb["rec"], rtol=tol["M"], atol=1e-12)
    # 流式 double 矩阵 vs 驻留 float2-A 逐事例扫描：NLL 差在 float32 舍入量级
    #（~1e-9 相对），不是 1e-6 绝对。旧 bug 的偏差是 O(10)。
    assert abs(float(free.getNLL(p)) - float(base.getNLL(p))) \
        <= tol["NLL"] * max(1.0, abs(float(base.getNLL(p))))


def test_free_phsp_weighted_matrix_matches_resident(fresh_analysis, dev, tmp_path):
    """配置逐事例 phsp_weights 时，流式与驻留的加权矩阵/NLL 仍逐值一致。"""
    pytest.importorskip("uproot")
    paths = _weighted_configs(tmp_path)
    free = fresh_analysis(paths["free_phsp"])
    base = fresh_analysis(paths["free_phsp_off"])
    p = make_params(base, dev)
    Rf = _run(free, p, tmp_path / "free_w.root")
    Rb = _run(base, p, tmp_path / "base_w.root")

    tol = _tolerances()
    assert Rb["N_rec"] == Rf["N_rec"]
    np.testing.assert_allclose(Rf["W_rec"], Rb["W_rec"], rtol=tol["W"])
    np.testing.assert_allclose(Rf["rec"], Rb["rec"], rtol=tol["M"], atol=1e-11)
    assert abs(float(free.getNLL(p)) - float(base.getNLL(p))) \
        <= tol["NLL"] * max(1.0, abs(float(base.getNLL(p))))
