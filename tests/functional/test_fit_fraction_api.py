"""功能层（functional）：fit fraction / efficiency 的 API、早退与权重输入合同。

抓什么 bug：
  * 缺 ``phsp_truth`` 时没有在 Tensor 检查之前早退，调用方探测份额反而被
    dtype/device 挡住；
  * ``getFitFractions`` / ``getEfficiency`` 的 Hessian 检查写死 CUDA，CPU 构建
    传原生 float64 Hessian 即抛 ``hessian_in must be float64 CUDA``；
  * ``getEfficiency(vector, hessian)`` 双参重载与单参结果不一致；
  * ``phsp_truth_weights`` 文件缺失/长度不符被静默当作 0 权重；ROOT truth
    （四动量 + weight 分支）与 DAT 权重输入不等价；
  * ``CTPWA_WR_NO_INTEGRALS=1`` 逃生舱失效（仍写原始矩阵或丢掉其它内容）；
  * Hessian 非正定（含仅 θ 块非正定）时仍写假误差矩阵；误差扫描污染内部 θ。

所需环境：后端通用（``dev``）；读 ROOT 的用例在缺 uproot 时自动 skip；输出写
``tmp_path``。使用 ``ctpwa._internal`` 的用例标 ``internal``。

矩阵/效率/归一化的物理过程断言（含 FD 误差对照、ROOT schema、多 LS 分波）在
``tests/scenarios/test_fit_fraction.py``；本文件只放 API/输入合同。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

import ctpwa
from support.configs import absolutize_data_paths, read_config, write_config
from support.params import coupling_from_params, make_params
from support.paths import CONFIGS_DIR
from support.root_io import matrix_errors


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _write_cfg(tmp_path, base, overrides, name):
    """复制 base.yml，替换 Data 段已有键 / 在 phsp_truth 后插入新键。

    数据相对路径同时改写为绝对路径，临时配置不依赖 cwd。
    """
    pending = dict(overrides)
    out = []
    for line in read_config(base).splitlines():
        key = None
        if line.startswith("  ") and ":" in line:
            key = line[2:].split(":", 1)[0].strip()
        if key in pending:
            out.append(f"  {key}: {pending.pop(key)}")
        else:
            out.append(line)
    if pending:                        # 新键挂在 phsp_truth 那一行后面
        idx = next(i for i, line in enumerate(out) if line.startswith("  phsp_truth:"))
        for k, v in pending.items():
            out.insert(idx + 1, f"  {k}: {v}")
    return write_config(Path(tmp_path) / name, absolutize_data_paths("\n".join(out) + "\n"))


def _params(ana, dev, seed=42):
    """在 CPU 生成统一参数再搬到后端设备（保证 CPU/CUDA 同参数点）。"""
    return make_params(ana, dev, seed=seed)


def _coupling(ana, params, dev):
    return coupling_from_params(ana, params, dev)


def _spd_hessian(nf, seed=0):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(nf, nf))
    return A @ A.T + nf * np.eye(nf)


def _full_hessian(ana, dev, seed=0):
    """SPD Hessian：耦合自由块与 θ 块联合（含耦合-θ 相关）。

    旧版把 θ 块留成单位阵且耦合-θ 块为 0，此时边际协方差 == 条件协方差，
    条件协方差的 bug 测不出来；这里用联合 SPD 随机块做回归。
    """
    n, n_theta = ana.getNVector(), ana.getNFreeTheta()
    free = [j for j in range(2 * n) if j not in (0, n)]
    free_all = free + [2 * n + k for k in range(n_theta)]
    H = np.eye(2 * n + n_theta)
    H[np.ix_(free_all, free_all)] = _spd_hessian(len(free_all), seed)
    return torch.tensor(H, dtype=torch.float64).to(dev)


# ---------------------------------------------------------------------------
# 早退 / 重载 / 后端原生 Hessian
# ---------------------------------------------------------------------------
def test_efficiency_missing_phsp_truth_returns_empty(fresh_analysis, dev):
    """simple.yml 无 phsp_truth → 返回空张量 [0,2]（不抛异常，调用方自然跳过）。"""
    ana = fresh_analysis("simple")
    eff = ana.getEfficiency(_coupling(ana, _params(ana, dev), dev))
    assert tuple(eff.shape) == (0, 2)


def test_efficiency_double_arg_overload(fresh_analysis, dev):
    """双参重载 (vector, hessian) 与单参结果一致（hessian 传空时等价）。"""
    ana = fresh_analysis("eff")
    cpl = _coupling(ana, _params(ana, dev, seed=7), dev)
    eff1 = ana.getEfficiency(cpl)
    eff2 = ana.getEfficiency(cpl, torch.empty(0, dtype=torch.float64, device=dev))
    assert torch.allclose(eff1, eff2, atol=1e-10)


def test_fit_fractions_accepts_backend_hessian(fresh_analysis, dev):
    """回归：hessian 检查必须走后端感知判断（CPU 构建传 CPU float64 Hessian 不能抛）。

    以前这里写死 `hessian_in.is_cuda()`，CPU 构建必抛
    "hessian_in must be float64 CUDA"。
    """
    ana = fresh_analysis("eff")
    params = _params(ana, dev)
    cpl = _coupling(ana, params, dev)
    H = ana.getHessian(params).double()          # 统一 Hessian (2n+θ)²
    ff = ana.getFitFractions(cpl, H)              # 内部取左上 [2n,2n] 耦合块
    assert ff.dtype == torch.float64
    assert ff.ndim == 2 and ff.shape[1] == 2 and ff.shape[0] >= 1
    center = ff[:, 0].double().cpu()
    assert abs(float(center.sum()) - 1.0) < 1e-5, center.tolist()
    assert torch.all(torch.isfinite(center))


def test_fit_fractions_missing_phsp_truth_early_return(fresh_analysis, dev):
    """回归：缺 phsp_truth 时早退必须在 Tensor 检查**之前**返回空。

    调用方探测"有没有份额"时不该被 dtype/device 挡住：这里故意传错误 dtype 的
    Hessian（float32）和非法的空 vector，仍应安静返回 [0,2] 而不是抛错。
    """
    ana = fresh_analysis("simple")               # simple.yml 无 phsp_truth
    bad_h = torch.zeros(4, 4, dtype=torch.float32, device=dev)
    v = torch.zeros(max(ana.getNVector(), 1), dtype=torch.complex128, device=dev)
    ff = ana.getFitFractions(v, bad_h)
    assert tuple(ff.shape) == (0, 2)
    eff = ana.getEfficiency(v, bad_h)
    assert tuple(eff.shape) == (0, 2)


# ---------------------------------------------------------------------------
# phsp_truth_weights 输入合同
# ---------------------------------------------------------------------------
def test_truth_weights_bad_file_raises(tmp_path, dev, fresh_analysis):
    """权重文件缺失或长度不符必须报错 —— 静默按 0 权重会把份额算成全 0。"""
    ana = fresh_analysis(str(_write_cfg(tmp_path, "eff", {
        "phsp_truth_weights": f'[dat, "{tmp_path / "missing_w.dat"}"]'},
        "eff_missing_w.yml")))
    with pytest.raises(RuntimeError):
        ana.getFitFractions(_coupling(ana, _params(ana, dev), dev))

    short = tmp_path / "short_w.dat"
    short.write_text("1\n2\n3\n")
    ana2 = fresh_analysis(str(_write_cfg(tmp_path, "eff", {
        "phsp_truth_weights": f'[dat, "{short}"]'}, "eff_short_w.yml")))
    with pytest.raises(RuntimeError):
        ana2.getEfficiency(_coupling(ana2, _params(ana2, dev), dev))


@pytest.mark.internal
def test_truth_weights_root_matches_dat(tmp_path, dev, monkeypatch, fresh_analysis):
    """ROOT truth（四动量 + weight 分支）⇔ 同一批事例的 DAT 版本。

    覆盖"用模型/生成器产生的 MC 直接当 PHSP MC"的完整链路:
    `PhaseSpaceGenerator.write(..., weights=w)` 写出的 "mc" 树同时带末态四动量
    分支与 weight 分支，config 的 phsp_truth / phsp_truth_weights 都指向它。
    批大小压到 700 → 2000 事例分 3 批，顺带回归 ROOT 路径的 offset 分批读取。
    """
    monkeypatch.setenv("CTPWA_TRUTH_BATCH", "700")
    gen = ctpwa._internal.PhaseSpaceGenerator(str(CONFIGS_DIR / "eff2.yml"))
    ev, w = gen.generateWeighted(2000, seed=7)

    root = tmp_path / "truth.root"
    gen.write(ev, str(root), w)          # tree "mc": 末态分支 + weight
    dat = tmp_path / "truth.dat"
    gen.write(ev, str(dat))              # 同一批事例，无权重
    wdat = tmp_path / "truth_w.dat"
    wdat.write_text("\n".join(f"{x:.17g}" for x in w.tolist()) + "\n")

    ana_root = fresh_analysis(str(_write_cfg(tmp_path, "eff2", {
        "phsp_truth": f'[ROOT, "{root}", "mc"]',
        "phsp_truth_weights": f'[ROOT, "{root}", "mc", "weight"]'}, "eff2_root.yml")))
    ana_dat = fresh_analysis(str(_write_cfg(tmp_path, "eff2", {
        "phsp_truth": f'[dat, "{dat}"]',
        "phsp_truth_weights": f'[dat, "{wdat}"]'}, "eff2_dat.yml")))

    pr, pd = _params(ana_root, dev, seed=13), _params(ana_dat, dev, seed=13)
    ffr = ana_root.getFitFractions(_coupling(ana_root, pr, dev))
    ffd = ana_dat.getFitFractions(_coupling(ana_dat, pd, dev))
    assert torch.allclose(ffr, ffd, rtol=1e-8, atol=1e-12), (ffr, ffd)


# ---------------------------------------------------------------------------
# 写出逃生舱：跳过原始矩阵
# ---------------------------------------------------------------------------
def test_write_result_skips_raw_matrices_via_env(tmp_path, dev, monkeypatch, fresh_analysis):
    """CTPWA_WR_NO_INTEGRALS=1: 跳过两张原始矩阵，只留旧的归一化 interference。

    大样本时 writeResult 默认会多扫一遍 phsp/phsp_truth；这个开关是逃生舱，
    保证旧行为仍然可用（不给用户制造"必须重算全样本"的硬约束）。
    """
    uproot = pytest.importorskip("uproot")
    monkeypatch.setenv("CTPWA_WR_NO_INTEGRALS", "1")
    ana = fresh_analysis("eff2")
    params = _params(ana, dev)
    out = tmp_path / "no_raw.root"
    ana.writeResult(params, str(out), 0)
    with uproot.open(out) as f:
        keys = {k.split(";")[0] for k in f.keys()}
    assert "interference_rec" not in keys
    assert "interference_gen" not in keys
    assert "integrals" not in keys
    assert "legends" in keys            # 其余内容照写


# ---------------------------------------------------------------------------
# 误差矩阵：非正定 Hessian 早退与 θ 状态不被污染
# ---------------------------------------------------------------------------
def test_non_pd_hessian_returns_empty(fresh_analysis, dev):
    """Hessian 非正定 → 误差矩阵为空（不糊一个假误差）。"""
    pytest.importorskip("uproot")
    ana = fresh_analysis("eff2")
    p = _params(ana, dev)
    n, n_theta = ana.getNVector(), ana.getNFreeTheta()
    H = -torch.eye(2 * n + n_theta, dtype=torch.float64, device=dev)   # 明显非正定
    err_rec, err_gen = matrix_errors(ana, p, H)
    assert err_rec.numel() == 0 and err_gen.numel() == 0


def test_theta_only_non_pd_hessian_returns_empty(fresh_analysis, dev):
    """完整联合块非正定时，即使 H_cc 为正也不能写误差。"""
    pytest.importorskip("uproot")
    ana = fresh_analysis("eff2")
    p = _params(ana, dev)
    n, n_theta = ana.getNVector(), ana.getNFreeTheta()
    assert n_theta > 0
    H = torch.eye(2 * n + n_theta, dtype=torch.float64, device=dev) * 100.0
    H[2 * n:, 2 * n:] = -torch.eye(n_theta, dtype=torch.float64, device=dev) * 100.0
    err_rec, err_gen = matrix_errors(ana, p, H)
    assert err_rec.numel() == 0 and err_gen.numel() == 0


def test_errors_do_not_leave_theta_perturbed(fresh_analysis, dev):
    """误差扫描后，内部当前 θ 必须仍是非初值的拟合 θ。"""
    pytest.importorskip("uproot")
    ana = fresh_analysis("eff2")
    p = _params(ana, dev, seed=23)
    H = _full_hessian(ana, dev, seed=5)
    n, n_theta = ana.getNVector(), ana.getNFreeTheta()
    assert n_theta > 0
    p[2 * n:] *= 1.10
    cpl = _coupling(ana, p, dev)
    ana.reCalcAmp(p[2 * n:].contiguous())

    # getFitFractions 使用 analysis 内部当前 θ，不会像 ROOT helper 那样
    # 从配置初值重建 unified params，因此能真正观察状态是否被污染。
    before = ana.getFitFractions(cpl, H)[:, 0].clone()
    matrix_errors(ana, p, H)
    after = ana.getFitFractions(cpl, H)[:, 0]

    assert torch.allclose(before, after, rtol=1e-8, atol=1e-9), (
        (before - after).abs().max().item())
