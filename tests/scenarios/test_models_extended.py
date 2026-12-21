"""L3 场景：扩展模型回归（Interp 表线形 + 嵌套自由共振态 θ 导数）。

抓什么 bug：
  * Interp：无自由参数模型的表被静默丢弃（``computeNodeFactor`` 缺 Interp 分支）、
    解析器不读 ``options:`` 嵌套映射、以及 Interp(BW 表) 不能复现 BW 分波形状；
  * 嵌套共振态：父节点 BWR 的 ``q0`` 依赖自由子共振态质量，∂F/∂m_child 一阶/二阶
    整项丢失（θ 梯度 / θ-θ Hessian 与 FD 不一致）。

所需环境：后端通用（``dev``）；Interp 形状固定用例与 nested Hessian 需 uproot
（缺失时自动 skip）。nested 用 GENBOD 在 ``tmp_path_factory`` 现场生成 5 体样本，
不依赖仓库二进制数据；用例标 ``slow``。nested 使用内部 PhaseSpaceGenerator，标
``internal``。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

import ctpwa
from support.configs import read_config, replace_exact, write_config
from support.fd import compare_hessian
from support.params import make_params
from support.paths import DATA_DIR

SHAPE_TABLE = DATA_DIR / "interp_shape.dat"
FD_H = 1e-5
GRAD_RTOL = 2e-4  # V100 双卡 FD+跨卡规约实测 ~1.1e-4；修复前缺项误差 ~0.25

_TMPL = """Particles:
  Jpsi: {J: 1, P: -1, mass: 3.0969, tex: ['J/\\\\psi']}
  eta:  {J: 0, P: -1, mass: 0.5478, tex: ['\\\\eta']}
  Kp:   {J: 0, P: -1, mass: 0.4937, tex: ['K^{+}']}
  Km:   {J: 0, P: -1, mass: 0.4937, tex: ['K^{-}']}
Data:
  order: [Kp, Km, eta]
  data: [dat, "@DATA@/test_data.dat"]
  phsp: [dat, "@DATA@/test_phsp.dat"]
DecayChains:
  chain1:
    decay:
      - Jpsi: [eta, R_KK]
      - R_KK: [Kp, Km]
    R_KK:
      - [J: 1, P: -1]: [@RES@]
Resonances:
  @RES@:
@MODEL@
Plot:
  - name: m_KK
    expression: "M([Kp,Km])"
    bins: [100]
    ranges: [[0.5, 3.0]]
    display: ["M(K+K-)", "Events"]
"""


# ---------------------------------------------------------------------------
# Interp：表必须真正进入振幅、options 等价、形状与 BW 一致
# ---------------------------------------------------------------------------
def _interp_block(table, method="linear") -> str:
    return (
        "    J: 1\n    P: -1\n    model: Interp\n    parameters: []\n"
        f'    options:\n      file: "{table}"\n      method: {method}'
    )


def _bw_block(m0, g0) -> str:
    return f"    J: 1\n    P: -1\n    model: BW\n    parameters: [{m0}, {g0}]"


def _config_text(res: str, block: str) -> str:
    text = _TMPL
    text = replace_exact(text, "@DATA@", str(DATA_DIR), count=2)
    text = replace_exact(text, "@RES@", res, count=2)
    text = replace_exact(text, "@MODEL@", block)
    return text


def _write_cfg(path: Path, res: str, block: str) -> None:
    write_config(path, _config_text(res, block))


def _flat_table(src: Path, dst: Path):
    """同 x 网格、F≡1+0i 的基准表。"""
    with open(src) as fi, open(dst, "w") as fo:
        for line in fi:
            fo.write(f"{line.split()[0]} 1.0 0.0\n")


def _wave_hist(root_path):
    """取任一观测目录下第一个 h_ 分波直方图。

    旧版取 mass0_Kp_Km（legacy mass 直方图）；那套已删，分波形状现在写在 obs 目录里
    （<obs 名>/h_<分波名>），所以这里只按 "h_ 前缀" 找，不绑目录名。
    """
    uproot = pytest.importorskip("uproot")
    with uproot.open(root_path) as rf:
        key = None
        for k in rf.keys(recursive=True):
            parts = k.split("/")
            if len(parts) < 2:
                continue
            name = parts[-1].split(";")[0]
            if name.startswith("h_"):
                key = k
                break
        assert key is not None, f"{root_path}: 未找到 h_ 分波直方图"
        obj = rf[key]
        vals, edges = obj.to_numpy()
    return 0.5 * (edges[:-1] + edges[1:]), np.asarray(vals, dtype=float)


def test_interp_table_enters_amplitude(fresh_analysis, dev, tmp_path):
    """输入表必须是 bump 而非 F≡1：两表 NLL 必须显著不同。

    修复前两值完全相等（表被丢弃）；修复后实测 395.9 vs 1037.1。
    """
    flat = tmp_path / "flat.dat"
    _flat_table(SHAPE_TABLE, flat)
    cfg_shape = tmp_path / "shape.yml"
    _write_cfg(cfg_shape, "shape", _interp_block(SHAPE_TABLE))
    cfg_flat = tmp_path / "flat.yml"
    _write_cfg(cfg_flat, "shape", _interp_block(flat))

    ana_shape = fresh_analysis(str(cfg_shape))
    ana_flat = fresh_analysis(str(cfg_flat))
    n_shape = float(ana_shape.getNLL(make_params(ana_shape, dev)))
    n_flat = float(ana_flat.getNLL(make_params(ana_flat, dev)))
    assert abs(n_shape - n_flat) > 1.0, (
        f"Interp 表未进入振幅：shape NLL={n_shape} 与 flat NLL={n_flat} 相同"
        "（检查 computeNodeFactor 的 Interp 分支 / options 解析）"
    )


def test_interp_options_nested_and_direct_agree(fresh_analysis, dev, tmp_path):
    """嵌套 options:{file,method} 与直接 file: 两种写法必须等价（解析器回归）。"""
    nested = tmp_path / "nested.yml"
    _write_cfg(nested, "shape", _interp_block(SHAPE_TABLE))
    text = read_config(nested)
    text = replace_exact(text, "    options:\n      file:", "    file:")
    text = replace_exact(text, "      method: linear\n", "")
    direct = tmp_path / "direct.yml"
    write_config(direct, text)

    ana_nested = fresh_analysis(str(nested))
    ana_direct = fresh_analysis(str(direct))
    n_nested = float(ana_nested.getNLL(make_params(ana_nested, dev)))
    n_direct = float(ana_direct.getNLL(make_params(ana_direct, dev)))
    assert abs(n_nested - n_direct) < 1e-6


def test_interp_reproduces_bw_shape(fresh_analysis, dev, tmp_path):
    """形状固化：Interp 读 BW 表 必须复现 BW 模型的分波直方图。

    表 = ctpwa BW<T> 闭式 F(m) = (m0²−m² + i·m0·g0)/s（无 Bf、无 q/q0），
    在 [0.8, 2.8] GeV 上细采样。同一批事件、同一 J^P/SL、同一 v，
    两个物理等价的模型应给出逐 bin 相同的 h_<波>（实测 max|rel| ~1e-5）。

    旧 bug 下 Interp 被当 F≡1 → 与 BW 直方图相对差 O(1)，本测试必失败。
    """
    pytest.importorskip("uproot")
    m0, g0 = 1.6, 0.15
    m = np.linspace(0.8, 2.8, 2001)
    x = m0 * m0 - m * m
    y = m0 * g0
    s = x * x + y * y
    tab = tmp_path / "bw.dat"
    with open(tab, "w") as f:
        for mi, fr, fi in zip(m, x / s, y / s):
            f.write(f"{mi:.9f} {fr:.12e} {fi:.12e}\n")

    cfg_bw = tmp_path / "bw.yml"
    _write_cfg(cfg_bw, "res", _bw_block(m0, g0))
    cfg_ip = tmp_path / "ip.yml"
    _write_cfg(cfg_ip, "res", _interp_block(tab))

    out_bw, out_ip = tmp_path / "bw.root", tmp_path / "ip.root"
    ana_bw = fresh_analysis(str(cfg_bw))
    ana_ip = fresh_analysis(str(cfg_ip))
    ana_bw.writeResult(make_params(ana_bw, dev), str(out_bw))
    ana_ip.writeResult(make_params(ana_ip, dev), str(out_ip))

    c_bw, v_bw = _wave_hist(out_bw)
    c_ip, v_ip = _wave_hist(out_ip)
    assert np.allclose(c_bw, c_ip), "BW 与 Interp 的直方图轴不一致"
    assert v_bw.sum() > 0 and v_ip.sum() > 0

    # 归一化到相同总积分（去掉 writeResult 的整体归一化常数）后比形状
    n_bw = v_bw / v_bw.sum()
    n_ip = v_ip / v_ip.sum()
    mask = v_bw > 1e-3 * v_bw.max()          # 忽略近零 bin 的 float 噪声
    rel = np.abs(n_ip[mask] - n_bw[mask]) / n_bw[mask]
    assert rel.max() < 1e-3, (
        f"Interp(BW 表) 与 BW 模型直方图形状不一致：max|rel|={rel.max():.2e}"
        "（表未进入振幅 / 插值方法 / 越界外推）"
    )


# ---------------------------------------------------------------------------
# 嵌套自由共振态：θ 梯度 / Hessian 回归
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def nested_ana(tmp_path_factory):
    """用 GENBOD 现场生成 5 体样本 → 构造嵌套链 analysis（无需入库数据）。"""
    d = tmp_path_factory.mktemp("nested_free")
    text = read_config("nested_free.yml")
    text = replace_exact(
        text,
        'data: [dat, "./data/5body.dat"]',
        f'data: [dat, "{d}/data.dat"]',
    )
    text = replace_exact(
        text,
        'phsp: [dat, "./data/5body.dat"]',
        f'phsp: [dat, "{d}/phsp.dat"]',
    )
    cfg_path = d / "config.yml"
    write_config(cfg_path, text)

    # PhaseSpaceGenerator 只解析 Particles / Data.order / DecayChains，不读 data 文件
    gen = ctpwa._internal.PhaseSpaceGenerator(str(cfg_path))
    gen.write(gen.generate(300, seed=11), str(d / "data.dat"))
    gen.write(gen.generate(3000, seed=12), str(d / "phsp.dat"))
    ana = ctpwa.analysis(str(cfg_path))
    try:
        yield ana
    finally:
        try:
            ana.release()
        except Exception:  # noqa: BLE001 — 清理失败不掩盖结论
            pass


def _grad(ana, p):
    q = p.clone().requires_grad_(True)
    return torch.autograd.grad(ana.getNLL(q), q)[0].detach()


def _fd_scalar_grad(ana, p0, i, h=FD_H):
    pp, pm = p0.clone(), p0.clone()
    pp[i] += h
    pm[i] -= h
    return (float(ana.getNLL(pp)) - float(ana.getNLL(pm))) / (2 * h)


@pytest.mark.slow
@pytest.mark.internal
def test_theta_gradient_matches_fd(nested_ana, dev):
    """θ 分量（尤其嵌套子共振态的质量）解析梯度对中心差分。"""
    ana = nested_ana
    p0 = make_params(ana, dev)
    nv, nt = ana.getNVector(), ana.getNFreeTheta()
    assert nt >= 4, "nested_free 至少要有两个自由共振态"

    g = _grad(ana, p0)
    # 按 max|g| 归一（同 test_identical）：小分量在 GPU 上被 FD 噪声主导，
    # 逐分量相对误差会假报警；归一后对"整块梯度算错"依然灵敏（修复前 ~0.25）
    scale = float(g.abs().max().clamp_min(1e-6))
    worst, worst_i = 0.0, -1
    for i in range(2 * nv, 2 * nv + nt):
        fd = _fd_scalar_grad(ana, p0, i)
        d = abs(float(g[i]) - fd)
        if d > worst:
            worst, worst_i = d, i
    rel = worst / scale
    assert rel < GRAD_RTOL, (
        f"θ[{worst_i - 2 * nv}] AD={float(g[worst_i]):.8g} "
        f"FD={_fd_scalar_grad(ana, p0, worst_i):.8g} 归一化误差={rel:.2e}"
    )


@pytest.mark.slow
@pytest.mark.internal
def test_hessian_theta_block_matches_fd(nested_ana, dev):
    """θ-θ 块（拟合真正用到的部分）对有限差分。

    用 ``support.fd.compare_hessian``（带 FD 可靠性过滤，与 test_cpu_numerics 同口径）：
    修复前元素级相对差 ~90%（verdict=FAIL），修复后全部 judged 元 < 1e-2（verdict=PASS）。
    """
    ana = nested_ana
    p0 = make_params(ana, dev)
    nv, nt = ana.getNVector(), ana.getNFreeTheta()
    th0 = 2 * nv
    H = ana.getHessian(p0).detach().double().cpu().numpy()
    idxs = list(range(th0, th0 + nt))
    rep = compare_hessian(
        H[np.ix_(idxs, idxs)], lambda q: _grad(ana, q), p0, idxs
    )
    assert rep.verdict != "FAIL", rep.summary()
