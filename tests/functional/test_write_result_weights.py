"""功能层（functional）：writeResult 的权重合同（data_weights / phsp_weights）。

抓什么 bug：
  * 拟合 NLL/梯度/Hessian 用 data 权重，但 writeResult 的 hdata 固定传 nullptr，
    加权数据的图形仍是原始计数；
  * 旧的 mass/angle/dalitz 直方图仍被写出（应只写 1D/2D obs 目录）；
  * ``phsp_weights`` 只进 NLL 归一化、没进模型直方图与 ``saved_weight``：
    总计数正常但 ``hfit`` / ``weight_*`` 谱形错（只看总数发现不了）。

所需环境：后端通用（``dev``）；读 ROOT 需 uproot（缺失自动 skip）；临时配置与
ROOT 输出全部写 ``tmp_path``（不写仓库 outputs）。ROOT 读取统一走
``support.root_io``。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from support.configs import absolutize_data_paths, read_config, replace_exact, write_config
from support.params import make_params
from support.paths import DATA_DIR
from support.root_io import read_saved_weight

uproot = pytest.importorskip("uproot")

N_DATA = 1000
MASS_BINS = 100
MASS_RANGE = (1.0, 2.6)
N_PHSP = 10000


# ---------------------------------------------------------------------------
# 共用夹具 / 配置构造
# ---------------------------------------------------------------------------
def _make_weights(path):
    """非均匀权重，总和与事件数不同，能同时发现漏权重和下标的错位。"""
    weights = 1.0 + 0.5 * (np.arange(N_DATA) % 4)
    np.savetxt(path, weights, fmt="%.17g")
    return weights


def _derive_abs_config(tmp_path, base_name, name, *, insert_before_bkg=None, extra=""):
    """读 base 配置 → 绝对化数据路径 → 可选插入 Data 键 → 写 tmp_path。"""
    text = absolutize_data_paths(read_config(base_name))
    if insert_before_bkg is not None:
        marker = "  bkg:"
        text = replace_exact(
            text, marker, f"{insert_before_bkg}\n{marker}", label="insert data weights"
        )
    return write_config(tmp_path / name, text + extra)


def _make_dataw_config(base_name, tmp_path, weight_file, extra=""):
    return _derive_abs_config(
        tmp_path,
        base_name,
        f"{Path(base_name).stem}_dataw.yml",
        insert_before_bkg=f'  data_weights: [dat, "{weight_file}"]',
        extra=extra,
    )


def _make_phsp_config(tmp_path, weight_file=None):
    text = absolutize_data_paths(read_config("plot_obs.yml"))
    if weight_file is not None:
        phsp_line = f'  phsp: [dat, "{DATA_DIR / "test_phsp.dat"}"]'
        text = replace_exact(
            text,
            phsp_line,
            phsp_line + f'\n  phsp_weights: [dat, "{weight_file}"]',
            label="insert phsp_weights",
        )
    name = "with_phsp_weights.yml" if weight_file else "no_phsp_weights.yml"
    return write_config(tmp_path / name, text)


def _expected_mass_hist(weights):
    events = np.loadtxt(DATA_DIR / "test_data.dat").reshape(N_DATA, 3, 4)
    kp, km = events[:, 0], events[:, 1]
    energy = kp[:, 0] + km[:, 0]
    momentum2 = ((kp[:, 1:] + km[:, 1:]) ** 2).sum(axis=1)
    mass = np.sqrt(np.maximum(energy * energy - momentum2, 0.0))
    return np.histogram(
        mass, bins=MASS_BINS, range=MASS_RANGE, weights=weights
    )[0]


LEGACY_PLOT = """
Plot:
  mass:
    - input: [[Kp, Km]]
      bins: 100
      range: [0.0, 4.0]
      display: ["M(Kp,Km)", "Events"]
  cosbeta:
    - input: [[Jpsi], [Kp, Km], [Kp]]
      bins: 50
      range: [-1.0, 1.0]
      display: ["cos", "Events"]
  dalitz:
    - input: [[Kp, Km], [Kp, eta]]
      bins: [20, 20]
      range: [[0.0, 20.0], [0.0, 20.0]]
      display: ["M2", "M2"]
"""


def _run_write_result(fresh_analysis, config, tmp_path, dev, mode=0):
    ana = fresh_analysis(str(config))
    params = make_params(ana, dev)
    out = tmp_path / "weighted_data.root"
    ana.writeResult(params, str(out), mode)
    return out


@pytest.fixture()
def weights(tmp_path):
    """非均匀 phsp 权重；内容与事件下标相关，漏权/错位都能发现。"""
    w = 1.0 + 0.5 * (np.arange(N_PHSP, dtype=np.float64) % 4)
    wpath = tmp_path / "phsp_weights.dat"
    np.savetxt(wpath, w, fmt="%.17g")
    return w, wpath


def _read_tree(path):
    """读 saved_weight 树（总权重/分波权重走 support.root_io，四动量单独取）。"""
    sw = read_saved_weight(path)
    total = sw["totalweight"]
    partial = sw["weights"]["weight_0"]
    with uproot.open(str(path)) as f:
        t = f["saved_weight"]
        mom = {}
        for name in ("Kp", "Km", "eta"):
            mom[name] = np.stack(
                [
                    np.asarray(t[f"{name}_{p}"].array(library="np"))
                    for p in ("px", "py", "pz", "E")
                ],
                axis=1,
            )
    return total, partial, mom


# ---------------------------------------------------------------------------
# data_weights
# ---------------------------------------------------------------------------
def test_plot_obs_hdata_uses_data_weights(tmp_path, dev, fresh_analysis):
    """writeResult 的 data 直方图必须使用 data_weights（无权重时按 1）。"""
    weights = _make_weights(tmp_path / "data_weights.dat")
    cfg = _make_dataw_config("plot_obs.yml", tmp_path, tmp_path / "data_weights.dat")
    out = _run_write_result(fresh_analysis, cfg, tmp_path, dev)

    with uproot.open(out) as f:
        vals = f["m_KK/hdata"].values()
        expected = _expected_mass_hist(weights)
        np.testing.assert_allclose(vals, expected, rtol=0, atol=1e-9)

        # 角度轴全覆盖，总计数应严格等于 Σw；漏权重时会得到 1000。
        cos_total = f["cosbeta_KK/hdata"].values().sum()
        assert cos_total == pytest.approx(weights.sum(), rel=1e-10)


def test_legacy_mass_angle_dalitz_removed(tmp_path, dev, fresh_analysis):
    """旧的 mass/angle/dalitz 直方图已删除（被 1D/2D obs 覆盖）。

    这条用例钉住"删除是真的"：即使 config 里还写着 legacy 的 mass/angle/dalitz，
    writeResult 也不会再产出 mass0_*/cosbeta0_*/dalitz0_* 目录，只写 obs 目录。
    """
    _make_weights(tmp_path / "data_weights.dat")
    cfg = _make_dataw_config(
        "simple.yml", tmp_path, tmp_path / "data_weights.dat", LEGACY_PLOT
    )
    out = _run_write_result(fresh_analysis, cfg, tmp_path, dev)

    with uproot.open(out) as f:
        for legacy in ("mass0_Kp_Km", "cosbeta0_Jpsi_KpKm_Kp", "dalitz0_KpKm_Kpeta"):
            assert legacy not in f, f"legacy 目录 {legacy} 不该再出现"


# ---------------------------------------------------------------------------
# phsp_weights
# ---------------------------------------------------------------------------
def test_phsp_weights_enter_saved_weight_and_plot(
    weights, tmp_path, dev, monkeypatch, fresh_analysis
):
    """phsp_weights 必须进入模型直方图与 saved_weight 树。"""
    w, wpath = weights
    monkeypatch.setenv("CTPWA_WR_NO_ERR", "1")
    monkeypatch.setenv("CTPWA_WR_NO_INTEGRALS", "1")

    cfg0 = _make_phsp_config(tmp_path)
    cfg1 = _make_phsp_config(tmp_path, wpath)

    ana0 = fresh_analysis(str(cfg0))
    params = make_params(ana0, dev)
    out0 = tmp_path / "unweighted.root"
    out1 = tmp_path / "weighted.root"
    ana0.writeResult(params, str(out0), 1)
    ana1 = fresh_analysis(str(cfg1))
    ana1.writeResult(params, str(out1), 1)

    tw0, p0, mom = _read_tree(out0)
    tw1, p1, _ = _read_tree(out1)
    assert tw0.shape == tw1.shape == (N_PHSP,)
    assert np.all(tw0 > 0) and np.all(tw1 > 0)
    assert np.all(p0 > 0) and np.all(p1 > 0)

    # 两次拟合的参数/振幅完全相同；唯一差异是 phsp_weights。
    # 因此 totalweight(weighted) / totalweight(unweighted) 必须正比于 w_i
    # （比例常数来自加权后的归一化积分），逐分波权重同理。
    def relative_error(a, b):
        return float(np.max(np.abs(a - b)) / max(np.max(np.abs(b)), 1e-300))

    c_total = float(tw1.sum() / np.sum(tw0 * w))
    assert relative_error(tw1, c_total * w * tw0) < 1e-9, (
        "saved_weight.totalweight 未按 phsp_weights 加权"
    )
    c_partial = float(p1.sum() / np.sum(p0 * w))
    assert relative_error(p1, c_partial * w * p0) < 1e-9, (
        "saved_weight.weight_* 未按 phsp_weights 加权"
    )

    # hfit / h_<分波> 与 saved_weight 的逐事件权重独立重算必须一致。
    mass = np.sqrt(
        np.maximum(
            (mom["Kp"][:, 3] + mom["Km"][:, 3]) ** 2
            - ((mom["Kp"][:, :3] + mom["Km"][:, :3]) ** 2).sum(axis=1),
            0.0,
        )
    )
    with uproot.open(str(out1)) as f:
        dir_obj = f["m_KK"]
        hfit = np.asarray(dir_obj["hfit"].values(), dtype=np.float64)
        hkeys = [
            k.split(";")[0] for k in dir_obj.keys()
            if k.split(";")[0].startswith("h_")
        ]
        assert len(hkeys) == 1, f"plot_obs 应只有一个分波直方图, 实际 {hkeys}"
        hpartial = np.asarray(dir_obj[hkeys[0]].values(), dtype=np.float64)

    hist_total, _ = np.histogram(mass, bins=100, range=(1.0, 2.6), weights=tw1)
    hist_partial, _ = np.histogram(mass, bins=100, range=(1.0, 2.6), weights=p1)
    assert relative_error(hfit, hist_total) < 1e-6, (
        "hfit 与带权 saved_weight 独立重算不符（phsp 权重未进入模型直方图）"
    )
    assert relative_error(hpartial, hist_partial) < 1e-6, (
        "h_<分波> 与带权 saved_weight 独立重算不符（phsp 权重未进入分波形状）"
    )
