"""writeResult 的 phsp_weights 必须进入模型直方图与 saved_weight 树。

回归背景: NLL 的归一化/梯度/Hessian 已使用 phsp_weights（见
tests/test_cpu_numerics.py::test_phsp_weights_nll_grad_hessian），但 writeResult
里的 computeResults 只算 |A|²，逐事件 total/partial 从未乘 phsp 权重。带权 phsp
（效率修正/加权 MC）时：
  * hfit / h_<分波> 的谱形是无权的；
  * saved_weight 的 totalweight / weight_i 也是无权的；
  * h_phsp_integral 虽然按无权求和，normFactor 仍把总面积拉回 dataIntegral，
    所以总计数正常、形状却错——只看总数发现不了。
"""

from pathlib import Path

import numpy as np
import pytest
import uproot

from conftest import CONFIGS_DIR, make_params

TESTS_DIR = Path(__file__).resolve().parent
DATA_DIR = TESTS_DIR / "data"
N_PHSP = 10000


def _write_config(tmp_path, weight_file=None):
    text = (CONFIGS_DIR / "plot_obs.yml").read_text(encoding="utf-8")
    text = text.replace('"./data/', f'"{DATA_DIR}/')
    if weight_file is not None:
        phsp_line = f'  phsp: [dat, "{DATA_DIR / "test_phsp.dat"}"]'
        assert phsp_line in text
        text = text.replace(
            phsp_line,
            phsp_line + f'\n  phsp_weights: [dat, "{weight_file}"]',
            1,
        )
    cfg = tmp_path / ("with_phsp_weights.yml" if weight_file else "no_phsp_weights.yml")
    cfg.write_text(text, encoding="utf-8")
    return cfg


def _run(cfg, params, out):
    import ctpwa

    ana = ctpwa.analysis(str(cfg))
    ana.writeResult(params, str(out), 1)
    return ana


def _read_tree(path):
    with uproot.open(str(path)) as f:
        t = f["saved_weight"]
        total = np.asarray(t["totalweight"].array(library="np"), dtype=np.float64)
        partial = np.asarray(t["weight_0"].array(library="np"), dtype=np.float64)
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


@pytest.fixture()
def weights(tmp_path, dev):
    """非均匀 phsp 权重；内容与事件下标相关，漏权/错位都能发现。"""
    w = 1.0 + 0.5 * (np.arange(N_PHSP, dtype=np.float64) % 4)
    wpath = tmp_path / "phsp_weights.dat"
    np.savetxt(wpath, w, fmt="%.17g")
    return w, wpath


def test_phsp_weights_enter_saved_weight_and_plot(weights, tmp_path, dev, monkeypatch):
    w, wpath = weights
    monkeypatch.setenv("CTPWA_WR_NO_ERR", "1")
    monkeypatch.setenv("CTPWA_WR_NO_INTEGRALS", "1")

    cfg0 = _write_config(tmp_path)
    cfg1 = _write_config(tmp_path, wpath)

    import ctpwa

    ana0 = ctpwa.analysis(str(cfg0))
    params = make_params(ana0, dev)

    out0 = tmp_path / "unweighted.root"
    out1 = tmp_path / "weighted.root"
    _run(cfg0, params, out0)
    _run(cfg1, params, out1)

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
        hkeys = [k for k in dir_obj.keys() if k.startswith("h_")]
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
