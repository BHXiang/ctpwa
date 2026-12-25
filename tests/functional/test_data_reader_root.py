"""功能层（functional）：ROOT 输入经 DataReader/rootio 读取的回归（含 fileinfo 越界修复）。

抓什么 bug：
  * ``readMomentaFromDat`` 的 ``fileinfo`` 分支覆盖判断曾是 ``size() >= 2 + N``，
    却访问 ``fileinfo[3 + i]``（合法上界要求 ``>= 3 + N``）：N 个分支时传
    ``3 + N - 1`` 项会越界读内存，可能崩溃/读错分支/返回空。修复后**畸形短列表
    必须回退到默认粒子名分支**，不得崩溃，结果应与默认读取一致；
  * ROOT 四动量/权重分支经 rootio 读取后必须与等价 DAT 输入给出同一 NLL（数值
    一致；ROOT 分支名覆盖、offset/分批读取路径也在此链路内）；
  * ``data_weights`` / ``phsp_weights`` 的 ROOT 分支（``readWeightValuesFromFile``）
    必须与 DAT 权重文件一致，且权重确实进入 NLL。

所需环境：后端通用（``dev``）；写 ROOT 用 ``PhaseSpaceGenerator.write``（经 rootio
helper/so，无 PyROOT）；输出/tmp 数据写 ``tmp_path``。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

import ctpwa
from support.configs import read_config, replace_exact, write_config
from support.params import make_params
from support.paths import DATA_DIR, config_path

N_DATA_EVENTS = 120
N_PHSP_EVENTS = 600
N_BKG_EVENTS = 15


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _read_dat_events(path: Path, n_events: int, n_final: int = 3) -> np.ndarray:
    lines = [ln for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    need = n_events * n_final
    assert len(lines) >= need, f"{path}: 行数 {len(lines)} < {need}"
    rows = [[float(x) for x in ln.split()] for ln in lines[:need]]
    return np.asarray(rows, dtype=np.float64).reshape(n_events, n_final, 4)


def _write_dat_events(path: Path, events: np.ndarray) -> Path:
    rows = events.reshape(-1, 4)
    path.write_text(
        "\n".join(" ".join(f"{v:.17g}" for v in row) for row in rows) + "\n",
        encoding="utf-8",
    )
    return path


def _write_weights(path: Path, values: np.ndarray) -> Path:
    path.write_text(
        "\n".join(f"{v:.17g}" for v in values.tolist()) + "\n", encoding="utf-8"
    )
    return path


def _root_info(path: Path, branches: list[str] | None = None) -> str:
    """``fileinfo``：``[ROOT, file, "mc", b0..bN-1]``（3+N 项为合法覆盖）。"""
    items = ["ROOT", f'"{path}"', '"mc"'] + [f'"{b}"' for b in (branches or [])]
    return "[" + ", ".join(items) + "]"


def _make_cfg(
    tmp_path: Path,
    name: str,
    data_line: str,
    phsp_line: str,
    bkg_line: str,
    data_w: str | None = None,
    phsp_w: str | None = None,
) -> Path:
    """从 simple 配置派生：替换 data/phsp/bkg 行，并可插入权重行。"""
    text = read_config("simple")
    text = replace_exact(
        text,
        '  data: [dat, "./data/test_data.dat"]',
        f"  data: {data_line}",
        count=1,
    )
    text = replace_exact(
        text,
        '  phsp: [dat, "./data/test_phsp.dat"]',
        f"  phsp: {phsp_line}",
        count=1,
    )
    bkg_new = f"  bkg:  {bkg_line}"
    if data_w is not None:
        bkg_new += f"\n  data_weights: {data_w}"
    if phsp_w is not None:
        bkg_new += f"\n  phsp_weights: {phsp_w}"
    text = replace_exact(
        text,
        '  bkg:  [dat, "./data/test_sideband.dat"]',
        bkg_new,
        count=1,
    )
    return write_config(tmp_path / name, text)


@pytest.fixture(scope="module")
def dataset(tmp_path_factory):
    """缩减 simple 数据集：DAT + ROOT（默认分支/带 weight 分支）与 DAT 权重文件。"""
    d = tmp_path_factory.mktemp("data_reader_root")
    gen = ctpwa._internal.PhaseSpaceGenerator(str(config_path("simple.yml")))

    data_ev = _read_dat_events(DATA_DIR / "test_data.dat", N_DATA_EVENTS)
    phsp_ev = _read_dat_events(DATA_DIR / "test_phsp.dat", N_PHSP_EVENTS)
    bkg_ev = _read_dat_events(DATA_DIR / "test_sideband.dat", N_BKG_EVENTS)

    paths: dict[str, Path] = {}
    for name, ev in (("data", data_ev), ("phsp", phsp_ev), ("bkg", bkg_ev)):
        paths[f"dat_{name}"] = _write_dat_events(d / f"{name}.dat", ev)
        rp = d / f"{name}.root"
        gen.write(torch.from_numpy(ev), str(rp))
        paths[f"root_{name}"] = rp

    w_data = 1.0 + 0.25 * (np.arange(N_DATA_EVENTS, dtype=np.float64) % 4)
    w_phsp = 1.0 + 0.10 * (np.arange(N_PHSP_EVENTS, dtype=np.float64) % 3)
    paths["dat_data_w"] = _write_weights(d / "data_w.dat", w_data)
    paths["dat_phsp_w"] = _write_weights(d / "phsp_w.dat", w_phsp)
    paths["root_data_w"] = d / "data_w.root"
    paths["root_phsp_w"] = d / "phsp_w.root"
    gen.write(torch.from_numpy(data_ev), str(paths["root_data_w"]), torch.from_numpy(w_data))
    gen.write(torch.from_numpy(phsp_ev), str(paths["root_phsp_w"]), torch.from_numpy(w_phsp))
    return paths


def _nll(ana, params) -> float:
    return float(ana.getNLL(params))


# ---------------------------------------------------------------------------
# 1) ROOT 默认分支 vs DAT：同一物理输入 → 同一 NLL
# ---------------------------------------------------------------------------
def test_root_default_branches_match_dat(dataset, tmp_path, dev, fresh_analysis):
    dat_cfg = _make_cfg(
        tmp_path,
        "simple_dat.yml",
        f'[dat, "{dataset["dat_data"]}"]',
        f'[dat, "{dataset["dat_phsp"]}"]',
        f'[dat, "{dataset["dat_bkg"]}"]',
    )
    root_cfg = _make_cfg(
        tmp_path,
        "simple_root.yml",
        _root_info(dataset["root_data"]),
        _root_info(dataset["root_phsp"]),
        _root_info(dataset["root_bkg"]),
    )
    ana_dat = fresh_analysis(str(dat_cfg))
    params = make_params(ana_dat, dev)
    nll_dat = _nll(ana_dat, params)

    ana_root = fresh_analysis(str(root_cfg))
    nll_root = _nll(ana_root, params)
    assert np.isfinite(nll_root)
    assert nll_root == pytest.approx(nll_dat, rel=1e-10, abs=1e-12), (
        f"ROOT 默认分支 NLL={nll_root!r} != DAT NLL={nll_dat!r}"
    )


# ---------------------------------------------------------------------------
# 2) fileinfo 分支覆盖（合法 3+N 与畸形 3+N-1 回退默认）
# ---------------------------------------------------------------------------
def test_root_branch_override_and_malformed_fileinfo_fallback(
    dataset, tmp_path, dev, fresh_analysis
):
    default_cfg = _make_cfg(
        tmp_path,
        "root_default.yml",
        _root_info(dataset["root_data"]),
        _root_info(dataset["root_phsp"]),
        _root_info(dataset["root_bkg"]),
    )
    # 合法覆盖：fileinfo = {ROOT, file, TTree, b0..bN-1}，size = 3 + N。
    override_cfg = _make_cfg(
        tmp_path,
        "root_override.yml",
        _root_info(dataset["root_data"], ["Kp", "Km", "eta"]),
        _root_info(dataset["root_phsp"], ["Kp", "Km", "eta"]),
        _root_info(dataset["root_bkg"], ["Kp", "Km", "eta"]),
    )
    # 畸形短列表（旧 off-by-one 触发条件）：size = 3 + N - 1 = 2 + N。
    # 修复后必须回退到 Data.order 默认分支名（Kp/Km/eta），不得崩溃。
    malformed_cfg = _make_cfg(
        tmp_path,
        "root_malformed.yml",
        _root_info(dataset["root_data"], ["Kp", "Km"]),
        _root_info(dataset["root_phsp"], ["Kp", "Km"]),
        _root_info(dataset["root_bkg"], ["Kp", "Km"]),
    )

    ana_default = fresh_analysis(str(default_cfg))
    params = make_params(ana_default, dev)
    nll_default = _nll(ana_default, params)

    ana_override = fresh_analysis(str(override_cfg))
    nll_override = _nll(ana_override, params)
    assert nll_override == pytest.approx(nll_default, rel=1e-12, abs=1e-12), (
        f"合法分支覆盖（3+N）NLL={nll_override!r} != 默认 {nll_default!r}"
    )

    ana_malformed = fresh_analysis(str(malformed_cfg))
    nll_malformed = _nll(ana_malformed, params)
    assert np.isfinite(nll_malformed), "畸形 fileinfo 不得导致非有限 NLL/崩溃"
    assert nll_malformed == pytest.approx(nll_default, rel=1e-12, abs=1e-12), (
        "畸形 fileinfo(3+N-1) 必须回退默认粒子名分支（与默认读取同值）；"
        f"实际 NLL={nll_malformed!r} vs 默认 {nll_default!r}"
    )


# ---------------------------------------------------------------------------
# 3) ROOT 权重分支（data_weights / phsp_weights）vs DAT 权重
# ---------------------------------------------------------------------------
def test_root_weight_branches_match_dat_weights(dataset, tmp_path, dev, fresh_analysis):
    dat_w_cfg = _make_cfg(
        tmp_path,
        "dat_with_weights.yml",
        f'[dat, "{dataset["dat_data"]}"]',
        f'[dat, "{dataset["dat_phsp"]}"]',
        f'[dat, "{dataset["dat_bkg"]}"]',
        data_w=f'[dat, "{dataset["dat_data_w"]}"]',
        phsp_w=f'[dat, "{dataset["dat_phsp_w"]}"]',
    )
    root_w_cfg = _make_cfg(
        tmp_path,
        "root_with_weights.yml",
        _root_info(dataset["root_data"]),
        _root_info(dataset["root_phsp"]),
        _root_info(dataset["root_bkg"]),
        data_w=_root_info(dataset["root_data_w"], ["weight"]),
        phsp_w=_root_info(dataset["root_phsp_w"], ["weight"]),
    )
    root_unweighted_cfg = _make_cfg(
        tmp_path,
        "root_unweighted.yml",
        _root_info(dataset["root_data"]),
        _root_info(dataset["root_phsp"]),
        _root_info(dataset["root_bkg"]),
    )

    ana_dat = fresh_analysis(str(dat_w_cfg))
    params = make_params(ana_dat, dev)
    nll_dat_w = _nll(ana_dat, params)

    ana_root = fresh_analysis(str(root_w_cfg))
    nll_root_w = _nll(ana_root, params)
    assert np.isfinite(nll_root_w)
    assert nll_root_w == pytest.approx(nll_dat_w, rel=1e-10, abs=1e-12), (
        f"ROOT 权重分支 NLL={nll_root_w!r} != DAT 权重 NLL={nll_dat_w!r}"
    )

    # 权重非均匀：加权 NLL 应显著区别于无权重 NLL，确保权重真的进入计算。
    ana_unw = fresh_analysis(str(root_unweighted_cfg))
    nll_unw = _nll(ana_unw, params)
    assert abs(nll_root_w - nll_unw) > 1e-6, (
        f"权重未生效：加权 NLL={nll_root_w!r} 与无权 NLL={nll_unw!r} 几乎相同"
    )
