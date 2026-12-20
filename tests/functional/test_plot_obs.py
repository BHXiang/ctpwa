"""功能层（functional）：writeResult 的 Plot 新格式（观测列表 expr / 1D / 2D）回归。

主推格式由 example/config.yml 示范；本文件做行为门禁——此前该格式无任何测试
config 覆盖，只有旧 mass/cosbeta/dalitz 键有测试路径。

覆盖:
  1. writeResult 后 root 内每个具名目录含 hdata（数据）与 hfit（全模型）;
  2. 缺省 name 的项 → obs<N> 目录（N = 列表序, 从 0）;
  3. 2d 项（TH2F）hdata 非空;
  4. 1d 全覆盖观测（cosβ ∈ [-1,1]）数据谱总计数 == data 事件数（weight=1）;
     M(KK) 谱因 range 下限 1.0 高于阈 ~0.987, 允许少量逃逸（<1%）。
  5. 分批写出（CTPWA_WR_BATCH）与整批逐 bin 一致。

所需环境：后端通用（``dev``）——CPU 与 CUDA 构建都应运行；读 ROOT 需 uproot
（缺失自动 skip）；输出写 ``tmp_path``/``tmp_path_factory``，不写仓库 outputs。
分批用例检查 ``_fit_plan()`` 私有诊断 → 该用例标 ``internal``。
"""

from __future__ import annotations

import pytest

from support.ledger import fit_plan, has_internal_plan
from support.params import make_params

uproot = pytest.importorskip("uproot")

# test_data.dat 事件数（weight=1 直方化总计数基准）
N_DATA = 1000


@pytest.fixture(scope="module")
def outputs_dir(tmp_path_factory):
    """模块内共享的临时输出目录（不写仓库 tests/outputs）。"""
    return tmp_path_factory.mktemp("plot_obs")


@pytest.fixture(scope="module")
def plot_result(make_analysis, dev, outputs_dir):
    ana = make_analysis("plot_obs")
    params = make_params(ana, dev)
    out_file = outputs_dir / "plot_obs_result.root"
    ana.writeResult(params, str(out_file), 0)
    assert out_file.exists() and out_file.stat().st_size > 0
    return str(out_file)


def test_plot_obs_dirs_have_hdata_hfit(plot_result):
    """每个 Plot 项（含缺省 name 的 obs3）都有数据与模型直方图。"""
    with uproot.open(plot_result) as f:
        for d in ("m_KK", "cosbeta_KK", "dalitz2", "obs3"):
            assert d in f, f"缺 Plot 目录 {d}（现有 keys: {list(f.keys())[:25]}）"
            for key in ("hdata", "hfit"):
                assert key in f[d], f"{d}: 缺 {key}（keys={list(f[d].keys())}）"


def test_plot_obs_2d_is_th2f_nonempty(plot_result):
    with uproot.open(plot_result) as f:
        h = f["dalitz2/hdata"]
        vals = h.values()
        assert vals.shape == (100, 100), f"2d 分箱形状 {vals.shape} != (100,100)"
        assert vals.sum() > 0, "dalitz2/hdata 全零"


def test_plot_obs_1d_full_coverage_counts(plot_result):
    """cosβ ∈ [-1,1] 全覆盖: 数据谱总计数应等于 data 事件数。

    M(KK) 的 range [1.0,2.6] 下限高于运动学阈 (~0.987 GeV), 允许 <1% 逃逸。
    """
    with uproot.open(plot_result) as f:
        s_cos = f["cosbeta_KK/hdata"].values().sum()
        assert s_cos == N_DATA, f"cosbeta 总计数 {s_cos} != {N_DATA}"
        s_th = f["obs3/hdata"].values().sum()
        assert s_th == N_DATA, f"theta 总计数 {s_th} != {N_DATA}"
        s_m = f["m_KK/hdata"].values().sum()
        assert 0.99 * N_DATA <= s_m <= N_DATA, f"M(KK) 总计数 {s_m} 越界"


def test_plot_obs_2d_counts_and_obs3_dir(plot_result):
    """2d 谱总计数接近 data 事件数（M² 轴下限 1.0 > KK 阈 M²~0.975, 允许 <2% 逃逸）。"""
    with uproot.open(plot_result) as f:
        s_d = f["dalitz2/hdata"].values().sum()
        assert 0.98 * N_DATA <= s_d <= N_DATA, f"dalitz2 总计数 {s_d} 越界"


@pytest.mark.internal
def test_write_result_batched_matches_unbatched(
    dev, tmp_path, monkeypatch, fresh_analysis
):
    """writeResult 分批（CTPWA_WR_BATCH=500, phsp 1e4 → 20 批）与整批一致。

    回归: computeResults 改为未归一输出 + host 统一归一后, 批处理与整批的
    hfit 谱必须逐 bin 一致（相对差 < 1e-6; total 原子累加顺序差 ~1e-15）。

    写出 chunk 由 FitExecutionPlan 在 analysis 构造期从 CTPWA_WR_BATCH 解析
    （不再在 writeResult 调用时动态查询），因此两个 analysis 分别在"无覆盖"
    与"构造前设置 CTPWA_WR_BATCH=500"下创建。断言 ``writeResultBatchEvents``
    使用 ``_fit_plan()`` 私有诊断（故本用例标 internal）。
    """
    monkeypatch.delenv("CTPWA_WR_BATCH", raising=False)
    ana = fresh_analysis("plot_obs")
    params = make_params(ana, dev)
    out_full = tmp_path / "plot_obs_wr_full.root"
    ana.writeResult(params, str(out_full), 0)

    monkeypatch.setenv("CTPWA_WR_BATCH", "500")
    ana_batch = fresh_analysis("plot_obs")
    if has_internal_plan():
        assert fit_plan(ana_batch)["writeResultBatchEvents"] == 500
    out_batch = tmp_path / "plot_obs_wr_batch500.root"
    ana_batch.writeResult(params, str(out_batch), 0)

    with uproot.open(out_full) as f1, uproot.open(out_batch) as f2:
        for d in ("m_KK", "cosbeta_KK", "obs3"):
            v1 = f1[f"{d}/hfit"].values()
            v2 = f2[f"{d}/hfit"].values()
            denom = max(float(v1.sum()), 1e-30)
            rel_sum = abs(float(v2.sum()) - float(v1.sum())) / denom
            assert rel_sum < 1e-9, f"{d}: 总计数相对差 {rel_sum:.2e}"
            mx = max(
                abs(a - b) / max(abs(a), 1e-9) for a, b in zip(v1, v2)
            ) if len(v1) else 0.0
            assert mx < 1e-6, f"{d}: 逐 bin 最大相对差 {mx:.2e}"
