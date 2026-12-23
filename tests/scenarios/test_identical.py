"""L3 全同粒子对称化过程（ident2/ident3/ident4）。

ident2: 2×π⁰ 跨子衰变；ident3: 3×π⁰ 含同子衰变稳定子；ident4: K_S K_S ω
（兄弟对与跨子衰变两种身份同时存在，复刻 J/ψ → ω K_S K_S）。

抓的 bug：
1. 交换全同粒子标签后 NLL/逐事件强度改变（模型未对称化或 σ 求和各拓扑别名）；
2. hfit 投影与 saved_weight 权重×末态四动量错位（填充错位）；
3. autograd 梯度 vs 中心差分（σ 求和路径的 v/θ 梯度）；
4. Hessian 不对称/含 NaN（σ 求和的 Hessian 路径）。

后端通用（``dev``）；输出进 ``tmp_path``。迁移自 tests/test_identical.py。
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from support.params import make_params
from support.paths import CONFIGS_DIR, DATA_DIR
from support.root_io import read_saved_weight

FD_EPS = 1e-7
GRAD_RTOL = 5e-3
# Hessian 对称容差: 绝对值 ~1e-6 是 float32 二阶导数的舍入噪声
# （相对 H 最大元素 ~1e4 为 ~1e-10 相对），运行间在 0.5e-6~1.7e-6 波动。
HESSIAN_SYM_ATOL = 5e-6


def _fd_gradient(ana, params, eps=FD_EPS):
    """中心差分梯度（逐参数步长 max(1e-3·|p|, 5e-4)）。"""
    p_cpu = params.detach().cpu().double()
    grad = torch.zeros_like(p_cpu)
    for i in range(p_cpu.numel()):
        step = max(abs(p_cpu[i].item()) * 1e-3, 5e-4)
        p_plus = p_cpu.clone()
        p_minus = p_cpu.clone()
        p_plus[i] += step
        p_minus[i] -= step
        nll_plus = ana.getNLL(p_plus.to(params.device)).item()
        nll_minus = ana.getNLL(p_minus.to(params.device)).item()
        grad[i] = (nll_plus - nll_minus) / (2 * step)
    return grad


def _tree_weights(path):
    """从 saved_weight 树取逐事件总权重（读取走 support.root_io）。"""
    return read_saved_weight(path)["totalweight"]


def _tree_weights_and_momenta(path):
    """取 saved_weight 的 totalweight、逐分波权重与末态四动量。"""
    import uproot

    sw = read_saved_weight(path)
    w = sw["totalweight"]
    partial_w = sw["weights"]
    mom = {}
    with uproot.open(str(path)) as f:
        t = f["saved_weight"]
        for name in ("Ks1", "Ks2", "omega"):
            px = t[f"{name}_px"].array(library="np")
            py = t[f"{name}_py"].array(library="np")
            pz = t[f"{name}_pz"].array(library="np")
            e = t[f"{name}_E"].array(library="np")
            mom[name] = np.stack([px, py, pz, e], axis=1)
    return w, partial_w, mom


def _pair_mass(a, b):
    e = a[:, 3] + b[:, 3]
    p2 = ((a[:, :3] + b[:, :3]) ** 2).sum(axis=1)
    return np.sqrt(np.maximum(e * e - p2, 0.0))


# ============================================================
# 1) 交换对称性（模型必须对称）
# ============================================================

@pytest.mark.parametrize("config_key", ["ident2", "ident3", "ident4"])
def test_nll_symmetric_under_swap(make_analysis, fresh_analysis, dev, config_key):
    """交换数据中全同粒子标签（ident2: pi01↔pi02；ident3: (12) 交换）后 NLL 必须不变。"""
    ana = make_analysis(config_key)
    params = make_params(ana, dev)
    nll1 = ana.getNLL(params).item()

    ana_swapped = fresh_analysis(str(CONFIGS_DIR / f"{config_key}_swap.yml"))
    nll2 = ana_swapped.getNLL(params).item()
    assert nll1 == pytest.approx(nll2, rel=1e-8), (
        f"{config_key}: 交换标签后 NLL 变化 {nll1} vs {nll2}"
    )


# ============================================================
# 2) hfit 投影与权重-动量合同
# ============================================================

def test_model_hist_matches_weights(fresh_analysis, dev, tmp_path):
    """输出直方图完整合同：hdata/hfit/hbkg + 每个分波 h_<波名>（ident4 多波）。

    用户按自己的风格画图，依赖 writeResult 输出全部直方图：
      * hdata：data 事件（含 data_weights）；
      * hfit ：全模型 = saved_weight.totalweight 投影；
      * hbkg ：本底 = 本底事件 × bkg_weights 投影（ident4 无 bkg_weights → 1）；
      * h_<分波名>：每个分波一份，= saved_weight.weight_<p> 投影。
    这里用 saved_weight 的四动量/权重与本底文件独立重算每个直方图：
    既防权重/动量/分波错位，也钉住"每个 Plot 目录都必须包含全部分波直方图"。
    """
    import uproot

    ana = fresh_analysis("ident4")
    params = make_params(ana, dev)
    out = tmp_path / "ident4_fill.root"
    ana.writeResult(params, str(out), 1)

    w, partial_w, mom = _tree_weights_and_momenta(out)
    assert w.sum() > 0 and np.all(w >= 0)
    # ident4: 2 条链（f0_1710 兄弟对 + K1_1270 跨子衰变）→ 2 个分波
    assert len(partial_w) == 2, (
        f"ident4 应有 2 个分波 weight 分支，实际 {sorted(partial_w)}"
    )

    # 本底文件为 (E, px, py, pz)，Data.order = [Ks1, Ks2, omega]
    sideband = np.loadtxt(DATA_DIR / "ident4_sideband.dat").reshape(-1, 3, 4)

    def _file_pair_mass(a, b):
        e = a[:, 0] + b[:, 0]
        p2 = ((a[:, 1:] + b[:, 1:]) ** 2).sum(axis=1)
        return np.sqrt(np.maximum(e * e - p2, 0.0))

    cases = (
        ("mass0_Ks1_Ks2", ("Ks1", "Ks2"), (0, 1), np.linspace(0.99, 2.40, 41)),
        ("mass1_Ks1_omega", ("Ks1", "omega"), (0, 2), np.linspace(1.10, 2.70, 41)),
        ("mass2_Ks2_omega", ("Ks2", "omega"), (1, 2), np.linspace(1.10, 2.70, 41)),
    )
    with uproot.open(str(out)) as rf:
        for tag, pair, idx, edges in cases:
            dir_obj = rf[tag]
            keys = [k.split(";")[0] for k in dir_obj.keys()]
            assert {"hdata", "hfit", "hbkg"} <= set(keys), (
                f"{tag}: 缺少 hdata/hfit/hbkg，实际 keys={keys}"
            )
            hkeys = sorted(k for k in keys if k.startswith("h_"))
            assert len(hkeys) == len(partial_w), (
                f"{tag}: 分波直方图 {len(hkeys)} 个 != 分波数 {len(partial_w)}；"
                f"hkeys={hkeys}"
            )
            hdata = np.asarray(dir_obj["hdata"].values(), dtype=np.float64)
            hfit = np.asarray(dir_obj["hfit"].values(), dtype=np.float64)
            hbkg = np.asarray(dir_obj["hbkg"].values(), dtype=np.float64)
            for name, arr in (("hdata", hdata), ("hfit", hfit), ("hbkg", hbkg)):
                assert arr.shape == (40,), f"{tag}/{name}: shape {arr.shape} != (40,)"
                assert np.isfinite(arr).all() and (arr >= 0).all(), f"{tag}/{name} 异常"
            # hfit 含 normFactor 浮点舍入（实测差 ~3e-6），总量口径给 1e-6 相对容差
            assert hdata.sum() == pytest.approx(hfit.sum() + hbkg.sum(), rel=1e-6,
                                                abs=1e-4), (
                f"{tag}: hdata {hdata.sum()} != hfit+hbkg {hfit.sum()+hbkg.sum()}"
            )

            # hbkg 必须等于本底事件（bkg_weights=1）的独立投影
            mine_bkg, _ = np.histogram(
                _file_pair_mass(sideband[:, idx[0]], sideband[:, idx[1]]), bins=edges
            )
            assert float(np.abs(hbkg - mine_bkg).max()) < 1e-9, (
                f"{tag}: hbkg 与本底文件独立投影不符 "
                f"(max|Δ|={np.abs(hbkg - mine_bkg).max():.3e})"
            )

            mass = _pair_mass(mom[pair[0]], mom[pair[1]])
            mine_fit, _ = np.histogram(mass, bins=edges, weights=w)
            rel_fit = np.abs(mine_fit - hfit).max() / max(hfit.max(), 1e-12)
            assert rel_fit < 1e-5, (
                f"{tag}: 权重重算的投影与 hfit 不符（最大相对差 {rel_fit:.2e}）——"
                "权重与末态动量错位"
            )

            # 每个 h_<分波名> 都必须与且仅与一个 saved_weight.weight_<p> 投影对应；
            # 两个分波不能重复映射到同一分支，且覆盖全部分波。
            matched = []
            for hk in hkeys:
                hv = np.asarray(dir_obj[hk].values(), dtype=np.float64)
                assert hv.shape == (40,), f"{tag}/{hk}: shape {hv.shape} != (40,)"
                assert np.isfinite(hv).all() and (hv >= 0).all(), f"{tag}/{hk} 异常"
                cands = []
                for wname in sorted(partial_w):
                    mine, _ = np.histogram(mass, bins=edges, weights=partial_w[wname])
                    rel = np.abs(hv - mine).max() / max(hv.max(), 1e-12)
                    if rel < 1e-5:
                        cands.append(wname)
                assert len(cands) == 1, (
                    f"{tag}/{hk}: 与 saved_weight 分波权重匹配 {cands}（应恰 1 个）"
                )
                matched.append(cands[0])
            assert sorted(matched) == sorted(partial_w), (
                f"{tag}: 分波直方图覆盖 {sorted(matched)} != 全部分波 {sorted(partial_w)}"
            )


def test_model_intensity_symmetric(fresh_analysis, dev, tmp_path):
    """逐事件模型强度必须对全同粒子标签交换不变：w(x) == w(σx)（精确判定）。

    为什么不用 M(Ks1 ω) 与 M(Ks2 ω) 的 hfit 差来判定：模型投影是对有限 phsp
    样本求平均，两条投影各取每事件的一个配对，其差在期望上为 0、涨落量级
    ~1/sqrt(N_eff)（ident4 的 10k 样本约 18%），phsp 样本自身的标签不对称还会
    叠加进来 —— 用直方图差判对称性会把 MC 伪影误判成振幅 bug（实测就踩过）。

    这里用同一批事件 + 交换标签后的 phsp 建两个分析，逐事件比较 totalweight：
    任何破坏对称性的系统偏差都会精确暴露（修复版差异 ~1e-15，退化版 ~0.2）。
    """
    ana_a = fresh_analysis("ident4")
    ana_b = fresh_analysis("ident4_phsp_swap")
    params = make_params(ana_a, dev)

    out_a = tmp_path / "ident4_wA.root"
    out_b = tmp_path / "ident4_wB.root"
    ana_a.writeResult(params, str(out_a), 1)
    ana_b.writeResult(params, str(out_b), 1)

    w_a = _tree_weights(out_a)
    w_b = _tree_weights(out_b)
    assert len(w_a) == len(w_b) and w_a.sum() > 0
    rel = np.abs(w_a - w_b).sum() / w_a.sum()
    assert rel < 1e-9, (
        f"模型强度不对称: Σ|w(x)-w(σx)|/Σw = {rel:.3e} —— "
        "全同粒子 σ 求和可能退化成单拓扑（per-σ 动量缓冲别名）"
    )


# ============================================================
# 3) 梯度 vs 有限差分
# ============================================================

@pytest.mark.parametrize("config_key", ["ident2", "ident3", "ident4"])
def test_gradient_vs_fd(fresh_analysis, dev, config_key):
    """autograd 梯度 vs 中心差分（覆盖 σ 求和路径的 v 和 θ 梯度）。"""
    ana = fresh_analysis(config_key)
    params = make_params(ana, dev).requires_grad_(True)

    nll = ana.getNLL(params)
    grad_ad = torch.autograd.grad(nll, params)[0].detach().cpu().double()
    grad_fd = _fd_gradient(ana, params)

    n_vec = ana.getNVector()
    mask = torch.ones_like(grad_ad, dtype=torch.bool)
    mask[0] = False      # v_0 实部固定
    mask[n_vec] = False  # v_0 虚部固定

    diff = (grad_ad - grad_fd).abs()
    # 按梯度最大分量归一（不能用逐参数相对误差）：ident4 里有梯度恰好接近
    # 抵消的参数（|g|~0.15，而其它分量 ~4e3），FD 的绝对噪声 ~1e-3 会让该
    # 参数的相对误差天然到 2%，与梯度对错无关。归一化后对"整块梯度算错"
    # 依然灵敏（0.5% 的相对偏差就会超阈值）。
    scale = grad_ad.abs().max().clamp_min(1e-6)
    max_rel = (diff[mask].max() / scale).item()
    assert max_rel < GRAD_RTOL, (
        f"{config_key}: 梯度 vs FD 误差（按 max|g| 归一）{max_rel:.2e} > {GRAD_RTOL}"
    )


# ============================================================
# 4) Hessian 对称 + 有限
# ============================================================

@pytest.mark.parametrize("config_key", ["ident2", "ident3", "ident4"])
def test_hessian_symmetric_finite(fresh_analysis, dev, config_key):
    """Hessian 对称 + 有限（覆盖 σ 求和的 Hessian 路径）。"""
    ana = fresh_analysis(config_key)
    params = make_params(ana, dev)
    H = ana.getHessian(params).detach().cpu().double()
    asym = (H - H.T).abs().max().item()
    assert asym < HESSIAN_SYM_ATOL, f"{config_key}: Hessian 不对称 max={asym:.2e}"
    assert torch.isfinite(H).all(), f"{config_key}: Hessian 含 NaN/Inf"
