"""trans 约束与重子 CP 共轭对的物理场景回归（后端通用）。

本文件是 trans 物理场景的迁移起点，当前覆盖：
- ``with_deep_trans`` 的 NLL 现状（已知问题 → strict xfail，见原因与修复线索）；
- 重子（费米子）CP 共轭对：共享共振参数槽 + NLL/梯度可用；
- 重子 CP 对 + trans + 链序打乱：按共振名配对（与声明顺序无关）。

track B 追加项（trans × fit fraction、4 体 trans NLL 端到端等）在对应
Track B 任务中扩到本文件，不要在此重复 host 解析断言（host 层见
``tests/debug/test_trans_host.py``）。
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

import ctpwa
from support.asserts import assert_close
from support.params import coupling_from_params, make_params
from support.root_io import read_root_matrices, read_saved_weight, root_keys


def _tol(cpu_value, gpu_value):
    return cpu_value if ctpwa.backend() == "cpu" else gpu_value


@pytest.mark.xfail(strict=True, reason=(
    "已知问题: with_deep_trans 的 NLL 恒为 1e30 (Analysis.cu 的 NaN/Inf 保护), 任何参数都一样"
    "—— 该 config 从未进入 NLL 级测试 (只被结构/trans 测试用到)。定位线索: 顶层顶点 "
    "Jpsi→eta+chic1(1,+) 同时允许 L=0 与 L=2; 把顶层限制成单个奇 L 后 NLL 正常。"
    "修好 (config 或 kernel) 后请删除本 xfail。"
    " 修复入口: tests/scenarios/test_trans.py::test_nll_finite_with_deep_trans "
    "(Track B: 深层 trans 现状要么修 config/kernel, 要么明确仅结构覆盖)。"))
def test_nll_finite_with_deep_trans(make_analysis, dev):
    """回归: 深层 trans config 的 NLL 必须是有限值。"""
    ana = make_analysis("with_deep_trans")
    params = make_params(ana, dev)
    nll = ana.getNLL(params).item()
    assert torch.isfinite(torch.tensor(nll)) and abs(nll) < 1e10, (
        f"with_deep_trans: NLL 非有限 (={nll})")


# ============================================================
# 重子（费米子）CP 共轭对
# ============================================================

def test_baryon_cp_shared_params(make_analysis, dev):
    """CP 共轭对 (N+ -> p eta / N- -> pbar eta) 引用同一共振 N:
    - Resonances 段不写 JP，量子数由 intermediates 各自赋值（1/2+ vs 1/2-）
    - 同 rname 参数槽全局共享: n_theta == 2 (m0, w0)，而非 4
    - NLL 有限且可参与 autograd
    """
    ana = make_analysis("baryon_cp")
    assert ana.getNFreeTheta() == 2, (
        f"CP 共轭对应共享 m/Gamma 参数槽（期望 2，实际 {ana.getNFreeTheta()}）"
    )
    params = make_params(ana, dev).requires_grad_(True)
    nll = ana.getNLL(params)
    assert torch.isfinite(nll), "NLL 非有限"
    grad = torch.autograd.grad(nll, params)[0]
    assert torch.isfinite(grad).all(), "梯度存在 NaN/Inf"


def test_baryon_cp_shuffle_order(make_analysis, dev):
    """CP 共轭对 + trans + 链 B 共振顺序打乱:
    - 同 rname 共享按名字配对（顺序无关）: n_theta == 4（两共振各 m/Gamma）
    - 参数初始值完整（N1650 与 N1880 都保留自己的槽，不被位置对应错配掉）
    """
    ana = make_analysis("baryon_cp_shuffle")
    assert ana.getNFreeTheta() == 4, (
        f"打乱顺序时应保留每个共振的独立槽（期望 4，实际 {ana.getNFreeTheta()}）"
    )
    fr = ana.getFreeResParams()  # fr[0]: init 平铺 [m0,w0, m0,w0, ...]
    m0s = sorted(fr[0].tolist()[0::2])
    assert abs(m0s[0] - 1.6366) < 1e-3 and abs(m0s[1] - 1.8017) < 1e-3, (
        f"参数初始值应包含 N1650(1.6366) 与 N1880(1.8017)，实际 {fr[0].tolist()}"
    )
    params = make_params(ana, dev).requires_grad_(True)
    nll = ana.getNLL(params)
    assert torch.isfinite(nll), "NLL 非有限"
    grad = torch.autograd.grad(nll, params)[0]
    assert torch.isfinite(grad).all(), "梯度存在 NaN/Inf"


# ============================================================
# Track B：trans × fit fraction / 非均匀效率（P0）
# ============================================================
# 配置 tests/configs/with_trans_eff.yml = with_trans + 独立 phsp_truth：
#   phsp       = tests/data/test_phsp_cut.dat (M(Kp,Km) < 1.3 GeV, 1244 事例)
#   phsp_truth = tests/data/test_phsp.dat     (完整 10000 事例)
# trans 折叠把 R_Keta_1 折进 R_Keta_0（4 个自由链耦合），但部分波仍是 6 个
# （两道各 2 个共振态）→ getFitFractions/getEfficiency/interference 矩阵均为 6 行。
# 注意：with_deep_trans 的 NLL 已知恒 1e30，仍由文件顶部 strict xfail 跟踪；其结构
# 折叠（4 个自由耦合）由 tests/debug/test_structure.py::test_deep_trans_folding_exact_count
# 与 tests/scenarios/test_parameter_plan_analysis.py 覆盖，本文件不重复也不掩盖。

def test_trans_fit_fraction_and_efficiency_nonuniform(fresh_analysis, dev):
    """trans × FF/效率：6 个部分波、4 个自由链耦合；非均匀效率下 trans 折叠自洽。

    - trans 分组：折叠道 R_Keta_1 与基准道 R_Keta_0 共用链耦合（getFullVector 上
      互为相反数 -1，对应 trans 比值 -1）；折叠链名不出现在参数名中；
    - getFitFractions 按部分波返回 6 行（不按 trans 合并）：有限为正，Σ=1；
    - getEfficiency 返回 6 行：全部明显偏离 1；跨电荷道折叠对（同共振态）在统计
      误差内一致（cut 对 Kp↔Km 对称）。
    """
    ana = fresh_analysis("with_trans_eff")
    n_sl = ana.getSLVectors().tolist()
    assert len(n_sl) == 6, (
        f"with_trans 应有 6 个部分波（trans 只折叠参数，不合并部分波），实际 {n_sl}"
    )
    assert ana.getNVector() == 4, (
        f"trans 折叠后应有 4 个自由链耦合（R_Keta_1 折进 R_Keta_0），"
        f"实际 {ana.getNVector()}"
    )
    assert ana.getNFreeTheta() == 4 and ana.getNParams() == 12, (
        f"参数布局异常: nTheta={ana.getNFreeTheta()} nParams={ana.getNParams()}"
    )
    params = make_params(ana, dev, seed=42)
    cpl = coupling_from_params(ana, params, device=dev)
    ctx = {"config": "with_trans_eff", "backend": ctpwa.backend()}

    # --- trans 分组：折叠道与基准道共用链耦合（比值 -1）---
    full_vec = ana.getFullVector(params).detach().cpu().numpy()
    assert full_vec.shape == (6,), f"{ctx}: getFullVector 形状 {full_vec.shape}"
    amp_names = list(ana.getAmplitudeNames())
    assert "Kp+K1_1410" in amp_names[2] and "Km+K1_1410" in amp_names[4], amp_names
    assert "Kp+K1_1680" in amp_names[3] and "Km+K1_1680" in amp_names[5], amp_names
    for base_i, fold_i in ((2, 4), (3, 5)):
        assert np.allclose(
            full_vec[fold_i], -full_vec[base_i],
            rtol=_tol(1e-10, 1e-6), atol=_tol(1e-12, 1e-6),
        ), (
            f"{ctx}: trans 折叠波 {fold_i} 的耦合应为基准波 {base_i} 的 -1 倍: "
            f"fullVector={full_vec.tolist()}"
        )
        assert abs(complex(full_vec[base_i])) > 0, (
            f"{ctx}: 基准波 {base_i} 耦合不应为 0"
        )
    param_names = list(ana.getParamNames())
    assert len(param_names) == 8, (
        f"{ctx}: getParamNames 应有 4 链耦合 + 4 θ，实际 {param_names}"
    )
    assert not any("Km+K1" in p for p in param_names), (
        f"{ctx}: R_Keta_1（Km 反冲）折叠链名不应出现在参数名: {param_names}"
    )
    assert sum("Kp+K1" in p for p in param_names) == 2, (
        f"{ctx}: R_Keta_0 应保留 2 个链耦合参数名: {param_names}"
    )

    # --- FF：6 行（部分波），Σ=1，有限为正 ---
    ff = ana.getFitFractions(cpl)
    assert tuple(ff.shape) == (6, 2), f"{ctx}: FF 形状 {tuple(ff.shape)} != (6, 2)"
    ff_c = ff[:, 0].detach().cpu().double().numpy()
    ff_e = ff[:, 1].detach().cpu().double().numpy()
    assert np.isfinite(ff_c).all() and np.isfinite(ff_e).all(), f"{ctx}: FF 非有限"
    assert (ff_c > 0).all(), f"{ctx}: FF 应全为正: {ff_c}"
    assert float(ff_c.sum()) == pytest.approx(
        1.0, rel=_tol(1e-9, 1e-5), abs=_tol(1e-11, 1e-6)
    ), f"{ctx}: Σ FF={ff_c.sum()} != 1"

    # --- 非均匀效率：6 波全部明显偏离 1；折叠对在统计误差内一致 ---
    eff = ana.getEfficiency(cpl)
    assert tuple(eff.shape) == (6, 2), f"{ctx}: eff 形状 {tuple(eff.shape)} != (6, 2)"
    eff_c = eff[:, 0].detach().cpu().double().numpy()
    eff_e = eff[:, 1].detach().cpu().double().numpy()
    assert np.isfinite(eff_c).all() and np.isfinite(eff_e).all(), f"{ctx}: 效率非有限"
    assert (eff_c > 0).all() and (eff_e > 0).all(), (
        f"{ctx}: 效率/误差应 >0: ε={eff_c}, err={eff_e}"
    )
    deviations = np.abs(eff_c - 1.0)
    assert float(deviations.min()) > 0.5, (
        f"{ctx}: 非均匀 cut 下 6 波效率均应明显偏离 1（|ε-1|>0.5），"
        f"实际 ε={eff_c}, |ε-1|={deviations}"
    )
    for base_i, fold_i in ((2, 4), (3, 5)):
        pair_diff = abs(float(eff_c[base_i] - eff_c[fold_i]))
        pair_sigma = float(np.hypot(eff_e[base_i], eff_e[fold_i]))
        assert pair_diff < 3.0 * pair_sigma, (
            f"{ctx}: trans 折叠对 ({base_i},{fold_i}) 效率应一致（cut 对 Kp↔Km 对称）: "
            f"ε={eff_c[base_i]:.5g}±{eff_e[base_i]:.3g} vs "
            f"{eff_c[fold_i]:.5g}±{eff_e[fold_i]:.3g}, diff={pair_diff:.3g}, "
            f"3σ={3.0 * pair_sigma:.3g}"
        )


def test_trans_write_result_rec_gen_matches_api(fresh_analysis, tmp_path, dev):
    """trans × writeResult：6×6 rec/gen 矩阵归一、integrals、FF 口径与 saved_weight。

    with_trans_eff 的 phsp(cut 1244) 与 phsp_truth(全量 10000) 不同源 → rec≠gen；
    两张表各自归一，且与 getFitFractions/getEfficiency 及 saved_weight 互相印证。
    """
    pytest.importorskip("uproot")
    ana = fresh_analysis("with_trans_eff")
    params = make_params(ana, dev, seed=42)
    cpl = coupling_from_params(ana, params, device=dev)
    n_partials = len(ana.getSLVectors())
    assert n_partials == 6 and ana.getNVector() == 4, (
        f"trans 折叠布局异常: npartials={n_partials}, nVector={ana.getNVector()}"
    )

    out = tmp_path / "with_trans_eff.root"
    ana.writeResult(params, str(out), 1)
    ctx = {"config": "with_trans_eff", "backend": ctpwa.backend()}
    keys = root_keys(out)
    assert {"interference_rec", "interference_gen", "integrals", "saved_weight"} <= keys, (
        f"{ctx}: ROOT 缺关键对象: {keys}"
    )
    mats = read_root_matrices(out)
    R, G = mats["rec"], mats["gen"]
    meta = mats["integrals"]
    assert R.shape == G.shape == (6, 6), (
        f"{ctx}: 6 个部分波应有 6×6 rec/gen 矩阵（不按 trans 的 4 合并），"
        f"实际 {R.shape}/{G.shape}"
    )
    for tag, M in (("rec", R), ("gen", G)):
        total = float(np.trace(M) + np.triu(M, 1).sum())
        assert total == pytest.approx(
            1.0, rel=_tol(1e-10, 1e-6), abs=_tol(1e-12, 1e-6)
        ), f"{ctx}: {tag} 矩阵未归一（trace+Σoff={total}）"
    assert meta["N_rec"] == 1244 and meta["N_gen"] == 10000, (
        f"{ctx}: integrals 样本数应为 1244/10000，实际 {meta}"
    )
    assert int(meta["npartials"]) == 6, f"{ctx}: npartials={meta['npartials']} != 6"
    assert float(np.abs(R - G).max()) > 0.01, (
        f"{ctx}: 非均匀效率下 rec 与 gen 矩阵不应相同: max|R-G|={np.abs(R - G).max():.3e}"
    )

    rtol = _tol(1e-9, 1e-5)
    atol = _tol(1e-10, 1e-6)
    # FF = gen 对角归一（纯形状份额，只用 phsp_truth）
    ff_c = ana.getFitFractions(cpl)[:, 0].detach().cpu().double().numpy()
    assert_close(
        ff_c, np.diag(G) / np.diag(G).sum(),
        rtol=rtol, atol=atol, name="FF vs gen 对角归一", context=ctx,
    )
    # ROOT 公式效率 ε_i=(P_ii/N_rec)/(T_ii/N_gen) == getEfficiency
    eff_c = ana.getEfficiency(cpl)[:, 0].detach().cpu().double().numpy()
    eff_root = (np.diag(R) * meta["W_rec"] / meta["N_rec"]) / (
        np.diag(G) * meta["W_gen"] / meta["N_gen"]
    )
    assert_close(
        eff_root, eff_c,
        rtol=rtol, atol=atol, name="ROOT 公式效率 vs getEfficiency", context=ctx,
    )
    # saved_weight（phsp cut 样本 1244 事例）对角 == rec 对角
    sw = read_saved_weight(out)
    wnames = [b for b in sw["branches"] if b.startswith("weight_")]
    assert len(wnames) == 6, f"{ctx}: saved_weight 权重数 {wnames} != 6"
    assert len(sw["totalweight"]) == 1244, (
        f"{ctx}: saved_weight 事例数应 1244，实际 {len(sw['totalweight'])}"
    )
    total_w = float(sw["totalweight"].sum())
    diag_from_sw = np.array([float(sw["weights"][k].sum()) / total_w for k in wnames])
    assert_close(
        diag_from_sw, np.diag(R),
        rtol=rtol, atol=atol, name="saved_weight 对角 vs rec 对角", context=ctx,
    )
