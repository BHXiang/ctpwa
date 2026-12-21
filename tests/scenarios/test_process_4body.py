"""L3 4 体过程端到端：NLL/梯度/Hessian FD、4 体 trans/静态节点折叠、writeResult、FF/效率。

覆盖配置（均为 4 体末态；见 tests/configs/）：
- ``hess_mult``：4 体 [gamma,Kp,Km,eta]，存在 3 因子（chain×step×step）振幅，
  用于 Hessian FD 的乘法律回归；
- ``static_nodes``：4 体 [gamma,Kp,Km,eta]，三节点链中 node2 参数/子粒子全固定
  → 静态因子折进 d_static（``CTPWA_STATIC_DEBUG=1`` 输出 nodes=3 static=1）；
- ``trans_multi_step``：4 体 [pip,pim,pi0,eta]，3 电荷道 trans 折叠（6 自由参数 vs
  无约束 18 个）且含 step 参数；末端到 NLL/梯度/Hessian/writeResult；
- ``trans_multi``：4 体 [pip,pim,pi0,eta]，3 电荷道 trans 折叠（2 链耦合 vs 6）；
- ``eff4``（新）：基于 ``legend_modes`` 的 4 体三分波拓扑 + 独立 ``phsp_truth``
  （cut 子集 802 事例 / 全量 10000 事例），覆盖 4 体 FF 闭合、非均匀效率
  （独立 ∫|A_i|² 公式）、rec/gen 矩阵与 saved_weight 一致性。

抓的 bug：4 体 trans 折叠后参数/部分波数错位或 NLL 非有限；静态节点因子未乘进
dF；4 体 Hessian 链式法则错误；4 体 writeResult 空/未归一/权重数不等于部分波数；
FF 口径把效率混进形状份额；效率漏 W_rec/W_gen 或 N_rec/N_gen 因子。

**未覆盖 / deferred**：4 体 identical（P2 评估见 doc/pytest-trackb-notes.md）：
现有 ``ident4`` 实为 3 体末态（Data.order=[Ks1,Ks2,omega]），无 4 体 identical
配置/数据，需另造全同粒子 4 体拓扑与样本，成本高于本任务 B2 预算，暂缓。

后端通用（``dev`` fixture；CPU 构建在 CPU 上跑）；输出写 ``tmp_path``。静态节点
A/B 路径（``CTPWA_NO_STATIC``）回归在 ``tests/scenarios/test_static_budget.py``，
此处补 4 体端到端折叠结构与数值。
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

import ctpwa
from support.asserts import assert_close
from support.configs import derive_config
from support.fd import (
    analysis_grad_fn,
    analysis_hessian_block,
    compare_hessian,
    eig_min_report,
    eig_min_tolerance,
)
from support.params import coupling_from_params, make_params
from support.paths import CONFIGS_DIR, DATA_DIR
from support.root_io import read_root_matrices, read_saved_weight, root_keys

# 与 functional/test_nll_grad_hessian.py 一致的梯度 FD 容差
GRAD_RTOL = 5e-3
HESSIAN_SYM_ATOL_CPU = 1e-9
HESSIAN_SYM_ATOL_GPU = 1e-5


def _tol(cpu_value, gpu_value):
    return cpu_value if ctpwa.backend() == "cpu" else gpu_value


def _ad_grad(ana, params):
    q = params.detach().clone().requires_grad_(True)
    nll = ana.getNLL(q)
    return nll.detach(), torch.autograd.grad(nll, q)[0].detach()


def _fd_gradient(ana, params):
    """中心差分梯度：耦合用 rel=1e-3/floor 5e-4；θ 用更小步长（BWR 宽度仅 MeV 级）。

    配合 ``precision=double`` 的派生配置使用：double 下 θ 步长 rel=5e-5 的截断
    误差 <1e-3；若用 auto（CUDA 上 A 以 float32 存），小耦合分量的 FD 会被 float32
    量化噪声淹没（实测 static_nodes 的 Im(v1) FD 随步长在 0.037–0.057 抖动）。
    """
    n_vec = ana.getNVector()
    p_cpu = params.detach().cpu().double()
    grad = torch.zeros_like(p_cpu)
    for i in range(p_cpu.numel()):
        is_theta = i >= 2 * n_vec
        step = (
            max(abs(float(p_cpu[i])) * 5e-5, 1e-5)
            if is_theta
            else max(abs(float(p_cpu[i])) * 1e-3, 5e-4)
        )
        hi, lo = p_cpu.clone(), p_cpu.clone()
        hi[i] += step
        lo[i] -= step
        n_hi = ana.getNLL(hi.to(params.device)).item()
        n_lo = ana.getNLL(lo.to(params.device)).item()
        grad[i] = (n_hi - n_lo) / (2.0 * step)
    return grad


def _wave_integrals(ana, cpl, n_events: int):
    """独立重建每部分波积分 Σ_{event,pol}|Σ_{LS∈wave} A_LS v_LS|² / N_events。

    与 ``writeResult`` 的 Gram 路径 / ``getEfficiency`` 实现无关：直接读驻留
    phsp 振幅（getPhspTensor）与扩展耦合（getExtendedVector）做逐事例求和。
    默认权重 w≡1（eff4 未配 phsp_weights / phsp_truth_weights）。
    """
    nsl = ana.getSLVectors().tolist()
    parts = [
        ana.getPhspTensor(g).cpu().numpy()
        for g in range(ana.getNDevices())
    ]
    amps = np.concatenate(parts).astype(np.complex128)
    amps = amps.reshape(-1, sum(nsl))
    vec = ana.getExtendedVector(cpl).cpu().numpy().astype(np.complex128)
    weighted = amps * vec
    offsets = [0]
    for k in nsl:
        offsets.append(offsets[-1] + k)
    out = np.array(
        [
            float(
                (
                    np.abs(
                        weighted[:, offsets[i]:offsets[i + 1]].sum(axis=1)
                    ) ** 2
                ).sum()
            )
            for i in range(len(nsl))
        ]
    )
    return out / float(n_events)


# ============================================================
# 1) NLL 有限 / 可复现（4 体配置）
# ============================================================

@pytest.mark.parametrize(
    "config_key", ["hess_mult", "static_nodes", "trans_multi_step", "trans_multi"]
)
def test_4body_nll_finite_and_reproducible(make_analysis, dev, config_key):
    """4 体末态 NLL 必须有限、可复现，且 autograd 梯度有限非零。"""
    ana = make_analysis(config_key)
    assert ana.getNParams() == 2 * ana.getNVector() + ana.getNFreeTheta(), (
        f"{config_key}: nParams != 2*nVec+nTheta"
    )
    params = make_params(ana, dev, seed=42)
    nll1 = ana.getNLL(params).item()
    nll2 = ana.getNLL(params).item()
    assert np.isfinite(nll1), (
        f"{config_key}: NLL 非有限 (={nll1}); backend={ctpwa.backend()}"
    )
    assert nll1 == pytest.approx(nll2, abs=_tol(1e-12, 1e-9)), (
        f"{config_key}: NLL 不可复现 {nll1} vs {nll2}; backend={ctpwa.backend()}"
    )

    nll, grad = _ad_grad(ana, params)
    assert torch.isfinite(nll), (
        f"{config_key}: autograd NLL 非有限; backend={ctpwa.backend()}"
    )
    assert grad.shape == params.shape, (
        f"{config_key}: 梯度形状 {tuple(grad.shape)} != params {tuple(params.shape)}"
    )
    assert torch.isfinite(grad).all(), (
        f"{config_key}: 梯度含 NaN/Inf; backend={ctpwa.backend()}"
    )
    assert float(grad.abs().max()) > 0, f"{config_key}: 梯度全为 0"


# ============================================================
# 2) 梯度 / Hessian vs 有限差分
# ============================================================

@pytest.mark.parametrize(
    "config_key", ["hess_mult", "static_nodes", "trans_multi_step", "trans_multi"]
)
def test_4body_gradient_vs_fd(tmp_path, fresh_analysis, dev, config_key):
    """4 体末态 autograd 梯度 vs 中心差分（排除固定参考位 (0, nVec)）。

    FD 对比用 ``precision: double`` 派生配置：auto 档在 CUDA 上 A 存 float32，
    小耦合分量的 FD 噪声可达 1e-2（见 ``_fd_gradient``）；这是精度档差异而非
    梯度错误，梯度正确性应在 double 下验证（auto 档由 NLL 有限/复现用例覆盖）。
    """
    cfg = derive_config(
        tmp_path, config_key, prepend="precision: double\n",
        name=f"{config_key}_fd_double.yml",
    )
    ana = fresh_analysis(str(cfg))
    params = make_params(ana, dev, seed=42)
    _, grad_ad = _ad_grad(ana, params)
    grad_ad = grad_ad.cpu().double()
    grad_fd = _fd_gradient(ana, params)

    n_vec = ana.getNVector()
    mask = torch.ones_like(grad_ad, dtype=torch.bool)
    mask[0] = False       # v_0 实部固定参考
    mask[n_vec] = False   # v_0 虚部固定参考
    assert bool(mask.any()), f"{config_key}: 没有自由耦合坐标"
    diff = (grad_ad - grad_fd).abs()
    rel = diff[mask] / grad_ad.abs().clamp_min(1e-6)[mask]
    max_rel = float(rel.max())
    worst = int(torch.nonzero(mask, as_tuple=False)[int(rel.argmax())].item())
    assert max_rel < GRAD_RTOL, (
        f"{config_key}: 梯度 vs FD max_rel={max_rel:.3e} > {GRAD_RTOL:g}; "
        f"idx={worst} AD={float(grad_ad[worst]):.6e} FD={float(grad_fd[worst]):.6e} "
        f"shape={tuple(grad_ad.shape)} backend={ctpwa.backend()}"
    )


@pytest.mark.parametrize("config_key", ["hess_mult", "static_nodes", "trans_multi_step"])
def test_4body_hessian_symmetric_finite(fresh_analysis, dev, config_key):
    """4 体末态 Hessian 必须有限、对称、形状为 [nParams, nParams]。"""
    ana = fresh_analysis(config_key)
    params = make_params(ana, dev, seed=42)
    H = ana.getHessian(params)
    n_params = ana.getNParams()
    assert tuple(H.shape) == (n_params, n_params), (
        f"{config_key}: Hessian shape {tuple(H.shape)} != ({n_params}, {n_params})"
    )
    assert H.dtype == torch.float64 and H.device == params.device, (
        f"{config_key}: Hessian dtype/device 异常 dtype={H.dtype} device={H.device}"
    )
    assert torch.isfinite(H).all(), (
        f"{config_key}: Hessian 含 NaN/Inf; backend={ctpwa.backend()}"
    )
    asym = float((H - H.T).abs().max())
    atol = _tol(HESSIAN_SYM_ATOL_CPU, HESSIAN_SYM_ATOL_GPU)
    assert asym <= atol, (
        f"{config_key}: Hessian 不对称 max|H-H^T|={asym:.3e} > {atol:g}; "
        f"shape={tuple(H.shape)} backend={ctpwa.backend()}"
    )


@pytest.mark.parametrize("config_key", ["hess_mult", "static_nodes", "trans_multi_step"])
def test_4body_hessian_matches_fd(fresh_analysis, dev, config_key):
    """4 体 Hessian 与 FD 的稳健比较（显著 + 双 h 自洽元判定 PASS）。"""
    ana = fresh_analysis(config_key)
    params = make_params(ana, dev, seed=42)
    H, idxs = analysis_hessian_block(ana, params)
    grad_fn = analysis_grad_fn(ana)
    rep = compare_hessian(H, grad_fn, params, idxs)
    assert rep.n_judged > 0, (
        f"{config_key}: 没有可靠 FD 元，无法判定; backend={ctpwa.backend()}\n"
        f"{rep.summary()}"
    )
    assert rep.verdict == "PASS", (
        f"{config_key}: Hessian FD 判定 {rep.verdict} (max_rel={rep.max_rel:.3e}); "
        f"backend={ctpwa.backend()}\n{rep.summary()}"
    )
    eig = eig_min_report(H, grad_fn, params, idxs)
    tol = eig_min_tolerance(eig)
    assert abs(eig["diff"]) <= tol, (
        f"{config_key}: λmin 解析/FD 差 {eig['diff']:.3e} 超出 FD 噪声上界 "
        f"{tol:.3e}; backend={ctpwa.backend()} eig={eig}"
    )


# ============================================================
# 3) 4 体 trans / 静态节点折叠 + writeResult
# ============================================================

def test_4body_trans_folding_and_write(fresh_analysis, tmp_path, dev):
    """4 体 trans 折叠：6 自由参数 vs 无约束 18；NLL/梯度有限；writeResult ROOT 自洽。"""
    pytest.importorskip("uproot")
    info_fold = ctpwa.decayinfo(str(CONFIGS_DIR / "trans_multi_step.yml"))
    info_none = ctpwa.decayinfo(str(CONFIGS_DIR / "trans_multi_step_none.yml"))
    assert info_fold.nAmplitudes() == info_none.nAmplitudes() == 24, (
        f"trans 折叠不应改变振幅数: fold={info_fold.nAmplitudes()}, "
        f"none={info_none.nAmplitudes()}"
    )
    assert info_fold.nFreeParams() == 6, (
        f"trans_multi_step 折叠后应为 6 个自由参数（2 链 + 4 step），"
        f"实际 {info_fold.nFreeParams()}"
    )
    assert info_none.nFreeParams() == 18, (
        f"无 trans 约束应有 3 电荷道 × 6 = 18 个自由参数，实际 {info_none.nFreeParams()}"
    )
    folded_params = list(info_fold.paramNames())
    assert len(folded_params) == 6, folded_params
    step_names = [p for p in folded_params if "_LS(" in p]
    chain_names = [p for p in folded_params if "_LS(" not in p]
    assert len(step_names) == 4 and len(chain_names) == 2, (
        f"参数布局应为 2 链 + 4 step; chain={chain_names}, step={step_names}"
    )
    # 顶层 step（Jpsi→eta+f1_*）两共振态各 1 个；第二顶点 step（f1_*→π0+rho_a）
    # 折叠后全部落在 rho0 基准道（折叠道 pir+rho_b 的 step 参数不独立出现）。
    assert sum("pi0+rho_a" in p for p in step_names) == 2, (
        f"折叠后的第二顶点 step 参数应落在 rho0 基准道（2 个），实际 {step_names}"
    )
    assert all("rho_b" not in p and "pip+rho_b" not in p for p in folded_params), (
        f"折叠道 step 参数不应独立出现: {folded_params}"
    )
    info_trans = ctpwa.decayinfo(str(CONFIGS_DIR / "trans_multi.yml"))
    info_trans_none = ctpwa.decayinfo(str(CONFIGS_DIR / "trans_multi_none.yml"))
    assert info_trans.nAmplitudes() == info_trans_none.nAmplitudes() == 6
    assert info_trans.nFreeParams() == 2 and info_trans_none.nFreeParams() == 6, (
        f"trans_multi 折叠 6→2 链耦合: fold={info_trans.nFreeParams()}, "
        f"none={info_trans_none.nFreeParams()}"
    )

    ana = fresh_analysis("trans_multi_step")
    assert ana.getSLVectors().tolist() == [4, 4, 4, 4, 4, 4], (
        f"4 体 trans 折叠后应为 6 个部分波 × 4 LS，实际 {ana.getSLVectors().tolist()}"
    )
    assert ana.getAmplitudeNames() is not None and len(ana.getAmplitudeNames()) == 24
    amps = list(ana.getAmplitudeNames())
    for token in ("rho_a", "pip+rho_b", "pim+rho_b"):
        assert any(token in a for a in amps), (
            f"三条电荷道振幅应保留，缺少 token '{token}'; backend={ctpwa.backend()}"
        )
    p = make_params(ana, dev, seed=42)
    nll, grad = _ad_grad(ana, p)
    assert torch.isfinite(nll), f"trans_multi_step NLL 非有限: {nll}"
    assert torch.isfinite(grad).all(), "trans_multi_step 梯度含 NaN/Inf"

    out = tmp_path / "trans_multi_step.root"
    ana.writeResult(p, str(out), 1)
    ctx = {"config": "trans_multi_step", "backend": ctpwa.backend()}
    keys = root_keys(out)
    assert {"interference_rec", "integrals", "saved_weight"} <= keys, (
        f"{ctx}: ROOT 缺关键对象: {keys}"
    )
    mats = read_root_matrices(out)
    rec = mats["rec"]
    assert rec.shape == (6, 6), f"{ctx}: 4 体 trans rec 应为 6×6，实际 {rec.shape}"
    total = float(np.trace(rec) + np.triu(rec, 1).sum())
    assert total == pytest.approx(1.0, rel=_tol(1e-10, 1e-6), abs=_tol(1e-12, 1e-6)), (
        f"{ctx}: rec 矩阵未归一: trace+Σoff={total}"
    )
    assert mats["integrals"]["N_rec"] == 7500, (
        f"{ctx}: N_rec 应为 test_phsp.dat 4 体事件数 7500，实际 {mats['integrals']}"
    )
    assert int(mats["integrals"]["npartials"]) == 6, mats["integrals"]
    sw = read_saved_weight(out)
    wnames = [b for b in sw["branches"] if b.startswith("weight_")]
    assert len(wnames) == 6, f"{ctx}: saved_weight 应有 6 个部分波权重，实际 {wnames}"
    total_w = float(sw["totalweight"].sum())
    diag_from_sw = np.array([float(sw["weights"][k].sum()) / total_w for k in wnames])
    assert_close(
        torch.tensor(diag_from_sw), torch.tensor(np.diag(rec)),
        rtol=_tol(1e-9, 1e-5), atol=_tol(1e-10, 1e-6),
        name="saved_weight diag vs rec diag", context=ctx,
    )


def test_4body_static_nodes_folding_and_write(fresh_analysis, tmp_path, monkeypatch, capfd, dev):
    """4 体静态节点折叠：CTPWA_STATIC_DEBUG 报 nodes=3 static=1；ROOT 与 saved_weight 自洽。"""
    pytest.importorskip("uproot")
    monkeypatch.setenv("CTPWA_STATIC_DEBUG", "1")
    ana = fresh_analysis("static_nodes")
    p = make_params(ana, dev, seed=42)
    nll, grad = _ad_grad(ana, p)
    captured = capfd.readouterr()
    assert "static: nodes=3 static=1 mask=0x3" in captured.err, (
        f"static_nodes 未触发静态节点折叠（期望 nodes=3 static=1 mask=0x3）; "
        f"backend={ctpwa.backend()} stderr tail={captured.err[-800:]!r}"
    )
    assert torch.isfinite(nll), f"static_nodes NLL 非有限: {nll}"
    assert torch.isfinite(grad).all(), "static_nodes 梯度含 NaN/Inf"

    ctx = {"config": "static_nodes", "backend": ctpwa.backend()}
    blocks = ana.getFreeBlockInfo()
    assert len(blocks) == 1, f"{ctx}: 单链应只有 1 个自由块，实际 {len(blocks)}"
    blk = blocks[0]
    assert blk["nNodes"] == 3, f"{ctx}: 链应含 3 个节点，实际 nNodes={blk['nNodes']}"
    assert blk["nSL"] == 3, f"{ctx}: 3 个 LS 振幅（nSL=3），实际 {blk['nSL']}"
    assert list(blk["slot_names"]) == ["a1_mass", "a1_width"], (
        f"{ctx}: 自由共振参数槽应只有 a1 的 2 个（a2 静态折叠），实际 {blk['slot_names']}"
    )
    assert ana.getNFreeTheta() == 2 and ana.getNVector() == 3, (
        f"{ctx}: nTheta={ana.getNFreeTheta()}, nVec={ana.getNVector()}"
    )
    param_names = list(ana.getParamNames())
    # 链振幅名里会带 a2（中间态路径），这里只检查独立自由参数槽：a2 不应有
    # mass/width 自由参数（其定义参数与子粒子均固定，折进 d_static）。
    assert not any(nm.startswith("a2_") for nm in param_names), (
        f"{ctx}: 静态节点 a2 不应有自由参数槽: {param_names}"
    )

    out = tmp_path / "static_nodes.root"
    ana.writeResult(p, str(out), 1)
    keys = root_keys(out)
    assert {"interference_rec", "integrals", "saved_weight"} <= keys, (
        f"{ctx}: ROOT 缺关键对象: {keys}"
    )
    mats = read_root_matrices(out)
    rec = mats["rec"]
    assert rec.shape == (1, 1), f"{ctx}: 单部分波 rec 应为 1×1，实际 {rec.shape}"
    assert float(rec[0, 0]) == pytest.approx(1.0, rel=_tol(1e-10, 1e-6), abs=_tol(1e-12, 1e-6))
    meta = mats["integrals"]
    assert meta["N_rec"] == 10000 and int(meta["npartials"]) == 1, meta
    sw = read_saved_weight(out)
    wnames = [b for b in sw["branches"] if b.startswith("weight_")]
    assert len(wnames) == 1 and len(sw["totalweight"]) == 10000, (
        f"{ctx}: saved_weight 形状异常: weights={wnames}, n={len(sw['totalweight'])}"
    )
    assert np.isfinite(sw["totalweight"]).all() and float(sw["totalweight"].sum()) > 0


# ============================================================
# 4) 4 体 fit fraction / 非均匀效率（P1）：eff4
# ============================================================

def test_eff4_fit_fraction_and_efficiency(fresh_analysis, tmp_path, dev):
    """4 体 FF/效率：FF 闭合 + getFitFractions 口径 + 独立 ∫|A_i|² 效率公式 + rec/gen 矩阵。

    eff4 = legend_modes 三分波 4 体拓扑 + 独立 phsp_truth（phsp=cut 802 事例，
    phsp_truth=全量 10000 事例）。同一 test 内还派生 phsp=truth 的同文件配置，用于
    验证 rec=gen 与 ε≡1，并用其驻留振幅独立重建 truth 侧 ∫|A_i|²。
    """
    pytest.importorskip("uproot")
    ana = fresh_analysis("eff4")
    nsl = ana.getSLVectors().tolist()
    assert nsl == [2, 2, 2], f"eff4 应为 3 个部分波（各 2 个 LS），实际 nSL={nsl}"
    n_partials = len(nsl)
    assert ana.getNVector() == 6 and ana.getNFreeTheta() == 0, (
        f"eff4 应为 3 链耦合 + 3 step 耦合（nVec=6, nTheta=0），"
        f"实际 nVec={ana.getNVector()}, nTheta={ana.getNFreeTheta()}"
    )
    params = make_params(ana, dev, seed=42)
    cpl = coupling_from_params(ana, params, device=dev)
    ctx = {"config": "eff4", "backend": ctpwa.backend(), "nSL": nsl}

    # ---- FF：纯形状份额（phsp_truth），Σ FF_i = 1 ----
    ff = ana.getFitFractions(cpl)
    assert tuple(ff.shape) == (n_partials, 2), (
        f"{ctx}: getFitFractions 形状 {tuple(ff.shape)} != ({n_partials}, 2)"
    )
    ff_center = ff[:, 0].detach().cpu().double().numpy()
    assert np.isfinite(ff_center).all() and (ff_center > 0).all(), (
        f"{ctx}: FF 应有限且为正: {ff_center}"
    )
    assert float(ff_center.sum()) == pytest.approx(1.0, rel=_tol(1e-10, 1e-6), abs=_tol(1e-12, 1e-6)), (
        f"{ctx}: FF 未闭合 Σ FF_i={ff_center.sum()}"
    )

    # ---- 非均匀效率：三波均明显偏离 1，且误差有限为正 ----
    eff = ana.getEfficiency(cpl)
    assert tuple(eff.shape) == (n_partials, 2), (
        f"{ctx}: getEfficiency 形状 {tuple(eff.shape)} != ({n_partials}, 2)"
    )
    eff_center = eff[:, 0].detach().cpu().double().numpy()
    eff_err = eff[:, 1].detach().cpu().double().numpy()
    assert np.isfinite(eff_center).all() and np.isfinite(eff_err).all(), (
        f"{ctx}: 效率含非有限值: center={eff_center}, err={eff_err}"
    )
    assert (eff_center > 0).all() and (eff_err > 0).all(), (
        f"{ctx}: 效率/误差应 >0: center={eff_center}, err={eff_err}"
    )
    deviations = np.abs(eff_center - 1.0)
    assert float(deviations.min()) > 0.1 and float(deviations.max()) > 0.5, (
        f"{ctx}: 非均匀效率应明显偏离 1（三波均 >10%，至少一波 >50%）: "
        f"ε={eff_center}, |ε-1|={deviations}"
    )

    # ---- writeResult：rec/gen 矩阵归一、integrals、FF 口径、saved_weight ----
    out = tmp_path / "eff4.root"
    ana.writeResult(params, str(out), 1)
    keys = root_keys(out)
    assert {"interference_rec", "interference_gen", "integrals", "saved_weight"} <= keys, (
        f"{ctx}: ROOT 缺关键对象: {keys}"
    )
    mats = read_root_matrices(out)
    R, G = mats["rec"], mats["gen"]
    meta = mats["integrals"]
    assert R.shape == G.shape == (n_partials, n_partials), (
        f"{ctx}: rec/gen 形状 {R.shape}/{G.shape} != ({n_partials}, {n_partials})"
    )
    for tag, M in (("rec", R), ("gen", G)):
        total = float(np.trace(M) + np.triu(M, 1).sum())
        assert total == pytest.approx(1.0, rel=_tol(1e-10, 1e-6), abs=_tol(1e-12, 1e-6)), (
            f"{ctx}: {tag} 矩阵未归一（trace+Σoff={total}）"
        )
    assert meta["N_rec"] == 802 and meta["N_gen"] == 10000, (
        f"{ctx}: integrals 样本数应为 cut 802 / truth 10000，实际 {meta}"
    )
    assert int(meta["npartials"]) == n_partials, meta

    # getFitFractions == gen 对角归一（效率/cut 不改变形状份额）
    ff_from_gen = np.diag(G) / np.diag(G).sum()
    assert_close(
        ff_center, ff_from_gen,
        rtol=_tol(1e-9, 1e-5), atol=_tol(1e-10, 1e-6),
        name="FF vs gen 对角归一", context=ctx,
    )
    # 效率 ROOT 公式：(P_ii/N_rec)/(T_ii/N_gen)，P=R*W_rec、T=G*W_gen
    eff_from_root = (np.diag(R) * meta["W_rec"] / meta["N_rec"]) / (
        np.diag(G) * meta["W_gen"] / meta["N_gen"]
    )
    assert_close(
        eff_from_root, eff_center,
        rtol=_tol(1e-8, 1e-5), atol=_tol(1e-9, 1e-6),
        name="ROOT 公式效率 vs getEfficiency", context=ctx,
    )
    # rec/gen 不等（phsp 是 cut 子集，效率非均匀）
    assert float(np.abs(R - G).max()) > 0.01, (
        f"{ctx}: 非均匀效率下 rec 与 gen 矩阵不应相同: max|R-G|={np.abs(R - G).max():.3e}"
    )
    # saved_weight 对角 == rec 矩阵对角
    sw = read_saved_weight(out)
    wnames = [b for b in sw["branches"] if b.startswith("weight_")]
    assert len(wnames) == n_partials, f"{ctx}: saved_weight 权重数 {wnames} != {n_partials}"
    assert len(sw["totalweight"]) == 802, (
        f"{ctx}: saved_weight 事例数应为 phsp 802，实际 {len(sw['totalweight'])}"
    )
    total_w = float(sw["totalweight"].sum())
    diag_from_sw = np.array([float(sw["weights"][k].sum()) / total_w for k in wnames])
    assert_close(
        torch.tensor(diag_from_sw), torch.tensor(np.diag(R)),
        rtol=_tol(1e-9, 1e-5), atol=_tol(1e-10, 1e-6),
        name="saved_weight diag vs interference_rec diag", context=ctx,
    )

    # ---- 同文件派生配置：rec == gen、ε≡1，并提供 truth 侧振幅 ----
    same_cfg = derive_config(
        tmp_path,
        "eff4",
        name="eff4_same_phsp_truth.yml",
        replacements=[
            (
                'phsp: [dat, "./data/test_4body_phsp_cut.dat"]',
                f'phsp: [dat, "{DATA_DIR / "test_4body_phsp.dat"}"]',
            )
        ],
    )
    ana_same = fresh_analysis(str(same_cfg))
    p_same = make_params(ana_same, dev, seed=42)
    cpl_same = coupling_from_params(ana_same, p_same, device=dev)
    assert torch.equal(params, p_same), (
        f"{ctx}: 派生同文件配置的初值向量与原配置不一致（对齐失败）"
    )
    eff_same = ana_same.getEfficiency(cpl_same)[:, 0].detach().cpu().double().numpy()
    assert np.allclose(eff_same, 1.0, rtol=0, atol=1e-8), (
        f"{ctx}: 同文件（phsp==phsp_truth）时效率应 ≡ 1，实际 {eff_same}"
    )
    out_same = tmp_path / "eff4_same.root"
    ana_same.writeResult(p_same, str(out_same), 0)
    mats_same = read_root_matrices(out_same)
    assert mats_same["rec"].shape == (n_partials, n_partials)
    assert_close(
        torch.tensor(mats_same["rec"]), torch.tensor(mats_same["gen"]),
        rtol=_tol(1e-10, 1e-6), atol=_tol(1e-12, 1e-6),
        name="同文件 rec == gen", context=ctx,
    )
    assert mats_same["integrals"]["N_rec"] == mats_same["integrals"]["N_gen"] == 10000

    # ---- 独立公式：∫|A_i|²ε / ∫|A_i|²（逐事例 phsp/truth 振幅 + 权重 w≡1）----
    I_phsp = _wave_integrals(ana, cpl, n_events=802)
    I_truth = _wave_integrals(ana_same, cpl_same, n_events=10000)
    eff_independent = I_phsp / I_truth
    assert_close(
        eff_center, eff_independent,
        rtol=_tol(1e-9, 1e-5), atol=_tol(1e-10, 1e-6),
        name="getEfficiency vs 独立 ∫|A_i|² 公式（4 体）", context=ctx,
    )
