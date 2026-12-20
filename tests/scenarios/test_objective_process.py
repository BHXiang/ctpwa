"""L3 场景：Objective 基线、可微性、FD 梯度、混合目标与 writeResult 不变性。

抓什么 bug：
  * Objective 默认 NLL 项的 value/gradient/hessian 与 analysis.getNLL/autograd/
    getHessian 不一致；value 丢失可微图；NLL + 合成项未精确加和；
  * 混合目标求值后 analysis 的 NLL/Hessian/参数名/``_fit_plan`` 被改变；
  * Objective 求值前后 writeResult 的 ROOT 键/主要矩阵发生变化。

所需环境：后端通用（``dev``）；writeResult 用例需 uproot（缺失自动 skip）；输出写
``tmp_path``。使用 ``_fit_plan`` / ``ctpwa._internal`` 的用例标 ``internal``。

来源：``tests/test_phase4_objective.py`` 的基线/FD/writeResult 过程用例。
API/合成项/nuisance/坐标/keep_alive 用例在 ``tests/functional/test_objective_api.py``；
静态分层在 ``tests/contracts/test_objective_static.py``。
"""

from __future__ import annotations

import json

import pytest
import torch

import ctpwa
from support.asserts import assert_close
from support.ledger import fit_plan
from support.params import make_params
from support.root_io import read_root_matrices, root_keys


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _is_cpu():
    return str(ctpwa.backend()) == "cpu"


def _tol(cpu_value, gpu_value):
    return cpu_value if _is_cpu() else gpu_value


def _assert_close(actual, expected, what, *, rtol=None, atol=None):
    rtol = _tol(1e-10, 1e-7) if rtol is None else rtol
    atol = _tol(1e-9, 1e-6) if atol is None else atol
    assert_close(actual, expected, rtol=rtol, atol=atol, name=what)


def _ad_grad(ana, p):
    q = p.detach().clone().requires_grad_(True)
    nll = ana.getNLL(q)
    return nll.detach(), torch.autograd.grad(nll, q)[0].detach()


def _plan_snapshot(ana):
    return json.dumps(fit_plan(ana), sort_keys=True, default=str)


def _full_model_names(ana):
    """Objective 完整模型参数布局名：[全部 Re | 全部 Im | θ]。"""
    raw = list(ana.getParamNames())
    nv = ana.getNVector()
    nt = ana.getNFreeTheta()
    n = ana.getNParams()
    if len(raw) == n:
        return raw
    assert len(raw) == nv + nt, (
        f"unexpected getParamNames size {len(raw)} (nVector={nv}, nTheta={nt}, "
        f"nParams={n})"
    )
    out = [f"Re({raw[i]})" for i in range(nv)]
    out += [f"Im({raw[i]})" for i in range(nv)]
    out += raw[nv:]
    assert len(out) == n
    return out


def _root_signature(path):
    """读 writeResult 输出的键集合与主要数值对象（用于前后一致性比对）。"""
    keys = root_keys(path)
    mats = read_root_matrices(path)
    out = {}
    for tag in ("rec", "gen", "rec_err", "gen_err"):
        if tag in mats:
            out[tag] = mats[tag]
    if "integrals" in mats:
        out["integrals"] = mats["integrals"]
    return keys, out


# ---------------------------------------------------------------------------
# 1) 基线一致：simple / eff2
# ---------------------------------------------------------------------------
@pytest.mark.internal
@pytest.mark.parametrize("config_key", ["simple", "eff2"])
def test_objective_baseline_matches_analysis(fresh_analysis, dev, config_key):
    ana = fresh_analysis(config_key)
    plan_before = _plan_snapshot(ana)
    names_before = list(ana.getParamNames())
    n_vector = ana.getNVector()
    n_theta = ana.getNFreeTheta()
    n_params = ana.getNParams()
    assert n_params == 2 * n_vector + n_theta

    obj = ana.getObjective()
    expected_names = _full_model_names(ana)
    assert obj.nParams == n_params
    assert obj.nModelParams == n_params
    assert obj.nNuisanceParams == 0
    assert obj.nVector == n_vector
    assert obj.nTheta == n_theta
    assert list(obj.paramNames) == expected_names
    assert len(obj.paramNames) == obj.nParams
    raw_names = list(ana.getParamNames())
    # 顺序必须是 [全部 Re(raw[0..n-1]) | 全部 Im(raw[0..n-1]) | θ]；eff2(nVector=2)
    # 专门区分全 Re→全 Im 与错误的逐耦合交错 [Re0, Im0, Re1, Im1, ...]。
    assert list(obj.paramNames[:n_vector]) == [
        f"Re({raw_names[i]})" for i in range(n_vector)
    ]
    assert list(obj.paramNames[n_vector : 2 * n_vector]) == [
        f"Im({raw_names[i]})" for i in range(n_vector)
    ]
    assert list(obj.paramNames[2 * n_vector :]) == raw_names[n_vector:]
    assert list(obj.nuisanceNames) == []
    assert bool(obj.hasNll) is True
    assert list(obj.termNames) == ["nll"]

    p = make_params(ana, dev)

    nll_ref, grad_ref = _ad_grad(ana, p)
    hess_ref = ana.getHessian(p)

    v = obj.value(p)
    assert isinstance(v, torch.Tensor) and v.ndim == 0
    _assert_close(v, nll_ref, f"{config_key} obj.value vs getNLL", atol=_tol(1e-10, 1e-6))
    assert v.dtype == torch.float64 and v.device == p.device

    g = obj.gradient(p)
    assert g.shape == p.shape and g.dtype == torch.float64 and g.device == p.device
    _assert_close(g, grad_ref, f"{config_key} obj.gradient vs autograd")

    H = obj.hessian(p)
    assert H.shape == (n_params, n_params)
    assert H.dtype == torch.float64 and H.device == p.device
    _assert_close(H, hess_ref, f"{config_key} obj.hessian vs getHessian")

    # valueAndGrad / evaluate 与逐项调用一致
    q = p.clone().requires_grad_(True)
    v2, g2 = obj.valueAndGrad(q)
    _assert_close(v2, nll_ref, f"{config_key} valueAndGrad value", atol=_tol(1e-10, 1e-6))
    _assert_close(g2, grad_ref, f"{config_key} valueAndGrad gradient")
    assert g2.requires_grad is False

    ev = obj.evaluate(p)
    assert set(ev.keys()) == {"value", "gradient", "hessian"}
    _assert_close(ev.value, nll_ref, f"{config_key} evaluate.value")
    _assert_close(ev["value"], nll_ref, f"{config_key} evaluate['value']")
    _assert_close(ev.gradient, grad_ref, f"{config_key} evaluate.gradient")
    _assert_close(ev["gradient"], grad_ref, f"{config_key} evaluate['gradient']")
    _assert_close(ev.hessian, hess_ref, f"{config_key} evaluate.hessian")
    _assert_close(ev["hessian"], hess_ref, f"{config_key} evaluate['hessian']")
    d = ev.to_dict()
    _assert_close(d["hessian"], hess_ref, f"{config_key} evaluate.to_dict")

    ev_no_h = obj.evaluate(p, need_hessian=False)
    assert ev_no_h.hessian is None and ev_no_h["hessian"] is None
    _assert_close(ev_no_h.value, nll_ref, f"{config_key} evaluate(need_hessian=False).value")
    _assert_close(ev_no_h.gradient, grad_ref, f"{config_key} evaluate(need_hessian=False).grad")

    # 评估 Objective 后，原有 getNLL/getHessian/参数名/计划不变
    _assert_close(ana.getNLL(p), nll_ref, f"{config_key} getNLL unchanged", atol=_tol(1e-10, 1e-6))
    _assert_close(ana.getHessian(p), hess_ref, f"{config_key} getHessian unchanged")
    assert list(ana.getParamNames()) == names_before
    assert _plan_snapshot(ana) == plan_before


@pytest.mark.parametrize("config_key", ["simple", "eff2"])
def test_objective_value_is_differentiable(fresh_analysis, dev, config_key):
    """value 保持对 params 的可微 torch 图（拟合器闭包/backward 依赖）。"""
    ana = fresh_analysis(config_key)
    obj = ana.getObjective()
    p = make_params(ana, dev).clone().requires_grad_(True)

    v = obj.value(p)
    assert v.requires_grad, "Objective.value 应保持可微图"
    v.backward()
    assert p.grad is not None
    _, grad_ref = _ad_grad(ana, p.detach())
    _assert_close(p.grad, grad_ref, f"{config_key} value.backward grad")
    # 清空图后再次求值仍可重复 backward（不残留状态依赖）
    p.grad = None
    v2 = obj.value(p)
    v2.backward()
    _assert_close(p.grad, grad_ref, f"{config_key} repeated value.backward grad")

    # obj.gradient / valueAndGrad 不污染调用方图与 p.grad；返回的 value 仍可 backward
    p.grad = None
    _ = obj.gradient(p)
    assert p.grad is None, "objective.gradient 不应累积到调用方 p.grad"
    vg, gg = obj.valueAndGrad(p)
    assert p.grad is None and vg.requires_grad and not gg.requires_grad
    vg.backward()
    assert p.grad is not None and bool(torch.isfinite(p.grad).all())


# ---------------------------------------------------------------------------
# 2) FD 梯度
# ---------------------------------------------------------------------------
@pytest.mark.internal
def test_objective_gradient_matches_fd(fresh_analysis, dev):
    """NLL + 合成项的组合目标梯度对中心差分（按后端选步长/容差）。

    诊断记录（RTX 5060，simple.yml，与本测试相同的 p0）：
    - GPU 构建 NLL 绝对数值噪声使固定参考坐标的 FD 在小步长下失真：index 0/1 上
      NLL 数学梯度为 0（规范不变），h=1e-5 时 FD 噪声被放大到 rel~1e-1；
      本测试对固定参考只断言 AD == 合成项解析梯度（实测 GPU 差 ~8.1e-5，
      CPU ~2e-11）。
    - 自由坐标 θ_mass / θ_width：GPU h=3e-3 时 FD rel = 7.5e-4 / 2.4e-4；
      CPU h=1e-5 时 rel = 6.9e-9 / 2.7e-9。仍保留真实自由坐标 FD 校验。
    """
    ana = fresh_analysis("simple")
    n = ana.getNParams()
    n_vec = ana.getNVector()
    p0 = make_params(ana, dev)

    obj = ana.getObjective()
    obj.addTerm(ctpwa._internal.GaussianConstraintTerm([0], 0.5, 2.0), "c0")
    obj.addTerm(ctpwa._internal.QuadraticPenaltyTerm([1], -0.25, 1.5), "c1")
    g = obj.gradient(p0)

    # 合成项解析梯度（与 NLL 无关）：
    #   index 0: 0.5*((p-0.5)/2)^2        → d/dp = (p-0.5)/4
    #   index 1: 0.5*1.5*(p+0.25)^2       → d/dp = 1.5*(p+0.25)
    syn_g = torch.zeros_like(p0)
    syn_g[0] = (p0[0] - 0.5) / 4.0
    syn_g[1] = 1.5 * (p0[1] + 0.25)

    # 拟合约定固定参考（Re_0=1, Im_0=0）位于 index 0 与 nVector；NLL 对它们规范不变，
    # 不参与 NLL 的 FD；只断言 AD ≈ 合成项解析梯度（GPU NLL 数值残留 ~1e-4）。
    fixed_idx = sorted({i for i in (0, n_vec) if 0 <= i < n})
    free_idx = [i for i in range(n) if i not in set(fixed_idx)]
    assert free_idx, "simple 应存在自由 θ 坐标供 FD 校验"

    fixed_atol = _tol(1e-8, 1e-3)
    for i in fixed_idx:
        assert abs(float(g[i]) - float(syn_g[i])) <= fixed_atol, (
            f"fixed ref [{i}] AD={float(g[i]):.9g} vs synthetic analytic "
            f"{float(syn_g[i]):.9g} (atol={fixed_atol:g})"
        )

    # 自由坐标做真实中心差分：GPU 小 h 会被 NLL 数值噪声放大，取 h=3e-3
    # （实测 1e-4~3e-3 均可，3e-3 更抗 hybrid/float 噪声）；CPU 取 h=1e-5。
    h = _tol(1e-5, 3e-3)
    rel_tol = _tol(1e-4, 1e-2)
    for i in free_idx:
        pp = p0.clone()
        pm = p0.clone()
        pp[i] += h
        pm[i] -= h
        fd = (float(obj.value(pp)) - float(obj.value(pm))) / (2 * h)
        ad = float(g[i])
        rel = abs(ad - fd) / max(abs(fd), 1e-7)
        assert rel < rel_tol, (
            f"FD mismatch at free [{i}] (h={h:g}): AD={ad:.8g} FD={fd:.8g} "
            f"rel={rel:.2e} (tol={rel_tol:g})"
        )


# ---------------------------------------------------------------------------
# 3) NLL + 合成项混合；分析接口/计划不变
# ---------------------------------------------------------------------------
@pytest.mark.internal
def test_mixed_objective_does_not_change_analysis_or_plan(fresh_analysis, dev):
    ana = fresh_analysis("simple")
    n = ana.getNParams()
    p = make_params(ana, dev)
    plan_before = _plan_snapshot(ana)
    names_before = list(ana.getParamNames())
    nll0, grad_ad = _ad_grad(ana, p)
    H0 = ana.getHessian(p)

    obj = ana.getObjective()
    idx = [0, 2]
    center = [0.5, -0.2]
    sigma = [2.0, 0.5]
    obj.addTerm(ctpwa._internal.GaussianConstraintTerm(idx, center, sigma), "g")

    idx_t = torch.tensor(idx, dtype=torch.long, device=dev)
    d = p[idx_t] - torch.tensor(center, dtype=torch.float64, device=dev)
    s = torch.tensor(sigma, dtype=torch.float64, device=dev)
    extra_v = 0.5 * ((d / s) ** 2).sum()
    extra_g = torch.zeros_like(p)
    extra_g[idx_t] = d / (s * s)
    extra_H = torch.zeros((n, n), dtype=torch.float64, device=dev)
    extra_H[idx_t, idx_t] = 1.0 / (s * s)

    _assert_close(obj.value(p), nll0 + extra_v, "mixed objective value")
    _assert_close(obj.gradient(p), grad_ad + extra_g, "mixed objective gradient")
    _assert_close(obj.hessian(p), H0 + extra_H, "mixed objective hessian")
    _assert_close(obj.valueAndGrad(p)[0], nll0 + extra_v, "mixed valueAndGrad value")
    _assert_close(obj.valueAndGrad(p)[1], grad_ad + extra_g, "mixed valueAndGrad grad")

    # 分析本身的目标/计划/参数名完全不变
    assert _plan_snapshot(ana) == plan_before
    assert list(ana.getParamNames()) == names_before
    _assert_close(ana.getNLL(p), nll0, "mixed analysis NLL unchanged")
    _assert_close(ana.getHessian(p), H0, "mixed analysis Hessian unchanged")

    # 显式 replacement：删掉 NLL（clearTerms）后只剩合成项，Objective 可独立工作
    obj.clearTerms()
    assert list(obj.termNames) == [] and obj.hasNll is False
    obj.addTerm(ctpwa._internal.QuadraticPenaltyTerm([0], 0.5, 2.0), "q")
    _assert_close(obj.value(p), 0.5 * 2.0 * (p[0] - 0.5) ** 2, "replaced objective value")
    assert _plan_snapshot(ana) == plan_before


# ---------------------------------------------------------------------------
# 4) writeResult 不变性
# ---------------------------------------------------------------------------
def test_write_result_compatible_before_after_objective(fresh_analysis, dev, tmp_path):
    """Objective 求值前后 writeResult 的 ROOT 键/主要矩阵不变。"""
    pytest.importorskip("uproot")
    ana = fresh_analysis("simple")
    p = make_params(ana, dev)
    before = tmp_path / "before.root"
    after = tmp_path / "after.root"

    ana.writeResult(p, str(before), 0)

    obj = ana.getObjective()
    _ = obj.value(p)
    _ = obj.gradient(p)
    _ = obj.hessian(p)
    obj.addGaussianConstraint([0], 0.5, 2.0, name="c0")
    _ = obj.evaluate(p)
    _ = obj.valueAndGrad(p)

    ana.writeResult(p, str(after), 0)
    assert before.stat().st_size > 0 and after.stat().st_size > 0

    keys_before, mats_before = _root_signature(before)
    keys_after, mats_after = _root_signature(after)
    assert keys_before == keys_after, f"ROOT keys changed: {keys_before} vs {keys_after}"
    for tag, name in (("rec", "interference_rec"), ("gen", "interference_gen")):
        if tag in mats_before:
            _assert_close(
                torch.tensor(mats_after[tag]),
                torch.tensor(mats_before[tag]),
                f"ROOT {name} unchanged",
                rtol=_tol(1e-11, 1e-7),
                atol=_tol(1e-10, 1e-6),
            )
    if "integrals" in mats_before:
        for k, v in mats_before["integrals"].items():
            assert mats_after["integrals"][k] == pytest.approx(
                v, rel=_tol(1e-11, 1e-7), abs=_tol(1e-10, 1e-6)
            )


# ---------------------------------------------------------------------------
# 5) 数据/权重导出的 Objective 约束（Track B，P0）
# ---------------------------------------------------------------------------
# 约束中心/误差来自样本本身，而不是手写常数：
#   - data 侧：tests/data/test_data.dat（order [Kp,Km,eta]）的 M(Kp,Km)∈[1.45,1.85]
#     窗口均值 mu_d 与统计误差 sigma_d = std/√N（约 1.648 ± 0.006 GeV）；
#   - 权重侧：writeResult 的 saved_weight 树（逐事例四动量 + totalweight），同窗口
#     加权均值 mu_w 与 σ_w = 加权 std/√N_eff（约 1.675 ± 0.002 GeV）。
# 两个中心都落在 φ(1680) 质量（1.66 GeV）附近，用于：
#   (a) 约束 θ 参数 phi1680_mass（模型参数）；(b) 约束 nuisance 参数 mkk_weighted。
# 使用 ctpwa._internal.GaussianConstraintTerm → 标 internal。

def _data_derived_measurables(tmp_path, ana, p):
    """从 data 样本与 saved_weight 权重导出 Gaussian 约束中心/统计误差。"""
    import numpy as np
    import uproot

    from support.paths import DATA_DIR

    def _mkk(p4):
        return np.sqrt(
            np.maximum(
                p4[:, 0] ** 2 - p4[:, 1] ** 2 - p4[:, 2] ** 2 - p4[:, 3] ** 2,
                0.0,
            )
        )

    # --- data 侧：读 data 文件（order [Kp,Km,eta]） ---
    raw = np.loadtxt(DATA_DIR / "test_data.dat").reshape(-1, 3, 4)
    m_data = _mkk(raw[:, 0] + raw[:, 1])
    win_d = (m_data > 1.45) & (m_data < 1.85)
    n_d = int(win_d.sum())
    assert n_d >= 100, f"data 窗口 [1.45,1.85] 事例过少: {n_d}"
    mu_d = float(m_data[win_d].mean())
    sigma_d = float(m_data[win_d].std() / np.sqrt(n_d))
    assert 1.55 < mu_d < 1.75, (
        f"data 导出的 M(Kp,Km) 峰位 {mu_d:.4f} 不在 φ(1680) 附近，约束失去物理意义"
    )
    assert 0.0 < sigma_d < 0.05, f"data 导出统计误差异常: sigma_d={sigma_d:.4g}"

    # --- 权重侧：writeResult 的 saved_weight 树（phsp 样本逐事例权重） ---
    out = tmp_path / "data_derived_saved_weight.root"
    ana.writeResult(p, str(out), 1)
    branches = [
        "Kp_E", "Kp_px", "Kp_py", "Kp_pz",
        "Km_E", "Km_px", "Km_py", "Km_pz",
        "totalweight",
    ]
    with uproot.open(str(out)) as f:
        arr = f["saved_weight"].arrays(branches, library="np")
    kp = np.stack(
        [arr[k] for k in ("Kp_E", "Kp_px", "Kp_py", "Kp_pz")], axis=-1
    ).astype(np.float64)
    km = np.stack(
        [arr[k] for k in ("Km_E", "Km_px", "Km_py", "Km_pz")], axis=-1
    ).astype(np.float64)
    w = np.asarray(arr["totalweight"], dtype=np.float64)
    m_w = _mkk(kp + km)
    win_w = (m_w > 1.45) & (m_w < 1.85)
    n_w = int(win_w.sum())
    assert n_w >= 100, f"权重窗口 [1.45,1.85] 事例过少: {n_w}"
    ww, mm = w[win_w], m_w[win_w]
    assert float(ww.sum()) > 0, "权重窗口内 totalweight 之和非正"
    n_eff = float(ww.sum() ** 2 / (ww ** 2).sum())
    mu_w = float((ww * mm).sum() / ww.sum())
    var_w = float((ww * (mm - mu_w) ** 2).sum() / ww.sum())
    sigma_w = float(np.sqrt(var_w / n_eff))
    assert 1.55 < mu_w < 1.75, (
        f"权重导出的 M(Kp,Km) 观测值 {mu_w:.4f} 不在 φ(1680) 附近"
    )
    assert 0.0 < sigma_w < 0.05, f"权重导出统计误差异常: sigma_w={sigma_w:.4g}"
    return {
        "mu_d": mu_d,
        "sigma_d": sigma_d,
        "mu_w": mu_w,
        "sigma_w": sigma_w,
        "n_data_window": n_d,
        "n_weight_window": n_w,
        "n_eff_weight": n_eff,
    }


def _constraint_indices(ana):
    """eff2 的 θ 参数 phi1680_mass 与 Objective 参数布局下标。"""
    n_vec = ana.getNVector()
    n_theta = ana.getNFreeTheta()
    theta_names = list(ana.getParamNames())[n_vec:]
    assert len(theta_names) == n_theta and "phi1680_mass" in theta_names, (
        f"eff2 θ 参数布局异常: {theta_names}"
    )
    theta_idx = 2 * n_vec + theta_names.index("phi1680_mass")
    return theta_idx


@pytest.mark.internal
def test_data_derived_gaussian_constraint_terms(fresh_analysis, dev, tmp_path):
    """数据/权重导出的 Gaussian 约束：value/grad/Hessian、NLL 混合、nuisance 布局与非法参数。"""
    pytest.importorskip("uproot")
    ana = fresh_analysis("eff2")
    n_model = ana.getNParams()
    p = make_params(ana, dev, seed=42)
    meas = _data_derived_measurables(tmp_path, ana, p)
    mu_d, sigma_d = meas["mu_d"], meas["sigma_d"]
    mu_w, sigma_w = meas["mu_w"], meas["sigma_w"]
    theta_idx = _constraint_indices(ana)
    ctx = {
        "config": "eff2",
        "backend": ctpwa.backend(),
        "mu_d": round(mu_d, 5),
        "sigma_d": round(sigma_d, 5),
        "mu_w": round(mu_w, 5),
        "sigma_w": round(sigma_w, 5),
    }

    # ---- (1) 模型参数（θ）上的数据导出约束：NLL + 解析高斯项 ----
    nll0, grad_nll = _ad_grad(ana, p)
    H0 = ana.getHessian(p)
    obj = ana.getObjective()
    obj.addTerm(
        ctpwa._internal.GaussianConstraintTerm([theta_idx], mu_d, sigma_d),
        "data_phi1680_mass",
    )
    assert list(obj.termNames) == ["nll", "data_phi1680_mass"], list(obj.termNames)
    d = p[theta_idx] - mu_d
    extra_v = 0.5 * (d / sigma_d) ** 2
    extra_g = torch.zeros_like(p)
    extra_g[theta_idx] = d / sigma_d ** 2
    extra_H = torch.zeros_like(H0)
    extra_H[theta_idx, theta_idx] = 1.0 / sigma_d ** 2
    _assert_close(
        obj.value(p), nll0 + extra_v,
        f"data-derived θ constraint value (θ_idx={theta_idx}); {ctx}",
    )
    _assert_close(
        obj.gradient(p), grad_nll + extra_g,
        f"data-derived θ constraint gradient; {ctx}",
    )
    _assert_close(
        obj.hessian(p), H0 + extra_H,
        f"data-derived θ constraint hessian; {ctx}",
    )

    # 约束中心处：高斯项为 0 → 目标值/梯度应严格退化为 NLL
    p_at = p.clone()
    p_at[theta_idx] = mu_d
    nll_at, grad_at = _ad_grad(ana, p_at)
    _assert_close(
        obj.value(p_at), nll_at,
        f"constraint center value == NLL (θ_idx={theta_idx}, mu_d={mu_d:.6g}); {ctx}",
    )
    _assert_close(
        obj.gradient(p_at), grad_at,
        f"constraint center gradient == NLL grad; {ctx}",
    )

    # 混合目标保持可微（拟合器闭包依赖）
    pr = p.clone().requires_grad_(True)
    v = obj.value(pr)
    assert v.requires_grad, "NLL + 数据导出约束 value 必须保持可微"
    v.backward()
    _assert_close(
        pr.grad, grad_nll + extra_g,
        f"mixed data-derived constraint value.backward; {ctx}",
    )

    # ---- (2) nuisance 参数上的权重导出约束 ----
    obj_n = ana.getObjective(nuisance_names=["mkk_weighted"])
    assert obj_n.nParams == n_model + 1
    assert obj_n.nModelParams == n_model and obj_n.nNuisanceParams == 1
    assert list(obj_n.paramNames) == _full_model_names(ana) + ["mkk_weighted"], (
        f"nuisance 参数布局异常: {list(obj_n.paramNames)}"
    )
    assert list(obj_n.nuisanceNames) == ["mkk_weighted"]
    nuis_idx = obj_n.nModelParams
    obj_n.addTerm(
        ctpwa._internal.GaussianConstraintTerm([nuis_idx], mu_w, sigma_w),
        "weighted_mkk_peak",
    )
    assert list(obj_n.termNames) == ["nll", "weighted_mkk_peak"], list(obj_n.termNames)
    p_n = torch.cat(
        [p, torch.tensor([mu_w], dtype=torch.float64, device=dev)]
    )
    # nuisance 位于加权中心：约束项为 0 → 值/模型块梯度/模型块 Hessian 与 NLL 一致
    _assert_close(
        obj_n.value(p_n), nll0,
        f"nuisance at weighted center value; {ctx}",
    )
    g_n = obj_n.gradient(p_n)
    assert tuple(g_n.shape) == (n_model + 1,), (
        f"nuisance gradient 形状 {tuple(g_n.shape)} != ({n_model + 1},); {ctx}"
    )
    _assert_close(g_n[:n_model], grad_nll, f"nuisance model gradient block; {ctx}")
    assert abs(float(g_n[nuis_idx])) <= _tol(1e-12, 1e-7), (
        f"nuisance 中心处梯度应为 0，实际 {float(g_n[nuis_idx]):.3e}; {ctx}"
    )
    H_n = obj_n.hessian(p_n)
    assert tuple(H_n.shape) == (n_model + 1, n_model + 1)
    _assert_close(H_n[:n_model, :n_model], H0, f"nuisance model Hessian block; {ctx}")
    assert abs(float(H_n[nuis_idx, nuis_idx]) - 1.0 / sigma_w ** 2) <= _tol(
        1e-6, 1e-2
    ) * (1.0 / sigma_w ** 2), (
        f"nuisance Hessian 对角应 1/σ²={1.0 / sigma_w ** 2:.6g}，"
        f"实际 {float(H_n[nuis_idx, nuis_idx]):.6g}; {ctx}"
    )
    cross = H_n[:n_model, nuis_idx].abs().max()
    assert float(cross) <= _tol(1e-12, 1e-7), (
        f"模型-nuisance Hessian 交叉块应为 0，实际 max={float(cross):.3e}; {ctx}"
    )
    # nuisance 偏离中心 3σ：约束项应贡献 0.5*3² = 4.5
    p_n_off = p_n.clone()
    p_n_off[nuis_idx] = mu_w + 3.0 * sigma_w
    _assert_close(
        obj_n.value(p_n_off), nll0 + 4.5,
        f"nuisance offset 3σ constraint value; {ctx}",
    )

    # ---- (3) 非法参数/下标/名称显式报错 ----
    with pytest.raises((ValueError, RuntimeError)):
        ctpwa._internal.GaussianConstraintTerm([theta_idx], mu_d, 0.0)
    with pytest.raises((ValueError, RuntimeError)):
        ctpwa._internal.GaussianConstraintTerm([theta_idx], mu_d, -sigma_d)
    with pytest.raises((ValueError, RuntimeError)):
        ctpwa._internal.QuadraticPenaltyTerm([-1], mu_d, 1.0)

    obj_bad_idx = ana.getObjective(include_nll=False)
    obj_bad_idx.addTerm(
        ctpwa._internal.GaussianConstraintTerm([n_model], mu_d, sigma_d)
    )
    with pytest.raises((RuntimeError, IndexError), match="out of range"):
        obj_bad_idx.value(p)

    obj_dup = ana.getObjective()
    obj_dup.addTerm(
        ctpwa._internal.GaussianConstraintTerm([theta_idx], mu_d, sigma_d), "prior"
    )
    with pytest.raises(RuntimeError, match="duplicate term name"):
        obj_dup.addTerm(
            ctpwa._internal.GaussianConstraintTerm([theta_idx], mu_d, sigma_d), "prior"
        )

    model_names = _full_model_names(ana)
    for bad_names in ([""], ["dup", "dup"], [model_names[0]], [model_names[-1]]):
        with pytest.raises(RuntimeError):
            ana.getObjective(nuisance_names=bad_names)

    # 参数向量形状 / dtype 校验（数据约束不改变 Objective 的参数校验口径）
    with pytest.raises(RuntimeError):
        obj_n.value(p_n[:-1])
    with pytest.raises(RuntimeError):
        obj_n.value(p_n.float())


@pytest.mark.internal
def test_data_derived_constraint_preserves_analysis_and_write_result(
    fresh_analysis, dev, tmp_path
):
    """数据/权重导出的约束混合目标求值后：NLL/Hessian/计划/writeResult 均不变。"""
    pytest.importorskip("uproot")
    ana = fresh_analysis("eff2")
    p = make_params(ana, dev, seed=42)

    # 先做权重导出（内部会 writeResult flag=1），再做前后快照，避免把写权重副作用
    # 误算到 Objective 头上。
    meas = _data_derived_measurables(tmp_path, ana, p)
    mu_d, sigma_d = meas["mu_d"], meas["sigma_d"]
    mu_w, sigma_w = meas["mu_w"], meas["sigma_w"]
    theta_idx = _constraint_indices(ana)

    before = tmp_path / "before_data_derived.root"
    ana.writeResult(p, str(before), 0)
    plan_before = _plan_snapshot(ana)
    names_before = list(ana.getParamNames())
    nll0, grad0 = _ad_grad(ana, p)
    H0 = ana.getHessian(p)

    obj = ana.getObjective(nuisance_names=["mkk_weighted"])
    nuis_idx = obj.nModelParams
    obj.addTerm(
        ctpwa._internal.GaussianConstraintTerm([theta_idx], mu_d, sigma_d),
        "data_phi1680_mass",
    )
    obj.addTerm(
        ctpwa._internal.GaussianConstraintTerm([nuis_idx], mu_w, sigma_w),
        "weighted_mkk_peak",
    )
    p_n = torch.cat(
        [p, torch.tensor([mu_w + sigma_w], dtype=torch.float64, device=dev)]
    )
    # 混合目标全路径求值
    _ = obj.value(p_n)
    _ = obj.gradient(p_n)
    _ = obj.hessian(p_n)
    _ = obj.valueAndGrad(p_n)
    _ = obj.evaluate(p_n)

    ctx = {
        "config": "eff2",
        "backend": ctpwa.backend(),
        "terms": list(obj.termNames),
        "theta_idx": theta_idx,
        "nuis_idx": nuis_idx,
    }
    # 分析对象本身不变
    assert _plan_snapshot(ana) == plan_before, f"fit_plan 被 Objective 求值改变; {ctx}"
    assert list(ana.getParamNames()) == names_before, f"paramNames 被改变; {ctx}"
    _assert_close(ana.getNLL(p), nll0, f"getNLL unchanged after data constraints; {ctx}")
    _assert_close(
        ana.getHessian(p), H0, f"getHessian unchanged after data constraints; {ctx}"
    )

    # writeResult 产物不变（键集合、rec/gen 矩阵、integrals）
    after = tmp_path / "after_data_derived.root"
    ana.writeResult(p, str(after), 0)
    assert before.stat().st_size > 0 and after.stat().st_size > 0
    keys_before, mats_before = _root_signature(before)
    keys_after, mats_after = _root_signature(after)
    assert keys_before == keys_after, (
        f"ROOT keys changed: {keys_before} vs {keys_after}; {ctx}"
    )
    for tag, name in (("rec", "interference_rec"), ("gen", "interference_gen")):
        if tag in mats_before:
            _assert_close(
                torch.tensor(mats_after[tag]),
                torch.tensor(mats_before[tag]),
                f"ROOT {name} unchanged; {ctx}",
                rtol=_tol(1e-11, 1e-7),
                atol=_tol(1e-10, 1e-6),
            )
    if "integrals" in mats_before:
        for k, v in mats_before["integrals"].items():
            assert mats_after["integrals"][k] == pytest.approx(
                v, rel=_tol(1e-11, 1e-7), abs=_tol(1e-10, 1e-6)
            ), f"ROOT integrals[{k}] changed: {v} -> {mats_after['integrals'][k]}; {ctx}"
