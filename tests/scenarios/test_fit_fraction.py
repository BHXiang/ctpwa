"""L3 fit fraction / 效率 / 干涉矩阵与参数误差过程。

覆盖：
- getEfficiency / getFitFractions 的归一化、同源样本、truth/phsp 权重与矩阵 API 自洽；
- writeResult 的 interference_rec/gen 归一化表、saved_weight 对角互证；
- 误差矩阵 vs 独立 FD、协方差缩放、写 ROOT、多 LS 分波不越界；
- 矩阵不变量（归一化/闭包/Cauchy–Schwarz/PSD/规范不变/独立 kernel 路径）与 60-toy 误差检验；
- example/read_interference.py 逐波效率公式回归。

抓的 bug：fit fraction 分母口径错、效率漏掉 W_rec/W_gen 因子、矩阵未清零/非对称、
误差传播用条件协方差代替边际协方差、权重文件/ROOT 写错、多 LS 分波越界。

输出全部写 ``tmp_path``；后端通用（``dev`` fixture）。API/早退/非 PD Hessian 等
接口合同在 functional/test_fit_fraction_api.py。
迁移自 tests/test_efficiency.py / test_interference.py / test_matrix_errors.py /
test_matrix_validation.py / test_read_interference_example.py（保留原测试名）。
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch

import ctpwa

from support.asserts import assert_close
from support.configs import (
    absolutize_data_paths,
    derive_config,
    read_config,
    write_config,
)
from support.params import coupling_from_params, make_params
from support.paths import CONFIGS_DIR, DATA_DIR, EXAMPLE_DIR
from support.root_io import (
    fit_fraction_matrix,
    matrix_errors,
    read_interference_matrix,
    read_root_matrices,
    read_saved_weight,
    resident_phsp_numpy,
)


# ============================================================
# 共享 helper（配置派生 / 已知样本 / 归一化）
# ============================================================

def _data_override_config(tmp_path, base: str, overrides: dict, name: str) -> Path:
    """复制 base config，替换 Data 段已有键 / 在 phsp_truth 后插入新键。

    每个 override 必须命中（避免静默 replace）；数据路径转绝对路径以脱离 cwd，
    写回后用 DecayInfo 校验。
    """
    pending = dict(overrides)
    out = []
    applied = set()
    for line in read_config(base).splitlines():
        key = None
        if line.startswith("  ") and ":" in line:
            key = line[2:].split(":", 1)[0].strip()
        if key in pending:
            out.append(f"  {key}: {pending.pop(key)}")
            applied.add(key)
        else:
            out.append(line)
    if pending:
        idx = next(i for i, l in enumerate(out) if l.startswith("  phsp_truth:"))
        for k, v in pending.items():
            out.insert(idx + 1, f"  {k}: {v}")
            applied.add(k)
    assert applied == set(overrides), (
        f"{name}: 未应用的 Data 覆盖: {sorted(set(overrides) - applied)}"
    )
    text = absolutize_data_paths("\n".join(out) + "\n")
    path = write_config(Path(tmp_path) / name, text)
    info = ctpwa.decayinfo(str(path))
    assert info.isValid(), f"派生配置无效: {path}; errors={list(info.errors())}"
    return path


def _truth_events(n_per_event=3):
    """eff.yml 的 Data.order 是 3 个末态粒子 → test_phsp.dat 每 3 行一个事例。"""
    lines = (DATA_DIR / "test_phsp.dat").read_text().splitlines()
    return [lines[i:i + n_per_event] for i in range(0, len(lines), n_per_event)]


def _norm(M):
    """归一化干涉矩阵：W = Σ_i M_ii + Σ_{i<j} M_ij（对称矩阵 2Re 只计一次）。"""
    return M / (np.diag(M).sum() + np.triu(M, 1).sum())


def _matrix_total(M):
    return M.diagonal().sum() + np.triu(M, 1).sum()


def _coupling(ana, dev, seed=5, scale=1.0, phase=0.0):
    """矩阵校验用耦合点：make_params(seed) → 复耦合（可整体缩放/加相位）。"""
    cpl = coupling_from_params(ana, make_params(ana, dev, seed=seed), device=dev)
    return (cpl * scale * np.exp(1j * phase)).contiguous()


# ============================================================
# 1) 效率与 fit fraction（tests/test_efficiency.py）
# ============================================================

def test_efficiency_same_file_center_is_one(fresh_analysis, dev):
    """phsp 与 phsp_truth 同一文件时，每个分波效率必须严格为 1。"""
    ana = fresh_analysis("eff")
    params = make_params(ana, dev)
    eff = ana.getEfficiency(coupling_from_params(ana, params, device=dev))
    assert eff.dtype == torch.float64
    assert eff.ndim == 2 and eff.shape[1] == 2 and eff.shape[0] >= 1
    center, error = eff[:, 0].cpu(), eff[:, 1].cpu()
    assert torch.all(torch.abs(center - 1.0) < 1e-4), center.tolist()
    assert torch.all(error > 0), error.tolist()
    assert torch.all(error < 0.5), error.tolist()


def test_truth_weights_uniform_equals_unweighted(tmp_path, fresh_analysis, dev):
    """常数 truth 权重只改整体标度（Σw 相消）→ 份额/效率连误差都必须不变。

    用 eff2（双波）而不是 eff：单波时 FF≡1，任何权重都"相等"，测不出东西。
    """
    base = fresh_analysis("eff2")
    p0 = make_params(base, dev, seed=11)
    c0 = coupling_from_params(base, p0, device=dev)
    ff0, eff0 = base.getFitFractions(c0), base.getEfficiency(c0)

    ana = fresh_analysis(str(_data_override_config(
        tmp_path, "eff2", {"phsp_truth_weights": "[2.5]"}, "eff2_truthw.yml")))
    p1 = make_params(ana, dev, seed=11)
    c1 = coupling_from_params(ana, p1, device=dev)
    ff1, eff1 = ana.getFitFractions(c1), ana.getEfficiency(c1)

    assert torch.allclose(ff0, ff1, rtol=1e-6, atol=1e-9), (ff0, ff1)
    assert torch.allclose(eff0, eff1, rtol=1e-6, atol=1e-9), (eff0, eff1)


def test_phsp_weights_uniform_equals_unweighted(tmp_path, fresh_analysis, dev):
    """常数 phsp 权重进入效率分子（此前只进 NLL 归一化）→ 比值仍应不变。"""
    base = fresh_analysis("eff2")
    p0 = make_params(base, dev, seed=3)
    eff0 = base.getEfficiency(coupling_from_params(base, p0, device=dev))

    ana = fresh_analysis(str(_data_override_config(
        tmp_path, "eff2", {"phsp_weights": "[0.4]"}, "eff2_phspw.yml")))
    p1 = make_params(ana, dev, seed=3)
    eff1 = ana.getEfficiency(coupling_from_params(ana, p1, device=dev))

    assert torch.allclose(eff0, eff1, rtol=1e-6, atol=1e-9), (eff0, eff1)


def test_truth_weights_equal_repeated_events(tmp_path, fresh_analysis, dev):
    """整型权重 w ⇔ 把该事例重复 w 次：份额/效率的中心值必须一致。

    这验证了 Σ w|A|² / Σ w 的加权口径（含 Jacobian 扰动积分）实现正确。
    用 eff2（双波）才能让 FF 依赖 truth 分布；否则 FF≡1，权重被丢掉也测不出来
    —— 所以另外断言加权结果确实偏离等权结果。
    注意 MC 统计误差**不**等价：加权按重要性权重的二阶矩 Σ(w|A|²)²，
    重复事例则是多重数口径 Σ w|A|⁴ —— 本测试只比较中心值与 FF 参数误差。
    """
    events = _truth_events()
    w = [1 + (i % 3) for i in range(len(events))]

    wpath = tmp_path / "truth_w.dat"
    wpath.write_text("\n".join(str(x) for x in w) + "\n")
    dup = tmp_path / "truth_dup.dat"
    with dup.open("w") as f:
        for ev, wi in zip(events, w):
            for _ in range(wi):
                f.write("\n".join(ev) + "\n")

    ana_w = fresh_analysis(str(_data_override_config(
        tmp_path, "eff2", {"phsp_truth_weights": f'[dat, "{wpath}"]'}, "eff2_w.yml")))
    ana_d = fresh_analysis(str(_data_override_config(
        tmp_path, "eff2", {"phsp_truth": f'[dat, "{dup}"]'}, "eff2_dup.yml")))
    base = fresh_analysis("eff2")

    pw, pd = make_params(ana_w, dev, seed=5), make_params(ana_d, dev, seed=5)
    cpl_w = coupling_from_params(ana_w, pw, device=dev)
    cpl_d = coupling_from_params(ana_d, pd, device=dev)
    ffw = ana_w.getFitFractions(cpl_w)
    ffd = ana_d.getFitFractions(cpl_d)
    effw = ana_w.getEfficiency(cpl_w)
    effd = ana_d.getEfficiency(cpl_d)
    ff0 = base.getFitFractions(
        coupling_from_params(base, make_params(base, dev, seed=5), device=dev))

    # 权重必须真的被用上：非均匀权重相对等权确实把 FF 移开了
    assert float((ffw[:, 0] - ff0[:, 0]).abs().max()) > 1e-4
    # 中心值: Σ w·f 与 Σ_{重复} f 只差浮点累加顺序
    assert torch.allclose(ffw[:, 0], ffd[:, 0], rtol=1e-8, atol=1e-12)
    assert torch.allclose(effw[:, 0], effd[:, 0], rtol=1e-8, atol=1e-12)
    # FF 参数误差: 同一个 Hessian × 同一批扰动积分 → 也一致
    assert torch.allclose(ffw[:, 1], ffd[:, 1], rtol=1e-6, atol=1e-9)
    assert torch.all(torch.isfinite(ffw)) and torch.all(torch.isfinite(effw))


def test_fit_fraction_matrix_matches_api_and_total(fresh_analysis, dev):
    """getFitFractionMatrix: 对角/非对角口径自洽 + Σ_i I_i + Σ_{i<j} I_ij = ∫|ΣA|²。

    同时在 eff2 上核对（该 config 的 phsp 与 phsp_truth 指向同一文件，因此
    驻留 phsp 振幅就是 truth 样本的振幅，|ΣA|² 可以直接用 getPhspTensor 重建）。
    """
    ana = fresh_analysis("eff2")
    params = make_params(ana, dev, seed=17)
    cpl = coupling_from_params(ana, params, device=dev)

    M = fit_fraction_matrix(ana, cpl)
    n = M.shape[0]
    assert M.dtype == torch.float64 and n == ana.getNVector()

    # 对称 + ctpwa 口径（非相干分母）与 getFitFractions 一致
    assert torch.allclose(M, M.T, rtol=0, atol=1e-9)
    ff = ana.getFitFractions(cpl)[:, 0]
    assert torch.allclose(M.diagonal() / M.diagonal().sum(), ff, rtol=1e-9, atol=0)

    # 相干分母: W = Σ_i M_ii + Σ_{i<j} M_ij（非对角已是 2Re，不能再全矩阵求和）
    W = float(M.diagonal().sum())
    for i in range(n):
        for j in range(i + 1, n):
            W += float(M[i][j])

    nsl = ana.getSLVectors().tolist()
    A = resident_phsp_numpy(ana).reshape(-1, sum(nsl))
    v = ana.getExtendedVector(cpl).cpu().numpy().astype(np.complex128).reshape(-1)
    S = A * v
    off = [0]
    for k in nsl:
        off.append(off[-1] + k)
    W_ref = float((abs(sum(S[:, off[i]:off[i + 1]].sum(1)
                         for i in range(len(nsl)))) ** 2).sum())
    assert abs(W - W_ref) / W_ref < 1e-10, (W, W_ref)

    # tf-pwa 口径: Σ_i FF_i + Σ_{i<j} FF_ij = 1（表闭合）
    ff_ij = sum(float(M[i][j]) for i in range(n) for j in range(i + 1, n)) / W
    assert abs((float(M.diagonal().sum()) / W) + ff_ij - 1.0) < 1e-12


def test_fit_fraction_matrix_empty_without_truth(fresh_analysis, dev):
    """缺 phsp_truth → 返回空 [0,0]（与 getFitFractions 的早退一致）。"""
    ana = fresh_analysis("simple")
    cpl = coupling_from_params(ana, make_params(ana, dev), device=dev)
    M = fit_fraction_matrix(ana, cpl)
    assert tuple(M.shape) == (0, 0)


def test_fit_fraction_matrix_phsp_sample_matches_truth(fresh_analysis, dev):
    """sample="phsp" 与 "truth"：eff2 两样本同文件 → 矩阵必须一致。

    真实分析里两者差的就是效率（P_ii = ε_i·T_ii）；这里锁住同源时的一致性，
    防止 sample 参数接错样本或权重。
    """
    ana = fresh_analysis("eff2")
    cpl = coupling_from_params(ana, make_params(ana, dev, seed=23), device=dev)
    M_t = fit_fraction_matrix(ana, cpl)                     # 默认 truth
    M_p = fit_fraction_matrix(ana, cpl, sample="phsp")
    assert tuple(M_p.shape) == tuple(M_t.shape)
    assert torch.allclose(M_t, M_p, rtol=1e-10, atol=1e-9)


def test_write_result_interference_equals_matrix(tmp_path, fresh_analysis, dev):
    """writeResult 的 interference_rec == getFitFractionMatrix("phsp") / W_rec。

    ROOT 里存的是"重建侧（带效率 MC）的归一化表"，对角是 F_i^rec、非对角是
    I_ij^rec，分母 = W_rec = ∫ε|ΣA|²。文档 doc/branching_fraction_recipe.md 的
    换算就建立在这个恒等式上。
    """
    uproot = pytest.importorskip("uproot")
    ana = fresh_analysis("eff2")
    params = make_params(ana, dev, seed=29)
    cpl = coupling_from_params(ana, params, device=dev)

    M = fit_fraction_matrix(ana, cpl, sample="phsp")
    n = M.shape[0]
    W = float(M.diagonal().sum())
    for i in range(n):
        for j in range(i + 1, n):
            W += float(M[i][j])

    out = tmp_path / "wr.root"
    ana.writeResult(params.detach(), str(out), 0)
    root_mat = torch.tensor(
        read_interference_matrix(out, "interference_rec"), dtype=torch.float64
    )

    assert torch.allclose(root_mat, M / W, rtol=1e-10, atol=1e-12), (root_mat, M / W)
    # 表闭合：Σ diag + Σ_{i<j} offdiag = 1（注意别用 M.sum()：对称矩阵的
    # 2Re 在两个三角各存一份，全矩阵求和会重复计入干涉项）
    closed = float(root_mat.diagonal().sum())
    for i in range(n):
        for j in range(i + 1, n):
            closed += float(root_mat[i][j])
    assert abs(closed - 1.0) < 1e-9, closed


def test_efficiency_equals_matrix_ratio(fresh_analysis, dev):
    """getEfficiency 与矩阵 API 的互检：eff_i ≡ (P_ii/N_p)/(T_ii/N_t)。

    这条恒等式把"效率"和两个矩阵钉在一起（也就是 doc/branching_fraction_recipe.md
    里的 r_i）。注意 r_i = ε_i^abs/ε_all —— cut 后的样本分布 ∝ εdΦ/∫ε，
    样本内平均天然带 1/ε_all；eff2 两样本同文件（ε≡1）时 r_i 恰好是 ε_i。
    """
    ana = fresh_analysis("eff2")
    cpl = coupling_from_params(ana, make_params(ana, dev, seed=31), device=dev)
    eff = ana.getEfficiency(cpl)[:, 0]
    T = fit_fraction_matrix(ana, cpl)
    P = fit_fraction_matrix(ana, cpl, sample="phsp")
    # eff2：phsp 与 phsp_truth 同文件 → N_p == N_t
    ratio = P.diagonal() / T.diagonal()
    assert torch.allclose(eff, ratio, rtol=1e-10, atol=1e-12), (eff, ratio)


# ============================================================
# 2) writeResult 干涉矩阵（tests/test_interference.py）
# ============================================================

def test_write_result_interference_is_normalized(tmp_path, fresh_analysis, dev):
    """干涉矩阵从零累加：有限/对称/归一化，且对角与 saved_weight 权重一致。"""
    uproot = pytest.importorskip("uproot")
    ana = fresh_analysis("no_trans")
    params = make_params(ana, dev)
    out = tmp_path / "interference.root"
    ana.writeResult(params, str(out), 1)

    saved = read_saved_weight(out)
    matrix = read_interference_matrix(out, "interference_rec")
    weight_names = list(saved["weights"].keys())
    assert len(weight_names) == matrix.shape[0]

    # totalweight 的积分等于 dataIntegral；weight_i / dataIntegral 的积分
    # 与干涉矩阵对角元 ∫|A_i|² / ∫|ΣA|² 是同一个量。
    data_integral = float(saved["totalweight"].sum())
    assert data_integral > 0
    expected_diag = np.array([
        float(saved["weights"][name].sum()) / data_integral
        for name in weight_names
    ])

    assert np.isfinite(matrix).all(), f"干涉矩阵含非有限值:\n{matrix}"
    np.testing.assert_allclose(matrix, matrix.T, rtol=0, atol=0)
    np.testing.assert_allclose(np.diag(matrix), expected_diag, rtol=1e-10, atol=1e-12)
    assert (np.diag(matrix) >= 0).all()

    # 非对角元本身已含因子 2，且 ROOT 矩阵对称存储两份；总强度应为
    # Σ_i M_ii + Σ_{i<j} M_ij = ∫|ΣA|² / ∫|ΣA|² = 1。
    total = np.diag(matrix).sum() + np.triu(matrix, 1).sum()
    assert total == pytest.approx(1.0, rel=1e-10, abs=1e-12)


def test_write_result_interference_rec_gen(tmp_path, fresh_analysis, dev):
    """weight_best.root 里的两张干涉矩阵：rec / gen，各自除以本样本的 W。

    - interference_rec = P_ij / W_rec（重建侧，带效率 MC）
    - interference_gen = T_ij / W_gen（产生侧 truth/无效率 MC）
    - integrals 树：N_rec/W_rec/N_gen/W_gen/npartials（乘回去就是原始积分）
    - 两张表都满足 trace + Σ_{i<j} = 1；对角即文献口径的 F_i，非对角即 I_ij
    """
    uproot = pytest.importorskip("uproot")
    ana = fresh_analysis("eff2")                      # phsp_truth 与 phsp 同文件
    params = make_params(ana, dev)
    cpl = coupling_from_params(ana, params, device=dev)

    out = tmp_path / "interf_rec_gen.root"
    ana.writeResult(params, str(out), 0)

    mats = read_root_matrices(out)
    keys = mats["_keys"]
    assert {"interference_rec", "interference_gen", "integrals"} <= keys
    assert "interference" not in keys          # 旧名已删除
    assert "amplitude_names" not in keys       # 冗余名字表已删除
    R, G = mats["rec"], mats["gen"]
    meta = mats["integrals"]

    # 归一化表：闭合到 1
    assert _matrix_total(R) == pytest.approx(1.0, rel=1e-12, abs=1e-12)
    assert _matrix_total(G) == pytest.approx(1.0, rel=1e-12, abs=1e-12)

    # 与矩阵 API 一致：M / W
    P_api = fit_fraction_matrix(ana, cpl, sample="phsp").cpu().numpy()
    T_api = fit_fraction_matrix(ana, cpl, sample="truth").cpu().numpy()
    np.testing.assert_allclose(R, P_api / _matrix_total(P_api), rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(G, T_api / _matrix_total(T_api), rtol=1e-10, atol=1e-12)

    # integrals 树里的 W 就是分母（乘回矩阵 = 原始积分）
    assert float(meta["W_rec"]) == pytest.approx(_matrix_total(P_api), rel=1e-10)
    assert float(meta["W_gen"]) == pytest.approx(_matrix_total(T_api), rel=1e-10)
    assert float(meta["N_rec"]) == float(meta["N_gen"])   # eff2: 同一文件
    assert int(meta["npartials"]) == R.shape[0]


# ============================================================
# 3) 误差矩阵（tests/test_matrix_errors.py）
# ============================================================

def _spd_hessian(nf, seed=0):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(nf, nf))
    return A @ A.T + nf * np.eye(nf)


def _full_hessian(ana, dev, seed=0):
    """SPD Hessian：耦合自由块 **与 θ 块联合**（含耦合-θ 相关）。

    旧版把 θ 块留成单位阵且耦合-θ 块为 0，此时边际协方差 == 条件协方差，
    条件协方差的 bug 测不出来。这里用联合 SPD 随机块做回归。
    返回 (H, free_all)，free_all = 耦合自由方向 + 全部 θ 方向。
    """
    n, nθ = ana.getNVector(), ana.getNFreeTheta()
    free_c = [j for j in range(2 * n) if j not in (0, n)]
    free_all = free_c + [2 * n + k for k in range(nθ)]
    H = np.eye(2 * n + nθ)
    H[np.ix_(free_all, free_all)] = _spd_hessian(len(free_all), seed)
    return torch.tensor(H, dtype=torch.float64).to(dev), free_all


def _reference(ana, p, free_all, dev):
    """独立参考实现：耦合 + θ 全列中心差分，同一套归一化口径。"""
    n, nθ = ana.getNVector(), ana.getNFreeTheta()
    pc = p.detach().cpu().numpy()

    def mats(pu):
        # 必须传完整 unified params：cpl 接口会用配置初值覆盖 θ，θ 导数会全 0。
        return (_norm(fit_fraction_matrix(ana, pu, sample="phsp").numpy()),
                _norm(fit_fraction_matrix(ana, pu, sample="truth").numpy()))

    Jr, Jg = [], []
    for gidx in free_all:
        is_theta = gidx >= 2 * n
        eps = (1e-5 * max(abs(float(pc[gidx])), 1e-3) if is_theta
               else 5e-6 * max(abs(float(pc[gidx])), 1.0))
        pp, pm = p.clone(), p.clone()
        pp[gidx] += eps
        pm[gidx] -= eps
        Rp, Gp = mats(pp)
        Rm, Gm = mats(pm)
        Jr.append((Rp - Rm) / (2 * eps))
        Jg.append((Gp - Gm) / (2 * eps))
    return np.array(Jr), np.array(Jg), free_all


def _free_cov(ana, H, free_all):
    """全部自由方向（耦合 + θ）的联合协方差 inv(H[free_all, free_all])。"""
    Hf = H.detach().cpu().numpy()[np.ix_(free_all, free_all)]
    return np.linalg.inv(Hf)


def test_error_matrices_match_independent_fd(tmp_path, fresh_analysis, dev):
    """误差矩阵与独立实现一致（coupling + θ 全列 FD + 联合 Hessian 全协方差）。

    参考 FD 用 precision:double 配置计算（hybrid 的 float2 振幅会让 θ 小步长
    中心差分的舍入噪声放大到 1e-4 量级）；再验证 hybrid 实际误差与同一 double
    参考在 float2 舍入量级内一致，覆盖混合精度 θ 交叉核路径。
    """
    cfg_d = derive_config(tmp_path, "eff2", prepend="precision: double\n",
                          name="eff2_double.yml")
    ana = fresh_analysis(str(cfg_d))
    p = make_params(ana, dev, seed=61)
    H, free = _full_hessian(ana, dev)
    err_rec, err_gen = matrix_errors(ana, p, H)
    assert err_rec.shape == err_gen.shape == (ana.getNVector(), ana.getNVector())

    cov = _free_cov(ana, H, free)
    Jr, Jg, _ = _reference(ana, p, free, dev)
    sig = lambda J: np.sqrt(np.einsum("k...,kl,l...->...", J, cov, J))
    np.testing.assert_allclose(err_rec.numpy(), sig(Jr), rtol=1e-6, atol=1e-12)
    np.testing.assert_allclose(err_gen.numpy(), sig(Jg), rtol=1e-6, atol=1e-12)

    # hybrid（float2 A）的 θ 交叉核与 double 参考在 float2 舍入量级内一致。
    cfg_h = derive_config(tmp_path, "eff2", prepend="precision: hybrid\n",
                          name="eff2_hybrid.yml")
    ana_h = fresh_analysis(str(cfg_h))
    er_h, eg_h = matrix_errors(ana_h, p, H)
    np.testing.assert_allclose(er_h.numpy(), err_rec.numpy(), rtol=2e-4, atol=1e-6)
    np.testing.assert_allclose(eg_h.numpy(), err_gen.numpy(), rtol=2e-4, atol=1e-6)


def test_error_scales_with_covariance(fresh_analysis, dev):
    """H → 4H ⇒ cov → cov/4 ⇒ σ → σ/2（纯代数，不依赖物理点）。"""
    ana = fresh_analysis("eff2")
    p = make_params(ana, dev, seed=61)
    H, _ = _full_hessian(ana, dev)
    e1, _ = matrix_errors(ana, p, H)
    e4, _ = matrix_errors(ana, p, 4.0 * H)
    m = e1.numpy() > 1e-10
    assert m.sum() > 0
    np.testing.assert_allclose(e4.numpy()[m] / e1.numpy()[m], 0.5, rtol=1e-6)


def test_errors_written_to_root(tmp_path, fresh_analysis, dev):
    """writeResult 写出的 interference_*_err 与 API 一致，且非负、对称。"""
    uproot = pytest.importorskip("uproot")
    ana = fresh_analysis("eff2")
    p = make_params(ana, dev, seed=17)
    H, _ = _full_hessian(ana, dev, seed=3)
    out = tmp_path / "err.root"
    ana.writeResult(p, str(out), 0, [], H)

    mats = read_root_matrices(out)
    assert {"interference_rec_err", "interference_gen_err"} <= mats["_keys"]
    Er, Eg = mats["rec_err"], mats["gen_err"]
    Vr, Vg = mats["rec"], mats["gen"]

    api_r, api_g = matrix_errors(ana, p, H)
    # FD 依赖原子累加顺序（CPU 后端并行规约），两次调用差 ~1e-10 相对；给 1e-6
    np.testing.assert_allclose(Er, api_r.numpy(), rtol=1e-6, atol=1e-12)
    np.testing.assert_allclose(Eg, api_g.numpy(), rtol=1e-6, atol=1e-12)
    for E, V in ((Er, Vr), (Eg, Vg)):
        assert np.all(E >= 0) and np.isfinite(E).all()
        np.testing.assert_allclose(E, E.T, rtol=0, atol=1e-12)
        assert E.shape == V.shape


def test_error_matrix_with_multi_ls_partials(tmp_path, fresh_analysis, dev):
    """回归：分波内的多个 LS 组合（n_amplitudes_ > npartials）时不能越界。

    B̄ 是 n_amplitudes_ × n_amplitudes_，而矩阵是 npartials × npartials；
    v0.3.24 里按 npartials 取 B̄ → 越界（真实 5 体分析上直接崩）。
    ls_filter：1 条链、1 个共振态、4 组 LS ⇒ 矩阵 1×1。
    """
    uproot = pytest.importorskip("uproot")
    ana = fresh_analysis("ls_filter")
    n, nθ = ana.getNVector(), ana.getNFreeTheta()
    nsl = [int(x) for x in ana.getSLVectors()]
    assert sum(nsl) > len(nsl), "该配置应为多 LS 分波（n_amplitudes_ > npartials）"

    p = torch.zeros(2 * n + nθ, dtype=torch.float64, device=dev)
    p[0] = 1.0
    H = torch.eye(2 * n + nθ, dtype=torch.float64, device=dev) * 1e2
    out = tmp_path / "ml.root"
    ana.writeResult(p, str(out), 0, [], H)          # 不能崩

    mats = read_root_matrices(out)
    err = mats["rec_err"]
    assert err.shape == (len(nsl), len(nsl)), (err.shape, nsl)


def test_error_path_reuses_truth_center_scan(tmp_path, fresh_analysis, dev,
                                             monkeypatch):
    """带误差与不写误差的中心矩阵必须一致（truth 中心来自误差扫描的同一趟）。

    回归：writeResult 需要误差时，phsp_truth 的中心积分由 MatrixErrors 的
    Jacobian 扫描带出，不再让 MatrixIntegrator 单独扫一遍；它产出的
    interference_gen/integrals 必须与“不写误差”的旧路径逐项一致。
    """
    uproot = pytest.importorskip("uproot")
    ana = fresh_analysis("eff2")
    p = make_params(ana, dev, seed=23)
    H, _ = _full_hessian(ana, dev, seed=5)

    out_err = tmp_path / "with_err.root"
    ana.writeResult(p, str(out_err), 0, [], H)
    monkeypatch.setenv("CTPWA_WR_NO_ERR", "1")
    out_center = tmp_path / "center_only.root"
    ana.writeResult(p, str(out_center), 0, [], H)

    A = read_root_matrices(out_err)
    B = read_root_matrices(out_center)
    assert "interference_gen_err" in A["_keys"]
    for key in ("rec", "gen"):
        np.testing.assert_allclose(A[key], B[key], rtol=1e-10, atol=1e-12)
    for key in ("N_rec", "W_rec", "N_gen", "W_gen"):
        assert float(A["integrals"][key]) == pytest.approx(
            float(B["integrals"][key]), rel=1e-12, abs=1e-12)


@pytest.mark.cuda_required
def test_fast_gram_matches_cublas_fallback(tmp_path, fresh_analysis, dev,
                                           monkeypatch):
    """CUDA FastGram（nA=6 rowtile 路径）与 cuBLAS 回退的误差矩阵一致。"""
    cfg = derive_config(tmp_path, "eff4", prepend="precision: double\n",
                        name="eff4_double.yml")
    ana = fresh_analysis(str(cfg))
    p = make_params(ana, dev, seed=61)
    H, _ = _full_hessian(ana, dev, seed=3)
    monkeypatch.setenv("CTPWA_FAST_GRAM", "0")
    er0, eg0 = matrix_errors(ana, p, H)
    assert er0.numel() > 0 and eg0.numel() > 0
    monkeypatch.delenv("CTPWA_FAST_GRAM", raising=False)
    er1, eg1 = matrix_errors(ana, p, H)
    np.testing.assert_allclose(er1.numpy(), er0.numpy(), rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(eg1.numpy(), eg0.numpy(), rtol=1e-12, atol=1e-14)


# ============================================================
# 4) 矩阵独立校验（tests/test_matrix_validation.py）
# ============================================================

def test_matrix_invariants(fresh_analysis, dev):
    """数学不变量：归一化闭合、对角非负、Cauchy–Schwarz、Re(Gram) 半正定。"""
    ana = fresh_analysis("eff2")
    cpl = _coupling(ana, dev, seed=7)
    for sample in ("phsp", "truth"):
        M = fit_fraction_matrix(ana, cpl, sample=sample).cpu().numpy()
        F = _norm(M)
        assert abs(np.trace(F) + np.triu(F, 1).sum() - 1.0) < 1e-12
        d = np.diag(F)
        assert np.all(d >= -1e-14), d
        # Cauchy–Schwarz: |∫2Re(A_iA_j*)| ≤ 2√(∫|A_i|² ∫|A_j|²)
        for i in range(len(d)):
            for j in range(i + 1, len(d)):
                assert abs(F[i, j]) <= 2 * np.sqrt(d[i] * d[j]) + 1e-12
        # 存储约定是 diag=G_ii/W、off=2Re(G_ij)/W；带因子 2 的
        # F 本身不必 PSD。除回非对角的 2 后，Re(Gram) 才必须 PSD。
        G = F.copy()
        iu = np.triu_indices(len(F), 1)
        G[iu] *= 0.5
        G[(iu[1], iu[0])] *= 0.5
        assert np.linalg.eigvalsh(G).min() > -1e-10


def test_matrix_gauge_invariance(fresh_analysis, dev):
    """整体模长/相位是规范自由度：份额不能变。"""
    ana = fresh_analysis("eff2")
    c0 = _coupling(ana, dev, seed=9)
    ref = {s: _norm(fit_fraction_matrix(ana, c1, sample=s).cpu().numpy())
           for s in ("phsp", "truth") for c1 in [c0]}
    c1 = _coupling(ana, dev, seed=9, scale=2.5, phase=0.7)
    for s in ("phsp", "truth"):
        F = _norm(fit_fraction_matrix(ana, c1, sample=s).cpu().numpy())
        assert np.allclose(F, ref[s], rtol=1e-10, atol=1e-12), (s, F, ref[s])


def test_rec_equals_gen_for_identical_samples(fresh_analysis, dev):
    """eff2 的 phsp 与 phsp_truth 是同一文件 → 两张表必须逐元素相等。"""
    ana = fresh_analysis("eff2")
    cpl = _coupling(ana, dev, seed=11)
    R = _norm(fit_fraction_matrix(ana, cpl, sample="phsp").cpu().numpy())
    G = _norm(fit_fraction_matrix(ana, cpl, sample="truth").cpu().numpy())
    np.testing.assert_allclose(R, G, rtol=1e-10, atol=1e-12)


def test_rec_diagonal_matches_saved_weight_tree(tmp_path, fresh_analysis, dev):
    """独立 kernel 路径: rec 矩阵对角 = Σ weight_i / Σ totalweight（saved_weight 树）。

    saved_weight 的权重来自 computeResults（逐事例 partial 强度），矩阵来自
    computeBranchingFractions（Gram 累加）——两条实现互相印证。
    仅对未加 phsp_weights 的配置成立（树上不带逐事例权重）。
    """
    uproot = pytest.importorskip("uproot")
    ana = fresh_analysis("no_trans")
    params = make_params(ana, dev)
    out = tmp_path / "w.root"
    ana.writeResult(params, str(out), 1)

    saved = read_saved_weight(out)
    names = list(saved["weights"].keys())
    total = float(saved["totalweight"].sum())
    diag = np.array([float(saved["weights"][k].sum()) / total for k in names])
    M = read_interference_matrix(out, "interference_rec")
    np.testing.assert_allclose(np.diag(M), diag, rtol=1e-10, atol=1e-12)


@pytest.mark.statistical
@pytest.mark.slow
def test_error_by_toy_monte_carlo(fresh_analysis, dev):
    """把协方差缩到线性区，用 toy 抽参数：经验 std 应等于线性化 σ。"""
    ana = fresh_analysis("eff2")
    n, nθ = ana.getNVector(), ana.getNFreeTheta()
    # toy 只抖耦合；把 θ 协方差设到极小（等价固定 θ），只验证耦合误差的 toy 一致性。
    # θ 交叉导数的正确性由 test_error_matrices_match_independent_fd 覆盖。
    free = [j for j in range(2 * n) if j not in (0, n)]
    nf = len(free)
    rng = np.random.default_rng(0)
    A = rng.normal(size=(nf, nf))
    base = (A @ A.T + nf * np.eye(nf)) / nf          # 单位量级的相关结构

    p0 = torch.zeros(2 * n + nθ, dtype=torch.float64, device=dev)
    c0 = _coupling(ana, dev, seed=13)
    p0[:n] = c0.real
    p0[n:2 * n] = c0.imag
    if nθ:
        p0[2 * n:] = ana.getFreeResParams()[0].double().to(dev)

    # 每个参数只抖 0.1%（θ 的宽度只有几 MeV，绝对值不能统一取）→ 线性化成立
    scale = np.array([max(abs(float(p0[g])), 1e-3) for g in free]) * 1e-2
    cov = base * np.outer(scale, scale)
    H = np.eye(2 * n + nθ)
    H[np.ix_(free, free)] = np.linalg.inv(cov)
    if nθ:
        H[2 * n:, 2 * n:] = 1e12 * np.eye(nθ)
    H_t = torch.tensor(H, dtype=torch.float64).to(dev)

    err_rec, err_gen = matrix_errors(ana, p0, H_t)
    assert err_rec.numel() > 0

    def F_of(pu):
        if nθ:
            ana.reCalcAmp(pu[2 * n:].contiguous())
        c = coupling_from_params(ana, pu, device=dev)
        return _norm(fit_fraction_matrix(ana, c, sample="truth").cpu().numpy())

    ntoy = 60
    samples = []
    L = np.linalg.cholesky(cov)
    for _ in range(ntoy):
        delta = L @ rng.normal(size=nf)
        pu = p0.clone()
        pu[torch.tensor(free, device=dev)] += torch.tensor(
            delta, dtype=torch.float64, device=dev)
        samples.append(F_of(pu))
    ana.reCalcAmp(p0[2 * n:].contiguous()) if nθ else None
    emp = np.std(np.array(samples), axis=0, ddof=1)
    pred = err_gen.cpu().numpy()
    mask = pred > 1e-6 * pred.max()
    assert mask.sum() >= 4
    rel = np.abs(emp[mask] - pred[mask]) / pred[mask]
    # 60 个 toy 的 std 本身有 ~9% 统计误差；非线性再留余量
    assert np.median(rel) < 0.15, (np.median(rel), emp[mask], pred[mask])


# ============================================================
# 5) example/read_interference.py 逐波效率公式回归
# ============================================================

def _load_example():
    spec = importlib.util.spec_from_file_location(
        "read_interference_example", EXAMPLE_DIR / "read_interference.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_per_wave_efficiency_matches_get_efficiency(tmp_path, fresh_analysis, dev):
    """example/read_interference.py 的逐波效率公式与 getEfficiency 一致。"""
    # phsp_truth 取 phsp 的前一半事件：分布相同但 Σw 不同 → ε̄≠1，旧公式必错。
    raw = (DATA_DIR / "test_phsp.dat").read_text().splitlines()
    assert len(raw) % 3 == 0
    truth = tmp_path / "truth_half.dat"
    truth.write_text("\n".join(raw[: len(raw) // 2]) + "\n")

    cfg = _data_override_config(
        tmp_path, "eff2", {"phsp_truth": f'[dat, "{truth}"]'}, "eff2_half_truth.yml"
    )
    ana = fresh_analysis(str(cfg))

    p = make_params(ana, dev)
    cpl = coupling_from_params(ana, p, device=dev)
    eff = ana.getEfficiency(cpl)
    assert eff.numel() > 0
    center = eff[:, 0].cpu().numpy()

    out = tmp_path / "w.root"
    ana.writeResult(p, str(out), 0)
    mats = read_root_matrices(out)
    assert {"interference_rec", "interference_gen", "integrals"} <= mats["_keys"]
    meta = mats["integrals"]
    eps = _load_example().per_wave_efficiency(
        {"rec": mats["rec"], "gen": mats["gen"]}, meta
    )
    assert eps is not None
    # 旧公式 = ε_i·W_gen/W_rec。double 走严格阈值；原生 float 的
    # 两条积分路径累加顺序不同，允许 float32 振幅带来的 1e-7 级差别。
    native_float = int(ctpwa.build_info()["complex_bytes"]) == 8
    np.testing.assert_allclose(eps, center,
                               rtol=1e-5 if native_float else 1e-8,
                               atol=1e-8 if native_float else 1e-10)
    # 再确认这个配置真的能区分旧公式（ε̄ 明显不等于 1）。
    eps_bar = meta["W_rec"] / meta["W_gen"]
    assert abs(eps_bar - 1.0) > 0.1, eps_bar


# ============================================================
# 6) 非均匀效率（Track B，P0）：eff2_nonuniform
# ============================================================
# 配置：tests/configs/eff2_nonuniform.yml
#   phsp       = tests/data/test_phsp_cut.dat   (M(Kp,Km) < 1.3 GeV 的 1244 个事例)
#   phsp_truth = tests/data/test_phsp.dat       (完整 10000 事例)
# 与 eff2 同拓扑（phi1020 + phi1680 两个部分波），但两样本不同源 → ε_i ≠ 1。

def _eff_tol(native_value, double_value):
    """原生 float 构建（complex_bytes=8）放宽容差；double 构建用严格阈值。"""
    native_float = int(ctpwa.build_info().get("complex_bytes", 16)) == 8
    return native_value if native_float else double_value


def _wave_integrals(ana, cpl, n_events: int):
    """独立公式 ∫|A_i|²：读驻留 phsp 振幅 + 扩展耦合，逐事例求和（默认 w≡1）。"""
    nsl = ana.getSLVectors().tolist()
    parts = [ana.getPhspTensor(g).cpu().numpy() for g in range(ana.getNDevices())]
    amps = np.concatenate(parts).astype(np.complex128).reshape(-1, sum(nsl))
    vec = ana.getExtendedVector(cpl).cpu().numpy().astype(np.complex128)
    weighted = amps * vec
    offsets = [0]
    for k in nsl:
        offsets.append(offsets[-1] + k)
    out = np.array([
        float((np.abs(weighted[:, offsets[i]:offsets[i + 1]].sum(axis=1)) ** 2).sum())
        for i in range(len(nsl))
    ])
    return out / float(n_events)


def test_nonuniform_cut_data_is_subset_of_truth():
    """fixture 自洽：test_phsp_cut.dat 是 test_phsp.dat 的 M(Kp,Km)<1.3 子集（1244/10000）。"""
    truth_lines = (DATA_DIR / "test_phsp.dat").read_text(encoding="utf-8").splitlines()
    cut_lines = (DATA_DIR / "test_phsp_cut.dat").read_text(encoding="utf-8").splitlines()
    assert len(truth_lines) % 3 == 0 and len(cut_lines) % 3 == 0, (
        f"文件行数应为 3 的倍数: truth={len(truth_lines)}, cut={len(cut_lines)}"
    )
    n_truth, n_cut = len(truth_lines) // 3, len(cut_lines) // 3
    assert n_truth == 10000 and n_cut == 1244, (
        f"期望 truth=10000 / cut=1244 事例，实际 truth={n_truth} cut={n_cut}"
    )
    truth_events = [tuple(truth_lines[i:i + 3]) for i in range(0, len(truth_lines), 3)]
    cut_events = [tuple(cut_lines[i:i + 3]) for i in range(0, len(cut_lines), 3)]
    assert set(cut_events) <= set(truth_events), "cut 事例必须原样来自 truth 文件"

    arr = np.loadtxt(DATA_DIR / "test_phsp.dat").reshape(-1, 3, 4)  # order [Kp,Km,eta]
    p4 = arr[:, 0] + arr[:, 1]
    m_kk = np.sqrt(
        np.maximum(p4[:, 0] ** 2 - p4[:, 1] ** 2 - p4[:, 2] ** 2 - p4[:, 3] ** 2, 0.0)
    )
    mask = m_kk < 1.3
    assert int(mask.sum()) == n_cut, (
        f"按 M(Kp,Km)<1.3 重新筛选应得 {n_cut} 事例，实际 {int(mask.sum())}"
    )
    expected = {truth_events[i] for i in np.nonzero(mask)[0]}
    assert expected == set(cut_events), (
        "cut 文件与 M(Kp,Km)<1.3 判据筛选结果不一致（fixture 漂移）"
    )


def test_nonuniform_efficiency_matches_independent_formula(tmp_path, fresh_analysis, dev):
    """非均匀效率：中心值明显偏离 1，并与独立公式 ∫|A_i|²ε/∫|A_i|² 一致。

    独立公式用驻留 phsp 振幅（cut 样本 / 全量 truth 样本，分别由两份 analysis 的
    getPhspTensor 给出）+ 扩展耦合逐事例重建 ∫|A_i|²；不经过 writeResult Gram 路径
    或 getEfficiency 内部实现。
    """
    ana = fresh_analysis("eff2_nonuniform")
    params = make_params(ana, dev, seed=42)
    cpl = coupling_from_params(ana, params, device=dev)
    eff = ana.getEfficiency(cpl)
    n = ana.getNVector()
    assert tuple(eff.shape) == (n, 2), (
        f"eff2_nonuniform: getEfficiency 形状 {tuple(eff.shape)} != ({n}, 2)"
    )
    center = eff[:, 0].detach().cpu().double().numpy()
    err = eff[:, 1].detach().cpu().double().numpy()
    ctx = {"config": "eff2_nonuniform", "backend": ctpwa.backend(), "shape": tuple(eff.shape)}
    assert np.isfinite(center).all() and np.isfinite(err).all(), f"效率含非有限值: {ctx}"
    assert (center > 0).all() and (err > 0).all(), f"效率/误差应 >0: {center}, {err}"

    # cut 富集低 M(Kp,Km)：phi(1020) 波效率 > 1、phi(1680) 波效率 < 1，且都明显偏离 1
    assert abs(center[0] - 1.0) > 0.5 and abs(center[1] - 1.0) > 0.5, (
        f"非均匀效率应明显偏离 1: ε={center.tolist()} ({ctx})"
    )
    assert center[0] > 2.0 * center[1], (
        f"cut 富集 phi(1020) 区，应有 ε_0 > 2 ε_1: ε={center.tolist()} ({ctx})"
    )

    # 独立公式：truth 样本振幅用 phsp=truth 的派生 analysis 获取
    cfg_truth = _data_override_config(
        tmp_path,
        "eff2_nonuniform",
        {"phsp": f'[dat, "{DATA_DIR / "test_phsp.dat"}"]'},
        "eff2_nonuniform_phsp_truth_only.yml",
    )
    ana_truth = fresh_analysis(str(cfg_truth))
    p_truth = make_params(ana_truth, dev, seed=42)
    assert torch.equal(params, p_truth), "派生 truth 分析初值向量与原配置不一致（对齐失败）"
    cpl_truth = coupling_from_params(ana_truth, p_truth, device=dev)

    I_cut = _wave_integrals(ana, cpl, n_events=1244)
    I_truth = _wave_integrals(ana_truth, cpl_truth, n_events=10000)
    eff_independent = I_cut / I_truth
    rtol = _eff_tol(1e-5, 1e-9)
    atol = _eff_tol(1e-7, 1e-10)
    np.testing.assert_allclose(
        center, eff_independent, rtol=rtol, atol=atol,
        err_msg=(
            f"getEfficiency 与独立 ∫|A_i|² 公式不一致: cpp={center.tolist()} "
            f"ind={eff_independent.tolist()} ({ctx}, rtol={rtol:g})"
        ),
    )


def test_nonuniform_efficiency_ff_and_root_consistency(tmp_path, fresh_analysis, dev):
    """非均匀效率下的 FF 口径、ROOT rec/gen 矩阵、saved_weight 与逐波效率公式。

    - getFitFractions 只用 phsp_truth（纯形状份额）：ΣFF_i=1，且 = gen 对角归一；
      它与 cut/效率无关（rec 侧份额被效率改变，明显不同）；
    - writeResult 的 rec/gen 矩阵各自归一；integrals 给 N_rec/N_gen/W_rec/W_gen；
    - ROOT 公式 ε_i=(P_ii/N_rec)/(T_ii/N_gen) 与 getEfficiency 一致；
    - saved_weight 树（phsp cut 样本）对角 == interference_rec 对角。
    """
    pytest.importorskip("uproot")
    ana = fresh_analysis("eff2_nonuniform")
    params = make_params(ana, dev, seed=42)
    cpl = coupling_from_params(ana, params, device=dev)
    ff = ana.getFitFractions(cpl)
    eff = ana.getEfficiency(cpl)
    n = ana.getNVector()
    assert tuple(ff.shape) == (n, 2), f"FF 形状 {tuple(ff.shape)} != ({n}, 2)"
    assert tuple(eff.shape) == (n, 2), f"eff 形状 {tuple(eff.shape)} != ({n}, 2)"
    ff_c = ff[:, 0].detach().cpu().double().numpy()
    eff_c = eff[:, 0].detach().cpu().double().numpy()

    out = tmp_path / "eff2_nonuniform.root"
    ana.writeResult(params, str(out), 1)
    mats = read_root_matrices(out)
    keys = mats["_keys"]
    ctx = {"config": "eff2_nonuniform", "backend": ctpwa.backend()}
    assert {"interference_rec", "interference_gen", "integrals", "saved_weight"} <= keys, (
        f"{ctx}: ROOT 缺关键对象: {sorted(keys)}"
    )
    R, G = mats["rec"], mats["gen"]
    meta = mats["integrals"]
    assert R.shape == G.shape == (n, n), f"{ctx}: rec/gen 形状 {R.shape}/{G.shape}"
    for tag, M in (("rec", R), ("gen", G)):
        total = _matrix_total(M)
        assert total == pytest.approx(1.0, rel=1e-10, abs=1e-12), (
            f"{ctx}: {tag} 矩阵未归一: trace+Σoff={total}"
        )
    assert meta["N_rec"] == 1244 and meta["N_gen"] == 10000, (
        f"{ctx}: integrals 样本数应为 cut 1244 / truth 10000，实际 {meta}"
    )
    assert int(meta["npartials"]) == n, f"{ctx}: npartials={meta['npartials']} != {n}"

    # FF 口径：纯形状份额 = gen 对角归一；Σ FF = 1
    rtol = _eff_tol(1e-5, 1e-9)
    atol = _eff_tol(1e-7, 1e-10)
    assert float(ff_c.sum()) == pytest.approx(1.0, rel=rtol, abs=atol), (
        f"{ctx}: Σ FF_i={ff_c.sum()} != 1"
    )
    np.testing.assert_allclose(
        ff_c, np.diag(G) / np.diag(G).sum(), rtol=rtol, atol=atol,
        err_msg=f"{ctx}: getFitFractions 应等于 gen 对角归一: ff={ff_c}, gen={np.diag(G)}",
    )
    # 效率改变了 rec 侧份额：rec 对角归一小明显不同于 FF（否则本用例失去非均匀意义）
    rec_frac = np.diag(R) / np.diag(R).sum()
    assert float(np.abs(rec_frac - ff_c).max()) > 0.1, (
        f"{ctx}: 非均匀效率下 rec 侧份额应与 FF 明显不同: ff={ff_c}, rec={rec_frac}"
    )

    # ROOT 公式 ε_i=(P_ii/N_rec)/(T_ii/N_gen) == getEfficiency
    eff_root = (np.diag(R) * meta["W_rec"] / meta["N_rec"]) / (
        np.diag(G) * meta["W_gen"] / meta["N_gen"]
    )
    np.testing.assert_allclose(
        eff_root, eff_c, rtol=rtol, atol=atol,
        err_msg=f"{ctx}: ROOT 公式效率与 getEfficiency 不一致: root={eff_root}, api={eff_c}",
    )
    # 平均效率 ε̄ = W_rec/W_gen 明显偏离 1（cut 后样本分布 ≠ truth）
    eps_bar = meta["W_rec"] / meta["W_gen"]
    assert abs(eps_bar - 1.0) > 0.1, f"{ctx}: 平均效率 W_rec/W_gen={eps_bar} 应明显偏离 1"

    # example/read_interference.py 的逐波效率公式（独立实现）同样一致
    eps_example = _load_example().per_wave_efficiency({"rec": R, "gen": G}, meta)
    assert eps_example is not None
    np.testing.assert_allclose(
        eps_example, eff_c, rtol=rtol, atol=atol,
        err_msg=(
            f"{ctx}: example/read_interference.py 逐波效率不一致: "
            f"{eps_example} vs {eff_c}"
        ),
    )

    # saved_weight（phsp cut 样本，1244 事例）对角 == rec 对角
    sw = read_saved_weight(out)
    wnames = [b for b in sw["branches"] if b.startswith("weight_")]
    assert len(wnames) == n, f"{ctx}: saved_weight 权重数 {wnames} != {n}"
    assert len(sw["totalweight"]) == 1244, (
        f"{ctx}: saved_weight 事例数应 1244（phsp cut），实际 {len(sw['totalweight'])}"
    )
    total_w = float(sw["totalweight"].sum())
    assert total_w > 0 and np.isfinite(sw["totalweight"]).all()
    diag_from_sw = np.array([float(sw["weights"][k].sum()) / total_w for k in wnames])
    np.testing.assert_allclose(
        diag_from_sw, np.diag(R), rtol=rtol, atol=atol,
        err_msg=(
            f"{ctx}: saved_weight 对角与 interference_rec 对角不一致: "
            f"{diag_from_sw} vs {np.diag(R)}"
        ),
    )
