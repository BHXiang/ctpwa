"""L3 场景：ToyMC 过程、权重语义、统计分布、TGen 适配器与兼容写出。

抓什么 bug：
  * GENBOD/TGenPhaseSpace source 契约（momenta/base_weights/final_state_order/frame/
    trials）与 RNG 状态推进（setSeed 重置、连续 next 不重复、gRandom 交换/恢复）；
  * 统一权重语义被破坏：weighted weights ≠ base_weight × intensity；unweighted 接受
    概率未按 base_weight×intensity/Imax（忽略 base weight 时分布明显偏离）；
  * TGen 与内建 GENBOD 的 proposal 权重/加权分布/AR 分布不一致；
  * 兼容包装（analysis.generateMC / writeMC / ToyMC.write / 模块 writeMC）输出或统计
    字段不一致；AR 样本与 |M|² 加权样本分布不一致；writeMC DAT/ROOT roundtrip 错。

所需环境：后端通用（``dev``）；TGen/ROOT 输出需 uproot（缺失自动 skip）；统计抽样
用例标 ``statistical``/``slow``；使用 ``ctpwa._internal`` 的用例标 ``internal``。
输出一律写 ``tmp_path``。

来源：``tests/test_phase3_toymc.py`` 的过程/权重/统计/TGen 用例 +
``tests/test_mc_amplitude.py`` 的分布与 writeMC roundtrip（其余 L2 用例归
``tests/functional/test_toymc_contract.py`` / ``test_intensity_mc.py``）。
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

import ctpwa
from support.configs import write_config
from support.params import make_params
from support.paths import config_path

FINAL_STATE_ORDER = ["Kp", "Km", "eta"]

_IS_CPU = ctpwa.backend() == "cpu"
_INT_RTOL = 1e-10 if _IS_CPU else 1e-5
_INT_ATOL = 1e-12 if _IS_CPU else 1e-7
_STRICT_RTOL = 1e-12 if _IS_CPU else 1e-6
_STRICT_ATOL = 1e-12 if _IS_CPU else 1e-7


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _decay_info(name: str) -> ctpwa.decayinfo:
    info = ctpwa.decayinfo(str(config_path(name)))
    assert info.isValid(), f"{name}: DecayInfo 无效: {info.errors()}"
    assert info.errors() == [], f"{name}: errors() 非空: {info.errors()}"
    return info


def _make_params(plan, *, seed: int = 7, theta_shift: float = 0.0,
                 coupling_scale: float = 0.35) -> torch.Tensor:
    """构造合法 CPU 参数向量 [Re(v), Im(v), theta]（与 test_runtime_evaluator 同语义）。"""
    nv, nt = plan.nVector(), plan.nTheta()
    p = torch.zeros(2 * nv + nt, dtype=torch.float64)
    if nv:
        p[0] = 1.0
        if nv > 1:
            g = torch.Generator().manual_seed(seed)
            p[1:nv] = torch.rand(nv - 1, generator=g) * coupling_scale
            p[nv + 1:2 * nv] = (torch.rand(nv - 1, generator=g) - 0.5) * coupling_scale
    for i, slot in enumerate(plan.theta.slots):
        span = float(slot.upper) - float(slot.lower)
        p[2 * nv + i] = float(slot.initValue) + theta_shift * span
    return p


def _toy_params(info: ctpwa.decayinfo, mode: int = 0, *, seed: int = 7,
                theta_shift: float = 0.0) -> torch.Tensor:
    return _make_params(info.parameterPlan(mode), seed=seed, theta_shift=theta_shift)


def _assert_conservation(events: torch.Tensor, mother_mass: float, masses,
                         atol: float = 1e-8) -> None:
    e = events[..., 0]
    p = events[..., 1:]
    torch.testing.assert_close(
        e.sum(dim=1), torch.full_like(e.sum(dim=1), mother_mass), atol=atol, rtol=0
    )
    assert p.sum(dim=1).abs().max().item() < atol
    m2 = e**2 - (p**2).sum(dim=-1)
    exp = torch.tensor(masses, dtype=torch.float64).pow(2).expand_as(m2)
    torch.testing.assert_close(m2, exp, atol=atol * 10, rtol=0)


def _m2_pair(events: torch.Tensor, i: int, j: int) -> np.ndarray:
    s = events[:, i, :] + events[:, j, :]
    return (s[:, 0] ** 2 - s[:, 1] ** 2 - s[:, 2] ** 2 - s[:, 3] ** 2).numpy()


def _norm_hist(x: np.ndarray, weights: np.ndarray | None, lo: float, hi: float,
               bins: int = 16) -> np.ndarray:
    h, _ = np.histogram(x, bins=bins, range=(lo, hi), weights=weights)
    total = h.sum()
    assert total > 0
    return h / total


def _assert_hist_close(a: np.ndarray, b: np.ndarray, ctx: str,
                       max_diff: float = 0.06) -> None:
    diff = float(np.abs(a - b).max())
    assert diff < max_diff, (
        f"{ctx}: max |Δhist| = {diff:.4f} >= {max_diff}; a={np.round(a, 3)}, "
        f"b={np.round(b, 3)}"
    )


# ---------------------------------------------------------------------------
# 1) GENBOD / TGen source 契约与 RNG
# ---------------------------------------------------------------------------
@pytest.mark.internal
def test_genbod_source_batch_contract_and_stateful_rng():
    cfg = str(config_path("simple.yml"))
    pg = ctpwa._internal.PhaseSpaceGenerator(cfg)

    # flat：与 legacy PhaseSpaceGenerator.generate 逐事件一致
    src = ctpwa._internal.GenbodPhaseSpaceSource(cfg, seed=7)
    assert src.name == "genbod" and not src.weightedProposal
    assert list(src.finalStateOrder) == FINAL_STATE_ORDER
    assert src.frame == "mother_rest" and src.nFinal == 3
    assert abs(src.weightMax - pg.weightMax()) < 1e-15
    b1 = src.next(200)
    legacy = pg.generate(200, seed=7)
    assert torch.equal(b1.momenta, legacy)
    assert b1.base_weights.numel() == 0
    assert b1.trials == pg.lastTrials() and b1.trials >= 200
    assert list(b1.final_state_order) == FINAL_STATE_ORDER and b1.frame == "mother_rest"
    assert b1.n_events == 200 and b1.n_final == 3
    _assert_conservation(b1.momenta, 3.0969, [0.4937, 0.4937, 0.5478])

    # 连续 next 不重复；setSeed 重置后可重放同一序列
    b2 = src.next(200)
    assert not torch.equal(b1.momenta, b2.momenta)
    assert b2.trials >= 200
    src.setSeed(7)
    c1 = src.next(200)
    c2 = src.next(200)
    assert torch.equal(c1.momenta, b1.momenta)
    assert torch.equal(c2.momenta, b2.momenta)

    # 空批次契约
    b0 = src.next(0)
    assert b0.n_events == 0 and b0.n_final == 3
    assert b0.momenta.shape == (0, 3, 4) and b0.trials == 0

    # weighted_proposal：base_weights = GENBOD 权重（保留、非恒定、≤weightMax）
    wsrc = ctpwa._internal.GenbodPhaseSpaceSource(cfg, seed=123, weighted_proposal=True)
    assert wsrc.name == "genbod-weighted" and wsrc.weightedProposal
    wb = wsrc.next(1000)
    legacy_ev, legacy_w = pg.generateWeighted(1000, seed=123)
    assert torch.equal(wb.momenta, legacy_ev)
    assert torch.equal(wb.base_weights, legacy_w)
    assert wb.base_weights.numel() == 1000 and wb.trials == 1000
    assert torch.isfinite(wb.base_weights).all() and (wb.base_weights > 0).all()
    assert float(wb.base_weights.max()) <= wsrc.weightMax * (1 + 1e-12)
    assert float(wb.base_weights.min()) < 0.5 * float(wb.base_weights.max()), (
        "weighted_proposal 的 GENBOD 权重应非恒定"
    )


@pytest.mark.internal
def test_tgen_source_weights_repro_and_grandom_restore():
    cfg = str(config_path("simple.yml"))
    tsrc = ctpwa._internal.TGenPhaseSpaceSource(cfg, seed=123)
    assert tsrc.name == "tgenphasespace"
    assert list(tsrc.finalStateOrder) == FINAL_STATE_ORDER
    assert tsrc.frame == "mother_rest" and tsrc.nFinal == 3
    assert tsrc.mother == "Jpsi" and abs(tsrc.motherMass - 3.0969) < 1e-12
    # ROOT TGenPhaseSpace GetWtMax（与内建 GENBOD weightMax 同值）
    assert abs(tsrc.weightMax - 0.6393028545698538) < 1e-9
    assert abs(tsrc.weightMax - ctpwa._internal.GenbodPhaseSpaceSource(cfg).weightMax) < 1e-9

    b = tsrc.next(2000)
    assert b.momenta.shape == (2000, 3, 4) and b.momenta.dtype == torch.float64
    assert b.base_weights.shape == (2000,) and b.trials == 2000
    assert b.base_weights.numel() == 2000
    assert torch.isfinite(b.base_weights).all() and (b.base_weights > 0).all()
    assert float(b.base_weights.max()) <= tsrc.weightMax * (1 + 1e-12)
    assert float(b.base_weights.min()) < 0.5 * float(b.base_weights.max()), (
        "TGenPhaseSpace proposal weight 应非恒定"
    )
    _assert_conservation(b.momenta, 3.0969, [0.4937, 0.4937, 0.5478])
    # gRandom 接管/恢复：确实 swap 到自有 RNG，且调用方 gRandom 指针/seed 未变
    assert tsrc.lastGRandomSwapped is True
    assert tsrc.lastGRandomRestored is True
    assert tsrc.gRandomRestoreCount == 1

    # 同 seed 可复现（新实例 + setSeed 重置）
    tsrc2 = ctpwa._internal.TGenPhaseSpaceSource(cfg, seed=123)
    b2 = tsrc2.next(2000)
    assert torch.equal(b.momenta, b2.momenta)
    assert torch.equal(b.base_weights, b2.base_weights)
    assert tsrc2.lastGRandomRestored is True

    # 连续 next 不重复（source 自有 RNG 持续推进），gRandom 仍恢复
    b3 = tsrc.next(2000)
    assert not torch.equal(b.momenta, b3.momenta)
    assert not torch.equal(b.base_weights, b3.base_weights)
    assert tsrc.gRandomRestoreCount == 2
    assert tsrc.lastGRandomRestored is True

    tsrc.setSeed(123)
    b4 = tsrc.next(2000)
    assert torch.equal(b4.momenta, b.momenta), (
        "TGenPhaseSpaceSource.setSeed(123) 后应重放同一批事件"
    )
    assert torch.equal(b4.base_weights, b.base_weights), (
        "TGenPhaseSpaceSource.setSeed(123) 后应重放同一批 base_weights"
    )
    assert tsrc.gRandomRestoreCount == 3
    assert tsrc.lastGRandomRestored is True

    # 不同 seed 不同；seed=0 映射到固定非零种子（TRandom3::SetSeed(0) 非确定）
    tsrc_a = ctpwa._internal.TGenPhaseSpaceSource(cfg, seed=0)
    tsrc_b = ctpwa._internal.TGenPhaseSpaceSource(cfg, seed=0)
    ba, bb = tsrc_a.next(50), tsrc_b.next(50)
    assert torch.equal(ba.momenta, bb.momenta)
    assert torch.equal(ba.base_weights, bb.base_weights)
    bc = ctpwa._internal.TGenPhaseSpaceSource(cfg, seed=1).next(50)
    assert not torch.equal(ba.momenta, bc.momenta)
    bc2 = ctpwa._internal.TGenPhaseSpaceSource(cfg, seed=124).next(50)
    assert not torch.equal(b.momenta[:50], bc2.momenta)

    # 空批次：不 swap gRandom，也不改变调用方状态
    tsrc.setSeed(5)
    e0 = tsrc.next(0)
    assert e0.n_events == 0 and e0.momenta.shape == (0, 3, 4) and e0.trials == 0


@pytest.mark.internal
def test_tgen_rejects_more_than_18_final_states(tmp_path):
    n_final = 19
    masses = [0.1] * n_final
    names = [f"P{i}" for i in range(n_final)]
    particles = "\n".join(
        f"  {nm}: {{J: 0, P: -1, mass: {m}}}" for nm, m in zip(names, masses)
    )
    cfg = tmp_path / "n19.yml"
    write_config(
        cfg,
        f"""
Particles:
  X: {{J: 1, P: -1, mass: 6.0}}
{particles}
Data:
  order: [{', '.join(names)}]
""",
    )
    with pytest.raises(RuntimeError, match="18"):
        ctpwa._internal.TGenPhaseSpaceSource(str(cfg), "X")
    # 内建 GENBOD 无 18 体上限（两套生成器能力差异显式可观察）
    gen = ctpwa._internal.GenbodPhaseSpaceSource(str(cfg), "X", seed=1)
    assert gen.nFinal == n_final
    assert gen.nFinal == 19 and gen.finalStateOrder == names
    assert gen.weightMax > 0.0 and np.isfinite(gen.weightMax)
    # 注：19 体 GENBOD 平坦拒绝接受率极低（E[weight]~1e-19），不做 flat 抽样（否则
    # 实际上不可行）；TGenPhaseSpace 的 18 体上限在构造期显式报错，GENBOD 接口无上限。


# ---------------------------------------------------------------------------
# 2) 统一权重语义：w_eff = base_weight * intensity
# ---------------------------------------------------------------------------
@pytest.mark.internal
def test_weighted_mode_weights_equal_base_weight_times_intensity():
    info = _decay_info("simple.yml")
    cfg = str(config_path("simple.yml"))
    params = _toy_params(info, 0, seed=5, theta_shift=0.05)
    n = 800

    # GENBOD weighted_proposal：weights == base_weights * intensity（精确）
    gsrc = ctpwa._internal.GenbodPhaseSpaceSource(cfg, seed=77, weighted_proposal=True)
    gb = gsrc.next(n)
    tmc_g = ctpwa.toymc(info, source=gsrc)
    res_g = tmc_g.generate(n, params, seed=77, mode="weighted", batch=n)
    assert torch.equal(res_g["events"], gb.momenta)
    I_g = tmc_g.intensity(res_g["events"], params)
    torch.testing.assert_close(res_g["weights"], gb.base_weights * I_g,
                               rtol=_STRICT_RTOL, atol=_STRICT_ATOL)
    assert res_g["stats"]["base_weights"] is True
    assert res_g["stats"]["n_flat"] == n
    assert res_g["stats"]["acceptance"] == pytest.approx(1.0)
    assert res_g["stats"]["max_weight"] == pytest.approx(
        float(res_g["weights"].max()), rel=1e-12
    )
    assert res_g["stats"]["source_weight_max"] == pytest.approx(gsrc.weightMax, rel=1e-15)
    # 与忽略 base weight 的 weights=I 明显不同（base weight 非恒定）
    assert float((res_g["weights"] - I_g).abs().max()) > 1e-3 * float(I_g.max())

    # TGenPhaseSpace：weights == base_weights(Generate) * intensity（精确）
    tsrc = ctpwa._internal.TGenPhaseSpaceSource(cfg, seed=88)
    tb = tsrc.next(n)
    tmc_t = ctpwa.toymc(info, source=tsrc)
    res_t = tmc_t.generate(n, params, seed=88, mode="weighted", batch=n)
    assert torch.equal(res_t["events"], tb.momenta)
    I_t = tmc_t.intensity(res_t["events"], params)
    torch.testing.assert_close(res_t["weights"], tb.base_weights * I_t,
                               rtol=_STRICT_RTOL, atol=_STRICT_ATOL)
    assert res_t["stats"]["generator"] == "tgenphasespace"
    assert res_t["stats"]["base_weights"] is True
    assert res_t["stats"]["base_weight_max"] <= tsrc.weightMax * (1 + 1e-9)
    assert float((res_t["weights"] - I_t).abs().max()) > 1e-3 * float(I_t.max())

    # 平权来源（默认 GENBOD flat）：weights == intensity（base_weights 空 ⇒ 全 1）
    tmc_f = ctpwa.toymc(info)
    res_f = tmc_f.generate(n, params, seed=55, mode="weighted", batch=n)
    I_f = tmc_f.intensity(res_f["events"], params)
    torch.testing.assert_close(res_f["weights"], I_f, rtol=_STRICT_RTOL, atol=_STRICT_ATOL)
    assert res_f["stats"]["base_weights"] is False


# ---------------------------------------------------------------------------
# 3) TGen vs GENBOD 权重/分布一致性
# ---------------------------------------------------------------------------
@pytest.mark.internal
@pytest.mark.statistical
@pytest.mark.slow
def test_tgen_vs_genbod_weight_and_distribution_consistency():
    """TGenPhaseSpace 与内建 GENBOD：proposal 权重分布一致；同强度下加权/无权重
    分布一致（不要求逐事件相同）。用双波 constraints.yml 使强度强烈随相空间变化。"""
    info = _decay_info("constraints.yml")
    cfg = str(config_path("constraints.yml"))
    params = _toy_params(info, 0, seed=13, theta_shift=0.12)
    tmc_f = ctpwa.toymc(info)

    # (a) proposal 权重分布：TGen base_weights vs GENBOD weighted_proposal base_weights
    n_w = 12000
    tsrc = ctpwa._internal.TGenPhaseSpaceSource(cfg, seed=201)
    gsrc = ctpwa._internal.GenbodPhaseSpaceSource(cfg, seed=202, weighted_proposal=True)
    tb = tsrc.next(n_w)
    gb = gsrc.next(n_w)
    assert tb.base_weights.numel() == n_w and gb.base_weights.numel() == n_w
    assert abs(float(tb.base_weights.mean()) - float(gb.base_weights.mean())) < 0.01
    qs = [0.1, 0.25, 0.5, 0.75, 0.9]
    qt = torch.quantile(tb.base_weights, torch.tensor(qs, dtype=torch.float64))
    qg = torch.quantile(gb.base_weights, torch.tensor(qs, dtype=torch.float64))
    assert float((qt - qg).abs().max()) < 0.02, (
        f"TGen/GENBOD proposal 权重分位数差异过大: {qt.tolist()} vs {qg.tolist()}"
    )
    assert abs(float(tb.base_weights.max()) - float(gb.base_weights.max())) < 0.03

    # (a2) 纯相空间基数校验：TGen proposal 非平坦；乘 base_weight 后应变平（=GENBOD
    # flat / TGen 与 GENBOD weighted_proposal 互相一致）。若丢掉 base_weight，TGen 的
    # proposal 分布与平坦 dPhi 明显不同（max|Δhist| ~0.06）。
    xt0 = _m2_pair(tb.momenta, 0, 1)
    xg0 = _m2_pair(gb.momenta, 0, 1)
    xf0 = _m2_pair(ctpwa._internal.GenbodPhaseSpaceSource(cfg, seed=203).next(n_w).momenta, 0, 1)
    lo0 = min(xt0.min(), xg0.min(), xf0.min())
    hi0 = max(xt0.max(), xg0.max(), xf0.max())
    h_t_unw = _norm_hist(xt0, None, lo0, hi0, bins=12)
    h_g_unw = _norm_hist(xg0, None, lo0, hi0, bins=12)
    h_t_bw = _norm_hist(xt0, tb.base_weights.numpy(), lo0, hi0, bins=12)
    h_g_bw = _norm_hist(xg0, gb.base_weights.numpy(), lo0, hi0, bins=12)
    h_flat = _norm_hist(xf0, None, lo0, hi0, bins=12)
    _assert_hist_close(h_t_unw, h_g_unw, "TGen/GENBOD proposal 无权重分布", 0.03)
    _assert_hist_close(h_t_bw, h_g_bw, "TGen/GENBOD base_weight 加权分布", 0.03)
    _assert_hist_close(h_t_bw, h_flat, "TGen base_weight 加权 vs GENBOD flat", 0.03)
    base_effect = float(np.abs(h_t_unw - h_t_bw).max())
    assert base_effect > 0.04, (
        f"TGen base_weight 对相空间分布影响仅 {base_effect:.4f}（应明显非平坦）"
    )

    # (b) 同强度下加权分布：TGen weighted vs GENBOD weighted vs flat 平坦加权参考
    n_ev = 6000
    res_t = ctpwa.toymc(info, source=tsrc).generate(
        n_ev, params, seed=301, mode="weighted", batch=n_ev)
    res_g = ctpwa.toymc(info, source=gsrc).generate(
        n_ev, params, seed=302, mode="weighted", batch=n_ev)
    flat_b = ctpwa._internal.GenbodPhaseSpaceSource(cfg, seed=303).next(n_ev)
    I_flat = tmc_f.intensity(flat_b.momenta, params)

    x_t = _m2_pair(res_t["events"], 0, 1)
    x_g = _m2_pair(res_g["events"], 0, 1)
    x_f = _m2_pair(flat_b.momenta, 0, 1)
    lo = min(x_t.min(), x_g.min(), x_f.min())
    hi = max(x_t.max(), x_g.max(), x_f.max())
    ref = _norm_hist(x_f, I_flat.numpy(), lo, hi)
    h_t = _norm_hist(x_t, res_t["weights"].numpy(), lo, hi)
    h_g = _norm_hist(x_g, res_g["weights"].numpy(), lo, hi)
    _assert_hist_close(h_t, ref, "TGen weighted vs flat weighted", 0.06)
    _assert_hist_close(h_g, ref, "GENBOD weighted vs flat weighted", 0.06)
    _assert_hist_close(h_t, h_g, "TGen weighted vs GENBOD weighted", 0.06)
    # 注：丢弃 base_weight 的严格可检测性由 (a2) 纯相空间基数、精确 weights==base*I
    # 相等性测试（test_weighted_mode_weights_equal_base_weight_times_intensity）与
    # C++ 1-D 玩具（test_rejection_sampler）共同保证；这里做统计分布一致性。

    # (c) unweighted：TGen 候选上的接受概率 ∝ base_weight*I/Imax；结果分布与参考一致
    tmc_tgen2 = ctpwa.toymc(info, source=ctpwa._internal.TGenPhaseSpaceSource(cfg, seed=404))
    n_ar = 2500
    res_u = tmc_tgen2.generate(n_ar, params, seed=405, mode="unweighted",
                               batch=30000)
    assert res_u["events"].shape == (n_ar, 3, 4)
    assert res_u["weights"].numel() == 0
    assert res_u["stats"]["base_weights"] is True
    assert res_u["stats"]["truncated"] is False
    x_u = _m2_pair(res_u["events"], 0, 1)
    h_u = _norm_hist(x_u, None, lo, hi)
    _assert_hist_close(h_u, ref, "TGen unweighted vs flat weighted", 0.07)


@pytest.mark.statistical
@pytest.mark.slow
def test_genbod_flat_unweighted_vs_weighted_distribution():
    """内建 flat 候选上的 unweighted AR 分布应与 I 加权分布一致（控制组）。"""
    info = _decay_info("simple.yml")
    params = _toy_params(info, 0, seed=17, theta_shift=0.08)
    tmc = ctpwa.toymc(info)
    ar = tmc.generate(3000, params, seed=71, mode="unweighted", batch=40000)
    wt = tmc.generate(6000, params, seed=72, mode="weighted", batch=6000)
    x_ar = _m2_pair(ar["events"], 0, 1)
    x_wt = _m2_pair(wt["events"], 0, 1)
    lo, hi = min(x_ar.min(), x_wt.min()), max(x_ar.max(), x_wt.max())
    h_ar = _norm_hist(x_ar, None, lo, hi)
    h_wt = _norm_hist(x_wt, wt["weights"].numpy(), lo, hi)
    _assert_hist_close(h_ar, h_wt, "GENBOD flat unweighted vs weighted", 0.07)


# ---------------------------------------------------------------------------
# 4) 兼容包装：analysis.generateMC / writeMC 与独立 ToyMC 一致
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("case", ["simple", "constraints"])
def test_analysis_generate_mc_matches_independent_toymc(case, fresh_analysis, dev):
    info = _decay_info(f"{case}.yml")
    plan = info.parameterPlan(0)
    ana = fresh_analysis(f"{case}.yml")
    params_cpu = _make_params(plan, seed=6, theta_shift=0.06)
    params_dev = params_cpu.to(dev)
    tmc = ctpwa.toymc(info)  # FREEPARAMS 默认 plan

    # unweighted：跨多个 source batch；同一 seed/plan/batch 下应与兼容包装一致
    n, batch = 90, 400
    res_ana = ana.generateMC(n, params_dev, seed=42, mode="unweighted", batch=batch)
    res_tmc = tmc.generate(n, params_cpu, seed=42, mode="unweighted", batch=batch)
    assert set(res_ana) == {"events", "weights", "stats"}
    assert set(res_tmc) == {"events", "weights", "stats"}
    ev_a, ev_t = res_ana["events"], res_tmc["events"]
    assert ev_a.shape == ev_t.shape == (n, 3, 4)
    if ctpwa.backend() == "cpu":
        assert torch.equal(ev_a, ev_t), "CPU 下兼容包装与独立 ToyMC 应逐事件一致"
    else:
        # GPU 默认 hybrid 档：两套 runtime 的强度可能有 ≤1e-6 的相对差，极少数
        # 临界 u 可能翻转；候选/接受 RNG 相同，故要求绝大多数事件逐事件一致
        # （若 seed/source/编排不一致，一致率会接近 0）。
        same = (ev_a == ev_t).all(dim=(1, 2)).double().mean().item()
        assert same > 0.90, f"GPU 下兼容包装与独立 ToyMC 事件一致率 {same:.4f}"
    assert torch.isfinite(ev_a).all()
    assert res_ana["weights"].numel() == 0 and res_tmc["weights"].numel() == 0

    sa, st = res_ana["stats"], res_tmc["stats"]
    for key in ("mode", "n_requested", "n_events", "n_flat", "n_genbod_trials",
                "n_accepted", "acceptance", "flat_acceptance", "truncated",
                "seed", "generator", "frame", "final_state_order", "base_weights",
                "parameterization", "n_params", "n_vector", "n_theta",
                "source_weight_max", "n_source_trials", "n_source_batches",
                "batch"):
        assert key in sa and key in st, f"stats 缺少 {key}"
    deterministic_keys = ("mode", "n_requested", "n_events", "n_accepted",
                          "seed", "generator", "frame", "final_state_order",
                          "base_weights", "parameterization", "n_params",
                          "n_vector", "n_theta", "batch", "truncated")
    for key in deterministic_keys:
        assert sa[key] == st[key], f"{case} stats[{key}]: {sa[key]} vs {st[key]}"
    events_equal = torch.equal(ev_a, ev_t)
    if ctpwa.backend() == "cpu" or events_equal:
        for key in ("n_flat", "n_genbod_trials", "acceptance",
                    "flat_acceptance", "source_weight_max", "n_source_trials",
                    "n_source_batches"):
            assert sa[key] == st[key], (
                f"{case} unweighted stats[{key}]: {sa[key]} vs {st[key]}"
            )
        assert sa["max_weight"] == pytest.approx(
            st["max_weight"], rel=_STRICT_RTOL, abs=_STRICT_ATOL)

    # weighted：事件逐事件一致；weights = intensity（CPU 精确，GPU 容差）
    res_ana_w = ana.generateMC(n, params_dev, seed=7, mode="weighted", batch=30)
    res_tmc_w = tmc.generate(n, params_cpu, seed=7, mode="weighted", batch=30)
    assert torch.equal(res_ana_w["events"], res_tmc_w["events"])
    rtol = 1e-12 if ctpwa.backend() == "cpu" else 1e-5
    atol = 1e-12 if ctpwa.backend() == "cpu" else 1e-7
    torch.testing.assert_close(res_ana_w["weights"], res_tmc_w["weights"],
                               rtol=rtol, atol=atol)
    assert res_ana_w["stats"]["n_source_batches"] == 3
    assert res_ana_w["stats"]["parameterization"] == "FREEPARAMS"
    assert res_ana_w["stats"]["max_weight"] == pytest.approx(
        res_tmc_w["stats"]["max_weight"], rel=_INT_RTOL, abs=_INT_ATOL)

    # 兼容包装仍保留旧 stats 键
    for key in ("mode", "n_requested", "n_events", "n_flat", "n_genbod_trials",
                "n_accepted", "acceptance", "flat_acceptance", "max_weight",
                "truncated", "seed"):
        assert key in res_ana_w["stats"]


@pytest.mark.internal
def test_write_mc_outputs_compatible_with_old_analysis_write(
    tmp_path, fresh_analysis, dev
):
    info = _decay_info("simple.yml")
    plan = info.parameterPlan(0)
    ana = fresh_analysis("simple.yml")
    params_cpu = _make_params(plan, seed=8)
    params_dev = params_cpu.to(dev)
    res = ana.generateMC(30, params_dev, seed=9, mode="unweighted", batch=1000)
    ev = res["events"]
    tmc = ctpwa.toymc(info)
    cfg = str(config_path("simple.yml"))

    # DAT：三种入口内容一致
    p_ana = tmp_path / "ana.dat"
    p_tmc = tmp_path / "tmc.dat"
    p_mod = tmp_path / "mod.dat"
    p_row = tmp_path / "row.dat"
    ana.writeMC(ev, str(p_ana))
    tmc.write(ev, str(p_tmc))
    ctpwa._internal.writeMC(cfg, ev, str(p_mod))
    ctpwa._internal.writeMC(info, ev, str(p_row))
    raws = []
    for p in (p_ana, p_tmc, p_mod, p_row):
        raw = np.loadtxt(p).reshape(-1, 3, 4)
        raws.append(raw)
        np.testing.assert_allclose(raw, ev.numpy(), atol=1e-15, rtol=0)
    for raw in raws[1:]:
        np.testing.assert_array_equal(raw, raws[0])
    assert p_ana.read_text() == p_tmc.read_text() == p_mod.read_text() == p_row.read_text()

    # DAT + weights 报错（旧行为保留）
    w = torch.linspace(1.0, 2.0, 30, dtype=torch.float64)
    with pytest.raises(RuntimeError, match="DAT output does not support"):
        ana.writeMC(ev, str(tmp_path / "bad.dat"), w)

    # ROOT：旧 analysis.writeMC / ToyMC.write / 模块 writeMC 输出分支与权重一致
    uproot = pytest.importorskip("uproot")
    prior = tmp_path / "root_ana.root"
    proot = tmp_path / "root_tmc.root"
    pmodr = tmp_path / "root_mod.root"
    ana.writeMC(ev, str(prior), w)
    tmc.write(ev, str(proot), w)
    ctpwa._internal.writeMC(cfg, ev, str(pmodr), w)
    ref = None
    for p in (prior, proot, pmodr):
        with uproot.open(str(p)) as f:
            tree = f["mc"]
            assert tree.num_entries == 30
            assert {"Kp", "Km", "eta", "weight"} <= set(tree.keys())
            payload = {
                "weight": np.asarray(tree["weight"].array(), dtype=np.float64),
            }
            for a, name in enumerate(FINAL_STATE_ORDER):
                arr = tree[name].array()
                payload[name] = np.stack([
                    np.asarray(arr["fE"], dtype=np.float64),
                    np.asarray(arr["fP"]["fX"], dtype=np.float64),
                    np.asarray(arr["fP"]["fY"], dtype=np.float64),
                    np.asarray(arr["fP"]["fZ"], dtype=np.float64),
                ], axis=1)
                np.testing.assert_allclose(payload[name], ev[:, a, :].numpy(),
                                           atol=1e-12, rtol=0)
            np.testing.assert_allclose(payload["weight"], w.numpy(), atol=1e-15, rtol=0)
            if ref is None:
                ref = payload
            else:
                for k in ref:
                    np.testing.assert_allclose(payload[k], ref[k], atol=1e-12, rtol=0)

    # 无权重 ROOT 不写 weight 分支（旧行为保留）
    p_now = tmp_path / "root_now.root"
    ana.writeMC(ev, str(p_now))
    with uproot.open(str(p_now)) as f:
        assert "weight" not in set(f["mc"].keys())


# ---------------------------------------------------------------------------
# 5) mc_amplitude：AR 分布 vs 加权 + writeMC roundtrip（原 GPU-only skip 去掉）
# ---------------------------------------------------------------------------
@pytest.mark.statistical
@pytest.mark.slow
def test_generate_mc_distribution_vs_weighted(fresh_analysis, dev):
    """AR 样本的 m^2(K+K-) 分布应与 |M|^2 加权平坦样本一致（统计精度内）。"""
    ana = fresh_analysis("simple")
    params = make_params(ana, dev)
    ar = ana.generateMC(5000, params, seed=123, mode="unweighted", batch=20000)
    wt = ana.generateMC(40000, params, seed=124, mode="weighted", batch=20000)

    def m2_pair(ev, i, j):
        s = ev[:, i, :] + ev[:, j, :]
        return (
            s[:, 0] ** 2 - s[:, 1] ** 2 - s[:, 2] ** 2 - s[:, 3] ** 2
        ).numpy()

    x = m2_pair(ar["events"], 0, 1)
    xw = m2_pair(wt["events"], 0, 1)
    ww = wt["weights"].numpy()
    bins = np.linspace(min(x.min(), xw.min()), max(x.max(), xw.max()), 25)
    h, _ = np.histogram(x, bins=bins)
    hw, _ = np.histogram(xw, bins=bins, weights=ww)
    h = h / h.sum()
    hw = hw / hw.sum()
    assert np.abs(h - hw).max() < 0.03


def test_write_mc_roundtrip(fresh_analysis, dev, tmp_path):
    ana = fresh_analysis("simple")
    params = make_params(ana, dev)
    res = ana.generateMC(200, params, seed=5, mode="unweighted", batch=2000)
    dat = tmp_path / "mc.dat"
    root = tmp_path / "mc.root"
    ana.writeMC(res["events"], str(dat))
    ana.writeMC(res["events"], str(root))

    raw = np.loadtxt(dat).reshape(-1, 3, 4)
    np.testing.assert_allclose(
        raw, res["events"].numpy(), atol=1e-15, rtol=0
    )

    uproot = pytest.importorskip("uproot")
    with uproot.open(str(root)) as f:
        tree = f["mc"]
        assert tree.num_entries == 200
        assert {"Kp", "Km", "eta"} <= set(tree.keys())
        for a, name in enumerate(["Kp", "Km", "eta"]):
            arr = tree[name].array()
            back = np.stack(
                [
                    np.asarray(arr["fE"], dtype=np.float64),
                    np.asarray(arr["fP"]["fX"], dtype=np.float64),
                    np.asarray(arr["fP"]["fY"], dtype=np.float64),
                    np.asarray(arr["fP"]["fZ"], dtype=np.float64),
                ],
                axis=1,
            )
            np.testing.assert_allclose(
                back, res["events"][:, a, :].numpy(), atol=1e-12, rtol=0
            )
