"""L3 参数计划 vs 真实 analysis/AmpCalc 对照（FREEPARAMS + VSPACE 全量）。

抓的 bug：ParameterPlan（CouplingMap / ThetaBindings / Profile）与真实
``analysis`` / ``AmpCalc`` slots 漂移；VSPACE 重展开物理模型或参数名偏离旧
owner 语义；``chains_exact + trans`` 过滤后计划与未过滤配置不一致；
``analysis(config)`` 默认参数与显式 ``fit_mode=0`` 不等价。

host 计划合同（不构造 analysis 的用例）在 functional/test_parameter_plan.py；
本文件是 analysis/AmpCalc 对照的 L3 场景。需要已构建的 ctpwa 后端
（CPU 后端即可）。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

import ctpwa

from support.configs import read_config, replace_exact, write_config
from support.paths import CONFIGS_DIR

# 合同要求的覆盖清单（另加动态生成的 chains_exact + trans 配置）。
PARAM_PLAN_CONFIGS = [
    "simple",
    "no_trans",
    "with_trans",
    "with_deep_trans",
    "custom",
    "constraints_fix",
    "constraints_free",
    "constraints_equal",
    "constraints_range",
    "trans_multi",
    "trans_multi_step",
    "dupjp",
    "nested_free",
]

ALL_CASES = [*PARAM_PLAN_CONFIGS, "chains_exact_trans"]

#: 每个配置在 FREEPARAMS 下的自由 theta 期望结构：
#: (name, blockIndex, resonanceIndex, paramIndex, init, lower, upper)
#: 由 config 语义（block 顺序 = chain×JP×共振组合；BWR 参数顺序 mass,width；
#: Custom 参数顺序同 `params`；默认边界 ±50%）推导，不依赖 plan 实现。
#: 同时作为「修正后的 DecayInfo.resonanceParamNames()」golden。
EXPECTED_THETA = {
    "simple": [
        ("phi1680_mass", 0, 0, 0, 1.66, 0.83, 2.49),
        ("phi1680_width", 0, 0, 1, 0.125, 0.0625, 0.1875),
    ],
    "custom": [
        ("custom_res_m0", 0, 0, 0, 1.66, 0.83, 2.49),
        ("custom_res_w0", 0, 0, 1, 0.125, 0.0625, 0.1875),
        ("custom_res_g0", 0, 0, 2, 1.0, 0.5, 1.5),
        ("custom_res_phi", 0, 0, 3, 0.5, 0.25, 0.75),
    ],
    "constraints_fix": [
        ("r1_width", 0, 0, 1, 0.125, 0.0625, 0.1875),
        ("r2_mass", 1, 0, 0, 1.55, 0.775, 2.325),
        ("r2_width", 1, 0, 1, 0.15, 0.075, 0.225),
    ],
    "constraints_free": [
        ("r1_width", 0, 0, 1, 0.125, 0.0625, 0.1875),
        ("r2_mass", 1, 0, 0, 1.55, 0.775, 2.325),
        ("r2_width", 1, 0, 1, 0.15, 0.075, 0.225),
    ],
    "constraints_equal": [
        ("r1_mass", 0, 0, 0, 1.66, 0.83, 2.49),
        ("r1_width", 0, 0, 1, 0.125, 0.0625, 0.1875),
        ("r2_width", 1, 0, 1, 0.15, 0.075, 0.225),
    ],
    "constraints_range": [
        ("r1_mass", 0, 0, 0, 1.66, 1.5, 1.9),
        ("r1_width", 0, 0, 1, 0.125, 0.0625, 0.1875),
        ("r2_mass", 1, 0, 0, 1.55, 0.775, 2.325),
        ("r2_width", 1, 0, 1, 0.15, 0.075, 0.225),
    ],
    "no_trans": [
        ("phi1680_mass", 1, 0, 0, 1.66, 0.83, 2.49),
        ("phi1680_width", 1, 0, 1, 0.125, 0.0625, 0.1875),
        ("K1_1410_mass", 2, 0, 0, 1.402, 0.701, 2.103),
        ("K1_1410_width", 2, 0, 1, 0.149, 0.0745, 0.2235),
    ],
    "with_trans": [
        ("phi1680_mass", 1, 0, 0, 1.66, 0.83, 2.49),
        ("phi1680_width", 1, 0, 1, 0.125, 0.0625, 0.1875),
        ("K1_1410_mass", 2, 0, 0, 1.402, 0.701, 2.103),
        ("K1_1410_width", 2, 0, 1, 0.149, 0.0745, 0.2235),
    ],
    "dupjp": [
        ("phi1680_mass", 0, 0, 0, 1.66, 0.83, 2.49),
        ("phi1680_width", 0, 0, 1, 0.125, 0.0625, 0.1875),
    ],
    "nested_free": [
        ("n1_mass", 0, 0, 0, 1.9, 0.95, 2.85),
        ("n1_width", 0, 0, 1, 0.15, 0.075, 0.225),
        ("n2_mass", 0, 1, 0, 1.3, 0.65, 1.95),
        ("n2_width", 0, 1, 1, 0.18, 0.09, 0.27),
        ("n3_mass", 0, 2, 0, 0.6, 0.3, 0.9),
        ("n3_width", 0, 2, 1, 0.2, 0.1, 0.3),
        ("n4_mass", 1, 0, 0, 2.4, 1.2, 3.6),
        ("n4_width", 1, 0, 1, 0.16, 0.08, 0.24),
        ("n5_mass", 1, 1, 0, 1.9, 0.95, 2.85),
        ("n5_width", 1, 1, 1, 0.19, 0.095, 0.285),
        ("n6_mass", 1, 2, 0, 1.5, 0.75, 2.25),
        ("n6_width", 1, 2, 1, 0.22, 0.11, 0.33),
    ],
    "with_deep_trans": [],
    "trans_multi": [],
    "trans_multi_step": [],
    "chains_exact_trans": [],
}

#: 静态 Profile golden（与参数化无关；按 chain×JP / wave 级语义，见 doc §1.3）。
EXPECTED_PROFILE = {
    "simple": dict(
        nChains=1, nWaves=1, nBlocks=1, nAmplitudes=1,
        nSlGroups=1, nPartialWaves=1, nSlTotal=1, nSigmaTotal=1, nTheta=2,
        slcombs=[1], nsigma=[1],
    ),
    "no_trans": dict(
        nChains=3, nWaves=6, nBlocks=6, nAmplitudes=6,
        nSlGroups=6, nPartialWaves=6, nSlTotal=3, nSigmaTotal=3, nTheta=4,
        slcombs=[1, 1, 1], nsigma=[1, 1, 1],
    ),
    "with_trans": dict(
        nChains=3, nWaves=6, nBlocks=6, nAmplitudes=6,
        nSlGroups=6, nPartialWaves=6, nSlTotal=3, nSigmaTotal=3, nTheta=4,
        slcombs=[1, 1, 1], nsigma=[1, 1, 1],
    ),
    "with_deep_trans": dict(
        nChains=2, nWaves=4, nBlocks=4, nAmplitudes=16,
        nSlGroups=4, nPartialWaves=4, nSlTotal=8, nSigmaTotal=2, nTheta=0,
        slcombs=[4, 4], nsigma=[1, 1],
    ),
    "custom": dict(
        nChains=1, nWaves=1, nBlocks=1, nAmplitudes=1,
        nSlGroups=1, nPartialWaves=1, nSlTotal=1, nSigmaTotal=1, nTheta=4,
        slcombs=[1], nsigma=[1],
    ),
    "constraints_fix": dict(
        nChains=1, nWaves=2, nBlocks=2, nAmplitudes=2,
        nSlGroups=2, nPartialWaves=2, nSlTotal=1, nSigmaTotal=1, nTheta=3,
        slcombs=[1], nsigma=[1],
    ),
    "constraints_free": dict(
        nChains=1, nWaves=2, nBlocks=2, nAmplitudes=2,
        nSlGroups=2, nPartialWaves=2, nSlTotal=1, nSigmaTotal=1, nTheta=3,
        slcombs=[1], nsigma=[1],
    ),
    "constraints_equal": dict(
        nChains=1, nWaves=2, nBlocks=2, nAmplitudes=2,
        nSlGroups=2, nPartialWaves=2, nSlTotal=1, nSigmaTotal=1, nTheta=3,
        slcombs=[1], nsigma=[1],
    ),
    "constraints_range": dict(
        nChains=1, nWaves=2, nBlocks=2, nAmplitudes=2,
        nSlGroups=2, nPartialWaves=2, nSlTotal=1, nSigmaTotal=1, nTheta=4,
        slcombs=[1], nsigma=[1],
    ),
    "trans_multi": dict(
        nChains=3, nWaves=6, nBlocks=6, nAmplitudes=6,
        nSlGroups=6, nPartialWaves=6, nSlTotal=3, nSigmaTotal=3, nTheta=0,
        slcombs=[1, 1, 1], nsigma=[1, 1, 1],
    ),
    "trans_multi_step": dict(
        nChains=3, nWaves=6, nBlocks=6, nAmplitudes=24,
        nSlGroups=6, nPartialWaves=6, nSlTotal=12, nSigmaTotal=3, nTheta=0,
        slcombs=[4, 4, 4], nsigma=[1, 1, 1],
    ),
    "dupjp": dict(
        nChains=1, nWaves=2, nBlocks=2, nAmplitudes=2,
        nSlGroups=2, nPartialWaves=2, nSlTotal=1, nSigmaTotal=1, nTheta=2,
        slcombs=[1], nsigma=[1],
    ),
    "nested_free": dict(
        nChains=2, nWaves=2, nBlocks=2, nAmplitudes=19,
        nSlGroups=2, nPartialWaves=2, nSlTotal=19, nSigmaTotal=2, nTheta=12,
        slcombs=[3, 16], nsigma=[1, 1],
    ),
    # chains_exact 把多命中链复制成独立实例（6 条链），因此 chain×JP 计数变为 6。
    "chains_exact_trans": dict(
        nChains=6, nWaves=6, nBlocks=6, nAmplitudes=24,
        nSlGroups=6, nPartialWaves=6, nSlTotal=24, nSigmaTotal=6, nTheta=0,
        slcombs=[4, 4, 4, 4, 4, 4], nsigma=[1, 1, 1, 1, 1, 1],
    ),
}


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _mode_label(case: str, mode: int) -> str:
    return f"[{case} fit_mode={mode}]"


def _coupling_device() -> torch.device:
    """与 `ana.getExtendedVector` 的设备要求一致（CPU 构建必须 CPU 张量）。"""
    return torch.device("cuda:0") if ctpwa.backend() == "cuda" else torch.device("cpu")


def _complex_tensor(values) -> torch.Tensor:
    return torch.tensor([complex(v) for v in values], dtype=torch.complex128,
                        device=_coupling_device())


def _to_numpy_complex(t: torch.Tensor) -> np.ndarray:
    return t.detach().cpu().to(torch.complex128).numpy()


def _ghost_tuple(g):
    return (g.memberBlock, g.memberResonance, g.memberParam, g.ownerSlot)


def _broadcast_tuple(b):
    return (b.memberBlock, b.memberResonance, b.ownerBlock, b.ownerResonance)


def _write_chains_exact_config(directory: Path) -> Path:
    """生成 `chains_exact + trans` 配置（复用 trans_multi_step 的全部完整链串）。"""
    base_path = CONFIGS_DIR / "trans_multi_step.yml"
    base = ctpwa.decayinfo(str(base_path))
    assert base.isValid(), f"trans_multi_step.yml 应有效: {base.errors()}"
    chains = base.exactchains()
    assert chains, "trans_multi_step 应能列出完整链串"
    (directory / "chains.inp").write_text("\n".join(chains) + "\n", encoding="utf-8")
    text = read_config(base_path)
    assert "Constraints:\n" in text, "trans_multi_step.yml 缺少 Constraints 段"
    cfg = directory / "chains_exact.yml"
    write_config(
        cfg,
        replace_exact(
            text,
            "Constraints:\n",
            'Constraints:\n  chains_exact: "chains.inp"\n',
            label="trans_multi_step Constraints",
        ),
    )
    return cfg


@pytest.fixture(scope="module")
def config_cases(tmp_path_factory):
    """配置键 -> 配置文件（chains_exact_trans 动态生成）。"""
    cases = {key: str(CONFIGS_DIR / f"{key}.yml") for key in PARAM_PLAN_CONFIGS}
    exact_dir = tmp_path_factory.mktemp("plan_chains_exact")
    cases["chains_exact_trans"] = str(_write_chains_exact_config(exact_dir))
    return cases


def _extend_from_plan(plan, p_values):
    """按合同公式由 CouplingMap 重建扩展振幅系数向量。

    v[a] = ampChainRatio[a] * p[ampChain[a]] * Π_{s∈ampStepParams[a]} p[nChainFree + s]
    """
    c = plan.coupling
    nch = c.nChainFree
    nst = c.nStepFree
    nvec = plan.nVector()
    assert len(p_values) == nvec
    assert c.nFree == nvec == len(c.paramNames)
    assert nch + nst == c.nFree, (
        f"nChainFree({nch}) + nStepFree({nst}) != nFree({c.nFree})"
    )
    out = []
    for a in range(c.nAmps):
        ci = c.ampChain[a]
        if ci < 0:
            out.append(0j)
            continue
        assert 0 <= ci < nch, f"ampChain[{a}]={ci} 超出 [0,{nch})"
        v = complex(c.ampChainRatio[a]) * complex(p_values[ci])
        for s in c.ampStepParams[a]:
            assert 0 <= s < nst, f"ampStepParams[{a}] 含越界 step 下标 {s}（nStepFree={nst}）"
            v *= complex(p_values[nch + s])
        out.append(v)
    return out


def _assert_coupling_matches_analysis(case: str, mode: int, plan, ana) -> None:
    """CouplingMap 元数据 + 重建映射 vs `ana.getExtendedVector`（基向量 + 确定向量）。"""
    label = _mode_label(case, mode)
    c = plan.coupling
    nvec = plan.nVector()

    assert c.nAmps == len(ana.getAmplitudeNames()), (
        f"{label}: coupling.nAmps={c.nAmps} != analysis 振幅数 "
        f"{len(ana.getAmplitudeNames())}"
    )
    assert c.nFree == nvec, f"{label}: coupling.nFree={c.nFree} != nVector={nvec}"
    assert len(c.paramNames) == nvec, (
        f"{label}: coupling.paramNames 长度 {len(c.paramNames)} != nVector {nvec}"
    )
    assert len(c.ampChain) == c.nAmps, f"{label}: ampChain 长度 != nAmps"
    assert len(c.ampChainRatio) == c.nAmps, f"{label}: ampChainRatio 长度 != nAmps"
    assert len(c.ampStepParams) == c.nAmps, f"{label}: ampStepParams 长度 != nAmps"
    # chainNames：FREEPARAMS 每个 active chain 一项；VSPACE 在 needs_split 分支
    # 沿用旧 Initialize 行为保持为空（lead 合同），非 split 时与 active chain 数一致。
    if mode == 0:
        assert len(c.chainNames) == c.nChainFree, (
            f"{label}: FREEPARAMS chainNames 数 {len(c.chainNames)} != nChainFree {c.nChainFree}"
        )
    else:
        assert len(c.chainNames) in (0, c.nChainFree), (
            f"{label}: VSPACE chainNames 数 {len(c.chainNames)} 既非 0 也非 nChainFree {c.nChainFree}"
        )
    assert len(set(c.chainNames)) == len(c.chainNames), (
        f"{label}: chainNames 有重复: {c.chainNames}"
    )
    assert all(isinstance(n, str) and n for n in c.chainNames), (
        f"{label}: chainNames 含空/非法项: {c.chainNames}"
    )
    assert len(set(c.paramNames)) == len(c.paramNames), (
        f"{label}: 耦合参数名不唯一: {c.paramNames}"
    )
    for a in range(c.nAmps):
        assert 0 <= c.ampChain[a] < c.nChainFree, (
            f"{label}: ampChain[{a}]={c.ampChain[a]} 超出 [0,{c.nChainFree})"
        )
        assert all(0 <= s < c.nStepFree for s in c.ampStepParams[a]), (
            f"{label}: ampStepParams[{a}]={c.ampStepParams[a]} 越界（nStepFree={c.nStepFree}）"
        )
        assert np.isfinite(c.ampChainRatio[a]), (
            f"{label}: ampChainRatio[{a}]={c.ampChainRatio[a]} 非有限"
        )

    if mode == 1:
        assert c.nStepFree == 0, f"{label}: VSPACE 不应有 step 自由参数"
        assert c.nChainFree == c.nFree, (
            f"{label}: VSPACE 期望 nChainFree==nFree，实际 {c.nChainFree} vs {c.nFree}"
        )
        assert all(not s for s in c.ampStepParams), (
            f"{label}: VSPACE 的 ampStepParams 应为空"
        )

    # 基向量：逐个 free 耦合方向（e_k）与 ana.getExtendedVector 一致。
    for k in range(nvec):
        e = [0j] * nvec
        e[k] = 1.0 + 0j
        got = _to_numpy_complex(ana.getExtendedVector(_complex_tensor(e)))
        assert got.shape == (c.nAmps,), (
            f"{label}: getExtendedVector 返回长度 {got.shape} != nAmps {c.nAmps}"
        )
        exp = np.asarray(_extend_from_plan(plan, e), dtype=np.complex128)
        np.testing.assert_allclose(
            got, exp, rtol=1e-12, atol=1e-12,
            err_msg=f"{label}: 基向量 e[{k}] 映射与 CouplingMap 重建不一致",
        )

    # 全非零确定向量：覆盖 step 参数的乘积项（基向量下 chain=0 会吃掉 step 项）。
    det = [complex(0.5 + 0.1 * k, -0.2 + 0.07 * k) for k in range(nvec)]
    got = _to_numpy_complex(ana.getExtendedVector(_complex_tensor(det)))
    exp = np.asarray(_extend_from_plan(plan, det), dtype=np.complex128)
    np.testing.assert_allclose(
        got, exp, rtol=1e-12, atol=1e-12,
        err_msg=f"{label}: 确定向量映射与 CouplingMap 重建不一致",
    )

    # 参考相位固定（p[0]=1+0i）的确定向量：拟合脚本常用形态。
    nominal = [complex(1.0, 0.0)] + [
        complex(0.35 + 0.07 * k, 0.11 - 0.05 * k) for k in range(1, nvec)
    ]
    got = _to_numpy_complex(ana.getExtendedVector(_complex_tensor(nominal)))
    exp = np.asarray(_extend_from_plan(plan, nominal), dtype=np.complex128)
    np.testing.assert_allclose(
        got, exp, rtol=1e-12, atol=1e-12,
        err_msg=f"{label}: 固定参考相位确定向量映射与 CouplingMap 重建不一致",
    )


def _assert_theta_slots(case: str, mode: int, info, plan, ana=None) -> None:
    """ThetaBindings：名字/顺序/init/lower/upper/block/res/param/ghost/broadcast。"""
    label = _mode_label(case, mode)
    theta = plan.theta
    slots = list(theta.slots)
    expected = EXPECTED_THETA[case]

    assert plan.nTheta() == len(slots) == theta.nFree() == len(expected), (
        f"{label}: nTheta/slots 数量不一致: plan={plan.nTheta()}, "
        f"slots={len(slots)}, theta.nFree={theta.nFree()}, expected={len(expected)}"
    )
    assert theta.names() == [s.name for s in slots] == plan.thetaParamNames(), (
        f"{label}: theta 名/顺序不一致: names={theta.names()}, "
        f"thetaParamNames={plan.thetaParamNames()}"
    )

    for s, (exp_name, exp_block, exp_res, exp_param, exp_init, exp_lo, exp_hi) in zip(
        slots, expected
    ):
        assert s.name == exp_name, f"{label}: theta slot 名 {s.name!r} != {exp_name!r}"
        assert s.blockIndex == exp_block, (
            f"{label}: {s.name} blockIndex={s.blockIndex} != {exp_block}"
        )
        assert s.resonanceIndex == exp_res, (
            f"{label}: {s.name} resonanceIndex={s.resonanceIndex} != {exp_res}"
        )
        assert s.paramIndex == exp_param, (
            f"{label}: {s.name} paramIndex={s.paramIndex} != {exp_param}"
        )
        assert s.initValue == pytest.approx(exp_init, rel=1e-12, abs=1e-12)
        assert s.lower == pytest.approx(exp_lo, rel=1e-12, abs=1e-12), (
            f"{label}: {s.name} lower={s.lower} != {exp_lo}"
        )
        assert s.upper == pytest.approx(exp_hi, rel=1e-12, abs=1e-12), (
            f"{label}: {s.name} upper={s.upper} != {exp_hi}"
        )

    # ghost / broadcast 边界与语义（var_equal 在 constraints_equal 中唯一出现）。
    ghosts = list(theta.varEqualGhosts)
    if case == "constraints_equal":
        assert len(ghosts) == 1, f"{label}: constraints_equal 应有 1 个 var_equal ghost: {ghosts}"
        g = ghosts[0]
        assert (g.memberBlock, g.memberResonance, g.memberParam) == (1, 0, 0), (
            f"{label}: var_equal ghost 成员应为 block1/res0/param0(r2_mass)，实际 "
            f"(block={g.memberBlock}, res={g.memberResonance}, param={g.memberParam})"
        )
        assert g.ownerSlot == 0, f"{label}: r2_mass 应共享 owner slot 0 (r1_mass)，实际 {g.ownerSlot}"
    else:
        assert not ghosts, f"{label}: 非 var_equal 配置不应有 ghost: {ghosts}"

    broadcasts = list(theta.conjugateBroadcasts)
    if case in ("no_trans", "with_trans"):
        # 同名共振 K1_1410 的第二条链（block4）共享首个 owner block2 的参数槽。
        assert any(
            b.memberBlock == 4 and b.memberResonance == 0
            and b.ownerBlock == 2 and b.ownerResonance == 0
            for b in broadcasts
        ), (
            f"{label}: 应记录 K1_1410 第二个 block 的 conjugate broadcast "
            f"(member block4 -> owner block2)，实际 {broadcasts}"
        )
    for b in broadcasts:
        p = plan.profile
        assert 0 <= b.memberBlock < p.nBlocks, f"{label}: broadcast memberBlock 越界 {b}"
        assert 0 <= b.ownerBlock < p.nBlocks, f"{label}: broadcast ownerBlock 越界 {b}"
        assert b.memberResonance >= 0 and b.ownerResonance >= 0, (
            f"{label}: broadcast resonance 下标非法 {b}"
        )

    if ana is None:
        return

    # 实际 analysis/AmpCalc 对照。
    nvec = ana.getNVector()
    ana_names = list(ana.getParamNames())
    assert ana_names[:nvec] == plan.couplingParamNames(), (
        f"{label}: ana.getParamNames 耦合段与 plan 不一致"
    )
    assert ana_names[nvec:] == [s.name for s in slots], (
        f"{label}: ana.getParamNames theta 段与实际 slots/plan 不一致\n"
        f"  ana : {ana_names[nvec:]}\n  plan: {[s.name for s in slots]}"
    )
    free = ana.getFreeResParams().detach().cpu().double()
    assert tuple(free.shape) == (3, len(slots)), (
        f"{label}: getFreeResParams shape={tuple(free.shape)} != (3,{len(slots)})"
    )
    for i, s in enumerate(slots):
        assert free[0, i].item() == pytest.approx(s.initValue, rel=1e-12, abs=1e-12), (
            f"{label}: {s.name} init 与 ana.getFreeResParams 不一致"
        )
        assert free[1, i].item() == pytest.approx(s.lower, rel=1e-12, abs=1e-12), (
            f"{label}: {s.name} lower 与 ana.getFreeResParams 不一致"
        )
        assert free[2, i].item() == pytest.approx(s.upper, rel=1e-12, abs=1e-12), (
            f"{label}: {s.name} upper 与 ana.getFreeResParams 不一致"
        )

    # AmpCalc 真实自由 block 的 slots 必须与 ThetaBindings 完全对齐（独立真相来源）。
    fb = ana.getFreeBlockInfo()
    fb_groups = [list(d["slot_names"]) for d in fb]
    plan_groups = []
    for s in slots:
        if not plan_groups or plan_groups[-1][0] != s.blockIndex:
            plan_groups.append((s.blockIndex, []))
        plan_groups[-1][1].append(s.name)
    assert [names for _, names in plan_groups] == fb_groups, (
        f"{label}: ThetaBindings block 分组与 AmpCalc::getFreeBlockInfo 不一致\n"
        f"  plan: {[names for _, names in plan_groups]}\n  amp : {fb_groups}"
    )
    flat_fb = [name for names in fb_groups for name in names]
    assert flat_fb == plan.thetaParamNames(), (
        f"{label}: AmpCalc slots 顺序 != plan.thetaParamNames\n"
        f"  amp : {flat_fb}\n  plan: {plan.thetaParamNames()}"
    )
    assert len(set(s.blockIndex for s in slots)) == len(fb_groups), (
        f"{label}: theta slot 的 blockIndex 分组数 {len(set(s.blockIndex for s in slots))} "
        f"!= 自由 block 数 {len(fb_groups)}"
    )


def _assert_profile(case: str, info, plan, ana=None) -> None:
    """Profile：静态计数、与 ParameterPlan/FREEPARAMS 无关、与 analysis 计数一致。"""
    label = f"[{case}]"
    p = plan.profile
    prof = info.profile()
    exp = EXPECTED_PROFILE[case]

    fields = [
        "nChains", "nWaves", "nBlocks", "nAmplitudes",
        "nSlGroups", "nPartialWaves", "nSlTotal", "nSigmaTotal", "nTheta",
    ]
    for f in fields:
        val = getattr(p, f)
        assert val == exp[f], f"{label}: profile.{f}={val} != {exp[f]}"
        assert getattr(prof, f) == val, (
            f"{label}: plan.profile.{f}={val} != DecayInfo.profile().{f}={getattr(prof, f)}"
        )
    assert list(p.slcombsPerJp) == exp["slcombs"], (
        f"{label}: slcombsPerJp={list(p.slcombsPerJp)} != {exp['slcombs']}"
    )
    assert list(p.nsigmaPerJp) == exp["nsigma"], (
        f"{label}: nsigmaPerJp={list(p.nsigmaPerJp)} != {exp['nsigma']}"
    )
    assert p.nSlTotal == sum(p.slcombsPerJp), (
        f"{label}: nSlTotal={p.nSlTotal} != sum(slcombsPerJp)={sum(p.slcombsPerJp)}"
    )
    assert p.nSigmaTotal == sum(p.nsigmaPerJp), (
        f"{label}: nSigmaTotal={p.nSigmaTotal} != sum(nsigmaPerJp)={sum(p.nsigmaPerJp)}"
    )
    assert p.nWaves == p.nBlocks == len(info.resonanceNames())
    assert p.nAmplitudes == info.nAmplitudes() == len(info.amplitudeNames())
    assert p.nChains == len(info.chains())
    assert p.nTheta == plan.nTheta()

    if ana is not None:
        sl = ana.getSLVectors().detach().cpu().tolist()
        assert p.nPartialWaves == p.nSlGroups == len(sl), (
            f"{label}: profile.nPartialWaves/nSlGroups 与 ana.getSLVectors() 长度不一致: "
            f"profile=({p.nPartialWaves},{p.nSlGroups}), getSLVectors={sl}"
        )
        assert list(ana.getAmplitudeNames()) == list(info.amplitudeNames()), (
            f"{label}: analysis 的 amplitude_names 与 DecayInfo 不一致"
        )


# ---------------------------------------------------------------------------
# 1) 参数计划 vs 真实 analysis/AmpCalc slots（FREEPARAMS + VSPACE 全量）
# ---------------------------------------------------------------------------

@pytest.mark.internal
@pytest.mark.parametrize("case", ALL_CASES)
def test_plan_matches_analysis(case, config_cases, fresh_analysis):
    """对每个配置分别构建 mode 0/1 的真实 analysis，逐项对照 ParameterPlan。"""
    Spec = ctpwa._internal.ParameterizationSpec
    cfg = config_cases[case]
    info = ctpwa.decayinfo(cfg)
    assert info.isValid(), f"[{case}] DecayInfo 无效: {info.errors()}"
    plans = {0: info.parameterPlan(0), 1: info.parameterPlan(1)}

    for mode in (0, 1):
        label = _mode_label(case, mode)
        ana = fresh_analysis(cfg, mode)
        plan = plans[mode]

        assert ana.getFitMode() == mode, f"{label}: getFitMode()={ana.getFitMode()}"
        assert ana.isValid(), f"{label}: analysis.isValid() 应为 True"
        assert plan.spec == (Spec.FREEPARAMS if mode == 0 else Spec.VSPACE)
        assert plan.specName == ("FREEPARAMS" if mode == 0 else "VSPACE")

        # ---- 参数向量/nVector/nTheta/nParams/名字 ----
        assert plan.nVector() == ana.getNVector(), (
            f"{label}: nVector={plan.nVector()} != ana.getNVector()={ana.getNVector()}"
        )
        assert plan.nTheta() == ana.getNFreeTheta(), (
            f"{label}: nTheta={plan.nTheta()} != ana.getNFreeTheta()={ana.getNFreeTheta()}"
        )
        assert plan.nParams() == ana.getNParams() == (
            2 * ana.getNVector() + ana.getNFreeTheta()
        ), f"{label}: nParams 不一致"
        assert plan.paramNames() == list(ana.getParamNames()), (
            f"{label}: plan.paramNames 与 ana.getParamNames 不一致\n"
            f"  plan: {plan.paramNames()}\n  ana : {list(ana.getParamNames())}"
        )
        assert plan.couplingParamNames() == list(ana.getParamNames())[:plan.nVector()]
        assert plan.thetaParamNames() == list(ana.getParamNames())[plan.nVector():]

        # ---- theta slots（对真实 analysis 与 AmpCalc free blocks）----
        _assert_theta_slots(case, mode, info, plan, ana=ana)

        # ---- profile ----
        _assert_profile(case, info, plan, ana=ana)

        # ---- coupling mapping ----
        _assert_coupling_matches_analysis(case, mode, plan, ana)

        # ---- analysis 共享的 DecayInfo 与 plan 一致 ----
        gi = ana.getDecayInfo()
        assert isinstance(gi, ctpwa.decayinfo), f"{label}: getDecayInfo 返回类型错误"
        assert gi.isValid()
        assert gi.parameterPlan(mode).paramNames() == plan.paramNames(), (
            f"{label}: ana.getDecayInfo().parameterPlan(mode) 与独立 DecayInfo 不一致"
        )
        assert gi.paramNames() == info.paramNames()
        assert gi.resonanceParamNames() == info.resonanceParamNames()


@pytest.mark.parametrize("case", ALL_CASES)
def test_vspace_does_not_reexpand_physical_model(case, config_cases):
    """VSPACE 只改 coupling mapping/param names；物理模型/theta/profile 与 FREEPARAMS 相同。"""
    cfg = config_cases[case]
    info = ctpwa.decayinfo(cfg)
    assert info.isValid(), f"[{case}] {info.errors()}"
    fresh = ctpwa.decayinfo(cfg)  # 独立构造的模型视图应完全相同
    fp = info.parameterPlan(0)
    vp = info.parameterPlan(1)

    # 物理模型只展开一次：静态视图不随 parameterPlan 调用或重复构造变化。
    assert info.exactchains() == fresh.exactchains()
    assert info.amplitudeNames() == fresh.amplitudeNames()
    assert info.resonanceNames() == fresh.resonanceNames()
    assert [c.name for c in info.chains()] == [c.name for c in fresh.chains()]
    assert [c.counts() for c in info.chains()] == [c.counts() for c in fresh.chains()]

    # theta 绑定完全相同。
    assert vp.thetaParamNames() == fp.thetaParamNames()
    for s_fp, s_vp in zip(fp.theta.slots, vp.theta.slots):
        assert (s_vp.name, s_vp.blockIndex, s_vp.resonanceIndex, s_vp.paramIndex) == (
            s_fp.name, s_fp.blockIndex, s_fp.resonanceIndex, s_fp.paramIndex
        )
        assert s_vp.initValue == pytest.approx(s_fp.initValue, rel=0, abs=0)
        assert s_vp.lower == pytest.approx(s_fp.lower, rel=0, abs=0)
        assert s_vp.upper == pytest.approx(s_fp.upper, rel=0, abs=0)
    assert [_ghost_tuple(g) for g in vp.theta.varEqualGhosts] == [
        _ghost_tuple(g) for g in fp.theta.varEqualGhosts
    ]
    assert [_broadcast_tuple(b) for b in vp.theta.conjugateBroadcasts] == [
        _broadcast_tuple(b) for b in fp.theta.conjugateBroadcasts
    ]

    # profile 与参数化无关。
    for f in ("nChains", "nWaves", "nBlocks", "nAmplitudes", "nSlGroups",
              "nPartialWaves", "nSlTotal", "nSigmaTotal", "nTheta"):
        assert getattr(vp.profile, f) == getattr(fp.profile, f), (
            f"[{case}] VSPACE profile.{f} 与 FREEPARAMS 不同"
        )
    assert list(vp.profile.slcombsPerJp) == list(fp.profile.slcombsPerJp)
    assert list(vp.profile.nsigmaPerJp) == list(fp.profile.nsigmaPerJp)

    # nAmps 是物理模型属性；trans 折叠的 ratio 在 VSPACE 下保留。
    assert vp.coupling.nAmps == fp.coupling.nAmps == info.nAmplitudes()
    assert list(vp.coupling.ampChainRatio) == pytest.approx(
        list(fp.coupling.ampChainRatio), rel=1e-12, abs=1e-12
    )

    # VSPACE 耦合参数名：每个名字都来自模型振幅名全集，且唯一。
    vp_names = list(vp.couplingParamNames())
    assert len(set(vp_names)) == len(vp_names), f"[{case}] VSPACE 参数名重复: {vp_names}"
    amp_names = set(info.amplitudeNames())
    assert all(n in amp_names for n in vp_names), (
        f"[{case}] VSPACE 参数名不是模型振幅名: "
        f"{[n for n in vp_names if n not in amp_names]}"
    )

    # 无 step 参数的配置：无 step 时 FREEPARAMS/VSPACE 映射本身一致（只差参数名）。
    if case in ("simple", "no_trans", "with_trans", "trans_multi"):
        assert list(vp.coupling.ampChain) == list(fp.coupling.ampChain)
        assert vp.coupling.nFree == fp.coupling.nFree
        assert vp.coupling.nChainFree == fp.coupling.nChainFree
    # VSPACE 永远不含 step 自由参数。
    assert vp.coupling.nStepFree == 0
    assert all(not s for s in vp.coupling.ampStepParams)


def test_vspace_param_names_match_old_owner_semantics(config_cases):
    """VSPACE 名对齐旧 getParamNames(mode=1) 的 owner 语义：不含 ratio!=1 折叠链名。"""
    # with_trans: R_Keta_1 折叠进 R_Keta_0（ratio=-1），参数名应是 Kp 链而非 Km 链。
    info = ctpwa.decayinfo(config_cases["with_trans"])
    vp_names = list(info.parameterPlan(1).couplingParamNames())
    assert len(vp_names) == 4
    assert sum(n.startswith("Jpsi→Kp+K1_") for n in vp_names) == 2, vp_names
    assert sum(n.startswith("Jpsi→eta+phi") for n in vp_names) == 2, vp_names
    assert not any(n.startswith("Jpsi→Km+") for n in vp_names), (
        f"with_trans VSPACE 名不应含 ratio=-1 的折叠链名: {vp_names}"
    )

    # trans_multi: [rho0, rhop, rhom]:[-1, 1]，rhop 为 ratio=-1 折叠链，rho_b 链名保留 pip+rho_b。
    for key in ("trans_multi", "trans_multi_step"):
        info = ctpwa.decayinfo(config_cases[key])
        vp_names = list(info.parameterPlan(1).couplingParamNames())
        assert vp_names, f"{key}: VSPACE 参数名为空"
        assert any("pip+rho_b" in n for n in vp_names), f"{key}: 缺少 rhom(+1) 链名: {vp_names}"
        assert not any("pim+rho_b" in n for n in vp_names), (
            f"{key}: VSPACE 名不应含 rhop(-1) 折叠链名: {vp_names}"
        )


def test_chains_exact_and_trans_plan_equals_base(config_cases):
    """chains_exact + trans：参数计划（耦合映射/名字/theta）与未过滤配置逐项一致。"""
    base = ctpwa.decayinfo(config_cases["trans_multi_step"])
    filt = ctpwa.decayinfo(config_cases["chains_exact_trans"])
    assert base.isValid() and filt.isValid()
    # 物理链串与振幅数不变；profile 的 chain 级计数除外（chains_exact 复制实例后
    # nChains/slcombsPerJp 变为 6 项，见 EXPECTED_PROFILE）。
    assert base.exactchains() == filt.exactchains()
    assert base.nAmplitudes() == filt.nAmplitudes()
    for mode in (0, 1):
        bp = base.parameterPlan(mode)
        fp = filt.parameterPlan(mode)
        assert fp.paramNames() == bp.paramNames(), (
            f"chains_exact mode={mode}: paramNames 与 base 不一致"
        )
        assert fp.nVector() == bp.nVector() and fp.nTheta() == bp.nTheta()
        assert list(fp.coupling.ampChain) == list(bp.coupling.ampChain)
        assert list(fp.coupling.ampChainRatio) == pytest.approx(
            list(bp.coupling.ampChainRatio), rel=1e-12, abs=1e-12
        )
        assert [list(x) for x in fp.coupling.ampStepParams] == [
            list(x) for x in bp.coupling.ampStepParams
        ]
        assert fp.coupling.nFree == bp.coupling.nFree
        assert fp.coupling.nChainFree == bp.coupling.nChainFree
        assert fp.coupling.nStepFree == bp.coupling.nStepFree


# ---------------------------------------------------------------------------
# 2) 默认兼容与 fit_mode 映射（analysis）
# ---------------------------------------------------------------------------

def test_analysis_default_mode_equivalence_and_vspace():
    """analysis(config) 与 analysis(config, 0) 等价；analysis(config,1) 对应 plan(VSPACE)。"""
    cfg = str(CONFIGS_DIR / "simple.yml")
    info = ctpwa.decayinfo(cfg)
    plan0 = info.parameterPlan(0)
    plan1 = info.parameterPlan(1)
    det = [complex(1.0, 0.0)] + [complex(0.35, -0.12) for _ in range(plan0.nVector() - 1)]

    analyses = []
    try:
        a_default = ctpwa.analysis(cfg)
        a0 = ctpwa.analysis(cfg, 0)
        a1 = ctpwa.analysis(cfg, 1)
        analyses.extend([a_default, a0, a1])

        for ana, plan, mode in ((a_default, plan0, 0), (a0, plan0, 0), (a1, plan1, 1)):
            assert ana.getFitMode() == mode
            assert ana.getNVector() == plan.nVector()
            assert ana.getNFreeTheta() == plan.nTheta()
            assert ana.getNParams() == plan.nParams()
            assert list(ana.getParamNames()) == plan.paramNames()
            assert ana.getFreeResParams().shape == (3, plan.nTheta())
            np.testing.assert_allclose(
                _to_numpy_complex(ana.getExtendedVector(_complex_tensor(det))),
                np.asarray(_extend_from_plan(plan, det), dtype=np.complex128),
                rtol=1e-12, atol=1e-12,
            )

        # 不传 fit_mode == 显式 0：向量/名字/theta 完全一致。
        assert a_default.getFitMode() == a0.getFitMode() == 0
        assert a_default.getNVector() == a0.getNVector()
        assert a_default.getNFreeTheta() == a0.getNFreeTheta()
        assert list(a_default.getParamNames()) == list(a0.getParamNames())
        torch.testing.assert_close(
            a_default.getFreeResParams(), a0.getFreeResParams(),
            rtol=0, atol=0,
        )
        np.testing.assert_allclose(
            _to_numpy_complex(a_default.getExtendedVector(_complex_tensor(det))),
            _to_numpy_complex(a0.getExtendedVector(_complex_tensor(det))),
            rtol=1e-12, atol=1e-12,
        )
        # VSPACE 与默认模式：theta 段相同，耦合段来自 plan(VSPACE)。
        assert a1.getNFreeTheta() == a0.getNFreeTheta()
        assert list(a1.getParamNames())[a1.getNVector():] == list(
            a0.getParamNames()
        )[a0.getNVector():]
        assert list(a1.getParamNames())[:a1.getNVector()] == plan1.couplingParamNames()
    finally:
        for ana in analyses:
            ana.release()
