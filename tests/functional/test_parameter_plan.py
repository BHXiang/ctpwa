"""L2 参数计划 host 合同：ParameterizationSpec / ParameterPlan / CouplingMap / ThetaBindings / Profile。

合同来源：ARCHITECTURE_REFACTOR_PLAN.md §1.3 / §3.3.8 / §4 (INV-01/02/08) /
§5 Phase 1 (G1) / §7.3，以及 doc/architecture-m1-notes.md §1.2/§1.3。

覆盖：
- `ctpwa._internal.ParameterizationSpec`（FREEPARAMS/VSPACE）与
  `DecayInfo.parameterPlan(spec)`（None / int / enum）的选择与不可变契约；
- 默认兼容：`DecayInfo.paramNames()` 只返回 FREEPARAMS 耦合名；
  `resonanceParamNames()` 返回修正后的 free theta 名；
- `ThetaBindings` 槽顺序/block/res/param/init/bounds 与 config 语义严格一致
  (`fix_var` / `free_var` / `var_equal` / `var_range` / `trans` / `chains_exact + trans` /
  `dupjp` / `nested_free`)；
- `CouplingMap` 的 chain/ratio/step 元数据与独立 golden 一致；
- `Profile` 静态计数（chain×JP / wave 级）与 config 结构 golden 一致；
- Custom 未声明/部分声明 `free` 的统一 free 语义（不再全自由特例）；
- `example/config.yml` 有效、R_Keta → K+η 链/振幅与 K1_1410（1^- K*(1410)-like，
  历史命名）参数存在；
- 非法 `fit_mode` 构造 analysis 必须显式失败。

真实 `analysis` / `AmpCalc` slots 对照与 VSPACE/默认模式等价性属 L3 过程验证，
见 `tests/scenarios/test_parameter_plan_analysis.py`；本文件只保留 host 计划合同
（以及 Custom free 语义与非法 fit_mode 两个轻量 analysis 边界）。

测试使用 `_internal.ParameterizationSpec` / 内部计划类型，标 `internal`。
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

import ctpwa
from support.configs import absolutize_data_paths, read_config, replace_exact, write_config
from support.paths import CONFIGS_DIR, EXAMPLE_DIR

pytestmark = pytest.mark.internal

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

#: FREEPARAMS 耦合映射的独立 golden（无 step 参数的配置，由 trans 折叠语义推导）。
#: (nChainFree, nStepFree, ampChain, ampChainRatio)
EXPECTED_FREEPARAMS_COUPLING = {
    "simple": (1, 0, [0], [1.0]),
    "custom": (1, 0, [0], [1.0]),
    "dupjp": (2, 0, [0, 1], [1.0, 1.0]),
    "constraints_fix": (2, 0, [0, 1], [1.0, 1.0]),
    "constraints_free": (2, 0, [0, 1], [1.0, 1.0]),
    "constraints_equal": (2, 0, [0, 1], [1.0, 1.0]),
    "constraints_range": (2, 0, [0, 1], [1.0, 1.0]),
    "no_trans": (6, 0, [0, 1, 2, 3, 4, 5], [1.0] * 6),
    "with_trans": (4, 0, [0, 1, 2, 3, 2, 3], [1.0, 1.0, 1.0, 1.0, -1.0, -1.0]),
    "trans_multi": (2, 0, [0, 1, 0, 1, 0, 1], [1.0, 1.0, 1.0, 1.0, -1.0, -1.0]),
    "trans_multi_step": (2, 4, None, None),
    "with_deep_trans": (2, 2, None, None),
    "nested_free": (2, 7, None, None),
    "chains_exact_trans": (2, 4, None, None),
}


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _mode_label(case: str, mode: int) -> str:
    return f"[{case} fit_mode={mode}]"


def _write_chains_exact_config(directory: Path) -> Path:
    """生成 `chains_exact + trans` 配置（复用 trans_multi_step 的全部完整链串）。"""
    base_path = CONFIGS_DIR / "trans_multi_step.yml"
    base = ctpwa.decayinfo(str(base_path))
    assert base.isValid(), f"trans_multi_step.yml 应有效: {base.errors()}"
    chains = base.exactchains()
    assert chains, "trans_multi_step 应能列出完整链串"
    (directory / "chains.inp").write_text("\n".join(chains) + "\n", encoding="utf-8")
    text = absolutize_data_paths(read_config("trans_multi_step"))
    text = replace_exact(
        text, "Constraints:\n", 'Constraints:\n  chains_exact: "chains.inp"\n',
        label="trans_multi_step Constraints section",
    )
    return write_config(directory / "chains_exact.yml", text)


@pytest.fixture(scope="module")
def config_cases(tmp_path_factory):
    """配置键 -> 配置文件（chains_exact_trans 动态生成）。"""
    cases = {key: str(CONFIGS_DIR / f"{key}.yml") for key in PARAM_PLAN_CONFIGS}
    exact_dir = tmp_path_factory.mktemp("plan_chains_exact")
    cases["chains_exact_trans"] = str(_write_chains_exact_config(exact_dir))
    return cases


def _assert_theta_slots(case: str, mode: int, plan) -> None:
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



def _assert_profile(case: str, info, plan) -> None:
    """Profile：静态计数、与 ParameterPlan/FREEPARAMS 无关、与 DecayInfo 计数一致。"""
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


# ---------------------------------------------------------------------------
# 1) ParameterizationSpec / ParameterPlan 选择与不可变契约
# ---------------------------------------------------------------------------

def test_parameterization_spec_enum_and_defaults():
    """ctpwa._internal.ParameterizationSpec 存在；parameterPlan 默认/None/int/enum 语义一致。"""
    Spec = getattr(ctpwa._internal, "ParameterizationSpec", None)
    assert Spec is not None, "ctpwa._internal.ParameterizationSpec 未暴露（M1 合同）"
    assert hasattr(Spec, "FREEPARAMS") and hasattr(Spec, "VSPACE")
    assert Spec.FREEPARAMS != Spec.VSPACE

    info = ctpwa.decayinfo(str(CONFIGS_DIR / "simple.yml"))
    assert info.isValid(), info.errors()

    p_default = info.parameterPlan()
    p_none = info.parameterPlan(None)
    p_int0 = info.parameterPlan(0)
    p_enum0 = info.parameterPlan(Spec.FREEPARAMS)
    p_int1 = info.parameterPlan(1)
    p_enum1 = info.parameterPlan(Spec.VSPACE)

    for p in (p_default, p_none, p_int0, p_enum0):
        assert p.spec == Spec.FREEPARAMS
        assert p.specName == "FREEPARAMS"
        assert p.paramNames() == p_int0.paramNames()
    for p in (p_int1, p_enum1):
        assert p.spec == Spec.VSPACE
        assert p.specName == "VSPACE"
        assert p.paramNames() == p_int1.paramNames()

    # 非法 int → ValueError；非法类型 → TypeError（lead 合同）。
    for bad in (-1, 2, 99):
        with pytest.raises(ValueError):
            info.parameterPlan(bad)
    for bad in ("VSPACE", 1.0, [0]):
        with pytest.raises(TypeError):
            info.parameterPlan(bad)


def test_parameter_plan_is_immutable_and_consistent():
    """ParameterPlan 返回只读派生计划；字段自洽且返回副本不可反向修改计划。"""
    Spec = ctpwa._internal.ParameterizationSpec
    info = ctpwa.decayinfo(str(CONFIGS_DIR / "with_trans.yml"))
    assert info.isValid(), info.errors()

    for mode, enum_val in ((0, Spec.FREEPARAMS), (1, Spec.VSPACE)):
        plan = info.parameterPlan(mode)
        assert plan.spec == enum_val
        nvec = plan.nVector()
        ntheta = plan.nTheta()
        assert plan.nParams() == 2 * nvec + ntheta
        assert nvec == len(plan.couplingParamNames())
        assert ntheta == len(plan.thetaParamNames())
        assert plan.paramNames() == plan.couplingParamNames() + plan.thetaParamNames()
        assert plan.coupling.nFree == nvec
        assert plan.coupling.nStepFree + plan.coupling.nChainFree == plan.coupling.nFree
        assert list(plan.coupling.paramNames) == plan.couplingParamNames()
        assert list(plan.theta.names()) == plan.thetaParamNames()
        assert plan.theta.nFree() == ntheta
        assert len(plan.theta.slots) == ntheta

        # pybind 只读字段：赋值应抛 AttributeError。
        with pytest.raises(AttributeError):
            plan.spec = Spec.FREEPARAMS
        with pytest.raises(AttributeError):
            plan.coupling.nFree = 0
        with pytest.raises(AttributeError):
            plan.profile.nChains = 0
        if ntheta:
            with pytest.raises(AttributeError):
                plan.theta.slots[0].name = "hacked"

        # 返回的容器是副本：修改调用方拿到的东西不能污染后续读取。
        names = plan.paramNames()
        names.append("__mutated__")
        assert "__mutated__" not in plan.paramNames()
        slots = list(plan.theta.slots)
        slots.clear()
        assert len(plan.theta.slots) == ntheta
        cnames = list(plan.coupling.paramNames)
        cnames.clear()
        assert len(plan.coupling.paramNames) == nvec

    # 默认模式不受之前调用 VSPACE 影响。
    assert info.parameterPlan().spec == Spec.FREEPARAMS
    assert info.paramNames() == info.parameterPlan(0).couplingParamNames()


@pytest.mark.parametrize("case", PARAM_PLAN_CONFIGS)
def test_decay_info_paramNames_default_compat(case):
    """默认兼容：paramNames() 仅耦合名；resonanceParamNames() 为修正后的 free theta 名。"""
    Spec = ctpwa._internal.ParameterizationSpec
    info = ctpwa.decayinfo(str(CONFIGS_DIR / f"{case}.yml"))
    assert info.isValid(), f"{case}: {info.errors()}"
    fp = info.parameterPlan()
    vp = info.parameterPlan(1)
    expected_theta = [row[0] for row in EXPECTED_THETA[case]]

    assert fp.spec == Spec.FREEPARAMS
    assert info.paramNames() == fp.couplingParamNames() == fp.paramNames()[:fp.nVector()], (
        f"{case}: DecayInfo.paramNames() 应只含 FREEPARAMS 耦合名"
    )
    assert info.nFreeParams() == fp.nVector() == len(info.paramNames()), (
        f"{case}: nFreeParams 应为 FREEPARAMS 耦合自由参数数"
    )
    assert info.resonanceParamNames() == fp.thetaParamNames() == expected_theta, (
        f"{case}: resonanceParamNames() 应按实际 free theta 修正\n"
        f"  got ={info.resonanceParamNames()}\n  want={expected_theta}"
    )
    # VSPACE 不改变 theta 绑定。
    assert vp.thetaParamNames() == fp.thetaParamNames() == expected_theta
    assert vp.paramNames()[vp.nVector():] == fp.paramNames()[fp.nVector():]
    assert vp.nTheta() == fp.nTheta()


@pytest.mark.parametrize("case", PARAM_PLAN_CONFIGS)
def test_theta_bindings_expected_structure(case):
    """ThetaBindings 的槽顺序/block/res/param/init/bounds 与 config 语义严格一致。"""
    info = ctpwa.decayinfo(str(CONFIGS_DIR / f"{case}.yml"))
    assert info.isValid(), f"{case}: {info.errors()}"
    for mode in (0, 1):
        plan = info.parameterPlan(mode)
        _assert_theta_slots(case, mode, plan)


@pytest.mark.parametrize("case", PARAM_PLAN_CONFIGS)
def test_profile_expected_counts(case):
    """Profile 静态计数（chain×JP / wave 级）与 config 结构 golden 一致。"""
    info = ctpwa.decayinfo(str(CONFIGS_DIR / f"{case}.yml"))
    assert info.isValid(), f"{case}: {info.errors()}"
    for mode in (0, 1):
        plan = info.parameterPlan(mode)
        _assert_profile(case, info, plan)


@pytest.mark.parametrize("case", list(EXPECTED_FREEPARAMS_COUPLING))
def test_coupling_map_expected_freeparams_mapping(case, config_cases):
    """无 step 参数的配置：CouplingMap 的 chain/ratio/step 元数据独立 golden。"""
    info = ctpwa.decayinfo(config_cases[case])
    assert info.isValid(), f"{case}: {info.errors()}"
    plan = info.parameterPlan(0)
    c = plan.coupling
    exp_chain_free, exp_step_free, exp_amp_chain, exp_ratio = \
        EXPECTED_FREEPARAMS_COUPLING[case]
    assert c.nChainFree == exp_chain_free, (
        f"[{case}] nChainFree={c.nChainFree} != {exp_chain_free}"
    )
    assert c.nStepFree == exp_step_free, (
        f"[{case}] nStepFree={c.nStepFree} != {exp_step_free}"
    )
    assert c.nFree == exp_chain_free + exp_step_free
    if exp_amp_chain is not None:
        assert list(c.ampChain) == exp_amp_chain, (
            f"[{case}] ampChain={list(c.ampChain)} != {exp_amp_chain}"
        )
    if exp_ratio is not None:
        assert list(c.ampChainRatio) == pytest.approx(exp_ratio, rel=1e-12, abs=1e-12), (
            f"[{case}] ampChainRatio={list(c.ampChainRatio)} != {exp_ratio}"
        )


def test_explicit_free_range_bounds_from_example_config():
    """config 的 `free_range` 边界必须原样进入 ThetaSlot（显式范围优先于默认 ±50%）。"""
    example = EXAMPLE_DIR / "config.yml"
    if not example.exists():
        pytest.skip("example/config.yml 不在当前 checkout")
    info = ctpwa.decayinfo(str(example))
    assert info.isValid(), f"example/config.yml 应有效: {info.errors()}"
    plan = info.parameterPlan(0)
    slots = {s.name: s for s in plan.theta.slots}
    # example/config.yml: rho1700 显式 free: [0, 1] + free_range: [[1.6, 1.8], [0.1, 0.5]]
    assert "rho1700_mass" in slots and "rho1700_width" in slots, sorted(slots)
    assert slots["rho1700_mass"].initValue == pytest.approx(1.72)
    assert slots["rho1700_mass"].lower == pytest.approx(1.6)
    assert slots["rho1700_mass"].upper == pytest.approx(1.8)
    assert slots["rho1700_width"].initValue == pytest.approx(0.25)
    assert slots["rho1700_width"].lower == pytest.approx(0.1)
    assert slots["rho1700_width"].upper == pytest.approx(0.5)
    # 未声明 free_range 的参数仍使用默认 ±50% 边界。
    if "f0_980_mass" in slots:
        s = slots["f0_980_mass"]
        assert s.lower == pytest.approx(s.initValue * 0.5)
        assert s.upper == pytest.approx(s.initValue * 1.5)


def test_example_config_r_keta_chain_and_k1_1410():
    """example/config.yml 的 R_Keta 链/振幅必须存在，物理参数保持兼容。

    物理确认（task-18）：example 的 `J/psi -> K + R_Keta`、`R_Keta -> K + eta`
    中 R_Keta 取 J^P=1^-。两赝标量末态 K(0^-)+eta(0^-) 要求 P=(-1)^L、J=L，
    故 J=1 → L=1 → P=-1（1^+ K1(1400) 不能衰变到 K eta）；J/psi(1^-) →
    K(0^-)+R(1^-) 需 L=1,S=1，两顶点均允许。参数 [1.414, 0.232] 与 1^- 的
    K*(1410)-like 态一致；`K1_1410`/tex `K_{1}(1410)` 是历史命名，保持
    name/config/输出名不变（与 tests/configs/with_trans.yml、no_trans.yml 的
    K1_1410 同 J/P、同 free 语义）。

    旧版该 BW 定义被注释导致 R_Keta 链被静默丢弃；M1 严格校验后有意恢复，
    因此这里把 R_Keta 链/振幅/theta 槽作为兼容性回归钉住。
    """
    example = EXAMPLE_DIR / "config.yml"
    if not example.exists():
        pytest.skip("example/config.yml 不在当前 checkout")
    info = ctpwa.decayinfo(str(example))
    assert info.isValid(), f"example/config.yml 应有效: {info.errors()}"

    # 链：R_Keta_0 / R_Keta_1 均存在，中间态为 1^- 的 K1_1410。
    chains = {c.name: c for c in info.chains()}
    for name in ("decay1_R_Keta_0", "decay1_R_Keta_1"):
        assert name in chains, f"缺少 R_Keta 链 {name}: {sorted(chains)}"
        view = chains[name]
        assert any("R_Keta: [1,-1]: K1_1410" in s for s in view.intermediates), (
            f"{name}: 中间态应为 R_Keta [1,-1]: K1_1410，实际 {view.intermediates}"
        )
        assert view.counts()[1] == 1, f"{name}: 应恰有 1 个共振态 K1_1410"

    # 完整链串：两条 K+R_Keta 链都在（旧版缺 K1_1410 定义时这些会静默消失）。
    exact = list(info.exactchains())
    assert "[Jpsi->Kp+K1_1410, K1_1410->Km+eta]" in exact, exact
    assert "[Jpsi->Km+K1_1410, K1_1410->Kp+eta]" in exact, exact
    assert len(list(info.exactchains(containing="K1_1410"))) == 2

    # 振幅：两条 R_Keta 链的 (L,S)=(1,1)/(1,0) 分波都存在。
    amp_names = list(info.amplitudeNames())
    assert "Jpsi→Kp+K1_1410_LS(1,1)_K1_1410→Km+eta_LS(1,0)" in amp_names, amp_names
    assert "Jpsi→Km+K1_1410_LS(1,1)_K1_1410→Kp+eta_LS(1,0)" in amp_names, amp_names
    # 两个 VSPACE/FREEPARAMS 都不改物理模型（链/振幅/theta 槽）。
    for mode in (0, 1):
        plan = info.parameterPlan(mode)
        names = plan.thetaParamNames()
        assert "K1_1410_mass" in names and "K1_1410_width" in names, names
        slots = {s.name: s for s in plan.theta.slots}
        assert slots["K1_1410_mass"].initValue == pytest.approx(1.414)
        assert slots["K1_1410_width"].initValue == pytest.approx(0.232)
        # 默认 ±50% 拟合范围（未声明 free_range）。
        assert slots["K1_1410_mass"].lower == pytest.approx(0.707)
        assert slots["K1_1410_mass"].upper == pytest.approx(2.121)
        assert slots["K1_1410_width"].lower == pytest.approx(0.116)
        assert slots["K1_1410_width"].upper == pytest.approx(0.348)
        # K1_1410 自由参数只在 R_Keta 块上；同名 trans 伙伴共享同一 owner 槽。
        assert names.count("K1_1410_mass") == 1, names
        assert names.count("K1_1410_width") == 1, names
        k_blocks = {
            s.blockIndex for s in plan.theta.slots if s.name.startswith("K1_1410_")
        }
        assert len(k_blocks) == 1, f"mode={mode}: K1_1410 槽应属于单个 block: {k_blocks}"
        assert all(0 <= bi < plan.profile.nBlocks for bi in k_blocks), (
            f"mode={mode}: K1_1410 槽 blockIndex 越界: {k_blocks}, nBlocks={plan.profile.nBlocks}"
        )
        # example: R_KK 3 块 + R_Keta 2 块（K1_1410 ×2）+ rho_770 1 块 = 6。
        assert plan.profile.nWaves == info.profile().nWaves == 6


def test_fit_level_gauss_constr_not_in_parameter_plan():
    """gauss_constr 等统计罚项属于拟合层，不进入 DecayInfo/ParameterPlan（INV-08）。"""
    base = ctpwa.decayinfo(str(CONFIGS_DIR / "constraints.yml"))
    gauss = ctpwa.decayinfo(str(CONFIGS_DIR / "constraints_gauss.yml"))
    assert base.isValid() and gauss.isValid()
    bp = base.parameterPlan(0)
    gp = gauss.parameterPlan(0)
    assert gp.paramNames() == bp.paramNames()
    assert gp.thetaParamNames() == bp.thetaParamNames()
    assert [(s.name, s.blockIndex, s.resonanceIndex, s.paramIndex,
             s.initValue, s.lower, s.upper) for s in gp.theta.slots] == [
        (s.name, s.blockIndex, s.resonanceIndex, s.paramIndex,
         s.initValue, s.lower, s.upper) for s in bp.theta.slots
    ]
    assert gp.nTheta() == bp.nTheta() == 4
    assert not gp.theta.varEqualGhosts
    assert gp.profile.nTheta == bp.profile.nTheta == 4


# ---------------------------------------------------------------------------
# 3) Custom 未声明/部分声明 free：统一 free 语义（不再全自由特例）
# ---------------------------------------------------------------------------

_FREE_LINE_RE = re.compile(r"^[ \t]*free:[^\n]*\n", flags=re.M)


def _custom_config(tmp_path: Path, free_line: str) -> Path:
    text = absolutize_data_paths(read_config("custom"))
    new_text, n = _FREE_LINE_RE.subn(free_line, text, count=1)
    assert n == 1, "custom.yml 中未找到 free 声明行"
    return write_config(tmp_path / "custom_free.yml", new_text)


@pytest.mark.parametrize(
    "free_line, expected",
    [
        ("", []),  # 未声明 free → 与内置模型一致：全部固定
        ("    free: []\n", []),
        ("    free: [0, 2]\n", [
            ("custom_res_m0", 0, 0, 0, 1.66, 0.83, 2.49),
            ("custom_res_g0", 0, 0, 2, 1.0, 0.5, 1.5),
        ]),
        ("    free: [1]\n", [
            ("custom_res_w0", 0, 0, 1, 0.125, 0.0625, 0.1875),
        ]),
    ],
)
def test_custom_free_semantics_unified(tmp_path, free_line, expected):
    """Custom 的 free 语义与内置模型统一；plan 与真实 analysis slots 一致。"""
    cfg = _custom_config(tmp_path, free_line)
    info = ctpwa.decayinfo(str(cfg))
    assert info.isValid(), f"Custom 配置应有效: {info.errors()}"

    exp_names = [row[0] for row in expected]
    assert info.nFreeParams() == 1
    assert info.paramNames() == info.parameterPlan(0).couplingParamNames()
    assert info.resonanceParamNames() == exp_names, (
        f"Custom free={free_line!r}: resonanceParamNames={info.resonanceParamNames()} != {exp_names}"
    )

    analyses = []
    try:
        for mode in (0, 1):
            plan = info.parameterPlan(mode)
            ana = ctpwa.analysis(str(cfg), mode)
            analyses.append(ana)
            assert plan.nTheta() == len(expected) == ana.getNFreeTheta(), (
                f"Custom free={free_line!r} mode={mode}: nTheta 不一致"
            )
            assert plan.paramNames() == list(ana.getParamNames())
            assert plan.thetaParamNames() == exp_names

            slots = list(plan.theta.slots)
            for s, (name, block, res, param, init, lo, hi) in zip(slots, expected):
                assert (s.name, s.blockIndex, s.resonanceIndex, s.paramIndex) == (
                    name, block, res, param
                )
                assert s.initValue == pytest.approx(init, rel=1e-12, abs=1e-12)
                assert s.lower == pytest.approx(lo, rel=1e-12, abs=1e-12)
                assert s.upper == pytest.approx(hi, rel=1e-12, abs=1e-12)

            free = ana.getFreeResParams().detach().cpu().double()
            assert tuple(free.shape) == (3, len(expected))
            for i, (_, _, _, _, init, lo, hi) in enumerate(expected):
                assert free[0, i].item() == pytest.approx(init, rel=1e-12, abs=1e-12)
                assert free[1, i].item() == pytest.approx(lo, rel=1e-12, abs=1e-12)
                assert free[2, i].item() == pytest.approx(hi, rel=1e-12, abs=1e-12)

            # AmpCalc 实际 slots 也一致（自由 block 仍只有 1 个，但 slot 数随 free 变化）。
            fb = ana.getFreeBlockInfo()
            fb_slots = [name for d in fb for name in d["slot_names"]]
            assert fb_slots == exp_names, (
                f"Custom free={free_line!r} mode={mode}: AmpCalc slots={fb_slots} != {exp_names}"
            )
    finally:
        for ana in analyses:
            ana.release()


# ---------------------------------------------------------------------------
# 4) 非法 fit_mode fail-fast（analysis 构造边界）
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("bad_mode", [-1, 2, 7])
def test_analysis_invalid_fit_mode_raises(bad_mode):
    """非法 fit_mode 必须显式失败（RuntimeError），不得静默落到某参数化。"""
    cfg = str(CONFIGS_DIR / "simple.yml")
    with pytest.raises(RuntimeError, match="fit_mode|invalid"):
        ctpwa.analysis(cfg, bad_mode)
