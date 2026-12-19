"""M2 / Phase 2A — AmpProgram 构建与最小 BatchExecutionPlan 的 host-only 冒烟测试。

覆盖（不构造 analysis、不读数据、不需要 GPU）：
- `RuntimeBuilder` 从 `DecayInfo + ParameterPlan` 构建不可变 `AmpProgram` 后，
  `programSummary` / `finalStateOrder` / `profile` / `paramNames` 与模型/参数计划一致：
  nVector/nTheta/nAmplitudes/nPolarizations/nPolarizationsTotal/nBlocks、最终态顺序、
  Profile 全部字段（含 slcombsPerJp/nsigmaPerJp）；
- FREEPARAMS / VSPACE 与全部 plan 传入形式（None / 0 / 1 / ParameterizationSpec /
  ParameterPlan）等价；VSPACE 不改变物理结构，仅耦合参数名不同；
- 声明了不存在数据文件的 config 仍能构建程序（无数据依赖）；
- 负例：无效 DecayInfo、缺少 Data.order（AmpProgram 必要元数据）、外来 plan
  （模型/计划不一致）显式失败；最终态顺序正确来自 Data.order。
- INV-01 回归：AmpProgram.cu 不再调用 ModelHost/笛卡尔积重建模型，只消费
  ChainInfo 的已展开结果（nodes/SL 组合/共振组合/全同组/nSigma）；并在
  build 期一次性预计算 SL 组合/置换拓扑透传给运行期 AmpCasDecay。

运行（需已构建 ctpwa 扩展；CPU 构建即可）：

    cd tests && PYTHONPATH=.. CTPWA_QUIET=1 python3 -m pytest test_runtime_program.py -v
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest
import yaml

import ctpwa

TESTS_DIR = Path(__file__).resolve().parent
CONFIGS_DIR = TESTS_DIR / "configs"

if not hasattr(ctpwa._internal, "RuntimeBuilder"):
    pytest.skip(
        "M2/2A RuntimeBuilder 内部绑定尚未构建（需 lead 重建 ctpwa 扩展）",
        allow_module_level=True,
    )

# 覆盖 var_equal / fix_var / free_var / var_range / trans / identical / dupjp /
# nested_free / deep_4pi0(零 SL 波块) / 多体 / 各种模型线形。
PROGRAM_CASES = [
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
    "deep_4pi0",
    "dupjp",
    "nested_free",
    "ident2",
    "ident3",
    "ident4",
    "ls_filter",
    "eff2",
    "ppbar_2pi0",
    "flatte",
    "gs",
    "interp",
    "static_nodes",
]

_SUMMARY_KEYS = {
    "nVector",
    "nTheta",
    "nAmplitudes",
    "nPolarizations",
    "nPolarizationsTotal",
    "nChains",
    "nBlocks",
    "finalStateOrder",
    "paramNames",
}

_PROFILE_FIELDS = (
    "nChains",
    "nWaves",
    "nBlocks",
    "nAmplitudes",
    "nSlGroups",
    "nPartialWaves",
    "nSlTotal",
    "nSigmaTotal",
    "nTheta",
    "slcombsPerJp",
    "nsigmaPerJp",
)


def _mapping(node):
    """yaml.compose 的 MappingNode → {key: value_node}（保留原始节点，兼容序列 key）。"""
    if not isinstance(node, yaml.MappingNode):
        return {}
    return {k.value: v for k, v in node.value}


def _config_meta(path: Path):
    """从 config 文本提取 (final-state order, expected n_polar, expected n_polar_total)。

    用 yaml.compose 而非 safe_load：DecayChains 中使用序列作 mapping key
    （如 `- [J: 1, P: -1]: [phi1680]`），safe_load 会报 unhashable key。
    """
    root = yaml.compose(path.read_text(encoding="utf-8"))
    top = _mapping(root)
    particles_node = top["Particles"]
    particles = _mapping(particles_node)

    def two_j_plus_one(j_text: str) -> int:
        s = str(j_text).strip()
        if "/" in s:
            num, den = s.split("/", 1)
            return int(round(2.0 * float(num) / float(den))) + 1
        return int(round(2.0 * float(s))) + 1

    total = 1
    masked = 1
    for name, props_node in particles.items():
        props = _mapping(props_node)
        dim = two_j_plus_one(props["J"].value)
        total *= dim
        if "polarization" in props and isinstance(props["polarization"], yaml.SequenceNode):
            masked *= len(props["polarization"].value)
        else:
            masked *= dim

    order_node = _mapping(top["Data"])["order"]
    order = [n.value for n in order_node.value]
    return order, masked, total


def _profile_dict(profile):
    out = {}
    for field in _PROFILE_FIELDS:
        value = getattr(profile, field)
        out[field] = list(value) if field.endswith("PerJp") else int(value)
    return out


def _check_builder(builder, info, plan, order, n_polar, n_polar_total, ctx):
    summary = builder.programSummary
    assert _SUMMARY_KEYS <= set(summary.keys()), f"{ctx}: programSummary 缺字段: {summary.keys()}"
    assert summary["nVector"] == plan.nVector(), ctx
    assert summary["nTheta"] == plan.nTheta(), ctx
    assert summary["nAmplitudes"] == plan.profile.nAmplitudes, ctx
    assert summary["nAmplitudes"] == info.nAmplitudes(), ctx
    assert summary["nPolarizations"] == n_polar, f"{ctx}: n_polar"
    assert summary["nPolarizationsTotal"] == n_polar_total, f"{ctx}: n_polar_total"
    assert summary["nBlocks"] == plan.profile.nBlocks, ctx
    assert summary["nChains"] >= plan.profile.nChains and summary["nChains"] >= 1, ctx
    assert list(summary["finalStateOrder"]) == order, f"{ctx}: finalStateOrder"
    assert list(builder.finalStateOrder) == order, f"{ctx}: builder.finalStateOrder"
    assert summary["paramNames"] == plan.paramNames(), f"{ctx}: paramNames"
    assert len(summary["paramNames"]) == plan.nVector() + plan.nTheta(), ctx

    # RuntimeBuilder 直通 getters
    assert builder.nVector == plan.nVector(), ctx
    assert builder.nTheta == plan.nTheta(), ctx
    assert builder.nAmplitudes == plan.profile.nAmplitudes, ctx
    assert builder.nPolarizations == n_polar, ctx

    # Profile 全字段与 ParameterPlan / DecayInfo 一致
    assert _profile_dict(builder.profile) == _profile_dict(plan.profile), f"{ctx}: profile"
    assert _profile_dict(plan.profile) == _profile_dict(info.profile()), f"{ctx}: plan vs info profile"
    assert plan.profile.nTheta == plan.nTheta(), ctx


@pytest.mark.parametrize("case", PROGRAM_CASES)
def test_program_summary_matches_model_and_plan(case):
    path = CONFIGS_DIR / f"{case}.yml"
    info = ctpwa.decayinfo(str(path))
    assert info.isValid(), f"{case}: DecayInfo 无效: {info.errors()}"
    order, n_polar, n_polar_total = _config_meta(path)

    plan_fp = info.parameterPlan(0)
    plan_vs = info.parameterPlan(1)
    # VSPACE 只改耦合映射，不改变物理模型/theta/profile 计数。
    assert plan_fp.nTheta() == plan_vs.nTheta(), case
    assert plan_fp.profile.nBlocks == plan_vs.profile.nBlocks, case
    assert plan_fp.profile.nAmplitudes == plan_vs.profile.nAmplitudes, case

    b_fp = ctpwa._internal.RuntimeBuilder(info, plan_fp)
    _check_builder(b_fp, info, plan_fp, order, n_polar, n_polar_total, f"{case}/FREEPARAMS")
    b_vs = ctpwa._internal.RuntimeBuilder(info, plan_vs)
    _check_builder(b_vs, info, plan_vs, order, n_polar, n_polar_total, f"{case}/VSPACE")

    # VSPACE 物理结构不变；仅耦合映射/参数名/参数个数可按计划不同（nVector 可不同）。
    s_fp, s_vs = b_fp.programSummary, b_vs.programSummary
    for key in ("nTheta", "nAmplitudes", "nPolarizations",
                "nPolarizationsTotal", "nChains", "nBlocks", "finalStateOrder"):
        assert s_fp[key] == s_vs[key], f"{case}: FREEPARAMS/VSPACE {key} 应相同"
    assert _profile_dict(b_fp.profile) == _profile_dict(b_vs.profile), case

    # 同一 DecayInfo 两次构造 builder：内容一致、对象独立（非单例）。
    b_fp2 = ctpwa._internal.RuntimeBuilder(info)
    assert b_fp2 is not b_fp, "RuntimeBuilder 每次构造应为独立对象"
    assert b_fp2.programSummary == s_fp, f"{case}: 两次 builder 摘要应一致"


@pytest.mark.parametrize("case", ["simple", "constraints_equal", "with_trans", "custom"])
def test_plan_argument_forms_are_equivalent(case):
    info = ctpwa.decayinfo(str(CONFIGS_DIR / f"{case}.yml"))
    path = CONFIGS_DIR / f"{case}.yml"
    order, n_polar, n_polar_total = _config_meta(path)
    plan_fp = info.parameterPlan(0)
    plan_vs = info.parameterPlan(1)

    forms_fp = [
        ("None", ctpwa._internal.RuntimeBuilder(info)),
        ("int0", ctpwa._internal.RuntimeBuilder(info, 0)),
        ("spec", ctpwa._internal.RuntimeBuilder(info, ctpwa._internal.ParameterizationSpec.FREEPARAMS)),
        ("plan", ctpwa._internal.RuntimeBuilder(info, plan_fp)),
    ]
    ref = forms_fp[0][1].programSummary
    for name, builder in forms_fp:
        _check_builder(builder, info, plan_fp, order, n_polar, n_polar_total,
                       f"{case}/{name}")
        assert builder.programSummary == ref, f"{case}: plan form {name} 与 None 不一致"

    forms_vs = [
        ("int1", ctpwa._internal.RuntimeBuilder(info, 1)),
        ("spec", ctpwa._internal.RuntimeBuilder(info, ctpwa._internal.ParameterizationSpec.VSPACE)),
        ("plan", ctpwa._internal.RuntimeBuilder(info, plan_vs)),
    ]
    ref_vs = forms_vs[0][1].programSummary
    for name, builder in forms_vs:
        _check_builder(builder, info, plan_vs, order, n_polar, n_polar_total,
                       f"{case}/VSPACE/{name}")
        assert builder.programSummary == ref_vs, f"{case}: VSPACE plan form {name} 不一致"


def test_program_builds_without_data_files(tmp_path):
    """声明的 data/phsp/bkg 全不存在：AmpProgram 构建不读数据，仍可成功。"""
    base = (CONFIGS_DIR / "simple.yml").read_text(encoding="utf-8")
    missing = {k: tmp_path / f"missing_{k}.dat" for k in ("data", "phsp", "bkg")}
    text = (
        base.replace("./data/test_data.dat", str(missing["data"]))
        .replace("./data/test_phsp.dat", str(missing["phsp"]))
        .replace("./data/test_sideband.dat", str(missing["bkg"]))
    )
    cfg = tmp_path / "simple_no_data.yml"
    cfg.write_text(text, encoding="utf-8")
    for p in missing.values():
        assert not p.exists()

    info = ctpwa.decayinfo(str(cfg))
    assert info.isValid() and info.errors() == []
    plan = info.parameterPlan(0)
    order, n_polar, n_polar_total = _config_meta(cfg)
    builder = ctpwa._internal.RuntimeBuilder(info, plan)
    _check_builder(builder, info, plan, order, n_polar, n_polar_total, "no-data")
    # 程序自包含：builder.build 之后的 summary 不依赖 info 生命周期（Python 侧销毁引用后仍可读）。
    summary = builder.programSummary
    del info
    assert summary == builder.programSummary


def test_invalid_model_and_foreign_plan_are_rejected(tmp_path):
    # 1) 无效 config（文件不存在）→ DecayInfo 无效；RuntimeBuilder 显式失败。
    bad_info = ctpwa.decayinfo(str(tmp_path / "does_not_exist_config.yml"))
    assert not bad_info.isValid()
    with pytest.raises(RuntimeError):
        ctpwa._internal.RuntimeBuilder(bad_info)

    # 2) 外来 plan（来自不同模型）→ 显式 RuntimeError（不生成半可用程序）。
    simple = ctpwa.decayinfo(str(CONFIGS_DIR / "simple.yml"))
    other = ctpwa.decayinfo(str(CONFIGS_DIR / "constraints_fix.yml"))
    assert simple.isValid() and other.isValid()
    foreign_plan = simple.parameterPlan(0)
    with pytest.raises(RuntimeError):
        ctpwa._internal.RuntimeBuilder(other, foreign_plan)


def test_missing_data_order_is_rejected_as_missing_metadata(tmp_path):
    """模型完整但缺少 Data.order：AmpProgram 需要最终态列序，显式 RuntimeError。"""
    text = """\
Particles:
  Jpsi: {J: 1, P: -1, mass: 3.0969}
  eta: {J: 0, P: -1, mass: 0.5478}
  Kp: {J: 0, P: -1, mass: 0.4937}
  Km: {J: 0, P: -1, mass: 0.4937}
DecayChains:
  chain1:
    decay:
      - Jpsi: [eta, R_KK]
      - R_KK: [Kp, Km]
    R_KK:
      - [J: 1, P: -1]: [phi1680]
Resonances:
  phi1680:
    J: 1
    P: -1
    model: BWR
    parameters: [1.66, 0.125]
    free: [0, 1]
"""
    cfg = tmp_path / "model_without_data_order.yml"
    cfg.write_text(text, encoding="utf-8")
    info = ctpwa.decayinfo(str(cfg))
    assert info.isValid(), f"无 Data 段的模型仍应是有效 DecayInfo: {info.errors()}"
    with pytest.raises(RuntimeError, match="Data.order"):
        ctpwa._internal.RuntimeBuilder(info)


def test_ampprogram_consumes_chaininfo_without_reexpansion():
    """INV-01：AmpProgram 只消费 Info 构造期已展开的 ChainInfo 结果，不重建模型。"""
    src = (TESTS_DIR.parent / "src" / "runtime" / "AmpProgram.cu").read_text(
        encoding="utf-8"
    )
    code = re.sub(r"/\*.*?\*/", "", src, flags=re.S)
    code = re.sub(r"//[^\n]*", "", code)
    for forbidden in (
        "buildChainNodes",
        "buildResonanceCombinations",
        "countSLCombinations",
        "collectIdenticalGroups",
        "computeChainNSigma",
        "slCombinations(",
        "intermediate_resonance_map",
        "#include <ModelHost.h>",
    ):
        assert forbidden not in code, (
            f"AmpProgram.cu 出现模型重展开符号 {forbidden!r}（违反 INV-01）"
        )
    for consumed in (
        "nodes_per_jp",
        "sl_combinations_per_jp",
        "resonance_combos_per_jp",
        "identical_groups",
        "nsigma_per_jp",
        "resolvedResonanceCombos",
        # build 期一次性预计算（SL 组合 + 置换拓扑），运行期不重算
        "sl_combinations",
        "precomputeChainPermTopology",
        "buildPermTopology",
        "perm_index_space",
        "perm_maps",
        "perm_signs",
    ):
        assert consumed in code, f"AmpProgram.cu 未消费 ChainInfo.{consumed}"
