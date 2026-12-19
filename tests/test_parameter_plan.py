"""M1 / G1 参数计划验收测试（独立于实现，按合同对照真实 analysis/AmpCalc slots）。

合同来源：ARCHITECTURE_REFACTOR_PLAN.md §1.3 / §3.3.8 / §4 (INV-01/02/08) /
§5 Phase 1 (G1) / §7.3，以及 doc/architecture-m1-notes.md §1.2/§1.3。

覆盖：
- `ctpwa._internal.ParameterizationSpec`（FREEPARAMS/VSPACE）与
  `DecayInfo.parameterPlan(spec)`（None / int / enum）的选择与不可变契约；
- 默认兼容：`DecayInfo.paramNames()` 只返回 FREEPARAMS 耦合名；
  `resonanceParamNames()` 返回修正后的 free theta 名；
- 参数计划与真实 `analysis` / `AmpCalc` slots 全量一致（FREEPARAMS 与 VSPACE）：
  `paramNames`、`nVector`、`nTheta`、`nParams`、theta slots
  (name/init/lower/upper/block/res/param)、`getFreeBlockInfo()` slots、`profile`；
- `CouplingMap` 重建映射与 `ana.getExtendedVector` 对基向量与全非零确定向量一致
  （两模式都测）；
- VSPACE 不重展开物理模型：物理模型视图、theta 绑定与 profile 不变，仅 coupling
  mapping/param names 不同；VSPACE 名对齐旧 `getParamNames(mode=1)` 的 owner 语义；
- `fix_var` / `free_var` / `var_equal` / `var_range` / `trans` /
  `chains_exact + trans` / `dupjp` / `nested_free`；
- Custom 未声明/部分声明 `free` 的统一 free 语义（不再全自由特例）；
- `example/config.yml` 有效、R_Keta → K+η 链/振幅与 K1_1410（1^- K*(1410)-like，
  历史命名）参数存在；
- `analysis(config)` 与 `analysis(config, 0)` 等价；非法 `fit_mode` 报错。

运行（CPU 后端，需已构建 `ctpwa/_cpu.so`）：

    PYTHONPATH=.. CTPWA_QUIET=1 python3 -m pytest tests/test_parameter_plan.py -v
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pytest
import torch

import ctpwa

TESTS_DIR = Path(__file__).resolve().parent
CONFIGS_DIR = TESTS_DIR / "configs"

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
    text = base_path.read_text(encoding="utf-8")
    assert "Constraints:\n" in text, "trans_multi_step.yml 缺少 Constraints 段"
    cfg = directory / "chains_exact.yml"
    cfg.write_text(
        text.replace("Constraints:\n", 'Constraints:\n  chains_exact: "chains.inp"\n', 1),
        encoding="utf-8",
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
        _assert_theta_slots(case, mode, info, plan, ana=None)


@pytest.mark.parametrize("case", PARAM_PLAN_CONFIGS)
def test_profile_expected_counts(case):
    """Profile 静态计数（chain×JP / wave 级）与 config 结构 golden 一致。"""
    info = ctpwa.decayinfo(str(CONFIGS_DIR / f"{case}.yml"))
    assert info.isValid(), f"{case}: {info.errors()}"
    for mode in (0, 1):
        plan = info.parameterPlan(mode)
        _assert_profile(case, info, plan, ana=None)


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
    example = TESTS_DIR.parent / "example" / "config.yml"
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
    example = TESTS_DIR.parent / "example" / "config.yml"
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
# 2) 参数计划 vs 真实 analysis/AmpCalc slots（FREEPARAMS + VSPACE 全量）
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("case", ALL_CASES)
def test_plan_matches_analysis(case, config_cases):
    """对每个配置分别构建 mode 0/1 的真实 analysis，逐项对照 ParameterPlan。"""
    Spec = ctpwa._internal.ParameterizationSpec
    cfg = config_cases[case]
    info = ctpwa.decayinfo(cfg)
    assert info.isValid(), f"[{case}] DecayInfo 无效: {info.errors()}"
    plans = {0: info.parameterPlan(0), 1: info.parameterPlan(1)}

    analyses = []
    try:
        for mode in (0, 1):
            label = _mode_label(case, mode)
            ana = ctpwa.analysis(cfg, mode)
            analyses.append(ana)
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
    finally:
        for ana in analyses:
            ana.release()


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
# 3) Custom 未声明/部分声明 free：统一 free 语义（不再全自由特例）
# ---------------------------------------------------------------------------

_FREE_LINE_RE = re.compile(r"^[ \t]*free:[^\n]*\n", flags=re.M)


def _custom_config(tmp_path: Path, free_line: str) -> Path:
    text = (CONFIGS_DIR / "custom.yml").read_text(encoding="utf-8")
    new_text, n = _FREE_LINE_RE.subn(free_line, text, count=1)
    assert n == 1, "custom.yml 中未找到 free 声明行"
    path = tmp_path / "custom_free.yml"
    path.write_text(new_text, encoding="utf-8")
    return path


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
# 4) 默认兼容与 fit_mode 映射（analysis）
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


@pytest.mark.parametrize("bad_mode", [-1, 2, 7])
def test_analysis_invalid_fit_mode_raises(bad_mode):
    """非法 fit_mode 必须显式失败（RuntimeError），不得静默落到某参数化。"""
    cfg = str(CONFIGS_DIR / "simple.yml")
    with pytest.raises(RuntimeError, match="fit_mode|invalid"):
        ctpwa.analysis(cfg, bad_mode)
