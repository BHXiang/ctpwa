"""chains_exact 的分析级三类断言（A 等价选择 / B 子集 vs 独立最小配置 / C 真子集差异）。

语义边界（doc/pytest-development-guide.md §7.1 / §9.3）：
- **A 等价选择**：全选（chains_exact 列出全部链串）必须与未过滤基座逐项等价：
  链顺序/克隆实例、参考振幅、参数名与 slots、NLL、autograd 梯度、Hessian、
  writeResult 输出（interference_rec / saved_weight / integrals）。
- **B 子集 vs 独立最小配置**：先对齐参考振幅、trans 参数映射、波名与参数顺序、
  归一化，再要求物理数值一致（NLL/梯度/Hessian）。
- **C 真子集 vs 全集**：**不断言 NLL 相等**（过滤会改变参与拟合的振幅表）；
  只检查被选链静态信息、未选链不进入振幅表、trans 分组不串（跨道折叠仍落在
  基准链参数槽）、参数向量不错位（参数名严格是全集参数名的子序列且逐个坐标
  对 NLL 有预期响应）、writeResult 可跑。

配置：``trans_multi_step``（4 体末态、3 电荷道 + step 参数、trans 折叠 6 个自由
参数）与 ``trans_multi``（4 体末态、3 电荷道、trans 折叠 2 个链耦合）。子集/最小
配置与 ``chains.inp`` 都在 ``tmp_path`` 生成并由 ``ctpwa.decayinfo`` 校验。

host 级解析断言（链串展开/trans 分组/不叉乘）在 ``tests/debug/test_chains_exact.py``；
参数计划等价在 ``tests/scenarios/test_parameter_plan_analysis.py``（不重复）。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

import ctpwa
from support.asserts import assert_close
from support.configs import (
    derive_config,
    read_config,
    replace_exact,
    write_minimal_config,
)
from support.params import coupling_from_params, make_params
from support.paths import CONFIGS_DIR
from support.root_io import read_root_matrices, read_saved_weight, root_keys


def _tol(cpu_value, gpu_value):
    return cpu_value if ctpwa.backend() == "cpu" else gpu_value


def _ad_grad(ana, params):
    q = params.detach().clone().requires_grad_(True)
    nll = ana.getNLL(q)
    return nll.detach(), torch.autograd.grad(nll, q)[0].detach()


def _assert_complex_close(actual, expected, *, name, context, rtol, atol):
    """逐实部/虚部比较复耦合向量（避免 complex→real 隐式截断丢掉相位）。"""
    a = actual.detach().cpu()
    b = expected.detach().cpu()
    assert a.shape == b.shape, (
        f"{name}: shape mismatch actual={tuple(a.shape)} expected={tuple(b.shape)} "
        f"| {context}"
    )
    for part, idx in (("real", 0), ("imag", 1)):
        av = a.real if idx == 0 else a.imag
        bv = b.real if idx == 0 else b.imag
        assert_close(
            av.reshape(-1), bv.reshape(-1),
            rtol=rtol, atol=atol,
            name=f"{name}.{part}", context=context,
        )


def _write_chains_exact_config(tmp_path, config_key: str, selected_indices, name: str):
    """在 tmp_path 写 chains.inp + 派生 config（插入 chains_exact），返回 (cfg, chosen, info)。"""
    workdir = Path(tmp_path)
    workdir.mkdir(parents=True, exist_ok=True)
    base_info = ctpwa.decayinfo(str(CONFIGS_DIR / f"{config_key}.yml"))
    all_chains = list(base_info.exactchains())
    chosen = [all_chains[i] for i in selected_indices]
    (workdir / "chains.inp").write_text("\n".join(chosen) + "\n", encoding="utf-8")
    cfg = derive_config(
        workdir,
        config_key,
        name=name,
        replacements=[
            ("Constraints:\n", 'Constraints:\n  chains_exact: "chains.inp"\n')
        ],
    )
    info = ctpwa.decayinfo(str(cfg))
    assert info.isValid(), (
        f"{config_key} chains_exact config 无效: {cfg}; errors={list(info.errors())}"
    )
    return cfg, chosen, info


# ============================================================
# A) 等价选择：全选 vs 基座
# ============================================================

def test_chains_exact_full_selection_equals_base(
    make_analysis, fresh_analysis, tmp_path, dev
):
    """A：全选 chains_exact（6/6 条）必须与基座等价——链序/参数/slots/NLL/梯度/Hessian。

    trans_multi_step 的精确过滤会把多命中链（R_rho0/rhom/rhop × f1_a/f1_b）复制成
    带共振签名的独立实例；若实例名/顺序/参数槽错位，NLL/Hessian 会立刻分叉。
    """
    config_key = "trans_multi_step"
    base_path = CONFIGS_DIR / f"{config_key}.yml"
    base_info = ctpwa.decayinfo(str(base_path))
    all_chains = list(base_info.exactchains())
    cfg, chosen, info = _write_chains_exact_config(
        tmp_path, config_key, list(range(len(all_chains))), "full_selection.yml"
    )
    assert chosen == all_chains, "全选应覆盖全部 exact chains"

    # 链顺序 / 克隆实例：基座 3 条电荷道链 → 全选后 6 条带共振签名的实例
    assert list(info.exactchains()) == all_chains, (
        f"链顺序改变: expected={all_chains}, actual={list(info.exactchains())}"
    )
    assert len(base_info.chains()) == 3, (
        f"基座应为 3 条链（3 电荷道），实际 {len(base_info.chains())}"
    )
    assert len(info.chains()) == len(all_chains) == 6, (
        f"全选后应克隆为 {len(all_chains)} 条链，实际 {len(info.chains())}"
    )
    assert len({c.name for c in info.chains()}) == len(info.chains()), (
        f"克隆实例名必须唯一: {[c.name for c in info.chains()]}"
    )
    assert info.nAmplitudes() == base_info.nAmplitudes()
    assert list(info.paramNames()) == list(base_info.paramNames()), (
        f"参数计划改变: expected={list(base_info.paramNames())}, "
        f"actual={list(info.paramNames())}"
    )

    base = make_analysis(config_key)
    full = fresh_analysis(str(cfg))
    ctx = {"config": config_key, "backend": ctpwa.backend()}

    # 参考振幅 / 波名与顺序 / 参数布局 / slots
    assert full.getAmplitudeNames() == base.getAmplitudeNames(), (
        f"{ctx}: 振幅名/顺序不一致; base={base.getAmplitudeNames()}, "
        f"full={full.getAmplitudeNames()}"
    )
    assert full.getParamNames() == base.getParamNames(), (
        f"{ctx}: 参数名不一致; base={base.getParamNames()}, "
        f"full={full.getParamNames()}"
    )
    for attr in ("getNVector", "getNFreeTheta", "getNParams"):
        got, exp = getattr(full, attr)(), getattr(base, attr)()
        assert got == exp, f"{ctx}: {attr} changed {exp} -> {got}"
    assert full.getSLVectors().tolist() == base.getSLVectors().tolist(), (
        f"{ctx}: SL slots 改变; base={base.getSLVectors().tolist()}, "
        f"full={full.getSLVectors().tolist()}"
    )
    assert full.getFreeBlockInfo() == base.getFreeBlockInfo(), (
        f"{ctx}: getFreeBlockInfo 改变"
    )
    assert full.getConstraintsIndex() == base.getConstraintsIndex()
    assert full.getConstraintsValues() == base.getConstraintsValues()

    p_base = make_params(base, dev, seed=42)
    p_full = make_params(full, dev, seed=42)
    assert torch.equal(p_base, p_full), f"{ctx}: make_params 初值不一致"

    # 自由参数 → 振幅耦合 slots（逐振幅映射）
    _assert_complex_close(
        full.getFullVector(p_full),
        base.getFullVector(p_base),
        name="getFullVector slots",
        context=ctx,
        rtol=_tol(1e-10, 1e-6),
        atol=_tol(1e-12, 1e-6),
    )
    cpl_base = coupling_from_params(base, p_base, device=dev)
    cpl_full = coupling_from_params(full, p_full, device=dev)
    _assert_complex_close(
        full.getExtendedVector(cpl_full),
        base.getExtendedVector(cpl_base),
        name="getExtendedVector slots",
        context=ctx,
        rtol=_tol(1e-10, 1e-6),
        atol=_tol(1e-12, 1e-6),
    )

    # 物理数值：NLL / autograd 梯度 / Hessian
    nll_base, grad_base = _ad_grad(base, p_base)
    nll_full, grad_full = _ad_grad(full, p_full)
    assert_close(
        nll_full, nll_base,
        rtol=_tol(1e-9, 1e-5), atol=_tol(1e-10, 1e-6),
        name="NLL(base vs chains_exact full)", context=ctx,
    )
    assert_close(
        grad_full, grad_base,
        rtol=_tol(1e-9, 1e-5), atol=_tol(1e-10, 1e-6),
        name="gradient(base vs chains_exact full)", context=ctx,
    )
    H_base = base.getHessian(p_base)
    H_full = full.getHessian(p_full)
    assert H_full.shape == H_base.shape, (
        f"{ctx}: Hessian shape {tuple(H_full.shape)} != {tuple(H_base.shape)}"
    )
    assert_close(
        H_full, H_base,
        rtol=_tol(1e-9, 1e-5), atol=_tol(1e-10, 1e-6),
        name="Hessian(base vs chains_exact full)", context=ctx,
    )


def test_chains_exact_full_selection_root_matches_base(
    fresh_analysis, tmp_path, dev
):
    """A（ROOT 输出）：全选 chains_exact 与基座的 writeResult 产物逐项一致。

    比较 ROOT 键集合、interference_rec 归一化矩阵、integrals 元数据与
    saved_weight 树的逐事例权重（trans_multi_step 无 phsp_truth，故只有 rec 侧）。
    """
    pytest.importorskip("uproot")
    config_key = "trans_multi_step"
    base_info = ctpwa.decayinfo(str(CONFIGS_DIR / f"{config_key}.yml"))
    all_chains = list(base_info.exactchains())
    cfg, _, _ = _write_chains_exact_config(
        tmp_path, config_key, list(range(len(all_chains))), "full_selection_root.yml"
    )
    base = fresh_analysis(config_key)
    full = fresh_analysis(str(cfg))
    p_base = make_params(base, dev, seed=42)
    p_full = make_params(full, dev, seed=42)
    out_base = tmp_path / "base.root"
    out_full = tmp_path / "full.root"
    base.writeResult(p_base, str(out_base), 1)
    full.writeResult(p_full, str(out_full), 1)

    ctx = {"config": config_key, "backend": ctpwa.backend()}
    keys_base, keys_full = root_keys(out_base), root_keys(out_full)
    assert keys_base == keys_full, f"{ctx}: ROOT keys 不同: {keys_base} vs {keys_full}"
    assert {"interference_rec", "integrals", "saved_weight"} <= keys_base, (
        f"{ctx}: 缺少关键 ROOT 对象: {keys_base}"
    )

    mb = read_root_matrices(out_base)
    mf = read_root_matrices(out_full)
    assert mb["rec"].shape == mf["rec"].shape, (
        f"{ctx}: rec 矩阵形状 {mb['rec'].shape} != {mf['rec'].shape}"
    )
    assert_close(
        torch.tensor(mf["rec"]), torch.tensor(mb["rec"]),
        rtol=_tol(1e-10, 1e-6), atol=_tol(1e-12, 1e-6),
        name="interference_rec(base vs full)", context=ctx,
    )
    assert set(mb["integrals"]) == set(mf["integrals"]), (
        f"{ctx}: integrals 键不同: {mb['integrals']} vs {mf['integrals']}"
    )
    for key in ("N_rec", "W_rec", "npartials"):
        assert mf["integrals"][key] == pytest.approx(
            mb["integrals"][key], rel=_tol(1e-10, 1e-6), abs=_tol(1e-12, 1e-6)
        ), f"{ctx}: integrals[{key}] 改变 {mb['integrals'][key]} -> {mf['integrals'][key]}"

    sw_base, sw_full = read_saved_weight(out_base), read_saved_weight(out_full)
    assert sw_base["branches"] == sw_full["branches"], (
        f"{ctx}: saved_weight branches 不同: {sw_base['branches']} vs {sw_full['branches']}"
    )
    assert sw_full["totalweight"].shape == sw_base["totalweight"].shape
    assert_close(
        sw_full["totalweight"], sw_base["totalweight"],
        rtol=_tol(1e-9, 1e-5), atol=_tol(1e-10, 1e-6),
        name="saved_weight.totalweight", context=ctx,
    )
    for name in sorted(sw_base["weights"]):
        assert_close(
            sw_full["weights"][name], sw_base["weights"][name],
            rtol=_tol(1e-9, 1e-5), atol=_tol(1e-10, 1e-6),
            name=f"saved_weight.{name}", context=ctx,
        )


# ============================================================
# B) 子集 vs 独立最小配置
# ============================================================

def _minimal_single_channel_config_text() -> str:
    """从 trans_multi_step 去掉两条电荷道与 trans 约束，得到独立最小配置文本。

    只保留 R → π0 ρ0 道（f1_a/f1_b × 4 个 LS = 8 个振幅）。最小配置与
    chains_exact 子集在参考振幅/参数映射/波名/归一化上应逐项对齐。
    """
    text = read_config("trans_multi_step")
    text = replace_exact(
        text,
        "    R:\n"
        "      - [pi0, rho0]\n"
        "      - [pip, rhom]\n"
        "      - [pim, rhop]\n"
        "    rho0: [pip, pim]\n"
        "    rhop: [pip, pi0]\n"
        "    rhom: [pim, pi0]\n",
        "    R:\n"
        "      - [pi0, rho0]\n"
        "    rho0: [pip, pim]\n",
        count=1,
        label="remove_charge_channels",
    )
    text = replace_exact(
        text,
        "      rhop:\n"
        "        - [J: 1, P: -1]: [rho_b]\n"
        "      rhom:\n"
        "        - [J: 1, P: -1]: [rho_b]\n",
        "",
        count=1,
        label="remove_charge_intermediates",
    )
    text = replace_exact(
        text,
        "Constraints:\n"
        "  trans:\n"
        "    - [R_rho0, R_rhop, R_rhom]: [-1, 1]\n",
        "",
        count=1,
        label="remove_trans_constraint",
    )
    code_lines = [ln for ln in text.splitlines() if not ln.lstrip().startswith("#")]
    leftovers = [ln for ln in code_lines if "rhop" in ln or "rhom" in ln]
    assert not leftovers, f"最小配置仍残留未选电荷道: {leftovers}"
    return text


def test_chains_exact_subset_matches_minimal_config(
    fresh_analysis, tmp_path, dev
):
    """B：rho0 道子集（chains_exact）vs 独立最小单道配置——先对齐再比物理数值。

    对齐项：参考振幅、trans 参数映射（getFullVector/getExtendedVector）、波名与
    参数顺序、样本/归一化。对齐后 NLL/autograd 梯度/Hessian 必须一致。
    """
    config_key = "trans_multi_step"
    base_info = ctpwa.decayinfo(str(CONFIGS_DIR / f"{config_key}.yml"))
    all_chains = list(base_info.exactchains())
    selected = [i for i, c in enumerate(all_chains) if "rho_a" in c]
    assert len(selected) == 2, f"rho0 道应恰有 2 条链（f1_a/f1_b），实际 {selected}"
    chosen = [all_chains[i] for i in selected]

    cfg_subset, _, subset_info = _write_chains_exact_config(
        tmp_path / "subset", config_key, selected, "rho0_subset.yml"
    )
    cfg_minimal = write_minimal_config(
        tmp_path / "minimal",
        _minimal_single_channel_config_text(),
        name="rho0_minimal.yml",
        validate=True,
    )
    min_info = ctpwa.decayinfo(str(cfg_minimal))

    # ---- 1) 对齐：链/参考振幅/参数映射/波名与顺序/归一化样本 ----
    assert list(subset_info.exactchains()) == chosen, (
        f"子集 exact chains 应等于所选 2 条: chosen={chosen}, "
        f"actual={list(subset_info.exactchains())}"
    )
    assert list(subset_info.paramNames()) == list(min_info.paramNames()), (
        f"子集与最小配置参数名/顺序不一致: subset={list(subset_info.paramNames())}, "
        f"minimal={list(min_info.paramNames())}"
    )
    assert subset_info.nAmplitudes() == min_info.nAmplitudes(), (
        f"振幅数不一致: subset={subset_info.nAmplitudes()}, "
        f"minimal={min_info.nAmplitudes()}"
    )
    assert subset_info.nFreeParams() == min_info.nFreeParams(), (
        f"自由参数数不一致: subset={subset_info.nFreeParams()}, "
        f"minimal={min_info.nFreeParams()}"
    )

    sub = fresh_analysis(str(cfg_subset))
    mn = fresh_analysis(str(cfg_minimal))
    ctx = {"config": f"{config_key} subset vs minimal", "backend": ctpwa.backend()}

    assert sub.getAmplitudeNames() == mn.getAmplitudeNames(), (
        f"{ctx}: 参考振幅/顺序不一致:\n subset={sub.getAmplitudeNames()}\n"
        f" minimal={mn.getAmplitudeNames()}"
    )
    assert sub.getParamNames() == mn.getParamNames(), (
        f"{ctx}: 参数名/顺序不一致:\n subset={sub.getParamNames()}\n"
        f" minimal={mn.getParamNames()}"
    )
    assert sub.getSLVectors().tolist() == mn.getSLVectors().tolist(), (
        f"{ctx}: SL slots 不一致: subset={sub.getSLVectors().tolist()}, "
        f"minimal={mn.getSLVectors().tolist()}"
    )
    for attr in ("getNVector", "getNFreeTheta", "getNParams"):
        got, exp = getattr(sub, attr)(), getattr(mn, attr)()
        assert got == exp, f"{ctx}: {attr} 不一致 {exp} vs {got}"

    p_sub = make_params(sub, dev, seed=42)
    p_min = make_params(mn, dev, seed=42)
    assert torch.equal(p_sub, p_min), (
        f"{ctx}: 对齐后的初值向量不一致:\n subset={p_sub.tolist()}\n"
        f" minimal={p_min.tolist()}"
    )
    # trans 参数映射与参考振幅耦合：子集的 rho0 道参数映射应与独立配置逐振幅一致
    _assert_complex_close(
        sub.getFullVector(p_sub),
        mn.getFullVector(p_min),
        name="trans 参数映射 getFullVector", context=ctx,
        rtol=_tol(1e-10, 1e-6), atol=_tol(1e-12, 1e-6),
    )
    cpl_sub = coupling_from_params(sub, p_sub, device=dev)
    cpl_min = coupling_from_params(mn, p_min, device=dev)
    _assert_complex_close(
        sub.getExtendedVector(cpl_sub),
        mn.getExtendedVector(cpl_min),
        name="波耦合 getExtendedVector", context=ctx,
        rtol=_tol(1e-10, 1e-6), atol=_tol(1e-12, 1e-6),
    )
    # 归一化样本一致（同一 phsp 文件/事件数）
    assert sub.getPhspTensor(0).shape == mn.getPhspTensor(0).shape, (
        f"{ctx}: phsp 振幅张量形状不一致 {tuple(sub.getPhspTensor(0).shape)} vs "
        f"{tuple(mn.getPhspTensor(0).shape)}"
    )

    # ---- 2) 对齐后：物理数值必须一致 ----
    nll_sub, g_sub = _ad_grad(sub, p_sub)
    nll_min, g_min = _ad_grad(mn, p_min)
    assert_close(
        nll_sub, nll_min,
        rtol=_tol(1e-9, 1e-5), atol=_tol(1e-10, 1e-6),
        name="NLL(subset vs minimal)", context=ctx,
    )
    assert_close(
        g_sub, g_min,
        rtol=_tol(1e-9, 1e-5), atol=_tol(1e-10, 1e-6),
        name="gradient(subset vs minimal)", context=ctx,
    )
    H_sub = sub.getHessian(p_sub)
    H_min = mn.getHessian(p_min)
    assert H_sub.shape == H_min.shape, (
        f"{ctx}: Hessian shape {tuple(H_sub.shape)} != {tuple(H_min.shape)}"
    )
    assert_close(
        H_sub, H_min,
        rtol=_tol(1e-9, 1e-5), atol=_tol(1e-10, 1e-6),
        name="Hessian(subset vs minimal)", context=ctx,
    )


# ============================================================
# C) 真子集 vs 全集：不断言 NLL 相等
# ============================================================

_C_SUBSET_CASES = [
    # (id, config_key, selected_indices, expected)
    (
        "trans_multi_step_f1a_two_channels",
        "trans_multi_step",
        (0, 2),
        dict(
            n_amp=8,
            n_vec=3,
            n_sl=[4, 4],
            n_partials=2,
            param_indices_in_full=[0, 2, 3],
            forbidden_amp=["f1_b", "rhop"],
            amp_groups=[("f1_a_LS", 8), ("rho_a→pip+pim", 4), ("rho_b→pim+pi0", 4)],
            folded_param_tokens=["pip+rho_b", "rho_b"],
            sensitive_slots=[1, 2, 4, 5],
            insensitive_slots=[0, 3],
        ),
    ),
    (
        "trans_multi_step_rho0_channel",
        "trans_multi_step",
        (0, 1),
        dict(
            n_amp=8,
            n_vec=6,
            n_sl=[4, 4],
            n_partials=2,
            # 只选一个电荷道时 trans 折叠不再产生额外约束：保留全部 6 个参数
            param_indices_in_full=[0, 1, 2, 3, 4, 5],
            forbidden_amp=["pip+rho_b", "pim+rho_b", "rho_b", "rhop", "rhom"],
            amp_groups=[("f1_a_LS", 4), ("f1_b_LS", 4), ("rho_a→pip+pim", 8)],
            folded_param_tokens=["pip+rho_b", "rho_b"],
            # rho0 单道下两个共振态各自有链耦合 + 4 个 step，全部坐标都影响 NLL
            sensitive_slots=list(range(12)),
            insensitive_slots=[],
        ),
    ),
    (
        "trans_multi_phi1020_two_channels",
        "trans_multi",
        (0, 2),
        dict(
            n_amp=2,
            n_vec=1,
            n_sl=[1, 1],
            n_partials=2,
            param_indices_in_full=[0],
            forbidden_amp=["phi1680", "rhop"],
            amp_groups=[("phi1020", 2), ("rho_a→pip+pim", 1), ("rho_b→pim+pi0", 1)],
            folded_param_tokens=["pip+rho_b", "rho_b"],
            # 只选 f1_a 两电荷道：链耦合经 trans 折叠成唯一参数 → 整体标度不影响 NLL
            sensitive_slots=[],
            insensitive_slots=[0, 1],
        ),
    ),
    (
        "trans_multi_rho0_channel",
        "trans_multi",
        (0, 1),
        dict(
            n_amp=2,
            n_vec=2,
            n_sl=[1, 1],
            n_partials=2,
            param_indices_in_full=[0, 1],
            forbidden_amp=["rho_b", "rhop", "rhom"],
            amp_groups=[("phi1020", 1), ("phi1680", 1), ("rho_a→pip+pim", 2)],
            folded_param_tokens=["rho_b"],
            sensitive_slots=[0, 1, 2, 3],
            insensitive_slots=[],
        ),
    ),
]


def _nll_of(ana, params):
    q = params.detach().clone().requires_grad_(True)
    return float(ana.getNLL(q).detach())


@pytest.mark.parametrize(
    "config_key,selected_indices,expected",
    [(c[1], c[2], c[3]) for c in _C_SUBSET_CASES],
    ids=[c[0] for c in _C_SUBSET_CASES],
)
def test_chains_exact_true_subset_static_mapping_and_write(
    fresh_analysis, tmp_path, dev, config_key, selected_indices, expected
):
    """C：真子集 vs 全集（**不断言 NLL 相等**）。

    检查：
    1) 被选链静态信息：exactchains == 所选链串（顺序保持）、振幅数 = 所选链 × LS；
    2) 未选链不进入振幅表（共振/电荷道 token 不出现）；
    3) trans 分组不串：跨电荷道折叠后的 step/链耦合仍落在基准链参数槽上；
    4) 参数向量不错位：参数名严格是全集参数名的有序子序列，且每个坐标对 NLL
       的响应符合 trans 折叠语义（step 参数敏感；唯一/共享链耦合为整体标度→不变）；
    5) writeResult 可跑，ROOT 干涉矩阵/权重数目与所选部分波一致。
    """
    pytest.importorskip("uproot")
    base_info = ctpwa.decayinfo(str(CONFIGS_DIR / f"{config_key}.yml"))
    all_chains = list(base_info.exactchains())
    full_params = list(base_info.paramNames())
    chosen = [all_chains[i] for i in selected_indices]

    cfg, _, info = _write_chains_exact_config(
        tmp_path, config_key, list(selected_indices), "true_subset.yml"
    )
    sub = fresh_analysis(str(cfg))
    ctx = {
        "config": f"{config_key} subset {selected_indices}",
        "backend": ctpwa.backend(),
        "expected": expected,
    }

    # ---- 1) 被选链静态信息 ----
    assert list(info.exactchains()) == chosen, (
        f"{ctx}: 子集 exact chains 不等于所选链串; chosen={chosen}, "
        f"actual={list(info.exactchains())}"
    )
    assert len({c.name for c in info.chains()}) == len(info.chains()), (
        f"{ctx}: 链实例名不唯一: {[c.name for c in info.chains()]}"
    )
    amps = list(sub.getAmplitudeNames())
    assert len(amps) == expected["n_amp"] == info.nAmplitudes(), (
        f"{ctx}: 振幅数应为 {expected['n_amp']}（所选链 × LS），实际 "
        f"{len(amps)} / {info.nAmplitudes()}"
    )
    assert sub.getSLVectors().tolist() == expected["n_sl"], (
        f"{ctx}: nSL 应为 {expected['n_sl']}，实际 {sub.getSLVectors().tolist()}"
    )
    assert len(sub.getSLVectors()) == expected["n_partials"], (
        f"{ctx}: 部分波数应为 {expected['n_partials']}，实际 {len(sub.getSLVectors())}"
    )
    for token, count in expected["amp_groups"]:
        got = sum(1 for a in amps if token in a)
        assert got == count, (
            f"{ctx}: 被选链振幅组 '{token}' 应出现 {count} 次，实际 {got}; amps={amps}"
        )

    # ---- 2) 未选链不进入振幅表 / 参数表 ----
    for token in expected["forbidden_amp"]:
        bad_amps = [a for a in amps if token in a]
        assert not bad_amps, f"{ctx}: 未选链 token '{token}' 进入振幅表: {bad_amps}"
    params = list(sub.getParamNames())
    for token in expected["forbidden_amp"]:
        if token == "rho_b":
            continue  # 被选链（rho_b 道）的振幅名允许出现；参数名另行检查
        bad_params = [p for p in params if token in p]
        assert not bad_params, f"{ctx}: 未选链 token '{token}' 进入参数表: {bad_params}"

    # ---- 3) trans 分组不串：折叠后的链/step 参数必须落在基准链槽上 ----
    for token in expected["folded_param_tokens"]:
        bad = [p for p in params if token in p]
        assert not bad, (
            f"{ctx}: 折叠道 token '{token}' 不应出现在参数名（应共享基准链槽）: {bad}"
        )
    assert [p for p in params if "rho_b" in p] == [], (
        f"{ctx}: 参数名不应引用折叠道 rho_b: {params}"
    )

    # ---- 4) 参数向量不错位 ----
    expected_params = [full_params[i] for i in expected["param_indices_in_full"]]
    assert params == expected_params, (
        f"{ctx}: 子集参数名应严格等于全集参数名的有序子集 "
        f"{expected['param_indices_in_full']}; expected={expected_params}, actual={params}"
    )
    positions = [full_params.index(p) for p in params]
    assert positions == sorted(positions) and len(set(positions)) == len(positions), (
        f"{ctx}: 参数顺序相对全集错位: full_indices={positions}"
    )
    assert sub.getNVector() == expected["n_vec"], (
        f"{ctx}: nVector 应为 {expected['n_vec']}（chain 耦合 + 保留的 step），"
        f"实际 {sub.getNVector()}; params={params}"
    )
    assert sub.getParamNames() == params
    assert sub.getNParams() == 2 * expected["n_vec"] + sub.getNFreeTheta(), (
        f"{ctx}: nParams={sub.getNParams()} != 2*nVec+nTheta"
    )

    p0 = make_params(sub, dev, seed=42)
    assert p0.numel() == sub.getNParams(), (
        f"{ctx}: 参数向量长度 {p0.numel()} != nParams={sub.getNParams()}"
    )
    nll0 = _nll_of(sub, p0)
    assert np.isfinite(nll0), f"{ctx}: 子集 NLL 非有限: {nll0}"
    for slot in expected["sensitive_slots"]:
        pp = p0.clone()
        pp[slot] += 0.02
        dn = _nll_of(sub, pp) - nll0
        assert abs(dn) > 5e-3, (
            f"{ctx}: 参数槽 [{slot}]（{params[slot // 2]}）应影响 NLL，"
            f"实际 ΔNLL={dn:.3e}（疑似参数错位/未接入振幅）"
        )
    for slot in expected["insensitive_slots"]:
        pp = p0.clone()
        pp[slot] += 0.02
        dn = _nll_of(sub, pp) - nll0
        assert abs(dn) < 1e-3, (
            f"{ctx}: 参数槽 [{slot}] 是 trans 折叠后的唯一/共享链耦合（整体标度），"
            f"NLL 应不变，实际 ΔNLL={dn:.3e}"
        )

    # ---- 5) writeResult 可跑且只含所选部分波 ----
    out = tmp_path / "true_subset.root"
    sub.writeResult(p0, str(out), 1)
    assert out.exists() and out.stat().st_size > 0, f"{ctx}: writeResult 未产出有效文件"
    keys = root_keys(out)
    assert {"interference_rec", "integrals", "saved_weight"} <= keys, (
        f"{ctx}: ROOT 缺少关键对象: {keys}"
    )
    n_partials = expected["n_partials"]
    rec = read_root_matrices(out)["rec"]
    assert rec.shape == (n_partials, n_partials), (
        f"{ctx}: 干涉矩阵应为 {n_partials}×{n_partials}（所选部分波），实际 {rec.shape}"
    )
    total = float(np.trace(rec) + np.triu(rec, 1).sum())
    assert total == pytest.approx(1.0, rel=_tol(1e-10, 1e-6), abs=_tol(1e-12, 1e-6)), (
        f"{ctx}: rec 矩阵未归一（trace+Σ_off={total}）"
    )
    sw = read_saved_weight(out)
    weight_names = [b for b in sw["branches"] if b.startswith("weight_")]
    assert len(weight_names) == n_partials, (
        f"{ctx}: saved_weight 应有 {n_partials} 个部分波权重（未选链不进入），"
        f"实际 {weight_names}"
    )
    total_w = float(sw["totalweight"].sum())
    assert total_w > 0 and np.isfinite(sw["totalweight"]).all(), (
        f"{ctx}: saved_weight totalweight 非法: sum={total_w}"
    )
    diag_from_sw = np.array(
        [float(sw["weights"][k].sum()) / total_w for k in weight_names]
    )
    assert_close(
        torch.tensor(diag_from_sw), torch.tensor(np.diag(rec)),
        rtol=_tol(1e-9, 1e-5), atol=_tol(1e-10, 1e-6),
        name="saved_weight diag vs interference_rec diag", context=ctx,
    )
