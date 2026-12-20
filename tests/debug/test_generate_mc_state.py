"""L1 debug 层：ToyMC 生成不改变拟合状态，且可复现。

层：debug（debug_core）。抓的 bug：``generateMC`` 临时改写 events_offsets /
amp_offsets 后恢复不干净，导致后续 getNLL 悄悄变化；同 seed 两次生成不一致；
weighted 模式权重非有限/负值/长度错；stats 字典缺字段。
环境：后端通用（使用 ``dev`` fixture；generateMC 的 events/weights 由
PhaseSpaceSource/RejectionSampler 在 CPU 生成，params 在后端设备上）。

旧 test_toymc_state.py 整文件 cpu_only（仅因固定用 CPU 张量），且共享 session
analysis；这里改用 ``dev`` + ``fresh_analysis``（生成会改状态）使 CPU/CUDA 构建
都可运行。

精度口径：CPU 后端 double 归约固定顺序 → NLL 逐位不变；CUDA 后端同参数连续
``getNLL`` 自身有 1–2 ulp（~4.5e-13）的原子归约顺序漂移，因此 CUDA 上用
``allclose(rtol=1e-12, atol=1e-12)`` 判定“未被 generateMC 污染”，不能用
``torch.equal`` 误判成状态泄漏（旧 test_toymc_state 因 cpu_only 未暴露）。
"""

import pytest
import torch

import ctpwa
from support.params import make_params

pytestmark = pytest.mark.debug_core

_STATS_KEYS = (
    "mode", "n_requested", "n_events", "n_flat", "n_genbod_trials",
    "n_accepted", "acceptance", "flat_acceptance", "max_weight",
    "truncated", "seed",
)


def _assert_nll_unchanged(nll0, nll1, label: str, ctx: str) -> None:
    """CPU 逐位相等；CUDA 允许 1–2 ulp 的 NLL 归约顺序漂移。"""
    if ctpwa.backend() == "cpu":
        assert torch.equal(nll0, nll1), (
            f"{label}: NLL 变了 {nll0.item():.12g} → {nll1.item():.12g}; "
            f"max|Δ|={(nll0 - nll1).abs().item():.3e} ({ctx})"
        )
    else:
        assert torch.allclose(nll0, nll1, rtol=1e-12, atol=1e-12), (
            f"{label}: NLL 漂移超过 CUDA 归约噪声: {nll0.item():.12g} → "
            f"{nll1.item():.12g}; max|Δ|={(nll0 - nll1).abs().item():.3e} "
            f"(rtol=1e-12, atol=1e-12; {ctx})"
        )


def _ctx(ana) -> str:
    return (
        f"backend={ctpwa.backend()}, config=simple, "
        f"nVector={ana.getNVector()}, nTheta={ana.getNFreeTheta()}"
    )


def test_generate_mc_preserves_fit_state(fresh_analysis, dev):
    """generateMC 前后 NLL 必须不变（CPU 逐位；CUDA 1–2 ulp 内）；events 形状与 stats key 合同成立。"""
    ana = fresh_analysis("simple")
    params = make_params(ana, dev)

    nll0 = ana.getNLL(params).detach().clone()

    res = ana.generateMC(50, params, seed=1234, mode="unweighted", batch=10000)
    ev = res["events"]
    assert ev.dim() == 3 and ev.size(0) == 50 and ev.size(2) == 4, (
        f"events 形状异常: shape={tuple(ev.shape)} ({_ctx(ana)})"
    )

    # 关键断言：生成前后 NLL 不变（CPU 逐位；CUDA 1–2 ulp 归约噪声内）
    nll1 = ana.getNLL(params).detach()
    _assert_nll_unchanged(nll0, nll1, "generateMC 污染了拟合状态", _ctx(ana))

    # stats 字典的 key 必须与旧版一致（兼容包装的契约）
    for key in _STATS_KEYS:
        assert key in res["stats"], f"stats 缺少 {key}; 实际 keys={sorted(res['stats'])}"


def test_generate_mc_seed_is_reproducible(fresh_analysis, dev):
    """同一 seed 的两次生成必须逐位一致。"""
    ana = fresh_analysis("simple")
    params = make_params(ana, dev)
    a = ana.generateMC(40, params, seed=99, mode="unweighted", batch=5000)
    b = ana.generateMC(40, params, seed=99, mode="unweighted", batch=5000)
    assert torch.equal(a["events"], b["events"]), (
        f"同一 seed 两次生成不一致; shape={tuple(a['events'].shape)} ({_ctx(ana)})"
    )


def test_generate_mc_weighted_weights_finite(fresh_analysis, dev):
    """weighted 模式权重长度与 events 一致、有限且非负。"""
    ana = fresh_analysis("simple")
    params = make_params(ana, dev)
    res = ana.generateMC(40, params, seed=5, mode="weighted", batch=1000)
    w = res["weights"]
    assert w.numel() == res["events"].size(0), (
        f"weights 长度 {w.numel()} != events 数 {res['events'].size(0)} ({_ctx(ana)})"
    )
    assert torch.isfinite(w).all(), f"weighted 模式出现非有限权重 ({_ctx(ana)})"
    assert (w >= 0).all(), (
        f"weighted 模式出现负权重: min={w.min().item():.3e} ({_ctx(ana)})"
    )


def test_generate_mc_after_mc_nll_still_matches(fresh_analysis, dev):
    """连续两次生成 + 拟合值：确认多次生成也不会累积污染。"""
    ana = fresh_analysis("simple")
    params = make_params(ana, dev)
    nll0 = ana.getNLL(params).detach().clone()
    for seed in (1, 2, 3):
        ana.generateMC(20, params, seed=seed, batch=2000)
        nll = ana.getNLL(params).detach()
        _assert_nll_unchanged(nll0, nll, f"第 {seed} 次生成后 NLL 变了", _ctx(ana))
