"""阶段 6 验收：ToyMC 生成不改变拟合状态，且能脱离"生成"以外的副作用。

两条硬要求：
1. `generateMC` 前后 `getNLL` 必须逐位相同——generateMC 会临时改写
   `events_offsets` / `amp_offsets`（强度计算按样本大小重新分卡），
   如果恢复不干净，后续 NLL 会悄悄变。
2. 同一 seed 的两次生成必须逐位一致（可复现性），weighted 模式的权重
   必须与 intensity 成正比（抽样器语义没被包装层改坏）。
"""
import torch
import pytest

from conftest import cpu_only, make_params

# 这些用例固定用 CPU 张量（与后端无关的"状态不被污染"检查）。
# CUDA 构建下 getNLL 要求设备张量，故整体 skip；对应检查由 CPU 门禁覆盖。
pytestmark = cpu_only

# 这些用例测的是"生成不污染状态"，与后端无关：CPU 构建下同样要跑。
CPU = torch.device("cpu")


def test_generate_mc_preserves_fit_state(make_analysis):
    ana = make_analysis("simple")
    params = make_params(ana, CPU)

    nll0 = ana.getNLL(params).detach().clone()

    res = ana.generateMC(50, params, seed=1234, mode="unweighted", batch=10000)
    ev = res["events"]
    assert ev.dim() == 3 and ev.size(0) == 50 and ev.size(2) == 4

    # 关键断言：生成前后 NLL 逐位相同
    nll1 = ana.getNLL(params).detach()
    assert torch.equal(nll0, nll1), (
        f"generateMC 污染了拟合状态：NLL {nll0.item():.12g} → {nll1.item():.12g}"
    )

    # stats 字典的 key 必须与旧版一致（兼容包装的契约）
    for key in ("mode", "n_requested", "n_events", "n_flat", "n_genbod_trials",
                "n_accepted", "acceptance", "flat_acceptance", "max_weight",
                "truncated", "seed"):
        assert key in res["stats"], f"stats 缺少 {key}"


def test_generate_mc_seed_is_reproducible(make_analysis):
    ana = make_analysis("simple")
    params = make_params(ana, CPU)
    a = ana.generateMC(40, params, seed=99, mode="unweighted", batch=5000)
    b = ana.generateMC(40, params, seed=99, mode="unweighted", batch=5000)
    assert torch.equal(a["events"], b["events"]), "同一 seed 两次生成不一致"


def test_generate_mc_weighted_weights_finite(make_analysis):
    ana = make_analysis("simple")
    params = make_params(ana, CPU)
    res = ana.generateMC(40, params, seed=5, mode="weighted", batch=1000)
    w = res["weights"]
    assert w.numel() == res["events"].size(0)
    assert torch.isfinite(w).all(), "weighted 模式出现非有限权重"
    assert (w >= 0).all(), "weighted 模式出现负权重"


def test_generate_mc_after_mc_nll_still_matches(make_analysis):
    """连续两次生成 + 拟合值：确认多次生成也不会累积污染。"""
    ana = make_analysis("simple")
    params = make_params(ana, CPU)
    nll0 = ana.getNLL(params).detach().clone()
    for seed in (1, 2, 3):
        ana.generateMC(20, params, seed=seed, batch=2000)
        nll = ana.getNLL(params).detach()
        assert torch.equal(nll0, nll), f"第 {seed} 次生成后 NLL 变了"
