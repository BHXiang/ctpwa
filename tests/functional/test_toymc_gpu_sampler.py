"""L2 功能：独立 ToyMC 的 GPU 舍选路径（PR3）与 host RejectionSampler 的严格 parity。

抓什么 bug：
  * GPU 舍选与 host 的 RNG/Imax/重判/max_trials/尾批/统计不一致；
  * GPU 路径在 weighted 模式被错误启用或改写输出；
  * 每批末态四动量重复上传/强度 D2H 或缓冲未按 batch 计划；
  * 多 ToyMC 实例共享 GPU sampler 缓冲；
  * analysis.generateMC 兼容路径被 GPU 开关连带切换。

独立参考：host RejectionSampler（默认路径）在相同 source/seed/params 下的输出；
测试通过 CTPWA_TOYMC_SAMPLER=host/gpu 切换并比较 events/weights/stats。

所需环境：CUDA 后端 + 真 GPU（cuda_required）；使用 ctpwa._internal 诊断（internal）。
"""

from __future__ import annotations

import pytest
import torch

import ctpwa
from support.runtime import _make_params
from support.paths import config_path

pytestmark = [pytest.mark.cuda_required, pytest.mark.internal]

_SAMPLER_ENV = "CTPWA_TOYMC_SAMPLER"
_CASES = {
    "simple": ("simple.yml", 120, 400),
    "eff2": ("eff2.yml", 20, 2000),
    "with_trans": ("with_trans.yml", 20, 2000),
    "ident4": ("ident4.yml", 20, 1000),
}


def _info(filename: str):
    info = ctpwa.decayinfo(str(config_path(filename)))
    assert info.isValid(), info.errors()
    assert info.errors() == []
    return info


def _params(filename: str, *, seed: int = 17, theta_shift: float = 0.2):
    return _make_params(
        _info(filename).parameterPlan(0), seed=seed, theta_shift=theta_shift
    )


def _toymc(filename: str, *, source: str = "genbod"):
    return ctpwa.toymc(str(config_path(filename)), source=source)


def _generate(tmc, n, params, monkeypatch, sampler, **kwargs):
    if sampler == "gpu":
        monkeypatch.setenv(_SAMPLER_ENV, "gpu")
    else:
        monkeypatch.delenv(_SAMPLER_ENV, raising=False)
    return tmc.generate(n, params, **kwargs)


def _assert_same(a, b, ctx: str) -> None:
    assert torch.equal(a["events"], b["events"]), (
        f"{ctx}: events 不一致; shapes {a['events'].shape} vs {b['events'].shape}"
    )
    assert torch.equal(a["weights"], b["weights"]), (
        f"{ctx}: weights 不一致; max abs diff="
        f"{(a['weights'] - b['weights']).abs().max().item() if a['weights'].numel() else 0}"
    )
    assert a["stats"] == b["stats"], (
        f"{ctx}: stats 不一致\nhost={a['stats']}\ngpu={b['stats']}"
    )


@pytest.mark.parametrize("case", list(_CASES))
def test_host_gpu_exact_parity_unweighted(case, monkeypatch):
    """simple/eff2/with_trans/ident4：同 seed 下 host 与 GPU 输出逐位一致。"""
    filename, n, batch = _CASES[case]
    params = _params(filename)
    tmc = _toymc(filename)
    host = _generate(
        tmc, n, params, monkeypatch, "host",
        seed=1234, mode="unweighted", batch=batch,
    )
    gpu = _generate(
        tmc, n, params, monkeypatch, "gpu",
        seed=1234, mode="unweighted", batch=batch,
    )
    _assert_same(host, gpu, f"unweighted[{case}]")
    assert host["stats"]["n_events"] == n
    assert host["stats"]["truncated"] is False


def test_fixed_imax_parity(monkeypatch):
    """用户给定较高 max_weight 且不触发抬高：host/GPU 一致且 max_weight 保持不变。"""
    params = _params("simple.yml")
    tmc = _toymc("simple.yml")
    kwargs = dict(seed=4321, mode="unweighted", batch=500, max_weight=300.0)
    host = _generate(tmc, 80, params, monkeypatch, "host", **kwargs)
    gpu = _generate(tmc, 80, params, monkeypatch, "gpu", **kwargs)
    _assert_same(host, gpu, "fixed-imax")
    assert host["stats"]["max_weight"] == 300.0


def test_adaptive_imax_rejudge_parity(monkeypatch):
    """低初始 max_weight + 小 batch 强制多批抬高并触发历史 chunk 重判。"""
    params = _params("simple.yml")
    tmc = _toymc("simple.yml")
    kwargs = dict(seed=2468, mode="unweighted", batch=50, max_weight=1.0)
    host = _generate(tmc, 300, params, monkeypatch, "host", **kwargs)
    gpu = _generate(tmc, 300, params, monkeypatch, "gpu", **kwargs)
    _assert_same(host, gpu, "adaptive-imax")
    assert host["stats"]["max_weight"] > 1.0
    assert host["stats"]["max_weight"] == gpu["stats"]["max_weight"]


def test_tail_target_not_batch_multiple_parity(monkeypatch):
    """target=137、batch=50：尾批精确截断与顺序一致。"""
    params = _params("simple.yml")
    tmc = _toymc("simple.yml")
    kwargs = dict(seed=1357, mode="unweighted", batch=50)
    host = _generate(tmc, 137, params, monkeypatch, "host", **kwargs)
    gpu = _generate(tmc, 137, params, monkeypatch, "gpu", **kwargs)
    _assert_same(host, gpu, "tail")
    assert host["events"].size(0) == 137
    assert host["stats"]["truncated"] is False


def test_max_trials_truncation_parity(monkeypatch):
    """max_trials 截断：truncated 标记、n_flat 与已接受事件一致。"""
    params = _params("simple.yml")
    tmc = _toymc("simple.yml")
    kwargs = dict(seed=9753, mode="unweighted", batch=50, max_trials=120)
    host = _generate(tmc, 1000, params, monkeypatch, "host", **kwargs)
    gpu = _generate(tmc, 1000, params, monkeypatch, "gpu", **kwargs)
    _assert_same(host, gpu, "max-trials")
    assert host["stats"]["truncated"] is True
    assert host["stats"]["n_flat"] <= 120
    assert host["events"].size(0) < 1000


def test_zero_accepted_parity(monkeypatch):
    """巨大固定 Imax 导致全拒收：空事件、truncated 与统计一致。"""
    params = _params("simple.yml")
    tmc = _toymc("simple.yml")
    kwargs = dict(
        seed=8642, mode="unweighted", batch=100, max_trials=300,
        max_weight=1.0e9,
    )
    host = _generate(tmc, 50, params, monkeypatch, "host", **kwargs)
    gpu = _generate(tmc, 50, params, monkeypatch, "gpu", **kwargs)
    _assert_same(host, gpu, "zero-accepted")
    assert host["events"].size(0) == 0
    assert host["stats"]["truncated"] is True
    assert host["stats"]["max_weight"] == 1.0e9


def test_seed_replay_parity(monkeypatch):
    """同一 seed 重放：host 两次、GPU 两次、host 与 GPU 之间逐位一致。"""
    params = _params("simple.yml")
    tmc = _toymc("simple.yml")
    kwargs = dict(seed=777, mode="unweighted", batch=100)
    h1 = _generate(tmc, 50, params, monkeypatch, "host", **kwargs)
    h2 = _generate(tmc, 50, params, monkeypatch, "host", **kwargs)
    g1 = _generate(tmc, 50, params, monkeypatch, "gpu", **kwargs)
    g2 = _generate(tmc, 50, params, monkeypatch, "gpu", **kwargs)
    _assert_same(h1, h2, "host replay")
    _assert_same(g1, g2, "gpu replay")
    _assert_same(h1, g1, "host vs gpu replay")


def test_seed_none_continuation_parity(monkeypatch):
    """seed=None 续传：source RNG 状态与自增 accept seed 在两条路径一致。"""
    params = _params("simple.yml")
    host_tmc = _toymc("simple.yml")
    gpu_tmc = _toymc("simple.yml")
    for step, seed in enumerate((21, None, None)):
        h = _generate(
            host_tmc, 30, params, monkeypatch, "host",
            seed=seed, mode="unweighted", batch=100,
        )
        g = _generate(
            gpu_tmc, 30, params, monkeypatch, "gpu",
            seed=seed, mode="unweighted", batch=100,
        )
        _assert_same(h, g, f"seed=None step {step}")
        assert h["stats"]["seed"] == 21 + step


@pytest.mark.parametrize("source_kind", ["genbod-weighted", "tgen"])
def test_base_weights_source_parity(source_kind, monkeypatch):
    """非平权 base_weights（genbod-weighted / tgen）在 GPU 舍选下与 host 一致。"""
    params = _params("simple.yml")
    tmc = _toymc("simple.yml", source=source_kind)
    kwargs = dict(seed=3690, mode="unweighted", batch=2000)
    host = _generate(tmc, 20, params, monkeypatch, "host", **kwargs)
    gpu = _generate(tmc, 20, params, monkeypatch, "gpu", **kwargs)
    _assert_same(host, gpu, f"base-weights[{source_kind}]")
    assert host["stats"]["base_weights"] is True
    assert host["stats"]["n_events"] == 20


def test_default_sampler_is_host(monkeypatch):
    """未设置 CTPWA_TOYMC_SAMPLER 时默认 host，不调用 GPU sampler。"""
    monkeypatch.delenv(_SAMPLER_ENV, raising=False)
    params = _params("simple.yml")
    tmc = _toymc("simple.yml")
    before = ctpwa._internal.toymcGPUSamplerDiagnostics()["n_calls"]
    res = tmc.generate(30, params, seed=909, mode="unweighted", batch=100)
    assert res["events"].size(0) == 30
    after = ctpwa._internal.toymcGPUSamplerDiagnostics()["n_calls"]
    assert after == before, "默认路径不应进入 GPU sampler"


def test_weighted_falls_back_to_host(monkeypatch):
    """weighted 始终走 host 参考路径；GPU 开关不改变输出也不调用 GPU sampler。"""
    params = _params("simple.yml")
    tmc = _toymc("simple.yml")
    before = ctpwa._internal.toymcGPUSamplerDiagnostics()["n_calls"]
    host = _generate(
        tmc, 60, params, monkeypatch, "host",
        seed=5150, mode="weighted", batch=100,
    )
    gpu = _generate(
        tmc, 60, params, monkeypatch, "gpu",
        seed=5150, mode="weighted", batch=100,
    )
    _assert_same(host, gpu, "weighted fallback")
    after = ctpwa._internal.toymcGPUSamplerDiagnostics()
    assert after["n_calls"] == before, "weighted 不应进入 GPU sampler"


def test_multiple_toymc_instances_isolated(monkeypatch):
    """多个 ToyMC 实例交替 host/GPU 调用不共享 sampler 缓冲/状态。"""
    p_simple = _params("simple.yml")
    p_ident = _params("ident4.yml")
    h1 = _toymc("simple.yml")
    h2 = _toymc("ident4.yml")
    g1 = _toymc("simple.yml")
    g2 = _toymc("ident4.yml")
    kwargs1 = dict(seed=111, mode="unweighted", batch=100)
    kwargs2 = dict(seed=222, mode="unweighted", batch=200)
    gh1 = _generate(h1, 40, p_simple, monkeypatch, "host", **kwargs1)
    gh2 = _generate(h2, 20, p_ident, monkeypatch, "host", **kwargs2)
    gg2 = _generate(g2, 20, p_ident, monkeypatch, "gpu", **kwargs2)
    gg1 = _generate(g1, 40, p_simple, monkeypatch, "gpu", **kwargs1)
    _assert_same(gh1, gg1, "multi-instance simple")
    _assert_same(gh2, gg2, "multi-instance ident4")


def test_invalid_sampler_env_raises(monkeypatch):
    """非法 CTPWA_TOYMC_SAMPLER 显式报错，不静默走 host。"""
    params = _params("simple.yml")
    tmc = _toymc("simple.yml")
    monkeypatch.setenv(_SAMPLER_ENV, "bogus")
    with pytest.raises((ValueError, RuntimeError), match="CTPWA_TOYMC_SAMPLER"):
        tmc.generate(10, params, seed=1, mode="unweighted", batch=100)


def test_analysis_generate_mc_ignores_gpu_switch(fresh_analysis, dev, monkeypatch):
    """analysis.generateMC 兼容路径始终使用 host；GPU 开关不影响它。"""
    ana = fresh_analysis("simple.yml")
    params = _params("simple.yml").to(dev)
    monkeypatch.setenv(_SAMPLER_ENV, "gpu")
    before = ctpwa._internal.toymcGPUSamplerDiagnostics()["n_calls"]
    res = ana.generateMC(20, params, seed=7, mode="unweighted", batch=200)
    assert res["events"].size(0) == 20
    after = ctpwa._internal.toymcGPUSamplerDiagnostics()["n_calls"]
    assert after == before, "analysis.generateMC 不应进入 GPU sampler"


def test_batch_plan_and_repeated_calls(monkeypatch):
    """计划只由 batch 上限/末态数决定；重复调用与不同 target 不增大计划/峰值。"""
    plan100 = ctpwa._internal.toymcBatchPlan(3, 100)
    plan200 = ctpwa._internal.toymcBatchPlan(3, 200)
    assert plan100["n_final"] == 3 and plan100["batch_cap"] == 100
    assert plan100["n_blocks"] == 1
    assert plan200["n_blocks"] == 1
    assert plan200["total_sampler_bytes"] > plan100["total_sampler_bytes"]
    region_keys = [k for k in plan100 if k.endswith("_bytes") and k != "total_sampler_bytes"]
    assert sum(plan100[k] for k in region_keys) == plan100["total_sampler_bytes"]

    params = _params("simple.yml")
    tmc = _toymc("simple.yml")
    monkeypatch.setenv(_SAMPLER_ENV, "gpu")
    r_small = tmc.generate(50, params, seed=31, mode="unweighted", batch=100)
    d_small = ctpwa._internal.toymcGPUSamplerDiagnostics()
    r_large = tmc.generate(200, params, seed=31, mode="unweighted", batch=100)
    d_large = ctpwa._internal.toymcGPUSamplerDiagnostics()
    assert d_small["plan_bytes"] == plan100["total_sampler_bytes"]
    assert d_large["plan_bytes"] == plan100["total_sampler_bytes"]
    assert d_small["peak_sampler_bytes"] == plan100["total_sampler_bytes"]
    assert d_large["peak_sampler_bytes"] == plan100["total_sampler_bytes"]
    assert d_small["last_total_candidates"] == r_small["stats"]["n_flat"]
    assert d_large["last_total_candidates"] == r_large["stats"]["n_flat"]
    assert d_large["last_accepted"] >= 200
    assert d_large["n_calls"] == d_small["n_calls"] + 1
