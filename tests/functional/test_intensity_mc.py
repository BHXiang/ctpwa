"""功能层（functional）：getIntensity 与 generateMC 的后端通用合同。

这些用例在 CPU 与 CUDA 后端都运行（用 ``dev`` fixture；CPU 较慢但不是 GPU-only）。

覆盖：
  * ``getIntensity`` 与 ``writeResult(saved_weight.totalweight)`` 逐事件应同比例，
    含改变 θ 后的同比例；
  * ``getIntensity`` 使用局部 AmpCalc：不改变 NLL，重复调用不累积原生/显存分配；
  * ``generateMC`` 的 unweighted/weighted/max_trials/seed 复现语义与守恒/质量壳。

所需环境：后端通用（``dev``）；读 ROOT 需 uproot（缺失自动 skip）；输出写
``tmp_path``。``getIntensity`` 隔离用例在 CPU 上用 ``_alloc_ledger`` 检查原生
分配不累积 → 该用例标 ``internal``。

``generateMC`` 的统计分布比较与 ``writeMC`` roundtrip 在
``tests/scenarios/test_toymc_process.py``。
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from support.ledger import alloc_ledger, ledger_disable, ledger_reset
from support.params import make_params
from support.paths import DATA_DIR


def _nominal_params(ana, dev):
    return make_params(ana, dev)


def _read_phsp(n=None):
    raw = np.loadtxt(DATA_DIR / "test_phsp.dat")
    ev = torch.from_numpy(raw.reshape(-1, 3, 4)).double()
    return ev if n is None else ev[:n]


def _ratio_spread(a, b):
    r = a / b
    return float(np.ptp(r) / np.mean(r))


def test_get_intensity_matches_write_result(fresh_analysis, dev, tmp_path):
    """getIntensity / writeResult(totalweight) 逐事件应为常数比。"""
    uproot = pytest.importorskip("uproot")
    ana = fresh_analysis("simple")
    params = _nominal_params(ana, dev)
    mom = _read_phsp()

    I = ana.getIntensity(mom, params)
    assert I.shape == (mom.size(0),)
    assert torch.isfinite(I).all()
    assert I.min() > 0

    out = tmp_path / "wr.root"
    ana.writeResult(params, str(out), 1)

    with uproot.open(str(out)) as f:
        tw = np.asarray(
            f["saved_weight"]["totalweight"].array(), dtype=np.float64
        )
    assert tw.shape == (mom.size(0),)
    assert _ratio_spread(I.numpy(), tw) < 1e-8


def test_get_intensity_theta_dependence(fresh_analysis, dev, tmp_path):
    """theta 改变后，getIntensity 仍与 writeResult 的 totalweight 同比例。"""
    uproot = pytest.importorskip("uproot")
    ana = fresh_analysis("simple")
    params = _nominal_params(ana, dev).clone()
    nv = ana.getNVector()
    nt = ana.getNFreeTheta()
    if nt:
        bounds = ana.getFreeResParams()  # [3, n]
        lower = bounds[1].to(device=dev, dtype=torch.float64)
        upper = bounds[2].to(device=dev, dtype=torch.float64)
        params[2 * nv :] = torch.clamp(
            params[2 * nv :] + 0.05 * (upper - lower), lower, upper
        )

    mom = _read_phsp(2000)
    I = ana.getIntensity(mom, params)

    out = tmp_path / "wr_theta.root"
    ana.writeResult(params, str(out), 1)

    with uproot.open(str(out)) as f:
        tw = np.asarray(
            f["saved_weight"]["totalweight"].array(), dtype=np.float64
        )[: mom.size(0)]
    assert _ratio_spread(I.numpy(), tw) < 1e-8


@pytest.mark.internal
def test_get_intensity_isolated(fresh_analysis, dev):
    """getIntensity 用局部 AmpCalc，不应改变 NLL，也不应泄漏显存/原生分配。"""
    ana = fresh_analysis("simple")
    params = _nominal_params(ana, dev)
    mom = _read_phsp(3000)

    nll0 = float(ana.getNLL(params))
    if dev.type == "cuda":
        free0 = torch.cuda.mem_get_info()[0]
        for _ in range(4):
            I = ana.getIntensity(mom, params)
            assert torch.isfinite(I).all()
        free1 = torch.cuda.mem_get_info()[0]
        # 4 次调用的临时表应全部释放；允许 allocator 的少量缓存波动
        assert free0 - free1 < 128 * 1024 * 1024
    else:
        # CPU 构建无显存可查：用 AllocLedger 独立观测 ctpwa 原生分配。
        # 连续两次调用后 live 稳定（不累积=无泄漏），峰值有界。
        ledger_reset()
        try:
            for _ in range(2):
                I = ana.getIntensity(mom, params)
                assert torch.isfinite(I).all()
            s2 = alloc_ledger()
            for _ in range(2):
                I = ana.getIntensity(mom, params)
                assert torch.isfinite(I).all()
            s4 = alloc_ledger()
        finally:
            ledger_disable()
        assert s4["live_count"] == s2["live_count"], (
            "重复 getIntensity 后原生存活分配数增长（泄漏）: "
            f"call2={s2['live_count']} call4={s4['live_count']}"
        )
        assert s4["live_bytes"] == s2["live_bytes"], (
            "重复 getIntensity 后原生存活字节变化（泄漏/未释放）: "
            f"call2={s2['live_bytes']} call4={s4['live_bytes']}"
        )
        assert s4["peak_live_bytes"] <= 16 * 1024 * 1024, (
            "getIntensity 重复调用原生峰值异常: "
            f"peak={s4['peak_live_bytes']} (上限 16 MiB)"
        )
    nll1 = float(ana.getNLL(params))

    assert nll1 == pytest.approx(nll0, rel=0, abs=1e-9)


def test_generate_mc_unweighted(fresh_analysis, dev):
    ana = fresh_analysis("simple")
    params = _nominal_params(ana, dev)
    n = 2000
    res = ana.generateMC(n, params, seed=42, mode="unweighted", batch=10000)

    ev = res["events"]
    w = res["weights"]
    st = res["stats"]
    assert ev.shape == (n, 3, 4)
    assert ev.dtype == torch.float64 and ev.device.type == "cpu"
    assert w.numel() == 0
    assert st["truncated"] is False
    assert st["n_accepted"] == n
    assert st["acceptance"] > 0
    assert st["max_weight"] > 0

    # 四动量守恒 + 质量壳
    E = ev[..., 0]
    p = ev[..., 1:]
    torch.testing.assert_close(
        E.sum(dim=1), torch.full_like(E.sum(dim=1), 3.0969), atol=1e-9, rtol=0
    )
    assert p.sum(dim=1).abs().max().item() < 1e-9
    masses = torch.tensor([0.4937, 0.4937, 0.5478], dtype=torch.float64)
    m2 = E**2 - (p**2).sum(dim=-1)
    torch.testing.assert_close(m2, (masses**2).expand_as(m2), atol=1e-8, rtol=0)

    # 接受的事例必须满足 u*Imax < I（这里只检查 I <= Imax 的必要条件）
    I = ana.getIntensity(ev, params)
    assert I.max().item() <= st["max_weight"] * (1.0 + 1e-9)


def test_generate_mc_weighted(fresh_analysis, dev):
    ana = fresh_analysis("simple")
    params = _nominal_params(ana, dev)
    n = 3000
    res = ana.generateMC(n, params, seed=7, mode="weighted", batch=2000)
    ev, w, st = res["events"], res["weights"], res["stats"]
    assert ev.shape == (n, 3, 4)
    assert w.shape == (n,)
    assert torch.isfinite(w).all() and w.min() > 0
    assert st["n_flat"] == n
    assert st["acceptance"] == pytest.approx(1.0)
    assert st["max_weight"] == pytest.approx(float(w.max()), rel=1e-12)


def test_generate_mc_seed_reproducible(fresh_analysis, dev):
    ana = fresh_analysis("simple")
    params = _nominal_params(ana, dev)
    a = ana.generateMC(300, params, seed=11, mode="unweighted", batch=3000)
    b = ana.generateMC(300, params, seed=11, mode="unweighted", batch=3000)
    assert torch.equal(a["events"], b["events"])
    assert a["stats"]["max_weight"] == b["stats"]["max_weight"]


def test_generate_mc_max_trials(fresh_analysis, dev):
    ana = fresh_analysis("simple")
    params = _nominal_params(ana, dev)
    res = ana.generateMC(
        10_000, params, seed=3, mode="unweighted", batch=100, max_trials=200
    )
    assert res["stats"]["truncated"] is True
    assert res["events"].size(0) < 10_000
    assert res["stats"]["n_flat"] <= 200
