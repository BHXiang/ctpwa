"""Phase 2C 复审阻断验收：CPU 真实 AllocLedger 独立分配审计。

背景（turn 12 复审 / task-37）：仅信任 MemoryLedger 自报字段不足，需要**独立观测**
真实设备分配（峰值字节、瞬时释放、分配次数）。CPU 后端上所有 DevBuffer /
MultiGpuStorage / 裸 cudaMalloc（CPU shim）都经 `ctpwa::alloc`/`dealloc`，由
`ctpwa.analysis._alloc_ledger(True)` 逐指针记账 `live_bytes` / `peak_live_bytes` /
`total_allocs`；因此可直接对照 FitExecutionPlan 预算：

  a) init：真实峰值 <= plan.totalBytes；release 后 live_count/live_bytes == 0；
  b) 重复 getHessian（warm 后 reset）：连续两次调用后 live_count/live_bytes 稳定
     （不累积=无泄漏）；peak <= planned hessian_transient；alloc 次数有界；
  c) 重复 getFitFractions（eff2，warm 后 reset）：连续两次调用后 live
     稳定（不累积）；峰值 <= batch_a + scan_workspace + scan_runtime_cache；
     alloc 次数显著低于旧 getAmps（每 block/GPU/次 5 次 malloc/free）并设有界；
     scan/batch 峰值入账 <= 计划；
  d) batch API：warm 小批后 reset，getIntensity(20000)（cap=10000 分块）：
     peak <= planned batch_api_cache；调用后 live 为持久 batch_ctx 缓冲（>0），
     release 后 0；batch_api_cache ledger actual 入账 <= 计划；
  e) 大 aux + 尾批（custom_p17 + phsp_truth，TRUTH_BATCH=777）：重复
     getFitFractions 后 live 0、peak <= batch_a + scan_workspace、alloc 有界。

约束：
  * 仅 CPU 后端跑：CPU 台账是**真实**分配观测（posix_memalign/free）；CUDA 默认
    构建不跟踪 cudaMalloc（需 CTPWA_ALLOC_LEDGER=1 构建），因此模块级 skip。
  * torch 张量不走 `ctpwa::alloc`（不计入台账）：所以 getHessian 返回的 H、
    getFitFractions 返回的 ff、getIntensity 返回的 I 不占台账；独立峰值只反映
    CTPWA 自己的设备缓冲。
  * 每次“warm 后 reset”测的是窗口内的**新分配**；warm 建立的持久缓存（SL 表/
    ampcalc cache/workspace）在 reset 前分配、之后变为“重置前分配”，其后续释放
    被台账安全忽略（不产生负值）。由于现有实现里 computeSLAmps /
    invalidateBatchCaches / precomputeJacobian 等会在每次调用中 free+realloc
    持久缓冲（属既有行为、非泄漏），窗口内第一次调用后 live_count/live_bytes
    可能 >0；因此泄漏判据用“连续两次调用后 live 稳定（不累积）”，并配以
    peak_live_bytes 上界与 total_allocs 有界；release() 后仍要求 live 归零。
    （getAmps 瞬态分配回归由 total_allocs / peak 上界与静态收口共同捕获。）
  * 实测值/上界（CPU double .so, 1 GPU）写在各 `*_ALLOC_MAX` 常量旁，仅作有界性
    回归；如后续模型/配置变化导致超界，先核对是否新增了未入计划的分配。

CPU 运行：PYTHONPATH=.. CTPWA_QUIET=1 pytest tests/test_p2c_allocation_audit.py
GPU 门禁：模块 skip（见下方 reason）。
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

import ctpwa
from conftest import CONFIGS_DIR, TESTS_DIR, make_params

pytestmark = pytest.mark.skipif(
    ctpwa.backend() != "cpu",
    reason=(
        "CPU AllocLedger 为真实分配台账（ctpwa::alloc 全经记账）；"
        "CUDA 默认构建不跟踪 cudaMalloc（需 CTPWA_ALLOC_LEDGER=1 构建）"
    ),
)

DEV = torch.device("cpu")
_PLAN_ENV_VARS = (
    "CTPWA_WR_BATCH",
    "CTPWA_TRUTH_BATCH",
    "CTPWA_KEEP_SLAMP",
    "CTPWA_NO_PROP6",
    "CTPWA_NO_KIN",
    "CTPWA_NO_STATIC",
    "CTPWA_SL_BATCH_MB",
    "CTPWA_JIT",
    "CTPWA_NO_JIT",
    "CTPWA_UH_CHUNK",
    "CTPWA_HESS_CHUNK",
    "CTPWA_HESS_FAST",
    "CTPWA_WR_NO_ERR",
    "CTPWA_WR_NO_INTEGRALS",
    "CTPWA_SKIP_MEM_CHECK",
)

# 实测分配次数上界（CPU double .so, 1 GPU；每次 warm 后 reset 再测）。数值来自
# 本次复审实测并留 ~1.5–2× 余量；旧 getAmps 实现会为每个 block/GPU/次额外 5 次
# malloc/free（eff2 2 blocks ⇒ +10 次/批，大 aux 下更显著）。
# 峰值上界余量：实测（build7 CPU double .so, 1 GPU, eff2）均在计划 region 之和内，
# 故 slack=0：
#   * init peak=16,999,980 <= plan.totalBytes=75,059,080；
#   * getHessian peak=3,440,128 <= hessian_transient=3,445,008；
#   * getFitFractions peak=15,840,216 <= batch_a+scan_workspace+scan_runtime_cache
#     = 960,000+1,520,032+19,841,588 = 22,321,620；
#   * getIntensity(20000) peak=14,480,184 <= batch_api_cache=20,882,100
#     （ledger actual=18,697,096）；
#   * custom_p17 tail777 peak=1,156,496 <= 480,000+80,944+17,576,248=18,137,192。
EFF2_HESSIAN_PEAK_SLACK = 0
FF_PEAK_SLACK = 0

# 实测分配次数上界（build7 CPU double .so, 1 GPU；warm 后 reset，单次调用窗口，
# call1/call2 各一次）。含既有“每次调用 free+realloc 持久缓冲”的分配（如
# computeSLAmps 的 SL/aux 表、invalidateBatchCaches 的 dF/prop6/dT/kin/static、
# precomputeJacobian 的 6 个 Jacobian 小缓冲），因此不是 0、也不是旧 getAmps
# 的 5 次/block/批，而是可复现的有界值：
#   * getHessian:              实测 allocs=(67,67)，live=(6,96B)（6 Jacobian 缓冲）；
#   * getFitFractions (eff2):  实测 allocs=(55,55)，live=(11,5,280,160B)
#                              ——旧实现实测 63 次（getAmps 每 block×5×批）；上界 58<63；
#   * getIntensity(20000):     实测 allocs=(36,34)，live=(13,6,320,160B)；
#   * custom_p17 tail777:      实测 allocs=(419,419)（13 批×既有持久重分配；
#                              旧 getAmps 按每批 +5 → ~484）；上界 450；
#                              live=(7,367,904B)。
EFF2_HESSIAN_ALLOC_MAX = 80    # 实测 67/67
EFF2_FF_ALLOC_MAX = 58         # 实测 55/55；旧 63 → 上界 58（+3）且 <63
EFF2_BATCH_API_ALLOC_MAX = 48  # 实测 36/34（N=20000 分 2 块）
CUSTOM_P17_FF_ALLOC_MAX = 450  # 实测 419/419；旧 getAmps 约 +65 → ~484

_LEDGER_KEYS = (
    "enabled",
    "live_count",
    "live_bytes",
    "peak_live_bytes",
    "alloc_bytes",
    "total_allocs",
    "total_frees",
)


@pytest.fixture(autouse=True)
def _clean_env_and_ledger(monkeypatch):
    """清计划相关 env；测试前关闭台账（避免其它模块遗留 enabled）；测试后关闭。"""
    for var in _PLAN_ENV_VARS:
        monkeypatch.delenv(var, raising=False)
    ctpwa.analysis._alloc_ledger(False)
    try:
        yield
    finally:
        ctpwa.analysis._alloc_ledger(False)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _ledger(enable=None):
    """查询/开关台账并校验新增字段存在。enable=True 会先 reset（见 main.cu 绑定）。"""
    snap = ctpwa.analysis._alloc_ledger(enable)
    for k in _LEDGER_KEYS:
        assert k in snap, f"_alloc_ledger 快照缺少字段 {k!r}"
    return snap


def _region(plan, g, name):
    for r in plan["perGpu"][g]["regions"]:
        if r["name"] == name:
            return r
    raise AssertionError(f"plan 缺少 region {name} (gpu {g})")


def _sum_region(plan, name):
    """该 region 在所有 GPU 上的计划字节之和（独立峰值是跨卡存活总和）。"""
    return sum(
        _region(plan, g, name)["bytes"] for g in range(plan["nGpus"])
    )


def _row_map(ana):
    ledger = ana._memory_ledger()
    assert ledger["verified"] is True
    return {(r["device"], r["region"]): r for r in ledger["rows"]}, ledger


def _phsp_events(n):
    arr = np.loadtxt(TESTS_DIR / "data" / "test_phsp.dat")
    ev = torch.from_numpy(np.asarray(arr, dtype=np.float64)).reshape(-1, 3, 4)
    if n > ev.shape[0]:
        reps = (n + ev.shape[0] - 1) // ev.shape[0]
        ev = ev.repeat(reps, 1, 1)
    return ev[:n].contiguous()


def _coupling(ana, params):
    n = ana.getNVector()
    p = params.detach().cpu()
    return torch.complex(p[:n], p[n : 2 * n]).contiguous()


def _write_config_with_truth(tmp_path, base_name, out_name):
    base = (CONFIGS_DIR / base_name).read_text(encoding="utf-8")
    line = '  phsp: [dat, "./data/test_phsp.dat"]'
    assert line in base
    cfg = base.replace(
        line, line + '\n  phsp_truth: [dat, "./data/test_phsp.dat"]', 1
    )
    p = tmp_path / out_name
    p.write_text(cfg, encoding="utf-8")
    return p


# ---------------------------------------------------------------------------
# a) init：真实峰值 <= plan.totalBytes；release 清理干净
# ---------------------------------------------------------------------------
def test_init_real_peak_within_plan_and_release_clean():
    s0 = _ledger(True)  # reset + enable（必须在分析构造前）
    assert s0["enabled"] is True
    assert s0["live_count"] == 0 and s0["live_bytes"] == 0
    assert s0["peak_live_bytes"] == 0

    ana = ctpwa.analysis(str(CONFIGS_DIR / "eff2.yml"))
    try:
        plan = ana._fit_plan()
        rows, ledger = _row_map(ana)
        assert len(ledger["rows"]) == 19 * plan["nGpus"]
        snap = _ledger()
        assert snap["live_count"] > 0, "台账未记录到任何真实分配（CPU ledger 未生效？）"
        assert snap["live_bytes"] > 0
        assert snap["peak_live_bytes"] >= snap["live_bytes"]
        assert snap["peak_live_bytes"] <= plan["totalBytes"], (
            "init 真实峰值超过计划总预算: "
            f"peak_live_bytes={snap['peak_live_bytes']} plan.totalBytes={plan['totalBytes']}"
        )
        # 独立观测与账本 resident_a 一致方向：真实常驻 A 已分配（>0）。
        assert rows[(0, "resident_a")]["actual"] > 0
        print(
            f"[audit] init eff2: peak_live_bytes={snap['peak_live_bytes']} "
            f"live_bytes={snap['live_bytes']} live_count={snap['live_count']} "
            f"plan.totalBytes={plan['totalBytes']} total_allocs={snap['total_allocs']}"
        )
    finally:
        ana.release()

    snap_rel = _ledger()
    assert snap_rel["live_count"] == 0, (
        f"analysis.release() 后仍有 {snap_rel['live_count']} 个存活分配"
    )
    assert snap_rel["live_bytes"] == 0, (
        f"analysis.release() 后仍有 {snap_rel['live_bytes']} B 存活"
    )


# ---------------------------------------------------------------------------
# b) 重复 getHessian：peak <= hessian_transient；调用后 live 0
# ---------------------------------------------------------------------------
def test_get_hessian_real_transient_peak_and_no_leak():
    ana = ctpwa.analysis(str(CONFIGS_DIR / "eff2.yml"))
    try:
        p = make_params(ana, DEV)
        ana.getHessian(p)  # warm：建立 hessian_workspace / nll_ws / 派生缓存
        plan = ana._fit_plan()
        planned = _sum_region(plan, "hessian_transient")
        bound = planned + EFF2_HESSIAN_PEAK_SLACK

        _ledger(True)  # reset：此后只统计窗口内的新分配
        H1 = ana.getHessian(p)
        s1 = _ledger()
        H2 = ana.getHessian(p)
        s2 = _ledger()
        assert tuple(H1.shape) == (ana.getNParams(), ana.getNParams())
        assert tuple(H2.shape) == (ana.getNParams(), ana.getNParams())
        assert s1["peak_live_bytes"] > 0, "getHessian 未产生任何真实设备分配？"
        # 连续两次调用：live 集合稳定（不累积=无泄漏）。现有实现里
        # Parameters::precomputeJacobian 每次 free+realloc 6 个持久 Jacobian 缓冲，
        # 因此窗口后可能仍有少量已知持久项 live；若泄漏，第二次调用会继续累积。
        assert s2["live_count"] == s1["live_count"], (
            "重复 getHessian 后存活分配数增长（泄漏）: "
            f"call1={s1['live_count']} call2={s2['live_count']}"
        )
        assert s2["live_bytes"] == s1["live_bytes"], (
            "重复 getHessian 后存活字节变化（泄漏/未释放）: "
            f"call1={s1['live_bytes']} call2={s2['live_bytes']}"
        )
        assert s2["peak_live_bytes"] <= bound, (
            "getHessian 真实瞬态峰值超过 hessian_transient 计划: "
            f"peak={s2['peak_live_bytes']} bound={bound} "
            f"(planned={planned}, slack={EFF2_HESSIAN_PEAK_SLACK})"
        )
        allocs1 = s1["total_allocs"]
        allocs2 = s2["total_allocs"] - s1["total_allocs"]
        assert allocs1 <= EFF2_HESSIAN_ALLOC_MAX and allocs2 <= EFF2_HESSIAN_ALLOC_MAX, (
            "getHessian alloc 次数异常: "
            f"call1={allocs1} call2={allocs2} (上限 {EFF2_HESSIAN_ALLOC_MAX})"
        )
        rows, ledger = _row_map(ana)
        assert len(ledger["rows"]) == 19 * plan["nGpus"]
        assert rows[(0, "hessian_transient")]["actual"] > 0
        assert rows[(0, "hessian_transient")]["actual"] <= planned
        print(
            f"[audit] getHessian eff2: peak_live_bytes={s2['peak_live_bytes']} "
            f"planned_hessian_transient={planned} "
            f"allocs=({allocs1},{allocs2}) live=({s1['live_count']},{s1['live_bytes']})"
        )
    finally:
        ana.release()


# ---------------------------------------------------------------------------
# c) 重复 getFitFractions：两次调用 live 稳定；peak<=batch_a+scan_workspace+scan_runtime_cache
# ---------------------------------------------------------------------------
def test_get_fit_fractions_real_peak_and_alloc_count_bounded():
    ana = ctpwa.analysis(str(CONFIGS_DIR / "eff2.yml"))
    try:
        p = make_params(ana, DEV)
        cpl = _coupling(ana, p)
        H = torch.eye(ana.getNParams(), dtype=torch.float64) * 100.0
        ana.getFitFractions(cpl, H)  # warm：建立唯一 scan context + offset/mapping caches
        plan = ana._fit_plan()
        planned_ba = _sum_region(plan, "batch_a")
        planned_sw = _sum_region(plan, "scan_workspace")
        planned_sc = _sum_region(plan, "scan_runtime_cache")
        bound = planned_ba + planned_sw + planned_sc + FF_PEAK_SLACK

        _ledger(True)  # reset
        ff1 = ana.getFitFractions(cpl, H)
        s1 = _ledger()
        ff2 = ana.getFitFractions(cpl, H)
        s2 = _ledger()
        assert ff1.numel() > 0 and torch.isfinite(ff1).all()
        assert ff2.numel() > 0 and torch.isfinite(ff2).all()
        assert s1["peak_live_bytes"] > 0
        # 既有实现里 computeSLAmps/invalidateBatchCaches 每次调用会 free+realloc 持久表；
        # 泄漏判据 = 连续两次调用后 live_count/live_bytes 稳定（不累积）。
        assert s2["live_count"] == s1["live_count"], (
            "重复 getFitFractions 后存活分配数增长（泄漏）: "
            f"call1={s1['live_count']} call2={s2['live_count']}"
        )
        assert s2["live_bytes"] == s1["live_bytes"], (
            "重复 getFitFractions 后存活字节变化（泄漏/未释放）: "
            f"call1={s1['live_bytes']} call2={s2['live_bytes']}"
        )
        # 峰值上界：scan 上下文在窗口内会重建 SL 表/aux/scratch/ampcalc cache，
        # 故独立峰值上界取 batch_a + scan_workspace + scan_runtime_cache（计划三者之和）。
        assert s2["peak_live_bytes"] <= bound, (
            "getFitFractions 真实峰值超过 batch_a+scan_workspace+scan_runtime_cache: "
            f"peak={s2['peak_live_bytes']} bound={bound} "
            f"(ba={planned_ba}, sw={planned_sw}, sc={planned_sc})"
        )
        allocs1 = s1["total_allocs"]
        allocs2 = s2["total_allocs"] - s1["total_allocs"]
        assert allocs1 <= EFF2_FF_ALLOC_MAX and allocs2 <= EFF2_FF_ALLOC_MAX, (
            "getFitFractions alloc 次数异常（旧 getAmps 每 block/GPU 每次 +5）："
            f"call1={allocs1} call2={allocs2} (上限 {EFF2_FF_ALLOC_MAX})"
        )
        rows, ledger = _row_map(ana)
        assert len(ledger["rows"]) == 19 * plan["nGpus"]
        assert 0 < rows[(0, "scan_workspace")]["actual"] <= planned_sw
        assert 0 < rows[(0, "batch_a")]["actual"] <= planned_ba
        assert 0 < rows[(0, "scan_runtime_cache")]["actual"] <= planned_sc
        print(
            f"[audit] getFitFractions eff2: peak_live_bytes={s2['peak_live_bytes']} "
            f"bound={bound} (ba={planned_ba}, sw={planned_sw}, sc={planned_sc}) "
            f"allocs=({allocs1},{allocs2}) live=({s1['live_count']},{s1['live_bytes']}) "
            f"ledger_scan_ws={rows[(0, 'scan_workspace')]['actual']} "
            f"ledger_batch_a={rows[(0, 'batch_a')]['actual']}"
        )
    finally:
        ana.release()


# ---------------------------------------------------------------------------
# d) batch API：warm 小批后 reset，getIntensity(20000) peak <= batch_api_cache
# ---------------------------------------------------------------------------
def test_get_intensity_batch_api_real_peak_and_ledger():
    ana = ctpwa.analysis(str(CONFIGS_DIR / "eff2.yml"))
    try:
        p = make_params(ana, DEV)
        ev = _phsp_events(20000)
        # warm 小批创建 batch API 上下文与 offset/mapping 持久缓存。
        ana.getIntensity(ev[:64], p)
        plan = ana._fit_plan()
        planned = _sum_region(plan, "batch_api_cache")

        _ledger(True)  # reset：测量 N=20000 分块（cap=10000）的扩容/瞬时分配
        I1 = ana.getIntensity(ev, p)
        s1 = _ledger()
        I2 = ana.getIntensity(ev, p)
        s2 = _ledger()
        assert tuple(I1.shape) == (20000,) and torch.isfinite(I1).all()
        assert tuple(I2.shape) == (20000,) and torch.isfinite(I2).all()
        assert s1["peak_live_bytes"] > 0, (
            "batch API 扩容调用未产生真实分配（cap/分块未生效？）"
        )
        assert s2["peak_live_bytes"] <= planned, (
            "batch API 真实峰值超过 batch_api_cache 计划: "
            f"peak={s2['peak_live_bytes']} planned={planned}"
        )
        # 连续两次 N=20000：live 稳定（首调用扩容为持久容量；第二次复用或等量重建，
        # 不应继续累积）。
        assert s2["live_count"] == s1["live_count"] and s2["live_bytes"] == s1["live_bytes"], (
            "重复 getIntensity(20000) 后 live 增长: "
            f"live1=({s1['live_count']},{s1['live_bytes']}) "
            f"live2=({s2['live_count']},{s2['live_bytes']})"
        )
        allocs1 = s1["total_allocs"]
        allocs2 = s2["total_allocs"] - s1["total_allocs"]
        assert allocs1 <= EFF2_BATCH_API_ALLOC_MAX and allocs2 <= EFF2_BATCH_API_ALLOC_MAX, (
            f"batch API alloc 次数异常: allocs=({allocs1},{allocs2}) "
            f"(上限 {EFF2_BATCH_API_ALLOC_MAX})"
        )
        rows, ledger = _row_map(ana)
        assert len(ledger["rows"]) == 19 * plan["nGpus"]
        ba = rows[(0, "batch_api_cache")]
        assert ba["recorded"] is True and 0 < ba["actual"] <= planned
        # 独立峰值与账本同方向；账本 actual 含 batch_ctx 全量持久/容量峰值 + 本次增量。
        assert s2["peak_live_bytes"] <= ba["actual"], (
            "独立峰值应不超过 batch_api_cache 账本实际值: "
            f"independent={s2['peak_live_bytes']} ledger_actual={ba['actual']}"
        )
        print(
            f"[audit] getIntensity(20000) eff2: peak_live_bytes={s2['peak_live_bytes']} "
            f"ledger_batch_api_cache={ba['actual']} planned={planned} "
            f"allocs=({allocs1},{allocs2}) live=({s1['live_count']},{s1['live_bytes']})"
        )
    finally:
        ana.release()

    snap_rel = _ledger()
    assert snap_rel["live_count"] == 0 and snap_rel["live_bytes"] == 0, (
        "batch API 分析 release 后仍有存活分配: "
        f"live_count={snap_rel['live_count']} live_bytes={snap_rel['live_bytes']}"
    )


# ---------------------------------------------------------------------------
# e) 大 aux + 尾批：custom_p17 + phsp_truth, TRUTH_BATCH=777
# ---------------------------------------------------------------------------
def test_large_aux_tail_scan_real_peak_and_no_leak(monkeypatch, tmp_path):
    monkeypatch.setenv("CTPWA_TRUTH_BATCH", "777")
    cfg = _write_config_with_truth(
        tmp_path, "custom_p17.yml", "custom_p17_truth.yml"
    )
    ana = ctpwa.analysis(str(cfg))
    try:
        p = make_params(ana, DEV)
        cpl = _coupling(ana, p)
        H = torch.eye(ana.getNParams(), dtype=torch.float64) * 100.0
        ana.getFitFractions(cpl, H)  # warm：建立 scan context + 大 aux 持久缓存
        plan = ana._fit_plan()
        assert plan["batchScanEvents"] == 777
        planned_ba = _sum_region(plan, "batch_a")
        planned_sw = _sum_region(plan, "scan_workspace")
        planned_sc = _sum_region(plan, "scan_runtime_cache")
        bound = planned_ba + planned_sw + planned_sc + FF_PEAK_SLACK

        _ledger(True)
        ff1 = ana.getFitFractions(cpl, H)
        s1 = _ledger()
        ff2 = ana.getFitFractions(cpl, H)
        s2 = _ledger()
        assert ff1.numel() > 0 and torch.isfinite(ff1).all()
        assert ff2.numel() > 0 and torch.isfinite(ff2).all()
        assert s1["peak_live_bytes"] > 0
        assert s2["live_count"] == s1["live_count"] and s2["live_bytes"] == s1["live_bytes"], (
            "大 aux 尾批重复 getFitFractions 后 live 增长: "
            f"live1=({s1['live_count']},{s1['live_bytes']}) "
            f"live2=({s2['live_count']},{s2['live_bytes']})"
        )
        assert s2["peak_live_bytes"] <= bound, (
            "大 aux 尾批真实峰值超过计划三项之和: "
            f"peak={s2['peak_live_bytes']} bound={bound} "
            f"(ba={planned_ba}, sw={planned_sw}, sc={planned_sc})"
        )
        allocs1 = s1["total_allocs"]
        allocs2 = s2["total_allocs"] - s1["total_allocs"]
        assert allocs1 <= CUSTOM_P17_FF_ALLOC_MAX and allocs2 <= CUSTOM_P17_FF_ALLOC_MAX, (
            "大 aux 尾批 alloc 次数异常（旧 getAmps 每 block×5×批）："
            f"allocs=({allocs1},{allocs2}) (上限 {CUSTOM_P17_FF_ALLOC_MAX})"
        )
        rows, ledger = _row_map(ana)
        assert len(ledger["rows"]) == 19 * plan["nGpus"]
        assert 0 < rows[(0, "scan_workspace")]["actual"] <= planned_sw
        assert 0 < rows[(0, "scan_runtime_cache")]["actual"] <= planned_sc
        assert rows[(0, "batch_a")]["actual"] <= planned_ba
        print(
            f"[audit] custom_p17 tail777: peak_live_bytes={s2['peak_live_bytes']} "
            f"bound={bound} (ba={planned_ba}, sw={planned_sw}, sc={planned_sc}) "
            f"allocs=({allocs1},{allocs2}) live=({s1['live_count']},{s1['live_bytes']}) "
            f"runtime_cache_plan={plan['perGpu'][0]['runtimeCacheBytes']}"
        )
    finally:
        ana.release()

    snap_rel = _ledger()
    assert snap_rel["live_count"] == 0 and snap_rel["live_bytes"] == 0


# ---------------------------------------------------------------------------
# f) RuntimeContext 构造中途异常：构造作用域 guard 必须释放 AmpCalc 持久缓冲
# ---------------------------------------------------------------------------
def test_runtime_context_construction_failure_releases_ampcalc(monkeypatch):
    """构造中途抛异常时 C++ 不会调用 RuntimeContext 析构函数；guard 必须显式
    release amp_calc 的持久设备缓冲，不能把已 addBlock 的 metadata/aux 泄漏。

    `CTPWA_TEST_FAIL_RUNTIME_CTX` 是只用于故障注入的测试钩子（在 block 注册与
    var_equal 应用之后、最终校验之前抛异常）；正常路径不设置该变量。
    """
    info = ctpwa.decayinfo(str(CONFIGS_DIR / "simple.yml"))

    monkeypatch.setenv("CTPWA_TEST_FAIL_RUNTIME_CTX", "after_blocks")
    _ledger(True)
    try:
        with pytest.raises(RuntimeError, match="injected construction failure"):
            ctpwa._internal.RuntimeBuilder(info).makeEvaluator()
        failed = _ledger()
        assert failed["peak_live_bytes"] > 0, (
            "故障注入应发生在已分配设备缓冲之后（否则未覆盖构造异常释放路径）"
        )
        assert failed["live_count"] == 0 and failed["live_bytes"] == 0, (
            "RuntimeContext 构造异常后仍有存活分配: "
            f"live_count={failed['live_count']} live_bytes={failed['live_bytes']}"
        )
    finally:
        monkeypatch.delenv("CTPWA_TEST_FAIL_RUNTIME_CTX", raising=False)

    # 正常构造路径不受 guard/hook 影响：可创建 evaluator、求值，并正常释放。
    _ledger(True)
    try:
        ev = ctpwa._internal.RuntimeBuilder(info).makeEvaluator()
        p = torch.zeros(ev.nVector() * 2 + ev.nTheta(), dtype=torch.float64)
        p[0] = 1.0
        mom = torch.zeros((2, 3, 4), dtype=torch.float64)
        mom[:, :, 0] = 1.0  # 构造任意（非物理）四动量仅验证调用/释放路径
        with torch.no_grad():
            _ = ev.intensity(mom, p)
        del ev
        ok = _ledger()
        assert ok["live_count"] == 0 and ok["live_bytes"] == 0, (
            "正常 evaluator 释放后仍有存活分配: "
            f"live_count={ok['live_count']} live_bytes={ok['live_bytes']}"
        )
    finally:
        _ledger(False)
