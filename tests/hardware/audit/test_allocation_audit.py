"""硬件/审计门禁（hardware/audit/internal）：大 aux + 尾批 CPU 真实 AllocLedger 重审计。

迁移自 ``tests/test_p2c_allocation_audit.py::test_large_aux_tail_scan_real_peak_and_no_leak``
（guide §6.2.3 / §7.2：大 aux、尾批属于重审计，留 ``hardware/audit/``；同一文件的
快速 CPU 分配次数/live bytes/异常释放用例已由 WRITE-MC 任务迁入
``tests/functional/test_allocation_ledger.py``，本文件不重复）。

覆盖：
  * ``custom_p17``（17 参数大 aux 字节码）+ ``phsp_truth`` + ``CTPWA_TRUTH_BATCH=777``
    （尾批/非整倍批扫描）：重复 ``getFitFractions`` 两次；
  * 独立 AllocLedger（CPU 上 ``ctpwa::alloc/dealloc`` 真实记账）观测 ``peak_live_bytes``、
    ``total_allocs``、``live_count/live_bytes``：连续两次调用 live 稳定（不累积=无泄漏），
    峰值 <= ``batch_a + scan_workspace + scan_runtime_cache`` 计划之和，分配次数有界
    （旧 ``getAmps`` 每 block/GPU/次 +5 会超界）；
  * ``release()`` 后 live_count/live_bytes 归零；
  * memory ledger 19 regions/卡校验通过，scan_workspace/scan_runtime_cache/batch_a 入账。

约束：仅 CPU 构建跑（``cpu_only``）——CPU 台账是真实分配观测（posix_memalign/free）；
CUDA 默认构建不跟踪 cudaMalloc（需 ``CTPWA_ALLOC_LEDGER=1`` 专项构建，PENDING）。
使用内部诊断（``_alloc_ledger``/``_memory_ledger``/``_fit_plan``）→ ``internal``。

运行（单独/审计门禁）：
  CTPWA_DEVICE=cpu CTPWA_QUIET=1 python3 -m pytest tests/hardware/audit/test_allocation_audit.py -q
"""

from __future__ import annotations

import pytest
import torch

import ctpwa
from support import artifacts
from support.configs import absolutize_data_paths, read_config, replace_exact, write_config
from support.ledger import (
    alloc_ledger,
    fit_plan,
    ledger_disable,
    ledger_reset,
    ledger_rows,
    region_bytes,
)
from support.params import coupling_from_params, make_params

pytestmark = [
    pytest.mark.hardware,
    pytest.mark.audit,
    pytest.mark.cpu_only,
    pytest.mark.internal,
]

_DEV = "cpu"
#: 计划公式依赖的 env（用例默认在干净默认值下运行；TRUTH_BATCH 在用例内显式设 777）。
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

# 实测/上界（CPU double .so, 1 GPU, custom_p17 + truth777；来自 test_p2c_allocation_audit）：
#   * peak_live_bytes 实测 1,156,496 <= bound=480,000+80,944+17,576,248=18,137,192；
#   * allocs 实测 (419,419)（13 批 × 既有持久重分配；旧 getAmps 按每批 +5 → ~484）；
#     上界 450。
FF_PEAK_SLACK = 0
CUSTOM_P17_FF_ALLOC_MAX = 450


@pytest.fixture(autouse=True)
def _clean_env_and_ledger(monkeypatch):
    """清计划 env；测试前后关闭台账，避免其它模块遗留 enabled。"""
    for var in _PLAN_ENV_VARS:
        monkeypatch.delenv(var, raising=False)
    ledger_disable()
    try:
        yield
    finally:
        ledger_disable()


def _write_config_with_truth(tmp_path) -> object:
    """复制 custom_p17.yml 并在 Data.phsp 后插入 phsp_truth（指向同一 test_phsp.dat）。"""
    text = read_config("custom_p17")
    line = '  phsp: [dat, "./data/test_phsp.dat"]'
    assert line in text, "custom_p17 缺少预期 Data.phsp 行"
    text = replace_exact(
        text,
        line,
        line + '\n  phsp_truth: [dat, "./data/test_phsp.dat"]',
        label="custom_p17 phsp_truth",
    )
    text = absolutize_data_paths(text)
    cfg = write_config(tmp_path / "custom_p17_truth.yml", text)
    info = ctpwa.decayinfo(str(cfg))
    assert info.isValid(), f"派生配置无效: {cfg}; errors={list(info.errors())}"
    return cfg


def test_large_aux_tail_scan_real_peak_and_no_leak(monkeypatch, tmp_path):
    """大 aux（custom_p17 17 参数）+ 尾批 777：重复 getFitFractions 峰值/分配/live 有界。

    ``custom_p17`` 的 Hessian 超过 16 参数 cap（会按预期抛错），因此 getFitFractions 传
    显式正定 H 避开 Hessian；scan/尾批与 batch API 仍完整覆盖大 aux 的 getAmps 路径。
    """
    monkeypatch.setenv("CTPWA_TRUTH_BATCH", "777")
    cfg = _write_config_with_truth(tmp_path)
    ana = ctpwa.analysis(str(cfg))
    try:
        plan = fit_plan(ana)
        n_gpus = int(plan["nGpus"])
        assert int(plan["batchScanEvents"]) == 777, (
            f"CTPWA_TRUTH_BATCH=777 未进入计划: batchScanEvents={plan['batchScanEvents']}"
        )
        assert int(plan["nTheta"]) == 17, f"custom_p17 应有 17 个 θ: {plan['nTheta']}"
        artifacts.set_context(
            config=str(cfg),
            truth_batch=777,
            nGpus=n_gpus,
            nTheta=int(plan["nTheta"]),
            batchScanEvents=int(plan["batchScanEvents"]),
        )
        # 大 aux/字节码证据：runtime_cache 显著大于普通小配置（CPU 实测 ~4.5MB）。
        assert int(plan["perGpu"][0]["runtimeCacheBytes"]) > 1_000_000, (
            f"custom_p17 runtime_cache={plan['perGpu'][0]['runtimeCacheBytes']} 未体现大 aux 规模"
        )

        dev = torch.device(_DEV)
        p = make_params(ana, dev)
        cpl = coupling_from_params(ana, p, _DEV)
        H = (torch.eye(ana.getNParams(), dtype=torch.float64) * 100.0).to(dev)

        # warm：建立 scan context + 大 aux 持久缓存
        ff_warm = ana.getFitFractions(cpl, H)
        assert ff_warm.numel() > 0 and torch.isfinite(ff_warm).all()
        plan = fit_plan(ana)
        planned_ba = region_bytes(plan, "batch_a")
        planned_sw = region_bytes(plan, "scan_workspace")
        planned_sc = region_bytes(plan, "scan_runtime_cache")
        bound = planned_ba + planned_sw + planned_sc + FF_PEAK_SLACK

        ledger_reset()
        ff1 = ana.getFitFractions(cpl, H)
        s1 = alloc_ledger()
        ff2 = ana.getFitFractions(cpl, H)
        s2 = alloc_ledger()

        assert ff1.numel() > 0 and torch.isfinite(ff1).all()
        assert ff2.numel() > 0 and torch.isfinite(ff2).all()
        assert s1["peak_live_bytes"] > 0, "大 aux 尾批 getFitFractions 未产生真实设备分配（台账未生效？）"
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
        rows, ledger = ledger_rows(ana)
        assert len(ledger["rows"]) == 19 * n_gpus, (
            f"memory ledger rows={len(ledger['rows'])} != 19*nGpus={19 * n_gpus}"
        )
        assert 0 < int(rows[(0, "scan_workspace")]["actual"]) <= planned_sw
        assert 0 < int(rows[(0, "scan_runtime_cache")]["actual"]) <= planned_sc
        assert int(rows[(0, "batch_a")]["actual"]) <= planned_ba
        print(
            f"[audit] custom_p17 tail777: peak_live_bytes={s2['peak_live_bytes']} "
            f"bound={bound} (ba={planned_ba}, sw={planned_sw}, sc={planned_sc}) "
            f"allocs=({allocs1},{allocs2}) live=({s1['live_count']},{s1['live_bytes']}) "
            f"runtime_cache_plan={plan['perGpu'][0]['runtimeCacheBytes']}"
        )
    finally:
        ana.release()

    snap_rel = alloc_ledger()
    assert snap_rel["live_count"] == 0 and snap_rel["live_bytes"] == 0, (
        "大 aux 尾批分析 release 后仍有存活分配: "
        f"live_count={snap_rel['live_count']} live_bytes={snap_rel['live_bytes']}"
    )
