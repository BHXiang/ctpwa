"""``tests/hardware/multigpu`` 共享 fixtures（多卡常规门禁，guide §7.4）。

约定：
- 自动 marker（``hardware`` + ``multigpu``）由根 ``tests/conftest.py`` 按目录附加；
  本目录用例在 <2 张真实 CUDA GPU 时于 collection 阶段 auto-skip（reason 以
  ``multigpu:`` 开头），不会误报为通过。
- 每个用例记录 ``nGpus`` / 设备名 / 每卡 events+offsets / ``_fit_plan`` 摘要；失败时
  根 conftest 的 failure artifact 会带上 ``artifacts.set_context`` 的内容，
  落到 ``build/test-artifacts/<run>/failures/``。
- 参考值优先用 ``support.multigpu.single_gpu_reference``（独立子进程
  ``CUDA_VISIBLE_DEVICES=0``）现算；比较走 ``compare_ref``（键集合检查 +
  ``support.multigpu.assert_1vsN``，失败报最大绝对差与索引）。
- 只清/恢复测试声明的计划相关环境变量（不做 blanket ``CTPWA_*`` 清空）；
  ``CTPWA_TRUTH_BATCH`` 等由用例内 ``monkeypatch`` 显式设置/恢复。
"""

from __future__ import annotations

import os

import pytest
import torch

import ctpwa
from support import artifacts
from support.multigpu import (
    assert_1vsN,
    gpu_names,
    has_multigpu,
    per_gpu_layout,
    require_multigpu,
)

#: 计划公式依赖的 env（与 tests/functional/test_allocation_ledger.py 同源）；
#: 用例默认在干净默认值下运行，避免外部 shell 的调参污染 cap/chunk 断言。
PLAN_ENV_VARS = (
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


@pytest.fixture(scope="session")
def mgpu_env() -> dict:
    """多卡环境事实（仅当 >=2 张真实 CUDA GPU 时才会进入 fixture）。"""
    require_multigpu(2)
    # session 起步：先清计划相关 env（保存原值，session 结束恢复；不做 blanket CTPWA_* 清空），
    # 保证 module-scope fixture 构造 analysis 时也看到干净默认值；主设备归零。
    saved = {var: os.environ[var] for var in PLAN_ENV_VARS if var in os.environ}
    for var in PLAN_ENV_VARS:
        os.environ.pop(var, None)
    torch.cuda.set_device(0)
    info = {
        "nGpus": int(torch.cuda.device_count()),
        "device_names": gpu_names(),
        "backend": ctpwa.backend(),
        "build_info": dict(ctpwa.build_info()),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
    }
    try:
        yield info
    finally:
        for var in PLAN_ENV_VARS:
            os.environ.pop(var, None)
        os.environ.update(saved)


@pytest.fixture(autouse=True)
def _mgpu_isolation(monkeypatch):
    """每个多卡用例：确认真多卡 → 清计划 env → 主设备归零。

    若 collection 阶段 marker 已 skip，本 fixture 不会执行；这里再检查一次是为了
    防止直接调用/子集收集时在单卡上误跑。
    """
    if not has_multigpu(2):
        pytest.skip("multigpu: 需要 >=2 张 CUDA GPU")
    for var in PLAN_ENV_VARS:
        monkeypatch.delenv(var, raising=False)
    torch.cuda.set_device(0)
    yield


@pytest.fixture
def record_mgpu(mgpu_env):
    """登记多卡现场（nGpus/设备名/每卡 events+offsets/plan 摘要）并返回 payload。"""
    def _record(ana, stage: str, **extra) -> dict:
        layout = per_gpu_layout(ana)
        config = extra.pop("config", None)
        plan_summary: dict = {}
        try:
            plan = ana._fit_plan()
            plan_summary = {
                "nGpus": plan.get("nGpus"),
                "primaryDevice": plan.get("primaryDevice"),
                "batchApiMaxEvents": plan.get("batchApiMaxEvents"),
                "batchScanEvents": plan.get("batchScanEvents"),
                "writeResultBatchEvents": plan.get("writeResultBatchEvents"),
                "eventLayout": {
                    "events": plan.get("eventLayout", {}).get("events"),
                    "events_offsets": plan.get("eventLayout", {}).get("events_offsets"),
                    "amp_offsets": plan.get("eventLayout", {}).get("amp_offsets"),
                },
                "perGpu_events": [
                    {
                        "device": g.get("device"),
                        "nPhsp": g.get("nPhsp"),
                        "nData": g.get("nData"),
                        "nBkg": g.get("nBkg"),
                        "nResident": g.get("nResident"),
                    }
                    for g in plan.get("perGpu", [])
                ],
            }
        except Exception as exc:  # noqa: BLE001 - 诊断失败不能掩盖真实断言
            plan_summary = {"error": f"{type(exc).__name__}: {exc}"}

        payload = {
            "stage": stage,
            "nGpus": layout.get("nGpus", mgpu_env["nGpus"]),
            "device_names": mgpu_env["device_names"],
            "backend": mgpu_env["backend"],
            "config": config,
            "per_gpu": layout,
            "plan": plan_summary,
            **extra,
        }
        artifacts.set_context(
            mgpu_stage=stage,
            nGpus=payload["nGpus"],
            device_names=payload["device_names"],
            config=config,
            per_gpu_layout=layout,
            plan_summary=plan_summary,
            **extra,
        )
        events = plan_summary.get("eventLayout", {}).get("events")
        print(
            f"[multigpu] {stage}: nGpus={payload['nGpus']} devices={payload['device_names']} "
            f"events_per_gpu={events}"
        )
        return payload

    return _record


def _assert_same_keys(name: str, ref, got) -> None:
    if isinstance(ref, dict) and isinstance(got, dict):
        missing = sorted(set(ref) - set(got))
        extra = sorted(set(got) - set(ref))
        assert not missing and not extra, (
            f"1-vs-N 键不一致 {name}: missing={missing} extra={extra}"
        )
        for key in sorted(ref):
            _assert_same_keys(f"{name}.{key}", ref[key], got[key])


@pytest.fixture
def compare_ref():
    """1-vs-N 比较：先校验键集合（assert_1vsN 不报缺键），再逐项报最大差/索引。"""
    def _compare(name: str, ref: dict, got: dict, *, rtol: float = 1e-8,
                 atol: float = 1e-10, context: dict | None = None) -> None:
        _assert_same_keys(name, ref, got)
        assert_1vsN(name, ref, got, rtol=rtol, atol=atol, context=context)

    return _compare
