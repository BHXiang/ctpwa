"""内部诊断/账本 helper（``_fit_plan`` / ``_memory_ledger`` / ``_alloc_ledger``）。

这些是内部诊断接口；使用它们的测试必须标 ``internal`` marker。版本差异集中
在这里判断，避免每个测试各写一份 ``hasattr`` 探测。
"""

from __future__ import annotations

import json

#: 当前 main.cu `_alloc_ledger()` 绑定的快照字段（与 test_p2c_allocation_audit
#: 的 _LEDGER_KEYS 同源）。注意没有 peak_live_count；显存峰值字段是
#: peak_live_bytes。
_ALLOC_LEDGER_KEYS = (
    "enabled",
    "live_count",
    "live_bytes",
    "peak_live_bytes",
    "alloc_bytes",
    "total_allocs",
    "total_frees",
)
#: 跨版本都必须存在的核心字段；新增字段不破坏 helper。
_ALLOC_LEDGER_CORE = ("live_count", "live_bytes", "alloc_bytes", "total_allocs", "total_frees")


def has_internal_plan() -> bool:
    import ctpwa

    return hasattr(ctpwa.analysis, "_fit_plan") and hasattr(
        ctpwa.analysis, "_memory_ledger"
    )


def require_internal_plan(reason: str = "") -> None:
    import pytest

    if not has_internal_plan():
        pytest.skip(
            reason
            or "需要 _fit_plan()/_memory_ledger() 内部诊断绑定（当前 .so 未导出）"
        )


def fit_plan(ana) -> dict:
    return ana._fit_plan()


def memory_ledger(ana) -> dict:
    return ana._memory_ledger()


def plan_snapshot(ana) -> str:
    return json.dumps(fit_plan(ana), sort_keys=True, default=str)


def alloc_ledger(enable=None) -> dict:
    """查询/开关分配台账；``enable=True`` 先 reset 再开启。"""
    import ctpwa

    if enable is None:
        snap = ctpwa.analysis._alloc_ledger()
    else:
        snap = ctpwa.analysis._alloc_ledger(bool(enable))
    missing = [k for k in _ALLOC_LEDGER_CORE if k not in snap]
    if missing:
        raise AssertionError(
            f"_alloc_ledger 快照缺少核心字段 {missing}: {sorted(snap)}"
        )
    for k in ("peak_live_bytes",):
        if k in snap and not isinstance(snap[k], (int, float)):
            raise AssertionError(f"_alloc_ledger.{k} 非数值: {snap[k]!r}")
    return snap


def ledger_reset() -> dict:
    return alloc_ledger(True)


def ledger_disable() -> None:
    import ctpwa

    ctpwa.analysis._alloc_ledger(False)


def region(plan: dict, gpu: int, name: str) -> dict:
    """按名字取 plan 的 per-GPU region 字节预算。"""
    for r in plan["perGpu"][gpu]["regions"]:
        if r["name"] == name:
            return r
    raise AssertionError(f"plan 缺少 region {name} (gpu {gpu})")


def region_bytes(plan: dict, name: str) -> int:
    """所有 GPU 上某个 region 的计划字节之和。"""
    return sum(region(plan, g, name)["bytes"] for g in range(plan["nGpus"]))


def ledger_rows(ana) -> tuple[dict, dict]:
    """返回 ``{(device, region): row}, ledger`` 并校验 verified。"""
    ledger = memory_ledger(ana)
    rows = {}
    for r in ledger["rows"]:
        key = (r["device"], r["region"])
        assert key not in rows, f"duplicate ledger row {key}"
        rows[key] = r
    assert ledger["verified"] is True, "memory ledger 未通过 verify()"
    return rows, ledger
