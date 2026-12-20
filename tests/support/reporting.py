"""pytest 会话报告：收集/执行/skip 清单、失败现场、perf 三态汇总。

runner 脚本通过 ``CTPWA_REPORT_JSON=<path>`` 开启；输出 JSON 供
``run_tests_gpu.sh`` / ``run_tests_multigpu.sh`` 对比后端的收集/执行/skip 清单，
避免"只看 passed 数字"漏测。
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

from . import artifacts
from .paths import ARTIFACTS_DIR, PYTEST_ARTIFACTS_DIR, ensure_dir


def _markers_of(item) -> list[str]:
    try:
        return sorted({m.name for m in item.iter_markers()})
    except Exception:  # noqa: BLE001
        return sorted({m.name for m in item.own_markers})


def _state(config):
    st = getattr(config, "_ctpwa_report", None)
    if st is None:
        st = {
            "started": time.time(),
            "collected": [],
            "outcomes": {},
            "phase_records": [],
        }
        config._ctpwa_report = st
    return st


def on_collection(config, items) -> None:
    st = _state(config)
    st["collected"] = [
        {"nodeid": it.nodeid, "markers": _markers_of(it)} for it in items
    ]


def _skip_reason(report) -> str:
    lr = report.longrepr
    if isinstance(lr, tuple) and len(lr) >= 3:
        return str(lr[2])
    return str(lr)


def _outcome_of(report) -> str:
    if report.when == "call":
        if report.passed:
            if getattr(report, "wasxfail", None) is not None:
                return "xpassed"
            return "passed"
        if report.skipped:
            if getattr(report, "wasxfail", None) is not None:
                return "xfailed"
            return "skipped"
        if report.failed:
            return "failed"
    else:
        if report.failed:
            return "error"
        if report.skipped:
            if getattr(report, "wasxfail", None) is not None:
                return "xfailed"
            return "skipped"
    return report.outcome


def on_logreport(config, report) -> None:
    st = _state(config)
    item_rec = {
        "nodeid": report.nodeid,
        "when": report.when,
        "outcome": report.outcome,
        "duration": round(float(getattr(report, "duration", 0.0)), 6),
    }
    if report.skipped:
        item_rec["skip_reason"] = _skip_reason(report)
    st["phase_records"].append(item_rec)

    outcome = _outcome_of(report)
    prev = st["outcomes"].get(report.nodeid, {})
    # 优先级：failed/error > skipped > xfailed/xpassed > passed
    prio = {"passed": 0, "xpassed": 1, "xfailed": 2, "skipped": 3, "failed": 4, "error": 5}
    if not prev or prio.get(outcome, 0) >= prio.get(prev.get("outcome", ""), -1):
        rec = {"nodeid": report.nodeid, "outcome": outcome}
        if "skip_reason" in item_rec:
            rec["skip_reason"] = item_rec["skip_reason"]
        if outcome in ("failed", "error"):
            rec["phase"] = report.when
        prev = rec
    prev["duration"] = round(prev.get("duration", 0.0) + item_rec["duration"], 6)
    st["outcomes"][report.nodeid] = prev

    if report.failed and report.when in ("setup", "call"):
        try:
            artifacts.write_failure_artifact(
                report.nodeid,
                phase=report.when,
                longrepr=str(report.longrepr),
            )
        except Exception:  # noqa: BLE001 - 失败归档绝不能掩盖原始失败
            pass


def _read_perf_results() -> dict | None:
    p = ARTIFACTS_DIR / "perf_smoke.json"
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return None


def finish(config, exitstatus: int) -> None:
    report_path = os.environ.get("CTPWA_REPORT_JSON")
    if not report_path:
        return
    st = _state(config)
    collected = st["collected"]
    outcomes = list(st["outcomes"].values())
    counts: dict[str, int] = {}
    for o in outcomes:
        counts[o["outcome"]] = counts.get(o["outcome"], 0) + 1
    skip_list = [
        {"nodeid": o["nodeid"], "reason": o.get("skip_reason", "")}
        for o in outcomes
        if o["outcome"] == "skipped"
    ]
    executed = [
        o["nodeid"] for o in outcomes if o["outcome"] in ("passed", "failed", "error")
    ]
    # 只有本次 session 真的收集到 ``perf`` 用例时才并入共享 perf_smoke.json，
    # 避免非 perf 会话（如 contracts）把上一次运行留下的旧结果带进报告。
    has_perf = any(
        "perf" in (c.get("markers") or []) for c in collected
    ) or any(o.get("nodeid", "").endswith("test_perf_smoke.py") for o in outcomes)
    perf = _read_perf_results() if has_perf else None
    not_evaluated = []
    if perf:
        for entry in perf.get("entries", []):
            if entry.get("status") == "NOT_EVALUATED":
                not_evaluated.append(entry)
    collected_markers = {c["nodeid"]: set(c["markers"]) for c in collected}
    payload = {
        "meta": artifacts.backend_facts(),
        "argv": list(getattr(config, "args", []) or []),
        "rootdir": str(getattr(config, "rootpath", "")),
        "invocation": str(getattr(config, "invocation_params", "")),
        "duration_sec": round(time.time() - st["started"], 3),
        "exitstatus": int(exitstatus),
        "counts": counts,
        "collected": collected,
        "outcomes": outcomes,
        "executed": executed,
        "skipped": skip_list,
        "not_evaluated": not_evaluated,
        "perf": perf,
    }
    out = Path(report_path)
    ensure_dir(out.parent)
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
