#!/usr/bin/env python3
"""汇总 pytest 会话报告（CTPWA_REPORT_JSON），对比收集/执行/skip 清单。

供 ``scripts/run_tests_gpu.sh`` / ``scripts/run_tests_multigpu.sh`` 使用：
- 每个批次/单测进程写一份报告 JSON（见 ``tests/support/reporting.py``）；
- ``--expect`` 指向一次 ``--collect-only`` 的完整报告（同 selection 表达式），
  用于核对"应收集清单"是否全部被收集/执行/skip；``--report-dir`` 会自动排除
  ``--expect`` 与 ``--out`` 指向的文件，避免 expected 报告被误当批次报告；
- ``--require-no-skip`` 要求 skip=0（多卡门禁）；
- ``--require-perf-pass`` 要求 perf 三态为 PASS（strict/release）。

退出码：0 = 通过；1 = 有失败/漏项/违反要求。
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path


def _load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _nodeids(items) -> set[str]:
    return {it["nodeid"] if isinstance(it, dict) else str(it) for it in items}


def _summarize(reports: list[dict], expect: dict | None, *,
               require_no_skip: bool, require_perf_pass: bool) -> tuple[dict, int]:
    collected = set()
    collected_markers: dict[str, list[str]] = {}
    outcomes: dict[str, dict] = {}
    skipped: dict[str, str] = {}
    failures: dict[str, dict] = {}
    perf_entries: list[dict] = []
    perf_seen: dict[str, dict] = {}
    metas = []
    for rep in reports:
        if not rep:
            continue
        if rep.get("meta"):
            metas.append(rep["meta"])
        for c in rep.get("collected", []):
            nodeid = c["nodeid"]
            collected.add(nodeid)
            collected_markers[nodeid] = c.get("markers", [])
        for o in rep.get("outcomes", []):
            nodeid = o["nodeid"]
            # 失败优先保留
            if nodeid in failures and o.get("outcome") not in ("failed", "error"):
                continue
            outcomes[nodeid] = o
            if o.get("outcome") in ("failed", "error"):
                failures[nodeid] = o
            if o.get("outcome") == "skipped":
                skipped[nodeid] = o.get("skip_reason", "")
        for p in rep.get("perf", {}).get("entries", []) if rep.get("perf") else []:
            # 每个 pytest 进程的报告都会读共享 perf_smoke.json；按 name 去重，
            # 否则并行汇总会把同一 perf 条目重复输出 N 次。
            perf_seen[str(p.get("name") or p)] = p
        for p in rep.get("not_evaluated", []) or []:
            perf_seen[str(p.get("name") or p)] = p
    perf_entries = list(perf_seen.values())

    executed = {nid for nid, o in outcomes.items() if o.get("outcome") in ("passed", "failed", "error")}
    accounted = set(outcomes)  # passed/failed/error/skipped/xfailed/xpassed
    not_run: set[str] = set()
    missing: set[str] = set()
    if expect is not None:
        expected = _nodeids(expect.get("collected", []))
        missing = expected - collected
        not_run = expected - accounted
        for nid in expected:
            collected_markers.setdefault(nid, [])
        collected |= expected
    else:
        expected = collected
        not_run = collected - accounted

    counts = Counter(o.get("outcome") for o in outcomes.values())
    skip_by_reason: dict[str, list[str]] = defaultdict(list)
    for nid, reason in sorted(skipped.items()):
        skip_by_reason[reason or "<no reason>"].append(nid)

    perf_status = None
    if perf_entries:
        statuses = {p.get("status") for p in perf_entries}
        if "FAIL" in statuses:
            perf_status = "FAIL"
        elif "NOT_EVALUATED" in statuses:
            perf_status = "NOT_EVALUATED"
        else:
            perf_status = "PASS"

    problems: list[str] = []
    if expect is not None and not expected:
        problems.append("expected 收集清单为空（selection 表达式可能写错或路径缺失）")
    if not collected:
        problems.append("没有任何 collected 用例")
    if failures:
        problems.append(f"{len(failures)} failed/error: {sorted(failures)[:8]}")
    if missing:
        problems.append(f"{len(missing)} expected 未收集: {sorted(missing)[:8]}")
    if not_run:
        problems.append(f"{len(not_run)} expected 未执行也未 skip: {sorted(not_run)[:8]}")
    if require_no_skip and skipped:
        problems.append(f"require-no-skip: {len(skipped)} skipped")
    if require_perf_pass and perf_status != "PASS":
        problems.append(f"require-perf-pass: perf status={perf_status}")

    summary = {
        "expected": len(expected),
        "collected": len(collected),
        "executed": len(executed),
        "skipped": len(skipped),
        "counts": dict(counts),
        "not_run": sorted(not_run),
        "missing": sorted(missing),
        "failures": sorted(failures),
        "skip_by_reason": {k: v for k, v in skip_by_reason.items()},
        "perf_status": perf_status,
        "perf": perf_entries,
        "problems": problems,
        "meta": metas[0] if metas else None,
    }
    return summary, (1 if problems else 0)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--expect", default=None, help="collect-only 报告 JSON")
    ap.add_argument("--report", action="append", default=[], help="批次报告 JSON")
    ap.add_argument("--report-dir", action="append", default=[], help="目录下全部 *.json")
    ap.add_argument("--out", default=None, help="写汇总 JSON")
    ap.add_argument("--label", default="tests")
    ap.add_argument("--require-no-skip", action="store_true")
    ap.add_argument("--require-perf-pass", action="store_true")
    a = ap.parse_args(argv)

    paths: list[Path] = [Path(p) for p in a.report]
    # --report-dir 不能把 --expect 的 collect-only 报告或 --out 汇总自身当成批次报告，
    # 否则 expect 报告会“补齐”collected，掩盖某批次漏收集（missing 检查失效）。
    excluded = {Path(p).resolve() for p in ([a.expect] if a.expect else []) + ([a.out] if a.out else [])}
    for d in a.report_dir:
        for p in sorted(Path(d).glob("*.json")):
            if p.resolve() in excluded:
                continue
            paths.append(p)
    seen: set[Path] = set()
    uniq: list[Path] = []
    for p in paths:
        if p.exists() and p.resolve() not in seen:
            seen.add(p.resolve())
            uniq.append(p)
    reports = [_load(p) for p in uniq]
    expect = _load(Path(a.expect)) if a.expect else None
    summary, rc = _summarize(
        reports, expect, require_no_skip=a.require_no_skip,
        require_perf_pass=a.require_perf_pass,
    )
    summary["label"] = a.label
    if a.out:
        out = Path(a.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print(
        f"[{a.label}] expected={summary['expected']} collected={summary['collected']} "
        f"executed={summary['executed']} skipped={summary['skipped']} "
        f"counts={summary['counts']} perf={summary['perf_status']}"
    )
    if summary["skip_by_reason"]:
        print(f"[{a.label}] skip 原因清单:")
        for reason, nids in summary["skip_by_reason"].items():
            print(f"  - {len(nids)}x {reason}")
            for nid in nids[:6]:
                print(f"      {nid}")
            if len(nids) > 6:
                print(f"      ... (+{len(nids) - 6})")
    if summary["perf"]:
        print(f"[{a.label}] perf 三态:")
        for p in summary["perf"]:
            print(f"  - {p.get('status')} {p.get('name')}: {p.get('reason', '')}")
    if summary["problems"]:
        print(f"[{a.label}] ❌ 问题:")
        for p in summary["problems"]:
            print(f"  - {p}")
    else:
        print(f"[{a.label}] ✅ 收集/执行/skip 清单核对通过")
    return rc


if __name__ == "__main__":
    sys.exit(main())
