"""宽松性能/kernel 健康 canary 的共用设施。

三态语义（见 doc/pytest-development-guide.md §6.2.4）：

* ``PASS``          : 环境满足且检查通过
* ``FAIL``          : 环境满足且出现量级退化
* ``NOT_EVALUATED`` : 环境不满足（高负载、无卡、缺基线且 strict 等），未形成结论

``NOT_EVALUATED`` **不算 PASS**：本模块的 ``enforce()`` 会把它转成带
``NOT_EVALUATED:`` 前缀的 skip，同时结果写入
``build/test-artifacts/perf_smoke.json`` 供门禁单列。
"""

from __future__ import annotations

import json
import os
import re
import statistics
import time
from pathlib import Path

from .paths import ARTIFACTS_DIR, BASELINES_DIR, ensure_dir

STATUS_PASS = "PASS"
STATUS_FAIL = "FAIL"
STATUS_NOT_EVALUATED = "NOT_EVALUATED"

BASELINE_FILE = BASELINES_DIR / "perf_smoke_baseline.json"
STRICT_FACTOR = 10.0

#: 默认宽松上限（ms）。GPU 侧按 RTX 5060 实测留 ~10–50× 余量；CPU 侧留 ~10–30×。
DEFAULT_LIMITS_MS = {
    "gpu": {"nll_ms": 50.0, "nll_grad_ms": 100.0, "hessian_ms": 500.0},
    "cpu": {"nll_ms": 100.0, "nll_grad_ms": 200.0, "hessian_ms": 2000.0},
}


# ---------------------------------------------------------------------------
# 环境 / 设备
# ---------------------------------------------------------------------------
def strict_enabled() -> bool:
    return os.environ.get("CTPWA_PERF_STRICT", "").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


def current_backend() -> str:
    import ctpwa

    return "cuda" if ctpwa.backend() == "cuda" else "cpu"


def current_device():
    import torch

    return torch.device("cuda:0") if current_backend() == "cuda" else torch.device("cpu")


def sync(device=None) -> None:
    import torch

    if device is None:
        device = current_device()
    # 仅在**真正使用 CUDA 设备**时同步：CPU 构建 + 有卡的机器上 device=cpu，
    # 不能因为 torch.cuda.is_available() 为 True 就对 CPU 张量调用 synchronize。
    if torch.cuda.is_available() and torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)


def baseline_key() -> str:
    import torch

    import ctpwa

    info = ctpwa.build_info()
    precision = info.get("precision", "double")
    backend = current_backend()
    if backend == "cuda" and torch.cuda.is_available():
        idx = torch.cuda.current_device()
        raw = torch.cuda.get_device_name(idx)
        name = re.sub(r"[^A-Za-z0-9]+", "-", raw).strip("-")
        cap = torch.cuda.get_device_capability(idx)
        return f"cuda/{precision}/{name}/sm{cap[0]}{cap[1]}"
    return f"cpu/{precision}"


def environment_check(device=None) -> tuple[bool, str]:
    """负载/显存是否适合做墙钟 canary。返回 ``(ok, reason)``。"""
    import torch

    if os.environ.get("CTPWA_PERF_IGNORE_LOAD", "").strip() in ("1", "true", "yes"):
        return True, ""
    try:
        load = os.getloadavg()[0]
        cpus = os.cpu_count() or 1
        if load > 0.8 * cpus:
            return False, f"系统负载过高 load={load:.2f} > 0.8*cpu={0.8 * cpus:.2f}"
    except (AttributeError, OSError):
        pass
    if current_backend() == "cuda":
        if not torch.cuda.is_available():
            return False, "CUDA 不可用"
        try:
            free, total = torch.cuda.mem_get_info()
            if free < 2 * 1024**3:
                return (
                    False,
                    f"GPU 可用显存不足 free={free / 1024**3:.2f} GiB < 2 GiB",
                )
        except Exception as exc:  # noqa: BLE001
            return False, f"GPU 显存查询失败: {type(exc).__name__}: {exc}"
    return True, ""


# ---------------------------------------------------------------------------
# 计时
# ---------------------------------------------------------------------------
def _time_once(fn, device, use_cuda: bool) -> float:
    import torch

    if use_cuda:
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize(device)
        return float(start.elapsed_time(end))
    t0 = time.perf_counter()
    fn()
    sync(device)
    return (time.perf_counter() - t0) * 1e3


def measure(fn, *, warmup: int = 2, repeats: int = 5, device=None) -> dict:
    """warmup 后取 median；返回 ``median_ms/min_ms/samples_ms``。"""
    import torch

    if device is None:
        device = current_device()
    use_cuda = torch.cuda.is_available() and torch.device(device).type == "cuda"
    for _ in range(max(0, int(warmup))):
        fn()
    sync(device)
    samples = [_time_once(fn, device, use_cuda) for _ in range(max(1, int(repeats)))]
    return {
        "median_ms": float(statistics.median(samples)),
        "min_ms": float(min(samples)),
        "samples_ms": [round(s, 4) for s in samples],
        "device": str(device),
        "warmup": int(warmup),
        "repeats": int(repeats),
    }


# ---------------------------------------------------------------------------
# 基线 / 阈值
# ---------------------------------------------------------------------------
def load_baseline(path: Path | None = None) -> dict:
    p = Path(path) if path else BASELINE_FILE
    if not p.exists():
        return {"schema": 1, "limits_ms": {}, "entries": {}}
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return {"schema": 1, "limits_ms": {}, "entries": {}}
    data.setdefault("limits_ms", {})
    data.setdefault("entries", {})
    return data


def limits_for(backend: str | None = None, *, strict: bool | None = None, key: str | None = None):
    """返回 ``(limits_ms, notes)``。

    strict 模式下如有该机器的记录基线，阈值收紧为 ``10 × baseline``；
    缺基线时退回绝对宽松上限并写 warning note（不 fail）。
    """
    backend = backend or current_backend()
    strict = strict_enabled() if strict is None else strict
    data = load_baseline()
    defaults = dict(DEFAULT_LIMITS_MS.get(backend, {}))
    defaults.update(data.get("limits_ms", {}).get(backend, {}))
    notes: list[str] = []
    if strict:
        key = key or baseline_key()
        entry = data.get("entries", {}).get(key)
        if not entry:
            notes.append(
                f"strict 模式缺少记录基线 {key!r}，退回绝对宽松上限（结果仅作参考）"
            )
            return defaults, notes
        metric_map = entry.get("metrics_ms", entry)
        out = {}
        for metric, abs_limit in defaults.items():
            base = metric_map.get(metric)
            if isinstance(base, dict):
                base = base.get("median_ms")
            if isinstance(base, (int, float)) and base > 0:
                out[metric] = float(base) * STRICT_FACTOR
            else:
                out[metric] = float(abs_limit)
                notes.append(f"strict 基线 {key!r} 缺指标 {metric!r}，使用绝对上限")
        return out, notes
    return defaults, notes


# ---------------------------------------------------------------------------
# 三态评估 / 落盘
# ---------------------------------------------------------------------------
def _median_of(value) -> float:
    if isinstance(value, dict):
        return float(value.get("median_ms", value.get("median", float("nan"))))
    return float(value)


def evaluate(
    name: str,
    metrics_ms: dict,
    *,
    backend: str | None = None,
    key: str | None = None,
    strict: bool | None = None,
    env_ok: bool | None = None,
    env_reason: str = "",
) -> dict:
    """按三态语义评估一组 ``metric -> ms`` 计时。"""
    backend = backend or current_backend()
    strict = strict_enabled() if strict is None else strict
    key = key or baseline_key()
    if env_ok is None:
        env_ok, env_reason = environment_check()
    limits, notes = limits_for(backend, strict=strict, key=key)
    medians = {k: _median_of(v) for k, v in metrics_ms.items()}
    entry = {
        "name": name,
        "backend": backend,
        "baseline_key": key,
        "strict": bool(strict),
        "metrics_ms": medians,
        "limits_ms": limits,
        "notes": notes,
        "env_ok": bool(env_ok),
        "env_reason": env_reason,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    if not env_ok:
        entry["status"] = STATUS_NOT_EVALUATED
        entry["reason"] = env_reason or "环境不满足（负载/显存/设备）"
        return entry
    failures = []
    for metric, value in medians.items():
        limit = limits.get(metric)
        if limit is None:
            continue
        if not (value <= limit):
            failures.append(f"{metric}={value:.2f}ms > limit={limit:.2f}ms")
    if failures:
        entry["status"] = STATUS_FAIL
        entry["reason"] = "; ".join(failures)
    else:
        entry["status"] = STATUS_PASS
        entry["reason"] = "; ".join(notes)
    return entry


def results_path(path: Path | None = None) -> Path:
    return Path(path) if path else ARTIFACTS_DIR / "perf_smoke.json"


def reset_results(path: Path | None = None) -> Path:
    p = results_path(path)
    if p.exists():
        p.unlink()
    return p


def write_results(entries: list[dict], *, path: Path | None = None, meta: dict | None = None) -> Path:
    """写入 ``build/test-artifacts/perf_smoke.json``；保持三态汇总。"""
    from . import artifacts

    p = results_path(path)
    ensure_dir(p.parent)
    overall = STATUS_PASS
    if any(e["status"] == STATUS_FAIL for e in entries):
        overall = STATUS_FAIL
    elif any(e["status"] == STATUS_NOT_EVALUATED for e in entries):
        overall = STATUS_NOT_EVALUATED
    payload = {
        "schema": 1,
        "status": overall,
        "backend": current_backend(),
        "strict": strict_enabled(),
        "baseline_key": baseline_key(),
        "meta": meta if meta is not None else artifacts.backend_facts(),
        "entries": entries,
    }
    p.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    return p


def enforce(entry: dict) -> None:
    """把评估结果转成 pytest 行为：PASS 返回，NOT_EVALUATED skip，FAIL 断言失败。"""
    status = entry.get("status")
    if status == STATUS_PASS:
        return
    detail = (
        f"[{entry.get('name')}] status={status} backend={entry.get('backend')} "
        f"metrics={entry.get('metrics_ms')} limits={entry.get('limits_ms')} "
        f"reason={entry.get('reason')}"
    )
    if status == STATUS_NOT_EVALUATED:
        import pytest

        pytest.skip(f"NOT_EVALUATED: {detail}")
    raise AssertionError(f"PERF {detail}")
