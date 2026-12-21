"""失败现场与运行元数据归档（doc/pytest-development-guide.md §5.4 / §9.1）。

- 失败/超时日志由 runner 脚本保存到 ``build/pytest-artifacts/``；
- 每个失败用例的上下文（backend/build_info/device/context）写到
  ``build/test-artifacts/<run>/failures/``；
- 所有写入都在 ``build/`` 下，不污染仓库。
"""

from __future__ import annotations

import datetime as _dt
import json
import os
import platform
import re
import sys
from pathlib import Path

from .paths import ARTIFACTS_DIR, PYTEST_ARTIFACTS_DIR, REPO_ROOT, ensure_dir

_CONTEXT: dict = {}


def set_context(**kwargs) -> None:
    """在测试内登记失败时要保留的现场（config/seed/shape/最大误差等）。"""
    _CONTEXT.update(kwargs)


def get_context() -> dict:
    return dict(_CONTEXT)


def clear_context() -> None:
    _CONTEXT.clear()


def run_id() -> str:
    return os.environ.get("CTPWA_ARTIFACT_RUN") or _dt.datetime.now().strftime(
        "%Y%m%d-%H%M%S"
    )


def run_artifact_dir() -> Path:
    return ensure_dir(ARTIFACTS_DIR / run_id())


def _safe_name(nodeid: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "__", nodeid)[:180]


def save_json(name: str, payload: dict, *, directory: Path | None = None) -> Path:
    target = ensure_dir(directory or run_artifact_dir()) / name
    target.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=str),
                      encoding="utf-8")
    return target


def backend_facts() -> dict:
    """当前进程能拿到的后端/设备事实（不含敏感信息）。"""
    facts: dict = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "torch": None,
        "backend": None,
        "build_info": None,
        "cuda_available": False,
        "device_count": 0,
        "device_name": None,
        "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
        "torch_num_threads": None,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "git_head": None,
        "git_dirty": None,
    }
    try:
        import torch

        facts["torch"] = torch.__version__
        facts["cuda_available"] = bool(torch.cuda.is_available())
        facts["device_count"] = int(torch.cuda.device_count())
        facts["torch_num_threads"] = int(torch.get_num_threads())
        if facts["cuda_available"]:
            try:
                facts["device_name"] = torch.cuda.get_device_name(0)
            except Exception:  # noqa: BLE001
                pass
    except Exception:  # noqa: BLE001
        pass
    try:
        import ctpwa

        facts["backend"] = ctpwa.backend()
        facts["build_info"] = dict(ctpwa.build_info())
    except Exception as exc:  # noqa: BLE001
        facts["backend_error"] = f"{type(exc).__name__}: {exc}"
    try:
        import subprocess

        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, capture_output=True, text=True,
            timeout=5,
        )
        if out.returncode == 0:
            facts["git_head"] = out.stdout.strip()
        out = subprocess.run(
            ["git", "status", "--porcelain"], cwd=REPO_ROOT, capture_output=True,
            text=True, timeout=5,
        )
        if out.returncode == 0:
            facts["git_dirty"] = bool(out.stdout.strip())
    except Exception:  # noqa: BLE001
        pass
    return facts


def write_failure_artifact(
    nodeid: str,
    *,
    phase: str = "call",
    longrepr: str = "",
    context: dict | None = None,
) -> Path:
    payload = {
        "nodeid": nodeid,
        "phase": phase,
        "timestamp": _dt.datetime.now().isoformat(timespec="seconds"),
        "context": {**get_context(), **(context or {})},
        "facts": backend_facts(),
        "longrepr": longrepr,
    }
    return save_json(f"fail_{_safe_name(nodeid)}.json", payload,
                     directory=run_artifact_dir() / "failures")


def write_context_artifact(name: str, payload: dict) -> Path:
    return save_json(name, payload, directory=run_artifact_dir())
