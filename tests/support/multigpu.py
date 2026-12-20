"""多 GPU 测试 helper（doc/pytest-development-guide.md §7.4）。

单卡是 oracle：多卡测试只验证 GPU-count invariance 与 nGpus>1 特有路径。
参考值优先用**独立子进程 CUDA_VISIBLE_DEVICES=0 现算同一份输入**，避免进程内
auto-tune/缓存差异。
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from typing import Any

from .paths import REPO_ROOT, TESTS_DIR


def gpu_count() -> int:
    try:
        import torch

        if not torch.cuda.is_available():
            return 0
        return int(torch.cuda.device_count())
    except Exception:  # noqa: BLE001
        return 0


def has_multigpu(min_gpus: int = 2) -> bool:
    import torch

    import ctpwa

    return ctpwa.backend() == "cuda" and torch.cuda.is_available() and gpu_count() >= min_gpus


def require_multigpu(min_gpus: int = 2) -> None:
    import pytest

    if not has_multigpu(min_gpus):
        import ctpwa

        pytest.skip(
            f"需要 >= {min_gpus} 张 CUDA GPU（当前 backend={ctpwa.backend()}, "
            f"可见卡数={gpu_count()}）"
        )


def gpu_names() -> list[str]:
    try:
        import torch

        if not torch.cuda.is_available():
            return []
        return [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    except Exception:  # noqa: BLE001
        return []


def per_gpu_layout(ana) -> dict:
    """记录每卡事件/张量形状与 plan perGpu 摘要（失败现场/诊断用）。"""
    info: dict[str, Any] = {"nGpus": None, "devices": [], "tensors": {}}
    plan = None
    try:
        plan = ana._fit_plan()
        info["nGpus"] = int(plan.get("nGpus", ana.getNDevices()))
    except Exception as exc:  # noqa: BLE001
        info["plan_error"] = f"{type(exc).__name__}: {exc}"
    try:
        if info["nGpus"] is None:
            info["nGpus"] = int(ana.getNDevices())
    except Exception as exc:  # noqa: BLE001
        info["nGpus_error"] = f"{type(exc).__name__}: {exc}"
    n_gpus = int(info["nGpus"] or 0)
    # getPhspTensor(g) / getDataTensor() 返回**1-D 扁平** complex 张量
    # （长度 = nEv_g * nPolar * nAmplitude），不是 [nEv, nPolar, nAmp]。
    # 每卡事件数优先取 plan["eventLayout"]["events"][g]（[phsp, data, bkg]）。
    n_polar = n_amp = None
    plan_events = None
    if plan is not None:
        n_polar = plan.get("nPolar")
        n_amp = plan.get("nAmplitudes")
        try:
            plan_events = plan["eventLayout"]["events"]
        except Exception:  # noqa: BLE001
            plan_events = None
    if n_polar is None:
        try:
            n_polar = int(ana.getNPolarizations())
        except Exception:  # noqa: BLE001
            pass
    if n_amp is None:
        try:
            n_amp = len(ana.getAmplitudeNames())
        except Exception:  # noqa: BLE001
            pass
    stride = (int(n_polar) * int(n_amp)) if (n_polar and n_amp) else None
    for g in range(n_gpus):
        row: dict[str, Any] = {"gpu": g}
        try:
            t = ana.getPhspTensor(g)
            row["phsp_flat_numel"] = int(t.numel())
            row["phsp_shape"] = list(t.shape)
            if stride:
                row["phsp_events"] = int(t.numel()) // stride
        except Exception as exc:  # noqa: BLE001
            row["phsp_shape_error"] = f"{type(exc).__name__}: {exc}"
        if plan_events is not None and g < len(plan_events):
            row["plan_events_phsp_data_bkg"] = list(plan_events[g])
        info["devices"].append(row)
    # getDataTensor() 只暴露 GPU0 的扁平张量（没有 gpu 参数）；其余卡事件数看 plan。
    try:
        dt = ana.getDataTensor()
        info["tensors"]["data_gpu0_flat_numel"] = int(dt.numel())
        if stride:
            info["tensors"]["data_gpu0_events"] = int(dt.numel()) // stride
    except Exception as exc:  # noqa: BLE001
        info["tensors"]["data_error"] = f"{type(exc).__name__}: {exc}"
    info["nPolar"] = n_polar
    info["nAmplitudes"] = n_amp
    if plan is not None:
        info["plan"] = {
            "nGpus": plan.get("nGpus"),
            "eventLayout": plan.get("eventLayout"),
            "perGpu_keys": [
                sorted(k for k in gpu.keys() if k.endswith("Bytes") or k.startswith("output"))
                for gpu in plan.get("perGpu", [])
            ],
        }
    return info


def _subprocess_env(extra_env: dict | None = None) -> dict:
    env = os.environ.copy()
    env.update(
        {
            "CUDA_VISIBLE_DEVICES": "0",
            "CTPWA_DEVICE": "cuda",
            "CTPWA_QUIET": "1",
            "PYTHONPATH": os.pathsep.join(
                p for p in (str(REPO_ROOT), str(TESTS_DIR), env.get("PYTHONPATH", "")) if p
            ),
        }
    )
    env.pop("CTPWA_REPORT_JSON", None)
    if extra_env:
        env.update({k: str(v) for k, v in extra_env.items()})
    return env


def run_single_gpu_snippet(
    code: str,
    *,
    config=None,
    seed: int = 42,
    timeout: int = 900,
    extra_env: dict | None = None,
) -> dict:
    """在独立进程（仅 GPU0）里执行片段，返回其 ``out`` 字典。

    片段环境中已定义：``ctpwa, torch, np, json, ana (若给 config), p``。
    片段把结果写进 ``out``（dict）。
    """
    prelude = [
        "import json, os, sys",
        "import numpy as np",
        "import torch",
        "import ctpwa",
        "from support.params import make_params, coupling_from_params",
        "out = {}",
        "ana = None",
        "p = None",
    ]
    if config is not None:
        prelude += [
            f"ana = ctpwa.analysis({str(config)!r})",
            f"p = make_params(ana, 'cuda:0', seed={int(seed)})",
        ]
    script = "\n".join(prelude) + "\n" + code + "\n"
    script += "print('__CTPWA_JSON__' + json.dumps(out, default=str))\n"
    proc = subprocess.run(
        [sys.executable, "-c", script],
        cwd=str(TESTS_DIR),
        env=_subprocess_env(extra_env),
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"single-GPU reference subprocess failed rc={proc.returncode}\n"
            f"--- stdout ---\n{proc.stdout[-4000:]}\n--- stderr ---\n{proc.stderr[-4000:]}"
        )
    for line in reversed(proc.stdout.splitlines()):
        if line.startswith("__CTPWA_JSON__"):
            return json.loads(line[len("__CTPWA_JSON__") :])
    raise RuntimeError(f"single-GPU reference 输出缺少 JSON 标记:\n{proc.stdout[-2000:]}")


_DEFAULT_REFERENCE_CODE = """
out["nll"] = float(ana.getNLL(p))
q = p.detach().clone().requires_grad_(True)
out["grad"] = torch.autograd.grad(ana.getNLL(q), q)[0].detach().cpu().double().tolist()
"""


def single_gpu_reference(config, *, seed: int = 42, code: str | None = None, timeout: int = 900) -> dict:
    """在独立进程 CUDA_VISIBLE_DEVICES=0 上现算参考值（默认 NLL + 全梯度）。"""
    return run_single_gpu_snippet(
        code or _DEFAULT_REFERENCE_CODE,
        config=config,
        seed=seed,
        timeout=timeout,
    )


def _flat(x):
    import numpy as np

    if isinstance(x, dict):
        return {k: _flat(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return np.asarray(x, dtype=np.float64)
    if isinstance(x, (int, float)):
        return float(x)
    return np.asarray(x, dtype=np.float64)


def assert_1vsN(
    name: str,
    ref: dict,
    got: dict,
    *,
    rtol: float = 1e-8,
    atol: float = 1e-10,
    context: dict | None = None,
) -> None:
    """比较 1 卡参考值与 N 卡结果，失败时报告最大绝对差与索引。"""
    import numpy as np

    ctx = context or {}
    for key in sorted(set(ref) & set(got)):
        a = _flat(ref[key])
        b = _flat(got[key])
        if isinstance(a, dict) or isinstance(b, dict):
            assert isinstance(a, dict) and isinstance(b, dict), f"{name}.{key}: 类型不一致"
            assert_1vsN(f"{name}.{key}", a, b, rtol=rtol, atol=atol, context=ctx)
            continue
        a = np.asarray(a, dtype=np.float64)
        b = np.asarray(b, dtype=np.float64)
        assert a.shape == b.shape, f"{name}.{key}: shape {a.shape} != {b.shape} | {ctx}"
        if a.size == 0:
            continue
        diff = np.abs(a - b)
        scale = max(1.0, float(np.abs(a).max()))
        if float(diff.max()) <= atol * scale + rtol * float(np.abs(a).max()):
            continue
        idx = int(np.argmax(diff))
        raise AssertionError(
            f"1-vs-N 不一致 {name}.{key}: max_abs={float(diff.max()):.3e} "
            f"rtol={rtol:g} atol={atol:g} flat_idx={idx} "
            f"ref={a.reshape(-1)[idx]!r} got={b.reshape(-1)[idx]!r} | {ctx}"
        )
