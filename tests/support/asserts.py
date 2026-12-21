"""带诊断上下文的断言 helper（L1 失败信息统一格式）。

要点：失败信息里必须能一眼看到 backend/device/配置/形状/最大误差与位置，
而不是裸 ``AssertionError``。
"""

from __future__ import annotations

from typing import Any, Iterable, Mapping

import numpy as np


def _to_numpy(x):
    try:
        import torch

        if isinstance(x, torch.Tensor):
            t = x.detach().cpu()
            # complex 张量必须先保留虚部再转 numpy；直接 `.double()` 在 torch 上
            # 会触发 "Casting complex values to real discards the imaginary part"。
            if t.is_complex():
                return t.to(torch.complex128).numpy()
            return t.double().numpy()
    except Exception:  # pragma: no cover - torch always present in tests
        pass
    arr = np.asarray(x)
    if np.iscomplexobj(arr):
        return arr.astype(np.complex128)
    return arr.astype(np.float64)


def _fmt_context(context: Mapping[str, Any] | None) -> str:
    if not context:
        return ""
    parts = [f"{k}={v!r}" for k, v in context.items()]
    return " | " + ", ".join(parts)


def assert_close(
    actual,
    expected,
    *,
    rtol: float = 1e-6,
    atol: float = 1e-8,
    name: str = "value",
    context: Mapping[str, Any] | None = None,
):
    """比较数值数组/标量，失败时报告 max abs/rel、位置、阈值与上下文。"""
    a = _to_numpy(actual)
    b = _to_numpy(expected)
    assert a.shape == b.shape, (
        f"{name}: shape mismatch actual={a.shape} expected={b.shape}"
        f"{_fmt_context(context)}"
    )
    if a.size == 0:
        return
    diff = np.abs(a - b)
    scale = max(1.0, float(np.abs(b).max()))
    tol = atol * scale + rtol * float(np.abs(b).max())
    max_abs = float(diff.max())
    if max_abs <= tol:
        return
    idx = np.unravel_index(int(np.argmax(diff)), a.shape) if a.ndim else ()
    denom = np.maximum(np.abs(b), 1e-30)
    rel = diff / denom
    max_rel = float(np.nanmax(rel))
    raise AssertionError(
        f"{name}: mismatch max_abs={max_abs:.3e} max_rel={max_rel:.3e} "
        f"tol={tol:.3e} (rtol={rtol:g}, atol={atol:g}) at idx={idx} "
        f"actual={a[idx]!r} expected={b[idx]!r} scale={scale:.3e}"
        f"{_fmt_context(context)}"
    )


def assert_finite(x, *, name: str = "value", context: Mapping[str, Any] | None = None):
    arr = _to_numpy(x)
    if not np.isfinite(arr).all():
        bad = int(np.isfinite(arr).size - np.isfinite(arr).sum())
        raise AssertionError(
            f"{name}: {bad} non-finite entries (shape={arr.shape})"
            f"{_fmt_context(context)}"
        )


def assert_all(cond, *, msg: str = "condition failed", context: Mapping[str, Any] | None = None):
    if not cond:
        raise AssertionError(f"{msg}{_fmt_context(context)}")
