"""runtime L2 测试共享 helper（原 test_runtime_semantics.py 宿主，避免跨测试模块 import）。

提供 momenta / 参数向量 / RuntimeSpec / 强度断言 / lastPlan 与 workspace 布局
的共享构造与契约断言；``test_runtime_semantics.py``、``test_runtime_api.py``、
``test_runtime_evaluator.py`` 均从本模块导入（guide §9.1：helper 归 support/）。
只做纯 host 计算与断言，不依赖 pytest fixture。
"""

from __future__ import annotations

import numpy as np
import torch

import ctpwa
from .paths import DATA_DIR, config_path


FINAL_STATE_ORDER = ["Kp", "Km", "eta"]
CASE_FILES = {
    "simple": "simple.yml",
    "constraints_fix": "constraints_fix.yml",
    "constraints_equal": "constraints_equal.yml",
    "custom": "custom.yml",
    "with_trans": "with_trans.yml",
    "free_phsp": "free_phsp.yml",
}
PARITY_CASES = ["simple", "constraints_fix", "custom", "with_trans"]

# 运行时公开只读报告/计划的契约键集合（共享常量，避免各文件复制）。
_RESOLVED_KEYS = frozenset({
    "isCuda",
    "backend",
    "device",
    "nGpus",
    "floatAmps",
    "dFFloat",
    "precision",
})
_PLAN_KEYS = frozenset({
    "spec",
    "resolved",
    "nEvents",
    "nGpus",
    "nAmplitudes",
    "nPolar",
    "nTheta",
    "ampElemBytes",
    "eventsPerGpu",
    "eventsOffsets",
    "ampOffsets",
    "ampBytesPerGpu",
    "ampTableBytes",
    "intensityBytesPerGpu",
    "intensityBytes",
    "workspaceBytesPerGpu",
    "workspaceBytes",
    "workspaceLayoutsPerGpu",
    "floatAmps",
    "dFFloat",
    "precision",
})
_SUMMARY_KEYS = frozenset({
    "nVector",
    "nTheta",
    "nAmplitudes",
    "nPolarizations",
    "nPolarizationsTotal",
    "nChains",
    "nBlocks",
    "finalStateOrder",
    "paramNames",
})
_WORKSPACE_LAYOUT_KEYS = frozenset({"thetaOff", "vExtOff", "upcastOff", "total"})


# ---------------------------------------------------------------------------
# 共享 helper
# ---------------------------------------------------------------------------

def _runtime_backend() -> str:
    """当前 .so 的实际后端名（"cpu" / "cuda"），用于显式 RuntimeSpec。"""
    return "cpu" if ctpwa.backend() == "cpu" else "cuda"


def _requested_spec(**overrides):
    """与当前构建匹配的 RuntimeSpec（显式 backend；默认精度 auto）。"""
    kw = dict(backend=_runtime_backend(), device=0, precision="auto",
              batch_size=0, n_gpus=1)
    kw.update(overrides)
    return ctpwa._internal.RuntimeSpec(**kw)


_INFO_CACHE: dict[str, ctpwa.decayinfo] = {}


def _decay_info(case: str) -> ctpwa.decayinfo:
    """按 config 名（或文件名）缓存并校验 DecayInfo。"""
    filename = CASE_FILES.get(case, case)
    if filename not in _INFO_CACHE:
        info = ctpwa.decayinfo(str(config_path(filename)))
        assert info.isValid(), f"{case}: DecayInfo 无效: {info.errors()}"
        assert info.errors() == [], f"{case}: errors() 非空: {info.errors()}"
        _INFO_CACHE[filename] = info
    return _INFO_CACHE[filename]


_MOMENTA_CACHE: dict[int, torch.Tensor] = {}


def _load_momenta(n: int, order=FINAL_STATE_ORDER) -> torch.Tensor:
    """tests/data/test_phsp.dat 前 n 个事件（按 Data.order = [Kp, Km, eta]）。"""
    assert list(order) == FINAL_STATE_ORDER, (
        f"test_phsp.dat 只适用于 Data.order={FINAL_STATE_ORDER}，实际 {list(order)}"
    )
    if n not in _MOMENTA_CACHE:
        raw = np.loadtxt(DATA_DIR / "test_phsp.dat", dtype=np.float64)
        assert raw.shape[0] % len(order) == 0, (
            f"test_phsp.dat 行数 {raw.shape[0]} 与末态数不符"
        )
        mom = torch.from_numpy(raw.reshape(-1, len(order), 4)[:n].copy())
        assert mom.dtype == torch.float64 and mom.shape == (n, len(order), 4)
        _MOMENTA_CACHE[n] = mom
    return _MOMENTA_CACHE[n]


def _make_params(plan, *, seed: int = 0, theta_shift: float = 0.0,
                 v0: complex = 1.0 + 0.0j, coupling_scale: float = 0.35) -> torch.Tensor:
    """构造合法参数向量 [Re(v), Im(v), theta]（CPU float64，跨后端确定性）。

    v0 是第一个耦合参数（固定参考位），其余耦合参数按 seed 确定性生成；
    theta 在 ParameterPlan 的初值基础上偏移 theta_shift × (upper - lower)，
    仍严格位于 [lower, upper] 内。
    """
    nv, nt = plan.nVector(), plan.nTheta()
    p = torch.zeros(2 * nv + nt, dtype=torch.float64)
    if nv:
        p[0] = float(v0.real)
        p[nv] = float(v0.imag)
        if nv > 1:
            g = torch.Generator().manual_seed(seed)
            p[1:nv] = torch.rand(nv - 1, generator=g) * coupling_scale
            p[nv + 1:2 * nv] = (torch.rand(nv - 1, generator=g) - 0.5) * coupling_scale
    for i, slot in enumerate(plan.theta.slots):
        span = float(slot.upper) - float(slot.lower)
        value = float(slot.initValue) + theta_shift * span
        assert float(slot.lower) - 1e-12 <= value <= float(slot.upper) + 1e-12, (
            f"theta[{i}]={value} 超出 [{slot.lower}, {slot.upper}]"
        )
        p[2 * nv + i] = value
    return p


def _assert_intensity_tensor(t: torch.Tensor, n: int, ctx: str) -> None:
    """强度张量契约：CPU float64、形状 (n,)、有限、非负。"""
    assert isinstance(t, torch.Tensor), f"{ctx}: 应返回 torch.Tensor，实际 {type(t)}"
    assert t.device.type == "cpu", f"{ctx}: 返回值必须在 CPU 上，实际 {t.device}"
    assert t.dtype == torch.float64, f"{ctx}: 返回 dtype 应为 float64，实际 {t.dtype}"
    assert t.shape == (n,), f"{ctx}: 返回 shape 应为 ({n},)，实际 {tuple(t.shape)}"
    assert torch.isfinite(t).all(), f"{ctx}: intensity 含非有限值"
    assert (t >= -1e-12).all(), f"{ctx}: intensity 出现负值: min={t.min().item()}"


def _assert_close_with(got, ref, rtol: float, atol: float, ctx: str, *,
                       precision: str | None = None) -> None:
    """共享强度比对：张量契约 + 逐事件容差；失败时给出 max abs/rel 诊断。"""
    assert isinstance(got, torch.Tensor), f"{ctx}: 应返回 torch.Tensor，实际 {type(got)}"
    assert isinstance(ref, torch.Tensor), f"{ctx}: 参考值应为 torch.Tensor，实际 {type(ref)}"
    assert got.device.type == "cpu", f"{ctx}: 返回值必须在 CPU 上，实际 {got.device}"
    assert got.dtype == torch.float64, f"{ctx}: 返回 dtype 应为 float64，实际 {got.dtype}"
    assert got.shape == ref.shape, f"{ctx}: shape {tuple(got.shape)} != {tuple(ref.shape)}"
    assert torch.isfinite(got).all(), f"{ctx}: got 含非有限值"
    assert torch.isfinite(ref).all(), f"{ctx}: ref 含非有限值"
    assert (got >= -1e-12).all(), f"{ctx}: intensity 出现负值: min={got.min().item()}"
    try:
        torch.testing.assert_close(got, ref, rtol=rtol, atol=atol)
    except AssertionError as exc:  # noqa: PERF203 — 只用于给失败加诊断
        diff = (got - ref).abs()
        rel = (diff / ref.abs().clamp_min(1e-300)).max().item()
        raise AssertionError(
            f"{ctx}: intensity 不一致 (precision={precision}, rtol={rtol}, atol={atol}); "
            f"max_abs={diff.max().item():.3e}, max_rel={rel:.3e}\n{exc}"
        ) from exc


def _tolerance(precision: str, ref: torch.Tensor) -> tuple[float, float]:
    """“逐值一致”容差：double/hybrid 用 1e-12 级；原生 float 用 1e-5 级。"""
    rel = 1e-12 if precision in ("double", "hybrid") else 1e-5
    scale = max(1.0, float(ref.abs().max())) if ref.numel() else 1.0
    return rel, rel * scale


def _assert_same(got: torch.Tensor, ref: torch.Tensor, precision: str, ctx: str) -> None:
    """交错/复用后的逐值一致断言（按精度档取容差）。"""
    rtol, atol = _tolerance(precision, ref)
    _assert_close_with(got, ref, rtol, atol, ctx, precision=precision)


def _align256(n: int) -> int:
    return (n + 255) & ~255


def _expected_workspace_layout(p: dict) -> dict:
    """测试侧独立复算 workspace=theta+v_ext+upcast 三区口径（不引用生产实现）。

    - theta 区：align256(n_theta * sizeof(double))；
    - v_ext 区：align256(n_amps * sizeof(ctComplex))；原生 float .so 为 8B，其余 16B；
    - upcast 区：仅 double .so 的 hybrid/auto（floatAmps && !dFFloat）需要，
      align256(n_events * n_polar * n_amps * 16)；否则为 0；
    - intensity 输出 double[n_events] 是独立预算，不计入 workspace。
    """
    theta_region = _align256(p["nTheta"] * 8)
    v_ext_elem = 8 if (p["floatAmps"] and p["dFFloat"]) else 16
    v_ext_region = _align256(p["nAmplitudes"] * v_ext_elem)
    needs_upcast = p["floatAmps"] and not p["dFFloat"]
    upcast_region = (
        _align256(p["nEvents"] * p["nPolar"] * p["nAmplitudes"] * 16)
        if needs_upcast else 0
    )
    v_ext_off = theta_region
    upcast_off = v_ext_off + v_ext_region
    return {
        "thetaOff": 0,
        "vExtOff": v_ext_off,
        "upcastOff": upcast_off,
        "total": upcast_off + upcast_region,
    }


def _assert_workspace_layout(p: dict, ctx: str) -> None:
    """校验 lastPlan 的 workspaceLayoutsPerGpu 与 workspaceBytes*/intensityBytes* 自洽。"""
    layouts = p["workspaceLayoutsPerGpu"]
    assert isinstance(layouts, list) and len(layouts) == p["nGpus"] == 1, (
        f"{ctx}: workspaceLayoutsPerGpu 应为长度 nGpus=1 的 list，实际 {layouts!r}"
    )
    for i, lay in enumerate(layouts):
        assert isinstance(lay, dict) and set(lay) == _WORKSPACE_LAYOUT_KEYS, (
            f"{ctx}: workspaceLayoutsPerGpu[{i}] 键集合异常: {sorted(lay)}"
        )
        assert 0 <= lay["thetaOff"] <= lay["vExtOff"] <= lay["upcastOff"] <= lay["total"], (
            f"{ctx}: workspace layout offsets 非单调/越界: {lay}"
        )
    assert sum(lay["total"] for lay in layouts) == p["workspaceBytes"], (
        f"{ctx}: workspaceBytes={p['workspaceBytes']} != Σ layout.total="
        f"{sum(lay['total'] for lay in layouts)}"
    )
    assert p["workspaceBytesPerGpu"] == [lay["total"] for lay in layouts], (
        f"{ctx}: workspaceBytesPerGpu 与 layout.total 不一致"
    )
    # 旧口径保留：intensity 输出仍是独立的 double[n] 预算，不计入 workspace。
    assert p["intensityBytes"] == p["nEvents"] * 8, (
        f"{ctx}: intensityBytes={p['intensityBytes']} != 8*nEvents"
    )
    assert p["intensityBytesPerGpu"] == [p["nEvents"] * 8]
    expected = _expected_workspace_layout(p)
    assert layouts[0] == expected, (
        f"{ctx}: workspace layout {layouts[0]} != 期望 {expected} "
        "(theta+v_ext+upcast; intensity 独立)"
    )


def _build_evaluator_only(cfg, spec) -> ctpwa._internal.AmpEvaluator:
    """返回 owning AmpEvaluator；局部 DecayInfo/RuntimeBuilder 在返回时销毁。"""
    info = ctpwa.decayinfo(str(cfg))
    assert info.isValid(), info.errors()
    builder = ctpwa._internal.RuntimeBuilder(info, 0)
    return builder.makeEvaluator(spec)


def _build_runtime_only(cfg, spec) -> ctpwa._internal.AmplitudeRuntime:
    """返回独立 AmplitudeRuntime；局部 DecayInfo/RuntimeBuilder 在返回时销毁。"""
    info = ctpwa.decayinfo(str(cfg))
    assert info.isValid(), info.errors()
    builder = ctpwa._internal.RuntimeBuilder(info, 0)
    return builder.makeRuntime(spec)
