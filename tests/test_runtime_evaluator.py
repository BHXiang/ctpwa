"""M2 / G2A — 独立振幅运行时验收：无数据构建、窄接口、强度 parity 与 batch 计划。

对应 ARCHITECTURE_REFACTOR_PLAN.md：
- §1.3（决定 3/4/5/6/10/13）：共享不可变 AmpProgram、每消费者独立 runtime、
  AmpEvaluator owning/move-only、RuntimeBuilder 无全局单例、最小 RuntimeSpec/
  BatchExecutionPlan；
- §3.3.2 / §3.3.3 / §3.3.4：AmpProgram / AmplitudeRuntime / AmpEvaluator 职责边界；
- §5 Phase 2A（P2A.1–P2A.5）与 Gate G2A：没有 analysis、没有 data/phsp/bkg 文件
  也能从 DecayInfo + ParameterPlan 构建 runtime 并对任意四动量返回强度；与基线
  analysis.getIntensity 数值一致；最小 RuntimeSpec/BatchExecutionPlan 用于实际
  batch；AmpEvaluator 为 owning facade 且不暴露 workspace；
- §7.1 运行时层测试。

测试是后端自适应的：CPU 构建显式请求 backend="cpu"，CUDA 构建显式请求
backend="cuda"；CUDA 构建下 analysis.getIntensity 的 params 放在主设备 (cuda:0)，
runtime.intensity 的 params 按合同保持 CPU（由 runtime 内部上设备）。默认精度档
（auto/hybrid）的 parity 容差按合同 ≤1e-6 rel/abs；double 档更紧。

运行（当前构建为 CPU 后端；GPU 分组由 lead 调度）：
    PYTHONPATH=.. CTPWA_QUIET=1 python3 -m pytest tests/test_runtime_evaluator.py -v
"""

from __future__ import annotations

import copy
import gc
from pathlib import Path

import numpy as np
import pytest
import torch

import ctpwa

TESTS_DIR = Path(__file__).resolve().parent
CONFIGS_DIR = TESTS_DIR / "configs"
DATA_DIR = TESTS_DIR / "data"

CASE_FILES = {
    "simple": "simple.yml",
    "constraints_fix": "constraints_fix.yml",
    "custom": "custom.yml",
    "with_trans": "with_trans.yml",
}
PARITY_CASES = ["simple", "constraints_fix", "custom", "with_trans"]
FINAL_STATE_ORDER = ["Kp", "Km", "eta"]

_RESOLVED_KEYS = {
    "isCuda",
    "backend",
    "device",
    "nGpus",
    "floatAmps",
    "dFFloat",
    "precision",
}
_PLAN_KEYS = {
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
}
_SUMMARY_KEYS = {
    "nVector",
    "nTheta",
    "nAmplitudes",
    "nPolarizations",
    "nPolarizationsTotal",
    "nChains",
    "nBlocks",
    "finalStateOrder",
    "paramNames",
}

# (rtol, atol) for runtime.intensity vs analysis.getIntensity。
# double：全 double 路径应几乎逐位一致；hybrid：A 存 float2，合同要求 ≤1e-6；
# float：原生 float .so 的合理容差（本地不构建，float CI 覆盖）。
_PARITY_TOL = {
    "double": (1e-9, 1e-9),
    "hybrid": (1e-6, 1e-6),
    "float": (1e-3, 1e-4),
}


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _runtime_backend() -> str:
    """当前 .so 的实际后端名（"cpu" / "cuda"），用于显式 RuntimeSpec。"""
    return "cpu" if ctpwa.backend() == "cpu" else "cuda"


def _analysis_device() -> torch.device:
    """analysis.getIntensity 要求 params 位于主设备：CPU 构建 cpu，CUDA 构建 cuda:0。"""
    return torch.device("cuda:0") if _runtime_backend() == "cuda" else torch.device("cpu")


def _requested_spec(**overrides):
    """与当前构建匹配的 RuntimeSpec（显式 backend；默认精度 auto）。"""
    kw = dict(backend=_runtime_backend(), device=0, precision="auto",
              batch_size=0, n_gpus=1)
    kw.update(overrides)
    return ctpwa._internal.RuntimeSpec(**kw)


_INFO_CACHE: dict[str, ctpwa.decayinfo] = {}


def _decay_info(case: str) -> ctpwa.decayinfo:
    if case not in _INFO_CACHE:
        info = ctpwa.decayinfo(str(CONFIGS_DIR / CASE_FILES[case]))
        assert info.isValid(), f"{case}: DecayInfo 无效: {info.errors()}"
        assert info.errors() == [], f"{case}: errors() 非空: {info.errors()}"
        _INFO_CACHE[case] = info
    return _INFO_CACHE[case]


_MOMENTA_CACHE: dict[int, torch.Tensor] = {}


def _load_momenta(n: int, order=FINAL_STATE_ORDER) -> torch.Tensor:
    """tests/data/test_phsp.dat 前 n 个事件（按 Data.order = [Kp, Km, eta]）。"""
    assert list(order) == FINAL_STATE_ORDER, (
        f"test_phsp.dat 只适用于 Data.order={FINAL_STATE_ORDER}，实际 {list(order)}"
    )
    if n not in _MOMENTA_CACHE:
        raw = np.loadtxt(DATA_DIR / "test_phsp.dat", dtype=np.float64)
        assert raw.shape[0] % len(order) == 0, f"test_phsp.dat 行数 {raw.shape[0]} 与末态数不符"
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
    assert isinstance(t, torch.Tensor), f"{ctx}: 应返回 torch.Tensor，实际 {type(t)}"
    assert t.device.type == "cpu", f"{ctx}: 返回值必须在 CPU 上，实际 {t.device}"
    assert t.dtype == torch.float64, f"{ctx}: 返回 dtype 应为 float64，实际 {t.dtype}"
    assert t.shape == (n,), f"{ctx}: 返回 shape 应为 ({n},)，实际 {tuple(t.shape)}"
    assert torch.isfinite(t).all(), f"{ctx}: intensity 含非有限值"
    assert (t >= -1e-12).all(), f"{ctx}: intensity 出现负值: min={t.min().item()}"


def _assert_close(got: torch.Tensor, ref: torch.Tensor, precision: str,
                  ctx: str, *, rtol: float | None = None,
                  atol: float | None = None) -> None:
    """逐事件强度比对；失败时给出相对/绝对偏差诊断。"""
    assert got.dtype == torch.float64 and got.device.type == "cpu"
    assert got.shape == ref.shape, f"{ctx}: shape {got.shape} != {ref.shape}"
    assert torch.isfinite(got).all(), f"{ctx}: got 含非有限值"
    assert torch.isfinite(ref).all(), f"{ctx}: ref 含非有限值"
    r_tol, a_tol = _PARITY_TOL[precision]
    if rtol is not None:
        r_tol = rtol
    if atol is not None:
        a_tol = atol
    try:
        torch.testing.assert_close(got, ref, rtol=r_tol, atol=a_tol)
    except AssertionError as exc:  # noqa: PERF203 — 只用于给失败加诊断
        diff = (got - ref).abs()
        rel = (diff / ref.abs().clamp_min(1e-300)).max().item()
        raise AssertionError(
            f"{ctx}: intensity 不一致 (precision={precision}, rtol={r_tol}, atol={a_tol}); "
            f"max_abs={diff.max().item():.3e}, max_rel={rel:.3e}\n{exc}"
        ) from exc


def _expected_precision_resolution(requested: str) -> dict | None:
    """按当前构建预测 resolveRuntimeSpec 的结果；None 表示应显式抛 RuntimeError。"""
    if ctpwa.backend() == "cpu":
        # CPU 构建固定全 double（precision 请求均映射 double，与 analysis 一致）。
        return {"precision": "double", "floatAmps": False, "dFFloat": False}
    build_prec = ctpwa.build_info()["precision"]
    if build_prec == "double":
        if requested in ("auto", "hybrid"):
            return {"precision": "hybrid", "floatAmps": True, "dFFloat": False}
        if requested == "double":
            return {"precision": "double", "floatAmps": False, "dFFloat": False}
        return None  # Phase 2A：double .so 上的全 float 档显式不支持
    # 原生 float .so（本地未构建；float CI 覆盖）：double 请求不可提精度。
    if requested == "double":
        return None
    return {"precision": "float", "floatAmps": True, "dFFloat": True}


def _align256(n: int) -> int:
    return (n + 255) & ~255


def _expected_workspace_layout(*, n_events: int, n_theta: int, n_amps: int,
                               n_polar: int, float_amps: bool,
                               d_f_float: bool) -> dict:
    """测试侧独立复算 workspace=theta+v_ext+upcast 三区口径（不引用生产实现）。

    - theta 区：align256(n_theta * sizeof(double))；
    - v_ext 区：align256(n_amps * sizeof(ctComplex))；原生 float .so 为 8B，其余 16B；
    - upcast 区：仅 double .so 的 hybrid/auto（floatAmps && !dFFloat）需要，
      align256(n_events * n_polar * n_amps * 16)；否则为 0；
    - intensity 输出 double[n_events] 是独立预算，不计入 workspace。
    """
    theta_region = _align256(n_theta * 8)
    v_ext_elem = 8 if (float_amps and d_f_float) else 16
    v_ext_region = _align256(n_amps * v_ext_elem)
    needs_upcast = float_amps and not d_f_float
    upcast_region = _align256(n_events * n_polar * n_amps * 16) if needs_upcast else 0
    v_ext_off = theta_region
    upcast_off = v_ext_off + v_ext_region
    return {
        "thetaOff": 0,
        "vExtOff": v_ext_off,
        "upcastOff": upcast_off,
        "total": upcast_off + upcast_region,
    }


def _assert_workspace_layout_consistent(p: dict, ctx: str) -> None:
    """lastPlan 的 workspaceLayoutsPerGpu 与 workspaceBytes*/intensityBytes* 自洽。"""
    layouts = p["workspaceLayoutsPerGpu"]
    assert isinstance(layouts, list) and len(layouts) == p["nGpus"] == 1, (
        f"{ctx}: workspaceLayoutsPerGpu 应为长度 nGpus=1 的 list，实际 {layouts!r}"
    )
    layout_keys = {"thetaOff", "vExtOff", "upcastOff", "total"}
    for i, lay in enumerate(layouts):
        assert isinstance(lay, dict) and set(lay) == layout_keys, (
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
    expected_wl = _expected_workspace_layout(
        n_events=p["nEvents"], n_theta=p["nTheta"], n_amps=p["nAmplitudes"],
        n_polar=p["nPolar"], float_amps=p["floatAmps"], d_f_float=p["dFFloat"],
    )
    assert layouts[0] == expected_wl, (
        f"{ctx}: workspace layout {layouts[0]} != 期望 {expected_wl} "
        "(theta+v_ext+upcast; intensity 独立)"
    )


# ---------------------------------------------------------------------------
# module fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def analyses():
    """按 (case, fit_mode) 缓存的 analysis 实例；模块结束统一 release。"""
    cache: dict[tuple[str, int], ctpwa.analysis] = {}

    def get(case: str, mode: int):
        key = (case, int(mode))
        if key not in cache:
            cache[key] = ctpwa.analysis(str(CONFIGS_DIR / CASE_FILES[case]), int(mode))
        return cache[key]

    yield get
    for ana in cache.values():
        try:
            ana.release()
        except Exception:  # noqa: BLE001 — 清理失败不应掩盖测试结论
            pass
    cache.clear()


@pytest.fixture(scope="module")
def runtime_env():
    """按 (case, mode) 缓存的 (info, plan, builder, evaluator)；仅用于本文件 parity/计划检查。

    隔离性/生命周期由 tests/test_runtime_isolation.py 用全新实例单独验证。
    """
    cache: dict[tuple[str, int], tuple] = {}

    def get(case: str, mode: int = 0):
        key = (case, int(mode))
        if key not in cache:
            info = _decay_info(case)
            plan = info.parameterPlan(int(mode))
            builder = ctpwa._internal.RuntimeBuilder(info, plan)
            ev = builder.makeEvaluator(_requested_spec())
            cache[key] = (info, plan, builder, ev)
        return cache[key]

    yield get
    cache.clear()
    gc.collect()


# ---------------------------------------------------------------------------
# 1) RuntimeSpec 构造、属性与非法输入
# ---------------------------------------------------------------------------

def test_runtime_spec_defaults_and_attribute_aliases():
    s = ctpwa._internal.RuntimeSpec()
    assert s.backend == "auto"
    assert s.precision == "auto"
    assert s.device == 0
    assert s.nGpus == 1
    assert s.n_gpus == 1
    assert s.batchSize == 0
    assert s.batch_size == 0
    assert s.batchMode is True
    assert s.mode == "batch"
    assert s.streaming is False
    assert s.hasEventLayout is False

    # 位置参数顺序 = (backend, device, precision, batch_size, n_gpus)
    s_pos = ctpwa._internal.RuntimeSpec("cpu", 0, "double", 32, 1)
    assert s_pos.backend == "cpu"
    assert s_pos.precision == "double"
    assert s_pos.device == 0
    assert s_pos.batch_size == 32 and s_pos.batchSize == 32
    assert s_pos.n_gpus == 1 and s_pos.nGpus == 1

    s_kw = ctpwa._internal.RuntimeSpec(backend="cuda", device=0, precision="hybrid",
                             batch_size=64, n_gpus=1)
    assert s_kw.backend == "cuda"
    assert s_kw.precision == "hybrid"
    assert s_kw.device == 0
    assert s_kw.batch_size == 64
    assert s_kw.n_gpus == 1

    # RuntimeSpec 是值对象快照：属性只读（不可运行后修改策略）。
    for attr, value in (("backend", "cuda"), ("precision", "double"),
                        ("device", 1), ("n_gpus", 2), ("nGpus", 2),
                        ("batch_size", 7), ("batchSize", 7), ("batchMode", False),
                        ("mode", "fit_resident"), ("streaming", True),
                        ("hasEventLayout", True)):
        with pytest.raises(AttributeError):
            setattr(s, attr, value)


@pytest.mark.parametrize(
    "kw",
    [
        {"backend": "gpu"},
        {"backend": "opencl"},
        {"backend": ""},
        {"precision": "fp64"},
        {"precision": "single"},
        {"precision": "half"},
        {"precision": ""},
        {"mode": "mcmc"},
        {"mode": ""},
    ],
)
def test_runtime_spec_rejects_invalid_strings(kw):
    with pytest.raises(ValueError):
        ctpwa._internal.RuntimeSpec(**kw)


@pytest.mark.parametrize(
    "kw",
    [
        {"backend": 1},
        {"backend": None},
        {"precision": 2},
        {"precision": None},
        {"device": "0"},
        {"device": 1.0},
        {"n_gpus": "1"},
        {"n_gpus": None},
        {"batch_size": "10"},
        {"batch_size": 1.5},
        {"mode": 1},
    ],
)
def test_runtime_spec_rejects_invalid_types(kw):
    with pytest.raises(TypeError):
        ctpwa._internal.RuntimeSpec(**kw)


@pytest.mark.parametrize(
    "kw",
    [
        {"device": -1},
        {"n_gpus": 0},
        {"n_gpus": -1},
        {"batch_size": -1},
    ],
)
def test_runtime_spec_rejects_invalid_resource_values(kw):
    with pytest.raises(ValueError):
        ctpwa._internal.RuntimeSpec(**kw)


# ---------------------------------------------------------------------------
# 2) 无 analysis / 数据文件的 runtime 构建与强度
# ---------------------------------------------------------------------------

def test_runtime_builds_and_evaluates_without_data_files(tmp_path):
    """G2A 核心：声明的 data/phsp/bkg 全不存在时，仅凭 DecayInfo+ParameterPlan
    仍能构建 RuntimeBuilder/AmpEvaluator 并返回有限强度；analysis 才要求数据文件。"""
    base = (CONFIGS_DIR / "simple.yml").read_text(encoding="utf-8")
    missing = {k: tmp_path / f"missing_{k}.dat" for k in ("data", "phsp", "bkg")}
    text = (
        base.replace("./data/test_data.dat", str(missing["data"]))
        .replace("./data/test_phsp.dat", str(missing["phsp"]))
        .replace("./data/test_sideband.dat", str(missing["bkg"]))
    )
    cfg = tmp_path / "simple_no_data.yml"
    cfg.write_text(text, encoding="utf-8")
    for p in missing.values():
        assert not p.exists(), f"测试前提失败：{p} 不应存在"

    info = ctpwa.decayinfo(str(cfg))
    assert info.isValid(), f"缺数据文件不应使静态模型无效: {info.errors()}"
    assert info.errors() == []

    # 反证：该 config 确实是 analysis 无法初始化的“无数据”配置。
    with pytest.raises(RuntimeError):
        ctpwa.analysis(str(cfg), 0)

    mom = _load_momenta(9)
    plan0 = info.parameterPlan(0)
    plan1 = info.parameterPlan(1)
    assert plan0.nVector() == plan1.nVector() and plan0.nTheta() == plan1.nTheta()
    params = _make_params(plan0, seed=3, theta_shift=0.05, v0=0.9 - 0.2j)

    # 所有 plan 指定形式（None → FREEPARAMS、int、ParameterizationSpec、ParameterPlan）
    # 都不应触碰数据文件。
    spec_forms = [
        (None, plan0),
        (0, plan0),
        (ctpwa._internal.ParameterizationSpec.FREEPARAMS, plan0),
        (plan0, plan0),
        (1, plan1),
        (ctpwa._internal.ParameterizationSpec.VSPACE, plan1),
        (plan1, plan1),
    ]
    for plan_arg, plan in spec_forms:
        builder = (ctpwa._internal.RuntimeBuilder(info) if plan_arg is None
                   else ctpwa._internal.RuntimeBuilder(info, plan_arg))
        assert list(builder.finalStateOrder) == FINAL_STATE_ORDER
        assert builder.nVector == plan.nVector()
        assert builder.nTheta == plan.nTheta()
        assert builder.nAmplitudes == plan.profile.nAmplitudes
        ev = builder.makeEvaluator(_requested_spec())
        out = ev.intensity(mom, params)
        _assert_intensity_tensor(out, 9, f"no-data plan_arg={plan_arg!r}")
        assert float(out.max()) > 0.0, "generic coupling 应产生正强度"

    # 输入形式：嵌套 list 与 CPU float64 Tensor 等价。
    builder = ctpwa._internal.RuntimeBuilder(info, plan0)
    ev = builder.makeEvaluator(_requested_spec())
    out_tensor = ev.intensity(mom[:4], params)
    out_list = ev.intensity(mom[:4].tolist(), params.tolist())
    _assert_intensity_tensor(out_tensor, 4, "no-data tensor input")
    _assert_intensity_tensor(out_list, 4, "no-data nested-list input")
    _assert_close(out_list, out_tensor, ev.resolvedSpec["precision"],
                  "tensor vs nested-list intensity", rtol=1e-12, atol=1e-12)

    # 运行期确实没有创建/修复数据文件。
    for p in missing.values():
        assert not p.exists(), f"runtime 不应写出/创建数据文件 {p}"


# ---------------------------------------------------------------------------
# 3) RuntimeSpec 解析、精度档与不支持组合
# ---------------------------------------------------------------------------

def test_runtime_spec_resolution_matches_build_backend():
    info = _decay_info("simple")
    builder = ctpwa._internal.RuntimeBuilder(info)

    # 默认（无参 / None）自动匹配当前构建后端。
    for ev in (builder.makeEvaluator(), builder.makeEvaluator(None)):
        res = ev.resolvedSpec
        assert set(res) == _RESOLVED_KEYS, f"resolvedSpec 键集合异常: {sorted(res)}"
        assert res["backend"] == ctpwa.backend()
        assert res["isCuda"] is (ctpwa.backend() == "cuda")
        assert res["device"] == 0
        assert res["nGpus"] == 1
        assert res["precision"] in ("double", "hybrid", "float")
        assert res["floatAmps"] is (res["precision"] != "double")
        assert res["dFFloat"] is (res["precision"] == "float")
        spec = ev.spec
        assert isinstance(spec, ctpwa._internal.RuntimeSpec)
        assert (spec.backend, spec.precision, spec.device, spec.n_gpus,
                spec.batch_size, spec.batchMode) == ("auto", "auto", 0, 1, 0, True)

    # 显式 backend 与当前构建一致时解析成功。
    ev = builder.makeEvaluator(_requested_spec())
    res = ev.resolvedSpec
    assert res["backend"] == _runtime_backend()
    assert ev.spec.backend == _runtime_backend()
    assert ev.spec.precision == "auto"


@pytest.mark.parametrize("precision", ["auto", "hybrid", "double", "float"])
def test_runtime_spec_precision_resolution(precision):
    info = _decay_info("simple")
    builder = ctpwa._internal.RuntimeBuilder(info)
    spec = _requested_spec(precision=precision)
    expected = _expected_precision_resolution(precision)

    if expected is None:
        with pytest.raises(RuntimeError):
            builder.makeEvaluator(spec)
        with pytest.raises(RuntimeError):
            builder.makeRuntime(spec)
        return

    ev = builder.makeEvaluator(spec)
    res = ev.resolvedSpec
    assert res["backend"] == ctpwa.backend()
    assert res["isCuda"] is (ctpwa.backend() == "cuda")
    assert res["device"] == 0 and res["nGpus"] == 1
    assert res["precision"] == expected["precision"]
    assert res["floatAmps"] is expected["floatAmps"]
    assert res["dFFloat"] is expected["dFFloat"]
    # 请求的 spec 保留在 ev.spec 上（不因解析被改写）。
    assert ev.spec.backend == _runtime_backend()
    assert ev.spec.precision == precision
    assert ev.spec.device == 0 and ev.spec.n_gpus == 1 and ev.spec.batch_size == 0

    if precision == "auto":
        rt = builder.makeRuntime(spec)
        assert rt.resolvedSpec == res

    # 每个实际支持的精度档都必须真能求强度并返回有限值。
    params = _make_params(info.parameterPlan(0), seed=4, theta_shift=0.03)
    out = ev.intensity(_load_momenta(5), params)
    _assert_intensity_tensor(out, 5, f"precision={precision}")
    assert float(out.max()) > 0.0


def test_runtime_spec_rejects_unsupported_combinations():
    info = _decay_info("simple")
    builder = ctpwa._internal.RuntimeBuilder(info)
    cur = _runtime_backend()
    bad_cases = [
        ("backend_mismatch", dict(backend="cuda" if cur == "cpu" else "cpu")),
        ("n_gpus=2", dict(n_gpus=2)),
        ("n_gpus=3", dict(n_gpus=3)),
        ("device=1", dict(device=1)),
        ("device=2", dict(device=2)),
    ]
    for label, kw in bad_cases:
        spec = ctpwa._internal.RuntimeSpec(
            backend=kw.get("backend", cur),
            device=kw.get("device", 0),
            precision="auto",
            batch_size=0,
            n_gpus=kw.get("n_gpus", 1),
        )
        for maker_name in ("makeEvaluator", "makeRuntime"):
            maker = getattr(builder, maker_name)
            with pytest.raises(RuntimeError) as excinfo:
                maker(spec)
            assert str(excinfo.value).strip(), f"{label}/{maker_name} 错误信息为空"

    # 非 RuntimeSpec/None 参数显式 TypeError。
    for bad in ("auto", {"backend": "cpu"}, 1):
        with pytest.raises(TypeError):
            builder.makeEvaluator(bad)
        with pytest.raises(TypeError):
            builder.makeRuntime(bad)


# ---------------------------------------------------------------------------
# 4) RuntimeBuilder 参数计划选择与 program summary
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("case", PARITY_CASES)
@pytest.mark.parametrize("mode", [0, 1], ids=["FREEPARAMS", "VSPACE"])
def test_runtime_builder_program_summary_matches_plan(case, mode):
    info = _decay_info(case)
    plan = info.parameterPlan(mode)
    builder = ctpwa._internal.RuntimeBuilder(info, mode)
    summ = builder.programSummary
    assert isinstance(summ, dict)
    assert set(summ) == _SUMMARY_KEYS, f"programSummary 键集合异常: {sorted(summ)}"
    assert summ["nVector"] == plan.nVector() == builder.nVector
    assert summ["nTheta"] == plan.nTheta() == builder.nTheta
    assert summ["nAmplitudes"] == plan.profile.nAmplitudes == builder.nAmplitudes
    assert summ["finalStateOrder"] == FINAL_STATE_ORDER
    assert summ["paramNames"] == plan.paramNames()
    assert summ["nChains"] == plan.profile.nChains == builder.profile.nChains
    assert summ["nBlocks"] == plan.profile.nBlocks == builder.profile.nBlocks
    assert summ["nPolarizations"] == builder.nPolarizations
    assert summ["nPolarizations"] >= 1
    assert summ["nPolarizationsTotal"] >= summ["nPolarizations"]
    # builder.profile 与静态模型 Profile 一致（参数化无关）。
    assert builder.profile.nChains == info.profile().nChains
    assert builder.profile.nWaves == info.profile().nWaves
    assert builder.profile.nAmplitudes == info.profile().nAmplitudes
    assert builder.profile.nTheta == info.profile().nTheta
    assert builder.finalStateOrder == FINAL_STATE_ORDER


def test_runtime_builder_accepts_all_plan_argument_forms():
    info = _decay_info("with_trans")
    Spec = ctpwa._internal.ParameterizationSpec
    forms = {
        0: [None, 0, Spec.FREEPARAMS, info.parameterPlan(0)],
        1: [1, Spec.VSPACE, info.parameterPlan(1)],
    }
    summaries = {}
    for mode, args in forms.items():
        plan = info.parameterPlan(mode)
        mode_summaries = []
        for arg in args:
            builder = (ctpwa._internal.RuntimeBuilder(info) if arg is None
                       else ctpwa._internal.RuntimeBuilder(info, arg))
            assert builder.nVector == plan.nVector()
            assert builder.nTheta == plan.nTheta()
            mode_summaries.append(builder.programSummary)
        assert mode_summaries, f"mode {mode} 无 plan 形式"
        for summ in mode_summaries:
            assert summ == mode_summaries[0], (
                f"mode {mode}: 不同 plan 传参形式产生不同 AmpProgram"
            )
        summaries[mode] = mode_summaries[0]

    # 同一 DecayInfo 下 VSPACE 只改耦合映射/参数名，不改物理计数与 theta。
    assert summaries[0]["nAmplitudes"] == summaries[1]["nAmplitudes"]
    assert summaries[0]["nChains"] == summaries[1]["nChains"]
    assert summaries[0]["nBlocks"] == summaries[1]["nBlocks"]
    assert summaries[0]["nTheta"] == summaries[1]["nTheta"]
    assert summaries[0]["nVector"] == summaries[1]["nVector"]
    assert summaries[0]["paramNames"] != summaries[1]["paramNames"], (
        "with_trans 的 FREEPARAMS/VSPACE 耦合参数名应不同"
    )
    assert summaries[0]["paramNames"] == info.parameterPlan(0).paramNames()
    assert summaries[1]["paramNames"] == info.parameterPlan(1).paramNames()

    # 非法 plan 参数：非法 int → ValueError；非法类型 → TypeError。
    with pytest.raises(ValueError):
        ctpwa._internal.RuntimeBuilder(info, 2)
    with pytest.raises(ValueError):
        ctpwa._internal.RuntimeBuilder(info, -1)
    for bad in (1.5, "VSPACE", [0], {"spec": 0}):
        with pytest.raises(TypeError):
            ctpwa._internal.RuntimeBuilder(info, bad)


# ---------------------------------------------------------------------------
# 5) 强度 parity：runtime.intensity vs analysis.getIntensity
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("mode", [0, 1], ids=["FREEPARAMS", "VSPACE"])
@pytest.mark.parametrize("case", PARITY_CASES)
def test_intensity_parity_with_analysis(case, mode, analyses, runtime_env):
    info, plan, builder, ev = runtime_env(case, mode)
    ana = analyses(case, mode)
    assert ana.getNVector() == plan.nVector() == ev.nVector()
    assert ana.getNFreeTheta() == plan.nTheta() == ev.nTheta()
    assert list(builder.finalStateOrder) == FINAL_STATE_ORDER

    mom = _load_momenta(16)
    precision = ev.resolvedSpec["precision"]

    # 两组参数：nominal（v/theta 初值）与 varied（耦合改变 + theta 偏移）。
    p_base = _make_params(plan, seed=11, theta_shift=0.0, v0=1.0 + 0.0j)
    p_var = _make_params(plan, seed=23, theta_shift=0.12, v0=0.8 - 0.3j)
    assert not torch.equal(p_base, p_var), "测试参数组应不同"

    for tag, params in (("base", p_base), ("varied", p_var)):
        got = ev.intensity(mom, params)
        ref = ana.getIntensity(mom, params.to(_analysis_device()))
        _assert_intensity_tensor(got, 16, f"{case}/mode{mode}/{tag} runtime")
        _assert_intensity_tensor(ref, 16, f"{case}/mode{mode}/{tag} analysis")
        assert float(ref.max()) > 0.0 and float(got.max()) > 0.0
        _assert_close(got, ref, precision, f"{case}/mode{mode}/{tag}")

    # 参数化模式本身不改变物理（本组 config 的 FREEPARAMS/VSPACE 映射等值）：
    # 同一 params 下两种 mode 的 runtime 结果一致（由构造参数检查，而非依赖缓存）。
    if mode == 1:
        plan0 = info.parameterPlan(0)
        ev0 = runtime_env(case, 0)[3]
        got0 = ev0.intensity(mom, p_base)
        got1 = ev.intensity(mom, p_base)
        # 仅当两 plan 的耦合映射数值等价（nVector 相同且 ratio/chain 相同）时比较；
        # 本组 4 个 config 均满足。用 programSummary.paramNames 不同但强度应相同。
        assert plan0.nVector() == plan.nVector()
        _assert_close(got1, got0, precision, f"{case}/FREEPARAMS vs VSPACE")


@pytest.mark.parametrize("mode", [0, 1], ids=["FREEPARAMS", "VSPACE"])
def test_theta_variation_changes_intensity_and_keeps_parity(mode, analyses, runtime_env):
    """θ 变化必须改变 intensity，且改 θ 后仍与 analysis.getIntensity 一致。"""
    info, plan, builder, ev = runtime_env("simple", mode)
    ana = analyses("simple", mode)
    mom = _load_momenta(17)
    precision = ev.resolvedSpec["precision"]
    nv = plan.nVector()
    assert plan.nTheta() > 0

    p_theta0 = _make_params(plan, seed=5, theta_shift=0.0)
    p_theta1 = _make_params(plan, seed=5, theta_shift=0.12)
    assert torch.equal(p_theta0[:2 * nv], p_theta1[:2 * nv]), "应只改变 theta"
    assert not torch.equal(p_theta0[2 * nv:], p_theta1[2 * nv:])

    I0 = ev.intensity(mom, p_theta0)
    I1 = ev.intensity(mom, p_theta1)
    _assert_intensity_tensor(I0, 17, f"simple/mode{mode}/theta0")
    _assert_intensity_tensor(I1, 17, f"simple/mode{mode}/theta1")
    rel_change = ((I1 - I0).abs() / I0.abs().clamp_min(1e-300)).max().item()
    assert rel_change > 1e-3, (
        f"simple/mode{mode}: θ 偏移几乎未改变 intensity（max rel {rel_change:.3e}）"
    )

    for tag, params, got in (("theta0", p_theta0, I0), ("theta1", p_theta1, I1)):
        ref = ana.getIntensity(mom, params.to(_analysis_device()))
        _assert_close(got, ref, precision, f"simple/mode{mode}/{tag}")


# ---------------------------------------------------------------------------
# 6) lastPlan 摘要与 batch 计划一致性
# ---------------------------------------------------------------------------

def test_last_plan_reflects_actual_batch(runtime_env):
    info, plan, builder, ev = runtime_env("constraints_fix", 0)
    res = ev.resolvedSpec
    req = ev.spec
    params = _make_params(plan, seed=13, theta_shift=0.04)
    order = list(builder.finalStateOrder)
    n_amp = builder.nAmplitudes
    n_polar = builder.nPolarizations
    amp_elem = 8 if res["floatAmps"] else 16
    assert amp_elem == (8 if res["precision"] != "double" else 16)

    for n in (7, 16, 3):
        mom = _load_momenta(n, order)
        out = ev.intensity(mom, params)
        _assert_intensity_tensor(out, n, f"lastPlan N={n}")
        p = ev.lastPlan
        assert isinstance(p, dict)
        assert set(p) == _PLAN_KEYS, f"lastPlan 键集合异常: {sorted(p)}"
        assert p["nEvents"] == n
        assert p["nGpus"] == 1
        assert p["nAmplitudes"] == n_amp == info.profile().nAmplitudes
        assert p["nPolar"] == n_polar
        assert p["nTheta"] == plan.nTheta() == info.profile().nTheta
        assert p["ampElemBytes"] == amp_elem
        assert p["eventsPerGpu"] == [n]
        assert p["eventsOffsets"] == [[0, n]]
        assert p["ampOffsets"] == [[0, n * n_polar * n_amp]]
        assert p["ampTableBytes"] == n * n_polar * n_amp * amp_elem
        assert p["ampBytesPerGpu"] == [p["ampTableBytes"]]
        assert p["intensityBytes"] == n * 8
        assert p["intensityBytesPerGpu"] == [n * 8]
        assert p["workspaceBytes"] > 0, "非空 batch 的 workspace 预算应 > 0"
        assert p["workspaceBytesPerGpu"] == [p["workspaceBytes"]]
        _assert_workspace_layout_consistent(p, f"lastPlan N={n}")
        assert p["floatAmps"] is res["floatAmps"]
        assert p["dFFloat"] is res["dFFloat"]
        assert p["precision"] == res["precision"]
        assert p["resolved"] == res
        ps = p["spec"]
        assert isinstance(ps, ctpwa._internal.RuntimeSpec)
        assert (ps.backend, ps.precision, ps.device, ps.n_gpus, ps.batch_size) == (
            req.backend, req.precision, req.device, req.n_gpus, req.batch_size
        )
        # lastPlan 是只读快照副本：改它不能污染 runtime 的下一轮读取。
        p["nEvents"] = -999
        p["workspaceLayoutsPerGpu"][0]["total"] = -1
        p["workspaceLayoutsPerGpu"].clear()
        assert ev.lastPlan["nEvents"] == n
        assert ev.lastPlan["workspaceLayoutsPerGpu"][0]["total"] == ev.lastPlan["workspaceBytes"]

    # lastPlan 的 per-GPU 字节总量自洽。
    p = ev.lastPlan
    assert sum(p["ampBytesPerGpu"]) == p["ampTableBytes"]
    assert sum(p["intensityBytesPerGpu"]) == p["intensityBytes"]
    assert sum(p["workspaceBytesPerGpu"]) == p["workspaceBytes"]
    assert sum(lay["total"] for lay in p["workspaceLayoutsPerGpu"]) == p["workspaceBytes"]
    assert len(p["eventsPerGpu"]) == p["nGpus"] == 1
    assert len(p["eventsOffsets"]) == p["nGpus"] == 1
    assert len(p["ampOffsets"]) == p["nGpus"] == 1


def test_runtime_batch_size_limit_and_empty_batch(runtime_env):
    info, plan, builder, _ = runtime_env("simple", 0)
    params = _make_params(plan, seed=19, theta_shift=0.02)
    amp_elem = 8 if _expected_precision_resolution("auto")["floatAmps"] else 16

    # batch_size > 0：N <= batch_size 正常；N > batch_size 显式报错（2A 不做内部再分块）。
    ev = builder.makeEvaluator(_requested_spec(batch_size=5))
    assert ev.spec.batch_size == 5
    mom5 = _load_momenta(5)
    out5 = ev.intensity(mom5, params)
    _assert_intensity_tensor(out5, 5, "batch_size=5 N=5")
    p5 = ev.lastPlan
    assert p5["nEvents"] == 5
    assert p5["ampElemBytes"] == amp_elem
    assert p5["ampTableBytes"] == 5 * builder.nPolarizations * builder.nAmplitudes * amp_elem
    assert p5["intensityBytes"] == 5 * 8
    assert p5["workspaceBytes"] > 0
    _assert_workspace_layout_consistent(p5, "batch_size=5 N=5")

    mom6 = _load_momenta(6)
    with pytest.raises(RuntimeError):
        ev.intensity(mom6, params)
    # 失败后仍可继续使用合法 batch。
    out5_again = ev.intensity(mom5, params)
    _assert_close(out5_again, out5, ev.resolvedSpec["precision"],
                  "batch_size 超限报错后恢复", rtol=1e-12, atol=1e-12)

    # batch_size == 0：无上限。
    ev_unbounded = builder.makeEvaluator(_requested_spec(batch_size=0))
    out12 = ev_unbounded.intensity(_load_momenta(12), params)
    _assert_intensity_tensor(out12, 12, "batch_size=0 N=12")

    # 空 batch：返回空 CPU float64 [0]；tensor 与空列表形式都接受。
    z = torch.zeros((0, len(builder.finalStateOrder), 4), dtype=torch.float64)
    out_empty = ev_unbounded.intensity(z, params)
    assert isinstance(out_empty, torch.Tensor)
    assert out_empty.device.type == "cpu" and out_empty.dtype == torch.float64
    assert out_empty.shape == (0,)
    out_empty_list = ev_unbounded.intensity([], params)
    assert isinstance(out_empty_list, torch.Tensor)
    assert out_empty_list.shape == (0,) and out_empty_list.dtype == torch.float64
    assert out_empty_list.device.type == "cpu"
    p_empty = ev_unbounded.lastPlan
    assert p_empty["nEvents"] == 0
    assert p_empty["workspaceBytes"] > 0, "空 batch 仍有 theta/v_ext workspace 区"
    _assert_workspace_layout_consistent(p_empty, "empty batch lastPlan")


# ---------------------------------------------------------------------------
# 7) AmplitudeRuntime 内部拟合接口（不暴露 workspace 指针）
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("case", ["simple", "constraints_fix", "with_trans"])
def test_amplitude_runtime_internal_interface(case, runtime_env):
    info, plan, builder, ev_ref = runtime_env(case, 0)
    spec = _requested_spec()
    rt = builder.makeRuntime(spec)
    precision = rt.resolvedSpec["precision"]

    # Python 暴露面：内部求值接口可用，但不暴露 workspace/ampCalc/runtime 指针。
    public = {n for n in dir(rt) if not n.startswith("_")}
    for required in ("intensity", "evaluateAmplitudes", "amplitudeDerivatives",
                     "nVector", "nTheta", "spec", "resolvedSpec", "lastPlan"):
        assert required in public, f"AmplitudeRuntime 缺少 {required}"
    for forbidden in ("ampCalc", "amp_calc", "workspace", "workspacePtr",
                      "runtime", "impl", "program", "getAmpCalc", "getWorkspace"):
        assert forbidden not in public, f"AmplitudeRuntime 不应公开 {forbidden}"
        assert not hasattr(rt, forbidden), f"AmplitudeRuntime 不应有属性 {forbidden}"
    # Phase 2C：FitExecutionPlan 只读诊断/字节报告（内部/不稳定；不含指针/缓冲）。
    phase2c_reports = {
        "hasFitPlan", "fitPlan", "fitRuntimeCacheBytesPerGpu",
        "fitAmpCalcCacheBytesPerGpu", "fitCasAuxPeakBytesPerGpu",
        "fitSlTablePeakBytesPerGpu", "fitSlScratchPeakBytesPerGpu",
        # v2.1：唯一 scan context 的只读内存报告（内部/不稳定；不含指针/缓冲）。
        "fitScanRuntimeCacheBytesPerGpu", "fitScanSlTablePeakBytesPerGpu",
        "fitScanSlAuxPeakBytesPerGpu", "fitScanSlScratchPeakBytesPerGpu",
        "fitScanAmpCalcCacheBytesPerGpu", "fitScanReduceScratchBytesPerGpu",
        # v2.2：batch API 上下文（懒建；仅 device 0）只读内存报告。
        "fitBatchApiCachePeakBytesPerGpu",
    }
    assert all(
        not any(tok in n.lower() for tok in ("workspace", "ampcalc", "amp_calc", "buffer"))
        for n in public if n not in phase2c_reports
    ), f"AmplitudeRuntime 公开面泄漏内部缓冲/workspace: {sorted(public)}"

    assert rt.nVector() == builder.nVector == plan.nVector()
    assert rt.nTheta() == builder.nTheta == plan.nTheta()
    assert rt.spec.backend == spec.backend and rt.spec.precision == spec.precision
    assert set(rt.resolvedSpec) == _RESOLVED_KEYS

    mom = _load_momenta(11, list(builder.finalStateOrder))
    params = _make_params(plan, seed=21, theta_shift=0.07)
    other_mom = _load_momenta(4, list(builder.finalStateOrder))

    # evaluateAmplitudes 是 void；A 表保留在本 runtime workspace（不返回指针）。
    assert rt.evaluateAmplitudes(mom, params) is None
    assert rt.lastPlan["nEvents"] == 11
    assert rt.lastPlan["ampTableBytes"] > 0

    I_rt = rt.intensity(mom, params)
    I_ev = ev_ref.intensity(mom, params)
    _assert_intensity_tensor(I_rt, 11, f"{case} AmplitudeRuntime.intensity")
    _assert_close(I_rt, I_ev, precision, f"{case} AmplitudeRuntime vs AmpEvaluator",
                  rtol=1e-12, atol=1e-12)
    assert rt.lastPlan["nEvents"] == 11

    # ∂A/∂θ 布局：每 program block 一项（含 nFree=0），按 block 顺序。
    blocks = rt.amplitudeDerivatives(mom, params)
    assert isinstance(blocks, list)
    n_blocks = builder.profile.nBlocks
    assert len(blocks) == n_blocks, f"{case}: derivative blocks {len(blocks)} != nBlocks {n_blocks}"
    assert [b.blockIndex for b in blocks] == list(range(n_blocks))
    own_by_block: dict[int, list[int]] = {}
    for gi, slot in enumerate(plan.theta.slots):
        own_by_block.setdefault(int(slot.blockIndex), []).append(gi)
    assert all(idx < n_blocks for idx in own_by_block), (
        f"{case}: theta slot blockIndex 越界: {sorted(own_by_block)}"
    )
    covered: set[int] = set()
    for b in blocks:
        assert isinstance(b, ctpwa._internal.AmplitudeDerivativeBlock)
        assert isinstance(b.blockIndex, int)
        assert isinstance(b.site, int) and 0 <= b.site < builder.nAmplitudes
        assert isinstance(b.nSl, int) and b.nSl >= 1
        free = list(b.freeGlobalIndices)
        assert b.nFree == len(free), (
            f"{case}: block {b.blockIndex} nFree={b.nFree} != len(freeGlobalIndices)={len(free)}"
        )
        assert len(free) == len(set(free)), f"{case}: block {b.blockIndex} free 下标重复"
        assert all(0 <= i < plan.nTheta() for i in free), (
            f"{case}: block {b.blockIndex} free 下标越界: {free}"
        )
        own = own_by_block.get(b.blockIndex, [])
        assert free[:len(own)] == own, (
            f"{case}: block {b.blockIndex} 自身 theta 槽应位于 freeGlobalIndices 前缀; "
            f"own={own}, free={free}"
        )
        if case in ("simple", "constraints_fix"):
            # 这两组 config 无 var_equal ghost；freeGlobalIndices 应恰等于自身槽位。
            assert free == own, f"{case}: block {b.blockIndex} 非 ghost 配置出现额外 free 槽: {free}"
        covered.update(free)

    assert set(range(plan.nTheta())) <= covered, (
        f"{case}: 并非所有 theta 槽都被 derivative block 覆盖: missing={sorted(set(range(plan.nTheta())) - covered)}"
    )
    assert rt.lastPlan["nEvents"] == 11

    # 与其它 evaluator 交错调用后，本 runtime 状态仍正确（不共享可变缓冲）。
    _ = ev_ref.intensity(other_mom, params)
    I_rt_again = rt.intensity(mom, params)
    _assert_close(I_rt_again, I_rt, precision, f"{case} AmplitudeRuntime 交错后",
                  rtol=1e-12, atol=1e-12)
    assert rt.lastPlan["nEvents"] == 11


# ---------------------------------------------------------------------------
# 8) AmpEvaluator owning / move-only / 窄接口 / 输入校验
# ---------------------------------------------------------------------------

def _build_evaluator_from_temporary_info(cfg: Path, spec) -> ctpwa._internal.AmpEvaluator:
    """临时 DecayInfo/RuntimeBuilder 构造后立即销毁，只返回 evaluator。"""
    info = ctpwa.decayinfo(str(cfg))
    assert info.isValid(), info.errors()
    builder = ctpwa._internal.RuntimeBuilder(info, 0)
    return builder.makeEvaluator(spec)


def test_amp_evaluator_is_move_only_owning_narrow_facade():
    info = _decay_info("simple")
    builder = ctpwa._internal.RuntimeBuilder(info)

    # 工厂返回对象可用；构造它的临时 builder/DecayInfo 销毁后仍可用（owning facade）。
    ev = _build_evaluator_from_temporary_info(CONFIGS_DIR / CASE_FILES["simple"],
                                              _requested_spec())
    gc.collect()
    mom = _load_momenta(6)
    params = _make_params(info.parameterPlan(0), seed=17, theta_shift=0.04)
    out = ev.intensity(mom, params)
    _assert_intensity_tensor(out, 6, "owning evaluator after builder dropped")
    assert ev.nVector() == 1 and ev.nTheta() == 2

    # 不可 copy（move-only）。
    for copy_fn in (copy.copy, copy.deepcopy):
        with pytest.raises((TypeError, AttributeError)):
            copy_fn(ev)

    # 只能由 RuntimeBuilder 工厂构建的 owning 对象，不能从 Python 默认构造空壳。
    with pytest.raises(TypeError):
        ctpwa._internal.AmpEvaluator()
    with pytest.raises(TypeError):
        ctpwa._internal.AmplitudeRuntime()

    # 公共窄接口：只允许强度求值与只读元信息；无 workspace/runtime/ampCalc 访问器，
    # 也没有 .program 暴露（program 只以只读摘要 programSummary 呈现）。
    public = {n for n in dir(ev) if not n.startswith("_")}
    required = {"intensity", "nVector", "nTheta", "spec", "resolvedSpec", "lastPlan"}
    assert required <= public, f"AmpEvaluator 缺少公开接口 {sorted(required - public)}"
    forbidden = {
        "ampCalc", "amp_calc", "workspace", "workspacePtr", "runtime", "impl",
        "evaluateAmplitudes", "amplitudeDerivatives", "derivatives", "program",
        "getAmpCalc", "getWorkspace", "getRuntime", "rawBuffer", "deviceBuffer",
    }
    leaked = public & forbidden
    assert not leaked, f"AmpEvaluator 暴露了 owning/内部接口: {sorted(leaked)}"
    for name in forbidden:
        assert not hasattr(ev, name), f"AmpEvaluator 不应有属性 {name}"
    assert all(
        not any(tok in n.lower() for tok in
                ("workspace", "ampcalc", "amp_calc", "buffer", "runtime", "impl"))
        for n in public
    ), f"AmpEvaluator 公开面含内部/workspace 名称: {sorted(public)}"

    # programSummary（若暴露）只是只读摘要，不含 workspace/data 路径/内部句柄。
    if hasattr(ev, "programSummary"):
        summary = ev.programSummary
        assert isinstance(summary, dict)
        assert set(summary) == _SUMMARY_KEYS, f"programSummary 键集合异常: {sorted(summary)}"
        assert summary["nVector"] == ev.nVector() == builder.nVector
        assert summary["nTheta"] == ev.nTheta() == builder.nTheta
        assert summary["finalStateOrder"] == FINAL_STATE_ORDER
        assert summary["paramNames"] == info.parameterPlan(0).paramNames()
        flat = " ".join(str(v).lower() for v in summary.values())
        for bad_tok in ("workspace", "ampcalc", "d_all_", "cuda", "deviceptr"):
            assert bad_tok not in flat, f"programSummary 泄漏内部信息 {bad_tok}: {summary}"

    # 仍可用：再次求值与 spec/plan 读取正常。
    out2 = ev.intensity(mom, params)
    _assert_close(out2, out, ev.resolvedSpec["precision"], "evaluator repeat",
                  rtol=1e-12, atol=1e-12)
    assert ev.lastPlan["nEvents"] == 6
    assert ev.resolvedSpec["backend"] == ctpwa.backend()


def test_runtime_intensity_input_contract_errors(runtime_env):
    info, plan, builder, ev = runtime_env("simple", 0)
    mom = _load_momenta(5)
    params = _make_params(plan, seed=29, theta_shift=0.02)

    # 参数长度错误（少/多）。
    for bad_params in (params[:-1], torch.cat([params, params[:1]])):
        with pytest.raises((RuntimeError, ValueError)):
            ev.intensity(mom, bad_params)
    # 末态数与 finalStateOrder 不符。
    with pytest.raises((RuntimeError, ValueError)):
        ev.intensity(mom[:, :2, :].contiguous(), params)
    # 非法 dtype / 维度：binding/运行期显式失败。
    with pytest.raises((RuntimeError, TypeError)):
        ev.intensity(mom.float(), params)
    with pytest.raises((RuntimeError, TypeError)):
        ev.intensity(mom, params.float())
    with pytest.raises((RuntimeError, ValueError, TypeError)):
        ev.intensity(mom[0], params)

    # 失败后 evaluator 仍可对合法输入求值。
    out = ev.intensity(mom, params)
    _assert_intensity_tensor(out, 5, "recover after invalid inputs")
    assert float(out.max()) > 0.0
