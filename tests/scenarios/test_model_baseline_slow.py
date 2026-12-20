"""L3 慢配置静态模型 golden（no_trans/with_trans/with_deep_trans/trans_multi*）。

慢配置的 analysis 初始化在 CPU 上每个 ~5–16 s；golden 仍覆盖所有配置的
DecayInfo（快速层 functional/test_static_model_baseline.py），本文件只做
**opt-in** 的 analysis/AmpCalc golden + VSPACE + 交叉校验：

    CTPWA_BASELINE_SLOW=1 python3 -m pytest tests/scenarios/test_model_baseline_slow.py -q

未设置 ``CTPWA_BASELINE_SLOW=1`` 时整个文件 skip（标 ``slow``）。
抓的 bug：慢配置的 coupling map / theta slots / free blocks / profile 相对
``tests/baselines/static_model_baseline.json`` 漂移（golden 由
scripts/capture_static_model_baseline.py 捕获）。
迁移自 tests/test_static_model_baseline.py::test_analysis_golden_slow_configs_opt_in。
"""

from __future__ import annotations

import json
import math
import os

import pytest
import torch

import ctpwa

from support.paths import BASELINES_DIR, CONFIGS_DIR

GOLDEN = json.loads(
    (BASELINES_DIR / "static_model_baseline.json").read_text(encoding="utf-8")
)
SLOW_CONFIGS = list(GOLDEN["capture_meta"]["golden_scope"]["slow_opt_in_configs"])

# Same probe as scripts/capture_static_model_baseline.py.
PROBE_REAL_BASE = 0.7
PROBE_REAL_STEP = 0.2
PROBE_IMAG_BASE = -0.3
PROBE_IMAG_STEP = 0.1
LINEARITY_TOL = 1e-9

pytestmark = pytest.mark.slow


# ---------------------------------------------------------------------------
# Helpers (ported from the previous monolithic static-baseline test)
# ---------------------------------------------------------------------------
def _plain(value):
    """Convert torch/numpy/containers to plain Python values for comparison."""
    if isinstance(value, (bool, int, float, str)) or value is None:
        return value
    if isinstance(value, complex):
        return [float(value.real), float(value.imag)]
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if hasattr(value, "tolist"):
        return _plain(value.tolist())
    if hasattr(value, "item"):
        return _plain(value.item())
    raise TypeError(f"cannot convert {type(value).__name__} to plain value")


def _assert_matches(got, want, path: str = "", *, rtol: float = 1e-9, atol: float = 1e-9):
    """Compare a live value against a golden value with tight float tolerance."""
    if want is None:
        assert got is None, f"{path}: expected None, got {got!r}"
        return
    if isinstance(want, bool):
        assert got is want, f"{path}: expected bool {want!r}, got {got!r}"
        return
    if isinstance(want, int) and not isinstance(want, bool):
        assert isinstance(got, int) and not isinstance(got, bool), (
            f"{path}: expected int {want!r}, got {type(got).__name__} {got!r}"
        )
        assert got == want, f"{path}: expected {want!r}, got {got!r}"
        return
    if isinstance(want, float):
        assert isinstance(got, (int, float)) and not isinstance(got, bool), (
            f"{path}: expected float {want!r}, got {type(got).__name__} {got!r}"
        )
        assert math.isclose(float(got), want, rel_tol=rtol, abs_tol=atol), (
            f"{path}: expected {want!r}, got {got!r} (rtol={rtol}, atol={atol})"
        )
        return
    if isinstance(want, str):
        assert got == want, f"{path}: expected {want!r}, got {got!r}"
        return
    if isinstance(want, list):
        assert isinstance(got, list), f"{path}: expected list, got {type(got).__name__}"
        assert len(got) == len(want), (
            f"{path}: list length expected {len(want)}, got {len(got)}"
        )
        for i, (g, w) in enumerate(zip(got, want)):
            _assert_matches(g, w, f"{path}[{i}]", rtol=rtol, atol=atol)
        return
    if isinstance(want, dict):
        assert isinstance(got, dict), f"{path}: expected dict, got {type(got).__name__}"
        assert set(got) == set(want), (
            f"{path}: dict keys differ; got-only={sorted(set(got) - set(want))}, "
            f"want-only={sorted(set(want) - set(got))}"
        )
        for key in sorted(want):
            _assert_matches(got[key], want[key], f"{path}/{key}", rtol=rtol, atol=atol)
        return
    assert got == want, f"{path}: expected {want!r}, got {got!r}"


def _live_free_blocks(ana):
    blocks = []
    for block in ana.getFreeBlockInfo():
        assert isinstance(block.get("nEv"), int) and block["nEv"] > 0, (
            "live getFreeBlockInfo() must report a positive event count nEv"
        )
        item = {k: _plain(v) for k, v in block.items() if k != "nEv"}
        blocks.append(item)
    return blocks


def _complex_vector(t):
    vals = t.detach().cpu().tolist()
    out = []
    for c in vals:
        c = complex(c)
        assert math.isfinite(c.real) and math.isfinite(c.imag), f"non-finite complex {c!r}"
        out.append([float(c.real), float(c.imag)])
    return out


def _backend_device():
    """getExtendedVector 要求张量位于当前后端设备（CPU 构建 CPU / CUDA 构建 cuda:0）。"""
    return torch.device("cuda:0") if ctpwa.backend() == "cuda" else torch.device("cpu")


def _live_coupling_map(ana, n_free: int):
    n_amps = len(ana.getAmplitudeNames())
    unit_outputs = []
    probe_input = [
        [PROBE_REAL_BASE + PROBE_REAL_STEP * j, PROBE_IMAG_BASE + PROBE_IMAG_STEP * j]
        for j in range(n_free)
    ]
    probe_output = []
    linear_residual = 0.0
    if n_free > 0:
        device = _backend_device()
        base = torch.zeros(n_free, dtype=torch.complex128, device=device)
        for j in range(n_free):
            base.zero_()
            base[j] = 1.0
            unit_outputs.append(_complex_vector(ana.getExtendedVector(base)))
        probe = torch.tensor(
            [complex(re, im) for re, im in probe_input], dtype=torch.complex128,
            device=device,
        )
        probe_output = _complex_vector(ana.getExtendedVector(probe))
    if n_free > 0 and unit_outputs:
        for i in range(n_amps):
            recon = 0j
            for j in range(n_free):
                recon += complex(*probe_input[j]) * complex(*unit_outputs[j][i])
            linear_residual = max(
                linear_residual, abs(complex(*probe_output[i]) - recon)
            )
    kind = (
        "complex_linear"
        if linear_residual <= LINEARITY_TOL
        else "multiplicative_chain_x_step"
    )
    return {
        "n_free": int(n_free),
        "n_amps": int(n_amps),
        "kind": kind,
        "linearity_residual_max": float(linear_residual),
        "unit_basis_outputs": unit_outputs,
        "probe_input": probe_input,
        "probe_output": probe_output,
    }


def _live_analysis_summary(ana, fit_mode: int):
    n_vec = int(ana.getNVector())
    n_theta = int(ana.getNFreeTheta())
    param_names = list(ana.getParamNames())
    free_res = ana.getFreeResParams()
    return {
        "fit_mode": int(fit_mode),
        "n_vector": n_vec,
        "n_free_theta": n_theta,
        "n_params": int(ana.getNParams()),
        "param_names": param_names,
        "coupling_param_names": param_names[:n_vec],
        "theta_names": param_names[n_vec:],
        "theta_init": [float(x) for x in free_res[0].tolist()],
        "theta_lower": [float(x) for x in free_res[1].tolist()],
        "theta_upper": [float(x) for x in free_res[2].tolist()],
        "n_polarizations": int(ana.getNPolarizations()),
        "sl_vectors": [int(x) for x in ana.getSLVectors().tolist()],
        "amplitude_names": list(ana.getAmplitudeNames()),
        "legends": list(ana.getLegends()),
        "free_blocks": _live_free_blocks(ana),
        "coupling_map": _live_coupling_map(ana, n_vec),
    }


def _assert_analysis_golden(ana, want, path: str):
    got = _live_analysis_summary(ana, want["fit_mode"])
    _assert_matches(got, want, path)
    # Event-count independence: golden free blocks must not carry nEv.
    for i, block in enumerate(want["free_blocks"]):
        assert "nEv" not in block, f"{path}/free_blocks[{i}] must not lock event count nEv"
    return got


def _live_cross_checks(ana, name: str):
    di = ctpwa.decayinfo(str(CONFIGS_DIR / f"{name}.yml"))
    n_vec = ana.getNVector()
    theta_names = ana.getParamNames()[n_vec:]
    blocks = ana.getFreeBlockInfo()
    concat = []
    for block in blocks:
        concat.extend(block["slot_names"])
    free_res = ana.getFreeResParams()
    bounds_ordered = all(
        lo < hi for lo, hi in zip(free_res[1].tolist(), free_res[2].tolist())
    )
    cm = _live_coupling_map(ana, n_vec)
    return {
        "theta_names_from_free_blocks_match": concat == theta_names,
        "theta_bounds_ordered": bool(bounds_ordered),
        "decayinfo_theta_matches_ampcalc_slots": (
            list(di.resonanceParamNames()) == theta_names
        ),
        "coupling_map_linear": cm["kind"] == "complex_linear",
    }


# ---------------------------------------------------------------------------
# P0.1: slow configs (opt-in; included in golden + DecayInfo test)
# ---------------------------------------------------------------------------
@pytest.mark.skipif(
    os.environ.get("CTPWA_BASELINE_SLOW") != "1",
    reason=(
        "slow analysis configs (no_trans/with_trans/with_deep_trans/trans_multi*/"
        "trans_multi_step*) take ~5-16 s each on CPU; set CTPWA_BASELINE_SLOW=1 to run"
    ),
)
def test_analysis_golden_slow_configs_opt_in():
    for name in SLOW_CONFIGS:
        cfg = str(CONFIGS_DIR / f"{name}.yml")
        a0 = ctpwa.analysis(cfg, 0)
        try:
            _assert_analysis_golden(
                a0, GOLDEN["configs"][name]["fit_modes"]["0"]["analysis"],
                f"{name}.analysis[fit_mode=0]",
            )
            live_checks = _live_cross_checks(a0, name)
            _assert_matches(
                live_checks, GOLDEN["configs"][name]["cross_checks"], f"{name}.cross_checks"
            )
            assert live_checks["decayinfo_theta_matches_ampcalc_slots"], (
                f"{name}: DecayInfo theta names disagree with AmpCalc slots (B2 regression)"
            )
            assert live_checks["theta_names_from_free_blocks_match"]
        finally:
            a0.release()
        if GOLDEN["configs"][name]["vspace_recorded"]:
            a1 = ctpwa.analysis(cfg, 1)
            try:
                _assert_analysis_golden(
                    a1, GOLDEN["configs"][name]["fit_modes"]["1"]["analysis"],
                    f"{name}.analysis[fit_mode=1]",
                )
            finally:
                a1.release()
