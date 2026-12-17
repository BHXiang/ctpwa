"""M1 Phase 0 (P0.1/P0.3/P0.8): static-model baseline golden and parameter consistency.

The golden (``tests/baselines/static_model_baseline.json``) is captured by
``scripts/capture_static_model_baseline.py``.  Its authoritative reference is
the **actual analysis/AmpCalc slots and fit parameter vector**:

* DecayInfo static atoms: chains, complete chain strings (chains_exact),
  amplitude/resonance names, coupling parameter names, amplitude counts;
* analysis (FREEPARAMS, fit_mode=0) + AmpCalc: ``getNVector`` /
  ``getNFreeTheta`` / ``getNParams``, ``getParamNames``, theta slots and bounds
  (``getFreeResParams``), ``getSLVectors``, ``getNPolarizations``, legends,
  ``getFreeBlockInfo`` (minus the event-count field ``nEv``), and the coupling
  map reference (complex unit basis + deterministic probe images from
  ``getExtendedVector``);
* VSPACE (fit_mode=1) on selected configs.

Known historical divergence (B2, pre-Phase-1 binary 627bb24-dirty/04:49Z):
``DecayInfo.resonanceParamNames()`` disagreed with the actual AmpCalc slots for
fix_var/free_var/var_equal/Custom-partial-free/trans-duplicate cases.  The
golden must never lock those wrong lists; the observed legacy values live in
``doc/architecture-m1-baseline.md``.  On the current M1 integration build
(b901672-dirty, 11:09:57Z) the lists agree; the B2 tests below are regression
guards for that correction.

Slow configs (no_trans / with_trans / with_deep_trans / trans_multi* /
trans_multi_step*; see ``slow_opt_in_configs`` in the golden) are included in
the golden but their analysis verification is opt-in because analysis
initialization takes ~5-16 s per config on CPU:

    CTPWA_BASELINE_SLOW=1 PYTHONPATH=.. CTPWA_QUIET=1 \
        python -m pytest tests/test_static_model_baseline.py -q

The default run still verifies DecayInfo fields for **all** configs (including
the slow ones), so no config is silently skipped.
"""

from __future__ import annotations

import json
import math
import os
import re
from pathlib import Path

import pytest
import torch

import ctpwa

TESTS_DIR = Path(__file__).resolve().parent
CONFIGS_DIR = TESTS_DIR / "configs"
DATA_DIR = TESTS_DIR / "data"
GOLDEN_PATH = TESTS_DIR / "baselines" / "static_model_baseline.json"
GOLDEN = json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))

FAST_CONFIGS = list(GOLDEN["capture_meta"]["golden_scope"]["fast_analysis_configs"])
SLOW_CONFIGS = list(GOLDEN["capture_meta"]["golden_scope"]["slow_opt_in_configs"])
VSPACE_CONFIGS = list(GOLDEN["capture_meta"]["golden_scope"]["vspace_configs"])
FAST_VSPACE_CONFIGS = [c for c in VSPACE_CONFIGS if c in FAST_CONFIGS]
ALL_CONFIGS = list(GOLDEN["configs"])

# Same probe as scripts/capture_static_model_baseline.py.
PROBE_REAL_BASE = 0.7
PROBE_REAL_STEP = 0.2
PROBE_IMAG_BASE = -0.3
PROBE_IMAG_STEP = 0.1
LINEARITY_TOL = 1e-9

# Focused B2 regression set (fast configs where the pre-Phase-1 binary differed
# or where parameter slots are non-trivial).
B2_FAST_CONFIGS = [
    "simple",
    "custom",
    "constraints",
    "constraints_fix",
    "constraints_free",
    "constraints_equal",
    "constraints_range",
    "constraints_gauss",
    "dupjp",
    "ls_filter",
    "ls_filter_constrained",
    "ident4",
    "eff2",
    "flatte",
    "static_nodes",
]


# ---------------------------------------------------------------------------
# Helpers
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


def _live_chains(di):
    out = []
    for cv in di.chains():
        out.append(
            {
                "name": cv.name,
                "topology": cv.topology,
                "steps": list(cv.steps),
                "intermediates": list(cv.intermediates),
                "amplitude_names": list(cv.amplitude_names),
                "counts": [int(x) for x in cv.counts()],
                "exactchains": list(cv.exactchains()),
            }
        )
    return out


def _live_decay_info_base(di):
    """DecayInfo fields excluding the B2-sensitive theta name list."""
    return {
        "is_valid": bool(di.isValid()),
        "n_amplitudes": int(di.nAmplitudes()),
        "n_free_params": int(di.nFreeParams()),
        "n_chains": len(_live_chains(di)),
        "n_exact_chains": len(list(di.exactchains())),
        "has_coupling_matrix": bool(di.hasCouplingMatrix()),
        "amplitude_names": list(di.amplitudeNames()),
        "resonance_names": list(di.resonanceNames()),
        "param_names": list(di.paramNames()),
        "chains": _live_chains(di),
        "exactchains": list(di.exactchains()),
    }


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
    di = ctpwa.DecayInfo(str(CONFIGS_DIR / f"{name}.yml"))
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


def _make_truncated_dat(src: Path, dst: Path, n_events: int, n_final: int):
    lines = src.read_text(encoding="utf-8").splitlines()[: n_events * n_final]
    dst.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return dst


_MINI_TRANS_TEMPLATE = """Particles:
  Jpsi: {J: 1, P: -1, mass: 3.0969}
  eta:  {J: 0, P: -1, mass: 0.5478}
  Kp:   {J: 0, P: -1, mass: 0.4937}
  Km:   {J: 0, P: -1, mass: 0.4937}
Data:
  order: [Kp, Km, eta]
  data: [dat, "@DATA@"]
  phsp: [dat, "@PHSP@"]
  bkg:  [dat, "@BKG@"]
DecayChains:
  decay1:
    Jpsi:
      - [Kp, R_Keta]
      - [Km, R_Keta]
    R_Keta:
      - [Km, eta]
      - [Kp, eta]
    intermediates:
      R_Keta:
        - [J: 1, P: -1]: [K1_1410]
Constraints:
  trans:
    - [R_Keta_0, R_Keta_1]: -1
@CHAINS_EXACT@Resonances:
  K1_1410:
    J: 1
    P: -1
    model: BWR
    parameters: [1.402, 0.149]
    free: [0, 1]
"""


def _write_minimal_trans_config(tmp_path: Path):
    """2-chain trans + chains_exact config (tiny data files, ~1.4 s init).

    The same resonance (K1_1410) appears in both trans-linked chains, so it
    exercises (a) trans folding of the coupling map, (b) duplicate theta slot
    dedup in the actual AmpCalc slots, and (c) chains_exact + trans preserving
    the parameter plan.
    """
    d = _make_truncated_dat(DATA_DIR / "test_data.dat", tmp_path / "mini_data.dat", 5, 3)
    p = _make_truncated_dat(DATA_DIR / "test_phsp.dat", tmp_path / "mini_phsp.dat", 5, 3)
    b = _make_truncated_dat(DATA_DIR / "test_sideband.dat", tmp_path / "mini_bkg.dat", 5, 3)

    def render(chains_exact: str) -> str:
        return (
            _MINI_TRANS_TEMPLATE.replace("@DATA@", str(d))
            .replace("@PHSP@", str(p))
            .replace("@BKG@", str(b))
            .replace("@CHAINS_EXACT@", chains_exact)
        )

    cfg_no_ce = tmp_path / "mini_trans_no_ce.yml"
    cfg_no_ce.write_text(render(""), encoding="utf-8")
    di0 = ctpwa.DecayInfo(str(cfg_no_ce))
    chains = list(di0.exactchains())
    assert len(chains) == 2, f"minimal trans config should have 2 exact chains, got {chains}"
    (tmp_path / "chains.inp").write_text("\n".join(chains) + "\n", encoding="utf-8")
    cfg = tmp_path / "mini_trans_ce.yml"
    cfg.write_text(render('  chains_exact: "chains.inp"\n'), encoding="utf-8")
    return cfg, cfg_no_ce, chains


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def make_fast_analysis():
    """Lazily build and cache FREEPARAMS analyses for the fast golden configs.

    Cached for the duration of this module only (released at module teardown)
    so the golden + parameter-consistency tests do not initialize each config
    twice, without creating a session-wide analysis cache.
    """
    cache = {}

    def _get(name: str):
        if name not in cache:
            cache[name] = ctpwa.analysis(str(CONFIGS_DIR / f"{name}.yml"), 0)
        return cache[name]

    yield _get
    for ana in cache.values():
        try:
            ana.release()
        except Exception:  # noqa: BLE001 - best-effort cleanup only
            pass


# ---------------------------------------------------------------------------
# P0.1: golden coverage / schema
# ---------------------------------------------------------------------------
def test_golden_schema_and_explicit_config_coverage():
    """Every config in tests/configs is either golden-covered or explicitly excluded."""
    assert GOLDEN["schema_version"] == 1
    meta = GOLDEN["capture_meta"]
    assert meta["reference"]
    assert meta["backend"] in ("cpu", "cuda")
    assert meta["build_info"]["backend"] in ("cpu", "cuda")

    on_disk = {p.stem for p in CONFIGS_DIR.glob("*.yml")}
    included = set(GOLDEN["configs"])
    excluded = set(GOLDEN["excluded_configs"])
    assert included, "golden must cover at least one config"
    assert excluded, "excluded configs must be listed explicitly"
    assert included & excluded == set(), f"config both included and excluded: {included & excluded}"
    assert included | excluded == on_disk, (
        "silent config omission: unlisted="
        f"{sorted(on_disk - included - excluded)}, unknown={sorted((included | excluded) - on_disk)}"
    )
    for name, reason in GOLDEN["excluded_configs"].items():
        assert isinstance(reason, str) and len(reason.strip()) > 10, (
            f"excluded config {name} needs an explicit non-empty reason"
        )
    # Unavailable configs must be called out, not silently dropped.
    assert "UNAVAILABLE" in GOLDEN["excluded_configs"]["custom_p33"]
    assert "RuntimeError" in GOLDEN["excluded_configs"]["custom_p33"]
    assert "fragment" in GOLDEN["excluded_configs"]["resonance_simple"]

    # Scope lists in metadata must agree with the per-config flags.
    assert FAST_CONFIGS == [
        n for n, e in GOLDEN["configs"].items() if e["analysis_verified_in_fast_pytest"]
    ]
    assert SLOW_CONFIGS == [
        n for n, e in GOLDEN["configs"].items() if not e["analysis_verified_in_fast_pytest"]
    ]
    assert VSPACE_CONFIGS == [
        n for n, e in GOLDEN["configs"].items() if e["vspace_recorded"]
    ]
    assert set(FAST_CONFIGS) | set(SLOW_CONFIGS) == included
    assert set(FAST_CONFIGS) & set(SLOW_CONFIGS) == set()

    # Every slow config must carry a reason, and every entry a fit_mode=0 summary.
    for name in SLOW_CONFIGS:
        e = GOLDEN["configs"][name]
        assert e.get("slow_reason"), f"{name}: missing slow_reason"
        assert "0" in e["fit_modes"]
    for name, e in GOLDEN["configs"].items():
        assert "0" in e["fit_modes"], f"{name}: missing FREEPARAMS golden"
        if e["vspace_recorded"]:
            assert "1" in e["fit_modes"], f"{name}: vspace_recorded but no mode-1 golden"
        else:
            assert "1" not in e["fit_modes"], f"{name}: unexpected mode-1 golden"
        di = e["fit_modes"]["0"]["decay_info"]
        ana = e["fit_modes"]["0"]["analysis"]
        assert di["is_valid"] is True
        assert di["n_amplitudes"] > 0 and ana["n_vector"] > 0
        # Event counts are benchmark/event-data territory, never static golden.
        for block in ana["free_blocks"]:
            assert "nEv" not in block
        assert "nEv" not in json.dumps(e)


# ---------------------------------------------------------------------------
# P0.1: DecayInfo static golden (all configs; cheap, incl. slow ones)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("name", ALL_CONFIGS)
def test_decay_info_golden_all_configs(name):
    cfg = CONFIGS_DIR / f"{name}.yml"
    assert cfg.exists(), f"golden references missing config {cfg}"
    di = ctpwa.DecayInfo(str(cfg))
    want = GOLDEN["configs"][name]["fit_modes"]["0"]["decay_info"]
    got_base = _live_decay_info_base(di)
    want_base = {
        k: v
        for k, v in want.items()
        if k not in ("resonance_param_names", "resonance_param_names_status")
    }
    _assert_matches(got_base, want_base, f"{name}.decay_info")
    # The legacy theta list is only asserted when the golden records that it
    # agrees with actual AmpCalc slots (never lock a known-wrong B2 list).
    if want["resonance_param_names"] is not None:
        assert list(di.resonanceParamNames()) == want["resonance_param_names"], (
            f"{name}: DecayInfo.resonanceParamNames() drifted from golden reference"
        )
        assert want["resonance_param_names_status"] == "matches_ampcalc_slots"


# ---------------------------------------------------------------------------
# P0.1: analysis / AmpCalc golden (fast configs)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("name", FAST_CONFIGS)
def test_analysis_golden_fast_configs(name, make_fast_analysis):
    ana = make_fast_analysis(name)
    want = GOLDEN["configs"][name]["fit_modes"]["0"]["analysis"]
    got = _assert_analysis_golden(ana, want, f"{name}.analysis[fit_mode=0]")

    # Structural invariants that tie the golden to the actual runtime slots.
    n_amp = len(ana.getAmplitudeNames())
    assert len(got["param_names"]) == got["n_vector"] + got["n_free_theta"]
    assert got["n_params"] == 2 * got["n_vector"] + got["n_free_theta"]
    assert len(got["coupling_param_names"]) == got["n_vector"]
    assert len(got["theta_names"]) == got["n_free_theta"]
    assert sum(got["sl_vectors"]) == n_amp
    for block in got["free_blocks"]:
        cas = block["cas_idx"]
        if 0 <= cas < len(got["sl_vectors"]):
            assert block["nSL"] == got["sl_vectors"][cas]
        assert block["nPolar"] == got["n_polarizations"]
    # Coupling map must map to exactly the amplitude list.
    cm = got["coupling_map"]
    assert cm["n_free"] == got["n_vector"]
    assert cm["n_amps"] == n_amp
    assert len(cm["unit_basis_outputs"]) == cm["n_free"]
    for row in cm["unit_basis_outputs"]:
        assert len(row) == cm["n_amps"]
    assert len(cm["probe_output"]) == cm["n_amps"]
    if cm["kind"] == "complex_linear":
        assert cm["linearity_residual_max"] <= LINEARITY_TOL
    else:
        assert cm["linearity_residual_max"] > LINEARITY_TOL

    # Golden cross-checks (B2 agreement, block/theta ordering, coupling map kind).
    live_checks = _live_cross_checks(ana, name)
    _assert_matches(live_checks, GOLDEN["configs"][name]["cross_checks"], f"{name}.cross_checks")
    assert live_checks["theta_names_from_free_blocks_match"], (
        f"{name}: free-block slot names do not reconstruct theta_names"
    )
    assert live_checks["theta_bounds_ordered"], f"{name}: theta bounds not ordered"
    assert live_checks["decayinfo_theta_matches_ampcalc_slots"], (
        f"{name}: DecayInfo theta names disagree with actual AmpCalc slots (B2 regression)"
    )


# ---------------------------------------------------------------------------
# P0.1/P0.3: VSPACE (fit_mode=1) golden and physical-model invariance
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("name", FAST_VSPACE_CONFIGS)
def test_vspace_golden_and_physical_model_invariance(name, make_fast_analysis):
    """VSPACE may change the coupling map, but must not rebuild the physical model."""
    a0 = make_fast_analysis(name)
    cfg = str(CONFIGS_DIR / f"{name}.yml")
    a1 = ctpwa.analysis(cfg, 1)
    try:
        got1 = _assert_analysis_golden(
            a1, GOLDEN["configs"][name]["fit_modes"]["1"]["analysis"],
            f"{name}.analysis[fit_mode=1]",
        )
        # Physical model (chains/amplitudes/SL/theta slots) is identical to FREEPARAMS.
        nv0 = a0.getNVector()
        assert got1["amplitude_names"] == list(a0.getAmplitudeNames())
        assert got1["sl_vectors"] == [int(x) for x in a0.getSLVectors().tolist()]
        assert got1["n_polarizations"] == a0.getNPolarizations()
        assert got1["theta_names"] == a0.getParamNames()[nv0:]
        f0, f1 = a0.getFreeResParams(), a1.getFreeResParams()
        _assert_matches(f1.tolist(), f0.tolist(), f"{name}.vspace_theta_bounds")
        # VSPACE is the free-amplitude parameterization: its coupling map is
        # complex-linear (identity/folding), unlike chain x step FREEPARAMS.
        assert got1["coupling_map"]["kind"] == "complex_linear"
        assert got1["coupling_map"]["linearity_residual_max"] <= LINEARITY_TOL
        assert got1["coupling_map"]["n_amps"] == len(a0.getAmplitudeNames())
    finally:
        a1.release()


# ---------------------------------------------------------------------------
# P0.3: parameter consistency (B2 regression guards; Custom/fix_var/free_var/
# var_equal/trans + chains_exact)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("name", B2_FAST_CONFIGS)
def test_b2_decayinfo_theta_matches_ampcalc_slots(name, make_fast_analysis):
    """DecayInfo theta names must equal the actual AmpCalc free theta slots."""
    ana = make_fast_analysis(name)
    di = ctpwa.DecayInfo(str(CONFIGS_DIR / f"{name}.yml"))
    nv = ana.getNVector()
    theta_ref = ana.getParamNames()[nv:]
    assert list(di.resonanceParamNames()) == theta_ref, (
        f"{name}: DecayInfo.resonanceParamNames()={list(di.resonanceParamNames())} "
        f"!= AmpCalc slots {theta_ref}"
    )
    assert len(theta_ref) == ana.getNFreeTheta()
    assert list(di.paramNames()) == ana.getParamNames()[:nv]


def test_custom_free_declarations_follow_uniform_free_semantics(tmp_path):
    """Custom model must follow the same free-declaration semantics as builtins.

    Pre-Phase-1 baseline (B2): DecayInfo listed all Custom params regardless of
    `free`, while AmpCalc slots honoured `free` / omitted `free` / `[-1]`.
    This test locks the corrected, uniform semantics on both sides.
    """
    base = (CONFIGS_DIR / "custom.yml").read_text(encoding="utf-8")
    all_params = ["custom_res_m0", "custom_res_w0", "custom_res_g0", "custom_res_phi"]
    variants = {
        "free_all": (base, all_params),
        "free_partial": (base.replace("free: [-1]", "free: [0, 1]"), all_params[:2]),
        "free_noncontig": (base.replace("free: [-1]", "free: [0, 3]"), [all_params[0], all_params[3]]),
        "free_empty": (base.replace("free: [-1]", "free: []"), []),
        "free_absent": (re.sub(r"^\s*free:.*\n", "", base, count=1, flags=re.M), []),
    }
    param_values = [1.66, 0.125, 1.0, 0.5]
    for label, (text, expected_theta) in variants.items():
        cfg = tmp_path / f"custom_{label}.yml"
        cfg.write_text(text, encoding="utf-8")
        di = ctpwa.DecayInfo(str(cfg))
        ana = ctpwa.analysis(str(cfg))
        try:
            assert list(di.resonanceParamNames()) == expected_theta, (
                f"{label}: DecayInfo theta {list(di.resonanceParamNames())} != {expected_theta}"
            )
            nv, nt = ana.getNVector(), ana.getNFreeTheta()
            theta = ana.getParamNames()[nv:]
            assert theta == expected_theta, f"{label}: AmpCalc slots {theta} != {expected_theta}"
            assert nt == len(expected_theta)
            assert len(ana.getParamNames()) == nv + nt
            info = ana.getFreeResParams()
            assert info.shape == (3, nt)
            if nt:
                expected_init = [param_values[all_params.index(n)] for n in expected_theta]
                _assert_matches(info[0].tolist(), expected_init, f"{label}.theta_init")
                for lo, hi in zip(info[1].tolist(), info[2].tolist()):
                    assert lo < hi
                block_slots = []
                for block in ana.getFreeBlockInfo():
                    block_slots.extend(block["slot_names"])
                    # the fixed custom params still appear in all_params flat layout
                    assert len(block["all_params"]) == 4
                assert block_slots == expected_theta, f"{label}: block slots {block_slots}"
            else:
                assert list(ana.getFreeBlockInfo()) == []
            # Numeric smoke: parameterization is runnable with the selected slots.
            device = _backend_device()
            p = torch.zeros(2 * nv + nt, dtype=torch.float64, device=device)
            p[0] = 1.0
            if nt:
                p[2 * nv:] = info[0].double().to(device)
            nll = float(ana.getNLL(p))
            assert math.isfinite(nll), f"{label}: NLL is not finite ({nll})"
        finally:
            ana.release()


def test_constraints_slots_and_bounds_baseline(make_fast_analysis):
    """fix_var/free_var/var_equal/var_range slot lists and bounds baseline."""
    expected = {
        "constraints": ["r1_mass", "r1_width", "r2_mass", "r2_width"],
        "constraints_fix": ["r1_width", "r2_mass", "r2_width"],
        "constraints_free": ["r1_width", "r2_mass", "r2_width"],
        "constraints_equal": ["r1_mass", "r1_width", "r2_width"],
        "constraints_range": ["r1_mass", "r1_width", "r2_mass", "r2_width"],
        "constraints_gauss": ["r1_mass", "r1_width", "r2_mass", "r2_width"],
    }
    for name, theta_expected in expected.items():
        ana = make_fast_analysis(name)
        di = ctpwa.DecayInfo(str(CONFIGS_DIR / f"{name}.yml"))
        nv = ana.getNVector()
        theta = ana.getParamNames()[nv:]
        assert theta == theta_expected, f"{name}: theta slots {theta} != {theta_expected}"
        assert list(di.resonanceParamNames()) == theta_expected
        assert ana.getNFreeTheta() == len(theta_expected)
        info = ana.getFreeResParams()
        assert info.shape == (3, len(theta_expected))
        # B2-sensitive fixed/ghost params must not have standalone slots.
        if name in ("constraints_fix", "constraints_free"):
            assert "r1_mass" not in theta
        if name == "constraints_free":
            assert "r2_width" in theta
        if name == "constraints_equal":
            assert "r2_mass" not in theta
        # Block slot ordering reconstructs theta_names.
        block_slots = [s for b in ana.getFreeBlockInfo() for s in b["slot_names"]]
        assert block_slots == theta
    # var_range overrides only the requested bounds (test_constraints.py checks
    # the same numerically; here it is part of the static parameter golden).
    ana_range = make_fast_analysis("constraints_range")
    theta_range = ana_range.getParamNames()[ana_range.getNVector():]
    info = ana_range.getFreeResParams()
    i = theta_range.index("r1_mass")
    assert (info[1, i].item(), info[2, i].item()) == pytest.approx((1.5, 1.9))
    j = theta_range.index("r2_mass")
    assert (info[1, j].item(), info[2, j].item()) == pytest.approx((1.55 * 0.5, 1.55 * 1.5))


def test_chains_exact_with_trans_preserves_parameter_plan(tmp_path):
    """chains_exact + trans folding: slots, coupling map and amplitudes stay aligned."""
    cfg, cfg_no_ce, chains = _write_minimal_trans_config(tmp_path)
    di_no_ce = ctpwa.DecayInfo(str(cfg_no_ce))
    di = ctpwa.DecayInfo(str(cfg))
    assert di.isValid() and di_no_ce.isValid()
    assert len(chains) == 2
    assert list(di.exactchains()) == chains
    # Exact-chain filtering must not change the coupling/step grouping.
    assert list(di.paramNames()) == list(di_no_ce.paramNames())
    assert di.nAmplitudes() == 2 and di.nFreeParams() == 1

    ana = ctpwa.analysis(str(cfg))
    try:
        nv, nt = ana.getNVector(), ana.getNFreeTheta()
        assert (nv, nt) == (1, 2)
        assert ana.getNParams() == 2 * nv + nt
        theta = ana.getParamNames()[nv:]
        # One shared resonance in two trans-linked chains -> ONE pair of theta slots.
        assert theta == ["K1_1410_mass", "K1_1410_width"]
        assert list(di.resonanceParamNames()) == theta
        assert ana.getSLVectors().tolist() == [1, 1]
        blocks = ana.getFreeBlockInfo()
        assert len(blocks) == 1
        assert blocks[0]["slot_names"] == theta
        assert blocks[0]["nSL"] == 1 and blocks[0]["nSigma"] == 1
        amp_names = list(ana.getAmplitudeNames())
        assert amp_names and len(amp_names) == 2

        # trans folding: 2 amplitudes driven by 1 free coupling, second = -first.
        probe = torch.tensor([0.7 + 0.2j], dtype=torch.complex128,
                             device=_backend_device())
        ext = _complex_vector(ana.getExtendedVector(probe))
        _assert_matches(ext, [[0.7, 0.2], [-0.7, -0.2]], "mini_trans.extended_vector")
        cm = _live_coupling_map(ana, nv)
        assert cm["kind"] == "complex_linear"
        assert cm["linearity_residual_max"] <= LINEARITY_TOL
        # theta bounds come from the config parameters [1.402, 0.149] ± 50%.
        info = ana.getFreeResParams()
        _assert_matches(info[0].tolist(), [1.402, 0.149], "mini_trans.theta_init")
        assert info[1, 0].item() == pytest.approx(1.402 * 0.5)
        assert info[2, 0].item() == pytest.approx(1.402 * 1.5)
    finally:
        ana.release()

    # VSPACE keeps the same physical model (slots/amplitudes) for chains_exact+trans.
    a1 = ctpwa.analysis(str(cfg), 1)
    try:
        assert a1.getNVector() == 1 and a1.getNFreeTheta() == 2
        assert a1.getParamNames()[a1.getNVector():] == ["K1_1410_mass", "K1_1410_width"]
        assert a1.getSLVectors().tolist() == [1, 1]
        assert list(a1.getAmplitudeNames()) == amp_names
    finally:
        a1.release()


# ---------------------------------------------------------------------------
# P0.3: coupling map baseline and its current (non-linear) chain x step kind
# ---------------------------------------------------------------------------
def test_coupling_map_kind_and_linearity(make_fast_analysis):
    """Record that chain x step map is multiplicative, while simple maps are linear.

    §1.3 of the refactor plan states the future ``CouplingMap`` supports only a
    complex-linear mapping (non-linear needs an ADR), whereas the current runtime
    multiplies chain and step parameters.  The golden captures the *actual*
    baseline (basis + probe + residual) instead of assuming linearity; this test
    makes the distinction explicit and will fail if the runtime map changes.
    """
    simple = make_fast_analysis("simple")
    cm_simple = _live_coupling_map(simple, simple.getNVector())
    assert cm_simple["kind"] == "complex_linear"
    assert cm_simple["linearity_residual_max"] <= LINEARITY_TOL
    _assert_matches(cm_simple["probe_output"], [[0.7, -0.3]], "simple.probe_output")

    hess = make_fast_analysis("hess_mult")
    cm_hess = _live_coupling_map(hess, hess.getNVector())
    assert cm_hess["n_free"] == 6 and cm_hess["n_amps"] == 10
    assert cm_hess["kind"] == "multiplicative_chain_x_step"
    assert cm_hess["linearity_residual_max"] > 1e-3, (
        "chain x step coupling map became linear; update the coupling map baseline/ADR"
    )
    # Determinism + shape of the recorded reference.
    cm_hess2 = _live_coupling_map(hess, hess.getNVector())
    _assert_matches(cm_hess2, cm_hess, "hess_mult.coupling_map_repeat")
    assert len(cm_hess["unit_basis_outputs"]) == 6
    assert all(len(row) == 10 for row in cm_hess["unit_basis_outputs"])


# ---------------------------------------------------------------------------
# P0.1: slow configs (opt-in; included in golden + DecayInfo test above)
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
