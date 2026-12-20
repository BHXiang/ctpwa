#!/usr/bin/env python3
"""Capture / check the M1 Phase 0 static-model baseline golden.

Reference (ARCHITECTURE_REFACTOR_PLAN.md §5 P0.1 / §7.3):
  * The golden is taken from the **actual analysis / AmpCalc slots and fit
    parameter vector**, never from `DecayInfo`'s legacy theta list where that
    list is known to disagree with the runtime (B2).
  * Per config we record:
      - DecayInfo static atoms: chains, complete chain strings (chains_exact),
        amplitude names, resonance names, coupling parameter names,
        nAmplitudes / nFreeParams / nSLvectors;
      - Analysis (FREEPARAMS, fit_mode=0): nVector / nFreeTheta / nParams,
        getParamNames() (coupling names + theta names), theta slots from
        getFreeResParams() (init / lower / upper), getSLVectors() counts,
        getNPolarizations(), getAmplitudeNames(), getLegends(),
        getFreeBlockInfo() (minus the event-count field nEv),
        getExtendedVector() images of the complex unit basis + one
        deterministic complex probe (the coupling map reference);
      - VSPACE (fit_mode=1) on selected configs: nVector / nFreeTheta /
        nParams / getParamNames() / coupling map.
  * `DecayInfo.resonanceParamNames()` is recorded ONLY when it agrees with the
    actual AmpCalc theta slots.  When it disagrees (known B2 divergences:
    Custom with partial/absent free, fix_var/free_var, var_equal, duplicate
    theta slots from trans-linked chains) the golden stores `null` plus a
    note; the observed legacy value belongs in doc/architecture-m1-baseline.md
    and must NOT be locked as expected.
  * Static-model fields are event-count independent.  `getFreeBlockInfo().nEv`
    is intentionally omitted; benchmark/event counts live in
    tests/baselines/benchmark_baseline_*.json.
  * Coupling map: the current runtime multiplies chain and step parameters
    (`applyCouplingMatrix` is multiplicative), so it is NOT complex-linear for
    chain×step configs.  We capture basis images + probe image + the measured
    linearity residual and label the map kind; no linearity is assumed.

Usage:
    # capture golden (default: all configs, CPU backend; ~1.5-2.5 min on CPU)
    python scripts/capture_static_model_baseline.py

    # re-check without writing (exits non-zero on drift)
    python scripts/capture_static_model_baseline.py --check

    # quick subset while developing (does not overwrite the full golden unless --out)
    python scripts/capture_static_model_baseline.py --configs simple,with_trans --out /tmp/x.json
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
TESTS_DIR = ROOT / "tests"
CONFIGS_DIR = TESTS_DIR / "configs"
DEFAULT_OUT = TESTS_DIR / "baselines" / "static_model_baseline.json"

# When executed as `python scripts/capture_static_model_baseline.py`, Python's
# sys.path[0] is the scripts/ directory, not the repository root.  Make sure we
# import the in-tree ctpwa (with the freshly built _cpu.so) instead of an old
# site-packages copy.
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

SCHEMA_VERSION = 1

# ---------------------------------------------------------------------------
# Config selection
# ---------------------------------------------------------------------------
# name -> (fast_analysis, record_vspace, note)
#   fast_analysis=True : analysis (mode 0) is verified in the default pytest run
#                        (initialization <= ~3 s per config on CPU).
#   fast_analysis=False: included in the golden, but analysis verification is
#                        opt-in (CTPWA_BASELINE_SLOW=1) because analysis init is
#                        ~3-8 s per config on CPU; DecayInfo fields are still
#                        always checked by the default test.
CONFIGS: dict[str, tuple[bool, bool, str]] = {
    # ---- fast analysis (default pytest) -----------------------------------
    "simple": (True, True, "1 chain / 1 amplitude minimal baseline"),
    "custom": (True, True, "Custom DSL, free: [-1] (all 4 params free)"),
    "custom_q0": (True, False, "Custom q0() expression"),
    "custom_bw": (True, False, "built-in BW line shape"),
    "constraints": (True, False, "named-variable constraints baseline (4 theta)"),
    "constraints_fix": (True, False, "fix_var: r1_mass fixed (known B2 theta divergence)"),
    "constraints_free": (True, False, "fix_var + free_var (known B2 theta divergence)"),
    "constraints_range": (True, False, "var_range overrides theta bounds"),
    "constraints_equal": (True, False, "var_equal ghost slot (known B2 theta divergence)"),
    "constraints_gauss": (True, False, "gauss_constr penalty config"),
    "simple_ext": (True, False, "external Resonances file"),
    "dupjp": (True, False, "duplicate [J,P] blocks under one intermediate merged"),
    "ls_filter": (True, False, "LS partial-wave whitelist baseline (4 waves)"),
    "ls_filter_constrained": (True, False, "LS whitelist constrained (1 wave)"),
    "simple_filtered": (True, False, "Constraints.chains external filter file"),
    "ident2": (True, False, "identical particles nSigma=2 (S2)"),
    "ident3": (True, False, "identical particles nSigma=6 (S3)"),
    "ident4": (True, True, "identical Ks pair nSigma=2 + multiple SL groups"),
    "deep_4pi0": (True, True, "zero-SL-combination chain (nSL=0) + deep chains"),
    "eff": (True, False, "phsp_truth shared sample (fit fractions/efficiency)"),
    "eff2": (True, False, "two partial waves + phsp_truth (P0.4 state tests)"),
    "flatte": (True, False, "Flatte three-parameter line shape"),
    "interp": (True, False, "Interp external shape file (0 theta)"),
    "ppbar_2pi0": (True, False, "multi-mode pairing / deep chain"),
    "free_phsp": (True, False, "free_phsp_amplitudes streaming mode"),
    "hess_mult": (True, True, "chain x step multiplicative coupling (step params)"),
    "static_nodes": (True, False, "static node budget (nNodes=3)"),
    # ---- slow analysis (golden recorded; verified with CTPWA_BASELINE_SLOW=1)
    "no_trans": (False, False, "multi-chain without trans (contrast with with_trans)"),
    "with_trans": (False, True, "trans folding; B2: duplicate DecayInfo theta slots"),
    "with_deep_trans": (False, True, "deep trans folding (16 amplitudes -> 4/8 free)"),
    "trans_multi": (False, False, "three-charge-channel trans (6 -> 2 couplings)"),
    "trans_multi_none": (False, False, "three-charge-channel without trans (6 couplings)"),
    "trans_multi_step": (False, True, "trans + step params (24 amplitudes -> 6/8 free)"),
    "trans_multi_step_none": (False, True, "trans absent contrast (24 amplitudes -> 18/24 free)"),
}

SLOW_REASONS = {
    "no_trans": "analysis init ~4 s on CPU (3 chains / 6 amplitudes)",
    "with_trans": "analysis init ~4 s on CPU (3 chains / 6 amplitudes)",
    "with_deep_trans": "analysis init ~3 s on CPU (16 amplitudes / deep chains)",
    "trans_multi": "analysis init ~8 s on CPU (5 particles / 6 amplitudes / trans pairing)",
    "trans_multi_none": "analysis init ~8 s on CPU (5 particles / 6 amplitudes)",
    "trans_multi_step": "analysis init ~7 s on CPU (24 amplitudes / step params)",
    "trans_multi_step_none": "analysis init ~7 s on CPU (24 amplitudes / step params)",
}

# Every other config in tests/configs is explicitly listed here with the
# exclusion reason.  The capture script asserts that no config is silently
# omitted (included + excluded == all *.yml in tests/configs).
EXCLUDED_CONFIGS: dict[str, str] = {
    "baryon_cp": "baryon CP / shuffle numerical config; covered by numerical tests, not a static-model baseline config",
    "baryon_cp_shuffle": "baryon CP / shuffle numerical config; covered by numerical tests",
    "bf": "branching-fraction helper config; covered by efficiency/BF tests",
    "bf_d3": "branching-fraction helper config; covered by efficiency/BF tests",
    "bf_global0": "branching-fraction helper config; covered by efficiency/BF tests",
    "bf_indirect": "branching-fraction helper config; covered by efficiency/BF tests",
    "bf_nobf": "branching-fraction helper config; covered by efficiency/BF tests",
    "bf_nobf2": "branching-fraction helper config; covered by efficiency/BF tests",
    "bf_res4": "branching-fraction helper config; covered by efficiency/BF tests",
    "bf_step0": "branching-fraction helper config; covered by efficiency/BF tests",
    "bf_steps": "branching-fraction helper config; covered by efficiency/BF tests",
    "chain_res_filter": "chain/resonance filter feature config; overlaps ls_filter / simple_filtered; dedicated tests cover it",
    "custom_bw_func": "Custom DSL functional-equivalence numerical config; static DSL plan covered by custom/custom_q0",
    "custom_bwr_func": "Custom DSL functional-equivalence numerical config; static DSL plan covered by custom/custom_q0",
    "custom_flatte_func": "Custom DSL functional-equivalence numerical config; static DSL plan covered by custom/custom_q0",
    "custom_q0_func": "Custom DSL functional-equivalence numerical config; static DSL plan covered by custom/custom_q0",
    "custom_p17": "17-parameter Custom stress config; static plan covered by custom/custom_q0, excluded from fast baseline for size",
    "custom_p32": "32-parameter Custom F/dF stress config; DecayInfo construction alone ~3.9 s on CPU",
    "custom_p33": "UNAVAILABLE as a valid config: construction raises RuntimeError ('Custom model supports at most 32 free params (F/dF path)')",
    "flatte4": "multi-channel Flatte numerical config; static structure covered by flatte",
    "flatte8": "multi-channel Flatte numerical config; static structure covered by flatte",
    "eff2_nonuniform": "Track B non-uniform efficiency scenario config; covered by scenarios/test_fit_fraction.py",
    "eff4": "Track B 4-body fit-fraction/efficiency scenario config; covered by scenarios/test_process_4body.py",
    "with_trans_eff": "Track B trans x fit-fraction/efficiency scenario config; covered by scenarios/test_trans.py",
    "free_phsp_ignored": "free_phsp streaming-mode variant; streaming baseline covered by free_phsp",
    "free_phsp_off": "free_phsp streaming-mode variant; streaming baseline covered by free_phsp",
    "gs": "GS line-shape numerical config; analysis init ~5 s on CPU, excluded from fast baseline (line-shape numerics covered elsewhere)",
    "ident2_swap": "identical-particle label-swap regression config; covered by identical-particle tests (same static model as ident2)",
    "ident3_swap": "identical-particle label-swap regression config; covered by identical-particle tests (same static model as ident3)",
    "ident4_swap": "identical-particle label-swap regression config; covered by identical-particle tests (same static model as ident4)",
    "ident4_phsp_swap": "identical-particle phsp label-swap regression config; covered by identical-particle tests",
    "legend_modes": "legends-rule allocation regression config; covered by legend tests; legends are recorded for included configs",
    "nested_free": "nested free-parameter stress config (init ~4 s on CPU); covered by nested-resonance tests",
    "plot_obs": "plot/observable config; covered by plot-observable tests; not part of the static model",
    "pol2187": "high-polarization stress config (nPolar=2187, large memory/time); covered by precision/polarization tests",
    "pol243": "high-polarization stress config (nPolar=243); covered by precision/polarization tests",
    "pol81": "high-polarization stress config (nPolar=81); covered by precision/polarization tests",
    "resonance_simple": "external Resonances fragment, not a standalone config (DecayInfo invalid / 0 chains); normal external-resonance path covered by simple_ext",
}

# Deterministic complex probe used to cross-check the coupling map alongside
# the unit basis.  Values are deliberately non-integer so a truncated basis
# cannot accidentally match the probe.
PROBE_REAL_BASE = 0.7
PROBE_REAL_STEP = 0.2
PROBE_IMAG_BASE = -0.3
PROBE_IMAG_STEP = 0.1

LINEARITY_TOL = 1e-9


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
def _quiet(fn):
    """Run fn() while silencing C++ fd-level stdout/stderr (ctpwa prints a lot)."""
    with open(os.devnull, "w") as devnull:
        old_out, old_err = os.dup(1), os.dup(2)
        try:
            os.dup2(devnull.fileno(), 1)
            os.dup2(devnull.fileno(), 2)
            return fn()
        finally:
            os.dup2(old_out, 1)
            os.dup2(old_err, 2)
            os.close(old_out)
            os.close(old_err)


def _jsonable(value: Any) -> Any:
    """Convert torch/numpy/containers to strict JSON-compatible Python values."""
    if isinstance(value, bool) or isinstance(value, str) or value is None:
        return value
    if isinstance(value, int):
        return int(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"non-finite float in golden capture: {value!r}")
        return float(value)
    if isinstance(value, complex):
        if not (math.isfinite(value.real) and math.isfinite(value.imag)):
            raise ValueError(f"non-finite complex in golden capture: {value!r}")
        return [float(value.real), float(value.imag)]
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    # torch tensor / numpy scalar or array
    if hasattr(value, "tolist"):
        return _jsonable(value.tolist())
    if hasattr(value, "item"):
        return _jsonable(value.item())
    raise TypeError(f"cannot JSON-serialize {type(value).__name__}: {value!r}")


def _complex_vector(t) -> list[list[float]]:
    vals = t.detach().cpu().tolist()
    out: list[list[float]] = []
    for c in vals:
        c = complex(c)
        if not (math.isfinite(c.real) and math.isfinite(c.imag)):
            raise ValueError(f"non-finite complex value {c!r}")
        out.append([float(c.real), float(c.imag)])
    return out


def _torch():
    import torch

    return torch


# ---------------------------------------------------------------------------
# Capture
# ---------------------------------------------------------------------------
def _di_summary(di) -> dict[str, Any]:
    chains = []
    for cv in di.chains():
        chains.append(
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
    return {
        "is_valid": bool(di.isValid()),
        "n_amplitudes": int(di.nAmplitudes()),
        "n_free_params": int(di.nFreeParams()),
        "n_chains": len(chains),
        "n_exact_chains": len(list(di.exactchains())),
        "has_coupling_matrix": bool(di.hasCouplingMatrix()),
        "amplitude_names": list(di.amplitudeNames()),
        "resonance_names": list(di.resonanceNames()),
        "param_names": list(di.paramNames()),
        "chains": chains,
        "exactchains": list(di.exactchains()),
    }


def _free_blocks(ana) -> list[dict[str, Any]]:
    """getFreeBlockInfo() without the event-dependent nEv field."""
    blocks = []
    for block in ana.getFreeBlockInfo():
        item = {}
        for key, value in block.items():
            if key == "nEv":
                # Event-count dependent; static model golden must stay
                # event-count independent (see module docstring).
                continue
            item[key] = _jsonable(value)
        blocks.append(item)
    return blocks


def _coupling_map(ctpwa_mod, ana, n_free: int) -> dict[str, Any]:
    """Reference coupling map: images of complex unit basis + one probe.

    The current runtime's chain x step map is multiplicative, not complex
    linear; we therefore record the basis and probe images plus the residual
    against the complex-linear reconstruction and classify the map kind.
    """
    torch = _torch()
    n_amps = len(ana.getAmplitudeNames())
    unit_outputs: list[list[list[float]]] = []
    probe_input = [
        [PROBE_REAL_BASE + PROBE_REAL_STEP * j, PROBE_IMAG_BASE + PROBE_IMAG_STEP * j]
        for j in range(n_free)
    ]
    probe_output: list[list[float]] = []
    linear_residual = 0.0
    if n_free > 0:
        device = (torch.device("cuda:0") if ctpwa_mod.backend() == "cuda"
                  else torch.device("cpu"))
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
    if n_free > 0 and n_amps > 0 and unit_outputs:
        for i in range(n_amps):
            recon = 0j
            for j in range(n_free):
                pj = complex(*probe_input[j])
                cj = complex(*unit_outputs[j][i])
                recon += pj * cj
            out = complex(*probe_output[i])
            linear_residual = max(linear_residual, abs(out - recon))
    kind = "complex_linear" if linear_residual <= LINEARITY_TOL else "multiplicative_chain_x_step"
    return {
        "n_free": int(n_free),
        "n_amps": int(n_amps),
        "kind": kind,
        "linearity_residual_max": float(linear_residual),
        "unit_basis_outputs": unit_outputs,
        "probe_input": probe_input,
        "probe_output": probe_output,
    }


def _analysis_summary(ctpwa_mod, ana, *, fit_mode: int) -> dict[str, Any]:
    n_vec = int(ana.getNVector())
    n_theta = int(ana.getNFreeTheta())
    param_names = list(ana.getParamNames())
    free_res = ana.getFreeResParams()
    theta_init = [float(x) for x in free_res[0].tolist()]
    theta_lower = [float(x) for x in free_res[1].tolist()]
    theta_upper = [float(x) for x in free_res[2].tolist()]
    out: dict[str, Any] = {
        "fit_mode": int(fit_mode),
        "n_vector": n_vec,
        "n_free_theta": n_theta,
        "n_params": int(ana.getNParams()),
        "param_names": param_names,
        "coupling_param_names": param_names[:n_vec],
        "theta_names": param_names[n_vec:],
        "theta_init": theta_init,
        "theta_lower": theta_lower,
        "theta_upper": theta_upper,
        "n_polarizations": int(ana.getNPolarizations()),
        "sl_vectors": [int(x) for x in ana.getSLVectors().tolist()],
        "amplitude_names": list(ana.getAmplitudeNames()),
        "legends": list(ana.getLegends()),
        "free_blocks": _free_blocks(ana),
        "coupling_map": _coupling_map(ctpwa_mod, ana, n_vec),
    }
    if fit_mode == 0:
        # Cross-checks that only make sense for the reference FREEPARAMS mode.
        theta_ref = param_names[n_vec:]
        slot_names: list[str] = []
        for block in out["free_blocks"]:
            slot_names.extend(block.get("slot_names", []))
        out["_checks"] = {
            "slot_names_concat": slot_names,
            "theta_names_from_blocks_match": slot_names == theta_ref,
            "theta_bounds_ordered": all(
                lo < hi for lo, hi in zip(theta_lower, theta_upper)
            ),
        }
    return out


def _invariants(name: str, di_sum: dict, a0_sum: dict, a1_sum: dict | None, errors: list[str], warnings: list[str]):
    """Sanity checks linking DecayInfo and the actual analysis/AmpCalc slots."""
    n_amp = di_sum["n_amplitudes"]
    if n_amp != len(di_sum["amplitude_names"]):
        errors.append(f"{name}: nAmplitudes({n_amp}) != len(amplitudeNames)")
    if len(a0_sum["amplitude_names"]) != n_amp:
        errors.append(f"{name}: analysis amplitude count != DecayInfo nAmplitudes")
    chain_amp_sum = sum(c["counts"][3] for c in di_sum["chains"])
    if chain_amp_sum != n_amp:
        errors.append(f"{name}: sum(chain amplitude counts)={chain_amp_sum} != nAmplitudes={n_amp}")
    chain_exact_sum = sum(len(c["exactchains"]) for c in di_sum["chains"])
    if chain_exact_sum != len(di_sum["exactchains"]):
        errors.append(f"{name}: sum(chain exactchains)={chain_exact_sum} != nExactChains={len(di_sum['exactchains'])}")
    if a0_sum["n_params"] != 2 * a0_sum["n_vector"] + a0_sum["n_free_theta"]:
        errors.append(f"{name}: nParams != 2*nVector + nFreeTheta")
    if len(a0_sum["param_names"]) != a0_sum["n_vector"] + a0_sum["n_free_theta"]:
        errors.append(f"{name}: len(getParamNames()) != nVector + nFreeTheta")
    if len(a0_sum["coupling_param_names"]) != a0_sum["n_vector"]:
        errors.append(f"{name}: coupling param name count != nVector")
    if len(a0_sum["theta_names"]) != a0_sum["n_free_theta"]:
        errors.append(f"{name}: theta name count != nFreeTheta")
    if di_sum["param_names"] != a0_sum["coupling_param_names"]:
        errors.append(f"{name}: DecayInfo.paramNames() != analysis coupling names (fit_mode=0)")
    if len(di_sum["param_names"]) != a0_sum["n_vector"]:
        errors.append(f"{name}: len(DecayInfo.paramNames()) != analysis nVector")
    if len(a0_sum["theta_init"]) != a0_sum["n_free_theta"]:
        errors.append(f"{name}: freeRes shape != nFreeTheta")
    if sum(a0_sum["sl_vectors"]) != n_amp:
        errors.append(f"{name}: sum(getSLVectors())={sum(a0_sum['sl_vectors'])} != nAmplitudes={n_amp}")
    for block in a0_sum["free_blocks"]:
        cas = block.get("cas_idx")
        if 0 <= cas < len(a0_sum["sl_vectors"]):
            if block.get("nSL") != a0_sum["sl_vectors"][cas]:
                errors.append(
                    f"{name}: block cas_idx={cas} nSL={block.get('nSL')} != sl_vectors[{cas}]={a0_sum['sl_vectors'][cas]}"
                )
        if block.get("nPolar") != a0_sum["n_polarizations"]:
            errors.append(f"{name}: block nPolar != analysis nPolarizations")
    checks = a0_sum.get("_checks", {})
    if not checks.get("theta_names_from_blocks_match", False):
        warnings.append(
            f"{name}: block slot_names concatenation != theta_names: "
            f"{checks.get('slot_names_concat')} vs {a0_sum['theta_names']}"
        )
    if not checks.get("theta_bounds_ordered", False):
        warnings.append(f"{name}: theta bounds are not ordered lower < upper")
    # Mode-1 (VSPACE) invariants: physical model must not change.
    if a1_sum is not None:
        if a1_sum["n_free_theta"] != a0_sum["n_free_theta"]:
            errors.append(f"{name}: VSPACE nFreeTheta != FREEPARAMS nFreeTheta")
        if a1_sum["theta_names"] != a0_sum["theta_names"]:
            errors.append(f"{name}: VSPACE theta names != FREEPARAMS theta names")
        if a1_sum["theta_init"] != a0_sum["theta_init"]:
            errors.append(f"{name}: VSPACE theta init != FREEPARAMS theta init")
        if a1_sum["amplitude_names"] != a0_sum["amplitude_names"]:
            errors.append(f"{name}: VSPACE amplitude names != FREEPARAMS amplitude names")
        if a1_sum["sl_vectors"] != a0_sum["sl_vectors"]:
            errors.append(f"{name}: VSPACE SL vectors != FREEPARAMS SL vectors")


def capture_one(ctpwa, name: str, fast: bool, vspace: bool, note: str, *, timings: dict) -> dict[str, Any]:
    cfg = CONFIGS_DIR / f"{name}.yml"
    if not cfg.exists():
        raise FileNotFoundError(f"missing config: {cfg}")

    t0 = time.perf_counter()
    di = _quiet(lambda: ctpwa.decayinfo(str(cfg)))
    t_di = time.perf_counter() - t0
    di_sum = _di_summary(di)

    t0 = time.perf_counter()
    a0 = _quiet(lambda: ctpwa.analysis(str(cfg), 0))
    t_a0 = time.perf_counter() - t0
    a0_sum = _analysis_summary(ctpwa, a0, fit_mode=0)
    theta_ref = a0_sum["theta_names"]
    di_theta = list(di.resonanceParamNames())
    di_theta_matches = di_theta == theta_ref

    a1_sum = None
    t_a1 = None
    if vspace:
        t0 = time.perf_counter()
        a1 = _quiet(lambda: ctpwa.analysis(str(cfg), 1))
        t_a1 = time.perf_counter() - t0
        a1_sum = _analysis_summary(ctpwa, a1, fit_mode=1)
        a1_sum.pop("_checks", None)
        a1.release()
        del a1

    errors: list[str] = []
    warnings: list[str] = []
    _invariants(name, di_sum, a0_sum, a1_sum, errors, warnings)

    # Reference theta list comes from actual AmpCalc slots; only record the
    # legacy DecayInfo list when it agrees (never lock a B2-wrong value).
    if di_theta_matches:
        di_sum["resonance_param_names"] = di_theta
        di_sum["resonance_param_names_status"] = "matches_ampcalc_slots"
    else:
        di_sum["resonance_param_names"] = None
        di_sum["resonance_param_names_status"] = "known_B2_divergence_not_locked"
        di_sum["resonance_param_names_legacy_count"] = len(di_theta)
        di_sum["resonance_param_names_legacy_unique_count"] = len(set(di_theta))
        warnings.append(
            f"{name}: DecayInfo.resonanceParamNames() diverges from actual AmpCalc slots "
            f"(legacy count {len(di_theta)} vs reference {len(theta_ref)}); B2/P1.3"
        )

    # Populate the golden; internal _checks are not serialized.
    a0_public = {k: v for k, v in a0_sum.items() if not k.startswith("_")}
    a0_checks = a0_sum.get("_checks", {})
    entry: dict[str, Any] = {
        "config": f"tests/configs/{name}.yml",
        "note": note,
        "analysis_verified_in_fast_pytest": bool(fast),
        "vspace_recorded": bool(vspace),
        "fit_modes": {
            "0": {
                "decay_info": di_sum,
                "analysis": a0_public,
            }
        },
        "cross_checks": {
            "theta_names_from_free_blocks_match": bool(
                a0_checks.get("theta_names_from_blocks_match", False)
            ),
            "theta_bounds_ordered": bool(a0_checks.get("theta_bounds_ordered", False)),
            "decayinfo_theta_matches_ampcalc_slots": bool(di_theta_matches),
            "coupling_map_linear": a0_public["coupling_map"]["kind"] == "complex_linear",
        },
    }
    if not fast:
        entry["slow_reason"] = SLOW_REASONS.get(name, "slow analysis initialization")
    if a1_sum is not None:
        entry["fit_modes"]["1"] = {"analysis": a1_sum}
    if warnings:
        entry["capture_warnings"] = warnings
    if errors:
        raise AssertionError("; ".join(errors))

    timings[name] = {
        "decay_info_seconds": round(t_di, 4),
        "analysis_mode0_seconds": round(t_a0, 4),
        **({"analysis_mode1_seconds": round(t_a1, 4)} if t_a1 is not None else {}),
    }

    a0.release()
    del a0, di
    return entry


# ---------------------------------------------------------------------------
# Comparison / CLI
# ---------------------------------------------------------------------------
def _walk_diff(got: Any, want: Any, path: str, diffs: list[str], max_diffs: int = 30):
    """Recursive compare; floats use a tight tolerance, everything else exact."""
    if len(diffs) >= max_diffs:
        return
    if isinstance(got, bool) or isinstance(want, bool):
        if got != want:
            diffs.append(f"{path}: got {got!r}, want {want!r}")
        return
    if isinstance(got, (int, float)) and isinstance(want, (int, float)):
        if not math.isclose(float(got), float(want), rel_tol=1e-12, abs_tol=1e-12):
            diffs.append(f"{path}: got {got!r}, want {want!r}")
        return
    if isinstance(got, dict) and isinstance(want, dict):
        for key in sorted(set(got) | set(want)):
            if key not in got:
                diffs.append(f"{path}/{key}: missing in new capture")
            elif key not in want:
                diffs.append(f"{path}/{key}: new field (not in golden)")
            else:
                _walk_diff(got[key], want[key], f"{path}/{key}", diffs, max_diffs)
        return
    if isinstance(got, list) and isinstance(want, list):
        if len(got) != len(want):
            diffs.append(f"{path}: list length got {len(got)}, want {len(want)}")
        for i, (g, w) in enumerate(zip(got, want)):
            _walk_diff(g, w, f"{path}[{i}]", diffs, max_diffs)
        return
    if got != want:
        diffs.append(f"{path}: got {got!r}, want {want!r}")


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default=str(DEFAULT_OUT), help="golden JSON output path")
    parser.add_argument("--check", action="store_true", help="compare against --out instead of writing")
    parser.add_argument("--configs", default="", help="comma-separated config subset (default: all)")
    parser.add_argument("--fast-only", action="store_true", help="only configs marked fast_analysis")
    args = parser.parse_args(argv)

    # Sanity: every config in tests/configs must be either included or
    # explicitly excluded (no silent omissions).
    all_configs = sorted(p.stem for p in CONFIGS_DIR.glob("*.yml"))
    unlisted = [c for c in all_configs if c not in CONFIGS and c not in EXCLUDED_CONFIGS]
    if unlisted:
        print(f"[capture] ERROR: configs neither included nor excluded: {unlisted}", file=sys.stderr)
        return 2
    both = sorted(set(CONFIGS) & set(EXCLUDED_CONFIGS))
    if both:
        print(f"[capture] ERROR: configs both included and excluded: {both}", file=sys.stderr)
        return 2

    selected = list(CONFIGS)
    if args.configs:
        requested = [c.strip() for c in args.configs.split(",") if c.strip()]
        unknown = [c for c in requested if c not in CONFIGS]
        if unknown:
            print(f"[capture] ERROR: unknown configs: {unknown}", file=sys.stderr)
            return 2
        selected = requested
    if args.fast_only:
        selected = [c for c in selected if CONFIGS[c][0]]

    old_cwd = os.getcwd()
    os.chdir(TESTS_DIR)  # data paths in configs are relative to tests/
    try:
        import torch
        import ctpwa

        build_info = ctpwa.build_info()
        print(
            f"[capture] backend={ctpwa.backend()} precision={build_info.get('precision')} "
            f"build_time={build_info.get('build_time')} configs={len(selected)}",
            file=sys.stderr,
        )
        timings: dict[str, dict[str, float]] = {}
        configs_out: dict[str, Any] = {}
        warnings_all: list[str] = []
        errors_all: list[str] = []
        for i, name in enumerate(selected, 1):
            fast, vspace, note = CONFIGS[name]
            t0 = time.perf_counter()
            try:
                entry = capture_one(ctpwa, name, fast, vspace, note, timings=timings)
            except Exception as exc:  # noqa: BLE001
                msg = f"{name}: {type(exc).__name__}: {exc}"
                errors_all.append(msg)
                print(f"[capture] FAIL {msg}", file=sys.stderr)
                continue
            configs_out[name] = entry
            warnings_all.extend(entry.get("capture_warnings", []))
            dt = time.perf_counter() - t0
            print(
                f"[capture] [{i}/{len(selected)}] {name}: {dt:.2f}s "
                f"nVec={entry['fit_modes']['0']['analysis']['n_vector']} "
                f"nTheta={entry['fit_modes']['0']['analysis']['n_free_theta']} "
                f"nAmp={entry['fit_modes']['0']['decay_info']['n_amplitudes']}",
                file=sys.stderr,
            )
        if errors_all:
            print(f"[capture] {len(errors_all)} config(s) failed invariant checks", file=sys.stderr)
            return 1

        payload: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "capture_meta": {
                "captured_at_utc": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "tool": "scripts/capture_static_model_baseline.py",
                "reference": (
                    "actual analysis/AmpCalc slots and fit parameter vector: "
                    "getParamNames()+getFreeResParams()+getSLVectors()+getFreeBlockInfo()+getExtendedVector(); "
                    "DecayInfo legacy theta names recorded only when they agree with actual slots"
                ),
                "backend": ctpwa.backend(),
                "build_info": build_info,
                "python": sys.version.split()[0],
                "torch": torch.__version__,
                "probe_definition": {
                    "real": f"{PROBE_REAL_BASE} + {PROBE_REAL_STEP}*j",
                    "imag": f"{PROBE_IMAG_BASE} + {PROBE_IMAG_STEP}*j",
                    "linearity_tol": LINEARITY_TOL,
                },
                "golden_scope": {
                    "fast_analysis_configs": [c for c in CONFIGS if CONFIGS[c][0]],
                    "slow_opt_in_configs": [c for c in CONFIGS if not CONFIGS[c][0]],
                    "vspace_configs": [c for c in CONFIGS if CONFIGS[c][1]],
                },
                "known_b2_divergences": [
                    c
                    for c in CONFIGS
                    if c in configs_out
                    and configs_out[c]["fit_modes"]["0"]["decay_info"][
                        "resonance_param_names_status"
                    ]
                    != "matches_ampcalc_slots"
                ],
                "timings_seconds": timings,
                "warnings": warnings_all,
            },
            "configs": configs_out,
            "excluded_configs": EXCLUDED_CONFIGS,
        }

        if args.check:
            out_path = Path(args.out)
            if not out_path.exists():
                print(f"[capture] ERROR: --check target does not exist: {out_path}", file=sys.stderr)
                return 2
            want = _load_json(out_path)
            diffs: list[str] = []
            want_configs = want.get("configs", {})
            compared = payload["configs"]
            if args.configs or args.fast_only:
                # Subset check: compare only the requested configs (still require
                # them to exist in the golden).
                missing = sorted(set(compared) - set(want_configs))
                if missing:
                    diffs.append(f"configs: requested config(s) missing from golden: {missing}")
                compared = {k: v for k, v in compared.items() if k in want_configs}
            _walk_diff(compared, {k: want_configs[k] for k in compared}, "configs", diffs)
            _walk_diff(payload.get("excluded_configs", {}), want.get("excluded_configs", {}), "excluded_configs", diffs)
            if diffs:
                print(f"[capture] CHECK FAILED: {len(diffs)} difference(s) (first {min(len(diffs), 30)}):", file=sys.stderr)
                for d in diffs[:30]:
                    print(f"  - {d}", file=sys.stderr)
                return 1
            print(f"[capture] CHECK OK: {len(payload['configs'])} configs match {out_path}", file=sys.stderr)
            return 0

        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"[capture] wrote {out_path}", file=sys.stderr)
        return 0
    finally:
        os.chdir(old_cwd)


if __name__ == "__main__":
    raise SystemExit(main())
