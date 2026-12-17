"""M2 Phase 2B (G2B) acceptance: interleaved analysis state (theta / resident A / Gram).

Phase 0 (M1) recorded a mixed-parameter-point defect (**B4**) in this file as a
strict xfail: ``getHessian(params)`` rebuilt the resident amplitudes + phsp Gram
at ``params``' theta but left the recorded theta consumed by
``getFitFractions`` at the previous theta point; the A/Gram/theta state was
revised by several independent entry points (see
``doc/architecture-m2-phase2b-design.md`` §1.3.1).  The design also listed four
stale-Gram paths (§1.3.2 G1-G4): even when A and theta agreed, the phsp Gram
could still describe an older theta point.

Phase 2B replaces the scattered state with one protocol:
  * ``EventData`` (immutable data/weights/layout), ``AnalysisState`` (theta /
    resident A / Gram + ``ensureAmplitudes`` / ``ensureGram``), ``FitSnapshot``
    (call-scoped read-only versioned view) and one fit ``AmplitudeRuntime`` per
    analysis object;
  * ``getHessian(params)`` synchronizes the recorded theta/A/Gram to ``params``'
    theta (decision D2 -> B4 fix); the strict xfail was removed and replaced by
    ``test_get_hessian_synchronizes_recorded_theta``;
  * ``getFitFractions`` / ``getEfficiency`` rebuild the Gram when ``hessian_in``
    is omitted (decision D3), so the fit-fraction error column is derived from
    the Gram at the current theta.

Reference theta points (``eff2``: 2 partial waves, 4 theta; ``phsp_truth`` ==
``phsp`` so fit fractions are available on CPU): theta1 = nominal config values,
theta2 = 0.95 * nominal.  The coupling seed 2 is chosen so that **both** theta
points have a positive-definite coupling Hessian: the fit-fraction error column
is non-zero and depends on the Gram (stale Gram at G1/G2 changes it by 7-28 %
on the current build).  That is what makes the stale-Gram regressions
observable through the public Python API.

Tests:
  * ``test_interleaved_nll_hessian_outputs_are_reproducible`` — guard: NLL /
    Hessian / full fit fractions (center + error) are stable under interleaving
    with reCalcAmp / writeResult / writeInterfResult at two theta points.
  * ``test_recalc_amp_and_nll_theta_sync`` — guard: operations that own theta
    keep resident A and full fit fractions aligned at theta1/theta2, including
    ``getHessian(theta2) -> getNLL(theta1)`` (G2).
  * ``test_get_hessian_synchronizes_recorded_theta`` — B4 regression: after
    ``getNLL(p1) -> getHessian(p2)`` resident A, Gram, recorded theta and
    ``getFitFractions`` (center + error) are all at theta2; no strict xfail.
  * ``test_gram_staleness_regressions`` — G1/G2/D3: ``getNLL -> FF``,
    ``getHessian -> getNLL -> FF``, explicit-Hessian fast path, ``reCalcAmp``
    and ``getNLL -> getHessian -> FF`` all match fresh references.
  * ``test_efficiency_tracks_current_theta`` — ``getEfficiency`` follows the
    recorded theta (A/theta state) across NLL/Hessian/reCalcAmp/writeResult.
    For eff2 its error is MC-statistics dominated (``phsp_truth`` == ``phsp``
    and one amplitude per partial wave -> the parameter-error Jacobian vanishes
    identically), so the Gram-specific assertion is carried by the
    fit-fraction tests above; ``test_m2_write_interf.py`` additionally checks
    the error matrices computed from the Gram.
  * ``test_two_instances_keep_theta_state_isolated`` — two analysis instances
    do not share theta/A/Gram state.

State-protocol failure/recovery, getIntensity/generateMC isolation and static
contracts live in ``test_m2_state_protocol.py``, ``test_m2_write_interf.py`` and
``test_m2_boundaries.py``.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

import ctpwa

CONFIGS_DIR = Path(__file__).resolve().parent / "configs"
CONFIG = "eff2"

# Coupling seed and theta scales of the two reference points.  Both points have
# a positive-definite coupling Hessian for this seed, so fit-fraction errors are
# non-zero and Gram-sensitive (stale Gram changes the error column by 7-28 %).
SEED = 2
THETA_SCALE_1 = 1.0
THETA_SCALE_2 = 0.95

# Tolerances for comparing repeated evaluations / independent fresh references.
NLL_RTOL = 1e-12
HESS_RTOL = 1e-10
TENSOR_RTOL = 1e-10
TENSOR_ATOL = 1e-12
# Center values are direct weighted integrals (deterministic to ~1e-10 rel).
FF_CENTER_RTOL = 1e-10
FF_CENTER_ATOL = 1e-12
# Error columns come from finite-difference Jacobians + covariance inversion and
# vary at ~1e-10 relative between fresh runs on CPU (parallel reductions); on
# CUDA the reduction order is less repeatable, so allow 1e-6 there.  The
# stale-Gram signal is 7-28 % relative, so both tolerances stay strict.
_IS_CPU = ctpwa.backend() == "cpu"
FF_ERR_RTOL = 1e-8 if _IS_CPU else 1e-6
FF_ERR_ATOL = 1e-11
# getEfficiency errors (MC-statistics dominated for eff2) also vary ~1e-10 rel.
EFF_ERR_RTOL = 1e-8 if _IS_CPU else 1e-6
EFF_ERR_ATOL = 1e-11
# A positive-definite joint Hessian used to exercise the explicit-Hessian fast
# path (getFitFractions(..., hessian_in) must not depend on the Gram).
PD_HESSIAN_SCALE = 100.0


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _complex_dtype():
    return torch.complex128 if ctpwa.build_info()["complex_bytes"] == 16 else torch.complex64


def _params(ana, device, seed: int = SEED, theta_scale: float = 1.0):
    """Deterministic unified parameters [Re p, Im p, theta] generated on CPU."""
    nv, nt = ana.getNVector(), ana.getNFreeTheta()
    p = torch.zeros(2 * nv + nt, dtype=torch.float64)
    p[0] = 1.0
    g = torch.Generator().manual_seed(seed)
    if nv > 1:
        p[1:nv] = torch.rand(nv - 1, generator=g) * 0.4
        p[nv + 1 : 2 * nv] = (torch.rand(nv - 1, generator=g) - 0.5) * 0.4
    if nt:
        p[2 * nv :] = ana.getFreeResParams()[0].double() * theta_scale
    return p.to(device)


def _coupling(ana, p, device):
    nv = ana.getNVector()
    cpl = torch.complex(p[:nv], p[nv : 2 * nv]).to(dtype=_complex_dtype())
    return cpl.contiguous().to(device)


def _assert_tensor_close(got, want, label: str, *, rtol=TENSOR_RTOL, atol=TENSOR_ATOL):
    got = got.detach().cpu()
    want = want.detach().cpu()
    if got.is_complex() or want.is_complex():
        got = got.to(torch.complex128)
        want = want.to(torch.complex128)
    else:
        got = got.double()
        want = want.double()
    assert got.shape == want.shape, f"{label}: shape {tuple(got.shape)} != {tuple(want.shape)}"
    if not torch.allclose(got, want, rtol=rtol, atol=atol):
        diff = float((got - want).abs().max())
        scale = float(want.abs().max())
        raise AssertionError(f"{label}: max|Δ|={diff:.3e} (scale {scale:.3e})")


def _assert_nll_close(got, want, label: str):
    assert abs(got - want) <= NLL_RTOL * max(1.0, abs(want)), (
        f"{label}: NLL {got!r} != {want!r}"
    )


def _assert_two_col_close(
    got,
    want,
    label: str,
    *,
    center_rtol,
    center_atol,
    err_rtol,
    err_atol,
):
    """Compare a [n, 2] = [center, error] result column by column."""
    got = got.detach().cpu().double()
    want = want.detach().cpu().double()
    assert got.shape == want.shape, f"{label}: shape {tuple(got.shape)} != {tuple(want.shape)}"
    assert got.shape[1] == 2, f"{label}: expected [n, 2], got {tuple(got.shape)}"
    _assert_tensor_close(
        got[:, 0], want[:, 0], f"{label} center", rtol=center_rtol, atol=center_atol
    )
    _assert_tensor_close(
        got[:, 1], want[:, 1], f"{label} error", rtol=err_rtol, atol=err_atol
    )


def _assert_ff_close(got, want, label: str):
    _assert_two_col_close(
        got,
        want,
        label,
        center_rtol=FF_CENTER_RTOL,
        center_atol=FF_CENTER_ATOL,
        err_rtol=FF_ERR_RTOL,
        err_atol=FF_ERR_ATOL,
    )


def _assert_eff_close(got, want, label: str):
    _assert_two_col_close(
        got,
        want,
        label,
        center_rtol=FF_CENTER_RTOL,
        center_atol=FF_CENTER_ATOL,
        err_rtol=EFF_ERR_RTOL,
        err_atol=EFF_ERR_ATOL,
    )


def _fresh_eff2():
    return ctpwa.analysis(str(CONFIGS_DIR / f"{CONFIG}.yml"), 0)


# ---------------------------------------------------------------------------
# Reference state at two theta points (computed once per module)
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def eff2_refs(dev):
    """Reference A / fit fractions / efficiency / NLL / Hessian at theta1, theta2.

    References are produced by ``reCalcAmp`` (which synchronizes recorded theta
    + resident A + Gram) so they describe a consistent parameter point.  The
    per-sample error column of the no-Hessian fit fractions is included: with
    seed 2 it is non-zero at both theta points and therefore detects a stale
    Gram.
    """
    ana = _fresh_eff2()
    p1 = _params(ana, dev, seed=SEED, theta_scale=THETA_SCALE_1)
    p2 = _params(ana, dev, seed=SEED, theta_scale=THETA_SCALE_2)
    nv, nt = ana.getNVector(), ana.getNFreeTheta()
    assert nt == 4 and nv == 2, f"{CONFIG} baseline expects nVec=2, nTheta=4; got {nv},{nt}"
    t1 = p1[2 * nv :].contiguous()
    t2 = p2[2 * nv :].contiguous()
    cpl1 = _coupling(ana, p1, dev)
    cpl2 = _coupling(ana, p2, dev)
    # Positive-definite joint Hessian for the explicit-Hessian fast path.
    H_pd = torch.eye(2 * nv + nt, dtype=torch.float64, device=dev) * PD_HESSIAN_SCALE

    refs = {
        "p1": p1,
        "p2": p2,
        "cpl1": cpl1,
        "cpl2": cpl2,
        "t1": t1,
        "t2": t2,
        "H_pd": H_pd,
    }

    ana.reCalcAmp(t1)
    refs["A1"] = ana.getPhspTensor().cpu().to(torch.complex128).clone()
    refs["ff1_full"] = ana.getFitFractions(cpl1).detach().cpu().double().clone()
    refs["ff1"] = refs["ff1_full"][:, 0].clone()
    refs["ff1_full_H"] = ana.getFitFractions(cpl1, H_pd).detach().cpu().double().clone()
    refs["nll1"] = float(ana.getNLL(p1))
    H1_dev = ana.getHessian(p1)
    refs["H1_dev"] = H1_dev.detach().clone()
    refs["H1"] = H1_dev.detach().cpu().double().clone()

    ana.reCalcAmp(t2)
    refs["A2"] = ana.getPhspTensor().cpu().to(torch.complex128).clone()
    refs["ff2_full"] = ana.getFitFractions(cpl1).detach().cpu().double().clone()
    refs["ff2"] = refs["ff2_full"][:, 0].clone()
    refs["ff2_full_H"] = ana.getFitFractions(cpl1, H_pd).detach().cpu().double().clone()
    refs["nll2"] = float(ana.getNLL(p2))
    H2_dev = ana.getHessian(p2)
    refs["H2_dev"] = H2_dev.detach().clone()
    refs["H2"] = H2_dev.detach().cpu().double().clone()

    ana.release()

    # Sanity: the two theta points really are distinguishable, and the
    # fit-fraction errors are non-zero + theta-sensitive (otherwise the
    # stale-Gram regressions below would be vacuous).
    assert not torch.allclose(refs["A1"], refs["A2"], rtol=1e-9, atol=1e-12)
    assert not torch.allclose(refs["ff1"], refs["ff2"], rtol=1e-6, atol=1e-8)
    assert abs(refs["nll1"] - refs["nll2"]) > 1e-6
    err1, err2 = refs["ff1_full"][:, 1], refs["ff2_full"][:, 1]
    assert torch.isfinite(err1).all() and torch.isfinite(err2).all()
    assert torch.all(err1 > 1e-6) and torch.all(err2 > 1e-6), (
        "eff2 seed/theta choice must yield non-zero, PD coupling-Hessian errors "
        f"for a meaningful stale-Gram test (err1={err1.tolist()}, err2={err2.tolist()})"
    )
    assert not torch.allclose(err1, err2, rtol=1e-3, atol=1e-6), (
        "fit-fraction errors must depend on theta for the stale-Gram test"
    )
    err1_h, err2_h = refs["ff1_full_H"][:, 1], refs["ff2_full_H"][:, 1]
    assert torch.all(err1_h > 1e-6) and torch.all(err2_h > 1e-6), (
        "explicit-Hessian fast-path reference must yield non-zero errors"
    )
    return refs


# ---------------------------------------------------------------------------
# Guards: operations that own theta keep state consistent / reproducible
# ---------------------------------------------------------------------------
def test_interleaved_nll_hessian_outputs_are_reproducible(eff2_refs, tmp_path):
    """Interleave NLL/Hessian/reCalcAmp/writeResult/writeInterfResult at two theta points."""
    refs = eff2_refs
    p1, p2 = refs["p1"], refs["p2"]
    cpl1 = refs["cpl1"]
    t2 = refs["t2"]
    ana = _fresh_eff2()
    try:
        # Base point theta1.
        nll1 = float(ana.getNLL(p1))
        H1 = ana.getHessian(p1).cpu().double()
        _assert_nll_close(nll1, refs["nll1"], "NLL(theta1)")
        _assert_tensor_close(H1, refs["H1"], "Hessian(theta1)", rtol=HESS_RTOL)
        _assert_tensor_close(ana.getPhspTensor(), refs["A1"], "resident A(theta1)")

        # Switch to theta2 and back; getNLL records the theta used by getFitFractions.
        nll2 = float(ana.getNLL(p2))
        _assert_nll_close(nll2, refs["nll2"], "NLL(theta2)")
        _assert_tensor_close(ana.getPhspTensor(), refs["A2"], "resident A after getNLL(theta2)")
        _assert_ff_close(
            ana.getFitFractions(cpl1), refs["ff2_full"], "FF (center+error) after getNLL(theta2)"
        )

        # Interleave output routines at the *other* theta point.
        out_a = tmp_path / "inter_a.root"
        out_b = tmp_path / "inter_b.root"
        ana.writeResult(p2, str(out_a), 0, [], refs["H2_dev"])
        _assert_tensor_close(
            ana.getPhspTensor(), refs["A2"], "resident A after writeResult(theta2)"
        )
        _assert_ff_close(
            ana.getFitFractions(cpl1), refs["ff2_full"], "FF after writeResult(theta2)"
        )
        nll1b = float(ana.getNLL(p1))
        _assert_nll_close(nll1b, refs["nll1"], "NLL(theta1) after writeResult(theta2)")
        _assert_tensor_close(
            ana.getPhspTensor(), refs["A1"], "resident A after writeResult(theta2)->NLL(theta1)"
        )
        _assert_ff_close(
            ana.getFitFractions(cpl1),
            refs["ff1_full"],
            "FF (center+error) after writeResult(theta2)->NLL(theta1)",
        )

        ana.writeInterfResult(p2, str(out_b), [[0, 1]])
        _assert_tensor_close(
            ana.getPhspTensor(), refs["A2"], "resident A after writeInterfResult(theta2)"
        )
        _assert_ff_close(
            ana.getFitFractions(cpl1),
            refs["ff2_full"],
            "FF (center+error) after writeInterfResult(theta2)",
        )
        nll1c = float(ana.getNLL(p1))
        _assert_nll_close(nll1c, refs["nll1"], "NLL(theta1) after writeInterfResult(theta2)")
        H1c = ana.getHessian(p1).cpu().double()
        _assert_tensor_close(H1c, refs["H1"], "Hessian(theta1) after interleaving", rtol=HESS_RTOL)
        _assert_ff_close(
            ana.getFitFractions(cpl1),
            refs["ff1_full"],
            "FF after getHessian(theta1) following interleaving",
        )

        # reCalcAmp(theta2), then NLL/Hessian back at theta1.
        ana.reCalcAmp(t2)
        nll2b = float(ana.getNLL(p2))
        _assert_nll_close(nll2b, refs["nll2"], "NLL(theta2) after reCalcAmp")
        H2b = ana.getHessian(p2).cpu().double()
        _assert_tensor_close(H2b, refs["H2"], "Hessian(theta2)", rtol=HESS_RTOL)
        _assert_ff_close(
            ana.getFitFractions(cpl1), refs["ff2_full"], "FF after getHessian(theta2)"
        )

        nll1d = float(ana.getNLL(p1))
        H1d = ana.getHessian(p1).cpu().double()
        _assert_nll_close(nll1d, refs["nll1"], "NLL(theta1) final")
        _assert_tensor_close(H1d, refs["H1"], "Hessian(theta1) final", rtol=HESS_RTOL)
        _assert_ff_close(
            ana.getFitFractions(cpl1), refs["ff1_full"], "FF(theta1) final"
        )
    finally:
        ana.release()


def test_recalc_amp_and_nll_theta_sync(eff2_refs):
    """Operations that update theta (reCalcAmp / getNLL / getHessian) keep A + FF aligned."""
    refs = eff2_refs
    p1, p2 = refs["p1"], refs["p2"]
    t1, t2 = refs["t1"], refs["t2"]
    cpl1 = refs["cpl1"]
    ana = _fresh_eff2()
    try:
        # reCalcAmp(theta2): recorded theta + resident A + Gram all at theta2.
        ana.reCalcAmp(t2)
        _assert_tensor_close(ana.getPhspTensor(), refs["A2"], "resident A after reCalcAmp(theta2)")
        _assert_ff_close(
            ana.getFitFractions(cpl1),
            refs["ff2_full"],
            "FF (center+error) after reCalcAmp(theta2)",
        )

        # getNLL(theta1): recorded theta + resident A switch to theta1.  Phase 2B
        # (D3) refreshes the Gram when getFitFractions reads it, so the error
        # column is at theta1 as well (previously it could use theta2's Gram).
        _assert_nll_close(float(ana.getNLL(p1)), refs["nll1"], "NLL(theta1)")
        _assert_tensor_close(ana.getPhspTensor(), refs["A1"], "resident A after getNLL(theta1)")
        _assert_ff_close(
            ana.getFitFractions(cpl1),
            refs["ff1_full"],
            "FF after getNLL(theta1) [G1 stale-Gram regression]",
        )

        # G2: getHessian(theta2) leaves A/Gram at theta2; getNLL(theta1) moves
        # recorded theta + A to theta1.  getFitFractions must use theta1's Gram.
        ana.getHessian(p2)
        _assert_nll_close(float(ana.getNLL(p1)), refs["nll1"], "NLL(theta1) after getHessian(theta2)")
        _assert_tensor_close(
            ana.getPhspTensor(), refs["A1"], "resident A after Hessian(theta2)->NLL(theta1)"
        )
        _assert_ff_close(
            ana.getFitFractions(cpl1),
            refs["ff1_full"],
            "FF after Hessian(theta2)->NLL(theta1) [G2 stale-Gram regression]",
        )

        # reCalcAmp(theta1) restores the theta1 point deterministically.
        ana.reCalcAmp(t1)
        _assert_tensor_close(ana.getPhspTensor(), refs["A1"], "resident A after reCalcAmp(theta1)")
        _assert_ff_close(
            ana.getFitFractions(cpl1),
            refs["ff1_full"],
            "FF (center+error) after reCalcAmp(theta1)",
        )
    finally:
        ana.release()


def test_two_instances_keep_theta_state_isolated(eff2_refs):
    """Two analysis instances must not share theta / resident A / Gram / fit fractions."""
    refs = eff2_refs
    p1, p2 = refs["p1"], refs["p2"]
    cpl1, cpl2 = refs["cpl1"], refs["cpl2"]
    a = _fresh_eff2()
    b = _fresh_eff2()
    try:
        a.getNLL(p1)
        b.getNLL(p2)
        _assert_nll_close(float(a.getNLL(p1)), refs["nll1"], "instance A NLL(theta1)")
        _assert_nll_close(float(b.getNLL(p2)), refs["nll2"], "instance B NLL(theta2)")
        Ha = a.getHessian(p1).cpu().double()
        Hb = b.getHessian(p2).cpu().double()
        _assert_tensor_close(Ha, refs["H1"], "instance A Hessian(theta1)", rtol=HESS_RTOL)
        _assert_tensor_close(Hb, refs["H2"], "instance B Hessian(theta2)", rtol=HESS_RTOL)
        # Last NLL/Hessian on each instance still matches the theta used by
        # getFitFractions (center + error).
        _assert_ff_close(
            a.getFitFractions(cpl1), refs["ff1_full"], "instance A FF(theta1)"
        )
        _assert_ff_close(
            b.getFitFractions(cpl2), refs["ff2_full"], "instance B FF(theta2)"
        )
        _assert_tensor_close(a.getPhspTensor(), refs["A1"], "instance A resident A")
        _assert_tensor_close(b.getPhspTensor(), refs["A2"], "instance B resident A")
        # Cross-use: switch instance A to theta2 while B stays at theta2, then back.
        a.getHessian(p2)
        _assert_ff_close(
            a.getFitFractions(cpl1), refs["ff2_full"], "instance A FF(theta2) after getHessian"
        )
        _assert_ff_close(
            b.getFitFractions(cpl2), refs["ff2_full"], "instance B FF unchanged by instance A"
        )
    finally:
        a.release()
        b.release()


# ---------------------------------------------------------------------------
# B4: getHessian synchronizes the recorded theta (strict xfail removed)
# ---------------------------------------------------------------------------
def test_get_hessian_synchronizes_recorded_theta(eff2_refs):
    """After getNLL(p1)->getHessian(p2), A/Gram/recorded theta and FF are all at theta2.

    Replaces the M1 strict xfail ``test_hessian_leaves_state_consistent_xfail_B4``:
    Phase 2B decision D2 makes getHessian update the recorded theta to ``params``'
    theta (A and Gram are rebuilt there anyway), so the public combination
    ``getNLL(p1) -> getHessian(p2) -> getFitFractions`` describes one theta point.
    """
    refs = eff2_refs
    p1, p2 = refs["p1"], refs["p2"]
    cpl1 = refs["cpl1"]
    ana = _fresh_eff2()
    try:
        ana.getNLL(p1)            # records theta1
        ana.getHessian(p2)        # Phase 2B: updates recorded theta + A + Gram to theta2

        A = ana.getPhspTensor()
        ff = ana.getFitFractions(cpl1)   # [npartials, 2] = [center, error], no hessian_in

        _assert_tensor_close(
            A, refs["A2"], "resident A after getNLL(p1)->getHessian(p2)"
        )
        _assert_ff_close(
            ff,
            refs["ff2_full"],
            "getFitFractions (center+error) after getNLL(p1)->getHessian(p2) [B4]",
        )

        # Discriminating check: the result must not be the theta1 point.
        assert not torch.allclose(
            ff[:, 0].detach().cpu().double(), refs["ff1"], rtol=1e-6, atol=1e-8
        ), "getFitFractions center after getNLL(p1)->getHessian(p2) still at theta1 (B4)"
        assert not torch.allclose(
            ff[:, 1].detach().cpu().double(),
            refs["ff1_full"][:, 1],
            rtol=1e-3,
            atol=1e-6,
        ), "getFitFractions error after getNLL(p1)->getHessian(p2) still at theta1's Gram (B4)"

        # State is internally consistent afterwards: theta2 computations agree
        # with fresh references and getFitFractions still tracks theta2.
        _assert_nll_close(
            float(ana.getNLL(p2)),
            refs["nll2"],
            "NLL(theta2) after getNLL(p1)->getHessian(p2)",
        )
        _assert_tensor_close(
            ana.getPhspTensor(), refs["A2"], "resident A after getHessian(p2)->getNLL(p2)"
        )
        _assert_ff_close(
            ana.getFitFractions(cpl1),
            refs["ff2_full"],
            "FF after getHessian(p2)->getNLL(p2)",
        )
        _assert_tensor_close(
            ana.getHessian(p2).cpu().double(),
            refs["H2"],
            "Hessian(theta2) after synchronization",
            rtol=HESS_RTOL,
        )
        _assert_ff_close(
            ana.getFitFractions(cpl1),
            refs["ff2_full"],
            "FF after getHessian(p2) (final state theta2)",
        )
    finally:
        ana.release()


# ---------------------------------------------------------------------------
# Gram freshness (D3): G1 / G2 / explicit-H / reCalcAmp paths
# ---------------------------------------------------------------------------
def test_gram_staleness_regressions(eff2_refs, tmp_path):
    """getNLL/getHessian/reCalcAmp paths must present a fresh Gram to getFitFractions."""
    refs = eff2_refs
    p1, p2 = refs["p1"], refs["p2"]
    t2 = refs["t2"]
    cpl1 = refs["cpl1"]
    H_pd = refs["H_pd"]
    ana = _fresh_eff2()
    try:
        # G1: getNLL(theta2) records theta2 + rebuilds A, but not the Gram; the
        # no-Hessian getFitFractions must rebuild the Gram at theta2 (D3).
        ana.getNLL(p2)
        _assert_tensor_close(ana.getPhspTensor(), refs["A2"], "G1: resident A(theta2)")
        _assert_ff_close(
            ana.getFitFractions(cpl1),
            refs["ff2_full"],
            "G1: FF after getNLL(theta2) without hessian_in",
        )

        # G2: getHessian(theta2) -> getNLL(theta1) leaves the Gram at theta2;
        # getFitFractions at theta1 must refresh it before the error column.
        ana.getHessian(p2)
        ana.getNLL(p1)
        _assert_tensor_close(ana.getPhspTensor(), refs["A1"], "G2: resident A(theta1)")
        _assert_ff_close(
            ana.getFitFractions(cpl1),
            refs["ff1_full"],
            "G2: FF after getHessian(theta2)->getNLL(theta1) [fresh-Gram check]",
        )

        # Explicit-Hessian fast path: when hessian_in is given, getFitFractions
        # does not need to rebuild the Gram, but center/error must still match the
        # fresh theta reference (theta + A are at theta1, Gram still reads whatever
        # state holds).
        ana.getHessian(p2)
        ana.getNLL(p1)
        _assert_ff_close(
            ana.getFitFractions(cpl1, H_pd),
            refs["ff1_full_H"],
            "explicit-H FF after getHessian(theta2)->getNLL(theta1)",
        )

        # G1 variant with explicit H: getNLL(theta2) -> FF(..., H_pd) matches fresh theta2.
        ana.getNLL(p2)
        _assert_ff_close(
            ana.getFitFractions(cpl1, H_pd),
            refs["ff2_full_H"],
            "explicit-H FF after getNLL(theta2)",
        )

        # reCalcAmp(theta2) refreshes A, Gram and recorded theta together.
        ana.reCalcAmp(t2)
        _assert_tensor_close(ana.getPhspTensor(), refs["A2"], "reCalcAmp: resident A(theta2)")
        _assert_ff_close(
            ana.getFitFractions(cpl1),
            refs["ff2_full"],
            "FF after reCalcAmp(theta2)",
        )

        # getNLL(theta2) -> getHessian(theta2): Hessian re-initializes the Gram.
        ana.getNLL(p2)
        ana.getHessian(p2)
        _assert_ff_close(
            ana.getFitFractions(cpl1),
            refs["ff2_full"],
            "FF after getNLL(theta2)->getHessian(theta2)",
        )

        # writeResult(theta2) leaves a fresh Gram at theta2 (checked via no-H FF).
        out = tmp_path / "gram_fresh.root"
        ana.writeResult(p2, str(out), 0, [], refs["H2_dev"])
        _assert_tensor_close(
            ana.getPhspTensor(), refs["A2"], "writeResult: resident A(theta2)"
        )
        _assert_ff_close(
            ana.getFitFractions(cpl1),
            refs["ff2_full"],
            "FF after writeResult(theta2) [no-H FF error column]",
        )
    finally:
        ana.release()


def test_efficiency_tracks_current_theta(eff2_refs, dev, tmp_path):
    """getEfficiency follows the recorded theta/A state across NLL/Hessian/reCalcAmp/writeResult."""
    refs = eff2_refs
    p1, p2 = refs["p1"], refs["p2"]
    t2 = refs["t2"]
    cpl1 = refs["cpl1"]

    # Fresh efficiency references (consistent theta/A/Gram) at both points.
    fresh = _fresh_eff2()
    try:
        fresh.reCalcAmp(refs["t1"])
        eff1 = fresh.getEfficiency(cpl1).detach().cpu().double().clone()
        fresh.reCalcAmp(t2)
        eff2 = fresh.getEfficiency(cpl1).detach().cpu().double().clone()
    finally:
        fresh.release()

    assert eff1.shape == eff2.shape == (2, 2)
    assert torch.isfinite(eff1).all() and torch.isfinite(eff2).all()
    # theta1 and theta2 must be distinguishable through getEfficiency (for eff2
    # this is the MC-statistics error term; the parameter-error Jacobian vanishes
    # because phsp_truth == phsp and there is one amplitude per partial wave).
    assert not torch.allclose(eff1[:, 1], eff2[:, 1], rtol=1e-3, atol=1e-8), (
        "getEfficiency error must depend on theta for this regression test"
    )

    ana = _fresh_eff2()
    try:
        # getNLL(theta2) records theta2; efficiency uses theta2 A/theta.
        ana.getNLL(p2)
        _assert_eff_close(
            ana.getEfficiency(cpl1), eff2, "efficiency after getNLL(theta2)"
        )

        # getHessian(theta2) -> getNLL(theta1): A/theta at theta1; efficiency
        # must follow theta1 (not stay on the previous theta2).
        ana.getHessian(p2)
        ana.getNLL(p1)
        _assert_eff_close(
            ana.getEfficiency(cpl1),
            eff1,
            "efficiency after getHessian(theta2)->getNLL(theta1)",
        )

        # reCalcAmp(theta2) refreshes A/Gram/theta to theta2.
        ana.reCalcAmp(t2)
        _assert_eff_close(
            ana.getEfficiency(cpl1), eff2, "efficiency after reCalcAmp(theta2)"
        )

        # writeResult(theta1) ends with theta/A/Gram at theta1.
        out = tmp_path / "eff_state_theta1.root"
        ana.writeResult(p1, str(out), 0, [], refs["H1_dev"])
        _assert_eff_close(
            ana.getEfficiency(cpl1),
            eff1,
            "efficiency after writeResult(theta1)",
        )
        _assert_ff_close(
            ana.getFitFractions(cpl1),
            refs["ff1_full"],
            "FF after writeResult(theta1) (state consistency)",
        )
    finally:
        ana.release()
