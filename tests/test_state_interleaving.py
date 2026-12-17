"""M1 Phase 0 (P0.4): interleaved analysis state (theta / resident A / Gram) baseline.

The analysis object has one current theta used by ``getFitFractions`` /
``getEfficiency`` (``fit_state_.theta``), resident amplitudes rebuilt by
``getNLL`` / ``getHessian`` / ``reCalcAmp`` / ``writeResult``, and a resident
phsp Gram refreshed by ``getHessian`` / ``reCalcAmp`` / ``writeResult``
(but not by ``getNLL``).  The 2026-12-17 architectural review lists this
scattered synchronization as **B4** and Phase 2B will replace it with a unified
state protocol (ensureAmplitudes/ensureGram + FitSnapshot).

Measured baseline on the current M1 integration build (eff2: 2 partial waves,
4 theta; phsp_truth = phsp so fit fractions are available on CPU):

* ``getNLL(params)``     -> updates recorded theta + resident A; not Gram;
* ``getHessian(params)`` -> updates resident A + Gram; does **not** update the
  recorded theta consumed by ``getFitFractions``;
* ``reCalcAmp(theta)``   -> updates recorded theta + resident A + Gram;
* ``writeResult(params)`` / ``writeInterfResult(params)`` -> update recorded
  theta + resident A (writeResult also Gram);
* therefore ``getNLL(p1) -> getHessian(p2) -> getFitFractions(cpl)`` returns
  fractions at theta1 while the resident amplitudes/Gram are at theta2: a
  mixed-parameter-point API combination, reproduced by the strict xfail below.

Tests:
  * ``test_interleaved_nll_hessian_outputs_are_reproducible`` — guard: NLL /
    Hessian / fractions at two theta points are stable under interleaving with
    reCalcAmp / writeResult / writeInterfResult.
  * ``test_recalc_amp_and_nll_theta_sync`` — guard: operations that *do* own the
    theta state keep resident A and fit fractions aligned.
  * ``test_hessian_leaves_state_consistent_xfail_B4`` — strict xfail capturing
    the mixed theta/A state above (bound to B4 / P2B.5).  Remove the xfail when
    Phase 2B unifies the state protocol.
  * ``test_two_instances_keep_theta_state_isolated`` — two analysis instances
    do not share theta/A state.

The Gram staleness after ``getHessian(p2) -> getNLL(p1)`` (A at theta1, Gram at
theta2) is a static B4 risk that cannot be observed through the current public
Python API (no Gram getter; writeResult/getHessian rebuild it); it is recorded
in doc/architecture-m1-baseline.md and should get an internal/FitSnapshot test
in Phase 2B.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

import ctpwa

CONFIGS_DIR = Path(__file__).resolve().parent / "configs"
CONFIG = "eff2"

# Tolerances for comparing repeated evaluations of the same theta point.
NLL_RTOL = 1e-12
HESS_RTOL = 1e-10
TENSOR_RTOL = 1e-10
TENSOR_ATOL = 1e-12


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _complex_dtype():
    return torch.complex128 if ctpwa.build_info()["complex_bytes"] == 16 else torch.complex64


def _params(ana, device, seed: int = 7, theta_scale: float = 1.0):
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


# ---------------------------------------------------------------------------
# Reference state at two theta points (computed once per module)
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def eff2_refs(dev):
    """Reference A / fit fractions / NLL / Hessian at theta1 and theta2.

    theta1 = nominal config values; theta2 = 1.2 * nominal.  References are
    produced by reCalcAmp (which updates recorded theta + A + Gram) so they
    describe a consistent parameter point.
    """
    ana = ctpwa.analysis(str(CONFIGS_DIR / f"{CONFIG}.yml"), 0)
    p1 = _params(ana, dev, seed=7, theta_scale=1.0)
    p2 = _params(ana, dev, seed=7, theta_scale=1.2)
    nv, nt = ana.getNVector(), ana.getNFreeTheta()
    assert nt == 4 and nv == 2, f"{CONFIG} baseline expects nVec=2, nTheta=4; got {nv},{nt}"
    t1 = p1[2 * nv :].contiguous()
    t2 = p2[2 * nv :].contiguous()
    cpl1 = _coupling(ana, p1, dev)
    cpl2 = _coupling(ana, p2, dev)

    refs = {"p1": p1, "p2": p2, "cpl1": cpl1, "cpl2": cpl2, "t1": t1, "t2": t2}

    ana.reCalcAmp(t1)
    refs["A1"] = ana.getPhspTensor().cpu().to(torch.complex128).clone()
    refs["ff1"] = ana.getFitFractions(cpl1)[:, 0].clone()
    refs["nll1"] = float(ana.getNLL(p1))
    refs["H1"] = ana.getHessian(p1).cpu().double().clone()

    ana.reCalcAmp(t2)
    refs["A2"] = ana.getPhspTensor().cpu().to(torch.complex128).clone()
    refs["ff2"] = ana.getFitFractions(cpl1)[:, 0].clone()
    refs["nll2"] = float(ana.getNLL(p2))
    refs["H2"] = ana.getHessian(p2).cpu().double().clone()

    ana.release()
    # Sanity: the two theta points really are distinguishable.
    assert not torch.allclose(refs["A1"], refs["A2"], rtol=1e-9, atol=1e-12)
    assert not torch.allclose(refs["ff1"], refs["ff2"], rtol=1e-6, atol=1e-8)
    assert abs(refs["nll1"] - refs["nll2"]) > 1e-6
    return refs


def _fresh_eff2():
    return ctpwa.analysis(str(CONFIGS_DIR / f"{CONFIG}.yml"), 0)


# ---------------------------------------------------------------------------
# Guards: operations that own theta keep state consistent / reproducible
# ---------------------------------------------------------------------------
def test_interleaved_nll_hessian_outputs_are_reproducible(eff2_refs, tmp_path):
    """Interleave NLL/Hessian/reCalcAmp/writeResult/writeInterfResult at two theta points."""
    refs = eff2_refs
    p1, p2 = refs["p1"], refs["p2"]
    cpl1, cpl2 = refs["cpl1"], refs["cpl2"]
    t2 = refs["t2"]
    ana = _fresh_eff2()
    try:
        # Base point theta1.
        nll1 = float(ana.getNLL(p1))
        H1 = ana.getHessian(p1).cpu().double()
        _assert_nll_close(nll1, refs["nll1"], "NLL(theta1)")
        _assert_tensor_close(H1, refs["H1"], "Hessian(theta1)", rtol=HESS_RTOL)

        # Switch to theta2 and back; getNLL records the theta used by getFitFractions.
        nll2 = float(ana.getNLL(p2))
        _assert_nll_close(nll2, refs["nll2"], "NLL(theta2)")
        _assert_tensor_close(
            ana.getFitFractions(cpl1)[:, 0], refs["ff2"], "FF after getNLL(theta2)"
        )

        # Interleave output routines at the *other* theta point.
        out_a = tmp_path / "inter_a.root"
        out_b = tmp_path / "inter_b.root"
        ana.writeResult(p2, str(out_a), 0, [], refs["H2"])
        _assert_tensor_close(
            ana.getFitFractions(cpl1)[:, 0], refs["ff2"], "FF after writeResult(theta2)"
        )
        nll1b = float(ana.getNLL(p1))
        _assert_nll_close(nll1b, refs["nll1"], "NLL(theta1) after writeResult(theta2)")
        _assert_tensor_close(
            ana.getFitFractions(cpl1)[:, 0], refs["ff1"], "FF after getNLL(theta1)"
        )

        ana.writeInterfResult(p2, str(out_b), [[0, 1]])
        _assert_tensor_close(
            ana.getFitFractions(cpl1)[:, 0], refs["ff2"], "FF after writeInterfResult(theta2)"
        )
        nll1c = float(ana.getNLL(p1))
        _assert_nll_close(nll1c, refs["nll1"], "NLL(theta1) after writeInterfResult(theta2)")
        H1c = ana.getHessian(p1).cpu().double()
        _assert_tensor_close(H1c, refs["H1"], "Hessian(theta1) after interleaving", rtol=HESS_RTOL)

        # reCalcAmp(theta2), then NLL/Hessian back at theta1.
        ana.reCalcAmp(t2)
        nll2b = float(ana.getNLL(p2))
        _assert_nll_close(nll2b, refs["nll2"], "NLL(theta2) after reCalcAmp")
        H2b = ana.getHessian(p2).cpu().double()
        _assert_tensor_close(H2b, refs["H2"], "Hessian(theta2)", rtol=HESS_RTOL)

        nll1d = float(ana.getNLL(p1))
        H1d = ana.getHessian(p1).cpu().double()
        _assert_nll_close(nll1d, refs["nll1"], "NLL(theta1) final")
        _assert_tensor_close(H1d, refs["H1"], "Hessian(theta1) final", rtol=HESS_RTOL)
    finally:
        ana.release()


def test_recalc_amp_and_nll_theta_sync(eff2_refs):
    """Operations that update theta (reCalcAmp / getNLL) keep A and fractions aligned."""
    refs = eff2_refs
    p1, p2 = refs["p1"], refs["p2"]
    t1, t2 = refs["t1"], refs["t2"]
    cpl1 = refs["cpl1"]
    ana = _fresh_eff2()
    try:
        # reCalcAmp(theta2): recorded theta + resident A + Gram all at theta2.
        ana.reCalcAmp(t2)
        _assert_tensor_close(ana.getPhspTensor(), refs["A2"], "resident A after reCalcAmp(theta2)")
        _assert_tensor_close(
            ana.getFitFractions(cpl1)[:, 0], refs["ff2"], "FF after reCalcAmp(theta2)"
        )

        # getNLL(theta1): recorded theta + resident A switch to theta1 (Gram is
        # refreshed later by getHessian/writeResult/reCalcAmp; see doc static risk).
        _assert_nll_close(float(ana.getNLL(p1)), refs["nll1"], "NLL(theta1)")
        _assert_tensor_close(ana.getPhspTensor(), refs["A1"], "resident A after getNLL(theta1)")
        _assert_tensor_close(
            ana.getFitFractions(cpl1)[:, 0], refs["ff1"], "FF after getNLL(theta1)"
        )

        # getHessian(theta2) followed by getNLL(theta1): A and fractions align at theta1.
        ana.getHessian(p2)
        _assert_nll_close(float(ana.getNLL(p1)), refs["nll1"], "NLL(theta1) after getHessian(theta2)")
        _assert_tensor_close(ana.getPhspTensor(), refs["A1"], "resident A after Hessian(theta2)->NLL(theta1)")
        _assert_tensor_close(
            ana.getFitFractions(cpl1)[:, 0], refs["ff1"], "FF after Hessian(theta2)->NLL(theta1)"
        )

        # reCalcAmp(theta1) restores the theta1 point deterministically.
        ana.reCalcAmp(t1)
        _assert_tensor_close(ana.getPhspTensor(), refs["A1"], "resident A after reCalcAmp(theta1)")
        _assert_tensor_close(
            ana.getFitFractions(cpl1)[:, 0], refs["ff1"], "FF after reCalcAmp(theta1)"
        )
    finally:
        ana.release()


def test_two_instances_keep_theta_state_isolated(eff2_refs):
    """Two analysis instances must not share theta / resident A / fit fractions."""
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
        # Last getNLL on each instance still matches the theta used by getFitFractions.
        _assert_tensor_close(
            a.getFitFractions(cpl1)[:, 0], refs["ff1"], "instance A FF(theta1)"
        )
        _assert_tensor_close(
            b.getFitFractions(cpl2)[:, 0], refs["ff2"], "instance B FF(theta2)"
        )
        _assert_tensor_close(a.getPhspTensor(), refs["A1"], "instance A resident A")
        _assert_tensor_close(b.getPhspTensor(), refs["A2"], "instance B resident A")
    finally:
        a.release()
        b.release()


# ---------------------------------------------------------------------------
# B4: confirmed mixed-state API combination -> strict xfail
# ---------------------------------------------------------------------------
@pytest.mark.xfail(
    strict=True,
    reason=(
        "B4 / P2B.5: getHessian(params) updates resident amplitudes + phsp Gram to "
        "params' theta but leaves the recorded theta consumed by getFitFractions at "
        "the previous theta point; getNLL(p1)->getHessian(p2)->getFitFractions(cpl) "
        "therefore mixes theta1 (fractions) with theta2 (resident A/Gram). Remove "
        "this xfail when Phase 2B unifies the theta/A/Gram state protocol."
    ),
)
def test_hessian_leaves_state_consistent_xfail_B4(eff2_refs):
    """After getHessian(p2), resident A and getFitFractions must describe one theta point."""
    refs = eff2_refs
    p1, p2 = refs["p1"], refs["p2"]
    cpl1 = refs["cpl1"]
    ana = _fresh_eff2()
    try:
        ana.getNLL(p1)            # records theta1
        ana.getHessian(p2)        # rebuilds resident A + Gram at theta2, theta record unchanged
        A = ana.getPhspTensor()
        ff = ana.getFitFractions(cpl1)[:, 0]

        A_cmp = A.detach().cpu().to(torch.complex128)
        A_at_t1 = torch.allclose(
            A_cmp, refs["A1"], rtol=TENSOR_RTOL, atol=TENSOR_ATOL
        )
        A_at_t2 = torch.allclose(
            A_cmp, refs["A2"], rtol=TENSOR_RTOL, atol=TENSOR_ATOL
        )
        ff_at_t1 = torch.allclose(ff, refs["ff1"], rtol=TENSOR_RTOL, atol=TENSOR_ATOL)
        ff_at_t2 = torch.allclose(ff, refs["ff2"], rtol=TENSOR_RTOL, atol=TENSOR_ATOL)
        assert (A_at_t1 and ff_at_t1) or (A_at_t2 and ff_at_t2), (
            "mixed parameter point after getNLL(p1)->getHessian(p2): "
            f"resident A at theta1={A_at_t1}, theta2={A_at_t2}; "
            f"getFitFractions at theta1={ff_at_t1}, theta2={ff_at_t2}"
        )
    finally:
        ana.release()
