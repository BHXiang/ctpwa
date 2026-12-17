"""M2 Phase 2B (G2B) acceptance: unified state protocol (public-API behavior).

Companion files:
  * ``test_state_interleaving.py`` — B4 fix, stale-Gram regressions (G1/G2/D3),
    interleaved NLL/Hessian/reCalcAmp/writeResult/writeInterfResult, getEfficiency
    theta tracking;
  * ``test_m2_write_interf.py`` — writeResult/writeInterfResult robustness,
    streaming layout preservation, error/matrix state consistency, FitResult path;
  * ``test_m2_boundaries.py`` — static contracts (single runtime, no model
    re-expansion, FitSnapshot/FitResult boundaries, EventData read-only, etc.).

This file covers the remaining state-protocol behavior through the *public*
Python API only (no internal accessors):

  1. Input validation errors leave the state untouched and recoverable:
     ``getNLL``/``getHessian``/``reCalcAmp`` with wrong dtype / size / rank /
     device, and ``getFitFractions``/``getEfficiency`` with a bad Hessian.  The
     validated state at theta2 must stay at theta2 (resident A getter + full
     fit fractions + NLL/Hessian), and switching to theta1 afterwards recovers.
  2. Two analysis instances keep independent theta/A/Gram state across
     interleaved NLL/Hessian/getFitFractions/writeResult/getIntensity.
  3. ``getIntensity``/``generateMC`` do not touch the fit state:
     recorded theta/A/Gram stay untouched even when momenta are evaluated at a
     *different* theta; intensity is CPU float64 [N], theta-dependent and
     proportional to ``writeResult``'s ``saved_weight.totalweight``;
     ``generateMC`` still works and is seed-reproducible.

Interface notes:
  * ``getIntensity(momenta, params)``: momenta are CPU float64 [N, n_final, 4]
    in Data.order; params live on the backend device (``dev``).  Returns CPU
    float64 [N].
  * Reference coupling seed / theta points: seed=2, theta2 = 0.95 * nominal, so
    fit-fraction errors are non-zero and Gram-sensitive (see
    ``test_state_interleaving.py``).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

import ctpwa

CONFIGS_DIR = Path(__file__).resolve().parent / "configs"
DATA_DIR = Path(__file__).resolve().parent / "data"
CONFIG = "eff2"
SIMPLE_CONFIG = "simple"

SEED = 2
THETA_SCALE_1 = 1.0
THETA_SCALE_2 = 0.95

NLL_RTOL = 1e-12
HESS_RTOL = 1e-10
TENSOR_RTOL = 1e-10
TENSOR_ATOL = 1e-12
FF_CENTER_RTOL = 1e-10
FF_CENTER_ATOL = 1e-12
# Fit-fraction errors are FD/covariance derived: ~1e-10 repeatability on CPU;
# CUDA reduction order is less repeatable, so allow 1e-6 (stale-Gram signal is
# 7-28 % relative).  See test_state_interleaving.py for the reference points.
FF_ERR_RTOL = 1e-8 if ctpwa.backend() == "cpu" else 1e-6
FF_ERR_ATOL = 1e-11

# Expected generateMC stats keys (compatibility wrapper contract, see ToyMC.h).
_MC_STATS_KEYS = (
    "mode",
    "n_requested",
    "n_events",
    "n_flat",
    "n_genbod_trials",
    "n_accepted",
    "acceptance",
    "flat_acceptance",
    "max_weight",
    "truncated",
    "seed",
)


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


def _assert_state_same(got, want, label: str):
    """State-isolation check: exact bitwise equality on CPU, tight closeness on CUDA."""
    got = got.detach().cpu()
    want = want.detach().cpu()
    if got.is_complex() or want.is_complex():
        got = got.to(torch.complex128)
        want = want.to(torch.complex128)
    else:
        got = got.double()
        want = want.double()
    if ctpwa.backend() == "cpu":
        assert torch.equal(got, want), (
            f"{label}: state tensor changed (CPU expects bitwise identical); "
            f"max|Δ|={float((got - want).abs().max()):.3e}"
        )
    else:
        _assert_tensor_close(got, want, label)


def _assert_nll_state_same(got, want, label: str):
    if ctpwa.backend() == "cpu":
        assert torch.equal(got.detach().cpu(), want.detach().cpu()), (
            f"{label}: NLL tensor not bitwise identical on CPU "
            f"({float(got):.12g} vs {float(want):.12g})"
        )
    else:
        _assert_nll_close(float(got), float(want), label)


def _assert_ff_close(got, want, label: str):
    got = got.detach().cpu().double()
    want = want.detach().cpu().double()
    assert got.shape == want.shape, f"{label}: shape {tuple(got.shape)} != {tuple(want.shape)}"
    assert got.shape[1] == 2, f"{label}: expected [n, 2], got {tuple(got.shape)}"
    _assert_tensor_close(
        got[:, 0], want[:, 0], f"{label} center", rtol=FF_CENTER_RTOL, atol=FF_CENTER_ATOL
    )
    _assert_tensor_close(
        got[:, 1], want[:, 1], f"{label} error", rtol=FF_ERR_RTOL, atol=FF_ERR_ATOL
    )


def _fresh_eff2():
    return ctpwa.analysis(str(CONFIGS_DIR / f"{CONFIG}.yml"), 0)


def _fresh_simple():
    return ctpwa.analysis(str(CONFIGS_DIR / f"{SIMPLE_CONFIG}.yml"), 0)


def _read_phsp_events(n: int) -> torch.Tensor:
    """First ``n`` events of tests/data/test_phsp.dat as CPU float64 [n, 3, 4].

    test_phsp.dat stores one particle per line (3 lines per event, 4 columns
    E px py pz) in Data.order (Kp, Km, eta).
    """
    raw = np.loadtxt(DATA_DIR / "test_phsp.dat", max_rows=3 * n)
    return torch.from_numpy(raw.reshape(-1, 3, 4)).double()


def _wrong_device_tensor(t: torch.Tensor, dev: torch.device):
    """Tensor on the *other* backend device, or None if no other device exists."""
    if dev.type == "cuda":
        return t.detach().cpu()
    if torch.cuda.is_available():
        return t.detach().to("cuda:0")
    return None


def _ratio_spread(a, b) -> float:
    r = np.asarray(a, dtype=np.float64) / np.asarray(b, dtype=np.float64)
    return float(np.ptp(r) / np.mean(r))


# ---------------------------------------------------------------------------
# Reference state for the protocol tests
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def eff2_protocol_refs(dev):
    """Fresh consistent references at theta1/theta2 (A, full FF, NLL, Hessian)."""
    ana = _fresh_eff2()
    p1 = _params(ana, dev, seed=SEED, theta_scale=THETA_SCALE_1)
    p2 = _params(ana, dev, seed=SEED, theta_scale=THETA_SCALE_2)
    nv, nt = ana.getNVector(), ana.getNFreeTheta()
    assert (nv, nt) == (2, 4), f"{CONFIG} baseline expects nVec=2, nTheta=4; got {nv},{nt}"
    t1 = p1[2 * nv :].contiguous()
    t2 = p2[2 * nv :].contiguous()
    cpl1 = _coupling(ana, p1, dev)

    refs = {"p1": p1, "p2": p2, "t1": t1, "t2": t2, "cpl1": cpl1}
    ana.reCalcAmp(t1)
    refs["A1"] = ana.getPhspTensor().cpu().to(torch.complex128).clone()
    refs["ff1_full"] = ana.getFitFractions(cpl1).detach().cpu().double().clone()
    refs["nll1"] = float(ana.getNLL(p1))
    refs["H1"] = ana.getHessian(p1).detach().cpu().double().clone()
    refs["H1_dev"] = refs["H1"].to(dev)

    ana.reCalcAmp(t2)
    refs["A2"] = ana.getPhspTensor().cpu().to(torch.complex128).clone()
    refs["ff2_full"] = ana.getFitFractions(cpl1).detach().cpu().double().clone()
    refs["nll2"] = float(ana.getNLL(p2))
    refs["H2"] = ana.getHessian(p2).detach().cpu().double().clone()
    refs["H2_dev"] = refs["H2"].to(dev)
    ana.release()

    assert not torch.allclose(refs["A1"], refs["A2"], rtol=1e-9, atol=1e-12)
    assert not torch.allclose(refs["ff1_full"][:, 0], refs["ff2_full"][:, 0], rtol=1e-6, atol=1e-8)
    err1, err2 = refs["ff1_full"][:, 1], refs["ff2_full"][:, 1]
    assert torch.all(err1 > 1e-6) and torch.all(err2 > 1e-6), (
        "eff2 seed/theta choice must yield non-zero, PD coupling-Hessian errors "
        f"(err1={err1.tolist()}, err2={err2.tolist()})"
    )
    assert not torch.allclose(err1, err2, rtol=1e-3, atol=1e-6)
    return refs


# ---------------------------------------------------------------------------
# 1) Validation errors leave state intact + recovery
# ---------------------------------------------------------------------------
def test_state_entry_validation_errors_leave_state_intact(eff2_protocol_refs, dev):
    """Bad params/Hessian inputs must fail before mutating theta/A/Gram; recovery works."""
    refs = eff2_protocol_refs
    p1, p2 = refs["p1"], refs["p2"]
    t1, t2 = refs["t1"], refs["t2"]
    cpl1 = refs["cpl1"]
    N = int(refs["H2"].shape[0])   # 2*nVector + nTheta = 8 for eff2
    assert N == p2.numel()

    ana = _fresh_eff2()
    try:
        # Known, fully synchronized baseline at theta2.
        ana.getNLL(p2)
        ana.getHessian(p2)
        _assert_state_same(ana.getPhspTensor(), refs["A2"], "baseline resident A(theta2)")
        _assert_ff_close(ana.getFitFractions(cpl1), refs["ff2_full"], "baseline FF(theta2)")

        bad_dtype = p2.to(torch.float32)
        bad_size = p2[:-1]
        bad_dim = p2.reshape(1, -1)
        bad_t_dtype = t2.to(torch.float32)
        bad_t_size = t2[:-1]
        bad_t_dim = t2.reshape(1, -1)
        wrong_dev = _wrong_device_tensor(p2, dev)
        wrong_t_dev = _wrong_device_tensor(t2, dev)

        cases = [
            ("getNLL(dtype)", lambda: ana.getNLL(bad_dtype)),
            ("getNLL(size)", lambda: ana.getNLL(bad_size)),
            ("getNLL(rank)", lambda: ana.getNLL(bad_dim)),
            ("getHessian(dtype)", lambda: ana.getHessian(bad_dtype)),
            ("getHessian(size)", lambda: ana.getHessian(bad_size)),
            ("getHessian(rank)", lambda: ana.getHessian(bad_dim)),
            ("reCalcAmp(dtype)", lambda: ana.reCalcAmp(bad_t_dtype)),
            ("reCalcAmp(size)", lambda: ana.reCalcAmp(bad_t_size)),
            ("reCalcAmp(rank)", lambda: ana.reCalcAmp(bad_t_dim)),
            (
                "getFitFractions(bad hessian dtype)",
                lambda: ana.getFitFractions(
                    cpl1, torch.eye(N, dtype=torch.float32, device=dev)
                ),
            ),
            (
                "getEfficiency(bad hessian dtype)",
                lambda: ana.getEfficiency(
                    cpl1, torch.eye(N, dtype=torch.float32, device=dev)
                ),
            ),
        ]
        if wrong_dev is not None:
            cases.append(("getNLL(wrong device)", lambda: ana.getNLL(wrong_dev)))
            cases.append(("getHessian(wrong device)", lambda: ana.getHessian(wrong_dev)))
        if wrong_t_dev is not None:
            cases.append(("reCalcAmp(wrong device)", lambda: ana.reCalcAmp(wrong_t_dev)))

        for label, fn in cases:
            with pytest.raises((RuntimeError, ValueError, TypeError)):
                fn()
            # Validation happens before any state mutation: resident A is still
            # the theta2 cache (getPhspTensor reads state A without recomputing).
            _assert_state_same(
                ana.getPhspTensor(), refs["A2"], f"resident A unchanged after {label}"
            )

        # Gram/theta must be unchanged as well: no-H FF still gives the theta2
        # error column (which is Gram-sensitive), and theta2 NLL/Hessian match.
        _assert_ff_close(
            ana.getFitFractions(cpl1),
            refs["ff2_full"],
            "FF(theta2) after validation errors",
        )
        _assert_nll_close(
            float(ana.getNLL(p2)), refs["nll2"], "NLL(theta2) after validation errors"
        )
        _assert_tensor_close(
            ana.getHessian(p2).cpu().double(),
            refs["H2"],
            "Hessian(theta2) after validation errors",
            rtol=HESS_RTOL,
        )
        _assert_ff_close(
            ana.getFitFractions(cpl1),
            refs["ff2_full"],
            "FF(theta2) final after validation errors",
        )

        # Recovery across theta: getNLL(theta1) -> FF(theta1), then reCalcAmp(theta2).
        _assert_nll_close(
            float(ana.getNLL(p1)), refs["nll1"], "NLL(theta1) recovery after errors"
        )
        _assert_tensor_close(
            ana.getPhspTensor(), refs["A1"], "resident A(theta1) recovery after errors"
        )
        _assert_ff_close(
            ana.getFitFractions(cpl1),
            refs["ff1_full"],
            "FF(theta1) recovery after errors",
        )
        ana.reCalcAmp(t2)
        _assert_tensor_close(
            ana.getPhspTensor(), refs["A2"], "resident A(theta2) after reCalcAmp recovery"
        )
        _assert_ff_close(
            ana.getFitFractions(cpl1),
            refs["ff2_full"],
            "FF(theta2) after reCalcAmp recovery",
        )
    finally:
        ana.release()


# ---------------------------------------------------------------------------
# 2) Two instances keep independent state
# ---------------------------------------------------------------------------
def test_two_instances_state_isolated(eff2_protocol_refs, dev, tmp_path):
    """Two analysis instances must not share theta/A/Gram through any API call."""
    refs = eff2_protocol_refs
    p1, p2 = refs["p1"], refs["p2"]
    cpl1 = refs["cpl1"]
    H2_dev = refs["H2_dev"]

    a = _fresh_eff2()
    b = _fresh_eff2()
    try:
        a.getNLL(p1)
        b.getNLL(p2)
        _assert_nll_close(float(a.getNLL(p1)), refs["nll1"], "instance A NLL(theta1)")
        _assert_nll_close(float(b.getNLL(p2)), refs["nll2"], "instance B NLL(theta2)")
        a.getHessian(p1)
        b.getHessian(p2)
        _assert_ff_close(a.getFitFractions(cpl1), refs["ff1_full"], "instance A FF(theta1)")
        _assert_ff_close(b.getFitFractions(cpl1), refs["ff2_full"], "instance B FF(theta2)")
        _assert_tensor_close(a.getPhspTensor(), refs["A1"], "instance A resident A(theta1)")
        _assert_tensor_close(b.getPhspTensor(), refs["A2"], "instance B resident A(theta2)")

        # Swap theta points on both instances.
        a.getNLL(p2)
        b.getNLL(p1)
        _assert_nll_close(float(a.getNLL(p2)), refs["nll2"], "instance A NLL(theta2) after swap")
        _assert_nll_close(float(b.getNLL(p1)), refs["nll1"], "instance B NLL(theta1) after swap")
        _assert_ff_close(a.getFitFractions(cpl1), refs["ff2_full"], "instance A FF(theta2) after swap")
        _assert_ff_close(b.getFitFractions(cpl1), refs["ff1_full"], "instance B FF(theta1) after swap")
        _assert_tensor_close(a.getPhspTensor(), refs["A2"], "instance A resident A(theta2)")
        _assert_tensor_close(b.getPhspTensor(), refs["A1"], "instance B resident A(theta1)")

        # writeResult on A must not perturb B.
        a.writeResult(p2, str(tmp_path / "instance_a.root"), 0, [], H2_dev)
        _assert_ff_close(a.getFitFractions(cpl1), refs["ff2_full"], "instance A FF after writeResult")
        _assert_tensor_close(a.getPhspTensor(), refs["A2"], "instance A resident A after writeResult")
        _assert_ff_close(
            b.getFitFractions(cpl1), refs["ff1_full"], "instance B FF unaffected by A writeResult"
        )
        _assert_tensor_close(
            b.getPhspTensor(), refs["A1"], "instance B resident A unaffected by A writeResult"
        )

        # getIntensity on A with B's theta/couplings must not perturb either instance.
        mom = _read_phsp_events(256)
        I = a.getIntensity(mom, p1)
        assert I.shape == (mom.shape[0],) and I.dtype == torch.float64 and I.device.type == "cpu"
        assert torch.isfinite(I).all()
        _assert_ff_close(
            a.getFitFractions(cpl1), refs["ff2_full"], "instance A FF after getIntensity"
        )
        _assert_tensor_close(a.getPhspTensor(), refs["A2"], "instance A resident A after getIntensity")
        _assert_ff_close(
            b.getFitFractions(cpl1), refs["ff1_full"], "instance B FF after A getIntensity"
        )
        _assert_tensor_close(
            b.getPhspTensor(), refs["A1"], "instance B resident A after A getIntensity"
        )
    finally:
        a.release()
        b.release()


# ---------------------------------------------------------------------------
# 3) getIntensity / generateMC state isolation and contracts
# ---------------------------------------------------------------------------
def test_get_intensity_does_not_touch_recorded_theta_or_state(eff2_protocol_refs):
    """getIntensity at a different theta must not move recorded theta/A/Gram."""
    refs = eff2_protocol_refs
    p1, p2 = refs["p1"], refs["p2"]
    cpl1 = refs["cpl1"]
    mom = _read_phsp_events(512)

    ana = _fresh_eff2()
    try:
        # Synchronized state at theta2.
        ana.getNLL(p2)
        ana.getHessian(p2)
        nll_before = ana.getNLL(p2).detach().clone()
        _assert_state_same(ana.getPhspTensor(), refs["A2"], "baseline resident A(theta2)")
        _assert_ff_close(ana.getFitFractions(cpl1), refs["ff2_full"], "baseline FF(theta2)")

        # Evaluate intensity at the *other* theta point (p1).
        I_other = ana.getIntensity(mom, p1)
        assert isinstance(I_other, torch.Tensor)
        assert I_other.dtype == torch.float64 and I_other.device.type == "cpu"
        assert I_other.shape == (mom.shape[0],)
        assert torch.isfinite(I_other).all()
        assert float(I_other.min()) >= 0.0 and float(I_other.max()) > 0.0

        # State isolation: A stays at theta2, recorded theta stays theta2 (the
        # no-H fit fractions read recorded theta + Gram, so a mixed state would
        # show up in the center/error column).
        _assert_state_same(
            ana.getPhspTensor(), refs["A2"], "resident A after getIntensity(theta1)"
        )
        _assert_ff_close(
            ana.getFitFractions(cpl1),
            refs["ff2_full"],
            "FF after getIntensity(theta1) [state isolation]",
        )
        _assert_nll_state_same(
            ana.getNLL(p2), nll_before, "NLL(theta2) after getIntensity(theta1)"
        )

        # Same theta through getIntensity gives a theta-dependent result, and
        # still leaves the state untouched.
        I_same = ana.getIntensity(mom, p2)
        assert I_same.shape == I_other.shape and I_same.dtype == torch.float64
        assert torch.isfinite(I_same).all()
        assert not torch.allclose(I_other, I_same, rtol=1e-6, atol=1e-12), (
            "getIntensity must depend on the theta component of params"
        )
        _assert_state_same(
            ana.getPhspTensor(), refs["A2"], "resident A after getIntensity(theta2)"
        )
        _assert_ff_close(
            ana.getFitFractions(cpl1),
            refs["ff2_full"],
            "FF after getIntensity(theta2)",
        )
    finally:
        ana.release()


def test_get_intensity_contract_and_write_result_ratio(dev, tmp_path):
    """getIntensity returns CPU float64 [N], depends on theta, ratio == writeResult totalweight."""
    uproot = pytest.importorskip("uproot")
    ana = _fresh_simple()
    try:
        p1 = _params(ana, dev, seed=5, theta_scale=1.0)
        p2 = _params(ana, dev, seed=5, theta_scale=1.1)
        assert p2[2 * ana.getNVector() :].numel() > 0
        mom = _read_phsp_events(2000)

        I1 = ana.getIntensity(mom, p1)
        assert isinstance(I1, torch.Tensor)
        assert I1.dtype == torch.float64 and I1.device.type == "cpu"
        assert I1.shape == (mom.shape[0],)
        assert torch.isfinite(I1).all()
        assert float(I1.min()) >= 0.0 and float(I1.max()) > 0.0

        I2 = ana.getIntensity(mom, p2)
        assert I2.shape == I1.shape and I2.dtype == torch.float64 and I2.device.type == "cpu"
        assert torch.isfinite(I2).all()
        assert not torch.allclose(I1, I2, rtol=1e-6, atol=1e-12), (
            "getIntensity must depend on the theta component of params"
        )

        # writeResult's per-event totalweight must be proportional to getIntensity
        # for the same params (same normalization for every event).
        out = tmp_path / "simple_saved.root"
        ana.writeResult(p2, str(out), 1)
        with uproot.open(str(out)) as f:
            tw = np.asarray(f["saved_weight"]["totalweight"].array(), dtype=np.float64)
        assert tw.shape == (10000,), f"unexpected saved_weight entries: {tw.shape}"
        assert np.isfinite(tw).all()

        ratio2 = I2.numpy() / tw[: I2.numel()]
        assert _ratio_spread(I2.numpy(), tw[: I2.numel()]) < 1e-8, (
            "getIntensity(theta2) is not proportional to writeResult totalweight(theta2)"
        )
        # The theta1 intensity is *not* proportional to the theta2 totalweight:
        # the theta component really entered writeResult's amplitude evaluation.
        assert _ratio_spread(I1.numpy(), tw[: I1.numel()]) > 1e-3, (
            "writeResult totalweight did not follow the theta component of params"
        )
        assert np.isfinite(ratio2).all()

        # State after writeResult is consistent at theta2 and recoverable after
        # switching to theta1 and back.
        nll2 = float(ana.getNLL(p2))
        assert np.isfinite(nll2)
        nll1 = float(ana.getNLL(p1))
        assert np.isfinite(nll1)
        _assert_nll_close(float(ana.getNLL(p2)), nll2, "NLL(theta2) reproducible after writeResult")
    finally:
        ana.release()


def test_generate_mc_still_works_and_preserves_state(dev):
    """generateMC (compat wrapper over getIntensity) works and does not disturb fit state."""
    ana = _fresh_simple()
    try:
        p = _params(ana, dev, seed=9, theta_scale=1.0)
        nll0 = ana.getNLL(p).detach().clone()
        A0 = ana.getPhspTensor().detach().cpu().clone()

        res = ana.generateMC(60, p, seed=123, mode="weighted", batch=2000)
        assert isinstance(res, dict)
        ev, w, st = res["events"], res["weights"], res["stats"]
        assert ev.shape == (60, 3, 4) and ev.dtype == torch.float64 and ev.device.type == "cpu"
        assert w.shape == (60,) and torch.isfinite(w).all() and (w >= 0).all()
        for key in _MC_STATS_KEYS:
            assert key in st, f"generateMC stats missing key {key}"

        res_u = ana.generateMC(40, p, seed=123, mode="unweighted", batch=2000)
        assert res_u["events"].shape == (40, 3, 4)
        assert res_u["events"].dtype == torch.float64
        assert res_u["events"].device.type == "cpu"
        assert res_u["stats"]["truncated"] is False

        # State preserved: resident A unchanged, NLL bit-for-bit stable (1e-12 rel).
        _assert_state_same(
            ana.getPhspTensor(), A0, "resident A after generateMC [state isolation]"
        )
        nll1 = ana.getNLL(p).detach().clone()
        _assert_nll_state_same(nll1, nll0, "NLL after generateMC [state isolation]")

        # Same seed is reproducible (compat wrapper semantics unchanged).
        res_u2 = ana.generateMC(40, p, seed=123, mode="unweighted", batch=2000)
        assert torch.equal(res_u["events"], res_u2["events"]), (
            "generateMC is not reproducible for the same seed/mode/batch"
        )
    finally:
        ana.release()
