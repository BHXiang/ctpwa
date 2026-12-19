"""M2 Phase 2B (G2B) acceptance: writeResult / writeInterfResult / FitResult path.

Covers (ARCHITECTURE_REFACTOR_PLAN.md §5 Phase 2B / G2B; design §2, §3.5, §4.4,
§4.5):

  1. ``writeInterfResult`` is still available and produces the same
     ``saved_weight`` tree caliber as ``writeResult(..., is_saved_weight=1)``
     (identical totalweight; per-partial weights match; ``interf_0_1`` present;
     momentum branches present).  It also synchronizes theta/A/Gram to
     ``params``' theta (G3 stale-Gram regression).
  2. ``writeResult``'s streaming branches do not mutate the EventData resident
     layout:
       * resident-phsp chunked path forced with ``CTPWA_WR_BATCH`` (Phase 2C:
         read at analysis / ``FitExecutionPlan`` construction time; set it
         before creating the analysis):
         consecutive getPhspTensor/getDataTensor/getBkgTensor/getFitFractions/
         getNLL calls do not drift;
       * ``Constraints.free_phsp_amplitudes`` streaming path (phsp_freed):
         state stays consistent, ``getPhspTensor`` keeps raising, and NLL is
         unchanged after writing.
  3. writeResult error handling: validation failures (bad Hessian dtype/shape)
     happen before any state/file change; a writer-stage failure (missing output
     directory) leaves the state consistent at the requested theta (never
     "half new / half old"), and a subsequent call with a valid path recovers.
  4. ``writeResult`` without ``hessian_in`` computes the Hessian internally and
     synchronizes theta/A/Gram to ``params`` theta; error matrices
     (``interference_rec_err``/``interference_gen_err``) from an explicit
     positive-definite Hessian are written and match an independent fresh
     reference; the theta scan inside ``computeMatrixErrors`` does not perturb
     the recorded theta/A/Gram.
  5. ``include/output`` / FitResult / Writer host-only static contracts and
     ``writeInterfResult`` deprecation markers live in ``test_m2_boundaries.py``.
  6. Compute-stage exception safety (narrow test fault injection):
     ``CTPWA_TEST_FAIL_WRITE_INTERF=<stage>`` and
     ``CTPWA_TEST_FAIL_WRITE_RESULT=<stage>`` inject a ``std::runtime_error``
     inside the write computation (after device buffers are allocated / during
     streaming batch evaluation / before the writer opens).  The exception must
     not leak device buffers (alloc ledger ``live_count`` returns to 0), must
     leave theta/A/Gram consistent at the requested theta, must not leave a
     partial ROOT file, and a retry after clearing the env must succeed with the
     same ``saved_weight``/matrix caliber as the normal path.  A static scope
     check also pins that the ``FitSnapshot`` inner block closes *before* the
     ``RootResultWriter`` is constructed in both write paths.

Runtime notes:
  * ``eff2`` reference points: coupling seed 2, theta1 = nominal, theta2 = 0.95 *
    nominal (both points have non-zero, Gram-sensitive fit-fraction errors).
  * ``CTPWA_WR_BATCH`` is read at analysis / ``FitExecutionPlan`` construction
    time (Phase 2C; no longer at ``writeResult`` call time); set it via
    ``monkeypatch`` before creating the analysis to force multiple output
    chunks on the resident path.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pytest
import torch

import ctpwa

CONFIGS_DIR = Path(__file__).resolve().parent / "configs"
CONFIG = "eff2"
FREE_PHSP_CONFIG = "free_phsp"

SEED = 2
THETA_SCALE_1 = 1.0
THETA_SCALE_2 = 0.95

NLL_RTOL = 1e-12
TENSOR_RTOL = 1e-10
TENSOR_ATOL = 1e-12
FF_CENTER_RTOL = 1e-10
FF_CENTER_ATOL = 1e-12
# FD/covariance-derived error column: ~1e-10 repeatability on CPU; CUDA
# reduction order is less repeatable, so allow 1e-6 (stale-Gram signal is
# 7-28 % relative, see test_state_interleaving.py).
FF_ERR_RTOL = 1e-8 if ctpwa.backend() == "cpu" else 1e-6
FF_ERR_ATOL = 1e-11
PD_HESSIAN_SCALE = 100.0

# Response matrices (interference_rec/gen) are direct weighted integrals;
# error matrices come from a finite-difference theta scan and vary at ~1e-7
# relative between runs (see tests/test_matrix_errors.py).
MATRIX_RTOL = 1e-8
MATRIX_ATOL = 1e-10
ERR_MATRIX_RTOL = 1e-6
ERR_MATRIX_ATOL = 1e-12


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


def _fresh_eff2():
    return ctpwa.analysis(str(CONFIGS_DIR / f"{CONFIG}.yml"), 0)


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


def _root_keys(path) -> set[str]:
    uproot = pytest.importorskip("uproot")
    with uproot.open(str(path)) as f:
        return {k.split(";")[0] for k in f.keys()}


def _read_root_matrices(path) -> dict:
    """Read interference matrices / error matrices / integrals from a ROOT result."""
    uproot = pytest.importorskip("uproot")
    out: dict = {}
    with uproot.open(str(path)) as f:
        keys = {k.split(";")[0] for k in f.keys()}
        out["_keys"] = keys
        for tag, name in (
            ("rec", "interference_rec"),
            ("gen", "interference_gen"),
            ("rec_err", "interference_rec_err"),
            ("gen_err", "interference_gen_err"),
        ):
            if name in keys:
                o = f[name]
                nr, nc = int(o.member("fNrows")), int(o.member("fNcols"))
                out[tag] = np.asarray(o.member("fElements"), dtype=float).reshape(nr, nc)
        if "integrals" in keys:
            meta = f["integrals"].arrays(library="np")
            out["integrals"] = {
                k: float(meta[k][0])
                for k in ("N_rec", "W_rec", "N_gen", "W_gen", "npartials")
                if k in meta
            }
    return out


# ---------------------------------------------------------------------------
# Reference state at theta1 / theta2
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def eff2_write_refs(dev):
    """Fresh consistent references for the writeResult/writeInterfResult tests."""
    ana = _fresh_eff2()
    p1 = _params(ana, dev, seed=SEED, theta_scale=THETA_SCALE_1)
    p2 = _params(ana, dev, seed=SEED, theta_scale=THETA_SCALE_2)
    nv, nt = ana.getNVector(), ana.getNFreeTheta()
    assert (nv, nt) == (2, 4), f"{CONFIG} baseline expects nVec=2, nTheta=4; got {nv},{nt}"
    t1 = p1[2 * nv :].contiguous()
    t2 = p2[2 * nv :].contiguous()
    cpl1 = _coupling(ana, p1, dev)
    H_pd = torch.eye(2 * nv + nt, dtype=torch.float64, device=dev) * PD_HESSIAN_SCALE

    refs = {"p1": p1, "p2": p2, "t1": t1, "t2": t2, "cpl1": cpl1, "H_pd": H_pd}
    ana.reCalcAmp(t1)
    refs["A1"] = ana.getPhspTensor().cpu().to(torch.complex128).clone()
    refs["ff1_full"] = ana.getFitFractions(cpl1).detach().cpu().double().clone()
    refs["nll1"] = float(ana.getNLL(p1))
    refs["H1_dev"] = ana.getHessian(p1).detach().clone()

    ana.reCalcAmp(t2)
    refs["A2"] = ana.getPhspTensor().cpu().to(torch.complex128).clone()
    refs["ff2_full"] = ana.getFitFractions(cpl1).detach().cpu().double().clone()
    refs["nll2"] = float(ana.getNLL(p2))
    refs["H2_dev"] = ana.getHessian(p2).detach().clone()
    ana.release()

    assert not torch.allclose(refs["A1"], refs["A2"], rtol=1e-9, atol=1e-12)
    assert not torch.allclose(refs["ff1_full"][:, 0], refs["ff2_full"][:, 0], rtol=1e-6, atol=1e-8)
    err1, err2 = refs["ff1_full"][:, 1], refs["ff2_full"][:, 1]
    assert torch.all(err1 > 1e-6) and torch.all(err2 > 1e-6), (
        f"refs must have non-zero PD coupling-Hessian errors (err1={err1.tolist()}, err2={err2.tolist()})"
    )
    assert not torch.allclose(err1, err2, rtol=1e-3, atol=1e-6)
    return refs


# ---------------------------------------------------------------------------
# 1) writeInterfResult: availability + same caliber as writeResult + G3 sync
# ---------------------------------------------------------------------------
def test_write_interf_result_available_and_same_caliber(tmp_path, eff2_write_refs):
    """writeInterfResult still works, matches writeResult's saved_weight caliber, syncs theta."""
    uproot = pytest.importorskip("uproot")
    refs = eff2_write_refs
    p1, p2 = refs["p1"], refs["p2"]
    cpl1 = refs["cpl1"]
    H2_dev = refs["H2_dev"]

    ana = _fresh_eff2()
    try:
        ana.getNLL(p2)
        ana.getHessian(p2)

        wr_path = tmp_path / "wr_saved.root"
        wi_path = tmp_path / "wi_saved.root"
        ana.writeResult(p2, str(wr_path), 1, [], H2_dev)
        ana.writeInterfResult(p2, str(wi_path), [[0, 1]])

        # State remains at theta2 after both writers.
        _assert_tensor_close(ana.getPhspTensor(), refs["A2"], "resident A after writeResult+writeInterfResult")
        _assert_ff_close(
            ana.getFitFractions(cpl1), refs["ff2_full"], "FF after writeResult+writeInterfResult"
        )

        assert wr_path.exists() and wr_path.stat().st_size > 0
        assert wi_path.exists() and wi_path.stat().st_size > 0

        with uproot.open(str(wr_path)) as f:
            wr_keys = {k.split(";")[0] for k in f.keys()}
            swr = f["saved_weight"]
            wr_tw = np.asarray(swr["totalweight"].array(), dtype=np.float64)
            wr_weights = [np.asarray(swr[f"weight_{i}"].array(), dtype=np.float64) for i in range(2)]
        with uproot.open(str(wi_path)) as f:
            wi_keys = {k.split(";")[0] for k in f.keys()}
            swi = f["saved_weight"]
            branch_names = list(swi.keys())
            wi_tw = np.asarray(swi["totalweight"].array(), dtype=np.float64)
            weight_branches = [b for b in branch_names if b.startswith("weight_")]
            wi_weights = [np.asarray(swi[b].array(), dtype=np.float64) for b in weight_branches]
            interf = np.asarray(swi["interf_0_1"].array(), dtype=np.float64)

        # File/tree structure: writeResult writes legends/integrals/matrices; the
        # deprecated writer emits the same tree name and per-event branches.
        assert {"saved_weight", "legends", "integrals", "interference_rec", "interference_gen"} <= wr_keys
        assert "saved_weight" in wi_keys
        for name in ("Kp_px", "Kp_py", "Kp_pz", "Kp_E", "Km_px", "Km_E", "eta_px", "eta_E"):
            assert name in branch_names, f"writeInterfResult saved_weight missing momentum branch {name}"
        assert "interf_0_1" in branch_names

        # Same event count and same totalweight caliber as writeResult.
        assert wr_tw.size == 10000, f"unexpected phsp event count {wr_tw.size}"
        assert wi_tw.shape == wr_tw.shape
        np.testing.assert_allclose(wi_tw, wr_tw, rtol=1e-10, atol=1e-12)
        assert np.isfinite(interf).all() and interf.shape == wi_tw.shape

        # Per-partial weight branches are a bijection of writeResult's weight_i.
        assert len(weight_branches) == 2, f"expected 2 weight branches, got {weight_branches}"
        remaining = list(range(len(wr_weights)))
        for arr in wi_weights:
            assert arr.shape == wr_weights[0].shape
            hits = [
                i
                for i in remaining
                if np.allclose(arr, wr_weights[i], rtol=1e-10, atol=1e-12)
            ]
            assert hits, "writeInterfResult weight branch does not match any writeResult weight_i"
            remaining.remove(hits[0])
        assert remaining == []

        # For 2 partial waves, totalweight == sum(weight_i) + interf_0_1 event-wise
        # (|A0+A1|^2 = |A0|^2 + |A1|^2 + 2Re(A0 A1*)); same event weights applied.
        np.testing.assert_allclose(
            wi_tw, wi_weights[0] + wi_weights[1] + interf, rtol=1e-8, atol=1e-10
        )

        # G3: writeInterfResult(theta1) from a theta2 state must synchronize
        # theta/A/Gram to theta1 (no-H fit fractions use theta1's Gram).
        wi1_path = tmp_path / "wi_theta1.root"
        ana.getHessian(p2)  # ensure starting from theta2
        ana.writeInterfResult(p1, str(wi1_path), [[0, 1]])
        _assert_tensor_close(
            ana.getPhspTensor(), refs["A1"], "resident A after writeInterfResult(theta1)"
        )
        _assert_ff_close(
            ana.getFitFractions(cpl1),
            refs["ff1_full"],
            "FF after writeInterfResult(theta1) [G3 stale-Gram regression]",
        )
        with uproot.open(str(wi1_path)) as f:
            tw1 = np.asarray(f["saved_weight"]["totalweight"].array(), dtype=np.float64)
        assert tw1.shape == wi_tw.shape
        assert not np.allclose(tw1, wi_tw, rtol=1e-6, atol=1e-12), (
            "writeInterfResult(theta1) wrote identical totalweight to theta2"
        )
    finally:
        ana.release()


def test_write_interf_result_errors_then_recover(tmp_path, eff2_write_refs):
    """writeInterfResult validates before state/file changes; failures are recoverable."""
    refs = eff2_write_refs
    p1, p2 = refs["p1"], refs["p2"]
    cpl1 = refs["cpl1"]

    ana = _fresh_eff2()
    try:
        # Start from a synchronized theta1 state.
        ana.getNLL(p1)
        ana.getHessian(p1)

        # (a) Invalid pairs: rejected during validation, state stays at theta1.
        for bad_pairs in ([], [[0, 0]], [[0, 5]], [[0]]):
            with pytest.raises((RuntimeError, ValueError)):
                ana.writeInterfResult(
                    p1, str(tmp_path / "bad_pairs.root"), bad_pairs
                )
            _assert_tensor_close(
                ana.getPhspTensor(), refs["A1"], f"A after bad pairs {bad_pairs}"
            )

        # (b) Invalid params dtype/size: rejected before ensure; theta1 state intact.
        with pytest.raises((RuntimeError, ValueError)):
            ana.writeInterfResult(p2.to(torch.float32), str(tmp_path / "bad_dtype.root"), [[0, 1]])
        with pytest.raises((RuntimeError, ValueError)):
            ana.writeInterfResult(p2[:-1], str(tmp_path / "bad_size.root"), [[0, 1]])
        _assert_tensor_close(
            ana.getPhspTensor(), refs["A1"], "A after bad writeInterfResult params"
        )
        _assert_ff_close(
            ana.getFitFractions(cpl1),
            refs["ff1_full"],
            "FF after bad writeInterfResult params (state stayed theta1)",
        )

        # (c) Writer-stage failure: valid params p2 -> A/Gram synchronized to theta2,
        # then RootResultWriter fails to open the missing directory.  State must be
        # consistently at theta2 (not half theta1/theta2), with no partial file.
        missing = tmp_path / "missing_dir" / "wi.root"
        with pytest.raises((RuntimeError, OSError)):
            ana.writeInterfResult(p2, str(missing), [[0, 1]])
        assert not missing.exists(), "failed writeInterfResult must not leave a partial file"
        _assert_tensor_close(ana.getPhspTensor(), refs["A2"], "A after writeInterfResult writer failure")
        _assert_ff_close(
            ana.getFitFractions(cpl1),
            refs["ff2_full"],
            "FF after writeInterfResult writer failure (consistent at theta2, fresh Gram)",
        )
        _assert_nll_close(
            float(ana.getNLL(p2)),
            refs["nll2"],
            "NLL(theta2) after writeInterfResult writer failure",
        )

        # Recovery: same call to a valid path succeeds.
        good = tmp_path / "wi_recovered.root"
        ana.writeInterfResult(p2, str(good), [[0, 1]])
        assert good.exists() and good.stat().st_size > 0
        assert "saved_weight" in _root_keys(good)
        _assert_tensor_close(ana.getPhspTensor(), refs["A2"], "A after writeInterfResult recovery")
        _assert_ff_close(
            ana.getFitFractions(cpl1),
            refs["ff2_full"],
            "FF after writeInterfResult recovery",
        )
    finally:
        ana.release()


# ---------------------------------------------------------------------------
# 2) writeResult streaming branches keep EventData resident layout immutable
# ---------------------------------------------------------------------------
def test_write_result_streaming_chunks_preserve_resident_layout(
    tmp_path, monkeypatch, eff2_write_refs
):
    """Chunked writeResult must not mutate EventData resident layout.

    ``CTPWA_WR_BATCH`` is set before ``_fresh_eff2()`` because Phase 2C reads it
    when the analysis / ``FitExecutionPlan`` is constructed.
    """
    uproot = pytest.importorskip("uproot")
    refs = eff2_write_refs
    p2 = refs["p2"]
    cpl1 = refs["cpl1"]

    monkeypatch.setenv("CTPWA_WR_BATCH", "5000")  # 10000 phsp events -> 2 output chunks
    ana = _fresh_eff2()
    try:
        ana.getNLL(p2)
        ana.getHessian(p2)
        A_before = ana.getPhspTensor().detach().cpu().clone()
        data_before = ana.getDataTensor().detach().cpu().clone()
        bkg_before = ana.getBkgTensor().detach().cpu().clone()
        ff_before = ana.getFitFractions(cpl1).detach().cpu().double().clone()
        nll_before = float(ana.getNLL(p2))

        out = tmp_path / "chunked.root"
        ana.writeResult(p2, str(out), 1, [], refs["H2_dev"])

        # Resident layout & amplitudes must be unchanged by the streaming chunks.
        _assert_tensor_close(ana.getPhspTensor(), A_before, "resident A after chunked writeResult")
        _assert_tensor_close(ana.getPhspTensor(), refs["A2"], "resident A vs fresh theta2")
        _assert_tensor_close(ana.getDataTensor(), data_before, "resident data A after chunked writeResult")
        _assert_tensor_close(ana.getBkgTensor(), bkg_before, "resident bkg A after chunked writeResult")
        _assert_ff_close(
            ana.getFitFractions(cpl1), ff_before, "FF after chunked writeResult (no drift)"
        )
        _assert_ff_close(
            ana.getFitFractions(cpl1), refs["ff2_full"], "FF after chunked writeResult vs fresh theta2"
        )
        _assert_nll_close(
            float(ana.getNLL(p2)), nll_before, "NLL(theta2) after chunked writeResult (no drift)"
        )

        assert out.exists() and out.stat().st_size > 0
        with uproot.open(str(out)) as f:
            keys = {k.split(";")[0] for k in f.keys()}
            tw = np.asarray(f["saved_weight"]["totalweight"].array(), dtype=np.float64)
        assert {"saved_weight", "interference_rec", "interference_gen", "integrals"} <= keys
        assert tw.size == 10000
        assert np.isfinite(tw).all()

        # Consecutive chunked calls must not accumulate layout drift either.
        out2 = tmp_path / "chunked_again.root"
        ana.writeResult(p2, str(out2), 0, [], refs["H2_dev"])
        _assert_tensor_close(ana.getPhspTensor(), A_before, "resident A after 2nd chunked writeResult")
        _assert_tensor_close(ana.getDataTensor(), data_before, "resident data A after 2nd chunked writeResult")
        _assert_tensor_close(ana.getBkgTensor(), bkg_before, "resident bkg A after 2nd chunked writeResult")
        _assert_ff_close(
            ana.getFitFractions(cpl1), refs["ff2_full"], "FF after 2nd chunked writeResult"
        )
        _assert_nll_close(
            float(ana.getNLL(p2)), nll_before, "NLL(theta2) after 2nd chunked writeResult"
        )
    finally:
        ana.release()


def test_write_result_free_phsp_streaming_keeps_state(tmp_path, dev):
    """free_phsp (phsp_freed) streaming writeResult keeps state + layout semantics."""
    uproot = pytest.importorskip("uproot")
    ana = ctpwa.analysis(str(CONFIGS_DIR / f"{FREE_PHSP_CONFIG}.yml"), 0)
    try:
        p = _params(ana, dev, seed=11)  # no free theta in free_phsp
        nll0 = float(ana.getNLL(p))
        data_before = ana.getDataTensor().detach().cpu().clone()
        bkg_before = ana.getBkgTensor().detach().cpu().clone()
        with pytest.raises(RuntimeError):
            ana.getPhspTensor()  # streaming mode: phsp amplitudes not resident

        out = tmp_path / "free_phsp.root"
        ana.writeResult(p, str(out), 1)

        # State preserved: NLL unchanged, resident data/bkg A unchanged, phsp still
        # not resident (no layout rewrite leaked into EventData).
        _assert_nll_close(float(ana.getNLL(p)), nll0, "NLL after free_phsp writeResult")
        _assert_tensor_close(
            ana.getDataTensor(), data_before, "resident data A after free_phsp writeResult"
        )
        _assert_tensor_close(
            ana.getBkgTensor(), bkg_before, "resident bkg A after free_phsp writeResult"
        )
        with pytest.raises(RuntimeError):
            ana.getPhspTensor()

        # No phsp_truth -> fractions/efficiency return empty without touching state.
        cpl = _coupling(ana, p, dev)
        ff = ana.getFitFractions(cpl)
        eff = ana.getEfficiency(cpl)
        assert tuple(ff.shape) == (0, 2) and tuple(eff.shape) == (0, 2)
        _assert_nll_close(float(ana.getNLL(p)), nll0, "NLL after free_phsp FF/efficiency")

        assert out.exists() and out.stat().st_size > 0
        with uproot.open(str(out)) as f:
            keys = {k.split(";")[0] for k in f.keys()}
            tw = np.asarray(f["saved_weight"]["totalweight"].array(), dtype=np.float64)
        assert {"saved_weight", "interference_rec", "integrals"} <= keys
        assert tw.size == 10000 and np.isfinite(tw).all()
    finally:
        ana.release()


# ---------------------------------------------------------------------------
# 3) writeResult error paths: no half-new/half-old state; recovery works
# ---------------------------------------------------------------------------
def test_write_result_errors_then_recover(tmp_path, eff2_write_refs, dev):
    """Bad Hessian inputs fail before state change; a writer failure leaves consistent state."""
    refs = eff2_write_refs
    p1, p2 = refs["p1"], refs["p2"]
    cpl1 = refs["cpl1"]
    N = int(refs["H2_dev"].shape[0])

    ana = _fresh_eff2()
    try:
        # Start from a synchronized theta2 state.
        ana.getNLL(p2)
        ana.getHessian(p2)

        # (0) Bad params dtype/size (valid Hessian): validation fails before state change.
        with pytest.raises((RuntimeError, ValueError)):
            ana.writeResult(p2.to(torch.float32), str(tmp_path / "bad_params_dtype.root"), 0, [], refs["H2_dev"])
        with pytest.raises((RuntimeError, ValueError)):
            ana.writeResult(p2[:-1], str(tmp_path / "bad_params_size.root"), 0, [], refs["H2_dev"])
        _assert_tensor_close(ana.getPhspTensor(), refs["A2"], "A after bad-params writeResult")
        _assert_ff_close(
            ana.getFitFractions(cpl1),
            refs["ff2_full"],
            "FF after bad-params writeResult (state stayed theta2)",
        )

        # (a) Bad Hessian dtype (valid params p2): validation fails before state change.
        bad_dtype = torch.eye(N, dtype=torch.float32, device=dev)
        with pytest.raises((RuntimeError, ValueError)):
            ana.writeResult(p2, str(tmp_path / "bad_dtype.root"), 0, [], bad_dtype)
        _assert_tensor_close(ana.getPhspTensor(), refs["A2"], "A after bad-H dtype failure")
        _assert_ff_close(
            ana.getFitFractions(cpl1),
            refs["ff2_full"],
            "FF after bad-H dtype failure (no stale/mixed state)",
        )
        _assert_nll_close(float(ana.getNLL(p2)), refs["nll2"], "NLL(theta2) after bad-H dtype failure")

        # (b) Bad Hessian shape while asking for a *different* theta (p1): must
        # fail validation before moving state to theta1.
        ana.getHessian(p2)
        ana.getNLL(p2)
        bad_shape = torch.eye(N - 1, dtype=torch.float64, device=dev)
        with pytest.raises((RuntimeError, ValueError)):
            ana.writeResult(p1, str(tmp_path / "bad_shape.root"), 0, [], bad_shape)
        _assert_tensor_close(ana.getPhspTensor(), refs["A2"], "A after bad-H shape failure")
        _assert_ff_close(
            ana.getFitFractions(cpl1),
            refs["ff2_full"],
            "FF after bad-H shape failure (state stayed at theta2)",
        )

        # (c) Writer-stage failure: valid inputs, missing output directory.  State
        # is synchronized to the requested theta1 before the writer is opened; the
        # failure must leave A/Gram/theta consistent at theta1 (not half new/old).
        ana.getHessian(p2)
        missing = tmp_path / "missing_dir" / "out.root"
        with pytest.raises((RuntimeError, OSError)):
            ana.writeResult(p1, str(missing), 0, [], refs["H1_dev"])
        assert not missing.exists(), "failed writer must not leave a partial output file"
        _assert_tensor_close(ana.getPhspTensor(), refs["A1"], "A after writer-stage failure")
        _assert_ff_close(
            ana.getFitFractions(cpl1),
            refs["ff1_full"],
            "FF after writer-stage failure (consistent at theta1)",
        )
        _assert_nll_close(float(ana.getNLL(p1)), refs["nll1"], "NLL(theta1) after writer-stage failure")

        # Recovery: the same write to a valid path succeeds and state stays at theta1.
        good = tmp_path / "recovered.root"
        ana.writeResult(p1, str(good), 0, [], refs["H1_dev"])
        assert good.exists() and good.stat().st_size > 0
        keys = _root_keys(good)
        assert {"legends", "interference_rec", "interference_gen", "integrals"} <= keys
        _assert_tensor_close(ana.getPhspTensor(), refs["A1"], "A after recovery writeResult")
        _assert_ff_close(
            ana.getFitFractions(cpl1), refs["ff1_full"], "FF after recovery writeResult"
        )

        # And a subsequent theta2 write still works.
        good2 = tmp_path / "recovered_t2.root"
        ana.writeResult(p2, str(good2), 0, [], refs["H2_dev"])
        assert {"interference_rec", "interference_gen"} <= _root_keys(good2)
        _assert_ff_close(
            ana.getFitFractions(cpl1), refs["ff2_full"], "FF after theta2 recovery writeResult"
        )
    finally:
        ana.release()


# ---------------------------------------------------------------------------
# 4) computeMatrixErrors / no-H writeResult state consistency
# ---------------------------------------------------------------------------
def test_write_result_matrix_errors_and_no_hessian_state(tmp_path, eff2_write_refs):
    """Error matrices + no-Hessian path keep theta/A/Gram consistent and match fresh refs."""
    refs = eff2_write_refs
    p1, p2 = refs["p1"], refs["p2"]
    cpl1 = refs["cpl1"]
    H_pd = refs["H_pd"]

    ana = _fresh_eff2()
    fresh = _fresh_eff2()
    try:
        # ---- A) Explicit PD Hessian: start at theta1, write at theta2 ----
        ana.getNLL(p1)
        ana.getHessian(p1)
        out_pd = tmp_path / "interleaved_pd.root"
        ana.writeResult(p2, str(out_pd), 0, [], H_pd)

        # writeResult synchronized theta/A/Gram to theta2 (Gram-sensitive FF error).
        _assert_tensor_close(ana.getPhspTensor(), refs["A2"], "A after writeResult(p2, H_pd)")
        _assert_ff_close(
            ana.getFitFractions(cpl1),
            refs["ff2_full"],
            "FF after writeResult(p2, H_pd) [fresh Gram at theta2]",
        )
        _assert_nll_close(float(ana.getNLL(p2)), refs["nll2"], "NLL(theta2) after writeResult(p2, H_pd)")

        # Independent fresh reference at theta2 with the same Hessian.
        fresh.getHessian(p2)
        ref_pd = tmp_path / "fresh_pd.root"
        fresh.writeResult(p2, str(ref_pd), 0, [], H_pd)
        A = _read_root_matrices(out_pd)
        B = _read_root_matrices(ref_pd)
        for key, rtol, atol in (
            ("rec", MATRIX_RTOL, MATRIX_ATOL),
            ("gen", MATRIX_RTOL, MATRIX_ATOL),
            ("rec_err", ERR_MATRIX_RTOL, ERR_MATRIX_ATOL),
            ("gen_err", ERR_MATRIX_RTOL, ERR_MATRIX_ATOL),
        ):
            assert key in A and key in B, f"missing matrix {key}: got {sorted(A['_keys'])}"
            np.testing.assert_allclose(
                A[key],
                B[key],
                rtol=rtol,
                atol=atol,
                err_msg=f"writeResult {key} differs from fresh theta2 reference",
            )
        assert {"N_rec", "W_rec", "N_gen", "W_gen"} <= set(A.get("integrals", {}))
        assert {"N_rec", "W_rec", "N_gen", "W_gen"} <= set(B.get("integrals", {}))

        # The theta scan inside computeMatrixErrors must not perturb the state.
        _assert_tensor_close(
            ana.getPhspTensor(), refs["A2"], "A after computeMatrixErrors scan"
        )
        _assert_ff_close(
            ana.getFitFractions(cpl1),
            refs["ff2_full"],
            "FF after computeMatrixErrors scan (theta/A/Gram unperturbed)",
        )
        _assert_nll_close(float(ana.getNLL(p2)), refs["nll2"], "NLL(theta2) after error scan")

        # ---- B) No hessian_in: internal getHessian(params) + state sync ----
        ana.getNLL(p1)
        ana.getHessian(p1)
        out_noh = tmp_path / "interleaved_noh.root"
        ana.writeResult(p2, str(out_noh), 0)  # no hessian argument

        _assert_tensor_close(ana.getPhspTensor(), refs["A2"], "A after no-H writeResult(p2)")
        _assert_ff_close(
            ana.getFitFractions(cpl1),
            refs["ff2_full"],
            "FF after no-H writeResult(p2) [Gram fresh at theta2]",
        )
        _assert_nll_close(float(ana.getNLL(p2)), refs["nll2"], "NLL(theta2) after no-H writeResult(p2)")

        fresh.getHessian(p2)
        ref_noh = tmp_path / "fresh_noh.root"
        fresh.writeResult(p2, str(ref_noh), 0)
        A2m = _read_root_matrices(out_noh)
        B2m = _read_root_matrices(ref_noh)
        for key in ("rec", "gen"):
            assert key in A2m and key in B2m, f"missing matrix {key}: {sorted(A2m['_keys'])}"
            np.testing.assert_allclose(
                A2m[key],
                B2m[key],
                rtol=MATRIX_RTOL,
                atol=MATRIX_ATOL,
                err_msg=f"no-H writeResult {key} differs from fresh theta2 reference",
            )
        # Error matrices are written only when the joint Hessian is positive
        # definite; both paths compute the same Hessian, so they must agree.
        assert ("rec_err" in A2m) == ("rec_err" in B2m)
        assert ("gen_err" in A2m) == ("gen_err" in B2m)
        for key in ("rec_err", "gen_err"):
            if key in A2m:
                np.testing.assert_allclose(
                    A2m[key], B2m[key], rtol=ERR_MATRIX_RTOL, atol=ERR_MATRIX_ATOL
                )

        # State stays consistent at theta2 after the no-H error path.
        _assert_ff_close(
            ana.getFitFractions(cpl1),
            refs["ff2_full"],
            "FF final after no-H writeResult(p2)",
        )
    finally:
        ana.release()
        fresh.release()


# ---------------------------------------------------------------------------
# 5) Compute-stage exception safety + snapshot-scope/Writer ordering
# ---------------------------------------------------------------------------
REPO_DIR = Path(__file__).resolve().parent.parent
ANALYSIS_WRITE_CU = REPO_DIR / "src" / "app" / "AnalysisWrite.cu"
FAIL_WRITE_INTERF_ENV = "CTPWA_TEST_FAIL_WRITE_INTERF"
FAIL_WRITE_RESULT_ENV = "CTPWA_TEST_FAIL_WRITE_RESULT"


def _strip_cpp_for_scope(text: str) -> str:
    """Strip C/C++ comments and mask string/char literal contents."""
    out: list[str] = []
    i, n = 0, len(text)
    state = "code"
    while i < n:
        c = text[i]
        if state == "code":
            if c == "/" and i + 1 < n and text[i + 1] == "/":
                state = "line"
                out.append(" ")
                i += 2
            elif c == "/" and i + 1 < n and text[i + 1] == "*":
                state = "block"
                out.append(" ")
                i += 2
            elif c == '"':
                state = "str"
                out.append('"')
                i += 1
            elif c == "'":
                state = "chr"
                out.append("'")
                i += 1
            else:
                out.append(c)
                i += 1
        elif state == "line":
            if c == "\n":
                out.append("\n")
                state = "code"
            else:
                out.append(" ")
            i += 1
        elif state == "block":
            if c == "*" and i + 1 < n and text[i + 1] == "/":
                out.append(" ")
                i += 2
                state = "code"
            else:
                out.append("\n" if c == "\n" else " ")
                i += 1
        elif state == "str":
            if c == "\\" and i + 1 < n:
                out.append("  ")
                i += 2
            elif c == '"':
                out.append('"')
                state = "code"
                i += 1
            else:
                out.append(" " if c != "\n" else "\n")
                i += 1
        else:  # chr
            if c == "\\" and i + 1 < n:
                out.append("  ")
                i += 2
            elif c == "'":
                out.append("'")
                state = "code"
                i += 1
            else:
                out.append(" " if c != "\n" else "\n")
                i += 1
    return "".join(out)


def _function_body(source: str, sig_regex: str) -> str:
    m = re.search(sig_regex, source)
    assert m, f"function not found: {sig_regex}"
    open_brace = source.index("{", m.end())
    depth = 0
    for i in range(open_brace, len(source)):
        if source[i] == "{":
            depth += 1
        elif source[i] == "}":
            depth -= 1
            if depth == 0:
                return source[open_brace + 1 : i]
    raise AssertionError(f"unbalanced braces for {sig_regex}")


def _brace_stack_at(body: str, pos: int) -> list[int]:
    stack: list[int] = []
    for i, c in enumerate(body):
        if i == pos:
            return stack
        if c == "{":
            stack.append(i)
        elif c == "}":
            if stack:
                stack.pop()
    return stack


def _matching_close(body: str, open_pos: int) -> int:
    depth = 0
    for i in range(open_pos, len(body)):
        if body[i] == "{":
            depth += 1
        elif body[i] == "}":
            depth -= 1
            if depth == 0:
                return i
    raise AssertionError("unbalanced braces")


def test_write_paths_close_snapshot_before_writer():
    """FitSnapshot is an inner compute scope; Writer is constructed afterwards."""
    raw = ANALYSIS_WRITE_CU.read_text(encoding="utf-8")
    assert "CTPWA_TEST_FAIL_WRITE_INTERF" in raw
    assert "CTPWA_TEST_FAIL_WRITE_RESULT" in raw
    source = _strip_cpp_for_scope(raw)
    for sig in (
        r"void\s+analysis::writeInterfResult\s*\(",
        r"void\s+analysis::writeResult\s*\(",
    ):
        body = _function_body(source, sig)
        assert "ctpwa::FitSnapshot" in body, f"{sig}: missing FitSnapshot"
        snap_pos = body.index("ctpwa::FitSnapshot")
        stack = _brace_stack_at(body, snap_pos)
        assert stack, f"{sig}: FitSnapshot must be inside an inner compute scope"
        snap_close = _matching_close(body, stack[-1])
        assert "ctpwa::RootResultWriter" in body, f"{sig}: missing RootResultWriter"
        writer_pos = body.index("ctpwa::RootResultWriter")
        assert snap_close < writer_pos, (
            f"{sig}: FitSnapshot scope must close before RootResultWriter construction"
        )
        assert _brace_stack_at(body, writer_pos) == [], (
            f"{sig}: RootResultWriter must be constructed at function top level, "
            "outside the FitSnapshot scope"
        )
        tail = body[writer_pos:]
        assert "snap." not in tail and "snap_events" not in tail, (
            f"{sig}: snapshot/EventData view still used after Writer construction"
        )


def test_write_paths_use_raii_device_buffers():
    """writeInterfResult / ResultBuilder own device memory via RAII (no raw alloc/free)."""
    write_src = _strip_cpp_for_scope(ANALYSIS_WRITE_CU.read_text(encoding="utf-8"))
    interf_body = _function_body(write_src, r"void\s+analysis::writeInterfResult\s*\(")
    assert "DevBuffer<" in interf_body, "writeInterfResult should use DevBuffer RAII"
    assert "cudaMalloc" not in interf_body and "cudaFree" not in interf_body, (
        "writeInterfResult must not use raw cudaMalloc/cudaFree (use DevBuffer/"
        "OutputWorkspace RAII)"
    )
    assert "new double[" not in interf_body, (
        "writeInterfResult must own host buffers via std::vector RAII"
    )

    rb_path = REPO_DIR / "src" / "app" / "ResultBuilder.cu"
    rb_src = _strip_cpp_for_scope(rb_path.read_text(encoding="utf-8"))
    rb_body = _function_body(rb_src, r"FitResult\s+buildFitResult\s*\(")
    assert "DevBuffer<" in rb_body and "DeviceMomentaList" in rb_body, (
        "ResultBuilder should manage per-GPU buffers / momenta via RAII"
    )
    assert "cudaMalloc" not in rb_body and "cudaFree" not in rb_body, (
        "buildFitResult must not use raw cudaMalloc/cudaFree (RAII owners only)"
    )
    assert "new double[" not in rb_body and "delete[]" not in rb_body, (
        "buildFitResult must own host temp buffers via std::vector RAII"
    )


WRITE_PLAN_H = REPO_DIR / "include" / "output" / "WriteMemoryPlan.h"
RESULT_BUILDER_H = REPO_DIR / "include" / "app" / "ResultBuilder.h"
RESULT_BUILDER_CU = REPO_DIR / "src" / "app" / "ResultBuilder.cu"
OUTPUT_WORKSPACE_H = REPO_DIR / "include" / "output" / "OutputWorkspace.h"
OUTPUT_WORKSPACE_CU = REPO_DIR / "src" / "output" / "OutputWorkspace.cu"


def _squash_cpp(text: str) -> str:
    return re.sub(r"\s+", " ", text)


def test_write_full_output_buffers_planned_peak_and_legacy_window():
    """Phase 2C 复审加固：全量写出缓冲入计划 / 峰值上报 / legacy window helper。

    Static contract only (no rebuilt .so): ResultBuilder/AnalysisWrite consume the
    FitExecutionPlan output_* bytes through the pure-host ``WriteMemoryPlan``
    view; ``writeResultWindowEvents`` is a legacy static/env helper with no
    free-memory query (chunks come from the plan only).
    """
    # 1) WriteMemoryPlan: pure host view (ResultBuilder must not depend on runtime
    #    headers); carries the per-GPU output_* fields + full_bytes + misc口径.
    assert WRITE_PLAN_H.exists(), "include/output/WriteMemoryPlan.h missing"
    wmp = WRITE_PLAN_H.read_text(encoding="utf-8")
    for field in (
        "output_result_final_bytes",
        "output_result_partial_bytes",
        "output_momenta_bytes",
        "output_interf_total_bytes",
        "output_interf_partial_bytes",
        "output_interf_pairs_bytes",
        "output_interf_upcast_bytes",
        "output_misc_bytes",
        "full_bytes",
    ):
        assert field in wmp, f"WriteMemoryPlan missing field {field!r}"
    for forbidden in ("#include <runtime/", "#include <ExecutionPlan.h>",
                      "#include <app/", "#include <Analysis.h>"):
        assert forbidden not in wmp, f"WriteMemoryPlan must stay pure host: {forbidden}"
    assert "updateObservedPeak" in wmp
    assert "writeResultObservedMiscBytes" in wmp
    assert "writeInterfObservedMiscBytes" in wmp

    # 2) ResultBuilder: plan-driven full buffers + momenta + output_full peak.
    rb_h_raw = RESULT_BUILDER_H.read_text(encoding="utf-8")
    assert "#include <WriteMemoryPlan.h>" in rb_h_raw
    rb_h = _squash_cpp(_strip_cpp_for_scope(rb_h_raw))
    assert "std::vector<ctpwa::WriteMemoryPlan> write_memory_plan;" in rb_h
    assert "std::vector<std::size_t>* output_full_peak_bytes = nullptr;" in rb_h
    rb = _squash_cpp(_strip_cpp_for_scope(RESULT_BUILDER_CU.read_text(encoding="utf-8")))
    for token in (
        "ops.write_memory_plan",
        "output_result_final_bytes",
        "output_result_partial_bytes",
        "output_momenta_bytes",
        "output_misc_bytes",
        "outputPlanMismatch",
        "throw std::runtime_error",
        "writeResultObservedMiscBytes",
        "updateObservedPeak(ops.output_full_peak_bytes",
    ):
        assert token in rb, f"ResultBuilder.cu missing {token!r}"
    assert (
        "convertToLorentzVectors((*ctx.Vp4_all), particleToIndex, &momenta_bytes_per_gpu)"
        in rb
    ), "ResultBuilder must pass planned momenta bytes to convertToLorentzVectors"
    # 四动量计划口径必须是全部样本（nPhsp+nData+nBkg），不得按 n_phsp 推导。
    assert "n_total_events" in rb
    assert "n_phsp * n_particles" not in rb and "n_phsp*n_particles" not in rb

    # 3) AnalysisWrite: inject plan into ResultBuilderOps; writeInterfResult resident
    #    allocates full-size buffers by plan bytes and reports the peak.
    aw_raw = ANALYSIS_WRITE_CU.read_text(encoding="utf-8")
    aw = _squash_cpp(_strip_cpp_for_scope(aw_raw))
    for token in (
        "rb_ops.write_memory_plan",
        "rb_ops.output_full_peak_bytes = &output_full_peak_bytes_;",
        "output_result_final_bytes",
        "output_result_partial_bytes",
        "output_momenta_bytes",
        "output_interf_total_bytes",
        "output_interf_partial_bytes",
        "output_interf_pairs_bytes",
        "output_interf_upcast_bytes",
        "output_misc_bytes",
        "output_full_bytes",
        "interfPlanMismatch",
        "writeInterfObservedMiscBytes",
        "updateObservedPeak(&output_full_peak_bytes_",
        "fit_plan_.per_gpu",
        "throw std::runtime_error",
    ):
        assert token in aw, f"AnalysisWrite.cu missing {token!r}"
    interf_body = _squash_cpp(_function_body(
        _strip_cpp_for_scope(aw_raw),
        r"void\s+analysis::writeInterfResult\s*\(",
    ))
    assert "interf_needs_upcast" in interf_body
    assert "gpu_plan.output_interf_upcast_bytes / sizeof(ctComplex)" in interf_body, (
        "d_amp_dbl must be allocated by planned upcast bytes (0 -> no alloc)"
    )
    assert "gpu_plan.output_interf_pairs_bytes / sizeof(double)" in interf_body

    # 4) OutputWorkspace: chunk buffers are plan-driven only; legacy window helper
    #    is pure static/env arithmetic (no free-memory query).
    ow_h_raw = OUTPUT_WORKSPACE_H.read_text(encoding="utf-8")
    assert "FitExecutionPlan" in ow_h_raw and "唯一来源" in ow_h_raw
    assert "legacy" in ow_h_raw.lower() and "deprecated" in ow_h_raw.lower()
    ow_cu_raw = OUTPUT_WORKSPACE_CU.read_text(encoding="utf-8")
    ow_cu = _strip_cpp_for_scope(ow_cu_raw)
    assert "query_device_memory" not in ow_cu, (
        "OutputWorkspace must not narrow chunks by free memory (plan is the only source)"
    )
    assert "cudaMemGetInfo" not in ow_cu
    assert "Backend.h" not in ow_cu_raw
    assert "CTPWA_WR_BATCH" in ow_cu_raw
    assert "static_cap_bytes" in ow_cu
    assert "2000" in ow_cu


def _read_saved_weight(path) -> dict:
    uproot = pytest.importorskip("uproot")
    with uproot.open(str(path)) as f:
        tree = f["saved_weight"]
        branches = list(tree.keys())
        out = {
            "branches": branches,
            "totalweight": np.asarray(tree["totalweight"].array(), dtype=np.float64),
            "weights": {
                b: np.asarray(tree[b].array(), dtype=np.float64)
                for b in branches
                if b.startswith("weight_")
            },
        }
        for b in branches:
            if b.startswith("interf_"):
                out[b] = np.asarray(tree[b].array(), dtype=np.float64)
    return out


def _assert_state_consistent(ana, p, cpl1, A_ref, ff_ref, nll_ref, label):
    _assert_tensor_close(ana.getPhspTensor(), A_ref, f"resident A {label}")
    _assert_ff_close(ana.getFitFractions(cpl1), ff_ref, f"FF {label}")
    _assert_nll_close(float(ana.getNLL(p)), nll_ref, f"NLL {label}")


def test_write_interf_result_compute_failure_is_exception_safe(
    tmp_path, monkeypatch, eff2_write_refs
):
    """Injected compute-stage failures must not leak, must keep state consistent
    at params theta, and must be recoverable with the same output caliber."""
    uproot = pytest.importorskip("uproot")
    refs = eff2_write_refs
    p2 = refs["p2"]
    cpl1 = refs["cpl1"]

    monkeypatch.delenv(FAIL_WRITE_INTERF_ENV, raising=False)
    ana = _fresh_eff2()
    try:
        # State at theta2; warm every lazily-created cache/workspace first so the
        # ledger measures only the failing call's own allocations.
        ana.getNLL(p2)
        ana.getHessian(p2)
        A2 = ana.getPhspTensor().detach().cpu().to(torch.complex128).clone()
        ff2 = ana.getFitFractions(cpl1).detach().cpu().double().clone()
        nll2 = float(ana.getNLL(p2))

        warm = tmp_path / "wi_warm.root"
        ana.writeInterfResult(p2, str(warm), [[0, 1]])
        wr_path = tmp_path / "wr_ref.root"
        ana.writeResult(p2, str(wr_path), 1, [], refs["H2_dev"])
        wr = _read_saved_weight(wr_path)

        for stage in ("after_buffers", "before_writer"):
            ctpwa.analysis._alloc_ledger(True)   # reset + enable
            monkeypatch.setenv(FAIL_WRITE_INTERF_ENV, stage)
            bad = tmp_path / f"wi_fail_{stage}.root"
            with pytest.raises(RuntimeError, match=FAIL_WRITE_INTERF_ENV):
                ana.writeInterfResult(p2, str(bad), [[0, 1]])
            live = ctpwa.analysis._alloc_ledger()["live_count"]
            assert live == 0, (
                f"writeInterfResult failure at {stage!r} leaked device allocations "
                f"(live_count={live})"
            )
            assert not bad.exists(), (
                f"writeInterfResult failure at {stage!r} left a partial ROOT file"
            )
            _assert_state_consistent(
                ana, p2, cpl1, A2, ff2, nll2, f"after writeInterfResult {stage} failure"
            )

        # Clear injection and retry the same call: succeeds with same caliber.
        monkeypatch.delenv(FAIL_WRITE_INTERF_ENV)
        ctpwa.analysis._alloc_ledger(True)
        good = tmp_path / "wi_recovered.root"
        ana.writeInterfResult(p2, str(good), [[0, 1]])
        live = ctpwa.analysis._alloc_ledger()["live_count"]
        assert live == 0, f"successful writeInterfResult leaked device allocations (live={live})"
        _assert_state_consistent(ana, p2, cpl1, A2, ff2, nll2, "after writeInterfResult recovery")

        wi = _read_saved_weight(good)
        assert wi["totalweight"].shape == wr["totalweight"].shape == (10000,)
        np.testing.assert_allclose(
            wi["totalweight"], wr["totalweight"], rtol=1e-10, atol=1e-12
        )
        assert "interf_0_1" in wi, f"missing interf_0_1 branch: {wi['branches']}"
        interf = wi["interf_0_1"]
        assert np.isfinite(interf).all()
        assert len(wi["weights"]) == len(wr["weights"]) == 2
        for arr in wi["weights"].values():
            assert any(
                np.allclose(arr, ref, rtol=1e-10, atol=1e-12)
                for ref in wr["weights"].values()
            ), "recovered writeInterfResult weight branch does not match writeResult"
        np.testing.assert_allclose(
            wi["totalweight"], sum(wi["weights"].values()) + interf,
            rtol=1e-8, atol=1e-10,
        )

        # Reading the recovered file must not have altered the state.
        _assert_state_consistent(ana, p2, cpl1, A2, ff2, nll2, "after reading recovered file")
    finally:
        monkeypatch.delenv(FAIL_WRITE_INTERF_ENV, raising=False)
        monkeypatch.delenv(FAIL_WRITE_RESULT_ENV, raising=False)
        ana.release()
        ctpwa.analysis._alloc_ledger(True)   # leave ledger enabled and zeroed


def test_write_interf_result_streaming_failure_is_exception_safe(
    tmp_path, monkeypatch, dev
):
    """Streaming (phsp_freed) path: injected failures in per-GPU allocation,
    chunk evaluation and pre-writer stages are leak-free and recoverable."""
    uproot = pytest.importorskip("uproot")
    monkeypatch.delenv(FAIL_WRITE_INTERF_ENV, raising=False)
    ana = ctpwa.analysis(str(CONFIGS_DIR / f"{FREE_PHSP_CONFIG}.yml"), 0)
    try:
        p = _params(ana, dev, seed=11)   # free_phsp has no free theta
        nll0 = float(ana.getNLL(p))
        data_before = ana.getDataTensor().detach().cpu().clone()
        bkg_before = ana.getBkgTensor().detach().cpu().clone()
        with pytest.raises(RuntimeError):
            ana.getPhspTensor()

        # 台账从 warm 之前开启并持续跟踪（不 reset）：这样 warm 建立的持久缓冲
        # 计入 baseline，失败调用中既有持久缓冲的 free+realloc 不会造成假的 live
        # 增长；若失败路径残留任何临时/部分分配，live_count/live_bytes 会相对
        # 调用前增长，从而被严格抓住。
        ctpwa.analysis._alloc_ledger(True)
        warm = tmp_path / "wi_stream_warm.root"
        ana.writeInterfResult(p, str(warm), [[0, 1]])
        warm_sw = _read_saved_weight(warm)

        def _check_state(label):
            _assert_nll_close(float(ana.getNLL(p)), nll0, f"NLL {label}")
            _assert_tensor_close(ana.getDataTensor(), data_before, f"data A {label}")
            _assert_tensor_close(ana.getBkgTensor(), bkg_before, f"bkg A {label}")
            with pytest.raises(RuntimeError):
                ana.getPhspTensor()

        for stage in ("after_buffers", "in_stream_chunk", "before_writer"):
            before = ctpwa.analysis._alloc_ledger()
            monkeypatch.setenv(FAIL_WRITE_INTERF_ENV, stage)
            bad = tmp_path / f"wi_stream_fail_{stage}.root"
            with pytest.raises(RuntimeError, match=FAIL_WRITE_INTERF_ENV):
                ana.writeInterfResult(p, str(bad), [[0, 1]])
            after = ctpwa.analysis._alloc_ledger()
            assert (after["live_count"], after["live_bytes"]) == (
                before["live_count"], before["live_bytes"]
            ), (
                f"streaming writeInterfResult failure at {stage!r} leaked device "
                f"allocations (live_count/live_bytes {before['live_count']}/"
                f"{before['live_bytes']} -> {after['live_count']}/"
                f"{after['live_bytes']})"
            )
            assert not bad.exists(), f"failed streaming write left partial file ({stage})"
            _check_state(f"after streaming writeInterfResult {stage} failure")

        monkeypatch.delenv(FAIL_WRITE_INTERF_ENV)
        before = ctpwa.analysis._alloc_ledger()
        good = tmp_path / "wi_stream_recovered.root"
        ana.writeInterfResult(p, str(good), [[0, 1]])
        after = ctpwa.analysis._alloc_ledger()
        assert (after["live_count"], after["live_bytes"]) == (
            before["live_count"], before["live_bytes"]
        ), (
            f"successful streaming writeInterfResult changed live set "
            f"({before['live_count']}/{before['live_bytes']} -> "
            f"{after['live_count']}/{after['live_bytes']})"
        )
        _check_state("after streaming writeInterfResult recovery")

        rec = _read_saved_weight(good)
        assert rec["totalweight"].shape == warm_sw["totalweight"].shape == (10000,)
        np.testing.assert_allclose(
            rec["totalweight"], warm_sw["totalweight"], rtol=1e-12, atol=1e-14
        )
        assert "interf_0_1" in rec
        np.testing.assert_allclose(
            rec["interf_0_1"], warm_sw["interf_0_1"], rtol=1e-12, atol=1e-14
        )
    finally:
        monkeypatch.delenv(FAIL_WRITE_INTERF_ENV, raising=False)
        ana.release()
        snap = ctpwa.analysis._alloc_ledger()
        assert (snap["live_count"], snap["live_bytes"]) == (0, 0), (
            f"release() 后仍有存活设备分配: live_count={snap['live_count']} "
            f"live_bytes={snap['live_bytes']}"
        )
        ctpwa.analysis._alloc_ledger(True)


# ---------------------------------------------------------------------------
# 7) Phase 2C 复审加固：全量写出缓冲入计划 / 实测峰值 / legacy window helper
# ---------------------------------------------------------------------------
def _ledger_rows(ana) -> dict:
    ledger = ana._memory_ledger()
    rows = {}
    for r in ledger["rows"]:
        key = (r["device"], r["region"])
        assert key not in rows, f"duplicate ledger row {key}"
        rows[key] = r
    assert ledger["verified"] is True
    return rows


def _write_needs_upcast(plan) -> bool:
    # 原生 float .so（complex_bytes=8）不需要 float2→double 上转；double .so 的
    # hybrid/auto/float 档（floatAmps=True）需要。
    return bool(plan["resolved"]["floatAmps"]) and int(
        ctpwa.build_info()["complex_bytes"]
    ) != 8


def _assert_output_full_plan_fields(plan, n_partials: int):
    """Independent re-derivation of the plan's output_* fields (per GPU)."""
    n_amp = plan["nAmplitudes"]
    n_polar = plan["nPolar"]
    npairs_max = n_partials * (n_partials - 1) // 2
    upcast = _write_needs_upcast(plan)
    exp_misc = n_partials * 8 + npairs_max * 4 + n_amp * 32 + 80
    for g, gpu in enumerate(plan["perGpu"]):
        ev_row = plan["eventLayout"]["events"][g]
        n_phsp = ev_row[0]
        n_total = sum(ev_row)  # phsp + data + bkg（EventData.momenta 全样本）
        assert gpu["outputParticles"] == plan["nConfigParticles"]
        assert gpu["outputResultFinalBytes"] == n_phsp * 8
        assert gpu["outputResultPartialBytes"] == n_phsp * n_partials * 8
        # 四动量事件数 = 全部样本；粒子数 = config Particles 全量（非 cas n_particles）。
        assert gpu["outputMomentaBytes"] == n_total * plan["nConfigParticles"] * 32
        assert gpu["outputInterfTotalBytes"] == n_phsp * 8
        assert gpu["outputInterfPartialBytes"] == n_phsp * n_partials * 8
        assert gpu["outputInterfPairsBytes"] == n_phsp * npairs_max * 8
        assert gpu["outputInterfUpcastBytes"] == (
            n_phsp * n_polar * n_amp * 16 if upcast else 0
        )
        assert gpu["outputMiscBytes"] == exp_misc
        result_full = (
            gpu["outputResultFinalBytes"]
            + gpu["outputResultPartialBytes"]
            + gpu["outputMomentaBytes"]
        )
        interf_full = (
            gpu["outputInterfTotalBytes"]
            + gpu["outputInterfPartialBytes"]
            + gpu["outputInterfPairsBytes"]
            + gpu["outputInterfUpcastBytes"]
        )
        assert gpu["outputFullBytes"] == max(result_full, interf_full) + exp_misc
        regs = {r["name"]: r for r in gpu["regions"]}
        assert regs["output_full"]["bytes"] == gpu["outputFullBytes"]
        assert regs["output_full"]["exact"] is False
    return exp_misc, npairs_max, upcast


def _write_result_misc_actual(n_partials: int, n_amp: int) -> int:
    # writeResultObservedMiscBytes(has_waves=false, n_partials, n_amp):
    # d_nSLvectors(4*npart) + d_total_integral(8) + 2x extended torch vector(16*n_amp*2).
    return max(1, n_partials) * 4 + 8 + 2 * max(0, n_amp) * 16


def _write_interf_misc_actual(n_partials: int, n_pairs: int, n_amp: int) -> int:
    # writeInterfObservedMiscBytes: d_nsl(4*npart) + d_pair_list(4*npairs) +
    # d_total_integral(8) + 2x extended torch vector.
    return (
        max(1, n_partials) * 4
        + max(1, n_pairs) * 4
        + 8
        + 2 * max(0, n_amp) * 16
    )


def test_output_full_peak_matches_plan_eff2_chunked(tmp_path, monkeypatch, dev):
    """eff2 + CTPWA_WR_BATCH=500（N_phsp > chunk）：全量写出缓冲严格按计划分配，
    output_full 峰值 = 计划大缓冲 + 实际 misc，账本 actual <= planned 且 verify。"""
    if not (hasattr(ctpwa.analysis, "_fit_plan") and
            hasattr(ctpwa.analysis, "_memory_ledger")):
        pytest.skip("需要 _fit_plan()/_memory_ledger() 内部诊断绑定")
    monkeypatch.setenv("CTPWA_WR_BATCH", "500")
    monkeypatch.setenv("CTPWA_WR_NO_ERR", "1")
    monkeypatch.setenv("CTPWA_WR_NO_INTEGRALS", "1")
    monkeypatch.delenv(FAIL_WRITE_RESULT_ENV, raising=False)
    monkeypatch.delenv(FAIL_WRITE_INTERF_ENV, raising=False)
    ana = ctpwa.analysis(str(CONFIGS_DIR / f"{CONFIG}.yml"))
    try:
        plan = ana._fit_plan()
        assert plan["writeResultBatchEvents"] == 500
        n_phsp_total = sum(g["nPhsp"] for g in plan["perGpu"])
        assert n_phsp_total > 500, f"need N_phsp > chunk, got {n_phsp_total}"
        n_partials = int(ana.getSLVectors().numel())
        n_amp = plan["nAmplitudes"]
        exp_misc, npairs_max, _ = _assert_output_full_plan_fields(plan, n_partials)
        assert exp_misc == plan["perGpu"][0]["outputMiscBytes"]

        rows0 = _ledger_rows(ana)
        for g in range(plan["nGpus"]):
            assert rows0[(g, "output_full")]["recorded"] is True
            assert rows0[(g, "output_full")]["actual"] == 0, (
                "output_full must be 0 after init (no write yet)"
            )

        p = _params(ana, dev)
        out = tmp_path / "chunked_output_full.root"
        ana.writeResult(p, str(out), 0, [])
        assert out.exists() and out.stat().st_size > 0
        rows = _ledger_rows(ana)
        wr_misc = _write_result_misc_actual(n_partials, n_amp)
        wr_expected = {}
        for g, gpu in enumerate(plan["perGpu"]):
            r = rows[(g, "output_full")]
            assert r["recorded"] is True
            assert r["planned"] == gpu["outputFullBytes"]
            expected = (
                gpu["outputResultFinalBytes"]
                + gpu["outputResultPartialBytes"]
                + gpu["outputMomentaBytes"]
                + wr_misc
            )
            wr_expected[g] = expected
            assert r["actual"] == expected, (
                f"gpu {g}: writeResult output_full actual={r['actual']} expected="
                f"{expected} (big={gpu['outputResultFinalBytes']}+"
                f"{gpu['outputResultPartialBytes']}+{gpu['outputMomentaBytes']}, "
                f"misc={wr_misc})"
            )
            assert r["actual"] <= r["planned"]

        # writeInterfResult resident: d_total/d_partial/d_intf/upcast by plan bytes;
        # peak is the high-water max of the two write paths.
        out2 = tmp_path / "chunked_output_full_interf.root"
        ana.writeInterfResult(p, str(out2), [[0, 1]])
        assert out2.exists() and out2.stat().st_size > 0
        rows2 = _ledger_rows(ana)
        npairs = 1
        assert npairs <= npairs_max
        interf_misc = _write_interf_misc_actual(n_partials, npairs, n_amp)
        for g, gpu in enumerate(plan["perGpu"]):
            r = rows2[(g, "output_full")]
            assert r["recorded"] is True
            assert r["planned"] == gpu["outputFullBytes"]
            interf_expected = (
                gpu["outputInterfTotalBytes"]
                + gpu["outputInterfPartialBytes"]
                + gpu["outputInterfPairsBytes"]
                + gpu["outputInterfUpcastBytes"]
                + interf_misc
            )
            assert r["actual"] == max(wr_expected[g], interf_expected), (
                f"gpu {g}: output_full high-water {r['actual']} != "
                f"max(writeResult={wr_expected[g]}, writeInterf={interf_expected})"
            )
            assert r["actual"] <= r["planned"]
    finally:
        monkeypatch.delenv(FAIL_WRITE_RESULT_ENV, raising=False)
        monkeypatch.delenv(FAIL_WRITE_INTERF_ENV, raising=False)
        ana.release()


def test_output_full_streaming_free_phsp_paths(tmp_path, monkeypatch, dev):
    """free_phsp streaming：writeInterfResult 不分配全量缓冲（output_full 不更新）；
    writeResult 仍分配全量结果+四动量缓冲并按计划字节上报。"""
    if not (hasattr(ctpwa.analysis, "_fit_plan") and
            hasattr(ctpwa.analysis, "_memory_ledger")):
        pytest.skip("需要 _fit_plan()/_memory_ledger() 内部诊断绑定")
    monkeypatch.setenv("CTPWA_WR_NO_ERR", "1")
    monkeypatch.setenv("CTPWA_WR_NO_INTEGRALS", "1")
    monkeypatch.delenv("CTPWA_WR_BATCH", raising=False)
    monkeypatch.delenv(FAIL_WRITE_RESULT_ENV, raising=False)
    monkeypatch.delenv(FAIL_WRITE_INTERF_ENV, raising=False)
    ana = ctpwa.analysis(str(CONFIGS_DIR / f"{FREE_PHSP_CONFIG}.yml"), 0)
    try:
        plan = ana._fit_plan()
        assert plan["streaming"] is True and plan["phspFreed"] is True
        n_partials = int(ana.getSLVectors().numel())
        n_amp = plan["nAmplitudes"]
        _assert_output_full_plan_fields(plan, n_partials)
        p = _params(ana, dev, seed=11)

        rows0 = _ledger_rows(ana)
        for g in range(plan["nGpus"]):
            assert rows0[(g, "output_full")]["actual"] == 0

        # 1) streaming writeInterfResult: only OutputWorkspace chunk + batch_a;
        #    no full-size output buffers -> output_full stays 0.
        interf0 = tmp_path / "free_phsp_interf_only.root"
        ana.writeInterfResult(p, str(interf0), [[0, 1]])
        assert interf0.exists() and interf0.stat().st_size > 0
        rows_i0 = _ledger_rows(ana)
        for g in range(plan["nGpus"]):
            r = rows_i0[(g, "output_full")]
            assert r["recorded"] is True
            assert r["actual"] == 0, (
                "streaming writeInterfResult must not allocate full-size buffers"
            )

        # 2) streaming writeResult: full result + momenta buffers are still
        #    allocated (by plan bytes, momenta = all samples × config particles).
        out = tmp_path / "free_phsp_write_full.root"
        ana.writeResult(p, str(out), 0)
        assert out.exists() and out.stat().st_size > 0
        rows_w = _ledger_rows(ana)
        wr_misc = _write_result_misc_actual(n_partials, n_amp)
        wr_expected = {}
        for g, gpu in enumerate(plan["perGpu"]):
            r = rows_w[(g, "output_full")]
            expected = (
                gpu["outputResultFinalBytes"]
                + gpu["outputResultPartialBytes"]
                + gpu["outputMomentaBytes"]
                + wr_misc
            )
            wr_expected[g] = expected
            assert r["actual"] == expected
            assert r["actual"] <= r["planned"]

        # 3) streaming writeInterfResult after writeResult: high-water unchanged
        #    (no full-size buffers allocated on the streaming path).
        interf1 = tmp_path / "free_phsp_interf_after.root"
        ana.writeInterfResult(p, str(interf1), [[0, 1]])
        assert interf1.exists() and interf1.stat().st_size > 0
        rows_i1 = _ledger_rows(ana)
        for g in range(plan["nGpus"]):
            r = rows_i1[(g, "output_full")]
            assert r["actual"] == wr_expected[g]
            assert r["actual"] <= r["planned"]
    finally:
        monkeypatch.delenv(FAIL_WRITE_RESULT_ENV, raising=False)
        monkeypatch.delenv(FAIL_WRITE_INTERF_ENV, raising=False)
        ana.release()


def test_write_result_compute_failure_is_exception_safe(
    tmp_path, monkeypatch, eff2_write_refs
):
    """ResultBuilder RAII: injected failures (after buffers / in GPU loop /
    before release / before writer) leak nothing and leave state consistent."""
    uproot = pytest.importorskip("uproot")
    refs = eff2_write_refs
    p2 = refs["p2"]
    cpl1 = refs["cpl1"]

    monkeypatch.delenv(FAIL_WRITE_RESULT_ENV, raising=False)
    ana = _fresh_eff2()
    try:
        ana.getNLL(p2)
        ana.getHessian(p2)
        A2 = ana.getPhspTensor().detach().cpu().to(torch.complex128).clone()
        ff2 = ana.getFitFractions(cpl1).detach().cpu().double().clone()
        nll2 = float(ana.getNLL(p2))

        warm = tmp_path / "wr_warm.root"
        # 台账从 warm 之前开启并持续跟踪（不 reset）：warm 建立的持久缓冲计入
        # baseline；失败调用中既有持久缓冲的 free+realloc 净变化为 0，而残留的
        # 临时/部分分配会使 live_count/live_bytes 相对调用前增长。
        ctpwa.analysis._alloc_ledger(True)
        ana.writeResult(p2, str(warm), 0, [], refs["H2_dev"])

        for stage in ("after_buffers", "in_gpu_loop", "before_release", "before_writer"):
            before = ctpwa.analysis._alloc_ledger()
            monkeypatch.setenv(FAIL_WRITE_RESULT_ENV, stage)
            bad = tmp_path / f"wr_fail_{stage}.root"
            with pytest.raises(RuntimeError, match=FAIL_WRITE_RESULT_ENV):
                ana.writeResult(p2, str(bad), 0, [], refs["H2_dev"])
            after = ctpwa.analysis._alloc_ledger()
            assert (after["live_count"], after["live_bytes"]) == (
                before["live_count"], before["live_bytes"]
            ), (
                f"writeResult failure at {stage!r} leaked device allocations "
                f"(live_count/live_bytes {before['live_count']}/"
                f"{before['live_bytes']} -> {after['live_count']}/"
                f"{after['live_bytes']})"
            )
            assert not bad.exists(), f"writeResult failure at {stage!r} left a partial file"
            _assert_state_consistent(
                ana, p2, cpl1, A2, ff2, nll2, f"after writeResult {stage} failure"
            )

        monkeypatch.delenv(FAIL_WRITE_RESULT_ENV)
        before = ctpwa.analysis._alloc_ledger()
        good = tmp_path / "wr_recovered.root"
        ana.writeResult(p2, str(good), 0, [], refs["H2_dev"])
        after = ctpwa.analysis._alloc_ledger()
        assert (after["live_count"], after["live_bytes"]) == (
            before["live_count"], before["live_bytes"]
        ), (
            f"successful writeResult changed live set "
            f"({before['live_count']}/{before['live_bytes']} -> "
            f"{after['live_count']}/{after['live_bytes']})"
        )
        keys = _root_keys(good)
        assert {"legends", "interference_rec", "interference_gen", "integrals"} <= keys
        _assert_state_consistent(ana, p2, cpl1, A2, ff2, nll2, "after writeResult recovery")
    finally:
        monkeypatch.delenv(FAIL_WRITE_RESULT_ENV, raising=False)
        monkeypatch.delenv(FAIL_WRITE_INTERF_ENV, raising=False)
        ana.release()
        snap = ctpwa.analysis._alloc_ledger()
        assert (snap["live_count"], snap["live_bytes"]) == (0, 0), (
            f"release() 后仍有存活设备分配: live_count={snap['live_count']} "
            f"live_bytes={snap['live_bytes']}"
        )
        ctpwa.analysis._alloc_ledger(True)
