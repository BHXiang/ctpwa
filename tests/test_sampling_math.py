"""M1 Phase 0 (P0.5): sampling / weight math baseline.

Covers:
  * analytic intensity as a Hermitian quadratic form (``getIntensity``):
    I(0)=0, I>=0, I(c v)=|c|^2 I(v), I(i v)=I(v), parallelogram law, theta
    dependence, and state isolation (getIntensity must not change NLL);
  * PhaseSpaceGenerator: flat unweighted dPhi sample and weighted GENBOD
    proposal sample; conservation / mass shell / determinism; the GENBOD weight
    is the acceptance probability (mean weight ~= flat acceptance rate);
  * current ``analysis.generateMC`` semantics:
      - weighted   : flat dPhi candidates + weights == intensity (base_weight == 1);
      - unweighted : flat dPhi candidates accepted with probability I / Imax, equal
        weights (empty weights tensor), accepted I <= max_weight;
  * the planned §3.3.6 / P3.1 contract ``w_eff = base_weight * intensity`` and
    unweighted acceptance proportional to ``base_weight * intensity / max``,
    verified on a deterministic 1-D toy so that dropping a non-flat base weight
    is detectable.  The current weighted implementation discards a non-flat
    proposal weight by construction (it samples flat dPhi first); Phase 3's
    ``PhaseSpaceSource`` must keep it (e.g. TGenPhaseSpace proposal weight).
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import torch

import ctpwa

CONFIGS_DIR = Path(__file__).resolve().parent / "configs"
DATA_DIR = Path(__file__).resolve().parent / "data"


def _unified_params(ana, v, device, theta=None):
    """[Re v, Im v, theta] float64 on the backend device."""
    v = torch.as_tensor(v, dtype=torch.complex128)
    nv, nt = ana.getNVector(), ana.getNFreeTheta()
    assert v.numel() == nv, f"expected {nv} couplings, got {v.numel()}"
    p = torch.zeros(2 * nv + nt, dtype=torch.float64)
    p[:nv] = v.real
    p[nv : 2 * nv] = v.imag
    if nt:
        p[2 * nv :] = (
            ana.getFreeResParams()[0].double() if theta is None else torch.as_tensor(theta)
        )
    return p.to(device)


def _nominal_params(ana, device, seed: int = 7):
    nv, nt = ana.getNVector(), ana.getNFreeTheta()
    p = torch.zeros(2 * nv + nt, dtype=torch.float64)
    p[0] = 1.0
    g = torch.Generator().manual_seed(seed)
    if nv > 1:
        p[1:nv] = torch.rand(nv - 1, generator=g) * 0.4
        p[nv + 1 : 2 * nv] = (torch.rand(nv - 1, generator=g) - 0.5) * 0.4
    if nt:
        p[2 * nv :] = ana.getFreeResParams()[0].double()
    return p.to(device)


def _load_momenta(n_events: int):
    raw = np.loadtxt(DATA_DIR / "test_phsp.dat", dtype=np.float64)
    ev = torch.from_numpy(raw).reshape(-1, 3, 4)[:n_events].clone()
    return ev


def _assert_four_momentum_conservation(events, mother_mass: float, masses, *, atol=1e-8):
    e = events[..., 0]
    p3 = events[..., 1:]
    torch.testing.assert_close(
        e.sum(dim=1), torch.full_like(e.sum(dim=1), mother_mass), atol=atol, rtol=0
    )
    assert p3.sum(dim=1).abs().max().item() < atol, "three-momentum not conserved"
    m2 = e**2 - (p3**2).sum(dim=-1)
    exp = torch.tensor(masses, dtype=torch.float64).pow(2).expand_as(m2)
    torch.testing.assert_close(m2, exp, atol=1e-7, rtol=0)


# ---------------------------------------------------------------------------
# Module-scoped analyses (released at module end)
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def simple_ana():
    ana = ctpwa.analysis(str(CONFIGS_DIR / "simple.yml"), 0)
    yield ana
    ana.release()


@pytest.fixture(scope="module")
def constraints_ana():
    ana = ctpwa.analysis(str(CONFIGS_DIR / "constraints.yml"), 0)
    yield ana
    ana.release()


# ---------------------------------------------------------------------------
# 1) Analytic intensity
# ---------------------------------------------------------------------------
def test_get_intensity_single_wave_analytic_properties(simple_ana, dev):
    """Single-wave intensity: I(0)=0, I>=0, |c|^2 scaling, phase invariance, theta dependence."""
    ana = simple_ana
    assert ana.getNVector() == 1 and ana.getNFreeTheta() == 2
    mom = _load_momenta(64)

    def I(v, theta=None):
        return ana.getIntensity(mom, _unified_params(ana, v, dev, theta=theta))

    z = torch.zeros(1, dtype=torch.complex128)
    v = torch.tensor([0.7 + 0.25j], dtype=torch.complex128)

    I0 = I(z)
    assert I0.shape == (64,)
    assert torch.equal(I0, torch.zeros_like(I0)), "I(v=0) must vanish"
    Iv = I(v)
    assert torch.isfinite(Iv).all() and (Iv >= 0).all()
    assert Iv.min().item() > 0.0, "generic nonzero coupling must give positive intensity"

    # |c|^2 scaling and global phase invariance I(i v) == I(v).
    c = 2.5 - 1.3j
    torch.testing.assert_close(I(c * v), abs(c) ** 2 * Iv, rtol=1e-10, atol=1e-10)
    torch.testing.assert_close(I(1j * v), Iv, rtol=1e-10, atol=1e-10)

    # Theta dependence: shifting mass/width must change the intensity.
    theta0 = ana.getFreeResParams()[0].double().clone()
    theta_shift = theta0.clone()
    theta_shift[0] += 0.05
    I_shift = I(v, theta=theta_shift)
    rel = ((I_shift - Iv).abs() / Iv).max().item()
    assert rel > 1e-3, f"theta shift barely changed intensity (rel max {rel:.3e})"

    # getIntensity must be deterministic and leave the NLL state untouched.
    p_nom = _nominal_params(ana, dev, seed=7)
    nll0 = float(ana.getNLL(p_nom))
    I_again = I(v)
    torch.testing.assert_close(I_again, Iv, rtol=1e-12, atol=1e-12)
    nll1 = float(ana.getNLL(p_nom))
    assert abs(nll1 - nll0) <= 1e-12 * max(1.0, abs(nll0)), (
        f"getIntensity changed NLL: {nll0} -> {nll1}"
    )


def test_get_intensity_two_wave_parallelogram(constraints_ana, dev):
    """Two-wave intensity obeys the Hermitian quadratic-form parallelogram law."""
    ana = constraints_ana
    assert ana.getNVector() == 2 and ana.getNFreeTheta() == 4
    mom = _load_momenta(64)

    def I(v):
        return ana.getIntensity(mom, _unified_params(ana, v, dev))

    v2 = torch.tensor([0.7 + 0.25j, -0.4 + 0.9j], dtype=torch.complex128)
    v3 = torch.tensor([-0.2 - 0.5j, 0.8 + 0.1j], dtype=torch.complex128)
    Iv2, Iv3 = I(v2), I(v3)
    Iplus = I(v2 + v3)
    lhs = Iplus + I(v2 - v3)
    rhs = 2.0 * Iv2 + 2.0 * Iv3
    torch.testing.assert_close(lhs, rhs, rtol=1e-9, atol=1e-9)
    assert torch.isfinite(Iv2).all() and (Iv2 >= 0).all()
    # Cross terms are non-trivial: adding v3 changes the intensity pattern.
    assert not torch.allclose(Iplus, Iv2, rtol=1e-6, atol=1e-6)


# ---------------------------------------------------------------------------
# 2) PhaseSpaceGenerator: flat + weighted GENBOD samples
# ---------------------------------------------------------------------------
def test_phase_space_generator_flat_and_weighted_semantics():
    gen = ctpwa._internal.PhaseSpaceGenerator(str(CONFIGS_DIR / "simple.yml"))
    assert gen.mother() == "Jpsi" and gen.motherMass() == pytest.approx(3.0969)
    assert list(gen.finalStates()) == ["Kp", "Km", "eta"]
    masses = [0.4937, 0.4937, 0.5478]
    assert 0.0 < gen.weightMax() <= 1.0 + 1e-12

    # Flat unweighted dPhi sample (GENBOD accept-reject applied internally).
    ev = gen.generate(500, seed=42)
    assert ev.shape == (500, 3, 4) and ev.dtype == torch.float64 and ev.device.type == "cpu"
    _assert_four_momentum_conservation(ev, 3.0969, masses)
    assert gen.lastTrials() >= 500
    ev_again = gen.generate(500, seed=42)
    assert torch.equal(ev, ev_again), "PhaseSpaceGenerator.generate is not seed-reproducible"

    # Weighted GENBOD proposal sample: weights are the acceptance probability wt.
    evw, w = gen.generateWeighted(500, seed=42)
    assert evw.shape == (500, 3, 4) and w.shape == (500,)
    assert w.dtype == torch.float64 and torch.isfinite(w).all()
    assert (w > 0).all(), "GENBOD weights must be positive"
    assert w.max().item() <= gen.weightMax() * (1.0 + 1e-12)
    _assert_four_momentum_conservation(evw, 3.0969, masses)
    assert gen.lastTrials() == 500
    evw2, w2 = gen.generateWeighted(500, seed=42)
    assert torch.equal(evw, evw2) and torch.equal(w, w2)

    # Acceptance rate of the flat generator ~= mean GENBOD weight.
    # (Both use the same proposal distribution; N=20000 keeps the statistical
    #  difference well below the 0.02 tolerance.)
    n = 20000
    gen.generate(n, seed=123)
    flat_acceptance = n / gen.lastTrials()
    _, w_big = gen.generateWeighted(n, seed=123)
    mean_weight = float(w_big.mean())
    assert abs(flat_acceptance - mean_weight) < 0.02, (
        f"flat acceptance {flat_acceptance:.4f} != mean GENBOD weight {mean_weight:.4f}"
    )


# ---------------------------------------------------------------------------
# 3) generateMC weighted: current semantics = flat candidates x intensity
# ---------------------------------------------------------------------------
def test_generate_mc_weighted_weights_equal_intensity(simple_ana, dev):
    ana = simple_ana
    params = _nominal_params(ana, dev, seed=5)
    n = 200
    res = ana.generateMC(n, params, seed=5, mode="weighted", batch=500)
    ev, w, stats = res["events"], res["weights"], res["stats"]
    assert ev.shape == (n, 3, 4) and ev.dtype == torch.float64
    assert w.shape == (n,) and torch.isfinite(w).all() and (w > 0).all()

    # Weighted mode samples flat dPhi candidates and assigns weight = intensity.
    # (base_weight == 1 in the current implementation; see base_weight stub test.)
    intensity = ana.getIntensity(ev, params)
    torch.testing.assert_close(w, intensity, rtol=1e-12, atol=1e-12)

    assert stats["mode"] == "weighted"
    assert stats["n_flat"] == n and stats["acceptance"] == pytest.approx(1.0)
    assert stats["max_weight"] == pytest.approx(float(w.max()), rel=1e-12)
    assert stats["truncated"] is False
    _assert_four_momentum_conservation(ev, 3.0969, [0.4937, 0.4937, 0.5478])

    # Same seed -> identical weighted sample.
    res2 = ana.generateMC(n, params, seed=5, mode="weighted", batch=500)
    assert torch.equal(res2["events"], ev) and torch.equal(res2["weights"], w)


# ---------------------------------------------------------------------------
# 4) generateMC unweighted: accept/reject with probability I / max_weight
# ---------------------------------------------------------------------------
def test_generate_mc_unweighted_acceptance_semantics(simple_ana, dev):
    ana = simple_ana
    params = _nominal_params(ana, dev, seed=5)
    n = 120
    nll_before = float(ana.getNLL(params))
    res = ana.generateMC(n, params, seed=3, mode="unweighted", batch=2000)
    ev, w, stats = res["events"], res["weights"], res["stats"]
    assert ev.shape == (n, 3, 4)
    assert w.numel() == 0, "unweighted mode must not return weights"
    assert stats["mode"] == "unweighted" and stats["n_requested"] == n
    assert stats["n_events"] == n and stats["n_accepted"] == n
    assert stats["truncated"] is False
    assert stats["n_flat"] >= n
    assert stats["acceptance"] == pytest.approx(n / stats["n_flat"], rel=1e-12)
    assert stats["max_weight"] > 0.0 and math.isfinite(stats["max_weight"])

    # All accepted candidates must satisfy u*Imax < I (necessary condition: I <= Imax).
    intensity = ana.getIntensity(ev, params)
    assert float(intensity.max()) <= stats["max_weight"] * (1.0 + 1e-9)
    _assert_four_momentum_conservation(ev, 3.0969, [0.4937, 0.4937, 0.5478])

    # Same seed is reproducible.
    res2 = ana.generateMC(n, params, seed=3, mode="unweighted", batch=2000)
    assert torch.equal(res2["events"], ev)
    assert res2["stats"]["max_weight"] == stats["max_weight"]

    nll_after = float(ana.getNLL(params))
    assert abs(nll_after - nll_before) <= 1e-12 * max(1.0, abs(nll_before)), (
        "generateMC disturbed the NLL state"
    )


# ---------------------------------------------------------------------------
# 5) Planned §3.3.6 weight contract: w_eff = base_weight * intensity (stub)
# ---------------------------------------------------------------------------
def _effective_weight(base_weights, intensity):
    """Planned Phase 3 contract: weighted sample weight = base_weight * intensity."""
    return base_weights * intensity


def _acceptance_prob(base_weights, intensity, max_weight):
    """Planned Phase 3 contract: unweighted acceptance ∝ base_weight * intensity / max."""
    return base_weights * intensity / max_weight


def test_base_weight_times_intensity_semantics_stub():
    """Deterministic toy: non-flat base weights must multiply intensity in both modes.

    Toy on x ~ Uniform[0,1):
        base weight b(x) = 1 + x     (analogous to a non-flat proposal weight,
                                      e.g. TGenPhaseSpace phase-space weight)
        intensity   f(x) = 1 + 2x
    Target density ∝ b f => E[x] = integral(x b f) / integral(b f) = 12/19.
    Dropping b would instead target integral(x f)/integral(f) = 7/12 ~= 0.5833,
    which differs from 12/19 ~= 0.6316 by ~0.048 -> the test detects omission.
    """
    n = 20000
    g = torch.Generator().manual_seed(0)
    x = torch.rand(n, generator=g, dtype=torch.float64)
    b = 1.0 + x
    f = 1.0 + 2.0 * x

    w_eff = _effective_weight(b, f)
    torch.testing.assert_close(w_eff, b * f, rtol=0, atol=0)
    torch.testing.assert_close(
        _acceptance_prob(b, f, 6.0), b * f / 6.0, rtol=0, atol=0
    )
    # Current weighted generateMC samples flat dPhi (b == 1) -> w == f.
    torch.testing.assert_close(_effective_weight(torch.ones_like(b), f), f, rtol=0, atol=0)

    target = 12.0 / 19.0          # E[x] under density ∝ b*f
    dropped_base_target = 7.0 / 12.0  # E[x] if b were dropped
    assert abs(target - dropped_base_target) > 0.04

    # weighted mode: weights = b*f (base weight preserved).
    weighted_mean = float((x * w_eff).sum() / w_eff.sum())
    assert abs(weighted_mean - target) < 0.02, (
        f"weighted mean {weighted_mean:.4f} != target {target:.4f}; "
        f"dropping base weight would give {dropped_base_target:.4f}"
    )
    assert abs(weighted_mean - dropped_base_target) > 0.02

    # unweighted mode: accept with probability b*f / max(b*f), equal weights.
    # Analytic maximum of b(x)f(x) = (1+x)(1+2x) on [0,1] is 6 at x=1; using
    # the analytic bound (rather than the sample max) mirrors a known Imax.
    max_w = 6.0
    assert float(w_eff.max()) <= max_w
    assert float(w_eff.max()) > 0.99 * max_w
    u = torch.rand(n, generator=g, dtype=torch.float64)
    keep = u * max_w < w_eff
    acc_rate = float(keep.double().mean())
    expected_rate = 19.0 / 36.0  # E[b*f] / 6
    assert acc_rate == pytest.approx(expected_rate, abs=0.02)
    accepted_mean = float(x[keep].mean())
    assert abs(accepted_mean - target) < 0.02, (
        f"accepted mean {accepted_mean:.4f} != target {target:.4f}; "
        f"dropping base weight in acceptance would give {dropped_base_target:.4f}"
    )
    assert abs(accepted_mean - dropped_base_target) > 0.02

    # Link to the real generator: weighted GENBOD samples carry a non-trivial
    # base-weight-like weight (<= weightMax, non-constant), which the current
    # flat-candidate generateMC(weighted) does NOT preserve (base_weight == 1).
    gen = ctpwa._internal.PhaseSpaceGenerator(str(CONFIGS_DIR / "simple.yml"))
    _, genbod_w = gen.generateWeighted(1000, seed=7)
    assert (genbod_w > 0).all()
    assert float(genbod_w.min()) < 0.5 * float(genbod_w.max()), (
        "GENBOD proposal weight should be non-constant; it is the base weight "
        "that Phase 3's PhaseSpaceSource must carry explicitly"
    )
