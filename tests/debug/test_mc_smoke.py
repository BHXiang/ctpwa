"""L1 debug 层：DIYMC 相空间产生器（native GENBOD）最小合同。

层：debug（extended）。抓的 bug：metadata/weightMax 错、四动量不守恒或质量壳
漂移、两体退化权重不为 1、DAT 往返丢精度、阈值/母粒子校验缺失、seed 不可复现。
环境：CPU 即可（PhaseSpaceGenerator 本身在 CPU 生成，不需要 GPU/analysis）。
"""

import numpy as np
import pytest
import torch

import ctpwa
from support.paths import CONFIGS_DIR

pytestmark = pytest.mark.internal

M_JPSI = 3.0969
M_K = 0.4937
M_ETA = 0.5478


def _gen(config="simple.yml", mother=""):
    return ctpwa._internal.PhaseSpaceGenerator(str(CONFIGS_DIR / config), mother)


def test_metadata():
    gen = _gen()
    assert gen.mother() == "Jpsi"
    assert list(gen.finalStates()) == ["Kp", "Km", "eta"]
    assert gen.nFinal() == 3
    assert abs(gen.motherMass() - M_JPSI) < 1e-12
    # J/psi -> K K eta, 3-body GENBOD fWtMax (matches ROOT's GetWtMax)
    assert abs(gen.weightMax() - 0.6393028545698538) < 1e-12


def test_conservation_and_mass_shell():
    gen = _gen()
    ev = gen.generate(5000, seed=42)
    assert ev.shape == (5000, 3, 4)
    assert ev.dtype == torch.float64
    assert ev.device.type == "cpu"

    E = ev[..., 0]
    p = ev[..., 1:]
    total_E = E.sum(dim=1)
    total_p = p.sum(dim=1)

    torch.testing.assert_close(
        total_E, torch.full_like(total_E, M_JPSI), atol=1e-9, rtol=0
    )
    assert total_p.abs().max().item() < 1e-9

    masses = torch.tensor([M_K, M_K, M_ETA], dtype=torch.float64)
    m2 = E**2 - (p**2).sum(dim=-1)
    expected = (masses**2).expand_as(m2)
    torch.testing.assert_close(m2, expected, atol=1e-8, rtol=0)


def test_seed_reproducibility():
    gen = _gen()
    a = gen.generate(200, seed=7)
    b = gen.generate(200, seed=7)
    c = gen.generate(200, seed=8)
    assert torch.equal(a, b), "same seed must reproduce identical events"
    assert not torch.equal(a, c), "different seed should differ"


def test_two_body_weight_is_one(tmp_path):
    """GENBOD degenerates to the exact two-body decay; wt == 1."""
    cfg = tmp_path / "two_body.yml"
    cfg.write_text(
        """
Particles:
  X: {J: 1, P: -1, mass: 1.5}
  K1: {J: 0, P: -1, mass: 0.4937}
  K2: {J: 0, P: -1, mass: 0.4937}
Data:
  order: [K1, K2]
"""
    )
    gen = ctpwa._internal.PhaseSpaceGenerator(str(cfg), "X")
    ev, w = gen.generateWeighted(100, seed=3)
    assert ev.shape == (100, 2, 4)
    assert torch.allclose(w, torch.ones_like(w), atol=0, rtol=0)

    total_E = ev[..., 0].sum(dim=1)
    total_p = ev[..., 1:].sum(dim=1)
    torch.testing.assert_close(
        total_E, torch.full_like(total_E, 1.5), atol=1e-12, rtol=0
    )
    assert total_p.abs().max().item() < 1e-12

    # back-to-back and equal momentum magnitude
    assert torch.allclose(ev[:, 0, 1:], -ev[:, 1, 1:], atol=1e-12)


def test_dat_roundtrip(tmp_path):
    gen = _gen()
    ev = gen.generate(10, seed=5)
    path = tmp_path / "flat.dat"
    gen.write(ev, str(path))

    raw = np.loadtxt(path)
    assert raw.shape == (10 * 3, 4)
    back = torch.from_numpy(raw.reshape(10, 3, 4))
    torch.testing.assert_close(back, ev, atol=1e-15, rtol=0)


def test_threshold_error(tmp_path):
    cfg = tmp_path / "bad.yml"
    cfg.write_text(
        """
Particles:
  X: {J: 1, P: -1, mass: 0.9}
  A: {J: 0, P: -1, mass: 0.4937}
  B: {J: 0, P: -1, mass: 0.4937}
Data:
  order: [A, B]
"""
    )
    with pytest.raises(RuntimeError, match="below the final-state threshold"):
        ctpwa._internal.PhaseSpaceGenerator(str(cfg), "X")


def test_mother_in_final_states_error(tmp_path):
    cfg = tmp_path / "bad2.yml"
    cfg.write_text(
        """
Particles:
  X: {J: 1, P: -1, mass: 2.0}
  A: {J: 0, P: -1, mass: 0.4}
Data:
  order: [X, A]
"""
    )
    with pytest.raises(RuntimeError, match="appears in Data.order"):
        ctpwa._internal.PhaseSpaceGenerator(str(cfg), "X")
