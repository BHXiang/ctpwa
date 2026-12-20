"""功能层（functional）：DIYMC 相空间生成器（native GENBOD）的生成器合同。

覆盖：
  * 4/5 体 GENBOD 的四动量守恒与质量壳（``test_multibody_conservation``）；
  * ``setMotherMass`` 改变 mother 质量与 fWtMax，后续生成跟随新质量；
  * 接受-拒绝后 3 体 Dalitz 内区密度平坦（200k 采样，chi2/ndf 判据）；
  * ROOT 写出（纯 Python/uproot 可读回的四动量分支）；
  * DAT 输出拒绝权重（明确报错，不静默丢权重）。

生成器只解析 config（Particles / Data.order / DecayChains）并在 CPU 生成四动量，
不需要 CUDA。最小 smoke（metadata、2 体权重、阈值/母粒子错误、DAT roundtrip、seed）
在 ``tests/debug/test_mc_smoke.py``；统计性 Dalitz 平坦性检查留在本文件。

所需环境：CPU 即可（与后端构建无关）；临时配置写 ``tmp_path``。
使用 ``ctpwa._internal.PhaseSpaceGenerator`` → 标 ``internal``。
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

import ctpwa
from support.configs import write_config
from support.paths import CONFIGS_DIR

pytestmark = pytest.mark.internal


def _gen(config="simple.yml", mother=""):
    return ctpwa._internal.PhaseSpaceGenerator(str(CONFIGS_DIR / config), mother)


@pytest.mark.parametrize("n_final", [4, 5])
def test_multibody_conservation(tmp_path, n_final):
    """GENBOD must work beyond 3 bodies (4/5-body conservation + mass shell)."""
    mass_mother = 3.686
    masses = [0.1396] * (n_final - 1) + [0.5478]
    names = [f"P{i}" for i in range(n_final)]
    particles = "\n".join(
        f"  {nm}: {{J: 0, P: -1, mass: {m}}}" for nm, m in zip(names, masses)
    )
    cfg = write_config(
        tmp_path / f"n{n_final}.yml",
        f"""
Particles:
  X: {{J: 1, P: -1, mass: {mass_mother}}}
{particles}
Data:
  order: [{', '.join(names)}]
""",
    )
    gen = ctpwa._internal.PhaseSpaceGenerator(str(cfg), "X")
    ev = gen.generate(2000, seed=13)
    assert ev.shape == (2000, n_final, 4)

    E = ev[..., 0]
    p = ev[..., 1:]
    total_E = E.sum(dim=1)
    torch.testing.assert_close(
        total_E, torch.full_like(total_E, mass_mother), atol=1e-9, rtol=0
    )
    assert p.sum(dim=1).abs().max().item() < 1e-9

    m2 = E**2 - (p**2).sum(dim=-1)
    expected = (torch.tensor(masses, dtype=torch.float64) ** 2).expand_as(m2)
    torch.testing.assert_close(m2, expected, atol=1e-8, rtol=0)


def test_set_mother_mass():
    gen = _gen()
    old_wmax = gen.weightMax()
    gen.setMotherMass(3.2)
    assert gen.motherMass() == 3.2
    assert gen.weightMax() != old_wmax
    ev = gen.generate(200, seed=2)
    total_E = ev[..., 0].sum(dim=1)
    torch.testing.assert_close(
        total_E, torch.full_like(total_E, 3.2), atol=1e-9, rtol=0
    )


@pytest.mark.statistical
def test_flat_dalitz_inner_region():
    """After wt rejection the 3-body Dalitz density must be flat.

    We use a central square that is fully inside the physical region for
    J/psi -> K+ K- eta (checked analytically: all three pair masses stay
    between their thresholds and M - m_other).
    """
    gen = _gen()
    ev = gen.generate(200_000, seed=11)
    E = ev[..., 0]
    p = ev[..., 1:]

    def pair_m2(i, j):
        s = ev[:, i, :] + ev[:, j, :]
        return s[:, 0] ** 2 - s[:, 1] ** 2 - s[:, 2] ** 2 - s[:, 3] ** 2

    m2_12 = pair_m2(0, 1).numpy()  # K+ K-
    m2_23 = pair_m2(1, 2).numpy()  # K- eta

    # Central square in (m^2_12, m^2_23): m_12, m_23 in [1.5, 1.8] GeV.
    # In m^2 coordinates the Dalitz boundary is linear, so checking the four
    # corners (all physical for J/psi -> K K eta) makes the whole square safe.
    lo, hi = 1.5**2, 1.8**2
    sel = (m2_12 > lo) & (m2_12 < hi) & (m2_23 > lo) & (m2_23 < hi)
    n_sel = int(sel.sum())
    assert n_sel > 2000, f"too few events in the test region: {n_sel}"

    counts, _, _ = np.histogram2d(
        m2_12[sel], m2_23[sel], bins=[10, 10], range=[[lo, hi], [lo, hi]]
    )
    mean = counts.mean()
    chi2 = float(((counts - mean) ** 2 / mean).sum())
    ndf = counts.size - 1
    assert chi2 / ndf < 2.0, f"Dalitz chi2/ndf={chi2/ndf:.2f} (n={n_sel})"


def test_root_write_exists(tmp_path):
    gen = _gen()
    ev = gen.generate(10, seed=6)
    path = tmp_path / "flat.root"
    gen.write(ev, str(path))
    assert path.exists() and path.stat().st_size > 0

    # Read back with uproot if available: branch names and TLorentzVector
    # contents must match the written events (the ctpwa reader uses the same
    # SetBranchAddress(&TLorentzVector*) convention).
    uproot = pytest.importorskip("uproot")
    with uproot.open(str(path)) as f:
        tree = f["mc"]
        assert tree.num_entries == 10
        assert {"Kp", "Km", "eta"} <= set(tree.keys())
        for a, name in enumerate(["Kp", "Km", "eta"]):
            arr = tree[name].array()
            back = np.stack(
                [
                    np.asarray(arr["fE"], dtype=np.float64),
                    np.asarray(arr["fP"]["fX"], dtype=np.float64),
                    np.asarray(arr["fP"]["fY"], dtype=np.float64),
                    np.asarray(arr["fP"]["fZ"], dtype=np.float64),
                ],
                axis=1,
            )
            np.testing.assert_allclose(back, ev[:, a, :].numpy(), atol=1e-12, rtol=0)


def test_dat_rejects_weights(tmp_path):
    gen = _gen()
    ev = gen.generate(5, seed=1)
    w = torch.ones(5, dtype=torch.float64)
    with pytest.raises(RuntimeError, match="DAT output does not support"):
        gen.write(ev, str(tmp_path / "x.dat"), weights=w)
