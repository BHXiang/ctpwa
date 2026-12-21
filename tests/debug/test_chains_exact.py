"""Constraints.chains_exact (TFPWA chains.inp) 回归测试。

重点覆盖两类曾出过问题的路径：
  1. 多命中复制实例后, 耦合/步参数仍按原始链名分组, trans 约束才能继续折叠;
  2. 同一级联在多个中间态都有共振态选项时, 只输出 chains.inp 写明的组合,
     不能把各槽并集起来做笛卡尔叉乘。
"""

import ctpwa
import pytest
from support.paths import CONFIGS_DIR

CONFIGS = CONFIGS_DIR

pytestmark = pytest.mark.debug_core


def test_chain_exact_preserves_trans_grouping(tmp_path):
    """chains_exact 列出全部链时, 参数布局与未过滤配置逐项一致。

    trans_multi_step 带 [R_rho0, R_rhop, R_rhom] 约束; 精确过滤会把多命中链
    复制成带共振态签名的实例。若分组误用实例名, 三条电荷道会配不上,
    6 个自由参数会退化成 18 个。
    """
    base_path = CONFIGS / "trans_multi_step.yml"
    base = ctpwa.decayinfo(str(base_path))
    chains = base.exactchains()
    assert chains, "trans_multi_step 应能列出完整链串"

    (tmp_path / "chains.inp").write_text("\n".join(chains) + "\n", encoding="utf-8")
    text = base_path.read_text(encoding="utf-8")
    assert "Constraints:\n" in text
    cfg = tmp_path / "chains_exact.yml"
    cfg.write_text(
        text.replace(
            "Constraints:\n",
            'Constraints:\n  chains_exact: "chains.inp"\n',
            1,
        ),
        encoding="utf-8",
    )

    filtered = ctpwa.decayinfo(str(cfg))
    assert filtered.nAmplitudes() == base.nAmplitudes()
    assert filtered.nFreeParams() == base.nFreeParams()
    assert filtered.paramNames() == base.paramNames()


_CROSS_PRODUCT_CONFIG = """Particles:
  Jpsi: {J: 1, P: -1, mass: 3.0969}
  eta:  {J: 0, P: -1, mass: 0.5478}
  pi0:  {J: 0, P: -1, mass: 0.1350}
  pip:  {J: 0, P: -1, mass: 0.1396}
  pim:  {J: 0, P: -1, mass: 0.1396}

Data:
  order: [pip, pim, pi0, eta]
  data: [dat, "./data/test_data.dat"]
  phsp: [dat, "./data/test_phsp.dat"]

DecayChains:
  decay1:
    Jpsi:
      - [eta, R]
    R:
      - [pi0, rho0]
    rho0: [pip, pim]
    intermediates:
      R:
        - [J: 1, P: -1]: [phi1020, phi1680]
      rho0:
        - [J: 1, P: -1]: [rho_a, rho_b]

Constraints:
  chains_exact: "chains.inp"

Resonances:
  phi1020:
    J: 1
    P: -1
    model: BWR
    parameters: [1.0195, 0.0045]
    tex: ["\\\\phi(1020)"]
  phi1680:
    J: 1
    P: -1
    model: BWR
    parameters: [1.66, 0.125]
    tex: ["\\\\phi(1680)"]
  rho_a:
    J: 1
    P: -1
    model: BWR
    parameters: [0.775, 0.149]
    tex: ["\\\\rho(770)"]
  rho_b:
    J: 1
    P: -1
    model: BWR
    parameters: [0.775, 0.149]
    tex: ["\\\\rho(770)"]
"""


def test_chain_exact_subset_no_cartesian_product(tmp_path):
    """两级中间态各有 2 个候选时, 选 2 条链就必须只得到这 2 条。"""
    selected = [
        "[Jpsi->eta+phi1020, phi1020->pi0+rho_a, rho_a->pip+pim]",
        "[Jpsi->eta+phi1680, phi1680->pi0+rho_b, rho_b->pip+pim]",
    ]
    (tmp_path / "chains.inp").write_text("\n".join(selected) + "\n", encoding="utf-8")
    cfg = tmp_path / "cross.yml"
    cfg.write_text(_CROSS_PRODUCT_CONFIG, encoding="utf-8")

    info = ctpwa.decayinfo(str(cfg))
    got = info.exactchains()
    assert len(info.chains()) == 2
    assert len(got) == 2
    assert set(got) == set(selected)
    assert len({chain.name for chain in info.chains()}) == 2, "克隆实例名必须唯一"
