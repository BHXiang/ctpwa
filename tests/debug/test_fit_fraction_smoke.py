"""L1 debug 层：getFitFractions / getEfficiency 最小 smoke（eff/eff2）。

层：debug（debug_core）。抓的 bug：接口在 CPU 后端不可用/抛错、返回形状/dtype
错、份额不闭合（分母总和不归一）、效率中心偏离 1（phsp 与 phsp_truth 同文件时
必须 ≡ 1）、误差列非有限。
环境：后端通用（``dev`` fixture；config=eff/eff2 均 phsp≡phsp_truth）。
时间目标 ≤5s（分析构造由 shared fixture 复用）。
"""

import pytest
import torch

import ctpwa
from support.asserts import assert_all, assert_finite
from support.params import coupling_from_params, make_params

pytestmark = pytest.mark.debug_core

FF_CONFIGS = ["eff", "eff2"]


def _ctx(config_key: str, ana) -> dict:
    return {
        "backend": ctpwa.backend(),
        "config": config_key,
        "nVector": ana.getNVector(),
        "nTheta": ana.getNFreeTheta(),
    }


def _coupling(ana, dev):
    params = make_params(ana, dev)
    return params, coupling_from_params(ana, params, dev)


@pytest.mark.parametrize("config_key", FF_CONFIGS)
def test_fit_fraction_closure_smoke(fresh_analysis, dev, config_key):
    """getFitFractions 返回 [nWave, 2] float64；份额有限、非负且总闭合为 1。"""
    ana = fresh_analysis(config_key)
    ctx = _ctx(config_key, ana)
    _, cpl = _coupling(ana, dev)
    ff = ana.getFitFractions(cpl)

    n = ana.getNVector()
    assert ff.dtype == torch.float64, f"ff dtype={ff.dtype}, 期望 float64; {ctx}"
    assert tuple(ff.shape) == (n, 2), (
        f"ff shape={tuple(ff.shape)}, 期望 ({n}, 2); {ctx}"
    )
    assert_finite(ff, name="fit fractions", context=ctx)
    center = ff[:, 0].detach().cpu().double()
    error = ff[:, 1].detach().cpu().double()
    assert_all(
        bool((center >= -1e-12).all()),
        msg=f"份额出现负值: min={float(center.min()):.3e}",
        context=ctx,
    )
    assert_all(
        bool((error >= 0).all()),
        msg=f"份额误差列出现负值: min={float(error.min()):.3e}",
        context=ctx,
    )
    total = float(center.sum())
    assert_all(
        abs(total - 1.0) < 1e-5,
        msg=f"份额不闭合: sum={total:.12g} (|sum-1|={abs(total - 1.0):.3e})",
        context={**ctx, "center": center.tolist()},
    )


@pytest.mark.parametrize("config_key", FF_CONFIGS)
def test_efficiency_center_is_one_smoke(fresh_analysis, dev, config_key):
    """phsp 与 phsp_truth 同文件时：getEfficiency 返回 [nWave, 2]，中心 ≡ 1。"""
    ana = fresh_analysis(config_key)
    ctx = _ctx(config_key, ana)
    _, cpl = _coupling(ana, dev)
    eff = ana.getEfficiency(cpl)

    n = ana.getNVector()
    assert eff.dtype == torch.float64, f"eff dtype={eff.dtype}, 期望 float64; {ctx}"
    assert tuple(eff.shape) == (n, 2), (
        f"eff shape={tuple(eff.shape)}, 期望 ({n}, 2); {ctx}"
    )
    assert_finite(eff, name="efficiency", context=ctx)
    center = eff[:, 0].detach().cpu().double()
    error = eff[:, 1].detach().cpu().double()
    max_dev = float((center - 1.0).abs().max())
    assert_all(
        max_dev < 1e-4,
        msg=f"同文件效率中心未归一为 1: center={center.tolist()}, max|ε-1|={max_dev:.3e}",
        context=ctx,
    )
    assert_all(
        bool((error > 0).all()) and bool((error < 0.5).all()),
        msg=f"效率误差列异常（应 0<err<0.5）: error={error.tolist()}",
        context=ctx,
    )
