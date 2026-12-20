"""L1 debug 层：CPU 后端最小构造 / NLL 有限 / golden / 逐位复现 smoke。

层：debug（debug_core，cpu_only）。抓的 bug：CPU 后端构造失败、NLL 出 NaN 或
落到 1e30 哨兵、golden 数值漂移、同输入重复求值不逐位一致（累加顺序/状态残留）、
Hessian 重复调用不一致。
环境：CPU 后端构建（``CTPWA_DEVICE=cpu``）。

与 functional/test_cpu_determinism.py 的分工：OMP 线程子进程 / 全量 config 的
NLL 标度不变性 / Hessian golden 等 8 个旧函数在 L2；这里只保留秒级入口。
"""

import math

import pytest
import torch

import ctpwa
from support.golden import load_golden
from support.params import make_params

pytestmark = [pytest.mark.debug_core, pytest.mark.cpu_only]

CPU = torch.device("cpu")

# 最小覆盖：simple（BWR + 单分波，用于 golden/bitwise）+ flatte（非线性线形）。
SMOKE_CONFIGS = ["simple", "flatte"]


def _ctx(ana, key: str) -> str:
    return (
        f"config={key}, backend={ctpwa.backend()}, "
        f"nVector={ana.getNVector()}, nTheta={ana.getNFreeTheta()}"
    )


@pytest.mark.parametrize("key", SMOKE_CONFIGS)
def test_nll_finite_smoke(make_analysis, key):
    """config 能构造，且 NLL 是有限值（不是 NaN / 1e30 哨兵）。"""
    ana = make_analysis(key)
    p = make_params(ana, CPU)
    nll = ana.getNLL(p).item()
    assert math.isfinite(nll), f"{_ctx(ana, key)}: NLL={nll!r} 不是有限值"
    assert abs(nll) < 1e11, f"{_ctx(ana, key)}: NLL={nll!r} 落到 NaN 哨兵 (1e30)"


def test_simple_nll_matches_golden_smoke(make_analysis):
    """simple 的 v[1:] 为空 → 参数与 RNG 无关，可与 golden 直接比。"""
    ana = make_analysis("simple")
    want = load_golden("nll_simple.txt")
    got = ana.getNLL(make_params(ana, CPU)).item()
    rel = abs(got - want) / abs(want)
    assert rel < 1e-6, (
        f"golden 偏差: golden={want:.12f}, got={got:.12f}, rel={rel:.3e} "
        f"({_ctx(ana, 'simple')})"
    )


@pytest.mark.parametrize("key", SMOKE_CONFIGS)
def test_nll_bitwise_repeatable_smoke(make_analysis, key):
    """同输入重复求值必须逐位一致（NLL 累加单次有序）。"""
    ana = make_analysis(key)
    p = make_params(ana, CPU)
    a = ana.getNLL(p).item()
    b = ana.getNLL(p).item()
    assert a == b, f"{_ctx(ana, key)}: NLL 不逐位一致: {a!r} != {b!r}"


def test_hessian_bitwise_repeatable_smoke(make_analysis):
    """Hessian 重复调用必须逐位一致（防缓冲复用/状态残留）。"""
    ana = make_analysis("simple")
    p = make_params(ana, CPU)
    H1 = ana.getHessian(p)
    H2 = ana.getHessian(p)
    assert torch.equal(H1, H2), (
        f"{_ctx(ana, 'simple')}: Hessian 重复调用不是逐位一致; "
        f"shape={tuple(H1.shape)}, max|Δ|={(H1 - H2).abs().max().item():.3e}"
    )
