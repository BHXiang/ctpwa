"""L1 debug 层：两个 analysis 交替使用/写出后状态不串（合并隔离 + 写出状态）。

层：debug（extended）。抓的 bug：NLL/Hessian/输出 workspace 曾是函数内 static
（进程级单例），两个 analysis 同时活着时共享缓冲导致尺寸/设备错配；流式写出按
chunk 改 events_offsets_/amp_offsets_ 且不恢复，导致 writeResult 后 getNLL 用错
offset。
环境：CPU 构建即可（用 ``fresh_analysis`` 每个用例新建并 release；输出进
``tmp_path``，不写仓库）。

来源合并：tests/test_workspace_isolation.py（3 例）+ tests/test_write_leaves_state.py
（3 例），保留原测试函数名。
"""

import math

import pytest
import torch

import ctpwa
from support.asserts import assert_close
from support.params import make_params
from support.paths import CONFIGS_DIR


def _ctx(name: str, ana) -> str:
    return (
        f"config={name}, backend={ctpwa.backend()}, "
        f"nVector={ana.getNVector()}, nTheta={ana.getNFreeTheta()}"
    )


def _nll(ana, p) -> float:
    value = ana.getNLL(p.detach())
    return float(value.item())


def _hess(ana, p) -> torch.Tensor:
    return ana.getHessian(p.detach()).cpu().double()


# ============================================================
# 1) 工作区隔离：A → B（把 B 的缓冲用脏）→ A，两次必须一致
# ============================================================

@pytest.mark.parametrize("pair", [
    ("simple", "with_trans"),
    ("with_trans", "baryon_cp"),
    ("flatte", "simple"),
])
def test_interleaved_analyses_do_not_interfere(pair, fresh_analysis, dev):
    a_name, b_name = pair
    a_cfg = CONFIGS_DIR / f"{a_name}.yml"
    b_cfg = CONFIGS_DIR / f"{b_name}.yml"
    assert a_cfg.exists(), f"缺少测试配置 {a_cfg}"
    assert b_cfg.exists(), f"缺少测试配置 {b_cfg}"

    ana_a = fresh_analysis(a_name)
    ana_b = fresh_analysis(b_name)
    pa, pb = make_params(ana_a, dev), make_params(ana_b, dev)

    # A 第一次
    nll_a1 = _nll(ana_a, pa)
    hess_a1 = _hess(ana_a, pa)

    # B 用一遍（把另一套缓冲也用起来）
    _nll(ana_b, pb)
    _hess(ana_b, pb)

    # A 第二次：必须与第一次一致
    nll_a2 = _nll(ana_a, pa)
    hess_a2 = _hess(ana_a, pa)

    ctx = f"backend={ctpwa.backend()}, pair=({a_name},{b_name})"
    assert math.isfinite(nll_a1), f"A 的 NLL 非有限: {nll_a1!r}; {ctx}"
    assert_close(
        nll_a2, nll_a1, rtol=1e-12, atol=1e-12,
        name=f"{a_name} NLL before/after {b_name}",
        context={"backend": ctpwa.backend(), "pair": pair},
    )
    assert_close(
        hess_a2, hess_a1, rtol=1e-10, atol=1e-10,
        name=f"{a_name} Hessian before/after {b_name}",
        context={
            "backend": ctpwa.backend(),
            "pair": pair,
            "shape": tuple(hess_a1.shape),
        },
    )


# ============================================================
# 2) 写出不改状态：先算 NLL/Hessian → writeResult → 再算，必须一致
# ============================================================

@pytest.mark.parametrize("name", ["simple", "with_trans", "free_phsp"])
def test_write_result_does_not_disturb_nll(name, tmp_path, fresh_analysis, dev):
    cfg = CONFIGS_DIR / f"{name}.yml"
    assert cfg.exists(), f"缺少测试配置 {cfg}"
    ana = fresh_analysis(name)
    p = make_params(ana, dev)

    nll0 = _nll(ana, p)
    hess0 = _hess(ana, p)

    outf = tmp_path / f"{name}.root"
    ana.writeResult(p.detach(), str(outf))
    assert outf.exists() and outf.stat().st_size > 0, f"writeResult 未产生有效文件: {outf}"

    nll1 = _nll(ana, p)
    hess1 = _hess(ana, p)

    assert math.isfinite(nll0), f"{name}: 基准 NLL 非有限: {nll0!r}; {_ctx(name, ana)}"
    assert_close(
        nll1, nll0, rtol=1e-12, atol=1e-12,
        name=f"{name} NLL after writeResult",
        context={"backend": ctpwa.backend(), "config": name, "output": str(outf)},
    )
    assert_close(
        hess1, hess0, rtol=1e-10, atol=1e-10,
        name=f"{name} Hessian after writeResult",
        context={
            "backend": ctpwa.backend(),
            "config": name,
            "shape": tuple(hess0.shape),
            "output": str(outf),
        },
    )
