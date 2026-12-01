"""工作区隔离：两个 analysis 交替使用不得互相影响。

方案 §4.4 的验收条件之一。背景：NLL 的持久缓冲曾经是 `NLLFunction` 里的函数内
`static`（进程级单例），两个 analysis 同时活着时会共享同一批设备缓冲——尺寸与设备
都对不上。现在 NLL / Hessian / 输出三套 workspace 都挂在 analysis 上，这个用例钉住它。

做法：A 算一次 → B 算一遍（把 B 的缓冲都"用脏"）→ A 再算一次，两次必须一致。
"""
import io
import contextlib
from pathlib import Path

import pytest
import torch

import ctpwa

CONFIGS = Path(__file__).resolve().parent / "configs"


def _params(ana):
    dev = torch.device("cuda:0") if ctpwa.backend() == "cuda" else torch.device("cpu")
    nv, nt = ana.getNVector(), ana.getNFreeTheta()
    p = torch.zeros(2 * nv + nt, dtype=torch.float64)
    p[0] = 1.0
    g = torch.Generator().manual_seed(1234)
    if nv > 1:
        p[1:nv] = torch.rand(nv - 1, generator=g) * 0.4
        p[nv + 1:2 * nv] = (torch.rand(nv - 1, generator=g) - 0.5) * 0.4
    if nt:
        p[2 * nv:] = ana.getFreeResParams()[0].to(torch.float64)
    return p.to(dev)


def _nll(ana, p):
    with contextlib.redirect_stdout(io.StringIO()):
        return float(ana.getNLL(p.detach()).item())


def _hess(ana, p):
    with contextlib.redirect_stdout(io.StringIO()):
        return ana.getHessian(p.detach()).cpu().double()


@pytest.mark.parametrize("pair", [
    ("simple", "with_trans"),
    ("with_trans", "baryon_cp"),
    ("flatte", "simple"),
])
def test_interleaved_analyses_do_not_interfere(pair):
    a_name, b_name = pair
    a_cfg, b_cfg = CONFIGS / f"{a_name}.yml", CONFIGS / f"{b_name}.yml"
    if not a_cfg.exists() or not b_cfg.exists():
        pytest.skip(f"缺少配置 {a_name}/{b_name}")

    with contextlib.redirect_stdout(io.StringIO()):
        ana_a = ctpwa.analysis(str(a_cfg))
        ana_b = ctpwa.analysis(str(b_cfg))
    pa, pb = _params(ana_a), _params(ana_b)

    # A 第一次
    nll_a1 = _nll(ana_a, pa)
    hess_a1 = _hess(ana_a, pa)

    # B 用一遍（把另一套缓冲也用起来）
    _nll(ana_b, pb)
    _hess(ana_b, pb)

    # A 第二次：必须与第一次一致
    nll_a2 = _nll(ana_a, pa)
    hess_a2 = _hess(ana_a, pa)

    assert nll_a1 == nll_a1, "A 的 NLL 出现 NaN"
    assert abs(nll_a2 - nll_a1) <= 1e-12 * max(1.0, abs(nll_a1)), \
        f"{a_name} 在 {b_name} 之后 NLL 变了: {nll_a1} → {nll_a2}"

    scale = float(hess_a1.abs().max()) or 1.0
    max_diff = float((hess_a2 - hess_a1).abs().max())
    assert max_diff <= 1e-10 * scale, \
        f"{a_name} 在 {b_name} 之后 Hessian 变了: max|Δ|={max_diff:.3e} (尺度 {scale:.3e})"
