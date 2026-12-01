"""writeResult/writeInterfResult 不得改变 NLL/Hessian 依赖的共享状态。

方案 §5.3 的硬约束三："输出函数不改变 NLL 所需的 theta、offset 或设备状态"。
现状（改之前）确实违反：流式分支按 chunk 改 `events_offsets_` / `amp_offsets_`
且**不恢复**，之后 getNLL 会用错的 offset。

这个用例：先算一次 NLL/Hessian 作为基准 → 调 writeResult → 再算一次，必须一致。
"""
import io
import contextlib
from pathlib import Path

import pytest
import torch

import ctpwa

CONFIGS = Path(__file__).resolve().parent / "configs"
OUT = Path(__file__).resolve().parent / "outputs"


def _params(ana):
    dev = torch.device("cuda:0") if ctpwa.backend() == "cuda" else torch.device("cpu")
    nv, nt = ana.getNVector(), ana.getNFreeTheta()
    p = torch.zeros(2 * nv + nt, dtype=torch.float64)
    p[0] = 1.0
    g = torch.Generator().manual_seed(77)
    if nv > 1:
        p[1:nv] = torch.rand(nv - 1, generator=g) * 0.4
        p[nv + 1:2 * nv] = (torch.rand(nv - 1, generator=g) - 0.5) * 0.4
    if nt:
        p[2 * nv:] = ana.getFreeResParams()[0].to(torch.float64)
    return p.to(dev)


@pytest.mark.parametrize("name", ["simple", "with_trans", "free_phsp"])
def test_write_result_does_not_disturb_nll(name, tmp_path):
    cfg = CONFIGS / f"{name}.yml"
    if not cfg.exists():
        pytest.skip(f"缺少配置 {name}")
    with contextlib.redirect_stdout(io.StringIO()):
        ana = ctpwa.analysis(str(cfg))
    p = _params(ana)

    with contextlib.redirect_stdout(io.StringIO()):
        nll0 = float(ana.getNLL(p.detach()).item())
        hess0 = ana.getHessian(p.detach()).cpu().double()

        outf = tmp_path / f"{name}.root"
        ana.writeResult(p.detach(), str(outf))

        nll1 = float(ana.getNLL(p.detach()).item())
        hess1 = ana.getHessian(p.detach()).cpu().double()

    assert abs(nll1 - nll0) <= 1e-12 * max(1.0, abs(nll0)), \
        f"{name}: writeResult 之后 NLL 变了 {nll0} → {nll1}"
    scale = float(hess0.abs().max()) or 1.0
    assert float((hess1 - hess0).abs().max()) <= 1e-10 * scale, \
        f"{name}: writeResult 之后 Hessian 变了"
