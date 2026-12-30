"""回归：block 同时拥有自己的 θ 槽、又是 conjugate 广播成员（并集布局）。

旧实现（reComputeAmps 的 conjugate_broadcast_ 循环）把成员 block 的
nFree/free_global_idx/free_param_idx 整体换成 owner 的槽表：NLL 值不变，但成员
block 自己的自由参数从导数布局中丢失，且广播共振的导数会写进 owner 的槽位——
θ 梯度 / Hessian / 参数误差的归属全错。修复后在构造期按"自己的槽 ∪ var_equal
ghost ∪ 广播 owner 槽"的并集重建布局，所有消费者（梯度、θ 交叉矩阵、Hessian、
runtime 的 derivative_blocks 与内存计划）使用同一份布局。
"""

from __future__ import annotations

import numpy as np
import torch

import ctpwa
from support.configs import derive_config
from support.fd import analysis_grad_fn, analysis_hessian_block, compare_hessian
from support.params import make_params
from support.paths import CONFIGS_DIR, DATA_DIR
from support.runtime import _make_params, _requested_spec

GRAD_RTOL = 5e-3


def _momenta(n: int = 200) -> torch.Tensor:
    raw = np.loadtxt(DATA_DIR / "test_4body_phsp.dat", dtype=np.float64)
    n = min(n, raw.shape[0] // 4)
    return torch.from_numpy(raw[: n * 4].reshape(-1, 4, 4).copy())


def test_mixed_broadcast_derivative_layout_is_union():
    """block 1：广播槽 [0,1] 与自己的槽 [2,3] 并存 → derivative_blocks 返回并集。"""
    info = ctpwa.decayinfo(str(CONFIGS_DIR / "mixed_broadcast.yml"))
    assert info.isValid(), info.errors()
    plan = info.parameterPlan(0)
    assert plan.nTheta() == 4
    bc = [(c.memberBlock, c.memberResonance, c.ownerBlock, c.ownerResonance)
          for c in plan.theta.conjugateBroadcasts]
    assert bc == [(1, 0, 0, 0)], f"预期 block 1 广播 block 0 的 X2，实际 {bc}"

    builder = ctpwa._internal.RuntimeBuilder(info, plan)
    rt = builder.makeRuntime(_requested_spec())
    blocks = rt.amplitudeDerivatives(
        _momenta(), _make_params(plan, seed=7, theta_shift=0.05))
    by_index = {b.blockIndex: b for b in blocks}
    assert list(by_index[0].freeGlobalIndices) == [0, 1]
    assert by_index[0].nFree == 2
    # 自身槽在前（前缀契约），广播槽在后
    assert list(by_index[1].freeGlobalIndices) == [2, 3, 0, 1], (
        "block 1 应同时包含自己的 Z1 槽（前缀）与广播的 X2 槽 [0,1]"
    )
    assert by_index[1].nFree == 4


def test_mixed_broadcast_theta_gradient_vs_fd(tmp_path, fresh_analysis, dev):
    """θ 梯度归属：Z1 的导数必须落在自己的槽，且不能再叠加到 X2 槽。"""
    cfg = derive_config(tmp_path, "mixed_broadcast", prepend="precision: double\n",
                        name="mixed_broadcast_grad.yml")
    ana = fresh_analysis(str(cfg))
    params = make_params(ana, dev, seed=42)
    q = params.detach().clone().requires_grad_(True)
    nll = ana.getNLL(q)
    grad = torch.autograd.grad(nll, q)[0].detach().cpu().double()

    nv = ana.getNVector()
    nt = ana.getNFreeTheta()
    p = params.detach().cpu().double()
    theta_grad = grad[2 * nv:]
    assert theta_grad.numel() == nt
    fd = torch.zeros(nt, dtype=torch.float64)
    for i in range(nt):
        idx = 2 * nv + i
        h = max(abs(float(p[idx])) * 1e-5, 1e-6)
        pp = p.clone(); pp[idx] += h
        pm = p.clone(); pm[idx] -= h
        fd[i] = (ana.getNLL(pp.to(params.device)).item()
                 - ana.getNLL(pm.to(params.device)).item()) / (2 * h)
    diff = (theta_grad - fd).abs()
    rel = diff / theta_grad.abs().clamp_min(1e-6)
    assert float(rel.max()) < GRAD_RTOL, (
        f"θ 梯度 vs FD max_rel={float(rel.max()):.3e} > {GRAD_RTOL:g}; "
        f"AD={theta_grad.tolist()} FD={fd.tolist()}"
    )
    # Z1 自己的两个槽必须真的有梯度（旧实现恒 0）。
    assert float(theta_grad[2:].abs().max()) > 1e-3


def test_mixed_broadcast_hessian_matches_fd(tmp_path, fresh_analysis, dev):
    """Hessian 归属：并集布局下 θ 块与 FD 一致（含 d_pI/first_free_block 口径）。"""
    cfg = derive_config(tmp_path, "mixed_broadcast", prepend="precision: double\n",
                        name="mixed_broadcast_hess.yml")
    ana = fresh_analysis(str(cfg))
    params = make_params(ana, dev, seed=42)
    H = ana.getHessian(params)
    n_params = ana.getNParams()
    assert tuple(H.shape) == (n_params, n_params)
    assert torch.isfinite(H).all()
    asym = float((H - H.T).abs().max())
    assert asym <= (1e-9 if ctpwa.backend() == "cpu" else 1e-5), (
        f"Hessian 不对称 max|H-H^T|={asym:.3e}"
    )
    H_blk, idxs = analysis_hessian_block(ana, params)
    rep = compare_hessian(H_blk, analysis_grad_fn(ana), params, idxs)
    assert rep.n_judged > 0, f"没有可靠 FD 元: {rep.summary()}"
    assert rep.verdict == "PASS", f"Hessian FD 判定 {rep.verdict}\n{rep.summary()}"
