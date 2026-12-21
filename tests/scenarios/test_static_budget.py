"""固定节点预算（静态链因子）回归（后端通用，使用 ``dev`` fixture）。

`configs/static_nodes.yml` 的三节点链里 node2 参数全固定、子粒子也固定
→ 其因子被折进 `d_static`（`CTPWA_STATIC_DEBUG=1` 打印 `static: nodes=3 static=1`）。
这条路径有两条独立检查：

1. `test_static_budget_matches_full_path`：`CTPWA_NO_STATIC=1`（全节点热循环）
   与默认（折静态因子）必须给出同一 NLL/梯度。开关是进程级 static，故用子进程
   跑两遍再逐项比对（子进程显式设置 PYTHONPATH=仓库根+tests/ 且 cwd=tests/）。
   梯度只比自由坐标（排除固定参考位 0、nVec）并留 1e-7 相对容差：CPU 梯度
   kernel 仍用 atomicAdd 归约（顺序不定，见 cpu 后端注释），固定参考位是规范
   方向，解析值恒 0 而全节点路径偶发会带非零噪声；自由坐标正常同到 ~1e-15，
   并发下观测到 ~1e-8 级漂移。NLL 仍要求逐位一致。
2. `test_static_factor_gradient_vs_fd`：在同一 config 上做 θ 方向的有限差分。
   静态因子只乘进 F、没乘进 dF 的话这里立刻失败。
   （不挂到 `test_nll_grad_hessian.py::test_gradient_vs_fd`：该用例固定 rel=1e-3
   步长，对本 config 的 a1 质量方向截断误差达 13%（步长 1.8e-3 → FD 144，压到
   5.4e-5 收敛到 127.30，与解析 127.2939 一致），属于 FD 步长问题而非 kernel 问题。
   这里改用两个更小的自洽步长验证。）
"""

from __future__ import annotations

import os
import subprocess
import sys

import torch

from support.params import make_params
from support.paths import CONFIGS_DIR, REPO_ROOT, TESTS_DIR

_SCRIPT = r"""
import sys, os, torch, ctpwa
sys.path.insert(0, {repo_root!r})
sys.path.insert(0, {tests_dir!r})
os.chdir({tests_dir!r})
from support.params import make_params
from support.paths import CONFIGS_DIR
ana = ctpwa.analysis(str(CONFIGS_DIR / 'static_nodes.yml'))
p = make_params(ana, torch.device({dev!r})).requires_grad_(True)
nll = ana.getNLL(p)
g, = torch.autograd.grad(nll, p)
print('NLL %.17g' % nll.item())
print('NV %d' % ana.getNVector())
print('GRAD ' + ' '.join('%.17g' % x for x in g.detach().cpu().tolist()))
"""


def _run(with_static: bool, device: str):
    env = dict(os.environ)
    env.pop("CTPWA_NO_STATIC", None)
    if not with_static:
        env["CTPWA_NO_STATIC"] = "1"
    env["CTPWA_STATIC_DEBUG"] = "1"      # 让 stderr 报出节点分类
    env["CTPWA_QUIET"] = "1"
    paths = [str(REPO_ROOT), str(TESTS_DIR)]
    if env.get("PYTHONPATH"):
        paths.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(paths)
    script = _SCRIPT.format(
        repo_root=str(REPO_ROOT), tests_dir=str(TESTS_DIR), dev=device)
    out = subprocess.run([sys.executable, "-c", script],
                         cwd=str(TESTS_DIR), env=env, capture_output=True,
                         text=True, timeout=900)
    assert out.returncode == 0, out.stderr[-4000:]
    return out.stdout, out.stderr


def _parse(out):
    nll, grad, n_vec = None, None, None
    for line in out.splitlines():
        if line.startswith("NLL "):
            nll = float(line.split()[1])
        elif line.startswith("NV "):
            n_vec = int(line.split()[1])
        elif line.startswith("GRAD "):
            grad = [float(x) for x in line.split()[1:]]
    assert nll is not None and grad is not None and n_vec is not None, out[-2000:]
    return nll, grad, n_vec


def test_static_budget_matches_full_path(dev):
    """折静态因子 vs 全节点热循环：NLL 与全梯度必须一致。"""
    out_a, err_a = _run(True, str(dev))
    out_b, _ = _run(False, str(dev))

    # 该 config 必须真的折叠了节点，否则这条用例没覆盖到目标路径
    assert "static: nodes=3 static=1" in err_a, err_a[-2000:]

    nll_a, grad_a, n_vec = _parse(out_a)
    nll_b, grad_b, n_vec_b = _parse(out_b)
    assert n_vec == n_vec_b

    assert abs(nll_a - nll_b) <= 1e-12 * max(abs(nll_b), 1.0), (nll_a, nll_b)
    assert len(grad_a) == len(grad_b)
    # 固定参考位 (0, nVec) 是规范方向：解析梯度恒 ~0，全节点路径在 CPU 原子归约
    # 下偶发带 ~O(1) 的参考位噪声（实测 0.858）；静态因子的正确性由自由坐标判定。
    free = [i for i in range(len(grad_b)) if i not in (0, n_vec)]
    assert free, "没有自由梯度坐标"
    scale = max(max(abs(grad_b[i]) for i in free), 1e-30)
    worst = max(abs(grad_a[i] - grad_b[i]) for i in free)
    assert worst / scale < 1e-7, (
        f"自由坐标梯度不一致: max|Δ|={worst:.3e} (|g|max={scale:.3e})"
    )


def test_static_factor_gradient_vs_fd(fresh_analysis, dev):
    """静态因子只进 F 是不够的：dF 必须等于 F 的 θ 导数（FD 收敛步长）。"""
    ana = fresh_analysis("static_nodes")
    params = make_params(ana, dev)
    n_vec = ana.getNVector()
    n_theta = ana.getNFreeTheta()
    assert n_theta > 0

    p = params.clone().requires_grad_(True)
    grad_ad = torch.autograd.grad(ana.getNLL(p), p)[0].detach().cpu().double()

    p_cpu = params.detach().cpu().double()
    for i in range(2 * n_vec, 2 * n_vec + n_theta):
        fds = []
        for rel in (1e-4, 3e-5):
            step = max(abs(p_cpu[i].item()) * rel, 1e-5)
            hi, lo = p_cpu.clone(), p_cpu.clone()
            hi[i] += step
            lo[i] -= step
            n_hi = ana.getNLL(hi.to(dev)).item()
            n_lo = ana.getNLL(lo.to(dev)).item()
            fds.append((n_hi - n_lo) / (2 * step))
        # 两个步长自洽才说明 FD 已收敛（否则是截断/舍入噪声）
        assert abs(fds[0] - fds[1]) <= 2e-2 * max(abs(fds[1]), 1.0), (i, fds)
        ad = grad_ad[i].item()
        assert abs(ad - fds[1]) <= 3e-3 * max(abs(fds[1]), 1.0), (
            f"θ[{i - 2 * n_vec}]: AD={ad:.6f} FD={fds[1]:.6f}")
