#!/usr/bin/env python3
"""多卡一致性：N 张可见 GPU vs 单卡（同一 θ 的 NLL + 全梯度）。

为什么要单独一步：pytest 在**当前进程**里跑，改不了 `CUDA_VISIBLE_DEVICES`，
"1 卡 vs N 卡"只能跨进程比。集群作业 `job_validate_all.sh` 以 `gpu:v100:2`
提交，本脚本用子进程把 `CUDA_VISIBLE_DEVICES` 钉成 `0` 取单卡参考值，再与
当前进程（全部可见卡）逐项比对。

覆盖的都是 per-GPU 的分支：
  * 事例/相空间按卡切分 → 每卡 nEvents 不同，d_static / d_prop6 / d_dF 行数不同；
  * 静态链因子表（只有含固定节点的 config 才真的建表，见 static_nodes）；
  * σ 置换表、符号表、slamp 的逐卡副本。

用法（集群 GPU 节点上，仓库根目录）：
    python3 scripts/cluster/multigpu_parity.py
    python3 scripts/cluster/multigpu_parity.py --configs static_nodes with_trans
    MGP_FORCE=1 python3 scripts/cluster/multigpu_parity.py   # 单卡机器冒烟脚本自身

退出码：0 = 通过/跳过；1 = 有配置超差。
"""

import argparse
import math
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TESTS = ROOT / "tests"
sys.path.insert(0, str(TESTS))

# 默认覆盖三条不同的链结构：静态因子表 / trans 共轭广播 / σ 置换（全同粒子）
DEFAULT_CONFIGS = ["static_nodes", "with_trans", "ident4"]


def _params(ana, device):
    """tests/ 的规范初值（与 pytest 同源，GPU 后端上 v 的随机数固定 seed）。"""
    from support.params import make_params
    return make_params(ana, device)


def _evaluate(cfg):
    """在当前可见设备上算 NLL 与全梯度，返回 (nll, [grad...])。"""
    import torch
    import ctpwa

    os.chdir(TESTS)
    ana = ctpwa.analysis(str(TESTS / "configs" / f"{cfg}.yml"))
    dev = torch.device("cuda:0" if ctpwa.backend() == "cuda" else "cpu")
    p = _params(ana, dev).requires_grad_(True)
    nll = ana.getNLL(p)
    grad, = torch.autograd.grad(nll, p)
    return float(nll.item()), [float(x) for x in grad.detach().cpu().tolist()]


def _child(cfg):
    nll, grad = _evaluate(cfg)
    print(f"CHILD_NLL {nll:.17g}")
    print("CHILD_GRAD " + " ".join(f"{x:.17g}" for x in grad))


def _parse(out):
    nll, grad = None, None
    for line in out.splitlines():
        if line.startswith("CHILD_NLL "):
            nll = float(line.split()[1])
        elif line.startswith("CHILD_GRAD "):
            grad = [float(x) for x in line.split()[1:]]
    if nll is None or grad is None:
        raise RuntimeError(f"子进程输出不完整:\n{out[-2000:]}")
    return nll, grad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", nargs="+", default=DEFAULT_CONFIGS)
    ap.add_argument("--child", metavar="CFG", help=argparse.SUPPRESS)
    # trans 的多卡规约顺序也可让 NLL 有 ~6e-9 相对差；1e-8 仍远小于
    # 任何漏并/权重错误，同时避免把正常舍入差判成失败。
    ap.add_argument("--nll-rtol", type=float, default=1e-8)
    # 默认 configs 走 double .so + hybrid float2 振幅/CGEMV：卡数改变 GEMV
    # 长度和求和树。V100 实测最大 6.1e-8，双 A100 的 with_trans 稳定为
    # 1.175e-7；同配置强制 precision:double 后为 8.2e-16。2e-7 是 hybrid
    # 的归约噪声预算，不用于掩盖漏项；double 对照应额外用 --grad-rtol 收紧。
    ap.add_argument("--grad-rtol", type=float, default=2e-7)
    args = ap.parse_args()

    if args.child:
        _child(args.child)
        return 0

    import torch
    if not torch.cuda.is_available():
        print("[mgp] 无 CUDA：跳过")
        return 0
    n_gpu = torch.cuda.device_count()
    print(f"[mgp] 可见 GPU 数 = {n_gpu}")
    if n_gpu < 2 and not os.environ.get("MGP_FORCE"):
        print("[mgp] < 2 张卡：跳过（集群作业里才有意义；MGP_FORCE=1 可强制自检）")
        return 0

    env1 = dict(os.environ)
    env1["CUDA_VISIBLE_DEVICES"] = "0"
    envN = dict(os.environ)

    # 两端都为每个 config 使用全新进程：computeFactorNLL 的 auto-tune 有
    # 进程级缓存，父进程连续跑 configs 会让正确性结果依赖执行顺序。
    def run_fresh(cfg, env):
        out = subprocess.run([sys.executable, __file__, "--child", cfg],
                             cwd=str(ROOT), env=env, capture_output=True,
                             text=True, timeout=3600)
        if out.returncode != 0:
            raise RuntimeError(f"子进程失败 rc={out.returncode}\n{out.stderr[-2000:]}")
        return _parse(out.stdout)

    worst_all = 0.0
    failed = []
    for cfg in args.configs:
        try:
            nll1, grad1 = run_fresh(cfg, env1)
            nll2, grad2 = run_fresh(cfg, envN)
        except RuntimeError as exc:
            print(f"[mgp] {cfg}: {exc}")
            failed.append(cfg)
            continue
        if len(grad1) != len(grad2):
            print(f"[mgp] {cfg}: 梯度维度不同: 单卡={len(grad1)} N卡={len(grad2)}")
            failed.append(cfg)
            continue
        if not all(math.isfinite(x) for x in [nll1, nll2, *grad1, *grad2]):
            print(f"[mgp] {cfg}: NLL/梯度含 NaN 或 Inf")
            failed.append(cfg)
            continue

        nll_rel = abs(nll1 - nll2) / max(abs(nll1), abs(nll2), 1.0)
        diffs = [abs(a - b) for a, b in zip(grad1, grad2)]
        grad_abs = max(diffs, default=0.0)
        worst_idx = max(range(len(diffs)), key=diffs.__getitem__) if diffs else -1
        scale = max(max((abs(x) for x in grad1), default=0.0),
                    max((abs(x) for x in grad2), default=0.0), 1e-30)
        grad_rel = grad_abs / scale
        worst_all = max(worst_all, nll_rel, grad_rel)

        ok = nll_rel <= args.nll_rtol and grad_rel <= args.grad_rtol
        print(f"[mgp] {cfg:14s} NLL {nll2:.10f}  rel={nll_rel:.2e} | "
              f"grad max|Δ|={grad_abs:.2e} rel={grad_rel:.2e} idx={worst_idx} | "
              f"{'OK' if ok else 'FAIL'}")
        if not ok:
            failed.append(cfg)

    print(f"[mgp] worst rel = {worst_all:.3e} "
          f"(nll<={args.nll_rtol:g}, grad<={args.grad_rtol:g})")
    if failed:
        print(f"[mgp] 不一致: {failed}")
        return 1
    print("[mgp] 多卡一致 ✓")
    return 0


if __name__ == "__main__":
    sys.exit(main())
