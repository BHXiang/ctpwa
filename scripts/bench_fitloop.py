#!/usr/bin/env python3
"""拟合内循环基准：NLL / 梯度 / Hessian 的每次调用耗时（可对比历史基线）。

为什么需要：这个仓库历史上出现过"把成员函数改成全局函数 + 回调"导致同一条路径
慢几十倍的事故。速度是拟合内循环的第一约束，任何重构都必须带数字验证。

用法：
    # 记录基线
    CTPWA_DEVICE=cuda python3 scripts/bench_fitloop.py tests/configs/simple.yml \
        --reps 20 --out bench/gpu-simple.json   # 本地输出，默认被 .gitignore 忽略
    # 与基线对比（超过阈值直接退出码 1）
    CTPWA_DEVICE=cuda python3 scripts/bench_fitloop.py tests/configs/simple.yml \
        --reps 20 --compare bench/gpu-simple.json --max-slowdown 1.25

判据说明：取 median（不是 mean），并跳过前 2 次 warmup；GPU 上每个区间前后都
torch.cuda.synchronize()，否则测到的是"入队时间"而不是"算完时间"。

⚠ 测量时机器必须空闲：实测与全量 pytest 并行跑时，CPU 上的 grad_ms 会从
1.25→1.74 ms（+39%），全是负载噪声，不是代码退化。对比基线前先确认没别的重活在跑。
"""
import argparse
import contextlib
import io
import json
import os
import statistics
import sys
import time
from pathlib import Path

import torch

import ctpwa


def _sync():
    if ctpwa.backend() == "cuda":
        torch.cuda.synchronize()


def _make_params(ana):
    dev = torch.device("cuda:0") if ctpwa.backend() == "cuda" else torch.device("cpu")
    nv, nt = ana.getNVector(), ana.getNFreeTheta()
    p = torch.zeros(2 * nv + nt, dtype=torch.float64)
    p[0] = 1.0
    g = torch.Generator().manual_seed(20240917)
    if nv > 1:
        p[1:nv] = torch.rand(nv - 1, generator=g) * 0.5
        p[nv + 1:2 * nv] = (torch.rand(nv - 1, generator=g) - 0.5) * 0.5
    if nt:
        p[2 * nv:] = ana.getFreeResParams()[0].to(torch.float64)
    return p.to(dev), nv, nt


def bench(fn, reps, warmup=2):
    """返回 (median_ms, min_ms)。"""
    for _ in range(warmup):
        fn()
    _sync()
    samples = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        _sync()
        samples.append((time.perf_counter() - t0) * 1e3)
    return statistics.median(samples), min(samples)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--out", help="写出 JSON 基线")
    ap.add_argument("--compare", help="与已有 JSON 基线对比")
    ap.add_argument("--max-slowdown", type=float, default=1.25,
                    help="允许的最大减速倍数（默认 1.25×）")
    args = ap.parse_args()

    with contextlib.redirect_stdout(io.StringIO()):
        ana = ctpwa.analysis(args.config)
    p, nv, nt = _make_params(ana)

    def nll():
        with contextlib.redirect_stdout(io.StringIO()):
            ana.getNLL(p.detach())

    def grad():
        q = p.clone().requires_grad_(True)
        with contextlib.redirect_stdout(io.StringIO()):
            ana.getNLL(q).backward()

    def hess():
        with contextlib.redirect_stdout(io.StringIO()):
            ana.getHessian(p.detach())

    nll_ms, nll_min = bench(nll, args.reps)
    grad_ms, grad_min = bench(grad, args.reps)
    # Hessian 单独：太贵就少跑几次
    hess_reps = max(3, args.reps // 4)
    hess_ms, hess_min = bench(hess, hess_reps)

    try:
        load1 = os.getloadavg()[0]
    except OSError:
        load1 = -1.0
    rec = {
        "load1": load1,
        "backend": ctpwa.backend(),
        "config": Path(args.config).name,
        "n_vec": nv, "n_theta": nt,
        "reps": args.reps, "hess_reps": hess_reps,
        "nll_ms": nll_ms, "nll_min_ms": nll_min,
        "grad_ms": grad_ms, "grad_min_ms": grad_min,
        "hess_ms": hess_ms, "hess_min_ms": hess_min,
        "grad_increment_ms": grad_ms - nll_ms,
    }

    print(f"backend={rec['backend']} config={rec['config']} nv={nv} nt={nt} "
          f"reps={args.reps} load1={load1:.2f}")
    for k in ("nll_ms", "grad_ms", "grad_increment_ms", "hess_ms"):
        print(f"  {k:20s} {rec[k]:9.3f} ms")

    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(rec, indent=1))
        print(f"[bench] wrote {out}")

    if args.compare:
        base = json.loads(Path(args.compare).read_text())
        if base.get("load1", 0) > 0 and abs(base["load1"] - load1) > 2.0:
            print(f"⚠ 基线录制时 load1={base['load1']:.2f}，现在 {load1:.2f}；"
                  f"CPU 上差异>2 时比值不可信，建议重新录基线")
        bad = []
        print(f"\n对比基线 {args.compare}（阈值 {args.max_slowdown:.2f}×）:")
        for k in ("nll_ms", "grad_ms", "hess_ms"):
            if k not in base:
                continue
            ratio = rec[k] / base[k] if base[k] else float("inf")
            flag = "ok" if ratio <= args.max_slowdown else "SLOWER"
            if flag != "ok":
                bad.append((k, base[k], rec[k], ratio))
            print(f"  {k:10s} {base[k]:9.3f} → {rec[k]:9.3f} ms   ×{ratio:5.2f}  {flag}")
        if bad:
            print("\n❌ 有指标超过阈值：")
            for k, b, n, r in bad:
                print(f"   {k}: {b:.3f} → {n:.3f} ms（×{r:.2f}）")
            return 1
        print("\n✅ 速度未退化")
    return 0


if __name__ == "__main__":
    sys.exit(main())
