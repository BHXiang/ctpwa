"""三档（float/hybrid/double）性能基准：getNLL / getNLL+grad / getHessian 计时。

用法（仓库根或任意目录均可；config 相对 tests/ 解析）:
    python3 scripts/cluster/perf_probe.py tests/configs/simple.yml [label]
输出每档每阶段的中位耗时(ms)与首段显存占用（nvidia-smi used，若有）。
重复次数可用环境变量 PERF_N_NLL（默认 10）/ PERF_N_HESS（默认 3）覆盖。
注意：这是精确 benchmark 工具（不进 pytest）；pytest 内宽松 canary 见
``tests/functional/test_perf_smoke.py``。临时配置写到系统临时目录，不污染仓库。
"""
import os
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
TESTS = ROOT / "tests"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(TESTS))

from support.params import make_params  # noqa: E402
import ctpwa  # noqa: E402

N_NLL = int(os.environ.get("PERF_N_NLL", "10"))
N_HESS = int(os.environ.get("PERF_N_HESS", "3"))


def nvsmi_used():
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10)
        return [int(x) for x in out.stdout.split()]
    except Exception:
        return None


def _sync(dev):
    if torch.cuda.is_available() and torch.device(dev).type == "cuda":
        torch.cuda.synchronize()


def bench(prec_cfg: str, label: str):
    t_nll, t_grad, t_hess = [], [], []
    ana = ctpwa.analysis(prec_cfg)
    dev = torch.device("cuda:0") if ctpwa.backend() == "cuda" else torch.device("cpu")
    p = make_params(ana, dev).requires_grad_(True)
    used0 = nvsmi_used()

    # warmup（JIT 编译/cuBLAS workspace/缓存冷启动不计入）
    _ = float(ana.getNLL(p)); _sync(dev)
    _ = ana.getHessian(p.detach()); _sync(dev)
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    for _ in range(N_NLL):
        t0 = time.perf_counter()
        nll = float(ana.getNLL(p))
        _sync(dev)
        t_nll.append((time.perf_counter() - t0) * 1e3)
    for _ in range(max(1, N_NLL // 2)):
        p2 = (p + 1e-5 * torch.randn_like(p)).clone().requires_grad_(True)
        t0 = time.perf_counter()
        g = torch.autograd.grad(ana.getNLL(p2), p2)[0]
        _sync(dev)
        t_grad.append((time.perf_counter() - t0) * 1e3)
    pd = p.detach()
    for _ in range(N_HESS):
        t0 = time.perf_counter()
        _ = ana.getHessian(pd)
        _sync(dev)
        t_hess.append((time.perf_counter() - t0) * 1e3)
    used1 = nvsmi_used()
    med = lambda xs: statistics.median(xs)
    print(f"[PERF {label}] NLL med={med(t_nll):8.2f} ms | NLL+grad med={med(t_grad):8.2f} ms"
          f" | Hessian med={med(t_hess):8.2f} ms"
          f" | used(MiB) {used0} -> {used1}", flush=True)


def main():
    cfg = sys.argv[1]
    label = sys.argv[2] if len(sys.argv) > 2 else "perf"
    cfg_path = Path(cfg)
    if not cfg_path.is_absolute():
        if cfg_path.exists():
            cfg_path = cfg_path.resolve()
        elif (TESTS / cfg_path).exists():
            cfg_path = (TESTS / cfg_path).resolve()
        else:
            cfg_path = (TESTS / cfg_path)
    cwd0 = os.getcwd()
    os.chdir(TESTS)  # config 内 ./data/... 相对 tests/
    base = cfg_path.read_text()
    gen = Path(tempfile.mkdtemp(prefix="ctpwa_perf_"))
    print(f"=== perf_probe {label}: {cfg} (n_nll={N_NLL}, n_hess={N_HESS}) ===", flush=True)
    try:
        for prec in ("float", "hybrid", "double"):
            tag = "auto" if prec == "hybrid" else prec
            p = gen / f"{Path(cfg).stem}_{tag}.yml"
            p.write_text(f"precision: {prec}\n{base}")
            try:
                bench(str(p), f"{label}_{tag}")
            except Exception as e:
                print(f"[PERF {label}_{tag}] FAILED: {type(e).__name__}: {e}", flush=True)
    finally:
        os.chdir(cwd0)


if __name__ == "__main__":
    main()
