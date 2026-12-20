#!/usr/bin/env python3
"""按耗时权重把 GPU 测试文件分到均衡批次（guide §9.2 functional CUDA ≤15–20 min）。

为什么不用"每 8 文件一批"：functional 末尾若干重文件（toymc_contract /
static_model_baseline / runtime_semantics / write_robustness）落进同一批，
单批 9:07，失败反馈慢且难归因；前面的轻文件批却只有 1 分钟。

策略（不维护手工**选择**清单，新文件自动纳入）：
- 权重来自 ``tests/baselines/gpu_batch_weights.json`` 的 ``files``（RTX 5060
  实测/估算秒数）；未登记文件默认按静态 ``def test_*`` 数估算 ``max(4, 2n)`` 秒；
- 批次数 = ceil(总权重 / target)（上限 ``max_batches``）；按权重降序做 LPT
  装箱（每个文件放到当前累计权重最小的批次）。重文件自然分散并主导各自批次，
  不会像"每 8 文件一批"那样把多个重文件堆到同一批；也无尾部空转小批；
- 输出 ``name<TAB>weight<TAB>files``，由 ``run_tests_gpu.sh`` 消费；同时写
  ``batch_plan-<domain>.json`` 供 provenance/复盘。

用法::

    python3 scripts/plan_gpu_batches.py --domain functional --prefix functional
    python3 scripts/plan_gpu_batches.py --domain scenarios --prefix scenarios \
        --target-sec 300 --max-batches 8 --out build/plan.json
"""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path

_DEF_RE = re.compile(r"^def (test_\w+)\s*\(", re.M)


def _default_weight(path: Path) -> float:
    try:
        n = len(_DEF_RE.findall(path.read_text(encoding="utf-8", errors="ignore")))
    except OSError:
        n = 1
    return max(4.0, 2.0 * n)


def plan_batches(root: Path, domain: str, target_sec: float, max_batches: int,
                 weights_file: Path) -> list[dict]:
    domain_dir = root / "tests" / domain
    files = sorted(domain_dir.glob("test_*.py"))
    if not files:
        return []
    known: dict = {}
    if weights_file.is_file():
        try:
            known = json.loads(weights_file.read_text(encoding="utf-8")).get("files", {})
        except Exception:  # noqa: BLE001 — 权重文件坏了退回默认
            known = {}
    items: list[tuple[str, float]] = []
    for p in files:
        rel = p.relative_to(root).as_posix()
        w = float(known.get(rel, _default_weight(p)))
        items.append((rel, max(w, 1.0)))
    items.sort(key=lambda x: (-x[1], x[0]))
    total = sum(w for _, w in items)
    n_bins = max(1, min(max_batches, int(math.ceil(total / max(target_sec, 1.0)))))
    bins: list[list[str]] = [[] for _ in range(n_bins)]
    sums: list[float] = [0.0] * n_bins
    for rel, w in items:
        i = min(range(n_bins), key=lambda k: (sums[k], k))
        bins[i].append(rel)
        sums[i] += w
    # 重批先跑，早暴露重文件问题
    order = sorted(range(n_bins), key=lambda k: (-sums[k], k))
    bins = [bins[k] for k in order]
    sums = [sums[k] for k in order]
    out: list[dict] = []
    for i, (files_i, w_i) in enumerate(zip(bins, sums), start=1):
        # 批内重的先跑，早暴露问题
        files_i = sorted(files_i)
        out.append({"name": f"{domain}-{i}", "weight": round(w_i, 1), "files": files_i})
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", default=".", help="仓库根（默认 cwd）")
    ap.add_argument("--domain", required=True, help="tests/<domain>")
    ap.add_argument("--prefix", default=None, help="批次名前缀（默认 = domain）")
    ap.add_argument("--target-sec", type=float, default=300.0, help="目标批耗时（秒）")
    ap.add_argument("--max-batches", type=int, default=8)
    ap.add_argument("--weights", default="tests/baselines/gpu_batch_weights.json")
    ap.add_argument("--out", default=None, help="写入批次计划 JSON")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    root = Path(a.root).resolve()
    wpath = Path(a.weights)
    if not wpath.is_absolute():
        wpath = root / wpath
    batches = plan_batches(root, a.domain, a.target_sec, a.max_batches, wpath)
    prefix = a.prefix or a.domain
    for b in batches:
        b["name"] = b["name"].replace(a.domain, prefix, 1)
    if a.out:
        out = Path(a.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(batches, indent=2, ensure_ascii=False), encoding="utf-8")
    if a.json:
        print(json.dumps(batches, indent=2, ensure_ascii=False))
    else:
        for b in batches:
            print(f"{b['name']}\t{b['weight']:g}\t{' '.join(b['files'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
